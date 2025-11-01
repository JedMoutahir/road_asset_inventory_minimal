
from __future__ import annotations
import os, json
from typing import Dict, Any, List, Tuple
from raip.utils.geo import write_geojson_points

def _load_gps_stream(path: str) -> list[dict]:
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"gps_imu_json not found: {path}")
    data = json.loads(open(path,"r",encoding="utf-8").read())
    # normalize keys
    for d in data:
        if "bearing" not in d:
            d["bearing"] = d.get("yaw_deg", d.get("heading", 0.0))
    return data

def _bearing_project(lon: float, lat: float, bearing_deg: float, forward_m: float, lateral_m: float = 0.0) -> Tuple[float,float]:
    # Use pyproj.Geod for geodesic forward
    try:
        from pyproj import Geod
    except Exception as e:
        # Fallback: very rough degrees conversion
        dlat = forward_m / 111320.0
        dlon = (forward_m / (111320.0 * max(1e-6, abs(__import__('math').cos(__import__('math').radians(lat))))))
        # lateral ~ orthogonal
        lat2 = lat + dlat * __import__('math').cos(__import__('math').radians(bearing_deg)) - (lateral_m/111320.0) * __import__('math').sin(__import__('math').radians(bearing_deg))
        lon2 = lon + dlon * __import__('math').sin(__import__('math').radians(bearing_deg)) + (lateral_m/(111320.0*max(1e-6, abs(__import__('math').cos(__import__('math').radians(lat)))))) * __import__('math').cos(__import__('math').radians(bearing_deg))
        return lon2, lat2
    geod = Geod(ellps="WGS84")
    # first move along bearing by forward_m
    lon_f, lat_f, _ = geod.fwd(lon, lat, bearing_deg, forward_m)
    # then move lateral: +90 is to the right
    if abs(lateral_m) > 1e-6:
        side = 90.0 if lateral_m >= 0 else -90.0
        lon_l, lat_l, _ = geod.fwd(lon_f, lat_f, bearing_deg + side, abs(lateral_m))
        return lon_l, lat_l
    return lon_f, lat_f

def _median_depth_in_bbox(depth_map, x1,y1,x2,y2) -> float:
    import numpy as np
    if depth_map is None: 
        return float("nan")
    h, w = depth_map.shape[:2]
    x1 = max(0, min(w-1, int(x1))); x2 = max(0, min(w, int(x2)))
    y1 = max(0, min(h-1, int(y1))); y2 = max(0, min(h, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return float("nan")
    crop = depth_map[y1:y2, x1:x2]
    if crop.size == 0: 
        return float("nan")
    m = float(np.nanmedian(crop))
    if not (m == m): # NaN check
        return float("nan")
    return m

def _run_moge2_lastk(classified: list[dict], gps_stream: list[dict], inputs: Dict[str, Any], k: int, px_scale_m: float) -> list[dict]:
    try:
        from moge.model.v2 import MoGeModel
        import cv2, numpy as np
    except Exception as e:
        raise ImportError("MoGe-2 not installed. Please install it per your project instructions.") from e

    video = inputs.get("video_path")
    if not video or not os.path.exists(video):
        raise FileNotFoundError(f"Video not found: {video}")
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video}")

    moge = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").eval()

    gps_by_f = {g["frame_id"]: g for g in gps_stream}
    # group by frame for efficiency
    by_f: dict[int, list[dict]] = {}
    # group by track for last-k
    by_tid: dict[int, list[dict]] = {}
    for rec in classified:
        by_f.setdefault(rec["frame_id"], []).append(rec)
        by_tid.setdefault(int(rec["track_id"]), []).append(rec)

    # keep only last-k per track
    keep_frames: set[int] = set()
    filtered: list[dict] = []
    for tid, seq in by_tid.items():
        seq_sorted = sorted(seq, key=lambda r: r["frame_id"])
        tail = seq_sorted[-k:] if k > 0 else seq_sorted
        filtered.extend(tail)
        for r in tail:
            keep_frames.add(r["frame_id"])
    # rebuild per-frame after last-k filter
    by_f = {}
    for r in filtered:
        by_f.setdefault(r["frame_id"], []).append(r)

    # per-frame depth inference cache
    depth_cache: dict[int, any] = {}

    feats: list[dict] = []
    fid = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if fid not in keep_frames:
            fid += 1
            continue
        # run moge only once per needed frame
        if fid not in depth_cache:
            try:
                out = moge.infer(frame_bgr)
                if isinstance(out, (list, tuple)) and len(out) >= 2:
                    depth_map = out[1]
                elif isinstance(out, dict):
                    depth_map = out.get("depth", None)
                else:
                    depth_map = None
            except Exception as e:
                cap.release()
                raise RuntimeError("MoGe-2 inference failed. Please ensure API compatibility.") from e
            depth_cache[fid] = depth_map
        else:
            depth_map = depth_cache[fid]

        g = gps_by_f.get(fid)
        if g is None:
            fid += 1
            continue
        bearing = float(g.get("bearing", 0.0))

        for rec in by_f.get(fid, []):
            x1,y1,x2,y2 = rec["x1"], rec["y1"], rec["x2"], rec["y2"]
            depth_m = _median_depth_in_bbox(depth_map, x1,y1,x2,y2)
            if not (depth_m == depth_m):  # NaN -> fallback
                depth_m = 8.0
            # lateral offset proportional to bbox width in pixels
            lateral_m = max(0.0, (x2 - x1)) * float(px_scale_m)
            lon2, lat2 = _bearing_project(g["lon"], g["lat"], bearing, depth_m, lateral_m=lateral_m)
            feats.append({
                "type":"Feature",
                "geometry":{"type":"Point","coordinates":[lon2, lat2]},
                "properties":{
                    "track_id": int(rec["track_id"]),
                    "label": rec.get("label","unknown"),
                    "frame_id": fid,
                    "depth_m": float(depth_m)
                }
            })
        fid += 1

    cap.release()
    return feats

def localize(config: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
    classified = inputs.get("classified", inputs.get("tracks", []))
    gps_stream = _load_gps_stream(inputs.get("gps_imu_json"))
    mode = config.get("mode","approx")
    if mode == "moge2":
        k = int(config.get("last_k", 5))
        px_scale_m = float(config.get("px_scale_m", 0.01))  # meters per pixel of bbox width
        features = _run_moge2_lastk(classified, gps_stream, inputs, k=k, px_scale_m=px_scale_m)
    else:
        # Keep the previous approx as a fallback/simple baseline
        features = []
        gps_by_f = {g["frame_id"]: g for g in gps_stream}
        for rec in classified:
            g = gps_by_f.get(rec["frame_id"])
            if not g: 
                continue
            dx = (rec["x2"] - rec["x1"]) * 1e-7
            dy = (rec["y2"] - rec["y1"]) * 1e-7
            features.append({
                "type":"Feature",
                "geometry":{"type":"Point","coordinates":[g["lon"]+dx, g["lat"]+dy]},
                "properties":{"track_id": rec["track_id"], "label": rec.get("label","unknown"), "frame_id": rec["frame_id"]}
            })
    out_geo = config.get("out_geojson","runs/geopoints.geojson")
    write_geojson_points(out_geo, features)
    return {**inputs, "geopoints": features, "loc_impl": mode, "geojson": out_geo}
