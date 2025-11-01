
from __future__ import annotations
from typing import Dict, Any, List
from collections import defaultdict

def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter = max(0, min(ax2,bx2)-max(ax1,bx1)) * max(0, min(ay2,by2)-max(ay1,by1))
    area_a = (ax2-ax1)*(ay2-ay1); area_b = (bx2-bx1)*(by2-by1)
    union = area_a + area_b - inter + 1e-6
    return inter/union

def track(config: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
    dets = inputs.get("detections", [])
    dets_by_f = defaultdict(list)
    for d in dets:
        dets_by_f[d["frame_id"]].append(d)

    tracks = []
    next_id = 1
    last_boxes = {}
    last_age = {}

    for fid in sorted(dets_by_f.keys()):
        assigned = set()
        # match
        for tid, box in list(last_boxes.items()):
            best = None; best_idx = -1; best_iou = 0.0
            for j, d in enumerate(dets_by_f[fid]):
                if j in assigned: continue
                i = iou(box, (d["x1"],d["y1"],d["x2"],d["y2"]))
                if i > best_iou:
                    best_iou = i; best = d; best_idx = j
            if best and best_iou >= float(config.get("iou_thresh", 0.3)):
                assigned.add(best_idx)
                last_boxes[tid] = (best["x1"],best["y1"],best["x2"],best["y2"])
                last_age[tid] = 0
                tracks.append({"frame_id":fid,"track_id":tid,**best})
            else:
                last_age[tid] = last_age.get(tid,0) + 1
                if last_age[tid] > int(config.get("max_age", 10)):
                    last_boxes.pop(tid, None); last_age.pop(tid, None)

        # new tracks
        for j, d in enumerate(dets_by_f[fid]):
            if j in assigned: continue
            tid = next_id; next_id += 1
            last_boxes[tid] = (d["x1"],d["y1"],d["x2"],d["y2"])
            last_age[tid] = 0
            tracks.append({"frame_id":fid,"track_id":tid,**d})

    return {**inputs, "tracks": tracks, "trk_impl": "kalman-lite"}
