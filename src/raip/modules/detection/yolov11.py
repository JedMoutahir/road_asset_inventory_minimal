
from __future__ import annotations
import os
from typing import Dict, Any, List
from ultralytics import YOLO
from raip.utils.io import write_csv
from raip.utils.video import iter_frames

def detect(config: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
    weights = config.get("weights")
    if not weights or not os.path.exists(weights):
        raise FileNotFoundError(f"YOLOv11 weights not found: {weights}")
    video = inputs.get("video_path")
    if not video or not os.path.exists(video):
        raise FileNotFoundError(f"Video not found: {video}")

    imgsz = int(config.get("imgsz", 1280))
    conf = float(config.get("conf", 0.25))
    model = YOLO(weights)

    rows = []  # frame_id,x1,y1,x2,y2,score,cls
    for fid, frame in iter_frames(video):
        results = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
        boxes = results.boxes
        if boxes is None: continue
        for b in boxes:
            x1,y1,x2,y2 = [int(v) for v in b.xyxy[0].tolist()]
            score = float(b.conf[0].item())
            cls_id = int(b.cls[0].item())
            cls_name = model.names.get(cls_id, str(cls_id))
            rows.append({"frame_id":fid,"x1":x1,"y1":y1,"x2":x2,"y2":y2,"score":score,"cls":cls_name})

    out_csv = config.get("out_csv","runs/detections.csv")
    write_csv(out_csv, rows)
    return {**inputs, "detections": rows, "dets_csv": out_csv, "det_impl": "yolov11"}
