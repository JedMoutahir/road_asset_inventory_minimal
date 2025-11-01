
# Road Asset Inventory — YOLOv11 → Kalman → CLIP (ViT‑H/14 DFN‑5B + LoRA) → MoGe‑2

A **single‑path** pipeline:

- **Detection:** fine‑tuned **YOLOv11** (Ultralytics).  
- **Tracking:** lightweight **Kalman‑style** IoU linker.  
- **Classification:** **OpenCLIP ViT‑H/14‑quickgelu (DFN‑5B)** with optional **LoRA** weights + `prompts.csv`.  
- **Localization:** **MoGe‑2** interface (calls your runner if available), with a safe **approx mode** as fallback.  
- **Export:** CSV + GeoJSON + summary JSON.

> Put your weights and files in the places below and it will run end‑to‑end.

## Folder
```
src/raip/
  core/                 # base classes + pipeline
  utils/                # video/io/geo helpers
  modules/
    detection/          # YOLOv11 (Ultralytics)
    tracking/           # Kalman-lite linker
    classification/     # OpenCLIP ViT-H/14 DFN-5B + (optional) LoRA merge
    localization/       # MoGe-2 bridge or approx mode
    export/             # artifact writers
configs/
  demo.json             # fill your paths here
```

## Requirements
```bash
conda env create -f env.yml
conda activate raip-ykcm
```

## How to run
1) **Place your models/data** and edit `configs/demo.json`:
```json
{
  "inputs": {
    "video_path": "data/example.mp4",
    "gps_imu_json": "data/frames_pose.json"
  },
  "modules": {
    "detection":     {"weights": "weights/yolo/best_yolov11n.pt", "imgsz": 1280, "conf": 0.25},
    "tracking":      {"iou_thresh": 0.3, "max_age": 5},
    "classification": {"prompts_csv": "prompts.csv", "lora_path": "weights/clip/visual_lora.pt", "out_csv": "runs/classified.csv"},
    "localization":  {"mode": "approx", "out_geojson": "runs/geopoints.geojson"},
    "export":        {"out_json": "runs/out.json"}
  }
}
```
- `weights/yolo/best_yolov11n.pt` → your fine‑tuned YOLOv11.
- `prompts.csv` → column names accepted: `label,text` or `label,prompt` (first found used).
- `weights/clip/visual_lora.pt` → optional; merged into `model.visual` with `strict=False`.

2) **Run**
```bash
python -m raip.run --config configs/demo.json
```

### Notes
- **YOLO**: We use Ultralytics. If weights missing, we raise a clear error.  
- **CLIP**: Uses OpenCLIP `ViT-H-14-quickgelu` / `dfn5b`. If `lora_path` is provided, the loader tries to merge it into `model.visual`. If missing, zero-shot works with your prompts.  
- **MoGe‑2**: Set `{"mode":"moge2", "runner":"path/to/your_moge2_runner.py", "weights":"..."}` to call your script; otherwise use `approx` fallback (frame-aligned GPS offsets).


### Localization modes
- `"mode":"moge2"`: runs MoGe‑2 inline and outputs **last‑k** positions per track (set `"last_k"` in config).
- `"mode":"approx"`: bearing‑agnostic baseline for quick tests.
