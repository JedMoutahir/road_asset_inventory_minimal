
from __future__ import annotations
import os, csv
from typing import Dict, Any, List, Tuple, Set
import torch
import open_clip
from PIL import Image
import numpy as np
import cv2

from raip.utils.io import write_csv
from raip.utils.video import grab_frames

def _load_prompts_csv(path: str) -> Tuple[list[str], list[str]]:
    labels, texts = [], []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        key = "text" if "text" in r.fieldnames else ("prompt" if "prompt" in r.fieldnames else None)
        if key is None:
            raise ValueError("prompts.csv must have a 'text' or 'prompt' column")
        for row in r:
            labels.append(row.get("label") or row.get("class") or row.get("code") or row.get("name"))
            texts.append(row[key])
    return labels, texts

def _maybe_merge_lora_into_visual(model, lora_path: str):
    if not lora_path or not os.path.exists(lora_path):
        return
    sd = torch.load(lora_path, map_location="cpu")
    try:
        model.visual.load_state_dict(sd, strict=False)
    except Exception:
        model.load_state_dict(sd, strict=False)

def _crop(frame: np.ndarray, x1,y1,x2,y2) -> Image.Image:
    h,w = frame.shape[:2]
    x1 = max(0, min(w-1, x1)); x2 = max(0, min(w, x2))
    y1 = max(0, min(h-1, y1)); y2 = max(0, min(h, y2))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        crop = np.zeros((64,64,3), dtype=np.uint8)
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

def classify(config: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
    video = inputs.get("video_path")
    tracks = inputs.get("tracks", [])
    prompts_csv = config.get("prompts_csv")
    if not prompts_csv or not os.path.exists(prompts_csv):
        raise FileNotFoundError(f"prompts.csv not found: {prompts_csv}")

    labels, texts = _load_prompts_csv(prompts_csv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "ViT-H-14-quickgelu"
    pretrained = "dfn5b"
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
    _maybe_merge_lora_into_visual(model, config.get("lora_path",""))
    tokenizer = open_clip.get_tokenizer(model_name)
    with torch.no_grad():
        text = tokenizer(texts).to(device)
        text_features = model.encode_text(text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    wanted = set(t["frame_id"] for t in tracks)
    frames = grab_frames(video, wanted)

    out_rows = []
    bs = int(config.get("batch_size", 16))
    tracks_by_f = {}
    for t in tracks: tracks_by_f.setdefault(t["frame_id"], []).append(t)

    with torch.no_grad():
        for fid, items in tracks_by_f.items():
            frame = frames.get(fid)
            if frame is None:
                continue
            embs = []
            chunks = []
            for t in items:
                img = preprocess(_crop(frame, t["x1"], t["y1"], t["x2"], t["y2"])).unsqueeze(0)
                embs.append(img)
                chunks.append(t)
                if len(embs) == bs:
                    imgs = torch.cat(embs, dim=0).to(device)
                    image_features = model.encode_image(imgs)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    logits = 100.0 * image_features @ text_features.T
                    probs = logits.softmax(dim=-1).cpu().numpy()
                    for rec, p in zip(chunks, probs):
                        idx = int(p.argmax())
                        out_rows.append({**rec, "label": labels[idx], "label_conf": float(p[idx])})
                    embs, chunks = [], []
            if embs:
                imgs = torch.cat(embs, dim=0).to(device)
                image_features = model.encode_image(imgs)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = 100.0 * image_features @ text_features.T
                probs = logits.softmax(dim=-1).cpu().numpy()
                for rec, p in zip(chunks, probs):
                    idx = int(p.argmax())
                    out_rows.append({**rec, "label": labels[idx], "label_conf": float(p[idx])})

    out_csv = config.get("out_csv","runs/classified.csv")
    write_csv(out_csv, out_rows)
    return {**inputs, "classified": out_rows, "cls_impl": "openclip-vith14-dfn5b", "cls_csv": out_csv}
