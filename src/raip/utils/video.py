
from __future__ import annotations
import os
from typing import Dict, Iterator, Tuple, Set
import numpy as np
import cv2

def iter_frames(video_path: str, wanted_ids: Set[int] | None = None) -> Iterator[Tuple[int, np.ndarray]]:
    if not video_path or not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    cap = cv2.VideoCapture(video_path)
    fid = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if wanted_ids is None or fid in wanted_ids:
            yield fid, frame
        fid += 1
    cap.release()

def grab_frames(video_path: str, ids: Set[int]) -> Dict[int, np.ndarray]:
    buf = {}
    for fid, frame in iter_frames(video_path, ids):
        buf[fid] = frame
    return buf
