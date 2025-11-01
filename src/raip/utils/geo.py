
from __future__ import annotations
from pathlib import Path
import json

def write_geojson_points(path: str, features: list[dict]):
    obj = {"type":"FeatureCollection", "features": features}
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
