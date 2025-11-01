
from __future__ import annotations
from typing import Dict, Any
from raip.utils.io import write_json

def do_export(config: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
    out_json = config.get("out_json","runs/out.json")
    write_json(out_json, {
        "det_impl": inputs.get("det_impl"),
        "trk_impl": inputs.get("trk_impl"),
        "cls_impl": inputs.get("cls_impl"),
        "loc_impl": inputs.get("loc_impl"),
        "counts": {
            "detections": len(inputs.get("detections",[])),
            "tracks": len(inputs.get("tracks",[])),
            "classified": len(inputs.get("classified",[])),
            "geopoints": len(inputs.get("geopoints",[])),
        },
        "artifacts": {
            "dets_csv": inputs.get("dets_csv"),
            "cls_csv": inputs.get("cls_csv"),
            "geojson": inputs.get("geojson")
        }
    })
    return {"status":"ok", "out_json": out_json}
