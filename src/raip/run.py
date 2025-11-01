
from __future__ import annotations
import argparse, json
from pathlib import Path
from raip.core.pipeline import Pipeline
from raip.modules.detection import build_detection
from raip.modules.tracking import build_tracking
from raip.modules.classification import build_classification
from raip.modules.localization import build_localization
from raip.modules.export import build_export

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    steps = [
        build_detection(cfg["modules"]["detection"]),
        build_tracking(cfg["modules"]["tracking"]),
        build_classification(cfg["modules"]["classification"]),
        build_localization(cfg["modules"]["localization"]),
        build_export(cfg["modules"]["export"]),
    ]
    pipe = Pipeline(steps)
    out = pipe(cfg.get("inputs", {}))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
