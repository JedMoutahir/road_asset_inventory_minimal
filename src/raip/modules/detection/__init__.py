
from __future__ import annotations
from typing import Dict, Any
from raip.core.component import Component
from .yolov11 import detect as _detect

def build_detection(cfg: Dict[str, Any]):
    class Detect(Component):
        def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            return _detect(self.config, inputs)
    return Detect(cfg).run
