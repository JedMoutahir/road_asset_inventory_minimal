
from __future__ import annotations
from typing import Dict, Any
from raip.core.component import Component
from .kalman_lite import track as _track

def build_tracking(cfg: Dict[str, Any]):
    class Tracking(Component):
        def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            return _track(self.config, inputs)
    return Tracking(cfg).run
