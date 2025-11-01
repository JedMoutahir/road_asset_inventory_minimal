
from __future__ import annotations
from typing import Dict, Any
from raip.core.component import Component
from .clip_vith14_lora import classify as _classify

def build_classification(cfg: Dict[str, Any]):
    class Classification(Component):
        def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            return _classify(self.config, inputs)
    return Classification(cfg).run
