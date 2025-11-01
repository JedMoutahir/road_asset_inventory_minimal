
from __future__ import annotations
from typing import Dict, Any
from raip.core.component import Component
from .moge2_bridge import localize as _localize

def build_localization(cfg: Dict[str, Any]):
    class Localization(Component):
        def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            return _localize(self.config, inputs)
    return Localization(cfg).run
