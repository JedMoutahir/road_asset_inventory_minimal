
from __future__ import annotations
from typing import Dict, Any
from raip.core.component import Component
from .artifact_writer import do_export as _export

def build_export(cfg: Dict[str, Any]):
    class Export(Component):
        def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            return _export(self.config, inputs)
    return Export(cfg).run
