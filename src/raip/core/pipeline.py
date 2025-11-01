
from __future__ import annotations
from typing import Dict, Any, Callable, List

class Pipeline:
    def __init__(self, steps: List[Callable[[Dict[str, Any]], Dict[str, Any]]]):
        self.steps = steps

    def __call__(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        state = inputs
        for step in self.steps:
            state = step(state)
        return state
