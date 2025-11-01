
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict, Any

class Component(ABC):
    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config

    @abstractmethod
    def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError
