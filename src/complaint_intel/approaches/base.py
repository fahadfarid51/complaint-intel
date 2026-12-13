"""Common interface so every approach is benchmarked identically."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Prediction:
    label: str
    confidence: float                         # 0..1; used for coverage@precision and calibration
    evidence: list[dict] = field(default_factory=list)   # e.g. retrieved precedent complaints
    input_tokens: int = 0
    output_tokens: int = 0
    source: str = ""                          # which approach produced it (useful for the hybrid)


class Classifier(Protocol):
    name: str

    def fit(self, texts: list[str], labels: list[str]) -> "Classifier": ...

    def predict(self, texts: list[str]) -> list[Prediction]: ...
