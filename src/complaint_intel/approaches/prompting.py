"""Approaches 1 and 2: zero-shot and few-shot prompting of a large LLM. Model weights never change."""

from __future__ import annotations

import random

from complaint_intel.approaches.base import Prediction
from complaint_intel.approaches.llm_client import LLMClient, parse_label

SYSTEM = (
    "You triage consumer complaints about financial products for a bank's complaints team. "
    "Choose exactly one label from the allowed list. Reply with JSON only: "
    '{"label": "<one allowed label>", "confidence": <number between 0 and 1>}'
)


def _label_block(labels: list[str]) -> str:
    return "ALLOWED LABELS:\n" + "\n".join(f"- {l}" for l in labels)


def _example_block(examples: list[tuple[str, str]], max_chars: int = 600) -> str:
    if not examples:
        return ""
    lines = ["LABELLED EXAMPLES:"]
    for text, label in examples:
        lines.append(f"Complaint: {text[:max_chars]}\nLabel: {label}\n")
    return "\n".join(lines)


def build_prompt(text: str, labels: list[str], examples: list[tuple[str, str]] | None = None) -> str:
    parts = [_label_block(labels), _example_block(examples or []), f"COMPLAINT:\n{text}"]
    return "\n\n".join(p for p in parts if p)


class ZeroShotLLM:
    name = "zero_shot_llm"

    def __init__(self, client: LLMClient):
        self.client = client
        self.labels: list[str] = []

    def fit(self, texts, labels):
        self.labels = sorted(set(labels))   # only the label names are used; no training
        return self

    def _examples_for(self, text: str) -> list[tuple[str, str]]:
        return []

    def predict(self, texts):
        out = []
        for t in texts:
            r = self.client.complete(SYSTEM, build_prompt(t, self.labels, self._examples_for(t)))
            label, conf = parse_label(r.text, self.labels)
            out.append(Prediction(label, conf, input_tokens=r.input_tokens, output_tokens=r.output_tokens, source=self.name))
        return out


class FewShotLLM(ZeroShotLLM):
    """Fixed examples (one per label, up to `per_label`), the same for every complaint."""

    name = "few_shot_llm"

    def __init__(self, client: LLMClient, per_label: int = 1, seed: int = 42):
        super().__init__(client)
        self.per_label, self.seed = per_label, seed
        self.examples: list[tuple[str, str]] = []

    def fit(self, texts, labels):
        super().fit(texts, labels)
        rng = random.Random(self.seed)
        by_label: dict[str, list[str]] = {}
        for t, l in zip(texts, labels):
            by_label.setdefault(l, []).append(t)
        for l in self.labels:
            pool = by_label[l]
            for t in rng.sample(pool, min(self.per_label, len(pool))):
                self.examples.append((t, l))
        return self

    def _examples_for(self, text):
        return self.examples
