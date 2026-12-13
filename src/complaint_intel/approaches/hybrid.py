"""Approach 5: hybrid. The fine-tuned model decides; RAG handles what it is unsure about and supplies precedents.

Routing rule (threshold tuned on the validation set, never on test):
  confidence >= tau  -> keep the fine-tuned label (cheap, fast); still attach retrieved precedents for the analyst
  confidence <  tau  -> escalate to RAG + LLM, which sees similar past cases
"""

from __future__ import annotations

from complaint_intel.approaches.base import Prediction


class HybridClassifier:
    name = "hybrid_ft_rag"

    def __init__(self, finetuned, rag, threshold: float = 0.8, attach_precedents: bool = True):
        self.ft, self.rag, self.threshold = finetuned, rag, threshold
        self.attach_precedents = attach_precedents
        self.last_escalation_rate = 0.0

    def fit(self, texts, labels):
        self.ft.fit(texts, labels)
        self.rag.fit(texts, labels)
        return self

    def predict(self, texts):
        first = self.ft.predict(texts)
        unsure = [i for i, p in enumerate(first) if p.confidence < self.threshold]
        escalated = self.rag.predict([texts[i] for i in unsure]) if unsure else []
        out: list[Prediction] = list(first)
        for i, p in zip(unsure, escalated):
            p.source = f"{self.name}:rag"
            out[i] = p
        if self.attach_precedents:
            for i, p in enumerate(out):
                if not p.evidence:
                    p.evidence = [
                        {k: h[k] for k in ("complaint_id", "label", "company_response", "similarity") if k in h}
                        for h in self.rag.retrieve(texts[i])[:3]
                    ]
                if p.source == self.ft.name:
                    p.source = f"{self.name}:ft"
        self.last_escalation_rate = len(unsure) / max(len(texts), 1)
        return out


def tune_threshold(confidences, correct, target_precision: float = 0.95) -> float:
    """Lowest threshold whose accepted predictions reach the target precision (computed on validation)."""
    pairs = sorted(zip(confidences, correct), key=lambda x: -x[0])
    best, hits = 1.0, 0
    for n, (c, ok) in enumerate(pairs, start=1):
        hits += int(ok)
        if hits / n >= target_precision:
            best = c
    return float(best)
