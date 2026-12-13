"""Approach 4: the fine-tuned small model (trained by complaint_intel.training.train_classifier)."""

from __future__ import annotations

from complaint_intel.approaches.base import Prediction


class FineTunedClassifier:
    name = "finetuned_roberta"

    def __init__(self, model_dir: str, batch_size: int = 64, max_length: int = 256, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.id2label = self.model.config.id2label
        self.batch_size, self.max_length = batch_size, max_length

    def fit(self, texts, labels):
        return self   # trained offline by train_classifier.py

    def predict_proba(self, texts):
        import numpy as np

        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok(texts[i : i + self.batch_size], truncation=True, max_length=self.max_length,
                               padding=True, return_tensors="pt").to(self.device)
                out.append(self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().numpy())
        return np.concatenate(out)

    def predict(self, texts):
        proba = self.predict_proba(texts)
        return [
            Prediction(self.id2label[int(p.argmax())], float(p.max()), source=self.name)
            for p in proba
        ]
