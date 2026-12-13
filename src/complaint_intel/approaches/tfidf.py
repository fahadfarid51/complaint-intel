"""Classical baseline: TF-IDF + logistic regression.

Every advanced approach must beat this. If it can't, that is the finding.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from complaint_intel.approaches.base import Prediction


class TfidfClassifier:
    name = "tfidf_logreg"

    def __init__(self, max_features: int = 200_000, C: float = 4.0):
        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True),
            LogisticRegression(C=C, max_iter=2000, class_weight="balanced"),
        )

    def fit(self, texts, labels):
        self.pipe.fit(texts, labels)
        return self

    def predict(self, texts):
        proba = self.pipe.predict_proba(texts)
        classes = self.pipe.classes_
        idx = proba.argmax(axis=1)
        return [
            Prediction(label=str(classes[i]), confidence=float(p[i]), source=self.name)
            for i, p in zip(idx, proba)
        ]

    def predict_proba(self, texts) -> np.ndarray:
        return self.pipe.predict_proba(texts)
