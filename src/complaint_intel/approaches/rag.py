"""Approach 3: retrieval-augmented classification.

For each new complaint, retrieve the k most similar *past, labelled* complaints and give them to the LLM
as precedents. Knowledge lives in the index, not the weights, so adding new cases needs no retraining,
and every decision can cite the cases it relied on.
"""

from __future__ import annotations

import numpy as np

from complaint_intel.approaches.base import Prediction
from complaint_intel.approaches.llm_client import LLMClient, parse_label
from complaint_intel.approaches.prompting import SYSTEM, build_prompt


class Embedder:
    """Sentence-transformers embeddings, or TF-IDF (sparse -> dense via SVD) when offline."""

    def __init__(self, model_name: str | None = None, offline: bool = False):
        self.offline = offline or model_name is None
        if not self.offline:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name)
        else:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.pipeline import make_pipeline

            self.model = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=1), TruncatedSVD(64, random_state=0))
            self._fitted = False

    def encode(self, texts: list[str], fit: bool = False) -> np.ndarray:
        if self.offline:
            if fit or not self._fitted:
                n_comp = min(64, max(2, len(texts) - 1))
                self.model.set_params(truncatedsvd__n_components=n_comp)
                vecs = self.model.fit_transform(texts)
                self._fitted = True
            else:
                vecs = self.model.transform(texts)
        else:
            vecs = self.model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=len(texts) > 1000)
        vecs = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.clip(norms, 1e-9, None)


class VectorIndex:
    """Exact cosine search with numpy (fine up to a few hundred thousand rows; swap for FAISS beyond)."""

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.vecs: np.ndarray | None = None
        self.records: list[dict] = []

    def build(self, records: list[dict], text_key: str = "narrative"):
        self.records = records
        self.vecs = self.embedder.encode([r[text_key] for r in records], fit=True).astype(np.float16)
        return self

    def search(self, query: str, k: int) -> list[dict]:
        q = self.embedder.encode([query])[0].astype(np.float32)
        sims = self.vecs.astype(np.float32) @ q
        top = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        top = top[np.argsort(-sims[top])]
        return [{**self.records[i], "similarity": float(sims[i])} for i in top]

    def save(self, path):
        import pickle
        from pathlib import Path

        Path(path).mkdir(parents=True, exist_ok=True)
        np.save(Path(path) / "vecs.npy", self.vecs)
        with open(Path(path) / "records.pkl", "wb") as f:
            pickle.dump(self.records, f)

    def load(self, path):
        import pickle
        from pathlib import Path

        self.vecs = np.load(Path(path) / "vecs.npy")
        with open(Path(path) / "records.pkl", "rb") as f:
            self.records = pickle.load(f)
        return self


class RAGClassifier:
    name = "rag_llm"

    def __init__(self, client: LLMClient, index: VectorIndex, k: int = 10):
        self.client, self.index, self.k = client, index, k
        self.labels: list[str] = []

    def fit(self, texts, labels):
        self.labels = sorted(set(labels))
        if self.index.vecs is None:
            self.index.build([{"narrative": t, "label": l} for t, l in zip(texts, labels)])
        return self

    def retrieve(self, text: str) -> list[dict]:
        return self.index.search(text, self.k)

    def predict(self, texts):
        out = []
        for t in texts:
            hits = self.retrieve(t)
            examples = [(h["narrative"], h["label"]) for h in hits]
            r = self.client.complete(SYSTEM, build_prompt(t, self.labels, examples))
            label, conf = parse_label(r.text, self.labels)
            evidence = [
                {k: h[k] for k in ("complaint_id", "label", "company_response", "similarity") if k in h}
                for h in hits
            ]
            out.append(Prediction(label, conf, evidence, r.input_tokens, r.output_tokens, source=self.name))
        return out
