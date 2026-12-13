"""One shared service layer, used by both the MCP server and the A2A agents.

It loads the best available component for each capability:
  triage   : fine-tuned model if models/classifier exists, else TF-IDF baseline
  precedent: saved RAG index if present, else an index built on the fly
  risk     : models/outcome_model.joblib if present, else a keyword heuristic (clearly marked)
  extract  : LoRA student if present, else the LLM with the schema prompt

Demo mode (COMPLAINT_INTEL_DEMO=1) trains small offline stand-ins on bundled sample rows so the MCP server,
agents and tests run without downloads, GPUs or API keys. Demo outputs are labelled "demo".
"""

from __future__ import annotations

import json
import os
import threading
from functools import cached_property

import pandas as pd

from complaint_intel.config import load_config, resolve
from complaint_intel.training.extraction_schema import REGULATIONS

REG_KEYWORDS = {
    "FCRA": ["fair credit reporting", "fcra", "1681"],
    "FDCPA": ["fair debt collection", "fdcpa", "1692"],
    "TILA": ["truth in lending", "tila"],
    "RESPA": ["respa", "real estate settlement"],
    "EFTA": ["electronic fund transfer", "efta", "regulation e", "reg e"],
    "ECOA": ["equal credit opportunity", "ecoa"],
    "FCBA": ["fair credit billing", "fcba"],
    "UDAAP": ["udaap", "unfair", "deceptive", "abusive"],
}


def regulatory_flags(text: str) -> list[str]:
    t = text.lower()
    return [reg for reg, kws in REG_KEYWORDS.items() if reg in REGULATIONS and any(k in t for k in kws)]


class ComplaintService:
    def __init__(self, config_path: str | None = None, demo: bool | None = None):
        self.cfg = load_config(config_path)
        self.demo = demo if demo is not None else os.environ.get("COMPLAINT_INTEL_DEMO") == "1"
        self._lock = threading.RLock()   # agents call the service from parallel threads

    def warm(self) -> "ComplaintService":
        """Load models and index up front (avoids parallel first calls racing to build them)."""
        with self._lock:
            _ = self.history, self.classifier, self.index, self.risk_model
        return self

    # ---------- data ----------
    @cached_property
    def history(self) -> pd.DataFrame:
        """Past complaints used for precedents and trends (train + val; test stays unseen)."""
        if self.demo:
            from complaint_intel.demo_data import demo_frame

            return demo_frame()
        from complaint_intel.data.prepare import load_split

        df = pd.concat([load_split("train", self.cfg), load_split("val", self.cfg)], ignore_index=True)
        cap = self.cfg.rag.max_index_rows
        return df.sample(n=cap, random_state=self.cfg.data.seed) if len(df) > cap else df

    # ---------- triage ----------
    @cached_property
    def classifier(self):
        ft_dir = resolve(self.cfg.finetune.output_dir)
        if not self.demo and (ft_dir / "config.json").exists():
            from complaint_intel.approaches.finetuned import FineTunedClassifier

            return FineTunedClassifier(str(ft_dir), max_length=self.cfg.finetune.max_length)
        from complaint_intel.approaches.tfidf import TfidfClassifier

        h = self.history
        return TfidfClassifier().fit(h["narrative"].tolist(), h["label"].tolist())

    def triage(self, text: str) -> dict:
        p = self.classifier.predict([text])[0]
        tau = self.cfg.hybrid.confidence_threshold
        return {
            "label": p.label,
            "label_field": self.cfg.data.label_field,
            "confidence": round(p.confidence, 4),
            "route": "auto" if p.confidence >= tau else "human_review",
            "threshold": tau,
            "model": getattr(self.classifier, "name", "unknown") + (" (demo)" if self.demo else ""),
        }

    # ---------- precedents (RAG retrieval) ----------
    @cached_property
    def index(self):
        from complaint_intel.approaches.rag import Embedder, VectorIndex

        index_dir = resolve(self.cfg.rag.index_dir)
        if not self.demo and (index_dir / "vecs.npy").exists():
            return VectorIndex(Embedder(self.cfg.rag.embedding_model)).load(index_dir)
        emb = Embedder(None if self.demo else self.cfg.rag.embedding_model, offline=self.demo)
        cols = [c for c in ("complaint_id", "narrative", "label", "product", "issue", "company", "company_response",
                            "date_received") if c in self.history.columns]
        records = self.history[cols].astype({"date_received": str} if "date_received" in cols else {}).to_dict("records")
        return VectorIndex(emb).build(records)

    def similar_cases(self, text: str, k: int = 5) -> list[dict]:
        hits = self.index.search(text, k)
        keep = ("complaint_id", "date_received", "product", "issue", "company", "company_response", "similarity")
        out = []
        for h in hits:
            rec = {key: h[key] for key in keep if key in h}
            rec["excerpt"] = h["narrative"][:300]
            out.append(rec)
        return out

    def precedent_summary(self, text: str, k: int = 10) -> dict:
        hits = self.similar_cases(text, k)
        outcomes = pd.Series([h.get("company_response", "unknown") for h in hits]).value_counts().to_dict()
        return {"k": len(hits), "outcomes_of_similar_cases": outcomes, "cases": hits}

    # ---------- outcome risk ----------
    @cached_property
    def risk_model(self):
        path = resolve("models/outcome_model.joblib")
        if not self.demo and path.exists():
            import joblib

            return joblib.load(path)
        return None

    def risk(self, text: str, product: str = "unknown", issue: str = "unknown", company: str = "unknown",
             submitted_via: str = "Web", state: str = "unknown") -> dict:
        flags = regulatory_flags(text)
        if self.risk_model is not None:
            row = pd.DataFrame([{"narrative": text, "product": product, "issue": issue, "company": company,
                                 "submitted_via": submitted_via, "state": state}])
            p = float(self.risk_model.predict_proba(row)[0, 1])
            method = "calibrated_outcome_model"
        else:
            # Transparent fallback: share of similar past cases that ended in monetary relief.
            prec = self.precedent_summary(text, 10)
            relief = prec["outcomes_of_similar_cases"].get("Closed with monetary relief", 0)
            p = relief / max(prec["k"], 1)
            method = "precedent_rate" + (" (demo)" if self.demo else "")
        level = "high" if p >= 0.4 or len(flags) >= 2 else "medium" if p >= 0.15 or flags else "low"
        return {"p_monetary_relief": round(p, 4), "regulatory_flags": flags, "priority": level, "method": method}

    # ---------- fact extraction ----------
    def extract(self, text: str) -> dict:
        from complaint_intel.training.extraction_schema import SYSTEM, build_prompt, parse

        adapter = resolve(self.cfg.extractor.output_dir)
        if not self.demo and (adapter / "adapter_config.json").exists():
            from complaint_intel.evaluation.eval_extractor import Student

            if not hasattr(self, "_student"):
                self._student = Student(self.cfg.extractor.student_model, str(adapter))
            raw, _, _ = self._student(text)
            facts, method = parse(raw), "lora_student"
        else:
            from complaint_intel.approaches.llm_client import LLMClient

            llm_cfg = dict(self.cfg.llm)
            if self.demo:
                llm_cfg["provider"] = "dummy"
            r = LLMClient(llm_cfg).complete(SYSTEM, build_prompt(text))
            facts, method = parse(r.text), f"llm:{llm_cfg['provider']}"
        return {"facts": facts, "method": method}

    # ---------- trends ----------
    def company_trends(self, company: str, months: int = 12) -> dict:
        h = self.history
        sub = h[h["company"].astype(str).str.lower() == company.lower()] if "company" in h else h.iloc[0:0]
        if sub.empty:
            return {"company": company, "complaints": 0, "note": "no complaints for this company in the indexed history"}
        sub = sub.copy()
        sub["month"] = pd.to_datetime(sub["date_received"]).dt.to_period("M").astype(str)
        monthly = sub.groupby("month").size().tail(months).to_dict()
        resp = sub["company_response"].astype(str) if "company_response" in sub else pd.Series(dtype=str)
        return {
            "company": company,
            "complaints": int(len(sub)),
            "monthly_counts": monthly,
            "top_issues": sub["issue"].value_counts().head(5).to_dict(),
            "monetary_relief_rate": float((resp == "Closed with monetary relief").mean()) if len(resp) else None,
            "timely_response_rate": float((sub["timely_response"].astype(str) == "Yes").mean())
            if "timely_response" in sub else None,
        }

    def info(self) -> dict:
        return {"demo": self.demo, "history_rows": int(len(self.history)), "label_field": self.cfg.data.label_field,
                "labels": sorted(self.history["label"].unique().tolist())}


_SERVICE: ComplaintService | None = None


_SERVICE_LOCK = threading.Lock()


def get_service() -> ComplaintService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = ComplaintService().warm()
    return _SERVICE


def to_json(obj) -> str:
    return json.dumps(obj, indent=2, default=str)
