"""Outcome-risk model: probability that a complaint ends in monetary relief for the consumer.

    python -m complaint_intel.risk.outcome_model

Target   : company_response == "Closed with monetary relief"
Features : narrative text (TF-IDF -> SVD) + product, issue, company, channel, state (one-hot, rare -> other)
Model    : logistic regression with isotonic calibration (scores must mean what they say: a 0.3 should be
           right ~30% of the time, because the Risk Agent turns them into priorities)
Eval     : out-of-time on the test period - ROC-AUC, PR-AUC, Brier score, calibration table, PSI of scores
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from complaint_intel.config import load_config, resolve
from complaint_intel.data.prepare import load_split

TARGET_VALUE = "Closed with monetary relief"
CATEGORICAL = ["product", "issue", "company", "submitted_via", "state"]


def make_target(df: pd.DataFrame) -> pd.Series:
    return (df["company_response"].astype(str).str.strip() == TARGET_VALUE).astype(int)


def usable(df: pd.DataFrame) -> pd.DataFrame:
    """Drop complaints still open ("In progress") - their outcome is unknown, not negative."""
    resp = df["company_response"].astype(str).str.strip()
    return df[(resp != "") & (~resp.str.lower().str.contains("in progress"))].copy()


def build_model(svd_dims: int = 128) -> object:
    features = ColumnTransformer([
        ("text", make_pipeline(TfidfVectorizer(min_df=3, max_features=100_000, sublinear_tf=True, ngram_range=(1, 2)),
                               TruncatedSVD(svd_dims, random_state=0)), "narrative"),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), [c for c in CATEGORICAL]),
    ])
    base = make_pipeline(features, LogisticRegression(max_iter=2000, C=1.0))
    return CalibratedClassifierCV(base, method="isotonic", cv=3)


def calibration_table(y, p, bins: int = 10) -> list[dict]:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi)
        if m.any():
            rows.append({"score_from": float(lo), "score_to": float(hi), "n": int(m.sum()),
                         "mean_score": float(p[m].mean()), "actual_rate": float(y[m].mean())})
    return rows


def score_psi(train_scores, test_scores, bins: int = 10) -> float:
    edges = np.unique(np.quantile(train_scores, np.linspace(0, 1, bins + 1)))
    e = np.histogram(train_scores, edges)[0] / len(train_scores) + 1e-6
    a = np.histogram(np.clip(test_scores, edges[0], edges[-1]), edges)[0] / len(test_scores) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--max_train", type=int, default=300_000)
    ap.add_argument("--svd_dims", type=int, default=128)
    args = ap.parse_args()
    cfg = load_config(args.config)

    train, test = usable(load_split("train", cfg)), usable(load_split("test", cfg))
    if len(train) > args.max_train:
        train = train.sample(n=args.max_train, random_state=cfg.data.seed)
    for df in (train, test):
        for c in CATEGORICAL:
            df[c] = df[c].fillna("unknown").astype(str) if c in df else "unknown"

    y_tr, y_te = make_target(train).values, make_target(test).values
    print(f"train {len(train):,} (relief rate {y_tr.mean():.3f}) | test {len(test):,} (relief rate {y_te.mean():.3f})")

    model = build_model(args.svd_dims).fit(train[["narrative"] + CATEGORICAL], y_tr)
    p_tr = model.predict_proba(train[["narrative"] + CATEGORICAL])[:, 1]
    p_te = model.predict_proba(test[["narrative"] + CATEGORICAL])[:, 1]

    report = {
        "target": TARGET_VALUE,
        "test_roc_auc": float(roc_auc_score(y_te, p_te)),
        "test_pr_auc": float(average_precision_score(y_te, p_te)),
        "test_base_rate": float(y_te.mean()),
        "test_brier": float(brier_score_loss(y_te, p_te)),
        "score_psi_train_vs_test": score_psi(p_tr, p_te),
        "calibration_test": calibration_table(y_te, p_te),
    }
    out = resolve("models/outcome_model.joblib")
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    res = resolve(cfg.evaluation.results_dir) / "outcome_model.json"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "calibration_test"}, indent=2))


if __name__ == "__main__":
    main()
