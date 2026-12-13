"""Metrics used across the benchmark. Pure numpy/sklearn so they are unit-tested in CI."""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def rare_class_f1(y_true, y_pred, train_counts: dict, bottom_frac: float = 0.25) -> float:
    """Macro-F1 over the rarest classes (by training frequency). Where few-shot and RAG often differ most."""
    present = [l for l in set(y_true) if l in train_counts]
    if not present:
        return float("nan")
    present.sort(key=lambda l: train_counts[l])
    rare = present[: max(1, int(len(present) * bottom_frac))]
    return float(f1_score(y_true, y_pred, labels=rare, average="macro", zero_division=0))


def expected_calibration_error(confidences, correct, n_bins: int = 10) -> float:
    """ECE: average gap between stated confidence and actual accuracy. 0 = perfectly calibrated."""
    conf = np.asarray(confidences, dtype=float)
    ok = np.asarray(correct, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(ok[mask].mean() - conf[mask].mean())
    return float(ece)


def coverage_at_precision(confidences, correct, target: float = 0.95) -> dict:
    """Largest share of traffic that can be auto-routed while precision on that share stays >= target.

    This is the business metric: "how much work comes off the analysts' desk without lowering quality".
    """
    order = np.argsort(-np.asarray(confidences, dtype=float))
    ok = np.asarray(correct, dtype=float)[order]
    precision = np.cumsum(ok) / np.arange(1, len(ok) + 1)
    valid = np.where(precision >= target)[0]
    if len(valid) == 0:
        return {"coverage": 0.0, "threshold": None}
    n = valid.max() + 1
    return {"coverage": float(n / len(ok)), "threshold": float(np.asarray(confidences)[order][n - 1])}


def population_stability_index(expected, actual, eps: float = 1e-6) -> float:
    """PSI between two label distributions (e.g. predicted labels in train period vs newest month).

    Rule of thumb used in credit-risk monitoring: < 0.1 stable, 0.1-0.25 watch, > 0.25 significant shift.
    """
    e, a = Counter(expected), Counter(actual)
    cats = set(e) | set(a)
    ne, na = sum(e.values()), sum(a.values())
    psi = 0.0
    for c in cats:
        pe = e[c] / ne + eps
        pa = a[c] / na + eps
        psi += (pa - pe) * np.log(pa / pe)
    return float(psi)


def latency_summary(seconds: list[float]) -> dict:
    s = np.asarray(seconds, dtype=float)
    return {"p50_ms": float(np.percentile(s, 50) * 1000), "p95_ms": float(np.percentile(s, 95) * 1000)}
