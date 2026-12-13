"""Why do both models stall at ~81%? Error analysis on the full out-of-time test set.

    python -m complaint_intel.evaluation.error_analysis

Questions it answers (written to results/error_analysis.json and results/error_analysis.md):
  1. Which product pairs get confused, and how concentrated are the errors?
  2. Do TF-IDF and fine-tuned RoBERTa fail on the SAME complaints, choosing the SAME wrong label?
     (Two very different models agreeing on a "wrong" answer points at the label, not the model.)
  3. Is the true label usually the model's second choice (top-2 accuracy)?
  4. Label consistency: for misclassified complaints, does a near-identical training complaint (TF-IDF cosine >= 0.9)
     carry the label the model predicted rather than the official one? If so, the training data itself files the
     same text under different products, which caps any classifier.
  5. Real examples for the top confusions (public CFPB narratives, already de-identified with XXXX).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from complaint_intel.config import load_config, resolve
from complaint_intel.data.prepare import load_split


def nearest_train_neighbours(vectorizer, train_texts, query_texts, chunk: int = 256):
    """Cosine similarity of each query to its nearest training complaint (TF-IDF space, L2-normalised)."""
    X = vectorizer.transform(train_texts)
    Q = vectorizer.transform(query_texts)
    best_sim = np.zeros(Q.shape[0])
    best_idx = np.zeros(Q.shape[0], dtype=int)
    for i in range(0, Q.shape[0], chunk):
        sims = (Q[i:i + chunk] @ X.T).toarray()
        best_idx[i:i + chunk] = sims.argmax(axis=1)
        best_sim[i:i + chunk] = sims.max(axis=1)
    return best_sim, best_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--sim", type=float, default=0.9, help="near-duplicate cosine threshold")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = cfg.data.seed

    test = load_split("test", cfg)
    meta = json.loads((resolve(cfg.data.processed_dir) / "meta.json").read_text())
    labels = meta["labels"]
    test = test[test["label"].isin(labels)].reset_index(drop=True)
    train = load_split("train", cfg)
    cap = cfg.rag.max_index_rows
    if len(train) > cap:                      # same sample the benchmark fits TF-IDF on
        train = train.sample(n=cap, random_state=seed)
    train = train.reset_index(drop=True)
    texts, y = test["narrative"].tolist(), np.array(test["label"].tolist())
    print(f"test {len(test):,} | train sample {len(train):,}")

    from complaint_intel.approaches.finetuned import FineTunedClassifier
    from complaint_intel.approaches.tfidf import TfidfClassifier

    ft = FineTunedClassifier(str(resolve(cfg.finetune.output_dir)), max_length=cfg.finetune.max_length)
    proba = ft.predict_proba(texts)
    id2label = ft.id2label
    order = np.argsort(-proba, axis=1)
    rob = np.array([id2label[int(i)] for i in order[:, 0]])
    rob2 = np.array([id2label[int(i)] for i in order[:, 1]])
    print("roberta done")

    tf = TfidfClassifier().fit(train["narrative"].tolist(), train["label"].tolist())
    tfp = np.array([p.label for p in tf.predict(texts)])
    print("tfidf done")

    rob_wrong, tf_wrong = rob != y, tfp != y
    both = rob_wrong & tf_wrong
    overlap = {
        "test_rows": int(len(y)),
        "roberta_accuracy": float((~rob_wrong).mean()),
        "tfidf_accuracy": float((~tf_wrong).mean()),
        "roberta_top2_accuracy": float(((rob == y) | (rob2 == y)).mean()),
        "both_wrong_share_of_test": float(both.mean()),
        "share_of_roberta_errors_tfidf_also_gets_wrong": float(both.sum() / max(rob_wrong.sum(), 1)),
        "share_of_shared_errors_with_same_wrong_label": float((rob[both] == tfp[both]).mean()) if both.any() else None,
        "only_roberta_wrong": int((rob_wrong & ~tf_wrong).sum()),
        "only_tfidf_wrong": int((tf_wrong & ~rob_wrong).sum()),
    }

    pairs = Counter((t, p) for t, p in zip(y[rob_wrong], rob[rob_wrong]))
    n_err = int(rob_wrong.sum())
    top_pairs = [{"true": t, "predicted": p, "count": c, "share_of_errors": c / n_err} for (t, p), c in pairs.most_common(10)]

    # Label consistency via near-duplicates in training data
    vec = tf.pipe.named_steps["tfidfvectorizer"]
    err_idx = np.where(rob_wrong)[0]
    ok_idx = np.where(~rob_wrong)[0]
    rng = np.random.default_rng(seed)
    ok_sample = rng.choice(ok_idx, size=min(len(ok_idx), len(err_idx)), replace=False)
    train_labels = train["label"].to_numpy()

    def neighbour_stats(idx, predicted):
        sims, nn = nearest_train_neighbours(vec, train["narrative"].tolist(), [texts[i] for i in idx])
        near = sims >= args.sim
        nl = train_labels[nn[near]]
        return {
            "n": int(len(idx)),
            "share_with_near_duplicate_in_train": float(near.mean()),
            "near_duplicate_has_official_label": float((nl == y[idx][near]).mean()) if near.any() else None,
            "near_duplicate_has_model_label": float((nl == predicted[idx][near]).mean()) if near.any() else None,
        }

    consistency = {"threshold_cosine": args.sim,
                   "misclassified": neighbour_stats(err_idx, rob),
                   "correct_sample": neighbour_stats(ok_sample, rob)}
    print("neighbour stats done")

    examples = []
    for pair in top_pairs[:3]:
        m = np.where((y == pair["true"]) & (rob == pair["predicted"]))[0][:2]
        for i in m:
            examples.append({"complaint_id": str(test.loc[i, "complaint_id"]) if "complaint_id" in test else None,
                             "official_product": pair["true"], "roberta_predicted": pair["predicted"],
                             "issue": str(test.loc[i, "issue"]), "excerpt": texts[i][:300]})

    report = classification_report(y, rob, labels=labels, output_dict=True, zero_division=0)
    per_class = [{"product": l, "f1": report[l]["f1-score"], "precision": report[l]["precision"],
                  "recall": report[l]["recall"], "test_support": int(report[l]["support"])} for l in labels]
    cm = confusion_matrix(y, rob, labels=labels).tolist()

    out = {"model_agreement": overlap, "top_confusions": top_pairs, "label_consistency": consistency,
           "per_class_roberta": per_class, "confusion_matrix": {"labels": labels, "rows_true_cols_pred": cm},
           "examples": examples}
    res = resolve(cfg.evaluation.results_dir)
    (res / "error_analysis.json").write_text(json.dumps(out, indent=2))

    md = ["# Error analysis (fine-tuned RoBERTa vs TF-IDF, full out-of-time test set)", "",
          "## Do the two models fail on the same complaints?", "", "| Metric | Value |", "|---|---|"]
    md += [f"| {k.replace('_', ' ')} | {v:.3f} |" if isinstance(v, float) else f"| {k.replace('_', ' ')} | {v} |"
           for k, v in overlap.items()]
    md += ["", "## Most frequent confusions (RoBERTa)", "", "| Official product | Predicted | Count | Share of errors |",
           "|---|---|---|---|"]
    md += [f"| {p['true']} | {p['predicted']} | {p['count']} | {p['share_of_errors']:.1%} |" for p in top_pairs]
    c = consistency
    md += ["", f"## Label consistency: nearest training complaint with cosine ≥ {args.sim}", "",
           "| Group | n | Has near-duplicate in train | ...with the official label | ...with the model's label |",
           "|---|---|---|---|---|"]
    for name, s in (("Misclassified", c["misclassified"]), ("Correct (same-size sample)", c["correct_sample"])):
        fmt = lambda v: "–" if v is None else f"{v:.1%}"
        md.append(f"| {name} | {s['n']} | {fmt(s['share_with_near_duplicate_in_train'])} | "
                  f"{fmt(s['near_duplicate_has_official_label'])} | {fmt(s['near_duplicate_has_model_label'])} |")
    md += ["", "## Per-product F1 (RoBERTa)", "", "| Product | F1 | Precision | Recall | Test rows |", "|---|---|---|---|---|"]
    md += [f"| {r['product']} | {r['f1']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['test_support']} |" for r in per_class]
    md += ["", "## Examples of the top confusions", ""]
    md += [f"- **Official:** {e['official_product']} · **Predicted:** {e['roberta_predicted']} · issue: {e['issue']}  \n"
           f"  > {e['excerpt']}…" for e in examples]
    (res / "error_analysis.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"model_agreement": overlap, "top_confusions": top_pairs[:5], "label_consistency": consistency}, indent=2))


if __name__ == "__main__":
    main()
