"""The head-to-head: every approach, same task, same out-of-time test sample.

    python -m complaint_intel.evaluation.run_benchmark --approaches tfidf zero_shot few_shot rag finetuned hybrid
    python -m complaint_intel.evaluation.run_benchmark --approaches tfidf --limit 200    # quick check

Writes results/benchmark.json and results/benchmark.md (the table that goes in the README).
"""

from __future__ import annotations

import argparse
import json
import time

from complaint_intel.config import load_config, resolve
from complaint_intel.data.prepare import load_split
from complaint_intel.evaluation.metrics import (classification_metrics, coverage_at_precision,
                                                expected_calibration_error, latency_summary, rare_class_f1)

ALL = ["tfidf", "zero_shot", "few_shot", "rag", "finetuned", "hybrid"]


def build(name, cfg, train_texts, train_labels, cache):
    from complaint_intel.approaches.llm_client import LLMClient

    if name == "tfidf":
        from complaint_intel.approaches.tfidf import TfidfClassifier

        return TfidfClassifier().fit(train_texts, train_labels)

    if "llm" not in cache:
        cache["llm"] = LLMClient(cfg.llm)
    client = cache["llm"]
    if name == "zero_shot":
        from complaint_intel.approaches.prompting import ZeroShotLLM

        return ZeroShotLLM(client).fit(train_texts, train_labels)
    if name == "few_shot":
        from complaint_intel.approaches.prompting import FewShotLLM

        return FewShotLLM(client, per_label=1, seed=cfg.data.seed).fit(train_texts, train_labels)
    if name in ("rag", "hybrid"):
        if "rag" not in cache:
            from complaint_intel.approaches.rag import RAGClassifier, Embedder, VectorIndex

            index_dir = resolve(cfg.rag.index_dir)
            offline = cfg.llm.provider == "dummy"
            emb = Embedder(None if offline else cfg.rag.embedding_model, offline=offline)
            index = VectorIndex(emb)
            if (index_dir / "vecs.npy").exists() and not offline:
                index.load(index_dir)
            cache["rag"] = RAGClassifier(client, index, k=cfg.rag.k).fit(train_texts, train_labels)
        if name == "rag":
            return cache["rag"]
    if name in ("finetuned", "hybrid"):
        if "ft" not in cache:
            from complaint_intel.approaches.finetuned import FineTunedClassifier

            cache["ft"] = FineTunedClassifier(str(resolve(cfg.finetune.output_dir)), max_length=cfg.finetune.max_length)
        if name == "finetuned":
            return cache["ft"]
    if name == "hybrid":
        from complaint_intel.approaches.hybrid import HybridClassifier

        return HybridClassifier(cache["ft"], cache["rag"], threshold=cfg.hybrid.confidence_threshold)
    raise ValueError(name)


def evaluate(clf, texts, y, train_counts, cfg) -> dict:
    from complaint_intel.approaches.llm_client import cost_usd

    t0 = time.perf_counter()
    preds, per_item = [], []
    batch = 64
    for i in range(0, len(texts), batch):
        s = time.perf_counter()
        chunk = clf.predict(texts[i : i + batch])
        dt = (time.perf_counter() - s) / max(len(chunk), 1)
        preds.extend(chunk)
        per_item.extend([dt] * len(chunk))
    wall = time.perf_counter() - t0

    labels = [p.label for p in preds]
    conf = [p.confidence for p in preds]
    correct = [a == b for a, b in zip(labels, y)]
    tin, tout = sum(p.input_tokens for p in preds), sum(p.output_tokens for p in preds)
    cost = cost_usd(tin, tout, cfg.llm)

    row = {
        **classification_metrics(y, labels),
        "rare_class_macro_f1": rare_class_f1(y, labels, train_counts),
        "ece": expected_calibration_error(conf, correct),
        "coverage_at_target_precision": coverage_at_precision(conf, correct, cfg.evaluation.target_precision)["coverage"],
        **latency_summary(per_item),
        "llm_input_tokens": tin,
        "llm_output_tokens": tout,
        "llm_cost_per_1k_usd": None if cost is None else cost / len(texts) * 1000,
        "n": len(texts),
        "wall_seconds": wall,
        "cites_precedents": any(p.evidence for p in preds),
    }
    if hasattr(clf, "last_escalation_rate"):
        row["escalated_to_rag"] = clf.last_escalation_rate
    return row


def to_markdown(results: dict, target: float) -> str:
    cols = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("rare_class_macro_f1", "Rare-class F1"),
            ("ece", "ECE ↓"), ("coverage_at_target_precision", f"Auto-routed @ {int(target*100)}% precision"),
            ("p95_ms", "p95 latency (ms)"), ("llm_cost_per_1k_usd", "LLM cost / 1k ($)"), ("cites_precedents", "Cites cases")]
    lines = ["| Approach | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in results.items():
        cells = []
        for key, _ in cols:
            v = r.get(key)
            if isinstance(v, bool):
                cells.append("yes" if v else "no")
            elif v is None:
                cells.append("–")
            elif key == "p95_ms":
                cells.append(f"{v:.0f}")
            elif key == "llm_cost_per_1k_usd":
                cells.append(f"{v:.2f}")
            else:
                cells.append(f"{v:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--approaches", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N benchmark rows")
    ap.add_argument("--max_train", type=int, default=None, help="cap rows used to fit tfidf / build the RAG index")
    ap.add_argument("--out", default="benchmark", help="results file stem, e.g. benchmark_pilot500")
    args = ap.parse_args()
    cfg = load_config(args.config)

    meta = json.loads((resolve(cfg.data.processed_dir) / "meta.json").read_text())
    train = load_split("train", cfg)
    if args.max_train or cfg.rag.max_index_rows:
        cap = args.max_train or cfg.rag.max_index_rows
        if len(train) > cap:
            train = train.sample(n=cap, random_state=cfg.data.seed)
    bench = load_split("benchmark", cfg)
    if args.limit:
        bench = bench.head(args.limit)
    texts, y = bench["narrative"].tolist(), bench["label"].tolist()

    out_dir = resolve(cfg.evaluation.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.out}.json"
    results = json.loads(path.read_text()) if path.exists() else {}

    cache: dict = {}
    for name in args.approaches:
        print(f"== {name}")
        clf = build(name, cfg, train["narrative"].tolist(), train["label"].tolist(), cache)
        results[name] = evaluate(clf, texts, y, meta["train_class_counts"], cfg)
        print(json.dumps(results[name], indent=2))
        path.write_text(json.dumps(results, indent=2))   # save after each approach; LLM runs are costly

    (out_dir / f"{args.out}.md").write_text(to_markdown(results, cfg.evaluation.target_precision) + "\n")
    print(f"-> {path}\n-> {out_dir / (args.out + '.md')}")


if __name__ == "__main__":
    main()
