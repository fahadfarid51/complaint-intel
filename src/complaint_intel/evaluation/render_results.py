"""Write the README "Results" section from the files in results/ (never typed by hand).

    python -m complaint_intel.evaluation.render_results

Replaces everything between <!-- RESULTS:START --> and <!-- RESULTS:END --> in README.md.
"""

from __future__ import annotations

import json

from complaint_intel.config import ROOT, load_config, resolve
from complaint_intel.evaluation.run_benchmark import to_markdown

NAMES = {"tfidf": "TF-IDF + logistic regression (baseline)", "zero_shot": "LLM zero-shot", "few_shot": "LLM few-shot",
         "rag": "RAG + LLM", "finetuned": "Fine-tuned RoBERTa-base", "hybrid": "Hybrid (fine-tuned → RAG)"}


def build_section(cfg) -> str:
    res = resolve(cfg.evaluation.results_dir)
    meta = json.loads((resolve(cfg.data.processed_dir) / "meta.json").read_text()) if \
        (resolve(cfg.data.processed_dir) / "meta.json").exists() else json.loads((res / "data_meta.json").read_text())
    out = []
    r = meta["rows"]
    d = meta["date_ranges"]
    out.append(f"Data: {r['train']:,} training complaints ({d['train'][0]} to {d['train'][1]}), "
               f"{r['val']:,} validation, {r['test']:,} out-of-time test ({d['test'][0]} to {d['test'][1]}); "
               f"{meta['n_labels']} product categories. Benchmark = fixed stratified sample of {r['benchmark']:,} test complaints.")

    bench_path = res / "benchmark.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text())
        order = [k for k in NAMES if k in bench]
        table = to_markdown({NAMES[k]: bench[k] for k in order}, cfg.evaluation.target_precision)
        out += ["", "### Head-to-head (product triage)", "", table]
        missing = [NAMES[k] for k in NAMES if k not in bench]
        if missing:
            out.append(f"\n*Not run yet:* {', '.join(missing)} (LLM approaches need an API key; see the notebook).")

    lc_path = res / "learning_curve.json"
    if lc_path.exists():
        lc = json.loads(lc_path.read_text())
        out += ["", "### Learning curve (fine-tuned model, same benchmark sample)", "",
                "| Training labels | Accuracy | Macro-F1 |", "|---|---|---|"]
        for row in lc:
            n = row["n_train"]
            label = f"{cfg.finetune.get('max_train_rows', 'all'):,} (cap)" if n == "all" else f"{int(n):,}"
            out.append(f"| {label} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} |")

    om_path = res / "outcome_model.json"
    if om_path.exists():
        om = json.loads(om_path.read_text())
        out += ["", "### Outcome-risk model (P(monetary relief), out-of-time)", "",
                "| ROC-AUC | PR-AUC | Base rate | Brier | Score PSI train→test |", "|---|---|---|---|---|",
                f"| {om['test_roc_auc']:.3f} | {om['test_pr_auc']:.3f} | {om['test_base_rate']:.3f} | "
                f"{om['test_brier']:.3f} | {om['score_psi_train_vs_test']:.2f} |"]
    return "\n".join(out)


def main():
    cfg = load_config()
    readme = ROOT / "README.md"
    text = readme.read_text()
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if start not in text:
        raise SystemExit("README has no RESULTS markers")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    readme.write_text(f"{head}{start}\n{build_section(cfg)}\n{end}{tail}")
    print("README results section updated")


if __name__ == "__main__":
    main()
