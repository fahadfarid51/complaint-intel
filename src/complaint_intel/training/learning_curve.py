"""Data-efficiency experiment: how many labels does fine-tuning need before it beats RAG?

    python -m complaint_intel.training.learning_curve

Trains the classifier at each size in finetune.learning_curve_sizes, scores each on the same benchmark
sample, and writes results/learning_curve.json. Compare against the RAG row in results/benchmark.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from complaint_intel.approaches.finetuned import FineTunedClassifier
from complaint_intel.config import load_config, resolve
from complaint_intel.data.prepare import load_split
from complaint_intel.evaluation.metrics import classification_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)

    bench = load_split("benchmark", cfg)
    texts, y = bench["narrative"].tolist(), bench["label"].tolist()
    rows = []
    for size in cfg.finetune.learning_curve_sizes:
        n = None if size == "all" else int(size)
        out_dir = resolve(cfg.finetune.output_dir if n is None else f"{cfg.finetune.output_dir}-n{n}")
        if not (out_dir / "config.json").exists():
            cmd = [sys.executable, "-m", "complaint_intel.training.train_classifier"]
            if n is not None:
                cmd += ["--n_train", str(n)]
            if args.config:
                cmd += ["--config", args.config]
            subprocess.run(cmd, check=True)
        clf = FineTunedClassifier(str(out_dir), max_length=cfg.finetune.max_length)
        preds = [p.label for p in clf.predict(texts)]
        m = classification_metrics(y, preds)
        rows.append({"n_train": size, **m})
        print(rows[-1])

    out = resolve(cfg.evaluation.results_dir) / "learning_curve.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
