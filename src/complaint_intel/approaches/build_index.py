"""Build and save the RAG index over past (train + val) complaints.

    python -m complaint_intel.approaches.build_index

The test period is never indexed, so precedents can't leak the answer during the benchmark.
"""

from __future__ import annotations

import argparse

import pandas as pd

from complaint_intel.approaches.rag import Embedder, VectorIndex
from complaint_intel.config import load_config, resolve
from complaint_intel.data.prepare import load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)

    df = pd.concat([load_split("train", cfg), load_split("val", cfg)], ignore_index=True)
    if len(df) > cfg.rag.max_index_rows:
        df = df.sample(n=cfg.rag.max_index_rows, random_state=cfg.data.seed)
    cols = [c for c in ("complaint_id", "narrative", "label", "product", "issue", "company", "company_response",
                        "date_received") if c in df.columns]
    records = df[cols].astype({"date_received": str}).to_dict("records")
    print(f"embedding {len(records):,} complaints with {cfg.rag.embedding_model} ...")
    index = VectorIndex(Embedder(cfg.rag.embedding_model)).build(records)
    out = resolve(cfg.rag.index_dir)
    index.save(out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
