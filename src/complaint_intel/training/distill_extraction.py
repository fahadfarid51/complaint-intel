"""Step 1 of the extractor: a large "teacher" LLM labels complaints; we then train a small "student" on them.

    python -m complaint_intel.training.distill_extraction            # teacher labels for training
    python -m complaint_intel.training.distill_extraction --gold     # gold-set candidates to hand-verify

Outputs (data/processed/):
  extract_train.jsonl  teacher labels from TRAIN-period complaints (student training data)
  extract_gold.jsonl   TEST-period complaints, teacher pre-filled, for you to correct by hand.
                       Set "verified": true on each row you have checked. Only verified rows are scored.

Why distil: the teacher is accurate but costly per call; the student runs locally for ~free and fast.
The gold set is what makes the comparison honest - the student is never scored against the teacher alone.
"""

from __future__ import annotations

import argparse
import json

from complaint_intel.approaches.llm_client import LLMClient
from complaint_intel.config import load_config, resolve
from complaint_intel.data.prepare import load_split
from complaint_intel.training.extraction_schema import SYSTEM, build_prompt, parse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--gold", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ex = cfg.extractor

    teacher_cfg = {**cfg.llm, "model": ex.teacher_model, "max_tokens": 400}
    client = LLMClient(teacher_cfg)

    if args.gold:
        df = load_split("test", cfg).sample(n=ex.gold_set_size, random_state=cfg.data.seed + 1)
        out = resolve(cfg.data.processed_dir) / "extract_gold.jsonl"
    else:
        df = load_split("train", cfg).sample(n=ex.n_teacher_labels, random_state=cfg.data.seed)
        out = resolve(cfg.data.processed_dir) / "extract_train.jsonl"

    ok = bad = 0
    with open(out, "w") as f:
        for row in df.itertuples():
            r = client.complete(SYSTEM, build_prompt(row.narrative))
            facts = parse(r.text)
            if facts is None:
                bad += 1
                continue
            rec = {"complaint_id": getattr(row, "complaint_id", None), "narrative": row.narrative, "facts": facts}
            if args.gold:
                rec["verified"] = False
            f.write(json.dumps(rec) + "\n")
            ok += 1
    print(f"wrote {ok} rows ({bad} unparseable teacher outputs dropped) -> {out}")


if __name__ == "__main__":
    main()
