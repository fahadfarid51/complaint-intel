"""Score extraction approaches against the hand-verified gold set.

    python -m complaint_intel.evaluation.eval_extractor --approaches zero_shot rag student

  zero_shot : large LLM, schema in the prompt
  rag       : large LLM + 3 similar teacher-labelled examples retrieved from the training set
  student   : LoRA fine-tuned small model (no API calls)
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from complaint_intel.approaches.llm_client import LLMClient, cost_usd
from complaint_intel.config import load_config, resolve
from complaint_intel.training.extraction_schema import SYSTEM, build_prompt, field_scores, parse


class Student:
    def __init__(self, base, adapter_dir):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(adapter_dir)
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16, device_map="auto")
        self.model = PeftModel.from_pretrained(model, adapter_dir).eval()

    def __call__(self, narrative):
        prompt = self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(narrative)}],
            tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=250, do_sample=False)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True), 0, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--approaches", nargs="+", default=["zero_shot", "rag", "student"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc = resolve(cfg.data.processed_dir)

    gold = [json.loads(l) for l in open(proc / "extract_gold.jsonl")]
    gold = [g for g in gold if g.get("verified")]
    if not gold:
        raise SystemExit("No verified gold rows yet. Correct extract_gold.jsonl by hand and set verified=true.")
    train = [json.loads(l) for l in open(proc / "extract_train.jsonl")]

    client = LLMClient(cfg.llm)
    results = {}
    for name in args.approaches:
        if name == "student":
            student = Student(cfg.extractor.student_model, str(resolve(cfg.extractor.output_dir)))
            run = student
        elif name == "zero_shot":
            run = lambda n: (lambda r: (r.text, r.input_tokens, r.output_tokens))(client.complete(SYSTEM, build_prompt(n)))
        elif name == "rag":
            from complaint_intel.approaches.rag import Embedder, VectorIndex

            idx = VectorIndex(Embedder(cfg.rag.embedding_model)).build(train)

            def run(n):
                shots = idx.search(n, 3)
                demo = "\n\n".join(f"COMPLAINT:\n{s['narrative'][:800]}\nJSON: {json.dumps(s['facts'])}" for s in shots)
                r = client.complete(SYSTEM, f"Worked examples:\n{demo}\n\n{build_prompt(n)}")
                return r.text, r.input_tokens, r.output_tokens
        else:
            raise ValueError(name)

        scores, lat, tin, tout = [], [], 0, 0
        for g in gold:
            t = time.perf_counter()
            text, i, o = run(g["narrative"])
            lat.append(time.perf_counter() - t)
            tin, tout = tin + i, tout + o
            scores.append(field_scores(parse(text), g["facts"]))
        agg = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
        c = cost_usd(tin, tout, cfg.llm)
        agg.update({"p95_ms": float(np.percentile(lat, 95) * 1000), "n": len(gold),
                    "llm_cost_per_1k_usd": None if c is None else c / len(gold) * 1000})
        results[name] = agg
        print(name, json.dumps(agg, indent=2))

    out = resolve(cfg.evaluation.results_dir) / "extraction.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
