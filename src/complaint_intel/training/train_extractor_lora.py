"""Step 2 of the extractor: LoRA fine-tune of a small open LLM on the teacher's labels.

    python -m complaint_intel.training.train_extractor_lora

LoRA trains small low-rank adapter matrices on the attention/MLP projections while the base weights stay
frozen, so a 1.5B model fits on a free T4. Loss is computed on the answer tokens only (prompt masked).
"""

from __future__ import annotations

import argparse
import json

from complaint_intel.config import load_config, resolve
from complaint_intel.training.extraction_schema import SYSTEM, build_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ex = cfg.extractor

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer

    from complaint_intel.training.hf_compat import training_args

    rows = [json.loads(l) for l in open(resolve(cfg.data.processed_dir) / "extract_train.jsonl")]
    tok = AutoTokenizer.from_pretrained(ex.student_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def encode(r):
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(r["narrative"])}],
            tokenize=False, add_generation_prompt=True)
        answer = json.dumps(r["facts"]) + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(answer, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[:1536]
        labels = ([-100] * len(p_ids) + a_ids)[:1536]   # learn only the answer
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

    ds = Dataset.from_list([encode(r) for r in rows]).train_test_split(test_size=0.05, seed=cfg.data.seed)

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda seq, v: seq + [v] * (n - len(seq))
        return {
            "input_ids": torch.tensor([pad(b["input_ids"], tok.pad_token_id) for b in batch]),
            "attention_mask": torch.tensor([pad(b["attention_mask"], 0) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
        }

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(ex.student_model, torch_dtype=dtype, device_map="auto")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=ex.lora_r, lora_alpha=ex.lora_alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    out_dir = resolve(ex.output_dir)
    trainer = Trainer(
        model=model,
        args=training_args(
            n_train_rows=len(ds["train"]), batch_size=4, epochs=ex.epochs, warmup_frac=0.03, grad_accum=4,
            output_dir=str(out_dir / "checkpoints"), learning_rate=2e-4, lr_scheduler_type="cosine",
            logging_steps=25, eval_strategy="epoch", save_strategy="no",
            bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16, report_to="none"),
        train_dataset=ds["train"], eval_dataset=ds["test"], data_collator=collate,
    )
    trainer.train()
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    print(f"saved LoRA adapter -> {out_dir}")


if __name__ == "__main__":
    main()
