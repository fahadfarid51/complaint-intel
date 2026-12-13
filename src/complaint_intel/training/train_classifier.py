"""Approach 4 training: full fine-tune of a small encoder (RoBERTa-base by default; any Hugging Face encoder works).

    python -m complaint_intel.training.train_classifier                 # all training rows
    python -m complaint_intel.training.train_classifier --n_train 1000  # learning-curve point

Runs on a free Colab/Kaggle T4. Uses the temporal train/val split from data.prepare; the test set is
never touched here.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from complaint_intel.config import load_config, resolve
from complaint_intel.data.prepare import load_split
from complaint_intel.evaluation.metrics import classification_metrics


def subsample(df, n, seed):
    """Stratified subsample that keeps at least 2 rows per class where possible."""
    if n is None or n >= len(df):
        return df
    frac = n / len(df)
    parts = [g.sample(n=max(2, min(len(g), round(len(g) * frac))), random_state=seed) for _, g in df.groupby("label")]
    import pandas as pd

    return pd.concat(parts).sample(frac=1, random_state=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ft = cfg.finetune

    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, set_seed)

    set_seed(cfg.data.seed)
    meta = json.loads((resolve(cfg.data.processed_dir) / "meta.json").read_text())
    labels = meta["labels"]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    n = args.n_train if args.n_train is not None else ft.get("max_train_rows")
    train_df = subsample(load_split("train", cfg), n, cfg.data.seed)
    val_df = load_split("val", cfg)
    val_df = val_df[val_df["label"].isin(label2id)]
    print(f"train rows: {len(train_df):,}  val rows: {len(val_df):,}  labels: {len(labels)}")

    tok = AutoTokenizer.from_pretrained(ft.model_name)

    def to_ds(df):
        ds = Dataset.from_dict({"text": df["narrative"].tolist(), "label": df["label"].map(label2id).tolist()})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=ft.max_length), batched=True,
                      remove_columns=["text"])

    train_ds, val_ds = to_ds(train_df), to_ds(val_df)

    # Class-imbalanced data: weight the loss by inverse class frequency (capped) so rare issues still count.
    counts = np.bincount(train_ds["label"], minlength=len(labels)).astype(float)
    weights = torch.tensor(np.clip(counts.sum() / (len(labels) * np.maximum(counts, 1)), 0.2, 10.0), dtype=torch.float)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels_t = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels_t, weight=weights.to(outputs.logits.device))
            return (loss, outputs) if return_outputs else loss

    model = AutoModelForSequenceClassification.from_pretrained(
        ft.model_name, num_labels=len(labels), id2label=id2label, label2id=label2id
    )

    def compute_metrics(p):
        preds = p.predictions.argmax(-1)
        return classification_metrics(p.label_ids, preds)

    out_dir = resolve(args.output_dir or (ft.output_dir if args.n_train is None else f"{ft.output_dir}-n{args.n_train}"))
    from complaint_intel.training.hf_compat import training_args

    targs = training_args(
        n_train_rows=len(train_ds), batch_size=ft.batch_size, epochs=ft.epochs,
        output_dir=str(out_dir / "checkpoints"),
        per_device_eval_batch_size=ft.batch_size * 2,
        learning_rate=ft.lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        fp16=torch.cuda.is_available(),
        logging_steps=200,
        disable_tqdm=True,          # progress bars flood notebook output and can freeze the browser tab
        report_to="none",
        seed=cfg.data.seed,
    )
    trainer = WeightedTrainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )
    trainer.train()
    val_metrics = trainer.evaluate()
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    (out_dir / "train_report.json").write_text(json.dumps(
        {"n_train": len(train_df), "model": ft.model_name, "val": val_metrics}, indent=2))
    print(json.dumps(val_metrics, indent=2))
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
