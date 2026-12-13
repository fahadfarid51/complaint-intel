"""Build TrainingArguments that work across transformers versions.

Argument names have changed between releases (e.g. evaluation_strategy -> eval_strategy; warmup_ratio removed
in favour of warmup_steps). We pass warmup as an explicit step count and drop anything the installed version
doesn't accept, printing what was dropped so nothing changes silently.
"""

from __future__ import annotations

import inspect
import math


def training_args(n_train_rows: int, batch_size: int, epochs: float, warmup_frac: float = 0.06,
                  grad_accum: int = 1, **kwargs):
    from transformers import TrainingArguments

    steps = math.ceil(n_train_rows / (batch_size * grad_accum)) * epochs
    kwargs["warmup_steps"] = int(steps * warmup_frac)
    kwargs.update(per_device_train_batch_size=batch_size, num_train_epochs=epochs,
                  gradient_accumulation_steps=grad_accum)

    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    if "eval_strategy" in kwargs and "eval_strategy" not in accepted and "evaluation_strategy" in accepted:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    dropped = sorted(k for k in kwargs if k not in accepted)
    if dropped:
        print(f"[hf_compat] this transformers version does not accept {dropped}; skipping them")
    return TrainingArguments(**{k: v for k, v in kwargs.items() if k in accepted})
