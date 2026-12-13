# Results

No results are committed yet. They are produced by running the pipeline on the real CFPB data
(see `notebooks/train_on_colab.ipynb`):

| File | Produced by |
|---|---|
| `benchmark.json`, `benchmark.md` | `python -m complaint_intel.evaluation.run_benchmark` |
| `learning_curve.json` | `python -m complaint_intel.training.learning_curve` |
| `outcome_model.json` | `python -m complaint_intel.risk.outcome_model` |
| `extraction.json` | `python -m complaint_intel.evaluation.eval_extractor` |

Every number in the README comes from these files. Nothing is filled in by hand.
