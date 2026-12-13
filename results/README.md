# Results

Produced by running the pipeline on the real CFPB data on a free Colab T4 on 13 Dec 2026
(see `notebooks/train_on_colab.ipynb`). `data_meta.json` is a copy of `data/processed/meta.json` from that run.

| File | Produced by |
|---|---|
| `benchmark.json`, `benchmark.md` | `python -m complaint_intel.evaluation.run_benchmark` |
| `learning_curve.json` | `python -m complaint_intel.training.learning_curve` |
| `outcome_model.json` | `python -m complaint_intel.risk.outcome_model` |
| `extraction.json` | `python -m complaint_intel.evaluation.eval_extractor` (not run yet: needs the hand-verified gold set) |
| `error_analysis.md` | `python -m complaint_intel.evaluation.error_analysis` (full test set) |
| `classifier_train_report.json` | `models/classifier/train_report.json` (validation metrics) |

Every number in the README comes from these files. Nothing is filled in by hand.
