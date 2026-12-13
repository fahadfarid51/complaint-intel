# complaint-intel

**Fine-tuning vs RAG vs prompting for triaging real financial complaints, delivered as MCP tools and A2A agents.**

![tests](https://github.com/fahadfarid51/complaint-intel/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

## Problem

Banks and card issuers receive thousands of regulator-routed consumer complaints, and each must be categorised,
prioritised and answered on a deadline. Today analysts read every one. Misrouting means missed deadlines,
regulatory exposure and inconsistent outcomes.

**Research question:** to triage these complaints, should a company **fine-tune a small model**, use **RAG with a large
model**, or **combine them**? And at what volume of labelled data does the answer flip?

## Data: real, not a toy set

The [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) narratives archive:
complaints US consumers filed about real banks, card issuers, credit bureaus and collectors, received **Dec 2011 – Aug 2026**,
with product, issue and the company's actual response. See [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

Loaded by default from a Parquet conversion of the CFPB bulk export on the Hugging Face Hub
(`Mouwiya/cfpb-consumer-complaints`), because the CFPB file server refuses scripted downloads from some cloud hosts.
The CFPB's own archive zips are supported too (`data.source: archive`). Default window: complaints since Jan 2024.

The split is **temporal** (train on older months, test on the newest two), so every score is out-of-time.

## The experiment: one task, five approaches, same test set

| # | Approach | What changes | Module |
|---|---|---|---|
| 0 | TF-IDF + logistic regression | baseline | `approaches/tfidf.py` |
| 1 | Large LLM, zero-shot | nothing, prompt only | `approaches/prompting.py` |
| 2 | Large LLM, few-shot (fixed examples) | nothing, prompt only | `approaches/prompting.py` |
| 3 | **RAG**: LLM + 10 most similar *past labelled* complaints | knowledge in an index | `approaches/rag.py` |
| 4 | **Fine-tuned** RoBERTa-base (full fine-tune) | model weights | `training/train_classifier.py` |
| 5 | **Hybrid**: fine-tuned decides, low-confidence cases escalate to RAG | both | `approaches/hybrid.py` |

**Measured for each:** accuracy, macro-F1, **rare-class F1**, calibration (ECE), **share of traffic auto-routed at 95% precision**,
p95 latency, **LLM cost per 1,000 complaints**, and whether it can cite precedent cases.
Plus a **learning curve** (100 → 1k → 10k → all labels) to find where fine-tuning starts beating RAG.

### Results

<!-- RESULTS:START -->
Data: 1,088,915 training complaints (2024-01-01 to 2026-02-28), 38,033 validation, 7,312 out-of-time test (2026-05-01 to 2026-06-17); 11 product categories. Benchmark = fixed stratified sample of 2,000 test complaints.

### Head-to-head (product triage)

| Approach | Accuracy | Macro-F1 | Rare-class F1 | ECE ↓ | Auto-routed @ 95% precision | p95 latency (ms) | LLM cost / 1k ($) | Cites cases |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression (baseline) | 0.806 | 0.681 | 0.227 | 0.032 | 0.411 | 1 | – | no |
| Fine-tuned RoBERTa-base | 0.812 | 0.681 | 0.227 | 0.047 | 0.325 | 16 | – | no |

*Not run yet:* LLM zero-shot, LLM few-shot, RAG + LLM, Hybrid (fine-tuned → RAG) (LLM approaches need an API key; see the notebook).

### Learning curve (fine-tuned model, same benchmark sample)

| Training labels | Accuracy | Macro-F1 |
|---|---|---|
| 100 | 0.061 | 0.011 |
| 1,000 | 0.371 | 0.280 |
| 10,000 | 0.751 | 0.605 |
| 100,000 (cap) | 0.812 | 0.681 |

### Outcome-risk model (P(monetary relief), out-of-time)

| ROC-AUC | PR-AUC | Base rate | Brier | Score PSI train→test |
|---|---|---|---|---|
| 0.858 | 0.355 | 0.089 | 0.067 | 1.41 |
<!-- RESULTS:END -->

### What the results say so far

- **Fine-tuning barely beat the baseline, and the error analysis says why.** RoBERTa-base (100k labels) reached 81.25%
  accuracy on the benchmark sample vs 80.6% for TF-IDF + logistic regression, with the same macro-F1 (0.681); TF-IDF was
  ~27x faster (p95 0.6 ms vs 16 ms) and better calibrated. On the full test set (7,312 complaints, 82.0% vs 81.4%):
  - **70% of RoBERTa's errors are also TF-IDF errors, and in 80% of those both models pick the same wrong product.**
    Two very different models agreeing on a "wrong" answer points at the label, not the model.
  - **The official product is the model's first or second choice 92.5% of the time.**
  - **Errors come in symmetric pairs of overlapping products:** checking ↔ money transfer (payment apps and scams paid
    from a bank account), credit card ↔ checking, and debt collection → credit reporting (consumers disputing a collection
    on their credit report). Consumers pick the product category themselves, so the same story is filed both ways.
  - Near-duplicate texts are rare (1.2% of errors), so copy-paste label noise explains little of the ceiling; the shared
    errors point to genuinely ambiguous complaints. Details: [`results/error_analysis.md`](results/error_analysis.md).
  (Fit sizes: TF-IDF on a 200k sample and RoBERTa on a 100k sample of the same training period; 2 epochs on a free T4.)
- **A large prior shift between training and test.** Credit reporting was 60% of training complaints (Jan 2024 – Feb 2026)
  but 3.5% of the test months (May – Jun 2026), so the model over-predicts it (RoBERTa precision 0.49 on that class).
  The drop coincides with the CFPB's early-2026 changes to credit-reporting complaint intake
  ([NCLC, 2026](https://www.nclc.org/cfpb-takes-further-steps-to-suppress-consumer-complaints/)); that link is a likely
  explanation, not something this data proves. Either way, a production router would need prior-shift correction.
- **Fine-tuning is data-hungry.** The learning curve goes 6% → 37% → 75% → 81% accuracy at 100 → 1k → 10k → 100k labels.
  Below roughly 10,000 labels a fine-tuned model is not usable on its own, which is where prompting and RAG are expected
  to compete. The LLM rows are the next run.
- **Rare categories are the weak spot for both** (macro-F1 0.23 on the two rarest products, Prepaid card and
  Debt or credit management). This is the gap retrieval of similar past cases is meant to close.
- **The outcome-risk model ranks well out-of-time** (ROC-AUC 0.858, PR-AUC 0.355 vs an 8.9% base rate) and stays
  roughly calibrated by decile (top decile: 0.43 predicted vs 0.39 observed). But the monetary-relief rate tripled from
  2.9% in training to 8.9% in the test months, and score PSI is 1.41, so it would need recalibration before any use.
- **De-duplication mattered:** 2.12M narratives since Jan 2024 became 1.13M after removing exact duplicates
  (largely repeated template letters). Without this, copies of the same text would sit in both train and test.


Generated by `python -m complaint_intel.evaluation.render_results` from the files in `results/`, never typed by hand.

## Beyond the benchmark: the end-to-end system

| Component | What it does | Technique |
|---|---|---|
| Fact extractor | amount, incident date, requested remedy, regulations cited, urgency | **LoRA** fine-tune of Qwen2.5-1.5B, **distilled** from a teacher LLM, scored on a hand-verified gold set |
| Outcome-risk model | P(complaint ends in monetary relief) | logistic regression + isotonic **calibration**, calibration table, score **PSI** |
| MCP server | 5 read-only tools: `triage_complaint`, `similar_cases`, `outcome_risk`, `extract_facts`, `company_trends` | Model Context Protocol |
| A2A agents | Intake → (Risk ‖ Precedent) → Response → **human approval** | Agent2Agent v1.0 JSON-RPC, Agent Cards |
| Dashboard | benchmark charts + live multi-agent triage | Streamlit |

```mermaid
flowchart LR
    U[Complaint] --> O[Orchestrator]
    O -- A2A --> I[Intake agent<br/>fine-tuned triage + LoRA extraction]
    I --> R[Risk agent<br/>calibrated outcome model]
    I --> P[Precedent agent<br/>RAG over past cases]
    R --> Q[Response agent<br/>grounded draft]
    P --> Q
    Q --> H[[Analyst approves]]
    C[Claude Desktop / any MCP client] -- MCP --> T[(complaint-intel tools)]
```

MCP connects an agent to **tools and data**; A2A connects **agents to each other**. Both sit on one shared service layer.
Details: [`docs/architecture.md`](docs/architecture.md). Every design choice and how to defend it: [`docs/decisions.md`](docs/decisions.md).

## Run it

**Try it offline in a minute** (synthetic fixture rows, no data, GPU or API key):

```bash
git clone https://github.com/fahadfarid51/complaint-intel && cd complaint-intel
pip install -e ".[dev]"
pytest -q          # data pipeline, metrics, all approaches, A2A protocol, MCP tools
make demo          # full multi-agent workflow, in process
```

**Full pipeline on real data** (GPU: free Colab/Kaggle T4). Open `notebooks/train_on_colab.ipynb`, or:

```bash
pip install -e ".[all]"
make data          # download CFPB archive -> temporal splits
make train         # fine-tune RoBERTa-base
make index         # RAG index (train + val only; test never indexed)
export ANTHROPIC_API_KEY=...   # and set token prices in configs/default.yaml
make benchmark     # the head-to-head -> results/benchmark.md
make curve risk extractor
```

**Serve it:**

```bash
python -m complaint_intel.mcp_server.server                # MCP over stdio (add to Claude Desktop)
docker compose up --build                                  # 4 A2A agents + orchestrator + MCP over HTTP
curl localhost:9100/.well-known/agent-card.json            # orchestrator's Agent Card
streamlit run src/complaint_intel/app/dashboard.py
```

Claude Desktop config (`claude_desktop_config.json`):

```json
{ "mcpServers": { "complaint-intel": {
    "command": "python", "args": ["-m", "complaint_intel.mcp_server.server"],
    "env": { "COMPLAINT_INTEL_DEMO": "1" } } } }
```

## Repository layout

```
configs/default.yaml          every setting in one place
src/complaint_intel/
  data/                       download + prepare (clean, dedupe, temporal split)
  approaches/                 tfidf, prompting, rag, finetuned, hybrid, llm_client, build_index
  training/                   classifier fine-tune, learning curve, distillation, LoRA extractor
  evaluation/                 metrics, run_benchmark, eval_extractor
  risk/                       calibrated outcome-risk model
  agents/                     a2a_core (protocol), specialists, orchestrator
  mcp_server/                 MCP tools
  app/                        Streamlit dashboard
  service.py                  shared layer used by MCP and A2A
tests/                        25 offline tests, run in CI
notebooks/train_on_colab.ipynb
docs/                         architecture, decisions, data card
```

## Limitations

Narratives are unverified, consent-based and not a random sample of customers; the CFPB stopped publishing new narratives in
Aug 2026, so the text archive is fixed. Model outputs support an analyst and never contact a consumer. See `docs/decisions.md`.

---
Built by [Fahad Farid](https://fahadfarid51.github.io). MIT licence.
