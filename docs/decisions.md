# Design decisions (and how to defend them)

Each decision has the question an interviewer is likely to ask, the answer, and the evidence in this repo.

### 1. Why CFPB complaints?
Real, public, large, and directly relevant to banks and card issuers: firms receive these complaints and must
respond on a deadline. Labels (product, issue, company response) come from the CFPB process itself, not from me.
The narratives are an archive (Dec 2011 – Aug 2026), so the dataset is fixed and reproducible.

### 2. Why a temporal split instead of a random split?
Complaint language and mix drift (new products, scams, taxonomy changes). A random split lets the model see the
future. Here train < val < test by date, so every reported number is out-of-time, which is how the model would
actually be used. Rare-class merging is decided on train counts only. *Evidence:* `data/prepare.py`, `tests/test_data.py`.

### 3. Fine-tuning vs RAG vs prompting: isn't that apples and oranges?
They usually solve different problems: fine-tuning teaches a **skill** (a narrow task, a format), RAG supplies
**knowledge** (facts that change, with citations). The comparison is fair here because all five approaches solve the
**same task** (route a complaint to a product category) on the **same test sample**, scored with the same metrics.
RAG is used as retrieval-augmented *classification*: the retrieved neighbours are labelled precedents.

### 4. Why these metrics?
- Accuracy / macro-F1: macro-F1 stops the big classes hiding failures on small ones.
- Rare-class F1: where few-shot prompting and RAG typically differ most.
- ECE (calibration): the hybrid and the routing rule rely on confidence meaning something.
- Coverage at 95% precision: the business number, i.e. how much work leaves the analysts' desk without lowering quality.
- p95 latency and LLM cost per 1,000 complaints: what it costs to run at volume.

### 5. Why a hybrid?
The fine-tuned model is cheap and fast but cannot explain itself; RAG + LLM is slower and costlier but cites similar
cases. The hybrid keeps the fine-tuned answer when it is confident and escalates the rest. The threshold is tuned on the
**validation** set (`hybrid.tune_threshold`) and then frozen for test.

### 6. Why distil the extractor instead of prompting a big model forever?
Per-call cost and latency. The teacher labels ~5k training complaints once; the LoRA student then runs locally.
The student is scored against a **hand-verified** gold set from the test period, never just against the teacher.

### 7. Why calibrate the risk model?
The Risk Agent turns scores into priorities. A score of 0.3 should mean "about 30% of such cases end in monetary relief".
Isotonic calibration plus a calibration table and score PSI (the same monitoring used for credit-risk models).

### 8. Why both MCP and A2A?
They solve different problems and are complementary: MCP gives an agent tools; A2A lets independent agents discover
and delegate to each other. See `docs/architecture.md`.

### 9. Why a hand-written A2A layer instead of the SDK?
`agents/a2a_core.py` implements only what the project needs from the v1.0 JSON-RPC binding (Agent Card, `SendMessage`,
`Task` states), in ~200 readable lines with tests. The official `a2a-sdk` can replace it without touching the agents'
skill functions.

### 10. What would you do next in production?
PII handling beyond CFPB's XXXX masking, access control on precedents, drift alerts on the predicted-label PSI,
shadow-mode rollout against analysts' own routing, and periodic re-labelling of the gold set.

### 11. What changed when it met real infrastructure (13 Dec 2026 run)
- **Data source:** the CFPB file server returned HTTP 403 to scripted downloads from Colab. Rather than work around the
  server's refusal, the pipeline reads a public Parquet conversion of the same CFPB bulk export from the Hugging Face Hub
  (`data.source: hf`). The CFPB's own archive is still supported for anyone who downloads the zips in a browser.
- **Model:** DeBERTa-v3-small's tokenizer failed on Colab because of a protobuf version clash in its sentencepiece
  dependency. RoBERTa-base has a self-contained fast tokenizer, so it replaced DeBERTa rather than pinning system packages.
- **Compute budget:** training is capped at 100k rows, 2 epochs on a free T4. The learning curve shows the cost of the cap.
- **De-duplication:** 2.12M narratives since Jan 2024 shrank to 1.13M after removing exact duplicate texts, mostly repeated
  template letters. Without this step the same text would appear in train and test and inflate every score.

## Known limitations
- Narratives are **unverified allegations**, published only when the consumer consented, so they are not a random sample of all complaints.
- The CFPB stopped publishing new narratives on 14 Aug 2026; the archive is fixed, so the newest drift can't be tracked with text.
- Product taxonomy changed over the years; older exports are partly mapped into "Other".
- LLM self-reported confidence is poorly calibrated in general; the ECE column measures this rather than assuming it.
