# Data card

**Source:** CFPB Consumer Complaint Database, narratives archive (FOIA electronic reading room,
consumerfinance.gov). Complaints received 1 Dec 2011 – 14 Aug 2026. Public data published by a US federal agency.

**Unit:** one consumer complaint about a financial product or service.

**Fields used:** date received, product, sub-product, issue, sub-issue, consumer narrative, company, state,
submission channel, company response to consumer, timely response.

**Labels:** `product` (default) or `issue`, as categorised in the CFPB process. Classes with fewer than
`min_class_count` training rows become "Other", decided on train only.

**Split:** temporal. Train < `val_start` ≤ val < `test_start` ≤ test. The benchmark uses a fixed stratified sample of test.

**Privacy:** the CFPB scrubs personal information before publication and replaces it with XXXX. This project does not attempt to
re-identify anyone and never stores narratives in git (data/ is git-ignored).

**Known biases:** only complaints whose authors consented to publication have narratives; complainants are not a random sample
of customers; narratives are one side's account and unverified; volume is skewed towards credit reporting.

**Demo fixture:** `src/complaint_intel/demo_data.py` holds 20 hand-written synthetic rows attributed to fictional companies, used
only for offline tests and demo mode. No reported result uses it.
