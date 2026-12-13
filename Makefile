.PHONY: install data index train curve extractor risk benchmark mcp agents demo test

install:          ## everything (GPU machine / Colab)
	pip install -e ".[all]"

data:             ## download the CFPB archive and build temporal splits
	python -m complaint_intel.data.download
	python -m complaint_intel.data.prepare

index:            ## RAG index over past complaints
	python -m complaint_intel.approaches.build_index

train:            ## fine-tune DeBERTa classifier (GPU)
	python -m complaint_intel.training.train_classifier

curve:            ## learning curve: 100 / 1k / 10k / all labels
	python -m complaint_intel.training.learning_curve

extractor:        ## teacher labels -> LoRA student (GPU); then hand-verify data/processed/extract_gold.jsonl
	python -m complaint_intel.training.distill_extraction
	python -m complaint_intel.training.distill_extraction --gold
	python -m complaint_intel.training.train_extractor_lora

risk:             ## calibrated outcome-risk model
	python -m complaint_intel.risk.outcome_model

benchmark:        ## the head-to-head (needs ANTHROPIC_API_KEY for LLM approaches)
	python -m complaint_intel.evaluation.run_benchmark

mcp:              ## MCP server on stdio
	python -m complaint_intel.mcp_server.server

agents:           ## all A2A agents via docker compose
	docker compose up --build

demo:             ## everything offline on synthetic fixture rows, no data or keys
	COMPLAINT_INTEL_DEMO=1 python -m complaint_intel.agents.orchestrator --local \
	  "My bank charged three overdraft fees of \$$35 in one day and refuses to refund them."

test:
	pytest -q
