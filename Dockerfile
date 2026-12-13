FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
# Serving image: CPU inference, RAG embeddings and the LLM client. Training happens on a GPU notebook.
RUN pip install -e ".[llm,rag]" && pip install "torch>=2.2" "transformers>=4.46" --extra-index-url https://download.pytorch.org/whl/cpu

# models/ and data/processed/ are mounted at runtime (see docker-compose.yml)
EXPOSE 9100 9101 9102 9103 9104 8765
CMD ["python", "-m", "complaint_intel.agents.orchestrator", "--serve", "--port", "9100"]
