.PHONY: help setup models data train audit corpus corpus-expanded demo eval pipeline \
        guardrail-eval retrieval-eval smoke llm-eval-dry llm-eval label-relevance results \
        serve docker-build docker-run deploy-space static-demo test test-unit lint format clean

help:  ## Show available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-16s %s\n", $$1, $$2}'

# -- setup ---------------------------------------------------------------------

setup:  ## Install dependencies (incl. local ML models extra) and git hooks
	uv sync --extra ml
	uv run pre-commit install

models:  ## Download the NLI entailment model (~740 MB, once)
	uv run python -m cliniq.guardrails.entailment

# -- offline pipeline (no API key) ------------------------------------------------

data:  ## Download UCI dataset 296 (checksum-verified) and build splits
	uv run python -m cliniq.data_prep

train:  ## Train, calibrate, and evaluate the risk model
	uv run python -m cliniq.risk_model

audit:  ## Run the fairness audit
	uv run python -m cliniq.fairness_audit

corpus:  ## Build the curated retrieval corpus
	uv run python -m cliniq.rag.build_corpus

corpus-expanded:  ## Fetch PubMed abstracts for the frozen PMIDs (expanded corpus)
	uv run python -m cliniq.rag.pubmed

guardrail-eval:  ## Perturbation benchmark for the lexical and NLI guardrails
	uv run python -m evals.run_guardrail_eval

retrieval-eval:  ## Retrieval benchmarks (BM25, TF-IDF, dense, hybrid)
	uv run python -m evals.run_retrieval_eval

demo:  ## Run the agent on two sample patients
	uv run python -m cliniq.agent.clinical_agent

eval:  ## Run offline evals and write reports/eval_report.md (includes llm_eval.json if present)
	uv run python -m evals.run_all

pipeline: data train audit corpus eval  ## Full offline pipeline, end to end

# -- LLM evaluation (needs GROQ_API_KEY or XAI_API_KEY in .env) -----------------

smoke:  ## Check the key, model availability, and parameters (costs < $0.01)
	uv run python -m evals.smoke_llm

llm-eval-dry:  ## Print the LLM eval cost estimate without calling any API
	uv run python -m evals.run_llm_eval --dry-run

llm-eval:  ## Multi-model generation eval with LLM judge (budget-capped)
	uv run python -m evals.run_llm_eval

label-relevance:  ## LLM relevance labels for the expanded retrieval benchmark
	uv run python -m evals.label_relevance

results: smoke llm-eval label-relevance eval  ## Everything that needs the key, then the report

# -- serving ------------------------------------------------------------------------

serve:  ## Run the API + demo UI at http://127.0.0.1:8000
	uv run uvicorn cliniq.api.app:app --reload

docker-build:  ## Build the demo image (runs the pipeline inside)
	docker build -t cliniq .

docker-run:  ## Run the demo image on http://127.0.0.1:7860 with .env
	docker run --rm -p 7860:7860 --env-file .env cliniq

deploy-space:  ## Deploy to a Hugging Face Space (Docker Spaces need HF PRO): make deploy-space SPACE=<user>/cliniq [LLM=1]
	@test -n "$(SPACE)" || (echo "usage: make deploy-space SPACE=<hf-user>/cliniq [LLM=1]" && exit 1)
	uv run python scripts/deploy_space.py --space $(SPACE) $(if $(LLM),--with-llm,)

static-demo:  ## Rebuild the static GitHub Pages demo in docs/ (needs GROQ_API_KEY)
	uv run python scripts/build_static_demo.py

# -- quality ------------------------------------------------------------------------

test:  ## Run all tests (integration tests skip until `make pipeline` has run)
	uv run pytest

test-unit:  ## Run fast unit tests only
	uv run pytest tests/unit

lint:  ## Lint, format check, type check
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:  ## Auto-format and fix lint issues
	uv run ruff format .
	uv run ruff check --fix .

clean:  ## Remove generated data, models, and caches (keeps reports/ and the LLM response cache)
	rm -rf data/processed data/corpus/chunks.jsonl data/corpus/chunks_expanded.jsonl models .pytest_cache .mypy_cache .ruff_cache
