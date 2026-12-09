# ClinIQ demo image: FastAPI + UI, trained model, curated corpus, NLI guardrail.
#
# No data or model artifacts are committed to the repository, so the build
# runs the pipeline: it downloads the UCI dataset (checksum-verified), trains
# and calibrates the model, builds the corpus, and pre-downloads the NLI
# model, so the container starts without network access to model hubs.
#
#   docker build -t cliniq .
#   docker run --rm -p 7860:7860 --env-file .env \
#     -e CLINIQ_LLM_PROVIDER=groq -e CLINIQ_LLM_MODEL=openai/gpt-oss-20b cliniq
#
# Runs as uid 1000 on port 7860, as Hugging Face Spaces requires.

FROM python:3.12-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv

RUN useradd --create-home --uid 1000 user
USER user
WORKDIR /home/user/app
# UV_NO_CACHE: without a cache mount, uv's download cache would be baked into
# the image next to the installed packages. UV_HTTP_TIMEOUT: on a slow
# connection, a download can stall past uv's 30 s default while torch and
# ~190 other packages download in parallel.
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_HTTP_TIMEOUT=300 \
    HF_HOME=/home/user/.cache/huggingface \
    PATH="/home/user/app/.venv/bin:$PATH"

# Dependencies first (cached layer): CPU-only torch via the ml extra, no dev tools.
COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra ml --no-install-project

COPY --chown=user src ./src
COPY --chown=user configs ./configs
COPY --chown=user data/corpus/sources.json ./data/corpus/sources.json
RUN uv sync --locked --no-dev --extra ml

# Artifacts: data -> model -> corpus; the raw CSVs are not needed at runtime.
RUN python -m cliniq.data_prep \
    && python -m cliniq.risk_model \
    && python -m cliniq.rag.build_corpus \
    && rm -rf data/raw
RUN python -c "from cliniq.guardrails.entailment import download_model; download_model()"

# Model weights are baked in: no hub calls at runtime.
ENV HF_HUB_OFFLINE=1 \
    CLINIQ_ENTAILMENT=on \
    CLINIQ_DEMO_DAILY_BUDGET_USD=1.00

EXPOSE 7860
CMD ["uvicorn", "cliniq.api.app:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
