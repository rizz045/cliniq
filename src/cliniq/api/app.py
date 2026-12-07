"""ClinIQ HTTP API and demo UI.

Endpoints:
  GET  /                  demo UI (static, no build step)
  GET  /health            liveness plus which components are loaded
  GET  /api/schema        the model's input fields and allowed values
  GET  /api/samples       a few real test-set patients for the demo
  POST /api/assess        risk score + drivers + cited narrative + guardrail report
  GET  /api/review-queue  recent narratives that failed the guardrails
  GET  /metrics           request counts, ungrounded rate, latency per stage, spend

Request validation is generated from the trained feature schema
(models/feature_schema.json): numeric fields are bounded, categorical fields
accept only values seen in training, and unknown fields are rejected (422).

Cost protection for a public demo: requests are rate-limited per client,
LLM narratives share a daily budget (CLINIQ_DEMO_DAILY_BUDGET_USD, default
$1), and responses are cached, so repeat requests are free. Past the budget,
or with no LLM configured, the deterministic template narrative is returned
and the response says so.

Run locally:
    make serve     # uvicorn cliniq.api.app:app --reload
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from cliniq import __version__
from cliniq.agent.clinical_agent import ClinicalReasoningAgent
from cliniq.config import DATA_DIR, MIN_VALIDATED_AGE, MODELS_DIR, PROCESSED_DIR
from cliniq.llm.providers import LLMProvider, TemplateProvider, get_provider
from cliniq.llm.runtime import BudgetExceededError, BudgetGuard, StopRun
from cliniq.risk_model import top_risk_drivers

log = logging.getLogger("cliniq.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"
REVIEW_QUEUE_PATH = Path(os.environ.get("CLINIQ_REVIEW_QUEUE", DATA_DIR / "review_queue.jsonl"))
RATE_LIMIT_PER_MIN = int(os.environ.get("CLINIQ_RATE_LIMIT_PER_MIN", "20"))
DEMO_DAILY_BUDGET_USD = float(os.environ.get("CLINIQ_DEMO_DAILY_BUDGET_USD", "1.00"))
N_SAMPLES = 10
_NUMERIC_MAX = {"time_in_hospital": 365, "age_midpoint": 120}
_DEFAULT_NUMERIC_MAX = 1000


# -- logging ----------------------------------------------------------------------


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload, default=str)


def _configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(_JsonFormatter())
    log.handlers[:] = [handler]
    log.setLevel(logging.INFO)
    log.propagate = False


# -- request models ---------------------------------------------------------------


def build_patient_model(schema: dict[str, Any]) -> type[BaseModel]:
    """Pydantic model for one patient record, generated from the trained
    feature schema so the API cannot drift from the model."""
    fields: dict[str, Any] = {}
    for col in schema["numeric_cols"]:
        upper = _NUMERIC_MAX.get(col, _DEFAULT_NUMERIC_MAX)
        fields[col] = (float | None, Field(default=None, ge=0, le=upper))
    for col in schema["categorical_cols"]:
        allowed: Any = Literal.__getitem__(tuple(schema["categories"][col]))
        fields[col] = (allowed | None, Field(default=None))
    model: type[BaseModel] = create_model("PatientRecord", __config__=ConfigDict(extra="forbid"), **fields)
    return model


# -- runtime state ----------------------------------------------------------------


class RateLimiter:
    """Sliding one-minute window per client key."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            return True


class DailyBudget:
    """A BudgetGuard that resets at midnight UTC."""

    def __init__(self, limit_usd: float):
        self.limit_usd = limit_usd
        self._day = datetime.now(UTC).date()
        self.guard = BudgetGuard(limit_usd)
        self._lock = threading.Lock()

    def current(self) -> BudgetGuard:
        with self._lock:
            today: date = datetime.now(UTC).date()
            if today != self._day:
                self._day, self.guard = today, BudgetGuard(self.limit_usd)
            return self.guard


@dataclass
class Metrics:
    requests: int = 0
    by_provider: dict[str, int] = field(default_factory=dict)
    ungrounded: int = 0
    template_fallbacks: int = 0
    out_of_scope: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    stage_ms: dict[str, deque[float]] = field(default_factory=dict)
    total_ms: deque[float] = field(default_factory=lambda: deque(maxlen=500))
    lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, result: dict[str, Any], provider: str, fallback: bool) -> None:
        with self.lock:
            self.requests += 1
            self.by_provider[provider] = self.by_provider.get(provider, 0) + 1
            self.ungrounded += int(not result["grounded"])
            self.template_fallbacks += int(fallback)
            self.out_of_scope += int(not result["in_scope"])
            self.input_tokens += result["usage"].get("input_tokens", 0)
            self.output_tokens += result["usage"].get("output_tokens", 0)
            for stage, ms in result["trace_ms"].items():
                self.stage_ms.setdefault(stage, deque(maxlen=500)).append(ms)
            self.total_ms.append(sum(result["trace_ms"].values()))

    def snapshot(self) -> dict[str, Any]:
        def pct(values: deque[float], q: float) -> float | None:
            return round(float(np.percentile(list(values), q)), 1) if values else None

        with self.lock:
            return {
                "requests": self.requests,
                "by_provider": dict(self.by_provider),
                "ungrounded": self.ungrounded,
                "ungrounded_rate": round(self.ungrounded / self.requests, 3) if self.requests else None,
                "template_fallbacks": self.template_fallbacks,
                "out_of_scope": self.out_of_scope,
                "tokens": {"input": self.input_tokens, "output": self.output_tokens},
                "latency_ms": {
                    "total": {"p50": pct(self.total_ms, 50), "p95": pct(self.total_ms, 95)},
                    **{s: {"p50": pct(v, 50), "p95": pct(v, 95)} for s, v in self.stage_ms.items()},
                },
            }


class AppState:
    agent: ClinicalReasoningAgent
    template: TemplateProvider
    llm: LLMProvider | None
    llm_error: str | None
    budget: DailyBudget
    patient_model: type[BaseModel]
    samples: list[dict[str, Any]]
    limiter: RateLimiter
    metrics: Metrics
    queue_lock: threading.Lock


state = AppState()


def _load_llm(budget: DailyBudget) -> tuple[LLMProvider | None, str | None]:
    name = os.environ.get("CLINIQ_LLM_PROVIDER", "template")
    if name == "template":
        return None, "no LLM configured (CLINIQ_LLM_PROVIDER=template)"
    try:
        provider = get_provider(name, budget=budget.current()) if name != "anthropic" else get_provider(name)
        return provider, None
    except (RuntimeError, KeyError, ValueError) as e:
        return None, str(e)


def _load_samples(agent: ClinicalReasoningAgent, schema: dict[str, Any]) -> list[dict[str, Any]]:
    """Real test patients for the demo: adults whose drivers have cited
    evidence (highest risk first), plus one under-20 patient to show the
    scope rule. Selection uses prediction and retrieval only (no generation
    or NLI), so startup stays fast."""
    cols = schema["numeric_cols"] + schema["categorical_cols"]
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet").drop_duplicates("patient_nbr")

    def prepare(row: Any) -> tuple[Any, dict[str, Any], float, pd.DataFrame]:
        record = {c: (None if _is_missing(row[c]) else _plain(row[c])) for c in cols}
        X = agent._build_feature_row(record)
        risk = float(agent.calibrator.predict([float(agent.model.predict_proba(X)[:, 1][0])])[0])
        return row, record, risk, X

    adults = test[test["age_midpoint"] >= MIN_VALIDATED_AGE]
    evidenced: list[tuple[Any, dict[str, Any], float]] = []
    for _, candidate in adults.sample(min(400, len(adults)), random_state=21).iterrows():
        row, record, risk, X = prepare(candidate)
        retrieved, _ = agent._retrieve_for_drivers(top_risk_drivers(agent.explainer, X, k=3))
        if sum(1 for chunks in retrieved.values() if chunks) >= 2:
            evidenced.append((row, record, risk))
        if len(evidenced) >= N_SAMPLES - 1:
            break
    evidenced.sort(key=lambda t: -t[2])
    picked = [_sample_entry(i, *t) for i, t in enumerate(evidenced)]
    under_20 = test[test["age_midpoint"] < MIN_VALIDATED_AGE]
    if len(under_20):
        row, record, risk, _ = prepare(under_20.iloc[0])
        entry = _sample_entry(len(picked), row, record, risk)
        entry["label"] += " (under 20: out of scope)"
        picked.append(entry)
    return picked


def _is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def _plain(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v


def _sample_entry(i: int, row: Any, record: dict[str, Any], risk: float) -> dict[str, Any]:
    age = record.get("age_midpoint")
    label = f"Patient {i + 1}: ~{int(age) if age is not None else '?'}y, {int(record.get('number_inpatient') or 0)} prior inpatient, risk {risk:.0%}"
    return {"sample_id": f"s{i + 1}", "encounter_id": f"enc_{row['encounter_id']}", "label": label, "patient": record}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    _configure_logging()
    schema = json.loads((MODELS_DIR / "feature_schema.json").read_text())
    state.template = TemplateProvider()
    state.agent = ClinicalReasoningAgent(provider=state.template)
    state.budget = DailyBudget(DEMO_DAILY_BUDGET_USD)
    state.llm, state.llm_error = _load_llm(state.budget)
    state.patient_model = build_patient_model(schema)
    state.samples = _load_samples(state.agent, schema)
    state.limiter = RateLimiter(RATE_LIMIT_PER_MIN)
    state.metrics = Metrics()
    state.queue_lock = threading.Lock()
    log.info(
        "startup",
        extra={
            "fields": {
                "llm": state.llm.model_id if state.llm else None,
                "llm_unavailable_reason": state.llm_error,
                "entailment": getattr(state.agent.entailment, "name", None),
                "samples": len(state.samples),
            }
        },
    )
    yield


app = FastAPI(
    title="ClinIQ",
    version=__version__,
    description="Explainable 30-day readmission risk with cited, guardrail-checked evidence. "
    "Research demo; not a validated clinical tool.",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    request_id = uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    log.info(
        "request",
        extra={
            "fields": {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - start) * 1000, 1),
            }
        },
    )
    return response


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    return forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")


# -- routes -----------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "llm": state.llm.model_id if state.llm else None,
        "llm_unavailable_reason": state.llm_error,
        "entailment_model": getattr(state.agent.entailment, "name", None),
        "samples": len(state.samples),
    }


@app.get("/api/schema")
def schema() -> dict[str, Any]:
    s = state.agent.schema
    return {
        "numeric": {c: {"min": 0, "max": _NUMERIC_MAX.get(c, _DEFAULT_NUMERIC_MAX)} for c in s["numeric_cols"]},
        "categorical": {c: s["categories"][c] for c in s["categorical_cols"]},
    }


@app.get("/api/samples")
def samples() -> list[dict[str, Any]]:
    return state.samples


class AssessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    patient: dict[str, Any]
    patient_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    narrative: Literal["llm", "template"] = "llm"


@app.post("/api/assess")
def assess(body: AssessRequest, request: Request) -> dict[str, Any]:
    if not state.limiter.allow(_client_key(request)):
        raise HTTPException(status_code=429, detail=f"Rate limit: {RATE_LIMIT_PER_MIN} requests per minute.")
    try:
        patient = state.patient_model.model_validate(body.patient)
    except ValidationError as e:  # unknown field, value outside the training vocabulary, or out of range
        raise RequestValidationError(e.errors(include_url=False, include_context=False)) from e

    provider: LLMProvider = state.template
    note = None
    if body.narrative == "llm":
        if state.llm is None:
            note = f"LLM unavailable ({state.llm_error}); showing the deterministic template narrative."
        else:
            provider = state.llm
            if hasattr(provider, "budget"):
                provider.budget = state.budget.current()
    try:
        result = state.agent.assess(patient.model_dump(), patient_id=body.patient_id or "api", provider=provider)
    except BudgetExceededError:
        note = "Today's demo LLM budget is used up; showing the deterministic template narrative."
        provider = state.template
        result = state.agent.assess(patient.model_dump(), patient_id=body.patient_id or "api", provider=provider)
    except (StopRun, APIError) as e:  # provider quota (e.g. a free tier's daily limit), outage, or timeout
        log.warning("LLM call failed, serving the template narrative: %s", type(e).__name__)
        note = (
            "The LLM provider is unavailable or rate-limited right now; showing the deterministic template narrative."
        )
        provider = state.template
        result = state.agent.assess(patient.model_dump(), patient_id=body.patient_id or "api", provider=provider)

    out = result.to_dict()
    fallback = provider is state.template and body.narrative == "llm"
    state.metrics.record(out, provider.model_id, fallback)
    queued = False
    if not result.grounded:
        queued = True
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "request_id": request.state.request_id,
            "patient_id": result.patient_id,
            "provider": result.provider_used,
            "reasons": result.failure_reasons,
            "narrative": result.narrative,
        }
        with state.queue_lock:
            REVIEW_QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(REVIEW_QUEUE_PATH, "a") as f:
                f.write(json.dumps(entry) + "\n")
    return {**out, "request_id": request.state.request_id, "provider_note": note, "queued_for_review": queued}


@app.get("/api/review-queue")
def review_queue(limit: int = 20) -> list[dict[str, Any]]:
    if not REVIEW_QUEUE_PATH.exists():
        return []
    with state.queue_lock:
        lines = REVIEW_QUEUE_PATH.read_text().splitlines()
    return [json.loads(line) for line in lines[-max(1, min(limit, 200)) :]][::-1]


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    guard = state.budget.current()
    return {
        **state.metrics.snapshot(),
        "llm_spend_today_usd": round(guard.spent_usd, 4),
        "llm_daily_budget_usd": guard.limit_usd,
    }
