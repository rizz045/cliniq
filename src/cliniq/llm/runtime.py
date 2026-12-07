"""Shared runtime for LLM calls: model registry, usage and cost accounting,
an on-disk response cache, and a spend cap.

- ``configs/llm.toml`` is the single source of truth for providers, model
  capabilities, prices, and evaluation profiles.
- ``ResponseCache`` stores every completed API response under a hash of the
  full request. Re-running an evaluation is free and deterministic, and a run
  interrupted by a rate limit or budget cap resumes where it stopped.
- ``BudgetGuard`` refuses a call whose estimated cost would push fresh spend
  past a limit, so an evaluation cannot overspend by more than the calls
  already in flight.

Short retries (429/5xx, connection errors) are left to the official SDKs,
which back off and honour Retry-After up to two minutes. Longer provider
limits, such as a free tier's daily token quota, raise ``RateLimitStop``;
like ``BudgetExceededError`` it is a ``StopRun``, which the evals catch to
stop cleanly and resume from the cache on the next run.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import tomllib
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from cliniq.config import CACHE_DIR, CONFIGS_DIR

LLM_CONFIG_PATH = CONFIGS_DIR / "llm.toml"


@lru_cache(maxsize=1)
def load_llm_config(path: Path = LLM_CONFIG_PATH) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    input_per_m: float | None = None
    cached_input_per_m: float | None = None
    output_per_m: float | None = None
    reasoning: bool = False
    reasoning_effort: str | None = None
    temperature: float | None = None
    max_tokens: int = 1500
    structured: str = "json_object"  # json_schema | json_object | prompt
    # Planning only: typical output (incl. reasoning) per call, and a free
    # tier's daily token quota. Used by the dry-run estimates.
    expected_output_tokens: int | None = None
    tokens_per_day: int | None = None

    @property
    def priced(self) -> bool:
        return self.input_per_m is not None and self.output_per_m is not None


def model_spec(name: str, provider: str | None = None) -> ModelSpec:
    """Spec for a configured model, or a conservative default for an
    unconfigured one (no price, prompt-only JSON) so any model ID still works."""
    models = load_llm_config().get("models", {})
    if name in models:
        return ModelSpec(name=name, **models[name])
    if provider is None:
        raise KeyError(f"Model {name!r} is not in {LLM_CONFIG_PATH.name}; pass provider= to use it unconfigured.")
    return ModelSpec(name=name, provider=provider)


def provider_settings(provider: str) -> dict[str, Any]:
    providers = load_llm_config().get("providers", {})
    if provider not in providers:
        raise KeyError(f"Unknown provider {provider!r}. Configured: {sorted(providers)}")
    return dict(providers[provider])


def default_profile_name() -> str:
    """CLINIQ_EVAL_PROFILE if set; otherwise the profile whose key is
    present (Groq first, since its free plan needs no credits)."""
    if name := os.environ.get("CLINIQ_EVAL_PROFILE"):
        return name
    profiles = load_llm_config().get("profiles", {})
    for name in sorted(profiles, key=lambda n: n != "groq"):
        env = provider_settings(model_spec(profiles[name]["judge"]).provider).get("api_key_env")
        if env and os.environ.get(env):
            return name
    return "groq"


def eval_profile(name: str | None = None) -> dict[str, Any]:
    name = name or default_profile_name()
    profiles = load_llm_config().get("profiles", {})
    if name not in profiles:
        raise KeyError(f"Unknown eval profile {name!r}. Configured: {sorted(profiles)}")
    return {"name": name, **profiles[name]}


@dataclass
class Usage:
    """Token counts and cost for one or more calls.

    ``output_tokens`` is everything billed as output, including reasoning
    tokens. ``cost_usd`` is what the calls cost (or would have cost) at list
    price; ``fresh_cost_usd`` excludes responses served from the cache, so it
    is what was actually spent in this run.
    """

    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float | None = 0.0
    fresh_cost_usd: float | None = 0.0

    def __add__(self, other: Usage) -> Usage:
        def _sum(a: float | None, b: float | None) -> float | None:
            return None if a is None or b is None else a + b

        return Usage(
            calls=self.calls + other.calls,
            cache_hits=self.cache_hits + other.cache_hits,
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            latency_s=self.latency_s + other.latency_s,
            cost_usd=_sum(self.cost_usd, other.cost_usd),
            fresh_cost_usd=_sum(self.fresh_cost_usd, other.fresh_cost_usd),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("cost_usd", "fresh_cost_usd"):
            if d[k] is not None:
                d[k] = round(d[k], 6)
        d["latency_s"] = round(d["latency_s"], 3)
        return d


def cost_usd(spec: ModelSpec, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float | None:
    if not spec.priced:
        return None
    assert spec.input_per_m is not None and spec.output_per_m is not None
    cached_rate = spec.cached_input_per_m if spec.cached_input_per_m is not None else spec.input_per_m
    uncached = max(input_tokens - cached_input_tokens, 0)
    return (uncached * spec.input_per_m + cached_input_tokens * cached_rate + output_tokens * spec.output_per_m) / 1e6


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English)."""
    return max(1, len(text) // 4)


class StopRun(RuntimeError):
    """A limit that ends an evaluation run early. Completed responses are
    already cached, so re-running resumes where the run stopped."""


class BudgetExceededError(StopRun):
    pass


class RateLimitStop(StopRun):
    """A provider limit too long to wait out in-process (typically a free
    tier's daily token or request quota)."""

    def __init__(self, model: str, wait_s: float | None, detail: str):
        self.model = model
        self.wait_s = wait_s
        self.detail = detail
        when = f"; try again in about {format_duration(wait_s)}" if wait_s else ""
        super().__init__(f"{model}: provider rate limit{when} ({detail})")


class ProviderUnavailable(StopRun):
    """The endpoint could not be reached even after the SDK's retries (for a
    self-hosted server: it is off, asleep, or off the network). The message
    names the provider, not the address, because it lands in saved reports."""

    def __init__(self, model: str, provider: str, detail: str):
        self.model = model
        hint = " (check that the machine is awake and OLLAMA_HOST is right)" if provider == "ollama" else ""
        super().__init__(f"{model}: cannot reach the {provider} server{hint}: {detail}")


class ContextWindowError(StopRun):
    """A self-hosted server's context window is too small for the prompt plus
    the output budget, so the server would silently cut the prompt."""

    def __init__(self, model: str, context: int, prompt_tokens: int, max_tokens: int):
        self.context = context
        super().__init__(
            f"{model}: the server's context window is {context} tokens, too small for a {prompt_tokens}-token "
            f"prompt plus up to {max_tokens} output tokens. Set OLLAMA_CONTEXT_LENGTH=8192 (or more) on the "
            "Ollama server and restart it."
        )


def format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m{s:02d}s" if m else f"{s}s"


class BudgetGuard:
    """Thread-safe cap on fresh (non-cached) spend.

    ``reserve()`` is called before a request with an estimate and raises if
    the estimate would cross the limit; ``commit()`` replaces the estimate
    with the actual cost once the response arrives.
    """

    def __init__(self, limit_usd: float | None, persist_path: Path | None = None):
        self.limit_usd = limit_usd
        self.persist_path = persist_path
        self.spent_usd = 0.0
        if persist_path is not None and persist_path.exists():
            self.spent_usd = float(json.loads(persist_path.read_text()).get("spent_usd", 0.0))
        self._reserved = 0.0
        self._lock = threading.Lock()

    @classmethod
    def for_profile(cls, profile: str, limit_usd: float) -> BudgetGuard:
        """A guard whose spend accumulates across runs of one eval profile,
        so separate commands share a single cap."""
        return cls(limit_usd, persist_path=CACHE_DIR / f"spend-{profile}.json")

    def reserve(self, estimate_usd: float | None) -> float:
        estimate = estimate_usd or 0.0
        with self._lock:
            if self.limit_usd is not None and self.spent_usd + self._reserved + estimate > self.limit_usd:
                raise BudgetExceededError(
                    f"Budget cap ${self.limit_usd:.2f} reached (spent ${self.spent_usd:.4f}, "
                    f"next call estimated ${estimate:.4f}). Raise CLINIQ_BUDGET_USD to continue; "
                    "cached responses are kept, so a re-run resumes here."
                    + (f" Cumulative spend is tracked in {self.persist_path}." if self.persist_path else "")
                )
            self._reserved += estimate
        return estimate

    def commit(self, reserved_usd: float, actual_usd: float | None) -> None:
        with self._lock:
            self._reserved -= reserved_usd
            self.spent_usd += actual_usd or 0.0
            if self.persist_path is not None and actual_usd:
                self.persist_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.persist_path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"spent_usd": round(self.spent_usd, 6), "limit_usd": self.limit_usd}))
                tmp.replace(self.persist_path)


class ResponseCache:
    """Content-addressed JSON cache of raw API responses.

    The key is a SHA-256 of the full request (endpoint, model, messages, and
    every sampling/format parameter), so any change to the prompt or settings
    is a miss. Writes are atomic (temp file + rename), so concurrent workers
    and interrupted runs never leave a partial entry.
    """

    def __init__(self, directory: Path | None = None, enabled: bool | None = None):
        self.directory = directory or CACHE_DIR / "llm"
        if enabled is None:
            enabled = os.environ.get("CLINIQ_LLM_CACHE", "1") != "0"
        self.enabled = enabled

    @staticmethod
    def key(request: dict[str, Any]) -> str:
        blob = json.dumps(request, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.exists():
            return None
        with open(path) as f:
            return json.load(f)

    def put(self, key: str, value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "w") as f:
            json.dump(value, f, ensure_ascii=False)
        tmp.replace(path)


@dataclass
class UsageLedger:
    """Thread-safe running total of usage, broken down by model."""

    by_model: dict[str, Usage] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, model: str, usage: Usage) -> None:
        with self._lock:
            self.by_model[model] = self.by_model.get(model, Usage()) + usage

    def total(self) -> Usage:
        with self._lock:
            total = Usage()
            for u in self.by_model.values():
                total = total + u
            return total

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {m: u.to_dict() for m, u in self.by_model.items()}
