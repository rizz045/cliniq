"""Provider-agnostic LLM interface for the narrative-generation step.

Every provider implements ``generate(prompt, context) -> str``, plus two
richer calls the agent and the evaluators use:

  complete(prompt, system=...)               -> LLMResponse (text + usage)
  complete_json(prompt, schema, system=...)  -> LLMResponse (parsed JSON + usage)

Providers, selected with CLINIQ_LLM_PROVIDER (model with CLINIQ_LLM_MODEL):

  template   default; deterministic, offline, no API key
  xai        Grok via https://api.x.ai/v1            (XAI_API_KEY)
  groq       Groq via https://api.groq.com/openai/v1 (GROQ_API_KEY)
  openai     OpenAI                                  (OPENAI_API_KEY)
  ollama     Ollama server, local or remote          (OLLAMA_HOST, default localhost)
  anthropic  Claude via the Anthropic SDK            (ANTHROPIC_API_KEY)

xai, groq, openai, and ollama all speak the OpenAI Chat Completions protocol,
so one class (``OpenAICompatibleProvider``) built on the official ``openai``
SDK serves all four; only base_url, key, and per-model capabilities (from
configs/llm.toml) differ. The SDK retries 429/5xx and connection errors with
exponential backoff that honours Retry-After.

``context`` carries the same structured facts (risk score, SHAP drivers,
retrieved passages) that are rendered into ``prompt``. Generative providers
send ``prompt``; TemplateProvider renders from ``context``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from cliniq.guardrails.structured import DISCLAIMER, NO_EVIDENCE_SENTENCE
from cliniq.llm import ollama
from cliniq.llm.runtime import (
    BudgetGuard,
    ContextWindowError,
    ModelSpec,
    ProviderUnavailable,
    RateLimitStop,
    ResponseCache,
    Usage,
    UsageLedger,
    cost_usd,
    estimate_tokens,
    model_spec,
    provider_settings,
)

JSON_INSTRUCTION = (
    "\n\nRespond with a single JSON object that matches the requested structure. No prose, no code fences."
)

OPENAI_COMPATIBLE = ("xai", "groq", "openai", "ollama")

# Seconds to wait for a connection to a self-hosted Ollama server.
OLLAMA_CONNECT_TIMEOUT_S = 10.0

log = logging.getLogger(__name__)

# Rough output-size priors for the budget guard's pre-call estimate.
_EXPECTED_OUTPUT_TOKENS = {False: 600, True: 2500}


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set; it is required for this LLM provider. Add it to .env.")
    return value


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def parse_json_loose(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a JSON object from model output, tolerating code fences and
    leading/trailing prose. Returns (data, None) or (None, error)."""
    if not text or not text.strip():
        return None, "empty response"
    candidate = _FENCE_RE.sub("", _THINK_RE.sub("", text).strip())
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            return None, "response is not JSON"
        try:
            data = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as e:
            return None, f"invalid JSON: {e.msg}"
    if not isinstance(data, dict):
        return None, "JSON is not an object"
    return data, None


@dataclass
class LLMResponse:
    text: str
    data: dict[str, Any] | None = None
    error: str | None = None
    usage: Usage = field(default_factory=Usage)
    model: str = ""


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, context: dict[str, Any] | None = None) -> str: ...

    @property
    def model_id(self) -> str:
        return type(self).__name__

    def complete(self, prompt: str, *, system: str | None = None, context: dict[str, Any] | None = None) -> LLMResponse:
        full = f"{system}\n\n{prompt}" if system else prompt
        return LLMResponse(text=self.generate(full, context), model=self.model_id)

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        context: dict[str, Any] | None = None,
        schema_name: str = "response",
    ) -> LLMResponse:
        """Default: request JSON in the prompt and parse leniently. Providers
        with native structured output override this."""
        full = (f"{system}\n\n" if system else "") + prompt + JSON_INSTRUCTION
        text = self.generate(full, context)
        data, error = parse_json_loose(text)
        return LLMResponse(text=text, data=data, error=error, model=self.model_id)


class TemplateProvider(LLMProvider):
    """Deterministic narrative built from structured context.

    Every number comes from the model upstream and every clinical sentence is
    a verbatim quote of a retrieved chunk, so the output cannot contain an
    unsupported claim. That makes it a reproducible baseline for the
    guardrail and eval harness: if its output fails the groundedness check,
    the cause is retrieval, not generation. The prose is mechanical; use a
    generative provider for fluent narratives.
    """

    @property
    def model_id(self) -> str:
        return "template"

    @staticmethod
    def risk_sentence(ctx: dict[str, Any]) -> str:
        return (
            f"Estimated 30-day readmission risk: {ctx.get('risk_score', 0) * 100:.1f}% "
            f"(cohort base rate: {ctx.get('base_rate', 0) * 100:.1f}%)."
        )

    def generate(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        ctx = context or {}
        lines = [self.risk_sentence(ctx)]
        retrieved = ctx.get("retrieved_by_driver", {})
        for d in ctx.get("drivers", []):
            feature, value = d["feature"], d["value"]
            lines.append(f"\nContributing factor -- {feature} = {value}:")
            hits = retrieved.get(feature, [])
            if hits:
                top = hits[0]
                lines.append(f'  "{top["text"]}" ({top["authors"]}, {top["year"]})')
            else:
                lines.append(f"  {NO_EVIDENCE_SENTENCE}")
        lines.append(f"\n{DISCLAIMER}")
        return "\n".join(lines)

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        context: dict[str, Any] | None = None,
        schema_name: str = "response",
    ) -> LLMResponse:
        """Structured output: the risk sentence plus, for each driver with
        evidence, its top passage quoted verbatim and cited by chunk ID."""
        ctx = context or {}
        retrieved = ctx.get("retrieved_by_driver", {})
        drivers = []
        for d in ctx.get("drivers", []):
            hits = retrieved.get(d["feature"], [])
            if hits:
                top = hits[0]
                drivers.append(
                    {
                        "feature": d["feature"],
                        "sentences": [{"text": f'"{top["text"]}"', "citations": [top.get("chunk_id", "")]}],
                    }
                )
        data = {"risk_summary": self.risk_sentence(ctx), "drivers": drivers}
        return LLMResponse(text=json.dumps(data), data=data, model=self.model_id)


class OpenAICompatibleProvider(LLMProvider):
    """Any OpenAI-Chat-Completions endpoint (xAI, Groq, OpenAI, Ollama).

    Adds, on top of the SDK: an on-disk response cache, token/cost accounting
    from configs/llm.toml prices, an optional spend cap, and capability
    fallbacks. Structured output uses the strongest mode the model supports
    (json_schema -> json_object -> prompt) and steps down automatically if
    the endpoint rejects a mode; unsupported parameters such as
    reasoning_effort are dropped the same way. Each fallback is recorded in
    ``self.fallbacks`` so the smoke test can report it.
    """

    def __init__(
        self,
        provider: str = "xai",
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any = None,
        cache: ResponseCache | None = None,
        budget: BudgetGuard | None = None,
        ledger: UsageLedger | None = None,
        timeout: float = 180.0,
        max_retries: int = 5,
    ):
        if provider not in OPENAI_COMPATIBLE:
            raise ValueError(f"{provider!r} is not an OpenAI-compatible provider: {OPENAI_COMPATIBLE}")
        settings = provider_settings(provider)
        model = model or os.environ.get(f"{provider.upper()}_MODEL") or settings["default_model"]
        self.provider = provider
        self.spec: ModelSpec = model_spec(model, provider=provider)
        self.base_url = base_url or (
            os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/v1"
            if provider == "ollama"
            else settings["base_url"]
        )
        if client is None:
            from openai import OpenAI, Timeout

            key_env = settings.get("api_key_env") or ""
            key = api_key or (_require_env(key_env) if key_env else "not-needed")
            # A self-hosted server that is off never refuses the connection
            # (over Tailscale the packets just go nowhere), so without a short
            # connect timeout each attempt would wait the full read timeout.
            limit = Timeout(timeout, connect=OLLAMA_CONNECT_TIMEOUT_S) if provider == "ollama" else timeout
            client = OpenAI(api_key=key, base_url=self.base_url, timeout=limit, max_retries=max_retries)
        self.client = client
        self.cache = cache if cache is not None else ResponseCache()
        self.budget = budget
        self.ledger = ledger
        self.fallbacks: list[str] = []
        self._unsupported: set[str] = set()
        self._max_tokens = self.spec.max_tokens
        # Longest total wait for per-minute rate limits within one call;
        # anything longer (e.g. a daily quota) raises RateLimitStop.
        self.max_rate_wait_s = float(os.environ.get("CLINIQ_RATE_LIMIT_MAX_WAIT_S", "300"))
        # Ollama only: the context window the server loaded the model with.
        self._server_context: int | None = None
        self._context_reads = 0

    @property
    def model_id(self) -> str:
        return f"{self.provider}:{self.spec.name}"

    # -- request plumbing ---------------------------------------------------

    def _params(self, messages: list[dict[str, str]], response_format: dict[str, Any] | None) -> dict[str, Any]:
        token_param = "max_completion_tokens" if "max_tokens" in self._unsupported else "max_tokens"
        params: dict[str, Any] = {"model": self.spec.name, "messages": messages, token_param: self._max_tokens}
        if self.spec.temperature is not None:
            params["temperature"] = self.spec.temperature
        if self.spec.reasoning_effort and "reasoning_effort" not in self._unsupported:
            params["reasoning_effort"] = self.spec.reasoning_effort
        if response_format is not None:
            params["response_format"] = response_format
        return params

    def _estimate_cost(self, messages: list[dict[str, str]]) -> float | None:
        in_tokens = sum(estimate_tokens(m["content"]) for m in messages)
        expected = self.spec.expected_output_tokens or _EXPECTED_OUTPUT_TOKENS[self.spec.reasoning]
        out_tokens = min(expected, self._max_tokens)
        return cost_usd(self.spec, in_tokens, out_tokens)

    def _usage(self, raw: dict[str, int], latency_s: float, cache_hit: bool) -> Usage:
        cost = cost_usd(self.spec, raw["input_tokens"], raw["output_tokens"], raw.get("cached_input_tokens", 0))
        return Usage(
            calls=1,
            cache_hits=int(cache_hit),
            input_tokens=raw["input_tokens"],
            cached_input_tokens=raw.get("cached_input_tokens", 0),
            output_tokens=raw["output_tokens"],
            reasoning_tokens=raw.get("reasoning_tokens", 0),
            latency_s=latency_s,
            cost_usd=cost,
            fresh_cost_usd=0.0 if cache_hit else cost,
        )

    @staticmethod
    def _raw_usage(resp: Any) -> dict[str, int]:
        u = resp.usage
        if u is None:
            return {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
        prompt = u.prompt_tokens or 0
        completion = u.completion_tokens or 0
        total = u.total_tokens or prompt + completion
        details = getattr(u, "completion_tokens_details", None)
        reasoning = (getattr(details, "reasoning_tokens", 0) if details else 0) or 0
        prompt_details = getattr(u, "prompt_tokens_details", None)
        cached = (getattr(prompt_details, "cached_tokens", 0) if prompt_details else 0) or 0
        # OpenAI counts reasoning inside completion_tokens; xAI reports it
        # separately (total = prompt + completion + reasoning). Either way,
        # everything beyond the prompt is billed as output.
        return {
            "input_tokens": prompt,
            "cached_input_tokens": cached,
            "output_tokens": max(completion, total - prompt),
            "reasoning_tokens": reasoning,
        }

    def _create(self, params: dict[str, Any]) -> Any:
        """One API call. Per-minute rate limits that outlast the SDK's own
        retries are waited out here (up to ``max_rate_wait_s`` in total);
        a daily quota, exhausted credits, or a longer wait raises
        ``RateLimitStop`` so the caller can stop cleanly. An endpoint that
        stays unreachable through the SDK's retries raises
        ``ProviderUnavailable`` (also a clean stop)."""
        from openai import APIConnectionError, RateLimitError

        waited = 0.0
        while True:
            try:
                return self.client.chat.completions.create(**params)
            except APIConnectionError as e:  # includes timeouts
                raise ProviderUnavailable(self.spec.name, self.provider, f"{type(e).__name__}: {_short(e)}") from e
            except RateLimitError as e:
                wait = _retry_after_s(e)
                text = str(e).lower()
                if getattr(e, "code", None) == "insufficient_quota" or "credit" in text:
                    raise RateLimitStop(self.spec.name, None, _short(e, 240)) from e
                step = wait if wait is not None else 30.0
                if (_PER_DAY_RE.search(text) and step > 60) or waited + step > self.max_rate_wait_s:
                    raise RateLimitStop(self.spec.name, wait, _short(e, 240)) from e
                log.warning("%s: rate limited, waiting %.0fs", self.spec.name, step)
                time.sleep(step + 0.25)
                waited += step

    def _fit_max_tokens(self, e: Exception) -> int | None:
        """A smaller max_tokens for a 413 'request too large' whose message
        reports the per-minute limit and the requested tokens (Groq), or
        None if shrinking cannot help."""
        m = re.search(r"Limit\s+(\d+),\s*Requested\s+(\d+)", str(e))
        if not m:
            return None
        limit, requested = map(int, m.groups())
        new = self._max_tokens - (requested - limit) - 256
        return new if 512 <= new < self._max_tokens else None

    def _check_context(self, prompt_tokens: int) -> None:
        """Ollama's OpenAI-compatible endpoint cannot set the context window
        per request, and the server cuts over-long prompts without an error.
        So each prompt plus the output budget is checked against the window
        the server actually loaded the model with (read once from its native
        API; the check is skipped, with a warning, if that is unavailable)."""
        if self._server_context is None and self._context_reads < 3:
            self._context_reads += 1
            try:
                self._server_context = ollama.status(self.base_url, self.spec.name).get("context_length")
            except OSError as e:
                log.warning("%s: could not read Ollama's context window (%s)", self.spec.name, type(e).__name__)
            if self._server_context is None and self._context_reads == 3:
                log.warning("%s: Ollama context window unknown; prompt truncation is not checked", self.spec.name)
        ctx = self._server_context
        if ctx and prompt_tokens + self._max_tokens > ctx:
            raise ContextWindowError(self.spec.name, ctx, prompt_tokens, self._max_tokens)

    def _chat(self, messages: list[dict[str, str]], response_format: dict[str, Any] | None = None) -> tuple[str, Usage]:
        from openai import APIStatusError, BadRequestError

        params = self._params(messages, response_format)
        key = ResponseCache.key({"base_url": self.base_url, **params})
        hit = self.cache.get(key)
        if hit is not None:
            usage = self._usage(hit["usage"], hit.get("latency_s", 0.0), cache_hit=True)
            if self.ledger is not None:
                self.ledger.add(self.spec.name, usage)
            return hit["text"], usage

        reserved = self.budget.reserve(self._estimate_cost(messages)) if self.budget else 0.0
        start = time.perf_counter()
        try:
            resp = self._create(params)
        except BadRequestError as e:
            if self.budget:
                self.budget.commit(reserved, 0.0)
            failed = _failed_generation(e)
            if failed is not None:
                # The endpoint checked the model's JSON itself and rejected it
                # (Groq: json_validate_failed). That is a failure of the
                # model's output, not of the request: hand the rejected text
                # to the caller's parser and retry logic instead of raising.
                # The provider reports no token usage for these.
                latency = time.perf_counter() - start
                raw = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
                usage = self._usage(raw, latency, cache_hit=False)
                if self.ledger is not None:
                    self.ledger.add(self.spec.name, usage)
                self.cache.put(
                    key,
                    {
                        "text": failed,
                        "usage": raw,
                        "latency_s": latency,
                        "model": self.spec.name,
                        "finish_reason": "provider_json_validation_failed",
                    },
                )
                return failed, usage
            message = str(e).lower()
            if "reasoning_effort" in params and "reasoning" in message:
                self._unsupported.add("reasoning_effort")
                self.fallbacks.append(f"{self.spec.name}: dropped reasoning_effort ({_short(e)})")
                return self._chat(messages, response_format)
            if "max_tokens" in params and "max_tokens" in message:
                self._unsupported.add("max_tokens")
                self.fallbacks.append(f"{self.spec.name}: switched to max_completion_tokens ({_short(e)})")
                return self._chat(messages, response_format)
            raise
        except APIStatusError as e:
            if self.budget:
                self.budget.commit(reserved, 0.0)
            if e.status_code == 413 and (smaller := self._fit_max_tokens(e)) is not None:
                self.fallbacks.append(
                    f"{self.spec.name}: max_tokens {self._max_tokens} -> {smaller} to fit the per-minute token limit"
                )
                self._max_tokens = smaller
                return self._chat(messages, response_format)
            raise
        except Exception:
            if self.budget:
                self.budget.commit(reserved, 0.0)
            raise
        latency = time.perf_counter() - start

        text = (resp.choices[0].message.content or "") if resp.choices else ""
        raw = self._raw_usage(resp)
        usage = self._usage(raw, latency, cache_hit=False)
        if self.budget:
            self.budget.commit(reserved, usage.cost_usd)
        if self.provider == "ollama":
            # Before caching: a truncated prompt's answer must not be kept.
            self._check_context(raw["input_tokens"])
        if self.ledger is not None:
            self.ledger.add(self.spec.name, usage)
        if text:
            self.cache.put(
                key,
                {
                    "text": text,
                    "usage": raw,
                    "latency_s": latency,
                    "model": getattr(resp, "model", self.spec.name),
                    "finish_reason": resp.choices[0].finish_reason if resp.choices else None,
                },
            )
        return text, usage

    # -- public API ---------------------------------------------------------

    def generate(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        return self.complete(prompt).text

    def complete(self, prompt: str, *, system: str | None = None, context: dict[str, Any] | None = None) -> LLMResponse:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        text, usage = self._chat(messages)
        return LLMResponse(text=text, usage=usage, model=self.model_id)

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        context: dict[str, Any] | None = None,
        schema_name: str = "response",
    ) -> LLMResponse:
        from openai import BadRequestError

        ladder = {"json_schema": ["json_schema", "json_object", "prompt"], "json_object": ["json_object", "prompt"]}
        modes = [m for m in ladder.get(self.spec.structured, ["prompt"]) if m not in self._unsupported] or ["prompt"]
        total = Usage()
        last_error: BadRequestError | None = None
        for mode in modes:
            response_format: dict[str, Any] | None
            user = prompt
            if mode == "json_schema":
                response_format = {
                    "type": "json_schema",
                    "json_schema": {"name": schema_name, "schema": schema, "strict": True},
                }
            elif mode == "json_object":
                # json_object mode requires the word "JSON" in the messages.
                response_format = {"type": "json_object"}
                user = prompt + JSON_INSTRUCTION + "\nJSON schema:\n" + json.dumps(schema)
            else:
                response_format = None
                user = prompt + JSON_INSTRUCTION + "\nJSON schema:\n" + json.dumps(schema)
            messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
            try:
                text, usage = self._chat(messages, response_format)
            except BadRequestError as e:
                if mode != "prompt" and any(s in str(e).lower() for s in ("response_format", "json_schema", "schema")):
                    self._unsupported.add(mode)
                    self.fallbacks.append(f"{self.spec.name}: {mode} rejected, falling back ({_short(e)})")
                    last_error = e
                    continue
                raise
            total = total + usage
            data, error = parse_json_loose(text)
            return LLMResponse(text=text, data=data, error=error, usage=total, model=self.model_id)
        raise last_error if last_error else RuntimeError("no structured-output mode available")


class AnthropicProvider(LLMProvider):
    """Claude via the official Anthropic SDK (retries built in). JSON output
    is requested in the prompt and parsed leniently."""

    def __init__(
        self, api_key: str | None = None, model: str | None = None, client: Any = None, max_tokens: int = 1500
    ):
        self.api_key = api_key or _require_env("ANTHROPIC_API_KEY")
        self.model = model or os.environ.get("ANTHROPIC_MODEL") or provider_settings("anthropic")["default_model"]
        self.max_tokens = max_tokens
        if client is None:
            import anthropic

            client = anthropic.Anthropic(api_key=self.api_key, max_retries=5, timeout=180.0)
        self.client = client

    @property
    def model_id(self) -> str:
        return f"anthropic:{self.model}"

    def complete(self, prompt: str, *, system: str | None = None, context: dict[str, Any] | None = None) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        start = time.perf_counter()
        resp = self.client.messages.create(**kwargs)
        text = "".join(getattr(block, "text", "") for block in resp.content)
        usage = Usage(
            calls=1,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_s=time.perf_counter() - start,
            cost_usd=None,
            fresh_cost_usd=None,
        )
        return LLMResponse(text=text, usage=usage, model=self.model_id)

    def generate(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        return self.complete(prompt).text

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        context: dict[str, Any] | None = None,
        schema_name: str = "response",
    ) -> LLMResponse:
        resp = self.complete(prompt + JSON_INSTRUCTION + "\nJSON schema:\n" + json.dumps(schema), system=system)
        resp.data, resp.error = parse_json_loose(resp.text)
        return resp


_PER_DAY_RE = re.compile(r"per day|\b(?:tpd|rpd)\b", re.IGNORECASE)
_TRY_AGAIN_RE = re.compile(r"try again in\s+(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?", re.IGNORECASE)
_TRY_AGAIN_MS_RE = re.compile(r"try again in\s+([\d.]+)ms", re.IGNORECASE)
_ACCOUNT_ID_RES = (
    re.compile(r"\borg[_-][A-Za-z0-9]+", re.IGNORECASE),
    re.compile(r"\b(?:xai|gsk|sk|hf)[-_][A-Za-z0-9_-]{8,}"),
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE),
)


def _retry_after_s(e: Exception) -> float | None:
    """Seconds until a rate limit clears: the Retry-After header, else the
    'try again in 7m12.5s' hint in the message (Groq), else None."""
    headers = getattr(getattr(e, "response", None), "headers", None)
    try:
        if headers is not None and headers.get("retry-after") is not None:
            return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        pass
    text = str(e)
    if m := _TRY_AGAIN_MS_RE.search(text):
        return float(m.group(1)) / 1000
    m = _TRY_AGAIN_RE.search(text)
    if m and any(m.groups()):
        h, minutes, s = m.groups()
        return int(h or 0) * 3600 + int(minutes or 0) * 60 + float(s or 0)
    return None


def _failed_generation(e: Exception) -> str | None:
    """The rejected model output if this 400 is the provider's own JSON
    validation failing, else None."""
    body = getattr(e, "body", None)
    body = body if isinstance(body, dict) else {}
    if getattr(e, "code", None) == "json_validate_failed" or "failed_generation" in body:
        return str(body.get("failed_generation") or "")
    return None


def _scrub(text: str) -> str:
    """Remove account identifiers (organization IDs, key-shaped strings,
    UUIDs) from provider error text before it is printed or saved in a
    report."""
    for pattern in _ACCOUNT_ID_RES:
        text = pattern.sub("<redacted>", text)
    return text


def _short(e: Exception, limit: int = 160) -> str:
    msg = _scrub(str(e).replace("\n", " "))
    return msg if len(msg) <= limit else msg[:limit] + "..."


PROVIDER_NAMES = ("template", *OPENAI_COMPATIBLE, "anthropic")


def get_provider(name: str | None = None, model: str | None = None, **kwargs: Any) -> LLMProvider:
    name = name or os.environ.get("CLINIQ_LLM_PROVIDER", "template")
    model = model or os.environ.get("CLINIQ_LLM_MODEL") or None
    if name == "template":
        return TemplateProvider()
    if name == "anthropic":
        return AnthropicProvider(model=model)
    if name in OPENAI_COMPATIBLE:
        return OpenAICompatibleProvider(name, model, **kwargs)
    raise ValueError(f"Unknown provider {name!r}. Choose from: {sorted(PROVIDER_NAMES)}")


def provider_for_model(model: str, **kwargs: Any) -> LLMProvider:
    """Construct the right provider for a model configured in llm.toml."""
    if model == "template":
        return TemplateProvider()
    spec = model_spec(model)
    if spec.provider == "anthropic":
        return AnthropicProvider(model=model)
    return OpenAICompatibleProvider(spec.provider, model, **kwargs)
