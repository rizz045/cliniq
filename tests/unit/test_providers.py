"""OpenAI-compatible provider plumbing against a fake client: usage and cost
accounting, the response cache, structured-output fallbacks, and the budget
guard. No network."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from cliniq.llm.providers import OpenAICompatibleProvider, TemplateProvider, parse_json_loose, provider_for_model
from cliniq.llm.runtime import (
    BudgetExceededError,
    BudgetGuard,
    ContextWindowError,
    ProviderUnavailable,
    RateLimitStop,
    ResponseCache,
    UsageLedger,
    model_spec,
)

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}


def _response(content: str, prompt: int = 100, completion: int = 20, total: int | None = None, reasoning: int = 0):
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total if total is not None else prompt + completion,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
    )
    choice = SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=usage, model="fake")


def _bad_request(message: str) -> openai.BadRequestError:
    request = httpx.Request("POST", "https://api.example/v1/chat/completions")
    return openai.BadRequestError(message, response=httpx.Response(400, request=request), body=None)


class FakeClient:
    """Records calls; returns queued responses or raises queued errors."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.calls.append(params)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _provider(client, tmp_path, model="grok-4.20-0309-non-reasoning", **kwargs):
    return OpenAICompatibleProvider(
        "xai", model, client=client, cache=ResponseCache(tmp_path / "cache", enabled=True), **kwargs
    )


def test_usage_and_cost_from_configured_prices(tmp_path):
    p = _provider(FakeClient(_response("hello", prompt=1000, completion=500)), tmp_path)
    resp = p.complete("hi")
    assert resp.text == "hello" and resp.model == "xai:grok-4.20-0309-non-reasoning"
    # $1.25/M in, $2.50/M out
    assert resp.usage.cost_usd == pytest.approx((1000 * 1.25 + 500 * 2.50) / 1e6)
    assert resp.usage.fresh_cost_usd == resp.usage.cost_usd


def test_xai_style_reasoning_tokens_are_billed_as_output(tmp_path):
    """xAI reports reasoning outside completion_tokens (total = prompt +
    completion + reasoning); all of it is billed as output."""
    client = FakeClient(_response("ok", prompt=100, completion=50, total=1150, reasoning=1000))
    resp = _provider(client, tmp_path, model="grok-4.7").complete("hi")
    assert resp.usage.output_tokens == 1050 and resp.usage.reasoning_tokens == 1000


def test_reasoning_model_gets_effort_but_no_temperature(tmp_path):
    client = FakeClient(_response("ok"))
    _provider(client, tmp_path, model="grok-4.7").complete("hi")
    assert client.calls[0]["reasoning_effort"] == "low"
    assert "temperature" not in client.calls[0]


def test_non_reasoning_model_gets_temperature_zero(tmp_path):
    client = FakeClient(_response("ok"))
    _provider(client, tmp_path).complete("hi")
    assert client.calls[0]["temperature"] == 0.0
    assert "reasoning_effort" not in client.calls[0]


def test_cache_hit_makes_no_call_and_costs_nothing_fresh(tmp_path):
    client = FakeClient(_response("cached text"))
    p = _provider(client, tmp_path)
    first = p.complete("same prompt")
    second = p.complete("same prompt")
    assert len(client.calls) == 1
    assert second.text == "cached text"
    assert second.usage.cache_hits == 1 and second.usage.fresh_cost_usd == 0.0
    assert second.usage.cost_usd == first.usage.cost_usd  # list-price cost still reported


def test_json_schema_request_is_strict(tmp_path):
    client = FakeClient(_response('{"a": 1}'))
    resp = _provider(client, tmp_path).complete_json("give a", SCHEMA, schema_name="thing")
    assert resp.data == {"a": 1} and resp.error is None
    fmt = client.calls[0]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["name"] == "thing"


def test_rejected_json_schema_falls_back_to_json_object(tmp_path):
    client = FakeClient(
        _bad_request("response_format json_schema is not supported for this model"), _response('{"a": 2}')
    )
    p = _provider(client, tmp_path)
    resp = p.complete_json("give a", SCHEMA)
    assert resp.data == {"a": 2}
    assert client.calls[1]["response_format"] == {"type": "json_object"}
    assert "JSON" in client.calls[1]["messages"][-1]["content"]
    assert p.fallbacks and "json_schema rejected" in p.fallbacks[0]
    # Remembered: the next call starts at json_object.
    client.outcomes.append(_response('{"a": 3}'))
    p.complete_json("again", SCHEMA)
    assert client.calls[2]["response_format"] == {"type": "json_object"}


def test_rejected_reasoning_effort_is_dropped_and_retried(tmp_path):
    client = FakeClient(_bad_request("Argument not supported: reasoning_effort"), _response("ok"))
    p = _provider(client, tmp_path, model="grok-4.7")
    assert p.complete("hi").text == "ok"
    assert "reasoning_effort" not in client.calls[1]


def test_rejected_max_tokens_switches_to_max_completion_tokens(tmp_path):
    client = FakeClient(
        _bad_request("Unsupported parameter: 'max_tokens'; use 'max_completion_tokens'"), _response("ok")
    )
    p = _provider(client, tmp_path, model="grok-4.7")
    assert p.complete("hi").text == "ok"
    assert "max_tokens" not in client.calls[1] and client.calls[1]["max_completion_tokens"] == 8000


def test_unrelated_bad_request_propagates(tmp_path):
    client = FakeClient(_bad_request("messages: content too long"))
    with pytest.raises(openai.BadRequestError):
        _provider(client, tmp_path).complete_json("x", SCHEMA)


def test_budget_guard_blocks_call_before_it_is_made(tmp_path):
    client = FakeClient(_response("never"))
    p = _provider(client, tmp_path, budget=BudgetGuard(limit_usd=0.0))
    with pytest.raises(BudgetExceededError):
        p.complete("hi")
    assert client.calls == []


def test_budget_guard_tracks_actual_spend_and_ledger(tmp_path):
    guard, ledger = BudgetGuard(limit_usd=1.0), UsageLedger()
    p = _provider(FakeClient(_response("a", prompt=1000, completion=1000)), tmp_path, budget=guard, ledger=ledger)
    p.complete("hi")
    assert guard.spent_usd == pytest.approx((1000 * 1.25 + 1000 * 2.5) / 1e6)
    assert ledger.total().calls == 1


def test_missing_api_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="XAI_API_KEY"):
        OpenAICompatibleProvider("xai")


def test_provider_for_model_routes_by_config(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    p = provider_for_model("openai/gpt-oss-120b")
    assert isinstance(p, OpenAICompatibleProvider) and p.provider == "groq"
    assert isinstance(provider_for_model("template"), TemplateProvider)


def test_unconfigured_model_needs_explicit_provider():
    with pytest.raises(KeyError):
        model_spec("some-new-model")
    assert model_spec("some-new-model", provider="xai").priced is False


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('Here you go: {"a": 1} hope that helps', {"a": 1}),
    ],
)
def test_parse_json_loose(text, expected):
    assert parse_json_loose(text) == (expected, None)


@pytest.mark.parametrize("text", ["", "no json here", "[1, 2]", "{broken"])
def test_parse_json_loose_reports_errors(text):
    data, error = parse_json_loose(text)
    assert data is None and error


def test_template_structured_output_cites_top_chunk():
    ctx = {
        "risk_score": 0.2,
        "base_rate": 0.1,
        "drivers": [{"feature": "insulin", "value": "Up"}, {"feature": "age_midpoint", "value": 75}],
        "retrieved_by_driver": {
            "insulin": [{"chunk_id": "c9", "text": "Insulin use was associated.", "authors": "A", "year": 2020}]
        },
    }
    resp = TemplateProvider().complete_json("", {}, context=ctx)
    assert resp.data["drivers"] == [
        {"feature": "insulin", "sentences": [{"text": '"Insulin use was associated."', "citations": ["c9"]}]}
    ]
    assert "20.0%" in resp.data["risk_summary"] and json.loads(resp.text) == resp.data


# -- Groq free-tier behaviour --------------------------------------------------


def _status_error(cls, status: int, message: str, body: dict | None = None):
    request = httpx.Request("POST", "https://api.example/v1/chat/completions")
    return cls(message, response=httpx.Response(status, request=request), body=body)


def _groq(client, tmp_path, model="openai/gpt-oss-120b"):
    return OpenAICompatibleProvider("groq", model, client=client, cache=ResponseCache(tmp_path / "cache", enabled=True))


def test_provider_json_validation_failure_is_a_model_failure_not_a_crash(tmp_path):
    """Groq validates JSON server-side and answers 400 json_validate_failed
    with the rejected text. That is the model failing, so it must reach the
    agent's parser and retry logic, not crash the run or be mistaken for the
    endpoint rejecting json_schema."""
    err = _status_error(
        openai.BadRequestError,
        400,
        "Failed to generate JSON. Please adjust your prompt.",
        body={"message": "Failed to generate JSON", "code": "json_validate_failed", "failed_generation": '{"a": "x"'},
    )
    client = FakeClient(err)
    p = _groq(client, tmp_path)
    resp = p.complete_json("q", SCHEMA)
    assert resp.data is None and resp.error and resp.text == '{"a": "x"'
    assert len(client.calls) == 1 and p.fallbacks == []
    # Cached like any response: a re-run replays it without calling the API.
    assert _groq(FakeClient(), tmp_path).complete_json("q", SCHEMA).text == '{"a": "x"'


def test_short_rate_limit_is_waited_out(tmp_path, monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr("cliniq.llm.providers.time.sleep", slept.append)
    err = _status_error(
        openai.RateLimitError,
        429,
        "Rate limit reached on tokens per minute (TPM): Limit 8000, Used 7900, Requested 900. Please try again in 6.5s.",
    )
    client = FakeClient(err, _response('{"a": 1}'))
    assert _groq(client, tmp_path).complete_json("q", SCHEMA).data == {"a": 1}
    assert slept == [pytest.approx(6.75)] and len(client.calls) == 2


def test_daily_limit_stops_the_run_and_hides_account_ids(tmp_path, monkeypatch):
    monkeypatch.setattr("cliniq.llm.providers.time.sleep", lambda s: pytest.fail("must not wait out a daily limit"))
    err = _status_error(
        openai.RateLimitError,
        429,
        "Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01abcDEF` service tier "
        "`on_demand` on tokens per day (TPD): Limit 200000, Used 199500, Requested 1800. "
        "Please try again in 9m43.2s.",
    )
    with pytest.raises(RateLimitStop) as info:
        _groq(FakeClient(err), tmp_path).complete_json("q", SCHEMA)
    assert info.value.wait_s == pytest.approx(583.2)
    assert "9m43s" in str(info.value) and "org_01abcDEF" not in str(info.value)


def test_long_per_minute_waits_are_capped(tmp_path, monkeypatch):
    monkeypatch.setattr("cliniq.llm.providers.time.sleep", lambda s: None)
    err = _status_error(
        openai.RateLimitError, 429, "Rate limit reached on requests per minute. Please try again in 50s."
    )
    p = _groq(FakeClient(*[err] * 10), tmp_path)
    p.max_rate_wait_s = 120
    with pytest.raises(RateLimitStop):
        p.complete_json("q", SCHEMA)


def test_request_too_large_lowers_max_tokens_and_retries(tmp_path):
    err = _status_error(
        openai.APIStatusError,
        413,
        "Request too large for model `openai/gpt-oss-120b` in organization `org_x1` service tier `on_demand` on "
        "tokens per minute (TPM): Limit 8000, Requested 9100, please reduce your message size and try again.",
    )
    client = FakeClient(err, _response('{"a": 1}'))
    p = _groq(client, tmp_path)
    assert p.complete_json("q", SCHEMA).data == {"a": 1}
    assert client.calls[0]["max_tokens"] == 3000 and client.calls[1]["max_tokens"] == 3000 - 1100 - 256
    assert "3000 -> 1644" in p.fallbacks[0] and "org_x1" not in p.fallbacks[0]


def test_parse_json_loose_skips_a_leading_think_block():
    assert parse_json_loose('<think>maybe {"x": 0}?</think>\n{"a": 1}') == ({"a": 1}, None)


# -- self-hosted Ollama ---------------------------------------------------------


def _ollama(client, tmp_path):
    return OpenAICompatibleProvider(
        "ollama", "qwen3:14b", client=client, cache=ResponseCache(tmp_path / "cache", enabled=True)
    )


@pytest.mark.parametrize("error_cls", [openai.APIConnectionError, openai.APITimeoutError])
def test_unreachable_server_stops_the_run_without_leaking_its_address(tmp_path, error_cls):
    """A server that stays unreachable through the SDK's retries (machine
    asleep, off the network) is a clean, resumable stop, not a crash. The
    message lands in saved reports, so it names the provider, not the host."""
    error = error_cls(request=httpx.Request("POST", "http://100.64.1.2:11434/v1/chat/completions"))
    with pytest.raises(ProviderUnavailable) as info:
        _ollama(FakeClient(error), tmp_path).complete_json("q", SCHEMA)
    assert "ollama server" in str(info.value) and "100.64.1.2" not in str(info.value)


def test_prompt_too_long_for_the_servers_context_window_is_not_graded(tmp_path, monkeypatch):
    """Ollama's /v1 endpoint truncates over-long prompts silently; a reply to
    a prompt that cannot fit (with its output budget) must stop the run and
    must not be cached."""
    monkeypatch.setattr("cliniq.llm.providers.ollama.status", lambda url, model: {"context_length": 4096})
    with pytest.raises(ContextWindowError) as info:
        _ollama(FakeClient(_response('{"a": 1}', prompt=3000)), tmp_path).complete_json("q", SCHEMA)
    assert "OLLAMA_CONTEXT_LENGTH" in str(info.value) and info.value.context == 4096
    assert not any((tmp_path / "cache").rglob("*.json"))


def test_context_window_is_read_once_and_fitting_prompts_pass(tmp_path, monkeypatch):
    reads: list[str] = []

    def status(url, model):
        reads.append(url)
        return {"context_length": 8192}

    monkeypatch.setattr("cliniq.llm.providers.ollama.status", status)
    p = _ollama(FakeClient(_response('{"a": 1}', prompt=3000), _response('{"a": 2}', prompt=3500)), tmp_path)
    assert p.complete_json("q1", SCHEMA).data == {"a": 1} and p.complete_json("q2", SCHEMA).data == {"a": 2}
    assert len(reads) == 1


def test_unknown_context_window_warns_but_does_not_block(tmp_path, monkeypatch):
    import urllib.error

    reads: list[str] = []

    def status(url, model):
        reads.append(url)
        raise urllib.error.URLError("no native API")

    monkeypatch.setattr("cliniq.llm.providers.ollama.status", status)
    p = _ollama(FakeClient(*[_response(f'{{"a": {i}}}') for i in range(5)]), tmp_path)
    assert [p.complete_json(f"q{i}", SCHEMA).data for i in range(5)] == [{"a": i} for i in range(5)]
    assert len(reads) == 3  # gives up after three tries


def test_hosted_providers_never_query_ollama(tmp_path, monkeypatch):
    monkeypatch.setattr("cliniq.llm.providers.ollama.status", lambda *a: pytest.fail("not an Ollama provider"))
    assert _groq(FakeClient(_response('{"a": 1}')), tmp_path).complete_json("q", SCHEMA).data == {"a": 1}


def test_ollama_client_gives_up_connecting_quickly():
    """An Ollama server that is switched off never refuses the connection; a
    short connect timeout makes the unreachable-server stop take about a
    minute (with the SDK's retries) instead of the full read timeout each."""
    p = OpenAICompatibleProvider("ollama", "qwen3:14b", cache=ResponseCache(enabled=False))
    assert p.client.timeout.connect == 10.0 and p.client.timeout.read == 180.0
