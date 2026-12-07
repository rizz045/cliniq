from __future__ import annotations

import threading

import pytest

from cliniq.llm.runtime import (
    BudgetExceededError,
    BudgetGuard,
    ResponseCache,
    Usage,
    cost_usd,
    eval_profile,
    format_duration,
    load_llm_config,
    model_spec,
)


def test_every_profile_model_is_configured_and_priced_where_paid():
    config = load_llm_config()
    for name, profile in config["profiles"].items():
        for model in [*profile["generators"], profile["judge"], profile["relevance_judge"]]:
            spec = model_spec(model)
            assert spec.provider in config["providers"], (name, model)
        if name == "xai":
            assert all(model_spec(m).priced for m in profile["generators"]), "xAI is paid; budget cap needs prices"


def test_eval_profile_follows_the_key_that_is_set(monkeypatch):
    for var in ("CLINIQ_EVAL_PROFILE", "XAI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert eval_profile()["name"] == "groq"  # no key yet: the free option
    monkeypatch.setenv("XAI_API_KEY", "x")
    assert eval_profile()["name"] == "xai"
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert eval_profile()["name"] == "groq"  # both set: Groq first
    monkeypatch.setenv("CLINIQ_EVAL_PROFILE", "xai")
    assert eval_profile()["name"] == "xai"
    with pytest.raises(KeyError):
        eval_profile("nope")


def test_free_tier_models_fit_the_per_minute_token_limit():
    """Groq's free plan allows 8K tokens/min per model and may count
    max_tokens against it; the largest prompt (a relevance batch, ~4K
    tokens) plus max_tokens must stay under that."""
    for name, m in load_llm_config()["models"].items():
        if m.get("tokens_per_day"):
            assert m["max_tokens"] + 4100 <= 8000, name


def test_hybrid_profile_routes_grading_to_the_self_hosted_model(monkeypatch):
    """Generation on Groq; the judge and relevance labels on a self-hosted
    model that never generates, so the judge never grades its own outputs."""
    monkeypatch.setenv("CLINIQ_EVAL_PROFILE", "hybrid")
    profile = eval_profile()
    assert profile["name"] == "hybrid"
    assert {model_spec(m).provider for m in profile["generators"]} == {"groq"}
    for role in ("judge", "relevance_judge"):
        spec = model_spec(profile[role])
        assert spec.provider == "ollama" and spec.priced and cost_usd(spec, 10_000, 1_000) == 0.0
        assert spec.reasoning_effort == "none"  # thinking off: ~30x fewer output tokens
    assert profile["judge"] not in profile["generators"]


def test_self_hosted_models_fit_the_required_context_window():
    """The longest prompt (~4.1K tokens) plus max_tokens must fit the 8K
    window the smoke test requires of an Ollama server."""
    for name, m in load_llm_config()["models"].items():
        if m["provider"] == "ollama":
            assert m["max_tokens"] + 4100 <= 8192, name


def test_format_duration():
    assert format_duration(583.2) == "9m43s" and format_duration(7) == "7s" and format_duration(3725) == "1h02m"


def test_cost_uses_cached_rate_for_cached_tokens():
    spec = model_spec("grok-4.7")  # 2.00 in, 0.50 cached, 6.00 out
    assert cost_usd(spec, 1000, 100, cached_input_tokens=400) == pytest.approx((600 * 2 + 400 * 0.5 + 100 * 6) / 1e6)


def test_unpriced_model_cost_is_unknown():
    assert cost_usd(model_spec("llama-3.1-8b-instant"), 1000, 1000) is None


def test_usage_addition_propagates_unknown_cost():
    total = Usage(calls=1, cost_usd=0.1, fresh_cost_usd=0.1) + Usage(calls=1, cost_usd=None, fresh_cost_usd=None)
    assert total.calls == 2 and total.cost_usd is None


def test_budget_guard_reserve_commit_and_limit():
    guard = BudgetGuard(limit_usd=0.10)
    r = guard.reserve(0.06)
    guard.commit(r, 0.05)
    assert guard.spent_usd == pytest.approx(0.05)
    with pytest.raises(BudgetExceededError):
        guard.reserve(0.06)
    guard.reserve(0.04)  # fits exactly under the cap


def test_budget_guard_counts_in_flight_reservations():
    guard = BudgetGuard(limit_usd=0.10)
    guard.reserve(0.07)
    with pytest.raises(BudgetExceededError):
        guard.reserve(0.07)


def test_unlimited_budget_never_blocks():
    BudgetGuard(limit_usd=None).reserve(1e9)


def test_response_cache_roundtrip_and_key_sensitivity(tmp_path):
    cache = ResponseCache(tmp_path, enabled=True)
    req = {"model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": 0}
    key = cache.key(req)
    assert cache.get(key) is None
    cache.put(key, {"text": "y"})
    assert cache.get(key) == {"text": "y"}
    assert cache.key({**req, "temperature": 0.5}) != key


def test_disabled_cache_never_stores(tmp_path):
    cache = ResponseCache(tmp_path, enabled=False)
    cache.put("k", {"text": "y"})
    assert cache.get("k") is None


def test_cache_concurrent_writes_leave_valid_entry(tmp_path):
    cache = ResponseCache(tmp_path, enabled=True)
    threads = [threading.Thread(target=cache.put, args=("k" * 64, {"n": i})) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert "n" in cache.get("k" * 64)


def test_persistent_budget_accumulates_across_guards(tmp_path):
    path = tmp_path / "spend.json"
    first = BudgetGuard(0.10, persist_path=path)
    first.commit(first.reserve(0.04), 0.04)
    second = BudgetGuard(0.10, persist_path=path)  # a later run of the same profile
    assert second.spent_usd == pytest.approx(0.04)
    with pytest.raises(BudgetExceededError):
        second.reserve(0.07)
