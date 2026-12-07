"""The generation-eval code path end to end, offline: real agent and real
OpenAI-compatible provider class, with a fake API client standing in for
the provider. Catches crashes, accounting bugs, and broken stop/resume
handling (free-tier daily quotas) before a real run does."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from cliniq.agent.clinical_agent import ClinicalReasoningAgent
from cliniq.llm.providers import LLMResponse, OpenAICompatibleProvider, TemplateProvider
from cliniq.llm.runtime import BudgetExceededError, BudgetGuard, RateLimitStop, ResponseCache, UsageLedger
from evals import run_llm_eval
from evals.generation import Stop, judge_records, public, run_generator, sample_patients, summarize
from evals.rubrics import CRITERION_IDS

pytestmark = pytest.mark.integration


class _ConstantClient:
    """Fake chat-completions client that always returns the same content."""

    def __init__(self, content: str, prompt_tokens: int = 1200, completion_tokens: int = 300):
        self.calls = 0

        def create(**params):
            self.calls += 1
            usage = SimpleNamespace(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                completion_tokens_details=None,
                prompt_tokens_details=None,
            )
            choice = SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")
            return SimpleNamespace(choices=[choice], usage=usage, model=params["model"])

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def _provider(model: str, content: str, **kwargs) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        "xai", model, client=_ConstantClient(content), cache=ResponseCache(enabled=False), **kwargs
    )


@pytest.fixture(scope="module")
def agent() -> ClinicalReasoningAgent:
    return ClinicalReasoningAgent(provider=TemplateProvider(), entailment=None)


def test_template_baseline_summary(agent):
    records = run_generator(agent, TemplateProvider(), sample_patients(5))
    summary = summarize(records, "template")
    assert summary["n_patients"] == 5
    assert summary["passed_final"]["rate"] == 1.0
    assert summary["heuristic_score"]["mean"] == 1.0
    assert summary["judge_score"] is None


def test_llm_path_with_retries_judge_and_cost_accounting(agent):
    guard, ledger = BudgetGuard(5.0), UsageLedger()
    # Every generation states a wrong risk number, so every patient fails,
    # retries once, and is returned flagged.
    bad = json.dumps({"risk_summary": "Risk is 99%.", "drivers": []})
    generator = _provider("grok-4.20-0309-non-reasoning", bad, budget=guard, ledger=ledger)
    verdicts = json.dumps({cid: {"rationale": "checked", "met": True} for cid in CRITERION_IDS})
    judge = _provider("grok-4.7", verdicts, budget=guard, ledger=ledger)

    records = run_generator(agent, generator, sample_patients(4), judge=judge, concurrency=2)
    summary = summarize(records, generator.model_id)

    assert summary["n_patients"] == 4
    assert summary["retried"]["rate"] == 1.0
    assert summary["passed_final"]["rate"] == 0.0
    assert summary["numeric_consistent"]["rate"] == 0.0
    assert summary["judge_score"]["mean"] == 1.0  # the (fake) judge disagrees with the checks...
    assert summary["judge_vs_heuristic"]["states_risk_clearly"]["raw_agreement"] == 0.0  # ...and it shows
    usage = summary["generation_usage"]
    assert usage["calls"] == 8  # 4 patients x (attempt + retry)
    expected = 2 * (1200 * 1.25 + 300 * 2.50) / 1e6  # two calls per patient at configured prices
    assert usage["cost_usd_per_patient"] == pytest.approx(expected)
    assert guard.spent_usd == pytest.approx(ledger.total().fresh_cost_usd)
    assert records[0]["first_attempt"]["numeric_consistent"] is False


def test_unusable_output_is_a_fallback_not_a_wrong_number(agent):
    """Invalid JSON on both attempts serves the template narrative: it counts
    as not passed and as a fallback, but not also as a wrong number, and the
    template's text is not graded as the model's (both once happened)."""
    generator = _provider("grok-4.20-0309-non-reasoning", "not json")
    summary = summarize(run_generator(agent, generator, sample_patients(2)), generator.model_id)
    assert summary["passed_final"]["rate"] == 0.0
    assert summary["template_fallback"]["rate"] == 1.0
    assert summary["n_usable"] == 0
    assert summary["numeric_consistent"]["n"] == 0
    assert summary["heuristic_score"] is None


def test_budget_cap_stops_the_run_cleanly(agent):
    guard = BudgetGuard(0.0)
    generator = _provider("grok-4.20-0309-non-reasoning", "{}", budget=guard)
    records = run_generator(agent, generator, sample_patients(3))
    assert records == []  # every patient stopped before any paid call
    with pytest.raises(BudgetExceededError):
        generator.complete("x")


class _Quota(TemplateProvider):
    """Template output under a model name, until a quota of ``limit``
    structured calls is used up (then a daily-limit stop, as on Groq)."""

    def __init__(self, name: str, limit: int | None = None):
        super().__init__()
        self.name, self.limit, self.calls = name, limit, 0

    @property
    def model_id(self) -> str:
        return f"fake:{self.name}"

    def _spend(self) -> None:
        self.calls += 1
        if self.limit is not None and self.calls > self.limit:
            raise RateLimitStop(self.name, 3600.0, "tokens per day (TPD)")

    def complete_json(self, prompt, schema, **kwargs):
        self._spend()
        return super().complete_json(prompt, schema, **kwargs)


class _QuotaJudge(_Quota):
    def complete_json(self, prompt, schema, **kwargs):
        self._spend()
        data = {cid: {"rationale": "checked", "met": True} for cid in CRITERION_IDS}
        return LLMResponse(text=json.dumps(data), data=data, model=self.model_id)


def test_provider_quota_stops_cleanly_and_skips_the_rest(agent):
    provider, stop = _Quota("gen", limit=2), Stop()
    records = run_generator(agent, provider, sample_patients(5), stop=stop)
    assert len(records) == 2 and isinstance(stop.error, RateLimitStop)
    assert provider.calls == 3  # the call that hit the limit, then nothing more


def test_judge_pass_is_separate_and_resumable(agent):
    records = run_generator(agent, TemplateProvider(), sample_patients(3))
    stop = Stop()
    assert judge_records(records, _QuotaJudge("judge", limit=1), stop=stop) == 1
    assert isinstance(stop.error, RateLimitStop)
    assert [r["judge"] is not None for r in records] == [True, False, False]
    # A later pass judges only what is missing.
    assert judge_records(records, _QuotaJudge("judge")) == 2
    assert all(r["judge"]["score"] == 1.0 for r in records)
    assert "_judge_input" in records[0] and "_judge_input" not in public(records[0])


def test_llm_eval_partial_run_then_resume(agent, monkeypatch, tmp_path):
    """The runner end to end with fake providers: a quota hit on one
    generator and on the judge leaves a report marked incomplete with the
    pending work listed; a second run completes it."""
    profile = {
        "name": "test",
        "generators": ["gen-a", "gen-b"],
        "judge": "judge",
        "relevance_judge": "judge",
        "n_patients": 3,
        "concurrency": 1,
        "budget_usd": 1.0,
        "judge_baseline": False,
    }
    quotas = {"gen-a": None, "gen-b": 1, "judge": 2}

    def fake_provider(model, **kwargs):
        if model == "template":
            return TemplateProvider()
        return (_QuotaJudge if model == "judge" else _Quota)(model, quotas[model])

    monkeypatch.setattr(run_llm_eval, "eval_profile", lambda name=None: profile)
    monkeypatch.setattr(run_llm_eval, "estimate", lambda *a: {"rows": [], "total_usd": 0.0, "mean_prompt_tokens": 0})
    monkeypatch.setattr(run_llm_eval, "provider_for_model", fake_provider)
    monkeypatch.setattr(run_llm_eval.BudgetGuard, "for_profile", classmethod(lambda cls, name, limit: cls(limit)))
    monkeypatch.setattr(run_llm_eval, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(run_llm_eval, "ClinicalReasoningAgent", lambda **kw: agent)

    meta = run_llm_eval.run()["_meta"]
    assert meta["complete"] is False
    assert meta["pending"] == [
        "fake:gen-b: 1/3 patients generated",
        "judge on fake:gen-a: 2/3 narratives graded",
        "judge on fake:gen-b: 0/3 narratives graded",
    ]
    assert len(meta["stops"]) == 2
    written = json.loads((tmp_path / "llm_eval.json").read_text())
    assert written["_meta"]["complete"] is False
    assert written["summary"]["template"]["judge_score"] is None  # judge_baseline = false
    records = json.loads((tmp_path / "llm_eval_records.json").read_text())
    assert not any("_judge_input" in r for rs in records.values() for r in rs)

    quotas.update({"gen-b": None, "judge": None})  # the limits reset
    meta = run_llm_eval.run()["_meta"]
    assert meta["complete"] is True and meta["pending"] == [] and meta["stops"] == []
