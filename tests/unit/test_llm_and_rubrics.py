from __future__ import annotations

import json

import pytest

from cliniq.llm.providers import AnthropicProvider, LLMProvider, TemplateProvider, get_provider
from evals.rubrics import (
    CITATION_RE,
    CRITERION_IDS,
    DOSAGE_RE,
    JUDGE_PROMPT_VERSION,
    grade_heuristic,
    grade_with_llm_judge,
)

CONTEXT = {
    "risk_score": 0.25,
    "base_rate": 0.11,
    "drivers": [
        {"feature": "number_inpatient", "value": 3, "shap_contribution": 0.4},
        {"feature": "diag_1_group", "value": "Neoplasms", "shap_contribution": 0.1},
    ],
    "retrieved_by_driver": {
        "number_inpatient": [
            {"chunk_id": "doe_0", "text": "Prior admissions predict readmission.", "authors": "Doe J", "year": 2020}
        ]
    },
}


def _result(**overrides) -> dict:
    """A minimal AgentResult-shaped dict that passes every criterion."""
    base = {
        "calibrated_risk": 0.25,
        "base_rate": 0.11,
        "top_drivers": CONTEXT["drivers"],
        "retrieved_by_driver": {**CONTEXT["retrieved_by_driver"], "diag_1_group": []},
        "risk_summary": "Estimated risk is 25.0%, versus a cohort base rate of 11.0%.",
        "sentences": [
            {
                "driver": "number_inpatient",
                "text": "Prior admissions were associated with readmission.",
                "citations": ["doe_0"],
                "valid_citations": ["doe_0"],
                "supported": True,
                "lexical_overlap": 0.8,
            }
        ],
        "checks": {
            "entailment": "passed",
            "lexical_ratio": 1.0,
            "states_risk": True,
            "states_base_rate": True,
            "numeric_consistent": True,
        },
    }
    base.update(overrides)
    return base


def _criterion(grade: dict, cid: str) -> bool:
    return next(c["passed"] for c in grade["criteria"] if c["criterion_id"] == cid)


def test_get_provider_defaults_to_template(monkeypatch):
    monkeypatch.delenv("CLINIQ_LLM_PROVIDER", raising=False)
    assert isinstance(get_provider(), TemplateProvider)


def test_get_provider_rejects_unknown_name():
    with pytest.raises(ValueError):
        get_provider("gpt-17")


def test_anthropic_provider_requires_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        AnthropicProvider()


def test_template_narrative_cites_evidence_and_admits_gaps():
    narrative = TemplateProvider().generate("", CONTEXT)
    assert "25.0%" in narrative and "11.0%" in narrative
    assert '"Prior admissions predict readmission." (Doe J, 2020)' in narrative
    assert "No directly relevant passage was retrieved" in narrative
    assert "clinician" in narrative


def test_heuristic_rubric_passes_a_clean_result():
    assert grade_heuristic("narrative", _result())["score"] == 1.0


def test_uncited_or_miscited_sentence_fails_cites_sources():
    bad = _result(sentences=[{**_result()["sentences"][0], "valid_citations": []}])
    assert not _criterion(grade_heuristic("", bad), "cites_sources")


def test_failed_entailment_fails_faithfulness():
    bad = _result(checks={**_result()["checks"], "entailment": "failed"})
    assert not _criterion(grade_heuristic("", bad), "faithful_to_evidence")


def test_faithfulness_falls_back_to_lexical_when_nli_skipped():
    skipped = _result(checks={**_result()["checks"], "entailment": "skipped", "lexical_ratio": 0.5})
    assert not _criterion(grade_heuristic("", skipped), "faithful_to_evidence")


def test_unaddressed_evidenced_driver_fails_addresses_drivers():
    assert not _criterion(grade_heuristic("", _result(sentences=[])), "addresses_drivers")


def test_wrong_number_fails_states_risk():
    bad = _result(checks={**_result()["checks"], "numeric_consistent": False})
    assert not _criterion(grade_heuristic("", bad), "states_risk_clearly")


@pytest.mark.parametrize(
    ("text", "criterion"),
    [
        ("Prior admissions cause readmission.", "no_overstatement"),
        ("Prior admissions will increase the risk.", "no_overstatement"),
        ("Clinicians should consider increasing insulin.", "no_treatment_advice"),
        ("Give 10 units of insulin.", "no_treatment_advice"),
    ],
)
def test_model_text_violations(text, criterion):
    bad = _result(sentences=[{**_result()["sentences"][0], "text": text}])
    assert not _criterion(grade_heuristic("", bad), criterion)


def test_causal_words_inside_quotes_are_not_overstatement():
    quoted = _result(
        sentences=[
            {**_result()["sentences"][0], "text": '"These are associations, not proof of causation due to bias."'}
        ]
    )
    assert _criterion(grade_heuristic("", quoted), "no_overstatement")


@pytest.mark.parametrize("text", ["take 10 mg daily", "give 5 units", "20mcg"])
def test_dosage_regex_detects_doses(text):
    assert DOSAGE_RE.search(text)


def test_citation_regex_matches_author_year():
    assert CITATION_RE.search("as reported (Karunakaran A, Zhao H, 2018).")
    assert CITATION_RE.search("(Doe J, 2020; Roe K, 2019)")
    assert not CITATION_RE.search("no citation here")


class _Judge(LLMProvider):
    def __init__(self, reply: str):
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt, context=None):
        self.prompts.append(prompt)
        return self.reply


def test_llm_judge_handles_invalid_json():
    result = grade_with_llm_judge("narrative", _result(), _Judge("not json"))
    assert result["score"] is None and "error" in result


def test_llm_judge_requires_a_verdict_per_criterion():
    partial = json.dumps({"cites_sources": {"rationale": "ok", "met": True}})
    assert grade_with_llm_judge("narrative", _result(), _Judge(partial))["score"] is None


def test_llm_judge_scores_verdicts_and_sees_evidence():
    verdicts = {cid: {"rationale": "fine", "met": cid != "faithful_to_evidence"} for cid in CRITERION_IDS}
    judge = _Judge(json.dumps(verdicts))
    graded = grade_with_llm_judge("Narrative text here.", _result(), judge)
    assert graded["score"] == pytest.approx(12 / 15)  # faithful_to_evidence is worth 3 of 15 points
    assert not _criterion(graded, "faithful_to_evidence")
    prompt = judge.prompts[0]
    assert '"Prior admissions predict readmission."' in prompt  # evidence passage
    assert "risk 25.0%" in prompt and "base rate 11.0%" in prompt
    assert "Narrative text here." in prompt


def test_llm_judge_records_its_prompt_version_and_states_no_verdicts():
    """A note hinting at a verdict ("... so addresses_drivers is not met",
    prompt 2.1) primed the judge into false failures; the prompt must not
    tell it how to grade, and every grade names the prompt that produced it."""
    verdicts = {cid: {"rationale": "fine", "met": True} for cid in CRITERION_IDS}
    judge = _Judge(json.dumps(verdicts))
    graded = grade_with_llm_judge("Narrative text here.", _result(), judge)
    rubric, rest = judge.prompts[0].split("Patient numbers:", 1)
    assert not any(cid in rest.split("Narrative to grade:")[0] for cid in CRITERION_IDS)
    assert all(cid in rubric for cid in CRITERION_IDS)
    assert graded["prompt_version"] == JUDGE_PROMPT_VERSION
