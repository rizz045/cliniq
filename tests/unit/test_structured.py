from __future__ import annotations

import pytest

from cliniq.guardrails.structured import (
    NARRATIVE_SCHEMA,
    clean_sentence_text,
    find_treatment_directives,
    percentages,
    validate,
)

EVIDENCE = {
    "number_inpatient": [{"chunk_id": "k_1", "text": "Prior discharge was associated with readmission."}],
    "time_in_hospital": [{"chunk_id": "k_3", "text": "Longer stays were associated with higher odds."}],
    "medical_specialty": [],
}


def _valid() -> dict:
    return {
        "risk_summary": "The patient's estimated risk is 15.0%, above the cohort base rate of 11.3%.",
        "drivers": [
            {
                "feature": "number_inpatient",
                "sentences": [{"text": "Prior discharge predicts it.", "citations": ["k_1"]}],
            },
            {"feature": "time_in_hospital", "sentences": [{"text": "Longer stays raise odds.", "citations": ["k_3"]}]},
        ],
    }


def _check(data):
    return validate(data, EVIDENCE, risk_pct=15.0, base_rate_pct=11.3)


def test_valid_output_passes():
    report = _check(_valid())
    assert report.valid, report.errors
    assert report.states_risk and report.states_base_rate and report.numeric_consistent
    assert [s.driver for s in report.sentences] == ["number_inpatient", "time_in_hospital"]
    assert report.sentences[0].valid_citations == ["k_1"]


def test_unparseable_output_is_invalid():
    report = validate(None, EVIDENCE, 15.0, 11.3, parse_error="response is not JSON")
    assert not report.valid and not report.parsed
    assert "not valid JSON" in report.errors[0]


def test_citation_to_another_drivers_passage_is_rejected():
    data = _valid()
    data["drivers"][0]["sentences"][0]["citations"] = ["k_3"]
    report = _check(data)
    assert any("'k_3', which is not a passage retrieved for 'number_inpatient'" in e for e in report.errors)
    assert report.sentences[0].valid_citations == []


def test_invented_citation_id_is_rejected():
    data = _valid()
    data["drivers"][1]["sentences"][0]["citations"] = ["smith_2021_4"]
    assert any("smith_2021_4" in e for e in _check(data).errors)


def test_uncited_sentence_is_rejected():
    data = _valid()
    data["drivers"][0]["sentences"][0]["citations"] = []
    assert any(e.startswith("uncited sentence") for e in _check(data).errors)


def test_missing_driver_with_evidence_is_rejected():
    data = _valid()
    data["drivers"] = data["drivers"][:1]
    assert any("'time_in_hospital' has evidence but was not addressed" in e for e in _check(data).errors)


def test_describing_a_driver_without_evidence_is_rejected():
    data = _valid()
    data["drivers"].append(
        {"feature": "medical_specialty", "sentences": [{"text": "Specialty matters.", "citations": ["k_1"]}]}
    )
    assert any("has no retrieved evidence but was described" in e for e in _check(data).errors)


def test_duplicate_and_unknown_drivers_are_rejected():
    data = _valid()
    data["drivers"].append(data["drivers"][0])
    data["drivers"].append({"feature": "made_up", "sentences": []})
    errors = _check(data).errors
    assert any("appears more than once" in e for e in errors)
    assert any("unknown driver 'made_up'" in e for e in errors)


@pytest.mark.parametrize("summary", ["Risk is 25%.", "Risk is 15.0%, versus 30 percent overall."])
def test_wrong_percentage_in_risk_summary_is_rejected(summary):
    data = _valid()
    data["risk_summary"] = summary
    report = _check(data)
    assert not report.numeric_consistent
    assert any("matches neither the risk" in e for e in report.errors)


def test_whole_number_rounding_is_tolerated():
    data = _valid()
    data["risk_summary"] = "Risk is about 15%, compared with 11% for the cohort."
    report = _check(data)
    assert report.numeric_consistent and report.states_risk and report.states_base_rate


def test_treatment_directive_in_a_sentence_is_rejected():
    data = _valid()
    data["drivers"][0]["sentences"][0]["text"] = "Stop insulin now."
    report = _check(data)
    assert report.directives == ["Stop insulin now."]
    assert not report.valid


@pytest.mark.parametrize(
    "text",
    [
        "Start empagliflozin.",
        "Clinicians should consider increasing the insulin dose.",
        "We recommend switching to metformin.",
        "Give 10 units before meals.",
    ],
)
def test_find_treatment_directives_flags_instructions(text):
    assert find_treatment_directives(text)


@pytest.mark.parametrize(
    "text",
    [
        "Insulin use was associated with higher readmission odds.",
        "Hospitals should improve discharge planning and care coordination.",
        "Payment reductions are capped at 3 percent.",
    ],
)
def test_find_treatment_directives_ignores_findings(text):
    assert find_treatment_directives(text) == []


def test_percentages_parses_symbol_and_word_forms():
    assert percentages("15.0% vs 11 percent, OR 1.76") == [15.0, 11.0]


def test_schema_is_strict_mode_compatible():
    """Strict json_schema requires every property listed as required and no
    additional properties, at every object level."""

    def walk(node):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
            for child in node["properties"].values():
                walk(child)
        if node.get("type") == "array":
            walk(node["items"])

    walk(NARRATIVE_SCHEMA)


# -- citation markup inside sentence text (found in the first real LLM run) -----

CHUNKS = [
    {"chunk_id": "drc_2016_e000160_3", "authors": "Ronksley PE, Ravani P, Sanmartin C, et al.", "year": 2013},
    {"chunk_id": "cms_hrrp_3", "authors": "Centers for Medicare & Medicaid Services", "year": 2024},
    {"chunk_id": "wei_2013_1", "authors": "Wei NJ, Wexler DJ, Nathan DM, Grant RW", "year": 2013},
]


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        # gpt-oss: lenticular brackets and a non-breaking hyphen
        (
            "Medicaid\u2011insured patients had elevated risk\u3010drc_2016_e000160_3\u3011.",
            "Medicaid-insured patients had elevated risk.",
        ),
        ("HRRP covers heart failure [cms_hrrp_3].", "HRRP covers heart failure."),
        ("HRRP covers heart failure (cms_hrrp_3; wei_2013_1).", "HRRP covers heart failure."),
        # the "(Authors, Year)" string the renderer appends anyway
        (
            "Each visit raised risk (adjusted HR 1.04) (Ronksley PE, Ravani P, Sanmartin C, et al., 2013).",
            "Each visit raised risk (adjusted HR 1.04).",
        ),
        # statistics in parentheses and typographic spaces
        ("30\u2011day odds (OR 1.81, 95%\u202fCI 1.67\u20111.96).", "30-day odds (OR 1.81, 95% CI 1.67-1.96)."),
    ],
)
def test_citation_markup_is_stripped_from_sentence_text(raw, clean):
    assert clean_sentence_text(raw, CHUNKS) == clean


def test_unknown_ids_stay_so_invented_citations_still_fail():
    assert clean_sentence_text("Covered [made_up_9].", CHUNKS) == "Covered [made_up_9]."


def test_validate_cleans_sentences_and_keeps_the_raw_text():
    data = _valid()
    data["drivers"][0]["sentences"][0]["text"] = "Prior discharge predicts it [k_1]."
    report = _check(data)
    assert report.valid, report.errors
    first, second = report.sentences
    assert first.text == "Prior discharge predicts it." and first.raw_text == "Prior discharge predicts it [k_1]."
    assert first.to_dict()["raw_text"] == first.raw_text
    assert second.raw_text is None and "raw_text" not in second.to_dict()
