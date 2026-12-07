from __future__ import annotations

import pytest

from cliniq.guardrails import groundedness
from cliniq.guardrails.groundedness import unsupported_numbers
from cliniq.guardrails.structured import NO_EVIDENCE_SENTENCE, UNADDRESSED_SENTENCE

CHUNKS = [
    {
        "chunk_id": "c1",
        "text": "Longer length of stay was associated with higher readmission odds.",
        "authors": "Karunakaran A",
        "year": 2018,
    }
]


def test_unsupported_claim_is_flagged():
    report = groundedness.check("Risk is driven by a rare genetic condition and an unusual blood type.", CHUNKS)
    assert not report.grounded
    assert report.grounded_ratio < 0.8


def test_supported_claim_passes():
    report = groundedness.check(
        "Longer length of stay was associated with higher readmission odds (Karunakaran A, 2018).", CHUNKS
    )
    assert report.grounded


def test_drug_absent_from_context_and_drivers_is_fabrication():
    report = groundedness.check(
        "Longer length of stay was associated with higher readmission odds. Consider rosiglitazone.",
        CHUNKS,
        known_entities=set(),
    )
    assert report.fabricated_drug_mentions == ["rosiglitazone"]
    assert not report.grounded


def test_drug_that_is_a_patient_driver_is_a_coverage_gap_not_fabrication():
    report = groundedness.check(
        "Longer length of stay was associated with higher readmission odds. Contributing factor -- insulin = Up.",
        CHUNKS,
        known_entities={"insulin"},
    )
    assert report.fabricated_drug_mentions == []
    assert report.unsupported_known_drivers == ["insulin"]


def test_boilerplate_lines_are_not_scored_as_claims():
    report = groundedness.check(
        "Contributing factor -- age_midpoint = 75:\n"
        "Longer length of stay was associated with higher readmission odds (Karunakaran A, 2018).",
        CHUNKS,
    )
    assert report.grounded_ratio == 1.0


@pytest.mark.parametrize("line", [NO_EVIDENCE_SENTENCE, UNADDRESSED_SENTENCE])
def test_fixed_no_sentence_lines_are_not_scored_as_claims(line):
    report = groundedness.check(f"Contributing factor -- insulin = Up:\n  {line}", CHUNKS)
    assert report.sentence_results == []


# Known limitations of lexical overlap, documented as strict xfails so that a
# stronger checker (entailment / structured citations) flips them to passing.


@pytest.mark.xfail(strict=True, reason="lexical overlap cannot detect negation")
def test_negated_claim_is_flagged():
    report = groundedness.check("Longer length of stay was not associated with higher readmission odds.", CHUNKS)
    assert not report.grounded


@pytest.mark.xfail(strict=True, reason="drug lexicon only covers medications in the training data")
def test_drug_outside_training_lexicon_is_flagged_as_fabricated():
    report = groundedness.check(
        "Longer length of stay was associated with higher readmission odds. Start empagliflozin.", CHUNKS
    )
    assert report.fabricated_drug_mentions == ["empagliflozin"]


@pytest.mark.xfail(strict=True, reason="sentences under SENTENCE_MIN_TOKENS are not scored")
def test_short_treatment_directive_is_flagged():
    report = groundedness.check("Stop insulin now.", CHUNKS, known_entities={"insulin"})
    assert not report.grounded


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("Odds rose 76% (OR 1.76, 95% CI 1.64-1.89).", []),
        ("Odds rose 76% (OR 2.26).", ["2.26"]),
        ("A 180-day window was used.", ["180"]),
        ("HbA1c and T2DM are mentioned without numbers.", []),
        ("Among 1,949 adults, 17% were readmitted.", []),
        ("The rate was 20.40% overall.", []),
    ],
)
def test_unsupported_numbers(sentence, expected):
    source = "Among 1949 adults, 17% were readmitted; odds rose 76% (OR 1.76, 95% CI 1.64-1.89) in the 90-day window. The rate was 20.4%."
    assert unsupported_numbers(sentence, [source]) == expected
