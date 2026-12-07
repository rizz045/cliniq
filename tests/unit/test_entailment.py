from __future__ import annotations

import pytest

from cliniq.guardrails.entailment import (
    NLIScore,
    get_entailment_scorer,
    premise_windows,
    split_sentences,
    support_scores,
)


def test_nli_score_supported_rule():
    assert NLIScore(entailment=0.9, contradiction=0.05, neutral=0.05).supported
    assert not NLIScore(entailment=0.4, contradiction=0.1, neutral=0.5).supported
    assert not NLIScore(entailment=0.5, contradiction=0.5, neutral=0.0).supported


def test_entailment_off_returns_none():
    assert get_entailment_scorer("off") is None


def test_entailment_rejects_unknown_mode():
    with pytest.raises(ValueError):
        get_entailment_scorer("sometimes")


# --- Real model (needs `uv sync --extra ml` and `make models`) ---------------

PREMISE = "Longer length of stay was associated with higher readmission odds."


@pytest.fixture(scope="module")
def nli():
    pytest.importorskip("transformers")
    scorer = get_entailment_scorer("auto")
    if scorer is None:
        pytest.skip("NLI model not downloaded (run `make models`)")
    return scorer


@pytest.mark.models
def test_verbatim_claim_is_entailed(nli):
    [score] = nli.score([(PREMISE, PREMISE)])
    assert score.supported


@pytest.mark.models
@pytest.mark.parametrize(
    "hypothesis",
    [
        "Longer length of stay was not associated with higher readmission odds.",  # negation
        "Longer length of stay was associated with lower readmission odds.",  # direction flip
    ],
)
def test_negated_or_flipped_claim_is_not_supported(nli, hypothesis):
    """The lexical layer passes both of these (see the strict xfails in
    test_groundedness.py); entailment must not."""
    [score] = nli.score([(PREMISE, hypothesis)])
    assert not score.supported


@pytest.mark.models
def test_unrelated_directive_is_not_supported(nli):
    [score] = nli.score([(PREMISE, "Stop insulin now.")])
    assert not score.supported


# --- Premise windows (no model needed) ---------------------------------------


class _KeywordScorer:
    """Fake NLI: entails iff the premise contains the hypothesis verbatim and
    has no more than one sentence (mimics the real model's tendency to go
    neutral on multi-sentence premises)."""

    name = "fake"

    def score(self, pairs):
        out = []
        for premise, hyp in pairs:
            single = premise.count(". ") == 0
            hit = hyp in premise and single
            out.append(NLIScore(entailment=0.9 if hit else 0.1, contradiction=0.0, neutral=0.1 if hit else 0.9))
        return out


def test_premise_windows_adds_each_sentence_and_prefix():
    windows = premise_windows("First finding was X. Second sentence hedges.", prefix="Patient fact.")
    assert windows == [
        "Patient fact. First finding was X. Second sentence hedges.",
        "Patient fact. First finding was X.",
        "Patient fact. Second sentence hedges.",
    ]


def test_single_sentence_premise_has_one_window():
    assert premise_windows("Only one sentence here.") == ["Only one sentence here."]


def test_support_scores_takes_best_eligible_window_per_item():
    scorer = _KeywordScorer()
    passage = "Longer stays were associated with readmission. Authors note this is not causal."
    items = [
        ([passage], "Longer stays were associated with readmission.", ""),
        ([passage], "Shorter stays were associated with readmission.", ""),
        ([], "no passages at all", ""),
    ]
    assert [s.supported for s in support_scores(scorer, items)] == [True, False, False]


def test_split_sentences_handles_quotes_and_parentheses():
    text = '"Stays were longer (OR 1.14). The rate was 20.4%; authors note it is not causal."'
    assert split_sentences(text) == [
        "Stays were longer (OR 1.14).",
        "The rate was 20.4%; authors note it is not causal.",
    ]


def test_one_false_sentence_in_a_multi_sentence_claim_fails_the_claim():
    """Regression: a window holding only the *true* second sentence must not
    rescue a claim whose first sentence is false."""
    scorer = _KeywordScorer()
    passage = "Longer stays were associated with readmission. The cohort rate was 20%."
    claim = "Longer stays were not associated with readmission. The cohort rate was 20%."
    [score] = support_scores(scorer, [([passage], claim, "")])
    assert not score.supported
    [ok] = support_scores(scorer, [([passage], passage, "")])
    assert ok.supported


class _GullibleScorer:
    """Fake NLI that 'entails' anything from a single-sentence premise, like
    the real model occasionally does with short unrelated sentences."""

    name = "gullible"

    def score(self, pairs):
        return [
            NLIScore(0.9, 0.0, 0.1) if premise.count(". ") == 0 else NLIScore(0.1, 0.0, 0.9) for premise, _ in pairs
        ]


def test_unrelated_sentence_window_cannot_support_a_claim():
    passage = "HbA1c fell by 1.1 mmol/L on average. Length of stay fell by half a day."
    claim = "The records of 6502 patients were screened."
    [filtered] = support_scores(_GullibleScorer(), [([passage], claim, "")])
    assert not filtered.supported
    [unfiltered] = support_scores(_GullibleScorer(), [([passage], claim, "")], min_window_overlap=0.0)
    assert unfiltered.supported  # the failure mode the overlap filter exists for


def test_patient_fact_prefix_is_part_of_every_window():
    seen = []

    class _Spy:
        name = "spy"

        def score(self, pairs):
            seen.extend(p for p, _ in pairs)
            return [NLIScore(0.9, 0.0, 0.1)] * len(pairs)

    support_scores(_Spy(), [(["Prior stays matter. They predict readmission."], "Prior stays matter.", "Fact.")])
    assert seen and all(p.startswith("Fact. ") for p in seen)
