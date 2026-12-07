"""Judge-vs-heuristic agreement and the judge-vs-review check
(evals.generation.pooled_agreement, judge_vs_review)."""

from __future__ import annotations

from evals.generation import judge_vs_review, pooled_agreement
from evals.rubrics import CRITERION_IDS


def _grade(fails: tuple[str, ...] = ()) -> dict:
    return {"criteria": [{"criterion_id": c, "passed": c not in fails} for c in CRITERION_IDS]}


def _record(pid: str, text: str, heuristic_fails=(), judge_fails=(), judged=True) -> dict:
    return {
        "patient_id": pid,
        "sentences": [{"text": text}],
        "heuristic": _grade(heuristic_fails),
        "judge": _grade(judge_fails) if judged else None,
    }


def test_pooled_agreement_excludes_template_and_unjudged_records():
    records = {
        "template": [_record("t1", "x", judge_fails=("cites_sources",))],
        "m1": [
            _record("p1", "a", heuristic_fails=("faithful_to_evidence",)),
            _record("p2", "b", heuristic_fails=("faithful_to_evidence",), judge_fails=("faithful_to_evidence",)),
            _record("p3", "c", judge_fails=("faithful_to_evidence",)),
            _record("p4", "d", judged=False),
        ],
    }
    out = pooled_agreement(records)
    faithful = out["faithful_to_evidence"]
    assert faithful["n"] == 3
    assert (faithful["both_fail"], faithful["only_heuristic_fails"], faithful["only_judge_fails"]) == (1, 1, 1)
    assert faithful["raw_agreement"] == round(1 / 3, 3)
    # The template's cites_sources fail is excluded, so both graders always pass: kappa undefined.
    assert out["cites_sources"]["kappa"] is None and out["cites_sources"]["raw_agreement"] == 1.0


def test_judge_vs_review_scores_each_reference_group():
    records = {
        "m1": [
            # unsupported claim: judge misses it, heuristic (NLI) catches it
            _record("p1", "s1", heuristic_fails=("faithful_to_evidence",)),
            # wrong-driver citation: both fail cites_sources
            _record("p2", "s2", heuristic_fails=("cites_sources",), judge_fails=("cites_sources",)),
            # paraphrase only: judge passes it, heuristic (NLI) fails it
            _record("p3", "s3", heuristic_fails=("faithful_to_evidence",)),
        ]
    }
    review = [
        {"model": "m1", "patient_id": "p1", "text": "s1", "label": "unsupported"},
        {"model": "m1", "patient_id": "p2", "text": "s2", "label": "wrong_driver_citation"},
        {"model": "m1", "patient_id": "p3", "text": "s3", "label": "supported_paraphrase"},
        {"model": "m1", "patient_id": "p3", "text": "changed since review", "label": "unsupported"},
    ]
    out = judge_vs_review(records, review)
    assert (out["matched_sentences"], out["unmatched_sentences"]) == (3, 1)
    assert out["unfaithful_should_fail_faithful"] == {"n": 1, "judge_agrees": 0, "heuristic_agrees": 1}
    assert out["wrong_driver_should_fail_cites"] == {"n": 1, "judge_agrees": 1, "heuristic_agrees": 1}
    assert out["paraphrase_only_should_pass_faithful"] == {"n": 1, "judge_agrees": 1, "heuristic_agrees": 0}
