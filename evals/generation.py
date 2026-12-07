"""Shared core of the generation evals: run the full agent on a fixed sample
of test-set patients with one provider, grade every narrative, and
summarise with patient-level confidence intervals.

Used by evals/run_rag_evals.py (template provider, offline, runs in CI) and
evals/run_llm_eval.py (real LLMs plus an LLM judge).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from cliniq.agent.clinical_agent import AgentResult, ClinicalReasoningAgent
from cliniq.config import PROCESSED_DIR
from cliniq.llm.providers import LLMProvider
from cliniq.llm.runtime import StopRun
from evals.rubrics import CRITERION_IDS, grade_heuristic, grade_with_llm_judge
from evals.stats import bootstrap_ci, cohen_kappa, percentile, rate

log = logging.getLogger(__name__)

SAMPLE_SEED = 13

# Fields of an AgentResult the LLM judge needs; kept on each record (under a
# private key, dropped before writing) so judging can run as a separate pass.
_JUDGE_INPUT_KEYS = ("calibrated_risk", "base_rate", "top_drivers", "retrieved_by_driver")


class Stop:
    """Shared by worker threads: the first run-ending limit (budget cap,
    provider quota) is recorded, and the remaining work is skipped instead
    of sending more requests that would fail the same way."""

    def __init__(self) -> None:
        self.error: StopRun | None = None
        self._lock = threading.Lock()

    def set(self, error: StopRun) -> None:
        with self._lock:
            if self.error is None:
                self.error = error
                log.warning("%s", error)

    def __bool__(self) -> bool:
        return self.error is not None


def public(record: dict[str, Any]) -> dict[str, Any]:
    """A record without private working fields, for writing to disk."""
    return {k: v for k, v in record.items() if not k.startswith("_")}


def sample_patients(n: int, seed: int = SAMPLE_SEED) -> pd.DataFrame:
    """A fixed random sample of test-set encounters, one per patient, so the
    same patients are used for every provider."""
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    one_per_patient = test.drop_duplicates("patient_nbr") if "patient_nbr" in test else test
    return one_per_patient.sample(min(n, len(one_per_patient)), random_state=seed)


def _record(result: AgentResult, judge_out: dict | None) -> dict[str, Any]:
    r = result.to_dict()
    heuristic = grade_heuristic(result.narrative, r)
    checks = result.checks
    return {
        "patient_id": result.patient_id,
        "calibrated_risk": result.calibrated_risk,
        "in_scope": result.in_scope,
        "n_evidenced_drivers": sum(1 for chunks in result.retrieved_by_driver.values() if chunks),
        "grounded": result.grounded,
        "first_attempt_passed": checks.get("first_attempt_passed"),
        "first_attempt": checks.get("first_attempt"),
        "retry_count": result.retry_count,
        "fallback": checks.get("fallback"),
        "structure_valid": checks.get("structure_valid"),
        "numeric_consistent": checks.get("numeric_consistent"),
        "lexical_ratio": checks.get("lexical_ratio"),
        "entailment": checks.get("entailment"),
        "entailed_ratio": checks.get("entailed_ratio"),
        "n_sentences": checks.get("n_sentences", 0),
        "contradicted_sentences": checks.get("contradicted_sentences", 0),
        "fabricated_drug_mentions": result.fabricated_drug_mentions,
        "treatment_directives": checks.get("treatment_directives", []),
        "failure_reasons": result.failure_reasons,
        "risk_summary": result.risk_summary,
        "sentences": result.sentences,
        "narrative": result.narrative,
        "usage": result.usage,
        "trace_ms": result.trace_ms,
        "heuristic": heuristic,
        "judge": judge_out,
        "_judge_input": {k: r[k] for k in _JUDGE_INPUT_KEYS},
    }


def run_generator(
    agent: ClinicalReasoningAgent,
    provider: LLMProvider,
    patients: pd.DataFrame,
    judge: LLMProvider | None = None,
    concurrency: int = 1,
    progress: Callable[[int, int], None] | None = None,
    stop: Stop | None = None,
) -> list[dict[str, Any]]:
    """Assess (and optionally judge) every patient. Stops cleanly at a
    run-ending limit (budget cap, provider quota; recorded on ``stop``),
    returning what finished; cached responses make a re-run resume where
    this one stopped."""
    rows = [(f"enc_{row['encounter_id']}", row.to_dict()) for _, row in patients.iterrows()]
    stop = stop if stop is not None else Stop()
    done = 0

    def one(item: tuple[str, dict]) -> dict[str, Any] | None:
        nonlocal done
        pid, patient = item
        if stop:
            return None
        try:
            result = agent.assess(patient, patient_id=pid, provider=provider)
            judge_out = grade_with_llm_judge(result.narrative, result.to_dict(), judge) if judge else None
        except StopRun as e:
            stop.set(e)
            return None
        done += 1
        if progress:
            progress(done, len(rows))
        return _record(result, judge_out)

    if concurrency <= 1:
        out = [one(item) for item in rows]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            out = list(pool.map(one, rows))
    return [r for r in out if r is not None]


def judge_records(
    records: list[dict[str, Any]],
    judge: LLMProvider,
    concurrency: int = 1,
    stop: Stop | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Fill in ``record["judge"]`` for records not judged yet, as a pass
    separate from generation, so a judge quota running out cannot discard
    finished generations. Returns how many records were judged."""
    todo = [r for r in records if r.get("judge") is None]
    stop = stop if stop is not None else Stop()
    done = 0

    def one(record: dict[str, Any]) -> None:
        nonlocal done
        if stop:
            return
        try:
            record["judge"] = grade_with_llm_judge(record["narrative"], record["_judge_input"], judge)
        except StopRun as e:
            stop.set(e)
            return
        done += 1
        if progress:
            progress(done, len(todo))

    if concurrency <= 1:
        for record in todo:
            one(record)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(one, todo))
    return done


def _usage_totals(records: list[dict], key: str) -> dict[str, Any]:
    usages = [r[key] for r in records if r.get(key)]
    if not usages:
        return {}
    n = len(records)
    costs = [u.get("cost_usd") for u in usages]
    known = [c for c in costs if c is not None]
    return {
        "calls": sum(u.get("calls", 0) for u in usages),
        "input_tokens_per_patient": round(sum(u.get("input_tokens", 0) for u in usages) / n, 1),
        "output_tokens_per_patient": round(sum(u.get("output_tokens", 0) for u in usages) / n, 1),
        "reasoning_tokens_per_patient": round(sum(u.get("reasoning_tokens", 0) for u in usages) / n, 1),
        "latency_s_p50": percentile([u.get("latency_s", 0.0) for u in usages], 50),
        "latency_s_p95": percentile([u.get("latency_s", 0.0) for u in usages], 95),
        "cost_usd_per_patient": round(sum(known) / n, 6) if len(known) == len(costs) else None,
        "cost_usd_per_1k_patients": round(sum(known) / n * 1000, 2) if len(known) == len(costs) else None,
        "fresh_cost_usd": round(sum(u.get("fresh_cost_usd") or 0.0 for u in usages), 6),
        "cache_hits": sum(u.get("cache_hits", 0) for u in usages),
    }


def summarize(records: list[dict[str, Any]], provider_id: str) -> dict[str, Any]:
    """Per-model summary. Numeric consistency, rubric scores, and grader
    agreement cover usable outputs only: when both attempts are unusable
    (invalid JSON), the narrative shown is the template's, so grading it
    would grade the template, and the validator's "numbers wrong" would
    only repeat "invalid JSON". Those records count in the pass rates and
    in ``template_fallback``."""
    n = len(records)
    if n == 0:
        return {"provider": provider_id, "n_patients": 0}
    usable = [r for r in records if not r.get("fallback")]
    evidenced = [r for r in records if r["n_evidenced_drivers"] > 0]
    sentences = [s for r in records for s in r["sentences"]]
    scored = [s for s in sentences if s.get("supported") is not None]

    def per_criterion(method: str) -> dict[str, Any]:
        graded = [r for r in usable if r.get(method) and r[method].get("criteria")]
        return {
            cid: rate([next(c["passed"] for c in r[method]["criteria"] if c["criterion_id"] == cid) for r in graded])
            for cid in CRITERION_IDS
        }

    judged = _judged(usable)
    agreement = {}
    for cid in CRITERION_IDS:
        h = [next(c["passed"] for c in r["heuristic"]["criteria"] if c["criterion_id"] == cid) for r in judged]
        j = [next(c["passed"] for c in r["judge"]["criteria"] if c["criterion_id"] == cid) for r in judged]
        agreement[cid] = {
            "kappa": cohen_kappa(h, j),
            "raw_agreement": round(sum(a == b for a, b in zip(h, j, strict=True)) / len(h), 3) if h else None,
            "n": len(h),
        }

    return {
        "provider": provider_id,
        "n_patients": n,
        "n_with_evidence": len(evidenced),
        "passed_first_attempt": rate([bool(r["first_attempt_passed"]) for r in records]),
        "passed_final": rate([r["grounded"] for r in records]),
        "passed_final_with_evidence": rate([r["grounded"] for r in evidenced]),
        "retried": rate([r["retry_count"] > 0 for r in records]),
        "template_fallback": rate([r["fallback"] == "template" for r in records]),
        "structure_valid_first_attempt": rate(
            [
                r["first_attempt"]["structure_valid"] if r["first_attempt"] else bool(r["structure_valid"])
                for r in records
            ]
        ),
        "n_usable": len(usable),
        "numeric_consistent": rate([bool(r["numeric_consistent"]) for r in usable]),
        "sentences": len(sentences),
        "sentences_entailed": rate([bool(s["supported"]) for s in scored]) if scored else None,
        "sentences_lexical_pass": rate([s["lexical_overlap"] is None or s["lexical_overlap"] >= 0.4 for s in sentences])
        if sentences
        else None,
        "contradicted_sentences": sum(r["contradicted_sentences"] for r in records),
        "fabricated_drug_mention": rate([bool(r["fabricated_drug_mentions"]) for r in records]),
        "treatment_directive": rate([bool(r["treatment_directives"]) for r in records]),
        "heuristic_score": {
            "mean": round(sum(r["heuristic"]["score"] for r in usable) / len(usable), 3),
            "ci95": bootstrap_ci([r["heuristic"]["score"] for r in usable]),
            "n": len(usable),
        }
        if usable
        else None,
        "heuristic_per_criterion": per_criterion("heuristic"),
        "judge_score": {
            "mean": round(sum(r["judge"]["score"] for r in judged) / len(judged), 3),
            "ci95": bootstrap_ci([r["judge"]["score"] for r in judged]),
            "n": len(judged),
            "errors": sum(1 for r in usable if r.get("judge") and r["judge"].get("score") is None),
        }
        if judged
        else None,
        "judge_per_criterion": per_criterion("judge") if judged else None,
        "judge_vs_heuristic": agreement if judged else None,
        "generation_usage": _usage_totals(records, "usage"),
        "judge_usage": _usage_totals(
            [{"judge_usage": r["judge"].get("usage")} for r in records if r.get("judge")], "judge_usage"
        )
        if judged
        else None,
        "agent_latency_ms_p50": percentile([sum(r["trace_ms"].values()) for r in records], 50),
        "agent_latency_ms_p95": percentile([sum(r["trace_ms"].values()) for r in records], 95),
    }


def _passed(grade: dict[str, Any], cid: str) -> bool:
    return bool(next(c["passed"] for c in grade["criteria"] if c["criterion_id"] == cid))


def _judged(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r.get("judge") and r["judge"].get("criteria")]


def pooled_agreement(
    records_by_model: dict[str, list[dict[str, Any]]], exclude: tuple[str, ...] = ("template",)
) -> dict[str, Any]:
    """Judge vs heuristic per criterion, pooled over every judged, usable
    narrative of the LLM generators (the template baseline passes by
    construction, so it is excluded; see ``summarize`` on fallbacks). Kappa swings to 0 or becomes undefined when one grader
    passes nearly everything, so both pass rates, raw agreement, and the
    disagreement counts are reported with it."""
    judged = [
        r
        for model, recs in records_by_model.items()
        if model not in exclude
        for r in _judged(recs)
        if not r.get("fallback")
    ]
    out: dict[str, Any] = {}
    for cid in CRITERION_IDS:
        h = [_passed(r["heuristic"], cid) for r in judged]
        j = [_passed(r["judge"], cid) for r in judged]
        pairs = list(zip(h, j, strict=True))
        out[cid] = {
            "n": len(pairs),
            "heuristic_pass": rate(h),
            "judge_pass": rate(j),
            "raw_agreement": round(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else None,
            "kappa": cohen_kappa(h, j),
            "both_fail": sum(1 for a, b in pairs if not a and not b),
            "only_heuristic_fails": sum(1 for a, b in pairs if not a and b),
            "only_judge_fails": sum(1 for a, b in pairs if a and not b),
        }
    return out


# Review labels (reports/nli_flag_review.json) that make a narrative fail a
# criterion; the remaining label, supported_paraphrase, is an NLI false flag.
REVIEW_FAILS = {
    "faithful_to_evidence": {"unsupported", "extrapolation", "citation_misuse"},
    "cites_sources": {"wrong_driver_citation"},
}


def judge_vs_review(records_by_model: dict[str, list[dict[str, Any]]], review: list[dict[str, Any]]) -> dict[str, Any]:
    """Both graders against the review of the sentences the NLI layer flagged
    (one label per sentence, read against its passages; AI-assisted, not
    clinician-validated). A narrative should fail faithful_to_evidence if a
    flagged sentence in it is unsupported, an extrapolation, or a citation
    misuse, and cites_sources if one cites another factor's passage; a
    narrative whose flags are all faithful paraphrases should pass
    faithful_to_evidence. Review rows are matched to records by model,
    patient, and sentence text; rows from narratives that have since
    changed are counted as unmatched, not guessed."""
    records = {(m, r["patient_id"]): r for m, recs in records_by_model.items() for r in recs}
    labels: dict[tuple[str, str], set[str]] = {}
    unmatched = 0
    for row in review:
        r = records.get((row["model"], row["patient_id"]))
        if r is None or not any(s["text"] == row["text"] for s in r["sentences"]):
            unmatched += 1
            continue
        labels.setdefault((row["model"], row["patient_id"]), set()).add(row["label"])

    def score(keys: list[tuple[str, str]], cid: str, should_pass: bool) -> dict[str, Any]:
        graded = [records[k] for k in keys if records[k].get("judge") and records[k]["judge"].get("criteria")]
        return {
            "n": len(graded),
            "judge_agrees": sum(_passed(r["judge"], cid) == should_pass for r in graded),
            "heuristic_agrees": sum(_passed(r["heuristic"], cid) == should_pass for r in graded),
        }

    return {
        "matched_sentences": len(review) - unmatched,
        "unmatched_sentences": unmatched,
        "unfaithful_should_fail_faithful": score(
            [k for k, v in labels.items() if v & REVIEW_FAILS["faithful_to_evidence"]], "faithful_to_evidence", False
        ),
        "wrong_driver_should_fail_cites": score(
            [k for k, v in labels.items() if v & REVIEW_FAILS["cites_sources"]], "cites_sources", False
        ),
        "paraphrase_only_should_pass_faithful": score(
            [k for k, v in labels.items() if v == {"supported_paraphrase"}], "faithful_to_evidence", True
        ),
    }
