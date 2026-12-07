"""Consolidate every evaluation pillar into reports/eval_report.md.

Risk-model and fairness numbers are produced at training time
(cliniq.risk_model, cliniq.fairness_audit) and read from reports/*.json here.
The guardrail benchmark, retrieval benchmarks, template generation baseline,
and test suite run fresh. Results from real LLMs (reports/llm_eval.json,
written by `make llm-eval`) are included when present; they cost money, so
they are never re-run here.

Usage:
    python -m evals.run_all
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cliniq.config import REPORTS_DIR, ROOT
from evals.generation import judge_vs_review, pooled_agreement
from evals.run_guardrail_eval import run as run_guardrail_eval
from evals.run_rag_evals import run as run_rag_evals
from evals.run_retrieval_eval import run as run_retrieval_eval


def run_test_suite() -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q", "--tb=short", "-p", "no:cacheprovider"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "passed": proc.returncode == 0,
        "summary_line": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
        "output_tail": "\n".join(proc.stdout.splitlines()[-40:]),
    }


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _ci(ci: list[float] | None) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"


def _risk_section(risk: dict | None) -> list[str]:
    lines = ["## 1. Risk model (test set)", ""]
    if not risk:
        return [*lines, "_reports/risk_model_metrics.json not found; run `make train`._"]
    ot = risk["outreach_threshold"]
    lines += [
        f"{risk['n_test_encounters']:,} encounters from {risk['n_test_patients']:,} patients; "
        f"base rate {_pct(risk['base_rate'])}. 95% CIs from a patient-level bootstrap.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| AUROC | {risk['auroc']:.3f} {_ci(risk['auroc_ci95'])} |",
        f"| AUROC, logistic-regression baseline | {risk['baseline_logistic_regression_auroc']:.3f} |",
        f"| AUPRC | {risk['auprc']:.3f} {_ci(risk['auprc_ci95'])} |",
        f"| Brier score (calibrated) | {risk['brier_calibrated']:.4f} |",
        f"| Brier skill score vs. base rate | {risk['brier_skill_score']:.3f} |",
        "",
        "Capacity-based operating points (contact the top-k% by model score):",
        "",
        "| Flag rate | Patients flagged | Readmissions reached | Precision |",
        "|---|---|---|---|",
    ]
    for op in risk["operating_points"]:
        lines.append(
            f"| {_pct(op['flag_rate'])} | {op['n_flagged']:,} | "
            f"{_pct(op['recall_at_flag_rate'])} | {_pct(op['precision_at_flag_rate'])} |"
        )
    lines += [
        "",
        f"The deployed outreach rule (raw score >= {ot['raw_score_threshold']:.4f}, chosen on validation for a "
        f"{_pct(ot['target_flag_rate'])} capacity) flags {_pct(ot['realized_flag_rate_test'])} of test "
        f"patients, reaching {_pct(ot['recall_test'])} of readmissions at {_pct(ot['precision_test'])} precision.",
    ]
    return lines


def _fairness_section(fairness: dict | None) -> list[str]:
    lines = ["## 2. Fairness audit (test set, deployed threshold)", ""]
    if not fairness:
        return [*lines, "_reports/fairness_audit.json not found; run `make audit`._"]
    meta = fairness["_meta"]
    lines += [
        f"Disparity scalars include only groups with n >= {meta['min_group_n']} and "
        f">= {meta['min_group_positives']} readmissions.",
        "",
        "| Attribute | Demographic parity diff | Equalized odds diff | AUROC range (included groups) "
        "| Excluded (small sample) |",
        "|---|---|---|---|---|",
    ]
    for attr in ("race", "gender", "age_bucket"):
        s = fairness[attr]["summary"]
        excluded = ", ".join(s["groups_excluded_small_sample"]) or "none"
        lines.append(
            f"| {attr} | {s['demographic_parity_difference']:.3f} | {s['equalized_odds_difference']:.3f} "
            f"| {s['auroc_min']:.3f} - {s['auroc_max']:.3f} | {excluded} |"
        )
    lowest = min(
        (
            (attr, group, row)
            for attr in ("race", "gender", "age_bucket")
            for group, row in fairness[attr]["groups"].items()
            if row["included_in_summary"]
        ),
        key=lambda t: t[2]["auroc"],
    )
    attr, group, row = lowest
    lines += [
        "",
        f"Lowest-AUROC included group: {attr} = {group}, AUROC {row['auroc']:.3f} "
        f"{_ci(row['auroc_ci95'])} (n={row['n']:,}, {row['positives']} readmissions) vs. "
        f"{meta['overall_auroc']:.3f} overall.",
    ]
    return lines


def _rate(r: dict | None) -> str:
    if not r or r.get("rate") is None:
        return "n/a"
    ci = r.get("ci95")
    return f"{r['rate'] * 100:.0f}%" + (f" [{ci[0] * 100:.0f}, {ci[1] * 100:.0f}]" if ci else "")


GUARDRAIL_COLUMNS = (
    ("lexical", "Lexical"),
    ("numeric", "Numbers"),
    ("nli_full", "NLI, whole passage"),
    ("nli_windows", "NLI, all windows"),
    ("nli", "NLI, relevant windows"),
    ("deployed", "Deployed (all layers)"),
)


def _guardrail_section(g: dict | None) -> list[str]:
    lines = ["## 3. Guardrail detection (perturbation benchmark)", ""]
    if not g:
        return [*lines, "_Not run; `make guardrail-eval`._"]
    meta, s = g["_meta"], g["summary"]
    lines += [
        f"{meta['n_cases']} (passage, claim) pairs built from {meta['curated_passages']} curated and "
        f"{meta['expanded_passages']} PubMed passages: true claims copied from the passage (controls) plus one "
        "deterministic perturbation each. A layer *catches* a perturbed claim if it does not mark it supported, "
        "and *false-flags* a control if it rejects it. 95% Wilson intervals. The deployed guardrail requires every "
        "layer to pass.",
        "",
        "| Case | n | " + " | ".join(label for _, label in GUARDRAIL_COLUMNS) + " |",
        "|---|---|" + "---|" * len(GUARDRAIL_COLUMNS),
    ]
    for kind, row in s.items():
        label = "control (false flags)" if kind == "control" else kind.replace("_", " ")
        cells = []
        for layer, _ in GUARDRAIL_COLUMNS:
            v = row.get(layer)
            if not v:
                cells.append("n/a")
                continue
            value, ci = next(iter(v.values())), v.get("ci95")
            cells.append(f"{value * 100:.1f}%" + (f" [{ci[0] * 100:.0f}, {ci[1] * 100:.0f}]" if ci else ""))
        lines.append(f"| {label} | {row['n']} | " + " | ".join(cells) + " |")
    if s["control"].get("nli") is None:
        lines += ["", "_NLI model not available in this environment (`make models`)._"]
    return lines


def _retrieval_table(bench: dict, metrics: tuple[str, ...]) -> list[str]:
    lines = ["| Method | " + " | ".join(metrics) + " | Δ MRR vs BM25 (p) |", "|---" * (len(metrics) + 2) + "|"]
    comps = bench.get("vs_bm25", {})
    for name, m in bench["methods"].items():
        cells = []
        for metric in metrics:
            v = m.get(metric)
            cells.append(f"{v['mean']:.3f} {_ci(v['ci95'])}" if v else "n/a")
        diff = comps.get(name, {}).get("mrr")
        delta = f"{diff['mean_diff']:+.3f} (p={diff['p_value']:.3f})" if diff else "baseline"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {delta} |")
    return lines


def _retrieval_section(retrieval: dict) -> list[str]:
    cur = retrieval["curated"]
    lines = [
        "## 4. Retrieval",
        "",
        f"**A. Curated** ({cur['_meta']['n_queries']} queries, {cur['_meta']['n_chunks']} passages, original binary "
        "labels; CI floor on BM25). 95% bootstrap CIs over queries; Δ is a paired bootstrap against BM25.",
        "",
        *_retrieval_table(cur, ("mrr", "recall@5", "ndcg@10")),
    ]
    if cur["_meta"].get("skipped"):
        lines += ["", f"_Skipped (ml extra not installed): {', '.join(cur['_meta']['skipped'])}._"]
    exp = retrieval.get("expanded")
    lines += [""]
    if not exp:
        return [*lines, "**B. Expanded**: not run (needs `make corpus-expanded` and `make label-relevance`)."]
    meta = exp["_meta"]
    labels = meta.get("labels") or {}
    agree = (labels.get("agreement_with_original_labels") or {}).get("original_labels_judged_relevant")
    lines += [
        f"**B. Expanded** ({meta['n_queries']} queries, {meta['n_chunks']} passages: curated + PubMed abstracts). "
        f"Graded 0/1/2 relevance from an LLM judge ({labels.get('judge', 'unknown')}) over a pool of every method's "
        f"top {labels.get('pool_depth', 10)} ({meta['n_judged']} judged pairs, {meta['mean_relevant_per_query']} "
        "relevant per query on average). **Model-generated labels, not human-validated**"
        + (f"; they recover {agree * 100:.0f}% of the original 20-query labels." if agree is not None else ".")
        + " The hybrid's dense half (text-only MedCPT) was chosen on benchmark A, which shares 20 queries with B.",
        "",
        *_retrieval_table(exp, ("mrr", "ndcg@10", "recall@10")),
    ]
    return lines


def _template_section(rag: dict) -> list[str]:
    return [
        f"## 5. Generation baseline (template provider, {rag['n_patients']} test patients)",
        "",
        f"Passed all guardrails: {_rate(rag['passed_final'])} | sentences entailed: {_rate(rag.get('sentences_entailed'))} "
        f"| heuristic rubric: {rag['heuristic_score']['mean']:.2f} | agent latency p50/p95: "
        f"{rag['agent_latency_ms_p50']:.0f}/{rag['agent_latency_ms_p95']:.0f} ms",
        "",
        "The template quotes passages verbatim and states the risk with a fixed sentence, so these pass by "
        "construction. It is a wiring check and the floor the LLMs are compared against, not a quality result.",
    ]


def _llm_section(llm: dict | None) -> list[str]:
    lines = ["## 6. Generation with real LLMs", ""]
    if not llm:
        return [*lines, "_Not run yet: add GROQ_API_KEY (or XAI_API_KEY) to .env and run `make results`._"]
    meta, summ = llm["_meta"], llm["summary"]
    if not meta.get("complete", True):
        lines += [
            "**Partial run** (stopped by a provider limit; re-run `make results` to continue). Pending: "
            + "; ".join(meta.get("pending", []))
            + ".",
            "",
        ]
    billing = f" {meta['billing']}." if meta.get("billing") else ""
    if "profile_spend_usd" in meta:
        spend = (
            f"fresh API spend ${meta['fresh_spend_usd']:.2f} this run, "
            f"${meta['profile_spend_usd']:.2f} on the profile so far,"
        )
    else:  # older runs stored only the profile's running total, under this key
        spend = f"API spend ${meta['fresh_spend_usd']:.2f} on the profile so far,"
    lines += [
        f"Profile `{meta['profile']}`, {meta['n_patients']} test patients per model, judge `{meta['judge']}` "
        f"(prompt v{meta.get('judge_prompt_version', '2.0')}), "
        f"NLI `{meta['entailment_model']}`. Run {meta['run_at']}; {spend} "
        f"at list prices (as of {meta['prices_as_of']}).{billing} Rates with 95% Wilson intervals; scores with "
        "bootstrap CIs over patients. Numbers correct, rubric scores, and agreement cover usable outputs only: an "
        "invalid-JSON reply is served as the template narrative (a fallback) and counts as not passed.",
        "",
        "| Model | Passed 1st try | Passed after retry | Fallbacks | Sentences entailed | Numbers correct | Heuristic rubric | Judge rubric | p50 latency | Cost / 1k patients |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summ.items():
        g = s.get("generation_usage") or {}
        judge = s.get("judge_score")
        cost = g.get("cost_usd_per_1k_patients")
        judge_cell = f"{judge['mean']:.3f} {_ci(judge['ci95'])}" if judge else "not judged"
        latency_cell = f"{g['latency_s_p50']:.1f}s" if g.get("latency_s_p50") is not None else "-"
        cost_cell = f"${cost:.2f}" if cost is not None else "-"
        heuristic = s["heuristic_score"]
        heuristic_cell = f"{heuristic['mean']:.3f} {_ci(heuristic['ci95'])}" if heuristic else "n/a"
        fallbacks = s["template_fallback"]
        lines.append(
            f"| {name} | {_rate(s['passed_first_attempt'])} | {_rate(s['passed_final'])} "
            f"| {fallbacks['k']}/{fallbacks['n']} "
            f"| {_rate(s.get('sentences_entailed'))} | {_rate(s['numeric_consistent'])} "
            f"| {heuristic_cell} | {judge_cell} | {latency_cell} | {cost_cell} |"
        )
    lines += [
        "",
        "Judge vs heuristic agreement per criterion. Both graders are automated; **neither is validated against "
        "human labels**, so agreement is consistency, not accuracy.",
        "",
    ]
    agreement = llm.get("agreement") or {}
    if agreement:
        n = max(a["n"] for a in agreement.values())
        lines += [
            f"Pooled over the {n} judged narratives of the LLM generators (template excluded: it passes by "
            "construction). Kappa is 0 or undefined when one grader passes nearly everything, so pass rates "
            "and raw agreement are shown with it.",
            "",
            "| Criterion | Heuristic passes | Judge passes | Raw agreement | Kappa | Only heuristic fails | Only judge fails |",
            "|---|---|---|---|---|---|---|",
        ]
        for cid, a in agreement.items():
            kappa = "undefined" if a["kappa"] is None else f"{a['kappa']:.2f}"
            lines.append(
                f"| {cid} | {_rate(a['heuristic_pass'])} | {_rate(a['judge_pass'])} | {a['raw_agreement']:.2f} "
                f"| {kappa} | {a['only_heuristic_fails']} | {a['only_judge_fails']} |"
            )
    review = llm.get("review_check")
    if review and review["matched_sentences"]:
        bad, wrong, para = (
            review["unfaithful_should_fail_faithful"],
            review["wrong_driver_should_fail_cites"],
            review["paraphrase_only_should_pass_faithful"],
        )
        lines += [
            "",
            "Both graders against the review of the sentences the NLI layer flagged "
            f"(`reports/nli_flag_review.json`, {review['matched_sentences']} sentences matched to this run; labels "
            "AI-assisted, **not clinician-validated**). The review covers only NLI-flagged sentences, so the "
            "heuristic, which uses NLI, agrees on the first row and disagrees on the last by construction; the "
            "rows test the judge:",
            "",
            "| Narratives | Expected | Judge agrees | Heuristic agrees |",
            "|---|---|---|---|",
            f"| with an unsupported, extrapolated, or misused claim | fail faithful_to_evidence | {bad['judge_agrees']}/{bad['n']} | {bad['heuristic_agrees']}/{bad['n']} |",
            f"| citing another factor's passage | fail cites_sources | {wrong['judge_agrees']}/{wrong['n']} | {wrong['heuristic_agrees']}/{wrong['n']} |",
            f"| whose only flags are faithful paraphrases | pass faithful_to_evidence | {para['judge_agrees']}/{para['n']} | {para['heuristic_agrees']}/{para['n']} |",
        ]
    if meta.get("capability_fallbacks"):
        lines += ["", "Capability fallbacks during the run: " + "; ".join(meta["capability_fallbacks"])]
    return lines


def build_markdown_report(
    risk: dict | None,
    fairness: dict | None,
    guardrail: dict | None,
    retrieval: dict,
    rag: dict,
    llm: dict | None,
    tests: dict,
) -> str:
    lines = [
        "# ClinIQ evaluation report",
        "",
        "Regenerate with `make eval` (offline) or `make results` (with an API key).",
        "",
    ]
    for section in (
        _risk_section(risk),
        _fairness_section(fairness),
        _guardrail_section(guardrail),
        _retrieval_section(retrieval),
        _template_section(rag),
        _llm_section(llm),
        ["## 7. Test suite", "", f"`pytest tests`: {tests['summary_line'] or 'no output'}"],
    ):
        lines += [*section, ""]
    return "\n".join(lines)


def run() -> None:
    print("Running guardrail eval...")
    guardrail = run_guardrail_eval()
    print("Running retrieval eval...")
    retrieval = run_retrieval_eval()
    print("Running template generation eval...")
    rag = run_rag_evals()
    print("Running test suite...")
    tests = run_test_suite()
    print(f"  {tests['summary_line']}")

    llm = _load_json(REPORTS_DIR / "llm_eval.json")
    if llm:
        records = _load_json(REPORTS_DIR / "llm_eval_records.json") or {}
        review = _load_json(REPORTS_DIR / "nli_flag_review.json")
        llm["agreement"] = pooled_agreement(records) if records else None
        llm["review_check"] = judge_vs_review(records, review["sentences"]) if records and review else None
    report = build_markdown_report(
        _load_json(REPORTS_DIR / "risk_model_metrics.json"),
        _load_json(REPORTS_DIR / "fairness_audit.json"),
        guardrail,
        retrieval,
        rag,
        {k: llm[k] for k in ("summary", "_meta", "agreement", "review_check")} if llm else None,
        tests,
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "eval_report.md").write_text(report)
    print(f"Wrote {REPORTS_DIR / 'eval_report.md'}")

    if not tests["passed"]:
        print(tests["output_tail"])
        sys.exit(1)


if __name__ == "__main__":
    run()
