"""Generation eval with real LLMs: the same test patients through the full
agent once per model, every narrative graded by the heuristic rubric and by
an LLM judge.

Models, judge, sample size, concurrency, and budget come from an eval
profile in configs/llm.toml (CLINIQ_EVAL_PROFILE or --profile; by default,
the profile whose API key is set, Groq first). The TemplateProvider runs
alongside as the baseline.

Every model generates first; the judge then grades in a separate pass. Each
model has its own provider quota, so a limit hit on one (a free tier's daily
tokens, say) stops only that model's remaining work. The run then exits
cleanly, marks the report incomplete, and lists what is pending; re-running
replays finished work from the cache and continues.

Cost control:
- ``--dry-run`` prints a token and cost estimate and exits without calling
  any API.
- A normal run prints the same estimate, refuses to start if it exceeds the
  budget, and enforces the budget as a hard cap while running
  (CLINIQ_BUDGET_USD overrides the profile's budget_usd).
- Every response is cached under .cache/llm/, so a re-run costs nothing and a
  run stopped by the cap or a rate limit resumes where it left off.
- For free tiers, the dry run also prints each model's estimated tokens
  against its daily quota (``tokens_per_day`` in configs/llm.toml).

What the judge numbers are, and are not: the judge is an LLM grading
another LLM's output. Its agreement with the deterministic heuristic grader
is reported as Cohen's kappa per criterion, a consistency check between two
automated graders. Neither grader has been validated against human labels.

Usage:
    python -m evals.run_llm_eval --dry-run
    python -m evals.run_llm_eval
    python -m evals.run_llm_eval --profile groq --n 20
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import UTC, datetime
from typing import Any

from cliniq.agent.clinical_agent import SYSTEM_PROMPT, ClinicalReasoningAgent
from cliniq.config import REPORTS_DIR
from cliniq.llm import ollama
from cliniq.llm.providers import TemplateProvider, provider_for_model
from cliniq.llm.runtime import (
    BudgetExceededError,
    BudgetGuard,
    UsageLedger,
    cost_usd,
    estimate_tokens,
    eval_profile,
    load_llm_config,
    model_spec,
)
from cliniq.risk_model import top_risk_drivers
from evals.generation import Stop, judge_records, public, run_generator, sample_patients, summarize
from evals.rubrics import JUDGE_PROMPT_VERSION, JUDGE_SYSTEM, RUBRIC

log = logging.getLogger(__name__)

# Planning assumptions for the pre-run estimate (the cap uses real usage).
RETRY_RATE_ASSUMED = 0.3
OUTPUT_TOKENS_ASSUMED = {False: 450, True: 2500}  # non-reasoning, reasoning
JUDGE_OUTPUT_TOKENS_ASSUMED = {False: 500, True: 2500}


def _output_tokens(model: str, judging: bool) -> int:
    spec = model_spec(model)
    prior = (JUDGE_OUTPUT_TOKENS_ASSUMED if judging else OUTPUT_TOKENS_ASSUMED)[spec.reasoning]
    return min(spec.expected_output_tokens or prior, spec.max_tokens)


def estimate(profile: dict[str, Any], agent: ClinicalReasoningAgent, n: int) -> dict[str, Any]:
    """Rough cost and token use per model from real prompts for the sampled
    patients."""
    patients = sample_patients(n)
    prompt_tokens = []
    for _, row in patients.iterrows():
        X = agent._build_feature_row(row.to_dict())
        drivers = top_risk_drivers(agent.explainer, X, k=3)
        retrieved, _ = agent._retrieve_for_drivers(drivers)
        prompt = agent._build_prompt("est", 0.15, drivers, retrieved)
        prompt_tokens.append(estimate_tokens(SYSTEM_PROMPT + prompt) + 350)  # + schema
    mean_prompt = sum(prompt_tokens) / len(prompt_tokens)
    judge_prompt = mean_prompt + estimate_tokens(JUDGE_SYSTEM) + 60 * len(RUBRIC) + 400

    rows, total = [], 0.0
    for model in profile["generators"]:
        calls = n * (1 + RETRY_RATE_ASSUMED)
        in_t, out_t = int(mean_prompt * calls), int(_output_tokens(model, False) * calls)
        c = cost_usd(model_spec(model), in_t, out_t)
        rows.append(
            {"model": model, "role": "generator", "calls": round(calls), "tokens": in_t + out_t, "est_cost_usd": c}
        )
        total += c or 0.0
    judge = profile["judge"]
    judged = n * (len(profile["generators"]) + int(profile.get("judge_baseline", True)))
    in_t, out_t = int(judge_prompt * judged), int(_output_tokens(judge, True) * judged)
    c = cost_usd(model_spec(judge), in_t, out_t)
    rows.append({"model": judge, "role": "judge", "calls": judged, "tokens": in_t + out_t, "est_cost_usd": c})
    total += c or 0.0

    tokens_by_model: dict[str, int] = {}
    for r in rows:
        tokens_by_model[r["model"]] = tokens_by_model.get(r["model"], 0) + r["tokens"]
    quota_days = {m: round(t / tpd, 1) for m, t in tokens_by_model.items() if (tpd := model_spec(m).tokens_per_day)}
    return {
        "rows": rows,
        "total_usd": round(total, 4),
        "unpriced_models": [r["model"] for r in rows if r["est_cost_usd"] is None],
        "mean_prompt_tokens": round(mean_prompt),
        "tokens_by_model": tokens_by_model,
        "daily_quota_days": quota_days,
    }


def _print_estimate(est: dict[str, Any], budget: float | None, billing: str | None = None) -> None:
    print(
        f"\nEstimate (mean generation prompt ~{est['mean_prompt_tokens']} tokens; assumes {RETRY_RATE_ASSUMED:.0%} retries):"
    )
    for r in est["rows"]:
        cost = f"${r['est_cost_usd']:.3f}" if r["est_cost_usd"] is not None else "cost unknown (no price configured)"
        print(f"  {r['role']:9s} {r['model']:30s} ~{r['calls']:4d} calls  ~{r['tokens'] / 1000:5.0f}K tokens  {cost}")
    print(
        f"  total ~${est['total_usd']:.2f} at list prices   budget cap: {'none' if budget is None else f'${budget:.2f}'}"
    )
    if billing:
        print(f"  billing: {billing}")
    if est.get("daily_quota_days"):
        days = est["daily_quota_days"]
        print("  daily token quota (free tier): " + ", ".join(f"{m} ~{d} day(s)" for m, d in days.items()))
        if max(days.values()) > 1:
            print("  The run stops cleanly at a daily limit; re-run after it resets to continue from the cache.")
    print()


def run(profile_name: str | None = None, n: int | None = None, dry_run: bool = False) -> dict:
    profile = eval_profile(profile_name)
    n = n or int(profile["n_patients"])
    budget = float(os.environ.get("CLINIQ_BUDGET_USD", profile["budget_usd"]))
    agent = ClinicalReasoningAgent(provider=TemplateProvider())
    print(f"Eval profile: {profile['name']}")

    est = estimate(profile, agent, n)
    _print_estimate(est, budget, profile.get("billing"))
    if dry_run:
        return {"estimate": est}
    guard, ledger = BudgetGuard.for_profile(profile["name"], budget), UsageLedger()
    remaining = budget - guard.spent_usd
    print(f"Already spent on profile {profile['name']!r}: ${guard.spent_usd:.4f}; remaining ${remaining:.2f}")
    if est["total_usd"] > remaining:
        print(
            f"Warning: the estimate (${est['total_usd']:.2f}) exceeds the remaining budget. The run will stop at the "
            "cap; cached responses mean re-running after raising CLINIQ_BUDGET_USD resumes where it stopped."
        )
    judge = provider_for_model(profile["judge"], budget=guard, ledger=ledger)
    providers = {
        p.model_id: p
        for p in (provider_for_model(m, budget=guard, ledger=ledger) for m in ["template", *profile["generators"]])
    }
    patients = sample_patients(n)
    concurrency = int(profile.get("concurrency", 4))
    judge_baseline = bool(profile.get("judge_baseline", True))

    def progress(done: int, total: int) -> None:
        if done % 10 == 0 or done == total:
            print(f"    {done}/{total}  (spent ${guard.spent_usd:.3f})", flush=True)

    # 1. Generation, model by model (each has its own provider quota).
    all_records: dict[str, list[dict]] = {}
    wall: dict[str, float] = {}
    stops: list[str] = []
    budget_hit = False
    for label, provider in providers.items():
        print(f"--> generate: {label}")
        start, stop = time.perf_counter(), Stop()
        all_records[label] = run_generator(
            agent, provider, patients, concurrency=concurrency, progress=progress, stop=stop
        )
        wall[label] = round(time.perf_counter() - start, 1)
        if stop.error:
            stops.append(str(stop.error))
            print(f"    stopped after {len(all_records[label])}/{n} patients")
            if isinstance(stop.error, BudgetExceededError):
                budget_hit = True
                break

    # 2. Judging, LLM outputs first and the template baseline last.
    to_judge = [label for label in all_records if label != "template"]
    if judge_baseline and "template" in all_records:
        to_judge.append("template")
    judge_stop = Stop()
    for label in [] if budget_hit else to_judge:
        print(f"--> judge ({judge.model_id}): {label}")
        judge_records(all_records[label], judge, concurrency=concurrency, stop=judge_stop, progress=progress)
        if judge_stop.error:
            stops.append(str(judge_stop.error))
            break

    pending = [
        f"{label}: {len(all_records.get(label, []))}/{n} patients generated"
        for label in providers
        if len(all_records.get(label, [])) < n
    ]
    for label in to_judge if not budget_hit else []:
        judged = sum(1 for r in all_records[label] if r.get("judge") is not None)
        if judged < n:
            pending.append(f"judge on {label}: {judged}/{n} narratives graded")

    results: dict[str, Any] = {}
    for label, records in all_records.items():
        results[label] = summarize(records, label)
        results[label]["wall_time_s"] = wall[label]
    fallbacks = [f for p in [*providers.values(), judge] for f in getattr(p, "fallbacks", [])]

    output = {
        "summary": results,
        "_meta": {
            "profile": profile["name"],
            "judge": judge.model_id,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "judge_baseline": judge_baseline,
            "n_patients": n,
            "complete": not pending,
            "pending": pending,
            "stops": stops,
            "entailment_model": getattr(agent.entailment, "name", None),
            "budget_usd": budget,
            "billing": profile.get("billing"),
            # This run's spend on uncached calls, and the profile's running
            # total across runs (the total is what the budget cap applies to).
            "fresh_spend_usd": round(ledger.total().fresh_cost_usd or 0.0, 4),
            "profile_spend_usd": round(guard.spent_usd, 4),
            "estimate": est,
            "capability_fallbacks": sorted(set(fallbacks)),
            "self_hosted_models": ollama.provenance_for([*providers.values(), judge]),
            "usage_by_model": ledger.to_dict(),
            "prices_as_of": load_llm_config()["meta"]["prices_as_of"],
            "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "human_validated": False,
        },
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "llm_eval.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    # Per-patient outputs (narratives, guardrail findings, judge rationales)
    # are kept separately so the summary stays small and readable.
    with open(REPORTS_DIR / "llm_eval_records.json", "w") as f:
        json.dump({k: [public(r) for r in v] for k, v in all_records.items()}, f, indent=1, default=str)
    fresh = ledger.total().fresh_cost_usd or 0.0
    print(
        f"\nFresh API spend this run: ${fresh:.4f} (${guard.spent_usd:.4f} on profile {profile['name']!r} so far), "
        f"at list prices. Wrote {REPORTS_DIR / 'llm_eval.json'}"
    )
    if pending:
        print("\nINCOMPLETE: stopped by a provider limit or the budget cap. Pending:")
        for item in pending:
            print(f"  - {item}")
        for reason in stops:
            print(f"  reason: {reason}")
        print("Re-run `make results` after the limit resets: finished work replays from the cache at no cost.")
    else:
        print("Complete: every model generated and judged for all patients.")
    return {"summary": results, "_meta": output["_meta"]}


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", help="eval profile from configs/llm.toml (default: CLINIQ_EVAL_PROFILE or xai)")
    parser.add_argument("--n", type=int, help="number of test patients (default: the profile's n_patients)")
    parser.add_argument("--dry-run", action="store_true", help="print the cost estimate and exit")
    args = parser.parse_args()
    run(args.profile, args.n, args.dry_run)


if __name__ == "__main__":
    main()
