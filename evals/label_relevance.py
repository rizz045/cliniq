"""Relevance labels for the expanded retrieval benchmark, by pooled LLM
judgment.

For each of the 60 queries, the top POOL_DEPTH passages from every
retrieval method are pooled (TREC-style), and an LLM judge grades each
pooled passage:

  2  directly answers or addresses the query
  1  on topic and partly useful
  0  not relevant

Passages are sent in batches of BATCH_SIZE. The response schema constrains
``chunk_id`` to the IDs in that batch (a dynamic enum), so the judge cannot
grade a passage it was not shown; any passage it skips is re-asked once and
otherwise left unjudged.

Output (committed, IDs and grades only, no abstract text):
  evals/retrieval_qrels_expanded.jsonl       {"qid", "chunk_id", "grade"}
  evals/retrieval_qrels_expanded.meta.json   judge, date, pool, prompt version

On a free tier the ~2,000 pairs can exceed a day's token quota. The run then
stops cleanly without writing the label files; every finished batch is
cached, so re-running after the limit resets continues where it stopped.

These labels are model judgments, not human labels. As a consistency check,
the meta file reports how well the judge's grades on the 20 original queries
recover the original golden set's labels.

Usage:
    python -m evals.label_relevance --dry-run
    python -m evals.label_relevance
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from cliniq.llm import ollama
from cliniq.llm.providers import LLMProvider, provider_for_model
from cliniq.llm.runtime import (
    BudgetGuard,
    StopRun,
    UsageLedger,
    cost_usd,
    estimate_tokens,
    eval_profile,
    model_spec,
)
from cliniq.rag.retriever import load_chunks
from evals.generation import Stop
from evals.run_retrieval_eval import (
    EXPANDED_CHUNKS_PATH,
    EXPANDED_QRELS_PATH,
    EXPANDED_QUERIES_PATH,
    build_searchers,
    load_golden_set,
    load_jsonl,
)

log = logging.getLogger(__name__)

POOL_DEPTH = 10
BATCH_SIZE = 20
PROMPT_VERSION = "v1"

SYSTEM = (
    "You judge search results for a clinical literature search engine. For each passage, grade how well it "
    "answers the search query:\n"
    "2 = directly answers or addresses the query's specific question;\n"
    "1 = on the query's topic and partly useful, but does not answer it;\n"
    "0 = not relevant to the query.\n"
    "Judge each passage on its own text. Grade every passage exactly once. Return JSON only."
)


def _schema(ids: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "grades": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "chunk_id": {"type": "string", "enum": ids},
                        "grade": {"type": "integer", "enum": [0, 1, 2]},
                    },
                    "required": ["chunk_id", "grade"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["grades"],
        "additionalProperties": False,
    }


def _prompt(query: str, passages: list[dict]) -> str:
    lines = [f"Search query: {query}", "", "Passages:"]
    for p in passages:
        lines.append(f'[{p["chunk_id"]}] {p.get("title", "")} ({p["year"]}): "{p["text"]}"')
    return "\n".join(lines)


def build_pools(depth: int = POOL_DEPTH) -> tuple[dict[str, list[str]], list[str]]:
    searchers, skipped, _ = build_searchers(EXPANDED_CHUNKS_PATH, dense=True)
    if skipped:
        sys.exit("Pooling needs every retrieval method; install the ml extra (`uv sync --extra ml`).")
    pools: dict[str, list[str]] = {}
    for q in load_jsonl(EXPANDED_QUERIES_PATH):
        ids: dict[str, None] = {}
        for search in searchers.values():
            for hit in search(q["query"], depth):
                ids[hit["chunk_id"]] = None
        pools[q["qid"]] = list(ids)
    return pools, sorted(searchers)


def _grade(judge: LLMProvider, query: str, passages: list[dict]) -> dict[str, int]:
    ids = [p["chunk_id"] for p in passages]
    resp = judge.complete_json(_prompt(query, passages), _schema(ids), system=SYSTEM, schema_name="relevance_grades")
    grades: dict[str, int] = {}
    for item in (resp.data or {}).get("grades", []):
        if isinstance(item, dict) and item.get("chunk_id") in ids and item.get("grade") in (0, 1, 2):
            grades.setdefault(item["chunk_id"], int(item["grade"]))
    return grades


def label_query(judge: LLMProvider, query: str, passages: list[dict]) -> dict[str, int | None]:
    grades: dict[str, int] = {}
    for i in range(0, len(passages), BATCH_SIZE):
        grades.update(_grade(judge, query, passages[i : i + BATCH_SIZE]))
    missing = [p for p in passages if p["chunk_id"] not in grades]
    if missing:
        grades.update(_grade(judge, query, missing))
    return {p["chunk_id"]: grades.get(p["chunk_id"]) for p in passages}


def original_label_agreement(qrels: list[dict]) -> dict[str, Any]:
    """How well the judge's grades on the 20 original queries recover the
    original golden labels (curated passages only, since those are all the
    original set labeled)."""
    golden = load_golden_set()
    queries = load_jsonl(EXPANDED_QUERIES_PATH)[: len(golden)]
    by_q: dict[str, dict[str, int]] = {}
    for r in qrels:
        if r["grade"] is not None:
            by_q.setdefault(r["qid"], {})[r["chunk_id"]] = r["grade"]
    tp = fn = fp = 0
    for q, g in zip(queries, golden, strict=True):
        judged = {cid: grade for cid, grade in by_q.get(q["qid"], {}).items() if not cid.startswith("pmid")}
        original = set(g["relevant_chunk_ids"])
        llm_relevant = {cid for cid, grade in judged.items() if grade >= 1}
        tp += len(original & llm_relevant)
        fn += len({cid for cid in original if cid in judged} - llm_relevant)
        fp += len(llm_relevant - original)
    return {
        "original_labels_judged_relevant": round(tp / (tp + fn), 3) if tp + fn else None,
        "judge_relevant_curated_not_in_original": fp,
        "note": "recall of the original 20-query labels among judged curated passages; extra positives are "
        "passages the original single-label set did not mark",
    }


def run(profile_name: str | None = None, dry_run: bool = False) -> None:
    profile = eval_profile(profile_name)
    budget = float(os.environ.get("CLINIQ_BUDGET_USD", profile["budget_usd"]))
    chunks = {c["chunk_id"]: c for c in load_chunks(EXPANDED_CHUNKS_PATH)}
    queries = {q["qid"]: q for q in load_jsonl(EXPANDED_QUERIES_PATH)}
    pools, methods = build_pools()

    spec = model_spec(profile["relevance_judge"])
    n_pairs = sum(len(v) for v in pools.values())
    in_tokens = sum(
        estimate_tokens(SYSTEM + _prompt(queries[qid]["query"], [chunks[c] for c in ids])) + 60 * len(ids)
        for qid, ids in pools.items()
    )
    n_calls = sum(-(-len(ids) // BATCH_SIZE) for ids in pools.values())
    out_tokens = n_calls * min(spec.expected_output_tokens or (2500 if spec.reasoning else 400), spec.max_tokens)
    est = cost_usd(spec, in_tokens, out_tokens)
    print(
        f"Eval profile {profile['name']}: {len(pools)} queries, {n_pairs} pooled (query, passage) pairs from "
        f"{len(methods)} methods; ~{n_calls} judge calls to {spec.name}, ~{(in_tokens + out_tokens) / 1000:.0f}K "
        "tokens; estimated cost "
        + (f"${est:.2f}" if est is not None else "unknown")
        + f" at list prices (budget ${budget:.2f})"
    )
    if spec.tokens_per_day:
        days = (in_tokens + out_tokens) / spec.tokens_per_day
        print(f"Daily token quota (free tier): ~{days:.1f} day(s) of {spec.name}'s quota, before any generation use.")
    if dry_run:
        return
    guard, ledger = BudgetGuard.for_profile(profile["name"], budget), UsageLedger()
    print(f"Already spent on profile {profile['name']!r}: ${guard.spent_usd:.4f} of ${budget:.2f}")
    judge = provider_for_model(spec.name, budget=guard, ledger=ledger)

    stop = Stop()
    done = 0

    def one(qid: str) -> list[dict] | None:
        nonlocal done
        if stop:
            return None
        try:
            grades = label_query(judge, queries[qid]["query"], [chunks[c] for c in pools[qid]])
        except StopRun as e:
            stop.set(e)
            return None
        done += 1
        if done % 10 == 0:
            print(f"    {done}/{len(pools)} queries labeled", flush=True)
        return [{"qid": qid, "chunk_id": cid, "grade": g} for cid, g in grades.items()]

    with ThreadPoolExecutor(max_workers=int(profile.get("concurrency", 4))) as pool:
        per_query = list(pool.map(one, sorted(pools)))
    if stop.error:
        finished = sum(rows is not None for rows in per_query)
        print(
            f"\nINCOMPLETE: {finished}/{len(pools)} queries labeled before a limit ({stop.error}).\n"
            "No label files written. Re-run after the limit resets; finished batches replay from the cache."
        )
        return
    qrels = [row for rows in per_query if rows is not None for row in rows]

    with open(EXPANDED_QRELS_PATH, "w") as f:
        for row in qrels:
            f.write(json.dumps(row) + "\n")
    graded = [r for r in qrels if r["grade"] is not None]
    meta = {
        "judge": judge.model_id,
        "prompt_version": PROMPT_VERSION,
        "pool_methods": methods,
        "pool_depth": POOL_DEPTH,
        "n_queries": len(pools),
        "n_pairs": len(qrels),
        "n_unjudged": len(qrels) - len(graded),
        "grade_counts": {str(g): sum(1 for r in graded if r["grade"] == g) for g in (0, 1, 2)},
        "agreement_with_original_labels": original_label_agreement(qrels),
        "human_validated": False,
        "labeled_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "fresh_spend_usd": round(guard.spent_usd, 4),
        "fallbacks": getattr(judge, "fallbacks", []),
        "self_hosted_models": ollama.provenance_for([judge]),
    }
    EXPANDED_QRELS_PATH.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.profile, args.dry_run)


if __name__ == "__main__":
    main()
