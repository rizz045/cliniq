"""Retrieval quality on two benchmarks.

A. Curated (CI-gated): the 20-query golden set (evals/golden_retrieval_set.jsonl)
   over the 30 curated passages, with the original binary labels. Small enough
   that ranking barely matters; kept for continuity and the CI floor.

B. Expanded: 60 queries (evals/retrieval_queries_expanded.jsonl; the 20
   originals plus 40 covering every risk-factor topic) over ~1,160 passages
   (curated + PubMed abstracts, see cliniq.rag.pubmed). Relevance labels are
   graded 0/1/2 by an LLM judge over a pool of every method's top 10
   (evals/label_relevance.py) and are NOT human-validated. Pooling means a
   relevant passage that no method ranked in its top 10 is unjudged and
   counted as irrelevant, which can understate recall for all methods alike.

Methods: BM25, TF-IDF, dense (bge-small general-domain; MedCPT biomedical,
encoding title + text or text only), and hybrid reciprocal rank fusion
(BM25 + text-only MedCPT; the variant was chosen on benchmark A, which shares
20 of its queries with benchmark B). Dense methods need the ``ml`` extra;
without it they are skipped and reported as such.

Metrics: MRR, recall@k, precision@k, nDCG@10 (graded on B), each with a 95%
bootstrap CI over queries, plus a paired bootstrap test of each method
against BM25.

Usage:
    python -m evals.run_retrieval_eval
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cliniq.config import CORPUS_DIR, REPORTS_DIR
from cliniq.rag.retriever import HybridRetriever, Retriever
from evals.stats import bootstrap_ci, paired_bootstrap_diff

log = logging.getLogger(__name__)

EVALS_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVALS_DIR / "golden_retrieval_set.jsonl"
EXPANDED_QUERIES_PATH = EVALS_DIR / "retrieval_queries_expanded.jsonl"
EXPANDED_QRELS_PATH = EVALS_DIR / "retrieval_qrels_expanded.jsonl"
EXPANDED_CHUNKS_PATH = CORPUS_DIR / "chunks_expanded.jsonl"

SearchFn = Callable[[str, int], list[dict]]


def load_golden_set(path: Path = GOLDEN_PATH) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(retriever: Retriever, golden: list[dict], method: str, ks: tuple[int, ...] = (3, 5)) -> dict:
    """Binary-label metrics on the curated golden set (used by the CI floor)."""
    per_query = _per_query(
        lambda q, k: retriever.search(q, k=k, method=method),
        [(item["query"], {cid: 1 for cid in item["relevant_chunk_ids"]}) for item in golden],
        n_rank=len(retriever.chunks),
        ks=ks,
    )
    return {"method": method, **{m: round(sum(v) / len(v), 3) for m, v in per_query.items()}}


def _ndcg(ranked_ids: list[str], grades: dict[str, int], k: int = 10) -> float:
    dcg = sum((2 ** grades.get(cid, 0) - 1) / math.log2(i + 2) for i, cid in enumerate(ranked_ids[:k]))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def _per_query(
    search: SearchFn, items: list[tuple[str, dict[str, int]]], n_rank: int, ks: tuple[int, ...] = (3, 5, 10)
) -> dict[str, list[float]]:
    """Per-query metric values. ``items`` are (query, {chunk_id: grade});
    grade >= 1 counts as relevant for the binary metrics."""
    out: dict[str, list[float]] = {"mrr": [], "ndcg@10": []}
    for k in ks:
        out[f"recall@{k}"], out[f"precision@{k}"] = [], []
    for query, grades in items:
        relevant = {cid for cid, g in grades.items() if g >= 1}
        ranked = [h["chunk_id"] for h in search(query, n_rank)]
        first = next((i + 1 for i, cid in enumerate(ranked) if cid in relevant), None)
        out["mrr"].append(1 / first if first else 0.0)
        out["ndcg@10"].append(_ndcg(ranked, grades))
        for k in ks:
            hits = len(set(ranked[:k]) & relevant)
            out[f"recall@{k}"].append(hits / len(relevant) if relevant else 0.0)
            out[f"precision@{k}"].append(hits / k)
    return out


def _summarize(per_query: dict[str, dict[str, list[float]]], baseline: str = "bm25") -> dict[str, Any]:
    methods = {}
    for name, metrics in per_query.items():
        methods[name] = {
            m: {"mean": round(sum(v) / len(v), 3), "ci95": bootstrap_ci(v)} for m, v in metrics.items() if v
        }
    comparisons = {
        name: {
            metric: paired_bootstrap_diff(per_query[name][metric], per_query[baseline][metric])
            for metric in ("mrr", "ndcg@10")
        }
        for name in per_query
        if name != baseline and baseline in per_query
    }
    return {"methods": methods, f"vs_{baseline}": comparisons}


def build_searchers(chunks_path: Path, dense: bool = True) -> tuple[dict[str, SearchFn], list[str], int]:
    """Named search functions for every method available in this environment."""
    lexical = Retriever(chunks_path)
    searchers: dict[str, SearchFn] = {
        "bm25": lambda q, k: lexical.search(q, k=k, method="bm25"),
        "tfidf": lambda q, k: lexical.search(q, k=k, method="tfidf"),
    }
    skipped: list[str] = []
    if dense:
        try:
            from cliniq.rag.retriever import DenseRetriever

            bge = DenseRetriever(chunks_path, preset="bge-small")
            medcpt = DenseRetriever(chunks_path, preset="medcpt")
            medcpt_text = DenseRetriever(chunks_path, preset="medcpt-notitle")
            hybrid = HybridRetriever({"bm25": lexical, "medcpt": medcpt_text})
            searchers["dense_bge_small"] = lambda q, k: bge.search(q, k=k)
            searchers["dense_medcpt_title"] = lambda q, k: medcpt.search(q, k=k)
            searchers["dense_medcpt_text"] = lambda q, k: medcpt_text.search(q, k=k)
            searchers["hybrid_bm25_medcpt"] = lambda q, k: hybrid.search(q, k=k)
        except (ImportError, OSError) as e:
            skipped = ["dense_bge_small", "dense_medcpt_title", "dense_medcpt_text", "hybrid_bm25_medcpt"]
            log.warning("Dense retrievers unavailable (%s); install the ml extra to benchmark them.", type(e).__name__)
    return searchers, skipped, len(lexical.chunks)


def run_curated(dense: bool = True) -> dict[str, Any]:
    golden = load_golden_set()
    searchers, skipped, n_chunks = build_searchers(CORPUS_DIR / "chunks.jsonl", dense=dense)
    items = [(g["query"], {cid: 1 for cid in g["relevant_chunk_ids"]}) for g in golden]
    per_query = {name: _per_query(fn, items, n_rank=n_chunks) for name, fn in searchers.items()}
    return {**_summarize(per_query), "_meta": {"n_queries": len(golden), "n_chunks": n_chunks, "skipped": skipped}}


def run_expanded(dense: bool = True) -> dict[str, Any] | None:
    if not (EXPANDED_CHUNKS_PATH.exists() and EXPANDED_QRELS_PATH.exists()):
        log.warning(
            "Expanded benchmark skipped: needs %s (make corpus-expanded) and %s (make label-relevance).",
            EXPANDED_CHUNKS_PATH.name,
            EXPANDED_QRELS_PATH.name,
        )
        return None
    queries = {q["qid"]: q for q in load_jsonl(EXPANDED_QUERIES_PATH)}
    grades: dict[str, dict[str, int]] = {}
    for row in load_jsonl(EXPANDED_QRELS_PATH):
        if row.get("grade") is not None:
            grades.setdefault(row["qid"], {})[row["chunk_id"]] = int(row["grade"])
    items = [(queries[qid]["query"], g) for qid, g in grades.items() if any(v >= 1 for v in g.values())]
    searchers, skipped, n_chunks = build_searchers(EXPANDED_CHUNKS_PATH, dense=dense)
    per_query = {name: _per_query(fn, items, n_rank=100) for name, fn in searchers.items()}
    meta_path = EXPANDED_QRELS_PATH.with_suffix(".meta.json")
    return {
        **_summarize(per_query),
        "_meta": {
            "n_queries": len(items),
            "n_queries_without_relevant": len(grades) - len(items),
            "n_chunks": n_chunks,
            "n_judged": sum(len(g) for g in grades.values()),
            "mean_relevant_per_query": round(
                sum(sum(v >= 1 for v in g.values()) for g in grades.values()) / len(grades), 1
            ),
            "labels": json.loads(meta_path.read_text()) if meta_path.exists() else None,
            "skipped": skipped,
        },
    }


def run(dense: bool = True) -> dict[str, Any]:
    results = {"curated": run_curated(dense), "expanded": run_expanded(dense)}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "retrieval_eval.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = run()
    for bench in ("curated", "expanded"):
        if out[bench]:
            print(f"\n{bench} ({out[bench]['_meta']['n_queries']} queries, {out[bench]['_meta']['n_chunks']} chunks)")
            for name, m in out[bench]["methods"].items():
                print(
                    f"  {name:20s} MRR {m['mrr']['mean']:.3f}  nDCG@10 {m['ndcg@10']['mean']:.3f}  R@5 {m['recall@5']['mean']:.3f}"
                )
