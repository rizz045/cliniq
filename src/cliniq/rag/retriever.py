"""Lexical retrieval over the ClinIQ evidence corpus.

Two methods share one interface: BM25 (rank_bm25, the default) and TF-IDF
cosine similarity (scikit-learn, kept as a baseline). Both are benchmarked in
evals/run_retrieval_eval.py.

``DenseRetriever`` (MedCPT or bge-small, ``ml`` extra) and ``HybridRetriever``
(reciprocal rank fusion) implement the same ``.chunks`` / ``.search()``
interface; all are benchmarked in evals/run_retrieval_eval.py.

Usage (sanity-check a few queries):
    python -m cliniq.rag.retriever
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from cliniq.config import CACHE_DIR, CORPUS_DIR

CHUNKS_PATH = CORPUS_DIR / "chunks.jsonl"

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Chunks are single sentences (~20-40 tokens), so without stopword filtering
# a couple of incidental "is"/"to" hits can outrank a chunk that contains the
# query's actual content word once.
_STOPWORDS = frozenset(
    """
a an the is are was were be been being to of in on for with as by at from
and or but if then than so that this these those it its it's they their
there here what which who whom how why when where not no nor do does did
can could will would shall should may might must about into over under
again further once more most other some such only own same
""".split()  # noqa: SIM905 (readable as a block)
)


def _destem(token: str) -> str:
    """Strip a trailing plural 's' (readmissions -> readmission).

    Deliberately crude: it does not handle '-ies' plurals, and on the current
    golden set it costs a little MRR (see ARCHITECTURE.md).
    """
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_destem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def load_chunks(chunks_path: Path = CHUNKS_PATH) -> list[dict]:
    with open(chunks_path) as f:
        return [json.loads(line) for line in f]


def _rank(chunks: list[dict], scores: np.ndarray, k: int) -> list[dict]:
    order = scores.argsort()[::-1][:k]
    return [{**chunks[i], "score": float(scores[i]), "rank": r + 1} for r, i in enumerate(order)]


class Retriever:
    def __init__(self, chunks_path: Path = CHUNKS_PATH):
        self.chunks = load_chunks(chunks_path)
        self._bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self._tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        self._tfidf_matrix = self._tfidf.fit_transform([c["text"] for c in self.chunks])

    def search(self, query: str, k: int = 5, method: str = "bm25") -> list[dict]:
        if method == "bm25":
            scores = np.asarray(self._bm25.get_scores(tokenize(query)))
        elif method == "tfidf":
            scores = cosine_similarity(self._tfidf.transform([query]), self._tfidf_matrix)[0]
        else:
            raise ValueError(f"Unknown retrieval method: {method!r}")
        return _rank(self.chunks, scores, k)


# Dense encoders, by preset name. MedCPT (NCBI) is a biomedical dual encoder
# trained on PubMed search logs, with separate query and article towers;
# bge-small is a strong general-domain encoder, included to measure what the
# biomedical training buys on this corpus.
DENSE_PRESETS: dict[str, dict[str, Any]] = {
    "medcpt": {
        "query_model": "ncbi/MedCPT-Query-Encoder",
        "doc_model": "ncbi/MedCPT-Article-Encoder",
        "query_max_length": 64,
        "normalize": False,  # MedCPT is trained for inner-product search
        "query_prefix": "",
        "doc_includes_title": True,
    },
    # Ablation: passage text only. Sibling passages (the sections of one
    # abstract, or the curated passages of one source) share a title, which
    # makes their title+text embeddings similar and blurs ranking between
    # them. On the 20-query curated set (used as the dev set), text-only
    # MedCPT scored MRR 0.779 vs 0.619 with titles; it is the dense half of
    # the hybrid retriever.
    "medcpt-notitle": {
        "query_model": "ncbi/MedCPT-Query-Encoder",
        "doc_model": "ncbi/MedCPT-Article-Encoder",
        "query_max_length": 64,
        "normalize": False,
        "query_prefix": "",
        "doc_includes_title": False,
    },
    "bge-small": {
        "query_model": "BAAI/bge-small-en-v1.5",
        "doc_model": "BAAI/bge-small-en-v1.5",
        "query_max_length": 128,
        "normalize": True,
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_includes_title": False,
    },
}


def _corpus_fingerprint(chunks: list[dict], cfg: dict[str, Any]) -> str:
    """Cache key for document embeddings: the encoder settings plus every
    chunk's ID and text, so any change to either invalidates the cache."""
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    for c in chunks:
        h.update(c["chunk_id"].encode())
        h.update(c["text"].encode())
    return h.hexdigest()[:16]


class DenseRetriever:
    """Dense retrieval with a local transformer encoder (``ml`` extra).

    Document embeddings are computed once per (model, corpus) and cached to
    .cache/embeddings/, so only the query is encoded at search time. Same
    ``.chunks`` / ``.search()`` interface as ``Retriever``.
    """

    def __init__(self, chunks_path: Path = CHUNKS_PATH, preset: str = "medcpt", batch_size: int = 32):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if preset not in DENSE_PRESETS:
            raise ValueError(f"Unknown dense preset {preset!r}: {sorted(DENSE_PRESETS)}")
        self.preset, self.cfg = preset, DENSE_PRESETS[preset]
        self.chunks = load_chunks(chunks_path)
        self._torch = torch
        self._q_tok = AutoTokenizer.from_pretrained(self.cfg["query_model"])
        self._q_model = AutoModel.from_pretrained(self.cfg["query_model"]).eval()

        cache = CACHE_DIR / "embeddings" / f"{preset}-{_corpus_fingerprint(self.chunks, self.cfg)}.npy"
        if cache.exists():
            self._doc_emb = np.load(cache)
        else:
            d_tok = AutoTokenizer.from_pretrained(self.cfg["doc_model"])
            d_model = AutoModel.from_pretrained(self.cfg["doc_model"]).eval()
            self._doc_emb = self._encode_docs(d_tok, d_model, batch_size)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self._doc_emb)

    def _pool(self, model: Any, inputs: Any) -> np.ndarray:
        with self._torch.no_grad():
            emb = model(**inputs).last_hidden_state[:, 0, :]
            if self.cfg["normalize"]:
                emb = self._torch.nn.functional.normalize(emb, dim=-1)
        return emb.numpy()

    def _encode_docs(self, tok: Any, model: Any, batch_size: int) -> np.ndarray:
        out = []
        for i in range(0, len(self.chunks), batch_size):
            batch = self.chunks[i : i + batch_size]
            if self.cfg["doc_includes_title"]:
                inputs = tok(
                    [c.get("title", "") for c in batch],
                    [c["text"] for c in batch],
                    truncation=True,
                    padding=True,
                    max_length=512,
                    return_tensors="pt",
                )
            else:
                inputs = tok(
                    [c["text"] for c in batch], truncation=True, padding=True, max_length=512, return_tensors="pt"
                )
            out.append(self._pool(model, inputs))
        return np.vstack(out)

    def search(self, query: str, k: int = 5, method: str = "dense") -> list[dict]:
        inputs = self._q_tok(
            [self.cfg["query_prefix"] + query],
            truncation=True,
            padding=True,
            max_length=self.cfg["query_max_length"],
            return_tensors="pt",
        )
        scores = self._doc_emb @ self._pool(self._q_model, inputs)[0]
        return _rank(self.chunks, scores, k)


class HybridRetriever:
    """Reciprocal rank fusion (Cormack et al., 2009) of several retrievers.

    Each component ranks its top ``depth`` chunks; a chunk's fused score is
    the sum of 1 / (rrf_k + rank) over the components that returned it. RRF
    needs no score normalisation, which matters when fusing BM25 scores
    (unbounded) with cosine or inner-product scores.
    """

    def __init__(self, components: dict[str, Any], rrf_k: int = 60, depth: int = 100):
        self.components = components
        self.chunks = next(iter(components.values())).chunks
        self.rrf_k, self.depth = rrf_k, depth

    def search(self, query: str, k: int = 5, method: str = "hybrid") -> list[dict]:
        fused: dict[str, float] = {}
        by_id: dict[str, dict] = {}
        for name, retriever in self.components.items():
            m = name if name in ("bm25", "tfidf") else "dense"
            for hit in retriever.search(query, k=min(self.depth, len(self.chunks)), method=m):
                fused[hit["chunk_id"]] = fused.get(hit["chunk_id"], 0.0) + 1.0 / (self.rrf_k + hit["rank"])
                by_id[hit["chunk_id"]] = hit
        order = sorted(fused, key=lambda cid: (-fused[cid], cid))[:k]
        return [{**by_id[cid], "score": fused[cid], "rank": r + 1} for r, cid in enumerate(order)]


if __name__ == "__main__":
    retriever = Retriever()
    for q in (
        "does missing a follow-up appointment increase readmission risk",
        "is insulin use linked to hospital readmission",
        "why do hospitals get penalized for readmissions",
    ):
        print(f"\nQuery: {q}")
        for hit in retriever.search(q, k=3):
            print(f"  [{hit['score']:.2f}] {hit['title']} -- {hit['text'][:90]}...")
