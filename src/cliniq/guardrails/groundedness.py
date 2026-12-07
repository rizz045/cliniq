"""Lexical groundedness guardrail: the cheap, deterministic first layer.

Runs on every agent call and is deliberately not a second LLM call (which
can fail the same way the first one did):

1. Sentence-level claim overlap: each non-trivial sentence must share at
   least OVERLAP_THRESHOLD of its tokens with some source passage.
2. Drug-name leakage: a diabetes medication named in the narrative but absent
   from the retrieved context is flagged. Drugs that are one of the patient's
   own SHAP drivers are reported separately as a corpus-coverage gap, not a
   fabrication.

``check()`` scores a free-text narrative against all retrieved chunks.
``sentence_overlap()`` and ``drug_mentions()`` are the per-sentence building
blocks the structured-citation path uses (each sentence is scored against
the passages it cites, not the whole context).

Known limitations, each pinned by a strict xfail test: lexical overlap cannot
detect negated or direction-flipped claims, sentences under
SENTENCE_MIN_TOKENS content tokens are not scored, and the drug lexicon
covers only the medications present in the training data. The entailment
layer (guardrails/entailment.py) and the structured validator
(guardrails/structured.py) close these gaps.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from cliniq.rag.retriever import tokenize

# Medication columns that survive the variance filter in data_prep.py.
KNOWN_DRUGS = {
    "metformin",
    "repaglinide",
    "nateglinide",
    "glimepiride",
    "glipizide",
    "glyburide",
    "pioglitazone",
    "rosiglitazone",
    "insulin",
}

SENTENCE_MIN_TOKENS = 4
OVERLAP_THRESHOLD = 0.4
GROUNDED_RATIO_THRESHOLD = 0.8

# Lines that restate an already-computed value (a driver's feature=value, the
# fixed disclaimer) rather than make a clinical claim. Scoring them against
# the corpus would only measure that a label shares no vocabulary with any
# passage. These patterns match the rendered narrative format.
_BOILERPLATE_PATTERNS = [
    re.compile(r"^Contributing factor --.*:$"),
    re.compile(r"^Estimated 30-day readmission risk:.*$"),
    re.compile(r"^This summary is generated from retrieved sources only.*$"),
    re.compile(r"^No directly relevant passage was retrieved.*$"),
    re.compile(r"^Passages were retrieved for this factor, but the generated explanation.*$"),
]
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class GroundednessReport:
    grounded: bool
    grounded_ratio: float
    sentence_results: list[dict] = field(default_factory=list)
    fabricated_drug_mentions: list[str] = field(default_factory=list)
    unsupported_known_drivers: list[str] = field(default_factory=list)


def _is_boilerplate(sentence: str) -> bool:
    return any(p.match(sentence) for p in _BOILERPLATE_PATTERNS)


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def _overlap_ratio(sentence_tokens: set[str], chunk_tokens: set[str]) -> float:
    if not sentence_tokens:
        return 0.0
    return len(sentence_tokens & chunk_tokens) / len(sentence_tokens)


def sentence_overlap(sentence: str, sources: list[str]) -> float | None:
    """Best token-overlap ratio of ``sentence`` against any source text, or
    None when the sentence is too short to score."""
    s_tokens = set(tokenize(sentence))
    if len(s_tokens) < SENTENCE_MIN_TOKENS:
        return None
    return max((_overlap_ratio(s_tokens, set(tokenize(src))) for src in sources), default=0.0)


def drug_mentions(text: str, context_texts: list[str], known_entities: set[str]) -> tuple[list[str], list[str]]:
    """(fabricated, unsupported_known_drivers): known drugs named in ``text``
    but absent from every context passage, split by whether the drug is one of
    the patient's own drivers."""
    context_tokens: set[str] = set().union(*(set(tokenize(t)) for t in context_texts)) if context_texts else set()
    unsupported = (set(tokenize(text)) & KNOWN_DRUGS) - context_tokens
    return sorted(unsupported - known_entities), sorted(unsupported & known_entities)


_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    out = set()
    for raw in _NUMBER_RE.findall(text):
        n = raw.replace(",", "")
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.add(n)
    return out


def unsupported_numbers(sentence: str, sources: list[str]) -> list[str]:
    """Numbers stated in ``sentence`` that appear in none of ``sources``.

    The prompt requires every finding's numbers to be kept exactly as
    written, and NLI models are weak at noticing a changed number ("90-day"
    vs "180-day", "OR 1.76" vs "OR 2.26"), so this exact check backs them up.
    Digits inside tokens such as "HbA1c" or "T2DM" are ignored.
    """
    available = set().union(*(_numbers(s) for s in sources)) if sources else set()
    return sorted(_numbers(sentence) - available, key=lambda n: (len(n), n))


def check(narrative: str, retrieved_chunks: list[dict], known_entities: set[str] | None = None) -> GroundednessReport:
    chunk_texts = [c["text"] for c in retrieved_chunks]
    known_entities = known_entities or set()

    sentence_results = []
    for sentence in _split_sentences(narrative):
        if _is_boilerplate(sentence):
            continue
        best = sentence_overlap(sentence, chunk_texts)
        if best is None:
            continue
        sentence_results.append(
            {"sentence": sentence, "max_overlap": round(best, 2), "grounded": best >= OVERLAP_THRESHOLD}
        )

    checked = len(sentence_results)
    grounded_count = sum(1 for r in sentence_results if r["grounded"])
    grounded_ratio = grounded_count / checked if checked else 1.0
    fabricated, unsupported_known = drug_mentions(narrative, chunk_texts, known_entities)

    return GroundednessReport(
        grounded=grounded_ratio >= GROUNDED_RATIO_THRESHOLD and not fabricated,
        grounded_ratio=round(grounded_ratio, 2),
        sentence_results=sentence_results,
        fabricated_drug_mentions=fabricated,
        unsupported_known_drivers=unsupported_known,
    )
