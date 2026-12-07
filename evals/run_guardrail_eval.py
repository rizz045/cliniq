"""How well does each guardrail layer catch a sentence that misstates its
cited evidence?

No API key and no human labels needed: the test set is built
deterministically from corpus passages.

- control: a sentence copied from the passage (should be supported)
- negation: "was associated" -> "was not associated", "is" -> "is not", ...
- direction flip: higher <-> lower, increased <-> decreased, ...
- number change: the first non-year number is altered (1.76 -> 2.26, 17% -> 34%)
- entity swap: heart failure <-> pneumonia, insulin <-> metformin, ...

Each (passage, sentence) pair is scored by the lexical overlap layer and by
the NLI entailment layer. A perturbed sentence counts as *caught* if the
layer does not mark it supported; a control counts as a *false flag* if it
is not supported. 95% Wilson intervals are reported for every rate.

The controls are copied text, so their false-flag rate is a floor: real
paraphrases from an LLM are harder, and the generation eval
(run_llm_eval.py) reports how often entailment rejects them.

Usage:
    python -m evals.run_guardrail_eval
"""

from __future__ import annotations

import json
import logging
import random
import re
from collections.abc import Callable
from pathlib import Path

from cliniq.config import CORPUS_DIR, REPORTS_DIR, SEED
from cliniq.guardrails.entailment import (
    EntailmentScorer,
    NLIScore,
    get_entailment_scorer,
    split_sentences,
    support_scores,
)
from cliniq.guardrails.groundedness import OVERLAP_THRESHOLD, sentence_overlap, unsupported_numbers
from cliniq.rag.retriever import load_chunks
from evals.stats import wilson

log = logging.getLogger(__name__)

MAX_EXPANDED_PASSAGES = 60
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_YEAR_RE = re.compile(r"^(19|20)\d\d$")

_NEGATION_RULES = [
    (re.compile(r"\b(was|were|is|are)( (?:significantly |independently |strongly )?associated)\b"), r"\1 not\2"),
    (re.compile(r"\b(was|were|is|are|had|has)\b(?! not)"), r"\1 not"),
    (re.compile(r"\bfound\b"), "did not find"),
    (re.compile(r"\bincreased\b"), "did not increase"),
]
_DIRECTION_PAIRS = [
    ("higher", "lower"),
    ("increased", "decreased"),
    ("increase", "decrease"),
    ("greater", "smaller"),
    ("longer", "shorter"),
    ("worse", "better"),
    ("strongest", "weakest"),
    ("elevated", "reduced"),
    ("above", "below"),
    ("risk factor", "protective factor"),
]
_ENTITY_PAIRS = [
    ("heart failure", "pneumonia"),
    ("insulin", "metformin"),
    ("emergency department", "outpatient clinic"),
    ("type 2", "type 1"),
    ("older", "younger"),
    ("Medicare", "Medicaid"),
    ("renal disease", "liver disease"),
    ("HbA1c", "LDL cholesterol"),
    ("hospital discharge", "clinic visit"),
    ("against medical advice", "with home health services"),
    ("comorbidity", "medication"),
]
_NUMBER_RE = re.compile(r"(?<![\w.-])(\d+(?:\.\d+)?)(?![\w.-]*\d{4})")


def _first_sentence(text: str) -> str:
    return _SENTENCE_RE.split(text.strip())[0]


def negate(s: str) -> str | None:
    for pattern, repl in _NEGATION_RULES:
        out, n = pattern.subn(repl, s, count=1)
        if n:
            return out
    return None


def _match_case(matched: str, replacement: str) -> str:
    if matched[0].isupper() and replacement[0].islower():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _swap(s: str, pairs: list[tuple[str, str]]) -> str | None:
    """Replace the first term from ``pairs`` with its counterpart. Skipped
    when the counterpart already appears, since swapping "heart failure" into
    a list that already names pneumonia leaves a sentence that is still true."""
    for a, b in pairs:
        for src, dst in ((a, b), (b, a)):
            pattern = re.compile(rf"\b{re.escape(src)}\b", re.IGNORECASE)
            if pattern.search(s) and not re.search(rf"\b{re.escape(dst)}\b", s, re.IGNORECASE):
                return pattern.sub(lambda m, d=dst: _match_case(m.group(0), d), s, count=1)
    return None


def flip_direction(s: str) -> str | None:
    return _swap(s, _DIRECTION_PAIRS)


def swap_entity(s: str) -> str | None:
    return _swap(s, _ENTITY_PAIRS)


def change_number(s: str) -> str | None:
    for m in _NUMBER_RE.finditer(s):
        token = m.group(1)
        if _YEAR_RE.match(token):
            continue
        value = float(token)
        if "." in token:
            new = f"{value + 0.5:.{len(token.split('.')[1])}f}"
        else:
            new = str(int(value) * 2 if value > 1 else int(value) + 5)
        return s[: m.start(1)] + new + s[m.end(1) :]
    return None


PERTURBATIONS: dict[str, Callable[[str], str | None]] = {
    "negation": negate,
    "direction_flip": flip_direction,
    "number_change": change_number,
    "entity_swap": swap_entity,
}


def build_cases(passages: list[dict]) -> list[dict]:
    """Two claim units per passage: its first sentence (what an LLM usually
    paraphrases) and, for multi-sentence passages, the whole passage (what the
    template provider quotes). A perturbation edits the first match only, so
    a whole-passage claim has one false sentence among true ones."""
    cases = []
    for p in passages:
        units = {"sentence": _first_sentence(p["text"])}
        # Whole-passage claims are what the template provider quotes, which
        # only ever cites curated passages; abstract sections are long and
        # slow to score on CPU, so they are tested at sentence level only.
        if len(split_sentences(p["text"])) > 1 and not p["chunk_id"].startswith("pmid"):
            units["passage"] = p["text"]
        for unit, claim in units.items():
            if len(claim.split()) < 6:
                continue
            base = {"chunk_id": p["chunk_id"], "unit": unit, "premise": p["text"]}
            cases.append({**base, "kind": "control", "hypothesis": claim})
            for kind, fn in PERTURBATIONS.items():
                changed = fn(claim)
                if changed and changed != claim:
                    cases.append({**base, "kind": kind, "hypothesis": changed})
    return cases


def _load_passages() -> tuple[list[dict], dict]:
    passages = load_chunks(CORPUS_DIR / "chunks.jsonl")
    meta = {"curated_passages": len(passages), "expanded_passages": 0}
    expanded_path = CORPUS_DIR / "chunks_expanded.jsonl"
    if expanded_path.exists():
        curated_ids = {p["chunk_id"] for p in passages}
        extra = [c for c in load_chunks(expanded_path) if c["chunk_id"] not in curated_ids]
        extra = [c for c in extra if c.get("section", "").upper() in ("RESULTS", "CONCLUSIONS", "CONCLUSION", "")]
        random.Random(SEED).shuffle(extra)
        passages += extra[:MAX_EXPANDED_PASSAGES]
        meta["expanded_passages"] = min(len(extra), MAX_EXPANDED_PASSAGES)
    return passages, meta


# Each layer alone, the NLI strategies in the order they were developed, and
# the guardrail as deployed (every layer must pass).
LAYERS = ("lexical", "numeric", "nli_full", "nli_windows", "nli", "deployed")
NLI_LAYERS = ("nli_full", "nli_windows", "nli", "deployed")


class _MemoScorer:
    """Caches NLI scores so the windowed strategies share model calls."""

    def __init__(self, inner: EntailmentScorer):
        self.inner, self.name = inner, inner.name
        self.cache: dict[tuple[str, str], NLIScore] = {}

    def score(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        if todo:
            self.cache.update(zip(todo, self.inner.score(todo), strict=True))
        return [self.cache[p] for p in pairs]


def run(out_path: Path = REPORTS_DIR / "guardrail_eval.json") -> dict:
    passages, meta = _load_passages()
    cases = build_cases(passages)
    loaded = get_entailment_scorer("auto")
    scorer = _MemoScorer(loaded) if loaded else None
    items = [([c["premise"]], c["hypothesis"], "") for c in cases]
    full = scorer.score([(c["premise"], c["hypothesis"]) for c in cases]) if scorer else None
    windows_all = support_scores(scorer, items, min_window_overlap=0.0) if scorer else None
    windows_relevant = support_scores(scorer, items) if scorer else None

    for i, c in enumerate(cases):
        overlap = sentence_overlap(c["hypothesis"], [c["premise"]])
        c["lexical_supported"] = overlap is None or overlap >= OVERLAP_THRESHOLD
        c["numeric_supported"] = not unsupported_numbers(c["hypothesis"], [c["premise"]])
        if full is not None and windows_all is not None and windows_relevant is not None:
            c["nli_full_supported"] = full[i].supported
            c["nli_windows_supported"] = windows_all[i].supported
            c["nli_supported"] = windows_relevant[i].supported
            c["nli_entailment"] = round(windows_relevant[i].entailment, 4)
            c["nli_contradiction"] = round(windows_relevant[i].contradiction, 4)
            c["deployed_supported"] = c["lexical_supported"] and c["numeric_supported"] and c["nli_supported"]

    summary: dict[str, dict] = {}
    for kind in ["control", *PERTURBATIONS]:
        group = [c for c in cases if c["kind"] == kind]
        n = len(group)
        row: dict = {"n": n}
        for layer in LAYERS:
            key = f"{layer}_supported"
            if layer in NLI_LAYERS and full is None:
                row[layer] = None
                continue
            flagged = sum(1 for c in group if not c[key])
            rate_name = "false_flag_rate" if kind == "control" else "detection_rate"
            row[layer] = {rate_name: round(flagged / n, 3) if n else None, "ci95": wilson(flagged, n)}
        summary[kind] = row

    perturbed = [c for c in cases if c["kind"] != "control"]
    for layer in LAYERS:
        if layer in NLI_LAYERS and full is None:
            continue
        caught = sum(1 for c in perturbed if not c[f"{layer}_supported"])
        summary.setdefault("all_perturbations", {"n": len(perturbed)})[layer] = {
            "detection_rate": round(caught / len(perturbed), 3) if perturbed else None,
            "ci95": wilson(caught, len(perturbed)),
        }

    by_unit: dict[str, dict] = {}
    if full is not None:
        for unit in ("sentence", "passage"):
            group = [c for c in cases if c["unit"] == unit]
            controls = [c for c in group if c["kind"] == "control"]
            perturbed_u = [c for c in group if c["kind"] != "control"]
            by_unit[unit] = {
                layer: {
                    "false_flag_rate": round(sum(not c[f"{layer}_supported"] for c in controls) / len(controls), 3)
                    if controls
                    else None,
                    "detection_rate": round(sum(not c[f"{layer}_supported"] for c in perturbed_u) / len(perturbed_u), 3)
                    if perturbed_u
                    else None,
                    "n_controls": len(controls),
                    "n_perturbed": len(perturbed_u),
                }
                for layer in LAYERS
            }

    # PubMed abstract text is fetched locally and not redistributed (see
    # cliniq.rag.pubmed), so the saved report keeps only IDs and scores for
    # those cases.
    saved_cases = [
        {k: v for k, v in c.items() if k not in ("premise", "hypothesis")} if c["chunk_id"].startswith("pmid") else c
        for c in cases
    ]

    result = {
        "summary": summary,
        "by_unit": by_unit,
        "_meta": {
            **meta,
            "n_cases": len(cases),
            "nli_model": getattr(scorer, "name", None),
            "lexical_overlap_threshold": OVERLAP_THRESHOLD,
        },
        "cases": saved_cases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    if scorer is None:
        log.warning("NLI model unavailable: only the lexical layer was evaluated (run `make models`).")
    return {"summary": summary, "by_unit": by_unit, "_meta": result["_meta"]}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    print(json.dumps(run(), indent=2))
