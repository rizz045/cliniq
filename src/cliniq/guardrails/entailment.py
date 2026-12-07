"""Entailment guardrail: does the cited passage actually support the sentence?

The lexical layer only measures word overlap, so "X was **not** associated
with Y" scores as well supported by "X was associated with Y". This layer
runs a natural-language-inference (NLI) cross-encoder on every
(cited passage, sentence) pair:

  premise    = driver fact for this patient + the cited passage
  hypothesis = the generated sentence

The driver fact (e.g. "The patient had 2 inpatient admissions in the year
before this admission.") is included because sentences are allowed to tie
the evidence to the patient's own value; that link is given, not invented.

A sentence is *supported* if, for at least one of its citations,
P(entailment) >= ENTAILMENT_THRESHOLD and P(contradiction) <
CONTRADICTION_THRESHOLD, scored against the best premise window (the whole
passage or one of its sentences; see ``premise_windows``). Like the lexical layer, this is a local model, not a
second call to the generating LLM.

Model: cross-encoder/nli-deberta-v3-base (Apache-2.0, trained on SNLI and
MultiNLI), run on CPU. Requires the ``ml`` extra; download once with
``make models``.

CLINIQ_ENTAILMENT selects the mode:
  auto (default)  use the model if the ml extra is installed and the model is
                  already downloaded; otherwise skip (reported as skipped)
  on              require the model (downloads it if missing)
  off             never run it
"""

from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from cliniq.rag.retriever import tokenize

log = logging.getLogger(__name__)

NLI_MODEL = os.environ.get("CLINIQ_NLI_MODEL", "cross-encoder/nli-deberta-v3-base")
ENTAILMENT_THRESHOLD = 0.5
CONTRADICTION_THRESHOLD = 0.5
# A single-sentence premise window must share this share of a claim
# sentence's content tokens to be eligible (same as the lexical layer).
WINDOW_MIN_OVERLAP = 0.4


@dataclass(frozen=True)
class NLIScore:
    entailment: float
    contradiction: float
    neutral: float

    @property
    def supported(self) -> bool:
        return self.entailment >= ENTAILMENT_THRESHOLD and self.contradiction < CONTRADICTION_THRESHOLD


class EntailmentScorer(Protocol):
    name: str

    def score(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        """Score (premise, hypothesis) pairs."""
        ...


class CrossEncoderNLI:
    """Local NLI cross-encoder. Thread-safe; batched; CPU by default."""

    def __init__(self, model_name: str = NLI_MODEL, local_files_only: bool = True, batch_size: int = 16):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name = model_name
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=local_files_only)
        self.model.eval()
        labels = {int(i): str(lbl).lower() for i, lbl in self.model.config.id2label.items()}
        try:
            self._idx = {
                key: next(i for i, lbl in labels.items() if lbl.startswith(key))
                for key in ("entail", "contra", "neutral")
            }
        except StopIteration as e:
            raise ValueError(f"{model_name} is not a 3-way NLI model (labels: {labels})") from e
        self._lock = threading.Lock()

    def score(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        import torch

        # Batch pairs of similar length together so a batch is not padded to
        # one long outlier; results are returned in the input order.
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        results: list[NLIScore | None] = [None] * len(pairs)
        with self._lock, torch.no_grad():
            for start in range(0, len(order), self.batch_size):
                idx = order[start : start + self.batch_size]
                enc = self.tokenizer(
                    [pairs[i][0] for i in idx],
                    [pairs[i][1] for i in idx],
                    padding=True,
                    truncation="longest_first",
                    max_length=512,
                    return_tensors="pt",
                )
                probs = self.model(**enc).logits.softmax(dim=-1).tolist()
                for i, row in zip(idx, probs, strict=True):
                    results[i] = NLIScore(
                        entailment=row[self._idx["entail"]],
                        contradiction=row[self._idx["contra"]],
                        neutral=row[self._idx["neutral"]],
                    )
        return [r for r in results if r is not None]


_SENTENCE_RE = re.compile(r"(?<=[.!?;])[\"'\u201d)]?\s+(?=[\"'\u201c]?[A-Z(])")
_QUOTES = "\"'\u201c\u201d "


def split_sentences(text: str) -> list[str]:
    return [s.strip(_QUOTES) for s in _SENTENCE_RE.split(text.strip()) if s.strip(_QUOTES)]


def premise_windows(passage: str, prefix: str = "") -> list[str]:
    """Candidate premises for one cited passage: the whole passage plus each
    of its sentences, all prefixed with the patient fact.

    NLI models often return *neutral* for a hypothesis copied verbatim from a
    multi-sentence premise when the other sentences hedge or change topic
    ("...the authors note these are retrospective associations, not proof of
    causation"). Scoring against each sentence as well removes those false
    flags (the SummaC approach, Laban et al. 2022).
    """
    sentences = split_sentences(passage)
    windows = [passage.strip(), *(sentences if len(sentences) > 1 else [])]
    return [f"{prefix} {w}".strip() for w in windows]


def _overlap(claim_tokens: set[str], text: str) -> float:
    return len(claim_tokens & set(tokenize(text))) / len(claim_tokens) if claim_tokens else 0.0


def support_scores(
    scorer: EntailmentScorer,
    items: list[tuple[list[str], str, str]],
    min_window_overlap: float = WINDOW_MIN_OVERLAP,
) -> list[NLIScore]:
    """Score each (cited passages, claim, patient fact) item.

    - The claim is split into sentences, and the item gets the score of its
      *weakest* sentence: every part of the claim needs support. (Without
      this, a two-sentence claim with one negated sentence passed whenever a
      window entailed the other sentence.)
    - Each claim sentence takes its best premise window: a whole cited
      passage, or a single sentence of it (SummaC-style).
    - A single-sentence window is eligible only if it shares at least
      ``min_window_overlap`` of the claim sentence's content tokens, the same
      rule the lexical layer applies. NLI sometimes judges a short,
      unrelated sentence to entail a claim; a window can only support a
      claim it is about. Whole passages are always eligible.
    """
    plan: list[list[list[str]]] = []
    unique: dict[tuple[str, str], int] = {}
    for passages, claim, prefix in items:
        per_sentence = []
        for hyp in split_sentences(claim) or [claim]:
            hyp_tokens = set(tokenize(hyp))
            candidates = [
                window
                for passage in passages
                for j, window in enumerate(premise_windows(passage, prefix))
                if j == 0 or _overlap(hyp_tokens, window) >= min_window_overlap
            ]
            for window in candidates:
                unique.setdefault((window, hyp), len(unique))
            per_sentence.append([f"{window}\x00{hyp}" for window in candidates])
        plan.append(per_sentence)
    keys = list(unique)
    scores = dict(zip((f"{p}\x00{h}" for p, h in keys), scorer.score(keys) if keys else [], strict=True))
    out = []
    for per_sentence in plan:
        if not per_sentence or not all(per_sentence):
            out.append(NLIScore(0.0, 0.0, 1.0))
            continue
        best = [max((scores[k] for k in keys_), key=lambda sc: sc.entailment) for keys_ in per_sentence]
        out.append(min(best, key=lambda sc: (sc.supported, sc.entailment)))
    return out


@lru_cache(maxsize=4)
def _load(model_name: str, local_files_only: bool) -> CrossEncoderNLI:
    return CrossEncoderNLI(model_name, local_files_only=local_files_only)


def get_entailment_scorer(mode: str | None = None) -> EntailmentScorer | None:
    """The configured scorer, or None when entailment checking is off or (in
    auto mode) unavailable."""
    mode = (mode or os.environ.get("CLINIQ_ENTAILMENT", "auto")).lower()
    if mode == "off":
        return None
    if mode == "on":
        return _load(NLI_MODEL, local_files_only=False)
    if mode != "auto":
        raise ValueError(f"CLINIQ_ENTAILMENT must be auto, on, or off (got {mode!r})")
    try:
        return _load(NLI_MODEL, local_files_only=True)
    except (ImportError, OSError, ValueError) as e:
        log.info("Entailment check unavailable (%s); run `make models` to enable it.", type(e).__name__)
        return None


def download_model(model_name: str = NLI_MODEL) -> None:
    CrossEncoderNLI(model_name, local_files_only=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_model()
    scorer = get_entailment_scorer("on")
    assert scorer is not None
    premise = "Longer length of stay was associated with higher readmission odds."
    for hyp in (premise, "Longer length of stay was not associated with higher readmission odds."):
        print(f"{scorer.score([(premise, hyp)])[0]}  <- {hyp}")
