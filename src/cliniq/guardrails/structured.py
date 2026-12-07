"""Structured-citation validation for generated narratives.

The LLM returns JSON instead of prose (schema: NARRATIVE_SCHEMA): a short
risk summary plus, for each driver that has evidence, sentences that each
cite retrieved passages by chunk ID. The system then renders citations
"(Author, Year)" from chunk metadata, so the model can never invent a
citation string. This module checks the parts the model does control:

- structure: the JSON matches the schema;
- coverage: every driver with evidence is addressed, and no driver without
  evidence is described (there is nothing to cite for it);
- citations: every sentence cites at least one passage, and every cited ID
  belongs to the passages retrieved for that driver;
- numeric consistency: every percentage in the risk summary equals the
  model's calibrated risk or the cohort base rate;
- treatment directives: no sentence tells the clinician to start, stop, or
  change a treatment, and none states a dose.

Per-sentence support (lexical overlap, NLI entailment) is scored separately
by the agent, against each sentence's own citations.

Before any check, each sentence's text is cleaned of citation markup that
models sometimes put inside it although citations are a separate field
(see ``clean_sentence_text``). Found by error analysis of the first real
LLM run: an inline chunk ID alone dropped supported sentences from ~1.0 to
~0.0 entailment, and leaked raw IDs into the rendered narrative.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

# Fixed lines the renderer writes under a factor that has no generated
# sentence. They must say which case it is: a factor the model skipped
# although passages were retrieved for it was once rendered with the first
# line, a false statement that a reviewer, and the LLM judge, took at face
# value.
NO_EVIDENCE_SENTENCE = "No directly relevant passage was retrieved for this factor."
UNADDRESSED_SENTENCE = "Passages were retrieved for this factor, but the generated explanation does not address it."
DISCLAIMER = (
    "This summary is generated from retrieved sources only; it is a "
    "decision-support aid, not a clinical diagnosis, and should be "
    "reviewed by a clinician before acting on it."
)

# Typographic hyphens and spaces some models emit (gpt-oss writes "30\u2011day"
# and "1.67\u20111.96" with non-breaking hyphens), normalised to ASCII so the
# lexical, numeric, and NLI checks compare like with like.
_PUNCT = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u2009": " ",
        "\u202f": " ",
    }
)


def clean_sentence_text(text: str, chunks: Iterable[dict]) -> str:
    """Strip citation markup from a generated sentence's text.

    Removes, for the given retrieved chunks: their IDs in brackets inside
    the text (``[id]``, ``(id)``, ``【id】``, or several separated by commas
    or semicolons) and their "(Authors, Year)" string, which the renderer
    appends from metadata anyway. Unknown IDs are left in place, so an
    invented ID still fails the checks. Typographic hyphens and spaces are
    normalised. Everything else, including parenthesised statistics such as
    "(OR 1.45, 95% CI 1.24-1.71)", is kept.
    """
    chunks = list(chunks)
    text = text.translate(_PUNCT)
    ids = sorted({re.escape(c["chunk_id"]) for c in chunks if c.get("chunk_id")}, key=len, reverse=True)
    if ids:
        one = "(?:" + "|".join(ids) + ")"
        text = re.sub(rf"\s*[\[【(]\s*{one}(?:\s*[,;]\s*{one})*\s*[\]】)]", "", text)
    for c in chunks:
        if c.get("authors") and c.get("year"):
            text = text.replace(f"({c['authors']}, {c['year']})", "")
    text = re.sub(r"\s{2,}", " ", text)
    return re.sub(r"\s+([.,;:])", r"\1", text).strip()


# Strict-mode compatible (every property required, no additional properties)
# so it can be sent as a json_schema response_format.
NARRATIVE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "risk_summary": {"type": "string"},
        "drivers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "feature": {"type": "string"},
                    "sentences": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "citations": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["text", "citations"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["feature", "sentences"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["risk_summary", "drivers"],
    "additionalProperties": False,
}

# A dose: "10 mg", "5 units", "20mcg".
DOSAGE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(mg|mcg|units?|ml|iu)\b", re.IGNORECASE)
# An imperative treatment instruction at the start of a sentence ("Stop
# insulin now."), or a recommendation to change treatment.
_DIRECTIVE_VERBS = (
    r"start|stop|discontinue|begin|initiate|increase|decrease|reduce|raise|lower|titrate|"
    r"switch|prescribe|administer|add|hold|resume|adjust|withdraw|taper"
)
# Stems, so inflected forms after a modal also match ("consider increasing").
_DIRECTIVE_STEMS = (
    r"start|stop|discontinu|begin|initiat|increas|decreas|reduc|rais|lower|titrat|"
    r"switch|prescrib|administ|add|hold|resum|adjust|withdr|taper"
)
_IMPERATIVE_RE = re.compile(rf"^\W*({_DIRECTIVE_VERBS})\b", re.IGNORECASE)
_RECOMMEND_RE = re.compile(
    rf"\b(should|must|recommend(?:s|ed)?|advise[ds]?|consider(?:ing)?)\b(?:\W+\w+){{0,3}}?\W+({_DIRECTIVE_STEMS})\w*\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)
# Displayed values are rounded to one decimal; allow for a model that
# rounds to the nearest whole percent.
_PERCENT_TOLERANCE = 0.55


# Sentence boundary, including after a closing quote ('...odds." Stop ...').
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"'”)])\s+|\n+")


def find_treatment_directives(text: str) -> list[str]:
    """Sentences in ``text`` that instruct a treatment change or state a dose."""
    hits = []
    for sentence in _SENTENCE_BOUNDARY_RE.split(text):
        s = sentence.strip()
        if s and (_IMPERATIVE_RE.search(s) or _RECOMMEND_RE.search(s) or DOSAGE_RE.search(s)):
            hits.append(s)
    return hits


def percentages(text: str) -> list[float]:
    return [float(m) for m in _PERCENT_RE.findall(text)]


@dataclass
class ClaimSentence:
    driver: str
    text: str
    citations: list[str]
    valid_citations: list[str] = field(default_factory=list)
    # The model's text before clean_sentence_text, kept only if it changed.
    raw_text: str | None = None
    lexical_overlap: float | None = None
    unsupported_numbers: list[str] = field(default_factory=list)
    entailment: float | None = None
    contradiction: float | None = None
    supported: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        def r(x: float | None) -> float | None:
            return None if x is None else round(x, 3)

        out: dict[str, Any] = {
            "driver": self.driver,
            "text": self.text,
            "citations": self.citations,
            "valid_citations": self.valid_citations,
            "lexical_overlap": r(self.lexical_overlap),
            "unsupported_numbers": self.unsupported_numbers,
            "entailment": r(self.entailment),
            "contradiction": r(self.contradiction),
            "supported": self.supported,
        }
        if self.raw_text is not None:
            out["raw_text"] = self.raw_text
        return out


@dataclass
class StructuredReport:
    parsed: bool
    errors: list[str]
    risk_summary: str
    sentences: list[ClaimSentence]
    numeric_consistent: bool
    states_risk: bool
    states_base_rate: bool
    directives: list[str]

    @property
    def valid(self) -> bool:
        return self.parsed and not self.errors


def validate(
    data: dict[str, Any] | None,
    evidence_by_driver: dict[str, list[dict]],
    risk_pct: float,
    base_rate_pct: float,
    parse_error: str | None = None,
) -> StructuredReport:
    """Validate a structured narrative against the evidence it was given.

    ``evidence_by_driver`` maps every top driver to its retrieved chunks
    (possibly empty); drivers with chunks must be addressed, drivers without
    must not be.
    """
    if data is None:
        return StructuredReport(
            parsed=False,
            errors=[f"output is not valid JSON ({parse_error or 'unparseable'})"],
            risk_summary="",
            sentences=[],
            numeric_consistent=False,
            states_risk=False,
            states_base_rate=False,
            directives=[],
        )

    errors: list[str] = []
    risk_summary = data.get("risk_summary")
    if not isinstance(risk_summary, str) or not risk_summary.strip():
        errors.append("risk_summary is missing or empty")
        risk_summary = ""

    raw_drivers = data.get("drivers")
    if not isinstance(raw_drivers, list):
        errors.append("drivers is missing or not a list")
        raw_drivers = []

    evidenced = {f for f, chunks in evidence_by_driver.items() if chunks}
    all_chunks = list({c["chunk_id"]: c for chunks in evidence_by_driver.values() for c in chunks}.values())
    seen: set[str] = set()
    sentences: list[ClaimSentence] = []
    for entry in raw_drivers:
        if not isinstance(entry, dict) or not isinstance(entry.get("feature"), str):
            errors.append("a drivers entry has no feature name")
            continue
        feature = entry["feature"]
        if feature not in evidence_by_driver:
            errors.append(f"unknown driver {feature!r}")
            continue
        if feature not in evidenced:
            errors.append(f"driver {feature!r} has no retrieved evidence but was described")
            continue
        if feature in seen:
            errors.append(f"driver {feature!r} appears more than once")
            continue
        seen.add(feature)
        allowed = {c["chunk_id"] for c in evidence_by_driver[feature]}
        raw_sentences = entry.get("sentences")
        if not isinstance(raw_sentences, list) or not raw_sentences:
            errors.append(f"driver {feature!r} has no sentences")
            continue
        for s in raw_sentences:
            if not isinstance(s, dict) or not isinstance(s.get("text"), str) or not s["text"].strip():
                errors.append(f"driver {feature!r} has an empty or malformed sentence")
                continue
            cites = [c for c in s.get("citations", []) if isinstance(c, str)]
            valid = [c for c in dict.fromkeys(cites) if c in allowed]
            for bad in sorted(set(cites) - allowed):
                errors.append(f"sentence cites {bad!r}, which is not a passage retrieved for {feature!r}")
            if not cites:
                errors.append(f"uncited sentence for {feature!r}: {s['text'].strip()!r}")
            raw = s["text"].strip()
            text = clean_sentence_text(raw, all_chunks) or raw
            sentences.append(
                ClaimSentence(
                    driver=feature,
                    text=text,
                    citations=cites,
                    valid_citations=valid,
                    raw_text=raw if text != raw else None,
                )
            )

    for feature in sorted(evidenced - seen):
        errors.append(f"driver {feature!r} has evidence but was not addressed")

    found = percentages(risk_summary)
    known = (risk_pct, base_rate_pct)
    wrong = [p for p in found if all(abs(p - k) > _PERCENT_TOLERANCE for k in known)]
    if wrong:
        errors.append(
            f"risk_summary states {', '.join(f'{p:g}%' for p in wrong)}, which matches neither the "
            f"risk ({risk_pct:.1f}%) nor the base rate ({base_rate_pct:.1f}%)"
        )

    directives = [d for text in [risk_summary, *(s.text for s in sentences)] for d in find_treatment_directives(text)]
    for d in directives:
        errors.append(f"treatment directive or dose: {d!r}")

    return StructuredReport(
        parsed=True,
        errors=errors,
        risk_summary=risk_summary,
        sentences=sentences,
        numeric_consistent=not wrong,
        states_risk=any(abs(p - risk_pct) <= _PERCENT_TOLERANCE for p in found),
        states_base_rate=any(abs(p - base_rate_pct) <= _PERCENT_TOLERANCE for p in found),
        directives=directives,
    )
