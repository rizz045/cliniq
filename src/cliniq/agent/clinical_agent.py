"""Orchestration: risk model -> SHAP drivers -> retrieval -> generation -> guardrails.

A plain, explicit call sequence rather than an agent framework: the steps are
fixed, so ``assess()`` can be read top to bottom with no hidden control flow.
A framework would earn its place if the LLM needed to choose the next tool
(e.g. decide whether more retrieval is needed).

Per call:
  1. predict   LightGBM + isotonic calibration
  2. explain   top-3 SHAP drivers for this patient
  3. retrieve  one query per driver, filtered by a per-feature relevance gate
  4. generate  structured JSON: a risk summary, and for each driver with
               evidence, sentences that cite passages by chunk ID. Drivers
               without evidence are never sent to the model; the system
               states that nothing relevant was found.
  5. check     structure, citation IDs, risk numbers, treatment directives,
               and for each sentence against its own citations: lexical
               overlap, numbers present in the passage, NLI entailment;
               drug-name leakage. On failure, retry once with
               the specific problems listed, then return grounded=False so the
               caller can route the narrative to human review.
  6. render    citations "(Author, Year)" come from chunk metadata, never from
               the model; the disclaimer is fixed text.

Usage (two sample test-set patients):
    python -m cliniq.agent.clinical_agent
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import shap

from cliniq.config import MIN_VALIDATED_AGE, MODELS_DIR, PROCESSED_DIR
from cliniq.guardrails import groundedness, structured
from cliniq.guardrails.entailment import EntailmentScorer, get_entailment_scorer, support_scores
from cliniq.llm.providers import LLMProvider, LLMResponse, TemplateProvider, get_provider
from cliniq.llm.runtime import Usage
from cliniq.rag.retriever import Retriever
from cliniq.risk_model import top_risk_drivers

QUERY_TEMPLATES: dict[str, str] = {
    "number_inpatient": "prior inpatient hospital admissions and risk of readmission in diabetes",
    "number_emergency": "emergency department visit history and risk of readmission in diabetes",
    "number_outpatient": "outpatient follow-up visits and risk of hospital readmission in diabetes",
    "discharge_disposition_id_label": "effect of discharge disposition {value} on readmission risk in diabetes",
    "diag_1_group": "{value} diagnosis and readmission risk in diabetes patients",
    "diag_2_group": "{value} diagnosis and readmission risk in diabetes patients",
    "diag_3_group": "{value} diagnosis and readmission risk in diabetes patients",
    "number_diagnoses": "number of diagnoses and comorbidity burden as a readmission risk factor in diabetes",
    "age_midpoint": "patient age and risk of hospital readmission in diabetes",
    "time_in_hospital": "length of hospital stay and risk of readmission in diabetes",
    "insulin": "insulin therapy and risk of hospital readmission in diabetes",
    "A1Cresult": "HbA1c measurement and risk of hospital readmission in diabetes",
    "diabetesMed": "diabetes medication management and risk of hospital readmission",
    "num_medications": "number of medications and risk of hospital readmission in diabetes",
}

# Relevance gate. On short passages, generic terms ("readmission", "diabetes")
# dominate lexical scores, so the top hit can be on-topic but wrong for the
# specific driver: an SNF discharge was once paired with evidence about
# leaving against medical advice. The groundedness check cannot catch this,
# since the narrative faithfully quotes the (wrong) chunk. A candidate chunk
# therefore counts as evidence only if it contains a feature-specific
# keyword. An empty list means "no corpus coverage": the agent says so rather
# than citing adjacent evidence. Features absent from the table are treated
# the same way (fail closed).
RELEVANCE_KEYWORDS: dict[str, list[str]] = {
    "number_inpatient": ["admission", "discharge", "hospitalization", "utilization", "prior"],
    "number_emergency": ["emergency", "department"],
    "number_outpatient": ["outpatient", "primary care", "follow-up", "followup"],
    "number_diagnoses": ["comorbid", "diagnos"],
    "time_in_hospital": ["length of stay", "length-of-stay"],
    "insulin": ["insulin"],
    "A1Cresult": ["hba1c", "a1c", "glyc"],
    "diabetesMed": ["medication", "glyc", "intensif"],
    "num_medications": ["medication", "drug"],
    "age_midpoint": ["age"],
}

# Value-dependent gates. The corpus covers leaving against medical advice but
# no other discharge disposition, and discusses two diagnosis groups by
# clinical name ("heart failure", "renal disease") rather than bucket label.
DISCHARGE_DISPOSITION_KEYWORDS: dict[str, list[str]] = {
    "Left AMA": ["advice", "ama"],
}
DIAG_GROUP_KEYWORDS: dict[str, list[str]] = {
    "Circulatory": ["heart failure", "cardiovascular"],
    "Genitourinary": ["renal disease", "renal"],
}

SYSTEM_PROMPT = (
    "You are a clinical decision-support writer. You explain a 30-day hospital readmission risk "
    "model's output to clinicians, using only the evidence passages you are given.\n"
    "Rules:\n"
    "1. Every sentence about a risk factor must state only what the passage(s) it cites support, "
    "and must cite them by passage ID. Paraphrase faithfully or quote; keep the direction, size, and "
    "population of each finding exactly as written.\n"
    "2. Add no facts, numbers, or clinical knowledge that are not in the cited passages, apart from "
    "the patient facts you are given.\n"
    "3. Describe associations as associations, not causes.\n"
    "4. Never recommend a drug, a dose, or a treatment change.\n"
    "5. Return JSON only, matching the requested structure."
)

DISCLAIMER = structured.DISCLAIMER
NO_EVIDENCE_SENTENCE = structured.NO_EVIDENCE_SENTENCE
UNADDRESSED_SENTENCE = structured.UNADDRESSED_SENTENCE

_PATIENT_ID_RE = re.compile(r"[^A-Za-z0-9._-]")
_PATIENT_ID_MAX_LEN = 64


def _default_query(feature: str, value: Any) -> str:
    template = QUERY_TEMPLATES.get(feature, "clinical significance of {feature} ({value}) in diabetes readmission risk")
    return template.format(feature=feature, value=value)


def _relevance_keywords(feature: str, value: Any) -> list[str]:
    """Keywords a chunk must contain to count as evidence for this driver."""
    if feature == "discharge_disposition_id_label":
        return DISCHARGE_DISPOSITION_KEYWORDS.get(str(value), [])
    if feature in ("diag_1_group", "diag_2_group", "diag_3_group"):
        return DIAG_GROUP_KEYWORDS.get(str(value), [])
    return RELEVANCE_KEYWORDS.get(feature, [])


def _mentions(text: str, keywords: list[str]) -> bool:
    """Word-start keyword match: "age" matches "age"/"aged" but not
    "percentage" or "management"; prefixes like "comorbid" still match."""
    lowered = text.lower()
    return any(re.search(rf"\b{re.escape(kw)}", lowered) for kw in keywords)


def retrieve_evidence(retriever: Retriever, feature: str, value: Any, k: int = 3) -> list[dict]:
    """Up to k corpus chunks that pass the relevance gate for one driver.

    The gate is applied over the whole ranked corpus, not a top-5 window: an
    on-topic chunk can rank low on lexical overlap with an abstract label (the
    heart-failure chunk ranks 17th of 30 for a "Circulatory" query). The
    keyword gate is what guarantees relevance, so widening the pool cannot
    admit an off-topic chunk.
    """
    keywords = _relevance_keywords(feature, value)
    if not keywords:
        return []
    candidates = retriever.search(_default_query(feature, value), k=len(retriever.chunks))
    return [c for c in candidates if _mentions(c["text"], keywords)][:k]


def _safe_patient_id(patient_id: object) -> str:
    """Reduce a caller-supplied identifier to a short token so it cannot carry
    instructions into the prompt."""
    return _PATIENT_ID_RE.sub("_", str(patient_id))[:_PATIENT_ID_MAX_LEN] or "unknown"


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA


def _fmt_count(value: Any) -> str:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(f)) if f.is_integer() else f"{f:g}"


_MED_CHANGE = {
    "Up": "was increased during the stay",
    "Down": "was decreased during the stay",
    "Steady": "was continued at a steady dose",
    "No": "was not prescribed",
}
_COUNT_FACTS = {
    "time_in_hospital": "The hospital stay lasted {v} days.",
    "num_lab_procedures": "{v} lab tests were performed during the stay.",
    "num_procedures": "{v} procedures other than lab tests were performed during the stay.",
    "num_medications": "{v} distinct medications were given during the stay.",
    "number_outpatient": "The patient had {v} outpatient visits in the year before this admission.",
    "number_emergency": "The patient had {v} emergency department visits in the year before this admission.",
    "number_inpatient": "The patient had {v} inpatient admissions in the year before this admission.",
    "number_diagnoses": "{v} diagnoses were recorded for this stay.",
}
_LABEL_FACTS = {
    "medical_specialty": "The admitting physician's specialty is {v}.",
    "admission_type_id_label": "The admission type was {v}.",
    "discharge_disposition_id_label": "Discharge disposition: {v}.",
    "admission_source_id_label": "The admission source was {v}.",
    "diag_1_group": "The primary diagnosis is in the {v} group.",
    "diag_2_group": "A secondary diagnosis is in the {v} group.",
    "diag_3_group": "An additional diagnosis is in the {v} group.",
}


def describe_driver(feature: str, value: Any) -> str:
    """One plain-English sentence stating a driver's value for this patient.

    Shown to the model as the patient fact it may connect evidence to, and
    prepended to each cited passage as the NLI premise, so a sentence that
    ties a finding to the patient's own value is not penalised.
    """
    if _missing(value):
        return f"The patient's {feature} was not recorded."
    if feature in _COUNT_FACTS:
        return _COUNT_FACTS[feature].format(v=_fmt_count(value))
    if feature == "age_midpoint":
        return f"The patient is about {_fmt_count(value)} years old."
    if feature in _LABEL_FACTS:
        return _LABEL_FACTS[feature].format(v=value)
    if feature == "A1Cresult":
        return {"Norm": "HbA1c was measured and normal."}.get(str(value), f"HbA1c was measured at {value}%.")
    if feature == "max_glu_serum":
        return {"Norm": "Maximum serum glucose was normal."}.get(
            str(value), f"Maximum serum glucose was {value} mg/dL."
        )
    if feature == "change":
        return (
            "Diabetes medications were changed during the stay."
            if value == "Ch"
            else "Diabetes medications were not changed during the stay."
        )
    if feature == "diabetesMed":
        return (
            "The patient was prescribed diabetes medication."
            if value == "Yes"
            else "The patient was not prescribed diabetes medication."
        )
    if feature in groundedness.KNOWN_DRUGS or feature == "glyburide-metformin":
        return f"{feature.capitalize()} {_MED_CHANGE.get(str(value), f'status was {value}')}."
    return f"{feature} = {value}."


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the training pipeline first (`make pipeline`).")
    with open(path) as f:
        return json.load(f)


class _Trace:
    """Wall-clock milliseconds per pipeline stage."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = round(self.ms.get(name, 0.0) + (time.perf_counter() - start) * 1000, 1)


@dataclass
class AgentResult:
    patient_id: str
    raw_risk: float
    calibrated_risk: float
    flagged_for_outreach: bool
    top_drivers: list[dict]
    retrieved_context: list[dict]
    narrative: str
    grounded: bool
    grounded_ratio: float
    fabricated_drug_mentions: list[str]
    unsupported_known_drivers: list[str]
    provider_used: str
    retry_count: int = 0
    base_rate: float = 0.0
    in_scope: bool = True
    scope_note: str | None = None
    retrieved_by_driver: dict[str, list[dict]] = field(default_factory=dict)
    risk_summary: str = ""
    sentences: list[dict] = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    failure_reasons: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    trace_ms: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Attempt:
    response: LLMResponse
    report: structured.StructuredReport
    sentences: list[structured.ClaimSentence]
    checks: dict
    reasons: list[str]

    @property
    def passed(self) -> bool:
        return not self.reasons


class ClinicalReasoningAgent:
    def __init__(
        self,
        provider: LLMProvider | None = None,
        retriever: Retriever | None = None,
        entailment: EntailmentScorer | None | str = "env",
    ):
        self.model = joblib.load(MODELS_DIR / "readmission_lgbm.joblib")
        self.calibrator = joblib.load(MODELS_DIR / "readmission_calibrator.joblib")
        self.schema = _load_json(MODELS_DIR / "feature_schema.json")
        meta = _load_json(MODELS_DIR / "model_meta.json")
        self.flag_threshold: float = meta["flag_threshold_raw_score"]
        self.base_rate: float = meta["base_rate_train"]

        self.explainer = shap.TreeExplainer(self.model)
        self.retriever = retriever or Retriever()
        self.provider = provider or get_provider()
        self.provider_name = self.provider.model_id
        self.entailment: EntailmentScorer | None = (
            get_entailment_scorer() if isinstance(entailment, str) else entailment
        )

    # -- inputs ---------------------------------------------------------------

    def _build_feature_row(self, patient: dict) -> pd.DataFrame:
        """Coerce a raw patient record into the trained feature schema.

        Numeric fields are coerced (non-numeric -> NaN) and categorical values
        outside the training vocabulary are nulled before the Categorical is
        built. Besides keeping LightGBM's category codes consistent, this means
        free text placed in a structured field never reaches the prompt.
        """
        numeric_cols, categorical_cols = self.schema["numeric_cols"], self.schema["categorical_cols"]
        df = pd.DataFrame([{c: patient.get(c) for c in numeric_cols + categorical_cols}])
        for c in numeric_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        for c in categorical_cols:
            allowed = self.schema["categories"][c]
            df[c] = pd.Categorical(df[c].where(df[c].isin(allowed), other=None), categories=allowed)
        return df[numeric_cols + categorical_cols]

    def _retrieve_for_drivers(self, drivers: list[dict]) -> tuple[dict[str, list[dict]], dict[str, dict]]:
        retrieved_by_driver: dict[str, list[dict]] = {}
        dedup: dict[str, dict] = {}
        for d in drivers:
            kept = retrieve_evidence(self.retriever, d["feature"], d["value"])
            retrieved_by_driver[d["feature"]] = kept
            for hit in kept:
                dedup[hit["chunk_id"]] = hit
        return retrieved_by_driver, dedup

    def _build_prompt(
        self,
        patient_id: str,
        calibrated_risk: float,
        drivers: list[dict],
        retrieved_by_driver: dict[str, list[dict]],
    ) -> str:
        evidenced = [d for d in drivers if retrieved_by_driver.get(d["feature"])]
        unevidenced = [d["feature"] for d in drivers if not retrieved_by_driver.get(d["feature"])]
        lines = [
            f"Patient: {_safe_patient_id(patient_id)}",
            f"Calibrated 30-day readmission risk: {calibrated_risk:.1%}. Cohort base rate: {self.base_rate:.1%}.",
            "",
            "Write a JSON object with:",
            "- risk_summary: one or two sentences stating the patient's risk and comparing it with the "
            "cohort base rate, using exactly the two percentages above.",
            "- drivers: one entry per risk factor listed below (feature name exactly as written), each "
            "with one or two sentences. Each sentence must cite at least one passage ID from that "
            "factor's own list, and may connect the evidence to the patient fact given.",
        ]
        if evidenced:
            lines.append("\nRisk factors and their evidence passages:")
            for i, d in enumerate(evidenced, 1):
                lines.append(
                    f"\n{i}. feature: {d['feature']} -- patient fact: {describe_driver(d['feature'], d['value'])}"
                )
                for hit in retrieved_by_driver[d["feature"]]:
                    lines.append(f'   [{hit["chunk_id"]}] ({hit["authors"]}, {hit["year"]}): "{hit["text"]}"')
        else:
            lines.append("\nNo risk factor has supporting evidence: return an empty drivers list.")
        if unevidenced:
            lines.append(
                f"\nDo not include these factors (no evidence was retrieved for them): {', '.join(unevidenced)}."
            )
        return "\n".join(lines)

    # -- checks ---------------------------------------------------------------

    def _score_sentences(
        self,
        sentences: list[structured.ClaimSentence],
        chunks_by_id: dict[str, dict],
        driver_facts: dict[str, str],
        risk_numbers: str = "",
    ) -> str:
        """Fill lexical, numeric, and NLI scores in place; return the
        entailment status. ``risk_numbers`` lists the patient's risk and the
        base rate, which a sentence may restate without a citation."""
        for s in sentences:
            fact = driver_facts.get(s.driver, "")
            sources = [f"{fact} {chunks_by_id[c]['text']}" for c in s.valid_citations]
            s.lexical_overlap = groundedness.sentence_overlap(s.text, sources) if sources else 0.0
            s.unsupported_numbers = groundedness.unsupported_numbers(s.text, [*sources, risk_numbers])
        if self.entailment is None:
            return "skipped"
        items = [
            ([chunks_by_id[c]["text"] for c in s.valid_citations], s.text, driver_facts.get(s.driver, ""))
            for s in sentences
        ]
        for s, score in zip(sentences, support_scores(self.entailment, items), strict=True):
            s.entailment, s.contradiction, s.supported = score.entailment, score.contradiction, score.supported
        return "passed" if all(s.supported for s in sentences) else "failed"

    def _check(
        self,
        response: LLMResponse,
        retrieved_by_driver: dict[str, list[dict]],
        chunks_by_id: dict[str, dict],
        driver_facts: dict[str, str],
        calibrated_risk: float,
        known_entities: set[str],
    ) -> _Attempt:
        report = structured.validate(
            response.data,
            retrieved_by_driver,
            risk_pct=calibrated_risk * 100,
            base_rate_pct=self.base_rate * 100,
            parse_error=response.error,
        )
        sentences = report.sentences
        risk_numbers = f"{calibrated_risk * 100:.1f} {calibrated_risk * 100:.0f} {self.base_rate * 100:.1f} {self.base_rate * 100:.0f}"
        entailment_status = (
            self._score_sentences(sentences, chunks_by_id, driver_facts, risk_numbers) if sentences else "skipped"
        )

        scored = [s for s in sentences if s.lexical_overlap is not None]
        lexical_ok = [
            s for s in scored if s.lexical_overlap is not None and s.lexical_overlap >= groundedness.OVERLAP_THRESHOLD
        ]
        lexical_ratio = len(lexical_ok) / len(scored) if scored else 1.0
        all_text = " ".join([report.risk_summary, *(s.text for s in sentences)])
        fabricated, unsupported_known = groundedness.drug_mentions(
            all_text, [c["text"] for c in chunks_by_id.values()], known_entities
        )
        entailed = [s for s in sentences if s.supported]

        reasons = list(report.errors)
        if lexical_ratio < groundedness.GROUNDED_RATIO_THRESHOLD:
            weak = [s.text for s in scored if s not in lexical_ok]
            reasons += [f"sentence shares too little wording with its cited passage: {t!r}" for t in weak]
        reasons += [f"names {d}, which no retrieved passage mentions" for d in fabricated]
        reasons += [
            f"sentence states {', '.join(s.unsupported_numbers)}, which its cited passage does not contain: {s.text!r}"
            for s in sentences
            if s.unsupported_numbers
        ]
        if entailment_status == "failed":
            reasons += [
                f"sentence is not supported by its cited passage(s): {s.text!r}"
                + (" (contradicts it)" if (s.contradiction or 0) >= 0.5 else "")
                for s in sentences
                if not s.supported
            ]

        checks = {
            "structure_valid": report.valid,
            "structure_errors": report.errors,
            "numeric_consistent": report.numeric_consistent,
            "numbers_grounded": not any(s.unsupported_numbers for s in sentences),
            "states_risk": report.states_risk,
            "states_base_rate": report.states_base_rate,
            "treatment_directives": report.directives,
            "lexical_ratio": round(lexical_ratio, 3),
            "entailment": entailment_status,
            "entailed_ratio": round(len(entailed) / len(sentences), 3)
            if sentences and entailment_status != "skipped"
            else None,
            "contradicted_sentences": sum(1 for s in sentences if (s.contradiction or 0) >= 0.5),
            "n_sentences": len(sentences),
            "fabricated_drugs": fabricated,
            "unsupported_known_drivers": unsupported_known,
        }
        return _Attempt(response, report, sentences, checks, reasons)

    @staticmethod
    def _retry_prompt(prompt: str, attempt: _Attempt) -> str:
        problems = "\n".join(f"- {r}" for r in attempt.reasons[:12])
        return (
            f"{prompt}\n\nYour previous answer was rejected by an automated checker:\n{problems}\n\n"
            f"Previous answer:\n{attempt.response.text[:4000]}\n\n"
            "Rewrite the complete JSON. Use only the passages listed for each factor, cite the passage "
            "each sentence paraphrases, keep every finding's direction and numbers exactly as written, "
            "and use only the two percentages given for the risk summary."
        )

    # -- rendering --------------------------------------------------------------

    @staticmethod
    def _citation(chunk_ids: list[str], chunks_by_id: dict[str, dict]) -> str:
        labels = list(dict.fromkeys(f"{chunks_by_id[c]['authors']}, {chunks_by_id[c]['year']}" for c in chunk_ids))
        return f"({'; '.join(labels)})" if labels else ""

    def _render(
        self,
        risk_summary: str,
        drivers: list[dict],
        sentences: list[structured.ClaimSentence],
        chunks_by_id: dict[str, dict],
        retrieved_by_driver: dict[str, list[dict]],
    ) -> str:
        lines = [risk_summary.strip()]
        for d in drivers:
            lines.append(f"\nContributing factor -- {d['feature']} = {d['value']}:")
            own = [s for s in sentences if s.driver == d["feature"]]
            if own:
                lines += [f"  {s.text} {self._citation(s.valid_citations, chunks_by_id)}".rstrip() for s in own]
            elif retrieved_by_driver.get(d["feature"]):
                # Skipped by the model (the validator has already failed the
                # result): say so, rather than claim there was no evidence.
                lines.append(f"  {UNADDRESSED_SENTENCE}")
            else:
                lines.append(f"  {NO_EVIDENCE_SENTENCE}")
        lines.append(f"\n{DISCLAIMER}")
        return "\n".join(lines)

    # -- main entry point -----------------------------------------------------

    def assess(self, patient: dict, patient_id: str = "unknown", provider: LLMProvider | None = None) -> AgentResult:
        provider = provider or self.provider
        patient_id = _safe_patient_id(patient_id)
        trace = _Trace()

        with trace.stage("predict"):
            X = self._build_feature_row(patient)
            raw_risk = float(self.model.predict_proba(X)[:, 1][0])
            calibrated_risk = float(self.calibrator.predict([raw_risk])[0])
        with trace.stage("explain"):
            drivers = top_risk_drivers(self.explainer, X, k=3)
        with trace.stage("retrieve"):
            retrieved_by_driver, dedup = self._retrieve_for_drivers(drivers)
        all_hits = list(dedup.values())

        age = X["age_midpoint"].iloc[0]
        in_scope = bool(pd.isna(age) or age >= MIN_VALIDATED_AGE)
        scope_note = (
            None
            if in_scope
            else f"The model is not validated for patients under {MIN_VALIDATED_AGE}: the test set has too few "
            "readmissions in these age bands to measure its accuracy."
        )

        driver_facts = {d["feature"]: describe_driver(d["feature"], d["value"]) for d in drivers}
        context = {
            "risk_score": calibrated_risk,
            "base_rate": self.base_rate,
            "drivers": drivers,
            "retrieved_by_driver": retrieved_by_driver,
        }
        prompt = self._build_prompt(patient_id, calibrated_risk, drivers, retrieved_by_driver)
        known_entities = {d["feature"] for d in drivers if d["feature"] in groundedness.KNOWN_DRUGS}

        def attempt(p: str) -> _Attempt:
            with trace.stage("generate"):
                response = provider.complete_json(
                    p, structured.NARRATIVE_SCHEMA, system=SYSTEM_PROMPT, context=context, schema_name="narrative"
                )
            with trace.stage("check"):
                return self._check(response, retrieved_by_driver, dedup, driver_facts, calibrated_risk, known_entities)

        first = attempt(prompt)
        usage = first.response.usage
        final, retry_count = first, 0
        # A retry can fix generation drift (a wrong number, a bad citation, an
        # overstated claim). It cannot fix a retrieval gap and is a no-op for
        # the deterministic TemplateProvider, which is why a still-failing
        # result is returned flagged rather than retried in a loop.
        if not first.passed and not isinstance(provider, TemplateProvider):
            final = attempt(self._retry_prompt(prompt, first))
            usage = usage + final.response.usage
            retry_count = 1

        with trace.stage("render"):
            if final.report.parsed and final.report.risk_summary:
                risk_summary = final.report.risk_summary
                narrative = self._render(risk_summary, drivers, final.sentences, dedup, retrieved_by_driver)
                fallback = None
            else:
                # Unusable output: show the deterministic narrative instead,
                # still flagged for review.
                risk_summary = TemplateProvider.risk_sentence(context)
                narrative = TemplateProvider().generate("", context)
                fallback = "template"

        return AgentResult(
            patient_id=patient_id,
            raw_risk=raw_risk,
            calibrated_risk=calibrated_risk,
            flagged_for_outreach=raw_risk >= self.flag_threshold,
            top_drivers=drivers,
            retrieved_context=all_hits,
            narrative=narrative,
            grounded=final.passed,
            grounded_ratio=final.checks["lexical_ratio"],
            fabricated_drug_mentions=final.checks["fabricated_drugs"],
            unsupported_known_drivers=final.checks["unsupported_known_drivers"],
            provider_used=provider.model_id,
            retry_count=retry_count,
            base_rate=self.base_rate,
            in_scope=in_scope,
            scope_note=scope_note,
            retrieved_by_driver=retrieved_by_driver,
            risk_summary=risk_summary,
            sentences=[s.to_dict() for s in final.sentences],
            checks={
                **final.checks,
                "first_attempt_passed": first.passed,
                "first_attempt": None
                if first is final
                else {
                    "parsed": first.report.parsed,
                    "structure_valid": first.checks["structure_valid"],
                    "numeric_consistent": first.checks["numeric_consistent"],
                    "entailment": first.checks["entailment"],
                    "reasons": first.reasons[:10],
                },
                "fallback": fallback,
            },
            failure_reasons=final.reasons,
            usage=usage.to_dict() if isinstance(usage, Usage) else {},
            trace_ms=trace.ms,
        )


if __name__ == "__main__":
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    agent = ClinicalReasoningAgent()
    for _, row in test.sample(2, random_state=7).iterrows():
        result = agent.assess(row.to_dict(), patient_id=f"enc_{row['encounter_id']}")
        print(f"\n{'=' * 70}\nPatient {result.patient_id}")
        print(
            f"Calibrated risk: {result.calibrated_risk:.1%} | Flagged: {result.flagged_for_outreach} | "
            f"Grounded: {result.grounded} | Entailment: {result.checks['entailment']} | "
            f"Provider: {result.provider_used}"
        )
        print(f"Top drivers: {[(d['feature'], d['value']) for d in result.top_drivers]}")
        print(f"\n{result.narrative}")
        if result.failure_reasons:
            print("\nGuardrail findings:", *result.failure_reasons, sep="\n  - ")
