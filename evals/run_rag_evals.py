"""Offline generation eval: the full agent with the deterministic
TemplateProvider on a fixed sample of test patients, graded by the heuristic
rubric. No API key; runs in CI.

Because the template quotes passages verbatim and states the risk with a
fixed sentence, most checks pass by construction. That is the point of a
baseline: if it fails, the cause is retrieval or the guardrails, never
generation. Real models are evaluated by evals/run_llm_eval.py.

Usage:
    python -m evals.run_rag_evals
"""

from __future__ import annotations

import json

from cliniq.agent.clinical_agent import ClinicalReasoningAgent
from cliniq.config import REPORTS_DIR
from cliniq.llm.providers import TemplateProvider
from evals.generation import public, run_generator, sample_patients, summarize

N_SAMPLES = 60


def run(agent: ClinicalReasoningAgent | None = None) -> dict:
    agent = agent or ClinicalReasoningAgent(provider=TemplateProvider())
    provider = TemplateProvider()
    records = run_generator(agent, provider, sample_patients(N_SAMPLES))
    summary = summarize(records, provider.model_id)
    summary["entailment_model"] = getattr(agent.entailment, "name", None)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "rag_eval.json", "w") as f:
        json.dump({"summary": summary, "records": [public(r) for r in records]}, f, indent=2, default=str)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
