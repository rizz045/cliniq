---
title: ClinIQ
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Readmission risk with cited, NLI-checked LLM explanations
---

# ClinIQ demo

Explainable 30-day readmission risk for patients with diabetes. A calibrated
LightGBM model scores the discharge, SHAP picks the top drivers, and an LLM
(gpt-oss-20b on Groq) explains them in structured JSON where every sentence
must cite a retrieved passage. Each sentence is then checked against its
citation: schema and citation-ID validation, numeric consistency, a
treatment-directive filter, lexical overlap, and NLI entailment
(DeBERTa-v3). Anything that fails is retried once with the specific
problems listed, then flagged for clinician review.

Research and portfolio demo on public 1999–2008 data (UCI dataset 296). Not
a validated clinical tool.

Source, evaluation results, and design notes are in the project repository.
