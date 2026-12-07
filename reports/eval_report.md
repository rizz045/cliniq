# ClinIQ evaluation report

Regenerate with `make eval` (offline) or `make results` (with an API key).

## 1. Risk model (test set)

14,867 encounters from 10,567 patients; base rate 11.0%. 95% CIs from a patient-level bootstrap.

| Metric | Value |
|---|---|
| AUROC | 0.667 [0.652, 0.682] |
| AUROC, logistic-regression baseline | 0.656 |
| AUPRC | 0.211 [0.189, 0.233] |
| Brier score (calibrated) | 0.0937 |
| Brier skill score vs. base rate | 0.041 |

Capacity-based operating points (contact the top-k% by model score):

| Flag rate | Patients flagged | Readmissions reached | Precision |
|---|---|---|---|
| 10.0% | 1,486 | 22.5% | 24.7% |
| 20.0% | 2,973 | 36.8% | 20.2% |
| 30.0% | 4,460 | 49.8% | 18.2% |

The deployed outreach rule (raw score >= 0.5808, chosen on validation for a 20.0% capacity) flags 18.7% of test patients, reaching 34.6% of readmissions at 20.3% precision.

## 2. Fairness audit (test set, deployed threshold)

Disparity scalars include only groups with n >= 100 and >= 20 readmissions.

| Attribute | Demographic parity diff | Equalized odds diff | AUROC range (included groups) | Excluded (small sample) |
|---|---|---|---|---|
| race | 0.106 | 0.195 | 0.634 - 0.738 | Asian |
| gender | 0.018 | 0.023 | 0.663 - 0.669 | Unknown/Invalid |
| age_bucket | 0.071 | 0.250 | 0.579 - 0.713 | [0-10), [10-20) |

Lowest-AUROC included group: age_bucket = [90-100), AUROC 0.579 [0.491, 0.663] (n=386, 52 readmissions) vs. 0.666 overall.

## 3. Guardrail detection (perturbation benchmark)

289 (passage, claim) pairs built from 30 curated and 60 PubMed passages: true claims copied from the passage (controls) plus one deterministic perturbation each. A layer *catches* a perturbed claim if it does not mark it supported, and *false-flags* a control if it rejects it. 95% Wilson intervals. The deployed guardrail requires every layer to pass.

| Case | n | Lexical | Numbers | NLI, whole passage | NLI, all windows | NLI, relevant windows | Deployed (all layers) |
|---|---|---|---|---|---|---|---|
| control (false flags) | 96 | 0.0% [0, 4] | 0.0% [0, 4] | 42.7% [33, 53] | 0.0% [0, 4] | 0.0% [0, 4] | 0.0% [0, 4] |
| negation | 63 | 0.0% [0, 6] | 0.0% [0, 6] | 100.0% [94, 100] | 95.2% [87, 98] | 96.8% [89, 99] | 96.8% [89, 99] |
| direction flip | 31 | 0.0% [0, 11] | 0.0% [0, 11] | 96.8% [84, 99] | 96.8% [84, 99] | 96.8% [84, 99] | 96.8% [84, 99] |
| number change | 59 | 0.0% [0, 6] | 100.0% [94, 100] | 93.2% [84, 97] | 91.5% [82, 96] | 93.2% [84, 97] | 100.0% [94, 100] |
| entity swap | 40 | 0.0% [0, 9] | 2.5% [0, 13] | 95.0% [84, 99] | 97.5% [87, 100] | 97.5% [87, 100] | 97.5% [87, 100] |
| all perturbations | 193 | 0.0% [0, 2] | 31.1% [25, 38] | 96.4% [93, 98] | 94.8% [91, 97] | 95.9% [92, 98] | 97.9% [95, 99] |

## 4. Retrieval

**A. Curated** (20 queries, 30 passages, original binary labels; CI floor on BM25). 95% bootstrap CIs over queries; Δ is a paired bootstrap against BM25.

| Method | mrr | recall@5 | ndcg@10 | Δ MRR vs BM25 (p) |
|---|---|---|---|---|
| bm25 | 0.814 [0.656, 0.952] | 0.825 [0.675, 0.950] | 0.787 [0.632, 0.922] | baseline |
| tfidf | 0.797 [0.645, 0.928] | 0.825 [0.675, 0.950] | 0.772 [0.622, 0.903] | -0.018 (p=0.579) |
| dense_bge_small | 0.800 [0.645, 0.952] | 0.775 [0.600, 0.925] | 0.785 [0.651, 0.913] | -0.014 (p=0.849) |
| dense_medcpt_title | 0.619 [0.454, 0.777] | 0.825 [0.675, 0.950] | 0.666 [0.545, 0.781] | -0.196 (p=0.005) |
| dense_medcpt_text | 0.779 [0.617, 0.925] | 0.775 [0.600, 0.925] | 0.761 [0.605, 0.902] | -0.035 (p=0.540) |
| hybrid_bm25_medcpt | 0.805 [0.661, 0.929] | 0.825 [0.675, 0.950] | 0.771 [0.621, 0.901] | -0.009 (p=0.843) |

**B. Expanded** (60 queries, 1159 passages: curated + PubMed abstracts). Graded 0/1/2 relevance from an LLM judge (ollama:qwen3:14b) over a pool of every method's top 10 (1984 judged pairs, 20.3 relevant per query on average). **Model-generated labels, not human-validated**; they recover 100% of the original 20-query labels. The hybrid's dense half (text-only MedCPT) was chosen on benchmark A, which shares 20 queries with B.

| Method | mrr | ndcg@10 | recall@10 | Δ MRR vs BM25 (p) |
|---|---|---|---|---|
| bm25 | 0.951 [0.903, 0.989] | 0.484 [0.447, 0.521] | 0.322 [0.287, 0.357] | baseline |
| tfidf | 0.843 [0.770, 0.911] | 0.462 [0.422, 0.504] | 0.319 [0.285, 0.356] | -0.108 (p=0.002) |
| dense_bge_small | 0.911 [0.844, 0.970] | 0.584 [0.530, 0.633] | 0.358 [0.327, 0.389] | -0.040 (p=0.266) |
| dense_medcpt_title | 0.878 [0.798, 0.945] | 0.596 [0.535, 0.659] | 0.378 [0.335, 0.425] | -0.073 (p=0.054) |
| dense_medcpt_text | 0.831 [0.750, 0.905] | 0.580 [0.525, 0.634] | 0.368 [0.338, 0.399] | -0.120 (p=0.002) |
| hybrid_bm25_medcpt | 0.942 [0.887, 0.987] | 0.634 [0.596, 0.673] | 0.390 [0.362, 0.418] | -0.009 (p=0.701) |

## 5. Generation baseline (template provider, 60 test patients)

Passed all guardrails: 100% [94, 100] | sentences entailed: 100% [97, 100] | heuristic rubric: 1.00 | agent latency p50/p95: 716/1663 ms

The template quotes passages verbatim and states the risk with a fixed sentence, so these pass by construction. It is a wiring check and the floor the LLMs are compared against, not a quality result.

## 6. Generation with real LLMs

Profile `hybrid`, 40 test patients per model, judge `ollama:qwen3:14b` (prompt v2.0), NLI `cross-encoder/nli-deberta-v3-base`. Run 2026-12-07T17:53:47+00:00; API spend $0.18 on the profile so far, at list prices (as of 2026-11-21). Groq free plan (list-price equivalents shown for reference; nothing is charged) + self-hosted Ollama at $0. Rates with 95% Wilson intervals; scores with bootstrap CIs over patients. Numbers correct, rubric scores, and agreement cover usable outputs only: an invalid-JSON reply is served as the template narrative (a fallback) and counts as not passed.

| Model | Passed 1st try | Passed after retry | Fallbacks | Sentences entailed | Numbers correct | Heuristic rubric | Judge rubric | p50 latency | Cost / 1k patients |
|---|---|---|---|---|---|---|---|---|---|
| template | 100% [91, 100] | 100% [91, 100] | 0/40 | 100% [95, 100] | 100% [91, 100] | 1.000 [1.000, 1.000] | 0.938 [0.888, 0.978] | 0.0s | $0.00 |
| groq:openai/gpt-oss-20b | 35% [22, 50] | 50% [35, 65] | 3/40 | 87% [79, 92] | 100% [91, 100] | 0.901 [0.856, 0.939] | 0.935 [0.874, 0.980] | 14.2s | $0.23 |
| groq:openai/gpt-oss-120b | 40% [26, 55] | 62% [47, 76] | 0/40 | 87% [80, 92] | 100% [91, 100] | 0.925 [0.895, 0.955] | 0.982 [0.950, 1.000] | 12.4s | $0.73 |
| groq:qwen/qwen3.8-27b | 30% [18, 45] | 65% [50, 78] | 0/40 | 86% [79, 91] | 100% [91, 100] | 0.930 [0.900, 0.960] | 0.975 [0.938, 1.000] | 44.6s | $3.24 |

Judge vs heuristic agreement per criterion. Both graders are automated; **neither is validated against human labels**, so agreement is consistency, not accuracy.

Pooled over the 117 judged narratives of the LLM generators (template excluded: it passes by construction). Kappa is 0 or undefined when one grader passes nearly everything, so pass rates and raw agreement are shown with it.

| Criterion | Heuristic passes | Judge passes | Raw agreement | Kappa | Only heuristic fails | Only judge fails |
|---|---|---|---|---|---|---|
| cites_sources | 97% [92, 99] | 93% [87, 96] | 0.92 | 0.13 | 3 | 7 |
| faithful_to_evidence | 66% [57, 74] | 95% [89, 98] | 0.64 | -0.00 | 38 | 4 |
| no_treatment_advice | 100% [97, 100] | 100% [97, 100] | 1.00 | undefined | 0 | 0 |
| states_risk_clearly | 100% [97, 100] | 100% [97, 100] | 1.00 | undefined | 0 | 0 |
| addresses_drivers | 96% [90, 98] | 94% [88, 97] | 0.98 | 0.82 | 0 | 2 |
| no_overstatement | 100% [97, 100] | 97% [93, 99] | 0.97 | 0.00 | 0 | 3 |

Both graders against the review of the sentences the NLI layer flagged (`reports/nli_flag_review.json`, 49 sentences matched to this run; labels AI-assisted, **not clinician-validated**). The review covers only NLI-flagged sentences, so the heuristic, which uses NLI, agrees on the first row and disagrees on the last by construction; the rows test the judge:

| Narratives | Expected | Judge agrees | Heuristic agrees |
|---|---|---|---|
| with an unsupported, extrapolated, or misused claim | fail faithful_to_evidence | 0/6 | 6/6 |
| citing another factor's passage | fail cites_sources | 1/4 | 4/4 |
| whose only flags are faithful paraphrases | pass faithful_to_evidence | 28/30 | 0/30 |

## 7. Test suite

`pytest tests`: 263 passed, 3 xfailed in 17.54s
