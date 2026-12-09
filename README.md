# ClinIQ

[![CI](https://github.com/rizz045/cliniq/actions/workflows/ci.yml/badge.svg)](https://github.com/rizz045/cliniq/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Demo](https://img.shields.io/badge/demo-GitHub%20Pages-2ea44f)](https://rizz045.github.io/cliniq/)

Explainable 30-day readmission risk for patients with diabetes. A calibrated
gradient-boosted model scores each discharge, and SHAP identifies what drove
the score. An LLM explains those drivers in structured JSON, where every
sentence cites a retrieved passage by ID. Guardrails check the structure,
the citations, and the numbers, and a local NLI model checks that each
sentence is entailed by the passage it cites. Failures are retried once
with the problems listed, then flagged for clinician review.

**[Try the demo](https://rizz045.github.io/cliniq/)**: real API responses for
10 test-set patients, precomputed with `gpt-oss-20b` on Groq, in the same UI
that `make serve` runs live. 7 of the 10 LLM explanations passed every
guardrail; the other 3 show what a flag for clinician review looks like.

[![The demo UI: calibrated risk against the base rate, a gpt-oss-20b explanation where each sentence carries its citation and NLI entailment score, and the guardrail checks](docs/screenshot.png)](https://rizz045.github.io/cliniq/?sample=6&run)

```
patient record --> LightGBM + isotonic calibration --> risk score + outreach flag
                              |
                              v
                     SHAP top-3 drivers --> relevance-gated retrieval (BM25, cited corpus)
                                                        |
                                                        v
                     LLM (gpt-oss / Qwen on Groq, or any OpenAI-compatible API) --> JSON: sentences + chunk IDs
                                                        |
                                                        v
          guardrails: schema + citation IDs + numbers + no treatment advice
                      + lexical overlap + NLI entailment (DeBERTa-v3, local)
                                                        |
                         failed --> retry once with the specific problems --> flag for review
                                                        |
                                                        v
                     citations rendered from chunk metadata --> API + demo UI
```

Run the live app, with editable patients, locally with `make serve` (Quickstart below).

## Example output

Template provider (offline, no key):

```
Patient enc_207526128
Calibrated risk: 15.0% | Grounded: True | Entailment: passed | Provider: template

Estimated 30-day readmission risk: 15.0% (cohort base rate: 11.3%).

Contributing factor -- discharge_disposition_id_label = Discharged/transferred to SNF:
  No directly relevant passage was retrieved for this factor.

Contributing factor -- number_inpatient = 1:
  "A hospital discharge within the 90 days before the index admission was associated with
  76% higher odds of readmission (OR 1.76, 95% CI 1.64-1.89) ..." (Karunakaran A, Zhao H, Rubin DJ, 2018)

Contributing factor -- medical_specialty = Other:
  No directly relevant passage was retrieved for this factor.
```

When the corpus has no evidence for a driver, the model is not asked about
it, and the narrative says so rather than citing something adjacent.

`gpt-oss-120b` on Groq, first try, passed every guardrail (from
`reports/llm_eval_records.json`). The model wrote the sentences and chose
the chunk IDs; the system rendered the citations and the disclaimer:

```
The patient's 30-day readmission risk is 9.4%, which is lower than the cohort base rate of 11.3%.

Contributing factor -- diag_1_group = Circulatory:
  Heart failure, a circulatory diagnosis, has been associated with higher odds of 30-day
  readmission (OR 1.81). (Soh JGS, Wong WP, Mukhopadhyay A, et al., 2020)

Contributing factor -- insulin = Down:
  Insulin therapy has been associated with higher odds of readmission (OR 1.45).
  (Soh JGS, Wong WP, Mukhopadhyay A, et al., 2020)

Contributing factor -- time_in_hospital = 6:
  Longer hospital length of stay is associated with higher odds of readmission
  (OR 1.14 per log-unit increase). (Karunakaran A, Zhao H, Rubin DJ, 2018)
```

## Results

Test set: 14,867 encounters from 10,567 patients, never seen in training or
calibration. Risk-model CIs come from a patient-level bootstrap. The full
report is in [`reports/eval_report.md`](reports/eval_report.md).

| Component | Metric | Result |
|---|---|---|
| Risk model | AUROC | 0.667 [0.652, 0.682] |
| | AUPRC (base rate 11.0%) | 0.211 [0.189, 0.233] |
| | Brier skill score vs. base-rate predictor | 0.041 |
| | Readmissions reached when contacting the top 20% | 36.8% at 20.2% precision |
| Fairness | Gender demographic parity difference | 0.018 |
| | AUROC, ages 50-60 vs. 80-90 | 0.711 [0.668, 0.750] vs. 0.609 [0.576, 0.644] |
| Guardrails | Perturbed claims caught by lexical overlap alone (193 claims) | 0% [0, 2] |
| | True claims rejected by NLI against whole passages | 42.7% [33, 53] |
| | Deployed guardrail: perturbed claims caught / true claims rejected | **97.9% [95, 99] / 0% [0, 4]** |
| Retrieval | Curated, 20 queries: BM25 MRR / Recall@5 | 0.814 / 0.825 |
| | MedCPT MRR, title + text vs. text only | 0.619 (p = 0.005 vs. BM25) vs. 0.779 |
| | Expanded, 60 queries over 1,159 passages: nDCG@10, BM25 vs. BM25 + MedCPT hybrid | 0.484 [0.447, 0.521] vs. **0.634 [0.596, 0.673]** |
| Generation | Template baseline, 60 patients: passed all guardrails | 100% (by construction) |
| | 3 open-weight LLMs on Groq, 40 patients each: passed every guardrail (after at most one retry) | gpt-oss-20b 50% [35, 65], gpt-oss-120b 62% [47, 76], qwen3.8-27b 65% [50, 78] |
| | Of the 49 sentences NLI flagged in their output, faithful paraphrases (AI-assisted review) | 36 (73%); 2 were genuinely unsupported |
| | Passed, not counting those paraphrase flags | 58% [42, 71], **95% [83, 99]**, 90% [77, 96] |
| | LLM judge (self-hosted Qwen3-14B): wrong verdicts on the 3 criteria code checks exactly | 4.9% of 471; more than doubled (12.7%) by rewriting one note in the prompt |
| | Narratives with a claim its cited passages do not support (AI-assisted review of NLI's flags) that the LLM judge failed | **0 of 6** |
| Tests | `pytest` | 263 passed, 3 expected failures (known lexical-layer gaps) |

What the numbers say:

- **Synthetic tests overstated the entailment check; real LLM output
  exposed it.** The NLI layer rejected no true claims in the perturbation
  benchmark, but those controls were copied verbatim. On real model output
  it flagged 13% of sentences, and a review of each one against its
  passage (AI-assisted, not clinician-validated) found 36 of 49 were
  faithful paraphrases, 29 of them restating just two
  passages ("X was weaker than Y" restated as "Y was stronger than X"; a
  list restated as "heart failure is among..."). The first run also had a
  bug: models put chunk IDs and author strings inside the sentence text,
  which alone dropped supported sentences from ~1.0 to ~0.0 entailment.
  Stripping that markup fixed 25 of 67 flags and broke none. See
  ARCHITECTURE.md, "On real LLM output".
- **Model size shows up in protocol compliance, not prose.** Not counting
  the paraphrase flags, `gpt-oss-120b` passes 95% of narratives and
  `gpt-oss-20b` 58% (non-overlapping CIs): the smaller model drops driver
  names, skips drivers, cites passages retrieved for a different driver, and
  returned invalid JSON three times. Only two sentences across all three
  models stated something their passages do not support. Every review label
  is in `reports/nli_flag_review.json` for checking.
- **The LLM judge is not a safety check here.** The self-hosted
  Qwen3-14B judge passed 95% of narratives on faithfulness, including all 6
  in which the review of NLI's flags found a claim its cited passages do
  not support. On the three criteria the code checks exactly, 4.9% of its
  verdicts were wrong, and rewriting one note in its prompt more than
  doubled that rate. Its scores rank the template baseline, which passes by
  construction, below two of the models, so they are not used to compare
  models. Before the run it caught 7 of 8 planted errors: like the NLI
  layer, it looked better on synthetic errors than on real ones. See
  ARCHITECTURE.md, "The judge, measured".
- **Dense retrieval helps at scale, not for the first hit.** On 1,159
  passages, the BM25 + MedCPT hybrid ranks relevant passages much higher
  overall (nDCG@10 +0.15, non-overlapping CIs), but BM25's first result is
  already relevant for most queries (MRR 0.951 vs. 0.942). These relevance
  labels come from a self-hosted Qwen3-14B and are not human-validated.
- **Word overlap is not a groundedness check.** On claims built by negating,
  flipping, or altering real passages, lexical overlap caught nothing. A
  local NLI model catches them, but scored naively it also rejected 42.7% of
  true sentences copied from abstracts. Three fixes found by the benchmark
  (sentence windows, claim splitting, a relevance rule for windows) plus an
  exact-number check bring that to 97.9% caught with no true claims
  rejected. See ARCHITECTURE.md, "Testing the guardrail itself".
- **Biomedical embeddings are not automatically better.** On the curated
  passages, nothing beats BM25, and MedCPT with titles is significantly
  worse: passages from the same source share a title, so their embeddings
  collapse together. Text-only encoding recovers most of the gap.
- **Moderate discrimination, typical of this dataset.** Structured
  encounter data carries limited signal for 30-day readmission, and models
  on this dataset commonly report AUROC in the mid-0.6s. The
  logistic-regression baseline trained alongside the model reaches 0.656,
  so gradient boosting adds about 0.01.
- **Discrimination degrades with age.** Patients aged 80-90 get
  significantly worse ranking than middle-aged patients (non-overlapping
  CIs), on large groups. Patients under 20 cannot be evaluated at all (133
  test encounters, 3 readmissions), so the agent marks them out of scope.
- **Calibration is necessary, not a headline.** The class-weighted model's
  raw scores have a Brier score of 0.219. Calibration brings that to 0.094,
  but predicting the base rate for everyone already scores 0.098, so the
  Brier skill score (0.041) is the meaningful summary.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if needed.

```bash
git clone https://github.com/rizz045/cliniq.git && cd cliniq
make setup      # dependencies (incl. CPU-only torch for local models) + pre-commit hooks
make models     # download the NLI guardrail model (~740 MB, once)
make pipeline   # download data -> train -> fairness audit -> corpus -> offline evals
make demo       # run the agent on two sample patients
make serve      # API + demo UI at http://127.0.0.1:8000
```

`make pipeline` downloads the dataset from the UCI repository and verifies
its SHA-256 checksum. No data or model files are stored in this repo. Run
`make help` to list every target.

### Evaluating real LLMs

```bash
cp .env.example .env   # then set GROQ_API_KEY (free at console.groq.com/keys)
make smoke             # key, model availability, accepted parameters
make llm-eval-dry      # token and cost estimate, no API calls
make results           # LLM eval + relevance labels + full report
```

The reported numbers come from the `hybrid` profile
(`CLINIQ_EVAL_PROFILE=hybrid`): the three models generate on Groq's free
plan, and a self-hosted Qwen3-14B (Ollama on an RTX 3060 12 GB, reached over
Tailscale via `OLLAMA_HOST`) does the bulk grading work: the rubric judge
and the retrieval relevance labels. That finishes in about 75 minutes at
$0 instead of three days of Groq quotas, and the judge never grades its own
outputs. The Ollama server needs `OLLAMA_CONTEXT_LENGTH=8192`; `make smoke`
checks it, and the provider stops rather than grade a truncated prompt.

The Groq-only profile (`[profiles.groq]`) needs nothing but the free key.
It evaluates the same three models on 40 patients with `gpt-oss-120b` as
judge, and labels the expanded retrieval benchmark with `gpt-oss-20b`. The free plan's daily token limits spread this
over about three days: each `make results` does what the day's quota
allows, stops cleanly, marks the report incomplete, and lists what is
pending. Every response is cached, so the next run replays finished work at
no cost and continues. With `XAI_API_KEY` instead, the `xai` profile
evaluates three Grok models on 60 patients in one go, capped at $10
(`CLINIQ_BUDGET_USD`).

### Using an LLM in the agent and demo

The agent defaults to a deterministic template provider that needs no key.
To generate narratives with a model, set `CLINIQ_LLM_PROVIDER` and the
provider's key:

| Provider | `CLINIQ_LLM_PROVIDER` | Key |
|---|---|---|
| Groq | `groq` | `GROQ_API_KEY` |
| xAI (Grok) | `xai` | `XAI_API_KEY` |
| OpenAI | `openai` | `OPENAI_API_KEY` |
| Ollama (local) | `ollama` | none (`OLLAMA_HOST` optional) |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` |

`CLINIQ_LLM_MODEL` picks the model. xAI, Groq, OpenAI, and Ollama share one
OpenAI-compatible client.

### Docker, Hugging Face Spaces, and the static demo

```bash
make docker-build && make docker-run            # http://127.0.0.1:7860
make deploy-space SPACE=<hf-user>/cliniq LLM=1  # needs HF_TOKEN in .env and Hugging Face PRO
make static-demo                                # rebuild docs/, which GitHub Pages serves
```

The image (about 4 GB) runs the pipeline at build time and bakes in the NLI model. The
deployed demo caps LLM spend per day (`CLINIQ_DEMO_DAILY_BUDGET_USD`,
default $1) and rate-limits each client. Hosting a Docker Space on free
hardware requires a Hugging Face PRO subscription (as of December 2026), so
the public demo is static instead. `make static-demo` runs the API
in-process on the 10 demo patients and saves each response as returned. If
an LLM call falls back to the template, it retries and then fails rather
than publish a template narrative as the LLM's.

## Project layout

```
src/cliniq/
  config.py               paths, settings, .env loading
  data_prep.py            download + verify data, clean, patient-level split
  risk_model.py           LightGBM, isotonic calibration, outreach threshold, SHAP
  metrics.py              bootstrap CIs, capacity threshold, operating points
  fairness_audit.py       per-group AUROC (with CIs) and outreach equity
  rag/                    curated corpus, PubMed corpus builder, BM25 / dense / hybrid retrievers
  llm/providers.py        template / OpenAI-compatible (xAI, Groq, OpenAI, Ollama) / Anthropic
  llm/runtime.py          model registry, response cache, cost accounting, budget cap
  guardrails/             structured validator, lexical overlap, NLI entailment
  agent/clinical_agent.py orchestration, relevance gate, retry, rendering
  api/                    FastAPI service and demo UI
configs/llm.toml          providers, models, prices, eval profiles
evals/                    guardrail, retrieval, generation and LLM evals, judge, report builder
tests/unit/               fast tests, no trained artifacts or network
tests/integration/        safety regressions, eval pipeline, and API against the trained model
data/corpus/              curated sources (7 sources, 30 passages), frozen PubMed PMIDs
reports/                  generated metrics, figures, eval_report.md
scripts/                  Hugging Face Space deploy, static demo build
docs/                     static demo for GitHub Pages (generated by `make static-demo`)
```

Design decisions and their trade-offs are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Development

```bash
make test        # all tests (integration tests skip until `make pipeline` has run)
make test-unit   # fast tests only
make lint        # ruff + format check + mypy
make format
```

CI (GitHub Actions) runs lint, type checks, and unit tests on every push.
A second job runs the full offline pipeline from a clean checkout plus the
integration suite. A third installs the NLI model and runs the real-model
tests and the guardrail benchmark. Unit tests enforce a retrieval-quality
floor (BM25 MRR >= 0.75). Tests always use the template provider, so they
cannot call a paid API. Pre-commit hooks block data, model files, and API
keys from being committed.

## Limitations

- **No human validation of the LLM evaluation.** The judge's grades, the
  expanded benchmark's relevance labels, and the review of NLI flags are
  model or AI-assisted judgments; agreement between graders is consistency,
  not accuracy. The judge (Qwen3-14B, thinking off) is smaller than the
  models it grades and shares a family with one of them.
- **The entailment check has known misses and false flags.** On the
  perturbation benchmark, it missed an entity swapped inside a
  parenthetical. On real output it rejects faithful paraphrases (36 of 49
  flags, by AI-assisted review), so faithful narratives go to review.
- **The agent cites only the 30 curated passages**, so many drivers have no
  evidence. The 1,159-passage PubMed corpus is used for benchmarking
  retrieval, not yet as agent evidence.
- **The lexical layer** still cannot detect negation, short sentences, or
  drugs outside the training data on its own (strict `xfail` tests); the
  other layers cover these cases.
- All results are retrospective, on data from 1999-2008. There is no
  prospective validation and no drift monitoring beyond the API's
  `/metrics`. The validation split is used both for early stopping and for
  fitting the calibrator.

## Data and attribution

[Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008),
UCI Machine Learning Repository, CC BY 4.0. Strack B, DeShazo JP, Gennings C,
et al. "Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis
of 70,000 Clinical Database Patient Records." *BioMed Research
International*, 2014. Curated corpus sources are cited individually in
[`data/corpus/sources.json`](data/corpus/sources.json). The expanded corpus
uses abstracts from PubMed via NCBI E-utilities; they are fetched locally
and not redistributed. Models: `cross-encoder/nli-deberta-v3-base`,
`ncbi/MedCPT-Query-Encoder` and `ncbi/MedCPT-Article-Encoder`,
`BAAI/bge-small-en-v1.5`.

## License

The code is MIT-licensed (see [LICENSE](LICENSE)). The dataset, the quoted
passages in `data/corpus/sources.json`, and the models keep their own terms,
listed under Data and attribution.

## Disclaimer

A research and portfolio project, not a validated clinical tool. Do not use
it to inform clinical or care-management decisions.
