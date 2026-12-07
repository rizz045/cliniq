# Architecture and design decisions

ClinIQ has three layers. The **risk model** has to be right: a calibrated,
explainable, fairness-audited classifier that ranks discharges for
outreach. The **reasoning layer** makes the score usable: an LLM turns the
model's top drivers into a short narrative in which every sentence cites a
retrieved passage. The **guardrail layer** decides whether that narrative
may be shown: it validates the structure, the citations, and the numbers,
and checks with a local NLI model that each sentence is actually entailed
by the passage it cites. Most of the interesting engineering sits at the
seams: SHAP driver -> retrieval query -> structured citations -> entailment.

## Contents

1. [System overview](#system-overview)
2. [Data](#data)
3. [Risk model](#risk-model)
4. [Fairness audit](#fairness-audit)
5. [Evidence corpus and retrieval](#evidence-corpus-and-retrieval)
6. [Agent and relevance gate](#agent-and-relevance-gate)
7. [Structured citations](#structured-citations)
8. [Guardrails](#guardrails)
9. [LLM providers](#llm-providers)
10. [Evaluation and testing](#evaluation-and-testing)
11. [Serving](#serving)
12. [Limitations and next steps](#limitations-and-next-steps)

## System overview

```
UCI dataset 296 (101,766 encounters)
        |  cliniq.data_prep: download + checksum, clean, patient-level split
        v
train / val / test parquet --> cliniq.risk_model: LightGBM -> isotonic calibration
                                    |       -> outreach threshold (val) -> SHAP
                                    v
                         models/ (model, calibrator, schema, metadata)
                                    |
             +----------------------+------------------------+
             v                                               v
 cliniq.fairness_audit                       ClinicalReasoningAgent.assess()
 per-group AUROC + CIs,                        1. predict + calibrate
 outreach equity                               2. top-3 SHAP drivers
                                               3. retrieve evidence per driver (relevance gate)
                                               4. LLM -> JSON: risk summary + sentences citing chunk IDs
                                               5. guardrails: structure, citations, numbers, directives,
                                                  lexical overlap, NLI entailment
                                               6. failed -> retry once with the problems listed -> flag
                                               7. render citations from chunk metadata
                                                      |
                                                      v
                                    cliniq.api (FastAPI + demo UI), review queue, metrics
```

`assess()` runs per patient at request time. Training, calibration, the
audit, and every evaluation run offline.

## Data

**Diabetes 130-US Hospitals, 1999-2008** (UCI 296; Strack et al., 2014; CC
BY 4.0): 101,766 inpatient encounters from 70,439 patients across 130 US
hospitals. The label is readmission within 30 days (`readmitted == "<30"`).

`data_prep.py` downloads the official UCI archive and verifies SHA-256
checksums of both files before use. Decisions:

- **Patient-level split (70/15/15).** 23% of test patients have more than one
  encounter. Splitting by encounter would put the same patient in train and
  test and inflate results.
- **race and gender are excluded from features** but kept for the audit.
  This guards against disparate treatment, not disparate impact, which is
  what the audit measures. Age enters only as a numeric midpoint.
- **weight (~97% missing) and payer_code are dropped.** payer_code is also an
  insurance-status proxy that should not drive a risk score.
- **Expired and hospice discharges are removed** (1,652 encounters):
  readmission is undefined for them.
- **ICD-9 codes are collapsed into the Strack et al. diagnosis groups** rather
  than ~700 sparse raw codes. medical_specialty keeps its top 15 values.
- **Categoricals stay pandas `category`** for LightGBM's native handling, and
  the exact category lists are persisted so single-row inference frames get
  the same integer codes as training.

Result: 100,114 encounters, 30 features (9 numeric, 21 categorical). Splits:
69,968 / 15,279 / 14,867 with readmission rates 11.3% / 11.9% / 11.0%.

## Risk model

LightGBM (`class_weight="balanced"`, early stopping on validation AUROC),
then isotonic regression fit on the validation split's raw scores. Isotonic
is fit directly rather than through `CalibratedClassifierCV(cv="prefit")`,
whose prefit semantics have changed across scikit-learn versions.

Test results (95% CIs from a patient-level cluster bootstrap, 500
replicates):

| Metric | Value |
|---|---|
| AUROC | 0.667 [0.652, 0.682] |
| AUPRC (base rate 11.0%) | 0.211 [0.189, 0.233] |
| Logistic-regression baseline AUROC | 0.656 |
| Brier score, raw → calibrated | 0.219 → 0.094 |
| Brier skill score vs. base-rate predictor | 0.041 |

Two of these need context:

- **Brier score.** The raw 0.219 is inflated by class weighting. Predicting
  the 11% base rate for everyone scores 0.098, so the useful figure is the
  skill score: the calibrated model is about 4% better than that
  reference. Calibration is still necessary, because it is what makes "15%"
  mean 15%. It is not, by itself, evidence of predictive power.
- **Bootstrap by patient.** Encounters from the same patient are correlated,
  so CIs resample patients and weight their encounters, rather than
  resampling rows.

### Outreach threshold

A care-management team can contact only a fixed share of discharges, so the
model is evaluated by what it catches at a capacity, not by accuracy at
0.5:

| Contact top | Patients | Readmissions reached | Precision |
|---|---|---|---|
| 10% | 1,486 | 22.5% | 24.7% |
| 20% | 2,973 | 36.8% | 20.2% |
| 30% | 4,460 | 49.8% | 18.2% |

The deployed flag needs one threshold, chosen on validation data, not test.
The obvious implementation, `np.quantile(calibrated, 0.8)` applied with `>=`,
flags **25.7%** of patients. Isotonic output is a step function with about
50 distinct values, so every patient tied at the boundary step is swept in.
A capacity-respecting cut on the same calibrated scores swings the other
way and flags only 15.2%.

The fix is to rank on the raw model score. Isotonic calibration is
monotone, so the ranking is identical, but the raw score is continuous. The
cut flags 20.0% on validation and 18.7% on test, reaching 34.6% of test
readmissions at 20.3% precision. The calibrated probability is still what is
reported to users. The same reasoning is why AUROC and AUPRC are computed on
the raw score: tied calibrated scores slightly understate ranking quality.

### Explanations

One `shap.TreeExplainer` produces both the global summary plot
(`reports/figures/shap_summary.png`) and each patient's top-3 drivers, so a
per-patient explanation uses the same mechanism a model reviewer inspects.

## Fairness audit

`fairness_audit.py` measures, per race, gender, and age band on the test
set: AUROC with a patient-level bootstrap CI, plus selection rate, recall,
and false-negative rate at the deployed threshold. Summary scalars
(fairlearn's demographic parity and equalized odds differences) use only
groups with at least 100 encounters and 20 readmissions.

That minimum matters. The scalars are max-minus-min across groups, so one
tiny group dominates them. A single `Unknown/Invalid` gender record (n=1,
selection rate 0) moves the gender demographic parity difference from 0.018
to 0.196. Groups below the minimum are still reported, with CIs, just not
folded into the summary.

Findings:

| Attribute | Demographic parity diff | Equalized odds diff | AUROC range (included groups) |
|---|---|---|---|
| race | 0.106 | 0.195 | 0.634 - 0.738 |
| gender | 0.018 | 0.023 | 0.663 - 0.669 |
| age band | 0.071 | 0.250 | 0.579 - 0.713 |

- **Age is the clearest effect.** AUROC falls from 0.711 [0.668, 0.750] for
  ages 50-60 to 0.609 [0.576, 0.644] for 80-90 (n=2,408), and 0.579 [0.491,
  0.663] for 90-100. The intervals for 50-60 and 80-90 do not overlap.
  Ranking quality is worst for the oldest patients, who have the highest
  readmission rates.
- **Under-20s cannot be evaluated.** The 0-10 and 10-20 bands have 133 test
  encounters and 3 readmissions between them. Their point AUROC (0.281) is
  meaningless at that size. The right response is a scope rule ("not
  validated for patients under 20"), not a fairness correction.
- **Gender shows no material gap.** Race shows wider AUROC spread, mostly in
  smaller groups with wide intervals.

**Enforced scope rule.** Since the under-20 bands cannot be evaluated, the
agent marks those patients `in_scope=False` with an explanation
(`MIN_VALIDATED_AGE` in `config.py`); the API and UI show it.

## Evidence corpus and retrieval

`data/corpus/sources.json` holds 7 sources (CMS HRRP policy, five
peer-reviewed studies, one meta-analysis), distilled into 30 single-claim
passages. Each passage carries author, year, and URL, so every sentence the
agent writes can be attributed. A small curated corpus was chosen over a
bulk crawl: for clinical grounding, provenance per passage matters more than
volume.

| source_id | First author, year | Venue |
|---|---|---|
| cms_hrrp | CMS, 2024 | HRRP policy page |
| karunakaran_2018 | Karunakaran A, 2018 | Medical Care |
| wei_2013 | Wei NJ, 2013 | Diabetic Medicine |
| drc_2016_e000160 | Emons MF, 2016 | BMJ Open Diabetes Research & Care |
| drc_meta_2020_e001227 | Soh JGS, 2020 | BMJ Open Diabetes Research & Care (meta-analysis) |
| singapore_2023 | Soh JGS, 2023 | Scientific Reports |
| engagement_2013 | Ronksley PE, 2013 | BMC Health Services Research |

**Retrieval** is BM25 (`rank_bm25`), with TF-IDF cosine as a baseline.
Tokenisation lowercases text, drops stopwords, and strips a trailing plural
"s". On a 20-query hand-labeled golden set: BM25 MRR 0.814, Recall@3 0.800,
Recall@5 0.825; TF-IDF MRR 0.797.

What the golden set showed:

- **Stopword filtering is essential** on single-sentence chunks, where an
  incidental "is" or "to" can outweigh one real content-word match.
- **The plural stripper costs MRR** (0.848 without it, 0.814 with it). It
  turns "comorbidities" into "comorbiditie", which no longer matches
  "comorbidity". It is kept as a bet on a larger corpus but should be
- **Vocabulary mismatch defeats lexical retrieval.** "Which medical
  conditions are tracked by the hospital readmissions reduction program"
  ranks its answer 30th of 30: the passage lists condition names and shares
  no terms with the question. That is the concrete case for dense
  retrieval, which the next section benchmarks.

### Retrieval at scale

Thirty passages are too few for ranking quality to matter much, so
retrieval is also benchmarked on an **expanded corpus**: the 30 curated
passages plus PubMed abstracts fetched with NCBI E-utilities
(`cliniq.rag.pubmed`). One query per risk-factor topic (14 topics, 25
results each) gives 269 PMIDs, frozen to `data/corpus/pubmed_pmids.json` so
the corpus is reproducible as PubMed's index changes. Each labeled abstract
section becomes a passage: 268 abstracts, 1,129 passages, 1,159 in total.
Abstract text is re-fetched rather than committed, as with the UCI data.

Methods, all behind the same `.search()` interface:

| Method | What it is |
|---|---|
| `bm25`, `tfidf` | lexical, as above |
| `dense_bge_small` | BAAI/bge-small-en-v1.5, a general-domain encoder |
| `dense_medcpt_title` | MedCPT (NCBI) biomedical dual encoder, documents encoded as title + text (its canonical input) |
| `dense_medcpt_text` | MedCPT, passage text only |
| `hybrid_bm25_medcpt` | reciprocal rank fusion (k=60) of BM25 and text-only MedCPT |

Document embeddings are cached per (encoder settings, corpus content).

**Benchmark A, curated** (20 queries, 30 passages, original labels; 95%
bootstrap CIs over queries, paired bootstrap against BM25):

| Method | mrr | recall@5 | ndcg@10 | Δ MRR vs BM25 (p) |
|---|---|---|---|---|
| bm25 | 0.814 [0.656, 0.952] | 0.825 [0.675, 0.950] | 0.787 [0.632, 0.922] | baseline |
| tfidf | 0.797 [0.645, 0.928] | 0.825 [0.675, 0.950] | 0.772 [0.622, 0.903] | -0.018 (p=0.579) |
| dense_bge_small | 0.800 [0.645, 0.952] | 0.775 [0.600, 0.925] | 0.785 [0.651, 0.913] | -0.014 (p=0.849) |
| dense_medcpt_title | 0.619 [0.454, 0.777] | 0.825 [0.675, 0.950] | 0.666 [0.545, 0.781] | -0.196 (p=0.005) |
| dense_medcpt_text | 0.779 [0.617, 0.925] | 0.775 [0.600, 0.925] | 0.761 [0.605, 0.902] | -0.035 (p=0.540) |
| hybrid_bm25_medcpt | 0.805 [0.661, 0.929] | 0.825 [0.675, 0.950] | 0.771 [0.621, 0.901] | -0.009 (p=0.843) |

Two findings. First, on 30 short passages written against these exact
queries, nothing beats BM25: the differences for bge-small, text-only
MedCPT, and the hybrid are within noise. Second, **adding the title made
MedCPT significantly worse** (MRR 0.619 vs 0.779 text-only). Passages that
come from the same source share its title, so their title + text
embeddings are near-duplicates and the encoder cannot rank between them.
The canonical MedCPT input assumes one passage per article; for
sub-document chunks, text only is the better choice. (An early run showed
identical numbers for both variants because the embedding cache key
ignored the encoder settings; the key now includes them.)

**Benchmark B, expanded** (60 queries: the 20 originals plus 40 covering
every risk-factor topic, over 1,159 passages). Relevance is graded 0/1/2 by
an LLM judge over a TREC-style pool of every method's top 10
(`evals/label_relevance.py`; the response schema restricts each grade to
the IDs in its batch). These labels are model judgments and are **not
human-validated**. As a consistency check, the meta file reports how many
of the original 20-query labels the judge recovers. The hybrid's dense half
was chosen on benchmark A, which shares 20 queries with B.

The labels come from Qwen3-14B (Q4_K_M) self-hosted on an RTX 3060
(`hybrid` profile): 1,984 judged pairs, none left ungraded, 20.3 relevant
passages per query on average (grades 0/1/2: 38% / 44% / 18%). They recover
every original 20-query label; the judge also marks 41 curated passages
relevant that the original single-label set did not.

| Method | MRR | nDCG@10 | Recall@10 | Δ MRR vs BM25 (p) |
|---|---|---|---|---|
| bm25 | 0.951 [0.903, 0.989] | 0.484 [0.447, 0.521] | 0.322 [0.287, 0.357] | baseline |
| tfidf | 0.843 [0.770, 0.911] | 0.462 [0.422, 0.504] | 0.319 [0.285, 0.356] | -0.108 (p=0.002) |
| dense_bge_small | 0.911 [0.844, 0.970] | 0.584 [0.530, 0.633] | 0.358 [0.327, 0.389] | -0.040 (p=0.266) |
| dense_medcpt_title | 0.878 [0.798, 0.945] | 0.596 [0.535, 0.659] | 0.378 [0.335, 0.425] | -0.073 (p=0.054) |
| dense_medcpt_text | 0.831 [0.750, 0.905] | 0.580 [0.525, 0.634] | 0.368 [0.338, 0.399] | -0.120 (p=0.002) |
| hybrid_bm25_medcpt | 0.942 [0.887, 0.987] | **0.634 [0.596, 0.673]** | **0.390 [0.362, 0.418]** | -0.009 (p=0.701) |

At scale the picture changes. Every dense method and the hybrid beat BM25
on nDCG@10, the hybrid by 0.15 with non-overlapping intervals: with ~20
relevant passages per query, ranking the second through tenth results well
matters, and lexical matching alone does not. The first hit is a different
story: BM25's top result is already relevant for almost every query (MRR
0.951), so dense retrieval alone loses MRR, and only the hybrid keeps it.
The title-collapse effect from benchmark A is gone (PubMed abstracts mostly
have their own titles), and MedCPT with titles is now the best single dense
method. Caveats: the pool is built from these six methods, so a method
outside it would be judged against incomplete labels, and the labels are
one model's judgments.

**The agent still uses the curated corpus with BM25 and the relevance
gate.** Its 30 passages were each read and distilled by hand, while
abstract sections have not been vetted as clinical evidence, and with the
gate scanning every curated passage the ranking method barely changes which
evidence is picked. Using the expanded corpus in the agent would need
relevance checks that do not rely on hand-written keyword lists, plus
evidence-quality filtering; see the next steps.

## Agent and relevance gate

`ClinicalReasoningAgent.assess()` is a plain, explicit call sequence rather
than an agent framework: the steps are fixed, so the control flow should be
readable top to bottom. A framework would earn its place if the LLM had to
choose the next action, for example deciding whether more retrieval is
needed.

### A failure the groundedness check cannot catch

The groundedness check verifies that the narrative matches the retrieved
text. It cannot tell whether the retrieved text was right for the patient.
Two real cases:

1. A patient **discharged to a skilled nursing facility** was paired with
   evidence about patients who **left against medical advice**. Both are
   "discharge" passages, so BM25 ranked the AMA passage highly. The
   narrative quoted it faithfully and scored as fully grounded, but it was
   the wrong evidence.
2. A **Circulatory** diagnosis driver was explained with an age statistic.
   The relevant passage (heart failure as a top comorbidity predictor)
   ranked 17th of 30 for a query built from the bucket label, because
   "Circulatory" never appears in it.

**The fix is a per-feature relevance gate** (`retrieve_evidence`). A chunk
counts as evidence for a driver only if it contains a feature-specific
keyword, matched at word start, so that "age" does not match "percentage".
For discharge disposition and diagnosis group, the keywords depend on the
value: "Left AMA" requires AMA language, and "Circulatory" requires "heart
failure" or "cardiovascular". The gate fails closed. A feature or value with
no keyword list returns no evidence, and the narrative states that nothing
relevant was found. For gated features, the gate scans the whole ranked
corpus rather than a top-5 window: the keyword match guarantees relevance,
so widening the pool can only surface the right chunk, never admit a wrong
one.

The broader lesson: an always-green grounding metric can coexist with wrong
answers. Reading real outputs against real patients found these cases, and
each is now a regression test.

### Input handling

A patient record comes from upstream systems, so it is treated as
untrusted. Numeric fields are coerced, and non-numeric values become
missing. Categorical values outside the training vocabulary are nulled
before encoding. The caller-supplied patient ID is reduced to
`[A-Za-z0-9._-]{1,64}`. No free text from the record can reach the prompt.

### Retry semantics

On a failed check, the agent regenerates once. The retry prompt lists the
specific problems (an invalid citation ID, a wrong percentage, a sentence
the NLI model does not find entailed) and includes the previous answer, so
the model fixes what failed instead of rewriting blindly. A retry can fix
generation drift. It cannot fix a retrieval gap, which is why a result that
fails twice is returned with `grounded=False` for a caller to route to
human review rather than retried in a loop. If the output cannot be parsed
at all, the deterministic template narrative is shown instead, still
flagged. The template provider is never retried: it is deterministic.

## Structured citations

The LLM does not write prose. It returns JSON (`NARRATIVE_SCHEMA` in
`guardrails/structured.py`, sent as a strict `json_schema` response format
where the model supports it):

```json
{
  "risk_summary": "Estimated risk is 20.9%, about 1.8 times the 11.3% cohort base rate.",
  "drivers": [
    {"feature": "number_inpatient",
     "sentences": [{"text": "A discharge in the prior 90 days was associated with 76% higher odds of readmission.",
                    "citations": ["karunakaran_2018_1"]}]}
  ]
}
```

The design moves everything the model should not control out of its hands:

- **Drivers without evidence are never sent to the model.** The prompt lists
  only drivers with passages; the system writes "No directly relevant
  passage was retrieved for this factor" for the rest. A driver that has
  passages but that the model skipped fails validation, and the system
  writes "Passages were retrieved for this factor, but the generated
  explanation does not address it". An earlier version wrote the
  no-evidence line there too. That was false (5 of `gpt-oss-20b`'s 40
  narratives), and a reader can take it at face value: in one of them the
  LLM judge passed the skipped factor as "acceptable since no evidence was
  provided".
- **Citation strings are rendered by the system** from chunk metadata, so
  the model cannot invent an author or year. It can only choose among the
  chunk IDs it was shown.
- **The disclaimer is fixed text.**
- **Patient facts are given in plain English** (`describe_driver`: "The
  patient had 2 inpatient admissions in the year before this admission."),
  so a sentence may connect a finding to the patient's own value without
  that link counting as an invention.

`structured.validate()` then checks what the model does control: the JSON
matches the schema; every driver with evidence is addressed and no driver
without evidence is described; every sentence cites at least one passage,
and every cited ID belongs to that driver's own retrieved passages; every
percentage in the risk summary equals the model's risk or the base rate
(within rounding); and no sentence gives a treatment instruction or a dose.

## Guardrails

Four layers run on every call. None of them is a second call to the
generating LLM, which could fail the same way the first call did.

1. **Structure** (`guardrails/structured.py`): the checks above.
2. **Lexical overlap** (`guardrails/groundedness.py`): each sentence must
   share at least 40% of its content tokens with one of the passages it
   cites (plus the patient fact), and no known diabetes drug may be named
   that no retrieved passage mentions. Cheap and deterministic, but blind to
   polarity: "was **not** associated" overlaps as well as "was associated".
3. **Numbers** (`groundedness.unsupported_numbers`): every number in a
   sentence must appear in a cited passage or the patient fact.
4. **Entailment** (`guardrails/entailment.py`): a local NLI cross-encoder
   (`cross-encoder/nli-deberta-v3-base`, CPU) scores each sentence against
   its cited passages. Each sentence of the claim must be entailed
   (P >= 0.5, contradiction < 0.5) by the whole passage or by one relevant
   sentence of it; the next subsection explains each of those rules.

A narrative passes only if all four do. The three strict `xfail` tests in
`tests/unit/test_groundedness.py` still pin the lexical layer's gaps
(negation, out-of-lexicon drugs, short directives); integration tests show
the full guardrail catching each of them.

### Testing the guardrail itself

`evals/run_guardrail_eval.py` measures what each layer catches, with no API
key or human labels. From each passage it takes a true claim (its first
sentence, and for multi-sentence passages the whole passage) and makes one
deterministic perturbation per type: negation, direction flip, number
change, and entity swap. A layer *catches* a perturbed claim if it does not
mark it supported; it *false-flags* a control if it rejects the true claim.

| Case | n | Lexical | Numbers | NLI, whole passage | NLI, all windows | NLI, relevant windows | Deployed (all layers) |
|---|---|---|---|---|---|---|---|
| control (false flags) | 96 | 0.0% [0, 4] | 0.0% [0, 4] | 42.7% [33, 53] | 0.0% [0, 4] | 0.0% [0, 4] | 0.0% [0, 4] |
| negation | 63 | 0.0% [0, 6] | 0.0% [0, 6] | 100.0% [94, 100] | 95.2% [87, 98] | 96.8% [89, 99] | 96.8% [89, 99] |
| direction flip | 31 | 0.0% [0, 11] | 0.0% [0, 11] | 96.8% [84, 99] | 96.8% [84, 99] | 96.8% [84, 99] | 96.8% [84, 99] |
| number change | 59 | 0.0% [0, 6] | 100.0% [94, 100] | 93.2% [84, 97] | 91.5% [82, 96] | 93.2% [84, 97] | 100.0% [94, 100] |
| entity swap | 40 | 0.0% [0, 9] | 2.5% [0, 13] | 95.0% [84, 99] | 97.5% [87, 100] | 97.5% [87, 100] | 97.5% [87, 100] |
| all perturbations | 193 | 0.0% [0, 2] | 31.1% [25, 38] | 96.4% [93, 98] | 94.8% [91, 97] | 95.9% [92, 98] | 97.9% [95, 99] |

Lexical overlap catches none of these: every perturbation keeps almost all
of the original words. Each column to its right is a step the benchmark
forced:

- **NLI against the whole passage rejected 42.7% of true sentences.** A
  sentence copied from a multi-sentence passage often comes back *neutral*
  when the passage's other sentences hedge or change topic ("...the authors
  note these are retrospective associations, not proof of causation"). On
  long abstract sections this is the common case. The fix follows SummaC
  (Laban et al., 2022): also score against each single sentence of the
  passage, and keep the best window.
- **Windows opened a hole.** A two-sentence claim whose *first* sentence was
  negated passed, because the model judged the passage's *second* sentence
  alone to entail the whole claim (0.994). The claim is now split into
  sentences: each must find a supporting window, and the claim is only as
  strong as its weakest sentence. A unit test pins this case.
- **Windows let unrelated sentences "entail" a claim.** The model scored
  "The title and abstract of 6,502 records were initially screened" as
  entailed (0.94) by a sentence about HbA1c reductions. A single-sentence
  window is now eligible only if it shares at least 40% of the claim
  sentence's content words, the same rule as the lexical layer; whole
  passages are always eligible.
- **NLI is weak on numbers** ("90-day" vs "180-day", a changed odds ratio).
  The prompt already requires numbers to be kept exactly, so a deterministic
  check now requires every number in a sentence to appear in its cited
  passage or the patient fact. It catches every number change and flags no
  controls.

The deployed combination rejects no true claims and catches 97.9% of
perturbed ones (189 of 193). Of the four misses, two are generator
artifacts: "raise or lower" -> "raise or higher" still means the same, and a
negation that produced a garbled double negative. Two are real: "HbA1c"
swapped for "LDL cholesterol" inside a parenthetical, and "is not
recommended for all but low-risk patients". Two generator bugs were also
fixed along the way: a swap that left a true sentence ("COPD, pneumonia,
pneumonia"), and "more" -> "fewer", which produced an ungrammatical sentence
with the same meaning.

Controls copied from the passage are the easy case. How often NLI rejects a
*faithful paraphrase* written by an LLM is only visible in the generation
eval, which is where the next section comes from.

### On real LLM output

The first run of the generation eval (three models on Groq, 40 patients
each) passed only 52-65% of narratives, and NLI was the main reason. Reading
the flagged sentences against their passages showed two different problems.

**A bug: citation markup inside the sentence text.** Citations are a
separate JSON field, but the models sometimes also wrote them into the
text: `gpt-oss` as `【drc_2016_e000160_3】`, others as `[id]` or `(id)`,
and `gpt-oss-20b` copied the "(Ronksley PE, Ravani P, Sanmartin C, et al.,
2013)" string from the prompt. The marker alone broke entailment:
"Medicaid-insured patients also had elevated adjusted risk of readmission"
scores 0.998 against its passage, and 0.001 with `【drc_2016_e000160_3】`
appended. It also put raw IDs and doubled citations into the narrative the
user sees. `structured.clean_sentence_text` now strips IDs of retrieved
chunks and their author strings (unknown IDs stay, so an invented one still
fails) and normalizes typographic hyphens and spaces (`gpt-oss` writes
"30‑day" with U+2011). Re-scored offline on the same outputs, this cleared
25 of the 67 flagged sentences that had a valid citation and made none of
the 298 passing sentences fail. The re-run replayed every cached response;
only retries whose prompt changed were regenerated, so a few narratives
differ by sampling. The fixed run is the one reported.

**A limitation: NLI rejects faithful paraphrases.** In the fixed run NLI
flags 49 of 366 sentences (13%). Each was read against its cited passage
and labeled (`reports/nli_flag_review.json`; labels by an AI assistant,
not a clinician):

| Label | Sentences | Models |
|---|---|---|
| Faithful paraphrase (NLI false flag) | 36 | 120b: 16, Qwen: 13, 20b: 7 |
| Cites a passage retrieved for a different driver (a correct catch) | 6 | 20b |
| Mostly supported, adds an unsupported inference | 4 | 20b: 2, Qwen: 2 |
| Unsupported | 2 | Qwen |
| Restates a patient fact with an irrelevant citation | 1 | Qwen |

29 of the 36 false flags restate one of two passages. One is phrased as a
comparison ("age, gender, and race ... were consistently weaker predictors
than comorbidity burden, insulin therapy, and insurance status"), and
every model restates it the other way round ("insulin therapy was a
stronger predictor than age"), which DeBERTa-v3 scores between 0.02 and 0.36. The
other is a list ("HRRP measures currently cover acute myocardial infarction,
COPD, heart failure, ..."), restated as membership ("heart failure is
among the conditions covered by HRRP"): 0.001, while "HRRP measures cover
heart failure" scores 0.997. Attribution prefixes ("In the study by Wei et
al., ...") and sentences that combine two cited passages fail the same way;
the second because each passage is scored as a separate premise.

Not counting the 36 false flags, the pass rates are 58% [42, 71]
(`gpt-oss-20b`), 95% [83, 99] (`gpt-oss-120b`), and 90% [77, 96]
(`qwen3.8-27b`). The deployed numbers stay as measured: the guardrail is
the system, and a stricter-than-necessary check sends faithful narratives
to clinician review, which costs reviewer time but is the safe failure.
The fix is a better entailment judge on paraphrase (a larger NLI model, or
an LLM entailment check calibrated on the perturbation benchmark), not
rewording the two passages to suit this one.

The guardrail also has misses that no flag shows. A narrative that passed
every check linked "two inpatient admissions in the prior year" to a
passage about "a hospital discharge within the 90 days before the index
admission" (OR 1.76), and turned "heart failure" into "a primary diagnosis
in the circulatory group, such as heart failure". Both sentences are close
enough to their passages for NLI, with the patient fact in the premise, to
call them entailed. Catching that kind of over-generalization needs a check
that the patient fact matches the population the evidence describes.

## LLM providers

`llm/providers.py` keeps the original interface,
`generate(prompt, context) -> str`, and adds `complete()` and
`complete_json()`, which return text or parsed JSON plus token usage. One
class, `OpenAICompatibleProvider`, built on the official `openai` SDK, serves
xAI (`https://api.x.ai/v1`), Groq, OpenAI, and Ollama: they differ only in
base URL, key, and per-model capabilities. Claude uses the Anthropic SDK.
The deterministic `TemplateProvider` stays the default, so tests and CI
never need a key.

`configs/llm.toml` is the single source of truth for providers, model
capabilities (reasoning or not, strongest JSON mode, sampling parameters),
prices with an as-of date, and evaluation profiles. Around every call,
`llm/runtime.py` adds:

- **a response cache** keyed by a hash of the full request, so a re-run is
  free and deterministic, and a run stopped by a rate limit or the budget
  resumes where it left off;
- **usage and cost accounting**, including reasoning tokens (xAI reports
  them outside `completion_tokens`; both conventions are handled);
- **a spend cap** (`BudgetGuard`) that refuses a call whose estimated cost
  would cross the limit, persisted per profile so separate commands share
  one cap;
- **capability fallbacks**: if an endpoint rejects strict `json_schema`,
  `reasoning_effort`, or `max_tokens`, the provider steps down
  (json_object, then prompt-only JSON) and records it, and the smoke test
  reports every fallback.

**Provider limits.** The SDKs retry 429/5xx and connection errors with
backoff that honours Retry-After up to two minutes. The default eval
profile runs on Groq's free plan (30 requests and 8,000 tokens per minute,
200,000 tokens per day, per model), so the provider handles three more cases:

- a per-minute limit that outlasts the SDK's retries is waited out, up to
  `CLINIQ_RATE_LIMIT_MAX_WAIT_S` (300 s) per call;
- a daily quota, exhausted credits, or a longer wait raises `RateLimitStop`.
  The evals catch it (with the budget cap, it is a `StopRun`), skip the
  rest of that model's work, write a report marked incomplete with the
  pending work listed, and exit cleanly. Generation runs for every model
  before the judge pass, because each model has its own quota: a limit on
  one cannot discard another's finished work. The next run replays
  everything finished from the cache and continues;
- Groq validates JSON server-side and answers a malformed generation with
  `400 json_validate_failed`. That is the model failing, not the request,
  so the rejected text goes to the agent's parser and retry logic like any
  bad output instead of crashing the run or being mistaken for the endpoint
  rejecting `json_schema`. A `413` that reports the per-minute limit lowers
  `max_tokens` to fit and retries.

Provider error text includes account identifiers (Groq's organization ID),
so it is scrubbed before it is printed or written to a report.

**Self-hosted grading (`hybrid` profile).** Judging and relevance
labeling are most of the eval's tokens, and on Groq's free plan they alone
need two to three days of one model's quota. The `hybrid` profile keeps
generation on Groq and sends both grading jobs to Qwen3-14B (Q4_K_M,
10.3 GB) on an RTX 3060 12 GB, served by Ollama on another machine and
reached over Tailscale (`OLLAMA_HOST`). Tailscale's relay added 0.2-0.3 s
per call against 10-20 s of generation; the 126 relevance calls took 36
minutes and the 160 judge calls about 25. Ollama's OpenAI-compatible
endpoint differs from the hosted ones in ways that would silently change
results, so each is handled explicitly:

- **Context window.** The endpoint cannot set it per request and the
  server default (4,096) is smaller than the longest prompt plus its output
  budget; Ollama then truncates the prompt without an error. The server
  must run with `OLLAMA_CONTEXT_LENGTH=8192`. `make smoke` reads the loaded
  window from Ollama's native API and fails below 8,192, and the provider
  checks every prompt plus `max_tokens` against it and raises
  `ContextWindowError` (a clean stop) before caching anything.
- **Thinking.** Qwen3 thinks by default, about 30x the output tokens for
  the same answer. `"think": false` is ignored on this endpoint;
  `reasoning_effort: "none"` works and is set in the model's config.
- **Availability.** A switched-off machine never refuses the connection
  (over Tailscale the packets go nowhere), so the client uses a 10 s connect
  timeout, and an endpoint that stays unreachable through the SDK's retries
  raises `ProviderUnavailable`: the run stops cleanly in about a minute with
  a "re-run to resume" report. The message names the provider, not the
  address, because it is saved in the report.
- **Provenance.** Reports record the Ollama version, the model digest,
  parameter count, quantization, and context window, so the grader can be
  identified exactly (`self_hosted_models` in the report metadata).

The judge in this profile never grades its own outputs, unlike the
Groq-only profile's `gpt-oss-120b`. It is smaller than the models it grades
and shares a family with one of them (Qwen).

Before committing to it, a standalone check ran the model on the exact
prompts: 8 relevance batches containing 5 hand-labeled relevant passages
(all recovered, 100% valid JSON) and 10 judge narratives, 8 with a planted
error. It caught 7 of 8 planted errors and passed both clean narratives,
but missed one of two wrong risk numbers; numbers are checked
deterministically (`numeric_consistent`), not by the judge.

## Evaluation and testing

| Pillar | Where | What |
|---|---|---|
| Risk model | `cliniq.risk_model` | AUROC/AUPRC with CIs, Brier skill, operating points, LR baseline |
| Fairness | `cliniq.fairness_audit` | per-group AUROC with CIs, outreach equity |
| Guardrails | `evals/run_guardrail_eval.py` | detection and false-flag rates per layer on perturbed claims |
| Retrieval | `evals/run_retrieval_eval.py` | MRR, recall@k, nDCG@10 on benchmarks A and B, paired tests |
| Generation, offline | `evals/run_rag_evals.py` | template baseline through the full guardrail stack (CI) |
| Generation, LLMs | `evals/run_llm_eval.py` | 40 patients x 3 models on Groq (or 60 x 3 on xAI) + template, heuristic and LLM-judge rubric |
| Report | `evals/run_all.py` | consolidates everything into `reports/eval_report.md` |

**Generation eval.** The same test patients (one encounter per patient; 40
on the Groq and hybrid profiles, 60 on xAI) go through the full agent once
per model. Reported per model: first-try and after-retry pass rates,
structured-output validity, numeric consistency, the share of sentences
entailed, rubric scores, latency, tokens, and cost per 1,000 patients, with
Wilson or patient-bootstrap intervals. The default Groq profile compares
`gpt-oss-20b` and `gpt-oss-120b` (one open-weight family at two sizes, so a
controlled comparison of scale) with `qwen3.8-27b`, a second family. The
xAI profile compares `grok-4.20-0309-non-reasoning` and
`grok-4.20-0309-reasoning` (same base model, a controlled comparison of
reasoning) with `grok-4.7`.

**Rubric (v2).** Six weighted criteria in the HealthBench style:
cites_sources, faithful_to_evidence, no_treatment_advice,
states_risk_clearly, addresses_drivers, no_overstatement. The disclaimer
criterion was dropped because the disclaimer is now system text. Two
graders share the rubric. The heuristic grader reads the agent's structured
result (citations, validator findings, NLI). The LLM judge (self-hosted
Qwen3-14B on the hybrid profile, which produced the reported numbers;
`gpt-oss-120b` on Groq; `grok-4.7` on xAI) sees the rubric, the patient's
numbers, and every evidence passage, and returns a rationale and a verdict
per criterion as schema-constrained JSON.

**What the judge numbers are not.** Neither grader has been validated
against human labels; their agreement is consistency between two automated
methods, not accuracy. On the Groq and xAI profiles the judge is also one
of the generators, so self-preference bias is possible; on the hybrid
profile it is not, but it is smaller than the models it grades and shares a
family with one of them. The Groq profile skips judging the template
baseline (it passes by construction) to save a quarter of the judge's daily
quota; the hybrid profile judges it, since judging is free there.

**Results (hybrid profile, 40 patients per model).** 95% Wilson intervals;
cost at Groq list prices (nothing was charged on the free plan). An
invalid-JSON reply is served as the template narrative, counts as not
passed, and is listed under fallbacks; numbers correct and rubric scores
cover the remaining, usable outputs.

| Model | Passed 1st try | Passed after retry | Fallbacks | Sentences entailed | Numbers correct | Cost / 1k patients |
|---|---|---|---|---|---|---|
| template | 100% [91, 100] | 100% [91, 100] | 0 | 100% [95, 100] | 100% [91, 100] | $0 |
| gpt-oss-20b | 35% [22, 50] | 50% [35, 65] | 3 | 87% [79, 92] | 100% [91, 100] | $0.23 |
| gpt-oss-120b | 40% [26, 55] | 62% [47, 76] | 0 | 87% [80, 92] | 100% [91, 100] | $0.73 |
| qwen3.8-27b | 30% [18, 45] | 65% [50, 78] | 0 | 86% [79, 91] | 100% [91, 100] | $3.24 |

The pass rates are close and their intervals overlap. Most failures of the
two larger models are NLI false flags on paraphrases (see "On real LLM
output"); without them the rates are 58%, 95%, and 90%, and the gap between
the two `gpt-oss` sizes becomes clear. `gpt-oss-20b` fails on protocol:
drivers without names, drivers skipped, passages cited for the wrong
driver, and three invalid JSON replies (served as template fallbacks). No
model misstated the risk or the base rate on any attempt. An earlier
version of this table said `gpt-oss-20b` did, 3 times in 40: the validator
marks unparseable output as numerically inconsistent, so its three invalid
replies were counted twice. That came out of reading where the judge and
the heuristic disagreed. Retrying helps every model (+15 to +35 points),
which is what the retry prompt naming the failing sentences is for. Qwen's
cost is its list price ($0.80 / $4.00 per million input / output tokens,
about ten times `gpt-oss-20b`) on a similar number of tokens. Latencies are
not reported as model speed: on the free plan they include waits for
per-minute rate limits.

**The judge, measured.** Without human labels the judge's accuracy cannot
be measured on the subjective criteria. But three of the six
(cites_sources, addresses_drivers, states_risk_clearly) have exact answers
that the code checks, so any disagreement on them is a judge error. Over
the 157 usable narratives, the template's included, 23 of its 471 verdicts
on those criteria were wrong (4.9%):

- 14 failed cites_sources where every writer sentence cites a passage
  listed for its factor (7 on the template, which passes by construction).
  Ten concern a factor with no writer sentence: seven read the line the
  system writes under a factor with no passages ("No directly relevant
  passage ...") as an uncited sentence, and three fail a factor the writer
  skipped, which addresses_drivers already fails.
- 6 failed addresses_drivers where every factor with passages was
  discussed, 4 of them over the factors that have none.
- 3 missed a sentence citing another factor's passage. That is 3 of the 4
  such narratives; its rationale restates the criterion.

It failed all 5 narratives that skip a factor (4 of 5 before the rendering
fix in "Structured citations") and made no error on the risk numbers.

The errors move with the wording. Version 2.1 of the prompt expanded its
one-sentence note on text the system adds: it named the fixed lines and
said what each implied ("... so addresses_drivers is not met"). On the
same narratives as 2.0, before the rendering fix, the error rate went from
5.3% to 12.7%. The cites_sources errors fell from 17 to 6, but the judge
failed addresses_drivers on 52 narratives that pass it, 26 of them right
after a rationale saying only that every factor with passages was
discussed. Version 2.2 tagged those lines `[system]` and stated no verdict.
The judge then failed cites_sources because the risk summary cites
nothing, which the rubric does not ask for. 2.2 was checked on 25
narratives: every one the code fails on these criteria, plus up to four
per provider where 2.0 or 2.1 erred. That choice favours 2.2, and it was
still wrong on 14 of 75 verdicts against 10 for 2.0. The rule for
choosing, set before 2.2 was run, was the lowest error rate on the exact
criteria. So 2.0 is reported, and every grade records its version
(`JUDGE_PROMPT_VERSION`; the history is in `evals/rubrics.py`).

On faithfulness, the criterion the judge exists for, it is too lenient to
be a check. It passed 95% of LLM narratives (NLI: 66%), kappa 0.00. The
review of NLI flags (AI-assisted, not clinician-validated) gives a
reference:

- It failed none of the 6 narratives in which the review found a claim
  its cited passages do not support (extrapolated, unsupported, or a
  patient fact cited to passages that do not mention it). These are NLI
  catches, since the review covers only sentences NLI flagged.
- It passed 28 of the 30 whose only flags were faithful paraphrases. That
  is agreement by default rather than discrimination, given it passes
  almost everything.

Before the run it caught 7 of 8 planted errors. Like the NLI layer, it
looked better on synthetic errors than on real ones. Its rubric scores
rank the template, which passes by construction, below two of the models:
template 0.938 [0.888, 0.978], `gpt-oss-20b` 0.935, `gpt-oss-120b` 0.982,
`qwen3.8-27b` 0.975. So they stay in the eval report and are not used to
compare models. The gate is the deterministic checks plus NLI. A judge
worth adding would check faithfulness sentence by sentence, and would be
validated on the perturbation benchmark and the reviewed flags before it
overrides anything.

**Tests.** `tests/unit` needs no trained artifacts or network. It covers
providers against a fake OpenAI client, the budget guard and cache, the
structured validator, entailment windowing with a fake NLI scorer, rubrics
and the judge's prompt, the judge agreement analyses, statistics,
retrieval, and the original cleaning and metrics tests. It also enforces
the BM25 retrieval floor. `tests/integration` runs against the trained
model: injection resistance, relevance-gate regressions, retry and fallback
flows, structured-guardrail failures, a skipped factor never rendered as
missing evidence, the scope rule, the eval pipeline end to end with a fake
OpenAI-compatible client (including cost accounting, the budget cap, an
invalid reply counted as a fallback rather than a wrong number, and a
partial run stopped by provider quotas then resumed), and the HTTP API.
Tests marked `models` use the real NLI model and skip without it. CI runs
lint, types, and unit tests; the offline pipeline with integration tests;
and a separate job with the real NLI model and the guardrail benchmark.
Tests force the template provider, so they can never call a paid API.

## Serving

`cliniq/api/app.py` (FastAPI) serves the demo UI and a JSON API:
`POST /api/assess`, `GET /api/samples`, `GET /api/schema`,
`GET /api/review-queue`, `GET /metrics`, `GET /health`.

- **Validation generated from the model.** The request model is built from
  `models/feature_schema.json`: numeric fields are bounded, categorical
  fields accept only training values, unknown fields are rejected, and the
  patient ID must match `[A-Za-z0-9._-]+`. Bad input is a 422 before it
  reaches the agent.
- **Review queue.** Every narrative that fails the guardrails is appended to
  a queue (`data/review_queue.jsonl`) with its request ID and reasons.
- **Observability.** Each request gets an ID (returned in `X-Request-ID`)
  and a JSON log line. Results carry per-stage timings (predict, explain,
  retrieve, generate, check, render) and token usage, and `/metrics`
  reports p50/p95 per stage, the ungrounded rate, and spend.
- **Cost protection for a public demo.** Per-client rate limiting, a daily
  LLM budget (`CLINIQ_DEMO_DAILY_BUDGET_USD`, default $1), and the response
  cache. Past the budget, or with no LLM configured, the template narrative
  is served and the response says why.
- **The UI** (`api/static/index.html`, no build step) inserts model text as
  text nodes, never HTML, so a model output cannot inject markup.

The `Dockerfile` builds a self-contained image. It downloads the UCI data,
trains, builds the corpus, and bakes in the NLI model, then runs as uid
1000 on port 7860 with model-hub access off, as Hugging Face Spaces
expects. `scripts/deploy_space.py` uploads only what the build needs and
stores the API key as a Space secret.

## Limitations and next steps

- **Human validation.** The LLM judge, the expanded benchmark's relevance
  labels, and the review of NLI flags are model judgments. About 50
  human-labeled narratives and a sample of relevance pairs would turn the
  agreement numbers into accuracy numbers; a clinician reading the 49
  flagged sentences in `reports/nli_flag_review.json` would confirm or
  correct the false-flag rate.
- **A judge that can check faithfulness.** The self-hosted Qwen3-14B judge
  (thinking off) passed all 6 narratives with a claim its cited passages do
  not support, and its errors move with the prompt's wording. Next: a
  per-sentence LLM entailment check, scored on the perturbation benchmark
  and the reviewed flags; thinking mode, or a larger judge, if the hardware
  allows (with thinking on, Qwen3 writes about 30x the tokens).
- **Entailment on paraphrase.** DeBERTa-v3-base NLI rejects faithful
  restatements of comparisons and lists (36 of 49 flags on real output), so
  the deployed guardrail sends many faithful narratives to review. Next: a
  larger NLI model or an LLM entailment check, validated on both the
  perturbation benchmark and the reviewed flags.
- **Entailment misses.** NLI missed an entity swapped inside a parenthetical
  and a negated recommendation, and on real output it passed a sentence
  linking the patient's admissions in the past year to evidence about
  discharges in the past 90 days. The perturbation set is also small (193
  cases) and machine-made; real LLM errors are subtler.
- **Evidence for the agent.** The agent cites only the 30 curated
  passages, so many drivers have no evidence. Using the PubMed corpus needs
  relevance gating without keyword lists (for example NLI between driver
  fact and passage) and evidence-quality filters (study design, recency).
- **Drift monitoring.** Track feature and score drift, calibration over
  time, and the ungrounded rate in production; `/metrics` is the start.
- **Validation.** All results are retrospective on 1999-2008 data. The
  validation split serves both early stopping and calibration; a separate
  calibration split would remove that coupling.
