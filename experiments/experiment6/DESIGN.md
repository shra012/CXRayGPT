# Experiment 6: uncertainty and selective reporting (design draft)

Status: **DRAFT, 2026-11-18.** Docs only. No Experiment 6 code exists, no Experiment 6 signal or
error label has been computed, nothing was run on the GPU, and the test split was not touched.
The draft rests on the Experiment 1–3 documents and on reading code (`xraybench/`, `scripts/`,
`CXRayGPT/core.py`). It lists file names and record keys only; no MIMIC text or row-level data
appears here.

Items marked **[USER Dn]** need a user decision before freeze (§14). Everything else becomes
binding when this draft is promoted to `DESIGN.md` and committed, before any Experiment 6 GPU job.

Inherits, unchanged:
- `experiments/experiment1/EVALUATION_PROTOCOL.md` (FROZEN): §2 units (study, patient cluster),
  §3 data use (**abstention and selective-reporting thresholds and calibration maps are tuned on
  `val` only**; test once per primary analysis, logged), §4 reference standards, §6 statistics.
- Experiment 2b `TEST_PROTOCOL.md` / `TEST_RESULTS.md`: R\* = **G-ENC** ckpt100 (seed 20261015,
  one seed, D-2b-2), K\* = **K-ENS3**, injected labels C2-lab; decoding greedy, 160 new tokens.
- Experiment 3 `DESIGN.md` §7.1: the automated failure taxonomy (used for §10, false reassurance).

Amendments: `A-E6-n`; deviations: `D-E6-n` in `experiments/experiment6/DEVIATIONS.md` (created at
freeze). No frozen document of another experiment is edited.

## 0. Question and what is at stake

Revision plan, Experiment 6: the legacy "hallucination score" (`CXRayGPT/core.py`,
`compute_hallucination_score`: hand-weighted class entropy 0.25, word entropy 0.15, keyword gap
0.30, length 0.15, bigram repetition 0.15) was never validated against errors, and length and
repetition track style rather than correctness. The plan asks for a **calibrated predictor of
error and a selective-reporting policy**, compared with simple baselines and the heuristic.

Question: **for G-ENC, can a score computed without the reference report rank and calibrate the
probability that the generated report contains an error, so that withholding the riskiest reports
lowers the error rate of the ones released?**

Plan completion gate: "validated risk model" only if it predicts error better than simple
baselines, is calibrated, and lowers error monotonically as coverage falls.

Substitution (`FEASIBILITY.md`, Experiment 6 row): there are no qualified readers, so plan step 2
(500–1,000 reader-adjudicated reports) is replaced by **automated error labels against the
reference report**, with the automated definition checked against radiologist error counts on
**ReXVal**. Every claim reads **"predicts automatically defined error"**, never "clinically
validated hallucination detector".

Facts carried in:
- G-ENC test CheXbert micro-F1-14 0.481 (precision 0.544, recall 0.431). Most reports will carry at
  least one label-level error, so the outcome is common and AUROC/AURC are well defined.
- G-ENC uses the image (Exp 3 IDI 0.159) but follows a "normal" instruction about half the time
  (NORM-override 0.52). Prompt reliance is a plausible error source, which is why §4 has a
  prompt-reliance signal.
- Calibration so far is classifier-only (Exp 2: calibrated ECE-9 C1 0.029, G1-cls 0.041; temperature
  per label, P1). No report-level error model exists.
- GREEN-RadLlama2-7b (4-bit, local) runs at about 11.7 s per pair (Exp 2 `BUDGET_LOG.md`). On the
  Exp 2 B2 subset it found about 5 clinically significant errors per G1 report, so "≥ 1 GREEN error"
  is almost always true and only the **count** is informative.

## 1. Fixed inputs

| Item | Value |
|---|---|
| Cohort | locked manifest, condition B (Exp 1 protocol §2) |
| Primary system | G-ENC ckpt100, seed 20261015, C2-lab injected labels, greedy (Exp 2b) |
| Label sources (signals only) | K-ENS3 (C2 + C1 + K-RAD logit mean), C2 (the injected-label source, val F1-max thresholds), G-ENC-cls (G-ENC's own head: `generator_2b.classify`, projector + head, no LLM) |
| Comparison system | G1 seed 20261015 (Exp 2), C4-lab labels, G1-cls; descriptive (§9.4) |
| Report labeller | CheXbert, U-Zero primary, U-Ones sensitivity |
| Reference | CheXbert labels of `target_original` (protocol §4.2); S1 radiologist labels as test sensitivity (§3.3) |
| Existing val outputs | `experiments/experiment2b/runs/step2/generations/G-ENC_seed20261015_valsel_ckpt100` (2,500 studies / 798 patients) and `..._offrem_ckpt100` (1,230 official-validate studies) |
| Existing test outputs | `experiments/experiment2b/runs/test/generations/G-ENC_seed20261015_test_ckpt100` (2,986 / 289), K-ENS3 test probabilities (`runs/test/classifier/`) |
| Caches | RAD-DINO 145 × 768 for full val and test (`data/cache/exp2b_visual{,_test}`) |

Nothing in Experiment 6 retrains G-ENC, changes its decoding, prompt or thresholds. The only fitted
objects are the risk model, its calibration map and the selective-reporting thresholds.

## 2. Data sets and separation

Plan step 4 requires fitting, calibration and testing on separate data.

| Set | Content | Use |
|---|---|---|
| **D** | the 3,730 val studies with existing G-ENC greedy outputs (valsel + offrem) **[USER D1]** | development |
| D-fit | seeded patient-level 50% of D (seed 20261015) | signal screening, feature choice, risk-model fit |
| D-cal | the other 50% of patients | calibration map, thresholds, MDD, val estimates |
| Test | full test, 2,986 / 289 patients | once, after freeze, through the `xraybench` guard |
| ReXVal | 50 studies × 4 candidate reports, 6 radiologists (§3.2) | validation of the error definition only |

Caveats, stated in the report:
- valsel was used for G-ENC checkpoint selection (ckpt50 vs ckpt100), so its error rate is mildly
  optimistic. The risk–error relation is the object here, not the error rate. Sensitivity: D
  restricted to official-validate (1,583 studies).
- RAD-DINO pre-training saw MIMIC-CXR patients (Exp 2b; 752/851 MS-CXR holdout subjects), which
  may make G-ENC more confident on familiar images in every split alike. Declared as a limitation.

## 3. Error definition

### 3.1 Automated error (fixed a priori)

Label set: the **12 pathology labels** (the 14 CheXbert labels minus No Finding and Support
Devices), U-Zero. Support Devices and No Finding are secondary.

Label level, per study × label:
- **false assertion (FA)**: generated positive, reference negative;
- **omission (OM)**: generated negative or not mentioned, reference positive.

Report level:
- **E1 (primary outcome)**: 1 if the report has ≥ 1 FA or OM over the 12 labels **[USER D2]**.
- E1-count: number of FA + OM (secondary; loss for a count-AURC).
- E-rare: ≥ 1 FA/OM on the 5 rare labels (protocol §5.1; descriptive, few events).
- **E-GREEN**: GREEN count of clinically significant errors (secondary; on the subsets of
  **[USER D3]**). Used as a continuous loss, never dichotomised at 1.

Not covered automatically: wrong location, laterality or severity (no validated extractor, Exp 3
§6.4) and unsafe recommendations. Contradiction is covered only where it shows as FA/OM.
Declared as a limitation.

Label-level outcome (secondary analysis, §5.3): for each study × label, whether the generated
status is wrong (FA or OM), predicted from label-level signals.

### 3.2 Validation on ReXVal (acceptance gate V)

ReXVal (PhysioNet; radiologist error annotation of candidate reports against reference reports):
6 radiologists count clinically significant and insignificant errors in 6 categories
(false finding, omitted finding, location, severity, false comparison, omitted comparison). Our
automated scorers run on the 200 (reference, candidate) pairs; text stays local.

Rules fixed before download:
- **V1 (required)**: Kendall τ_b between E1-count and the mean radiologist count of **clinically
  significant** errors (all categories) ≥ **0.30**, with the 95% bootstrap CI (clusters = the 50
  studies) above 0 **[USER D9]**.
- V2 (reported): category-matched τ_b, FA count vs "false finding" and OM count vs "omitted
  finding".
- V3 (reported): AUROC of E1-count for "radiologist mean significant count above the ReXVal median".
- V4 (GREEN): the same τ_b for E-GREEN; GREEN qualifies as a secondary outcome if τ_b ≥ 0.30.
- Anchors (reported, no rule): BLEU-2 and RadGraph F1 against the same counts.

Fallback, fixed in advance: V1 passes → E1 is primary. V1 fails but V4 passes → E-GREEN becomes
primary and the GREEN scope switches to D-cal + full test (D3 alternative). Both fail →
Experiment 6 is reported as predicting **CheXbert label disagreement with the reference**, with no
"error" wording, and the gate (§8) cannot pass.

ReXVal is used for this pass/fail check only: no scorer setting, label set or threshold is chosen
on it. **Overlap note:** ReXVal reportedly draws its studies from the MIMIC-CXR **test** split.
After download, compute the aggregate count of ReXVal studies and patients in our test split. Since
only reference and third-party candidate texts are scored (no model of ours runs on them), this is
not test tuning. Conservatively, the run is logged once in `test_access_log.csv` with purpose
"ReXVal metric validation" **[USER D10]**.

### 3.3 Reference-noise sensitivity

On the test studies present in the radiologist-labelled file (S1, 589 studies / 267 patients), E1 is
recomputed against the S1 labels for the labels S1 covers. Reported beside the primary result.

## 4. Candidate uncertainty signals

Inventory from code (no rows read):
- **Stored now:** per-study `n_new_tokens` and `stop_reason` (`GEN_COLUMNS`); K-ENS3, K-RAD, C2, C1
  calibrated probabilities on val and test; C2-lab binary labels; RAD-DINO caches.
- **Not stored:** token log-probabilities. `xraybench/fast_greedy.py` arg-maxes fp32 logits and keeps
  only the token. G-ENC-cls probabilities are not exported but are cheap (projector + head on the
  cache). Sampling is not implemented in `fast_greedy` (greedy only).

All scores are oriented so that higher means riskier, and all are computed on D and test with the
same code.

| ID | Signal | Source / cost | Notes |
|---|---|---|---|
| U1 | mean binary entropy over the 12 labels | K-ENS3 (primary), C2, G-ENC-cls | no GPU (G-ENC-cls: minutes) |
| U2 | threshold margin: min over labels of \|logit(p) − logit(t_j)\|, negated; plus the count of labels within 0.5 logit | K-ENS3 at its val F1-max thresholds | CPU |
| U3a | label–report disagreement: number of labels where the report's CheXbert status ≠ thresholded K-ENS3 | CPU after CheXbert | "the report contradicts the best classifier" |
| U3b | prompt deviation: report status ≠ injected C2-lab status | CPU | measures how far the generator departed from its prompt |
| U3c | ensemble spread: SD of member logits (C2, C1, K-RAD), averaged over labels | CPU | plan step 3 "ensemble variance" |
| U4 | token signals: mean and max token NLL, mean predictive entropy of the generated tokens; NLL restricted to finding sentences (exploratory) | **teacher-forced rescoring** of the stored greedy text: one forward pass per study, same model, prompt and image tokens | new script; does not alter the frozen generations |
| U5 | self-consistency: K sampled reports; per-label vote entropy of their CheXbert labels, and the mean disagreement with the greedy report | K = 5, T = 0.7, top-p 0.95 **[USER D4]** | new sampling path (add to `fast_greedy` with a test that T → 0 reproduces greedy) |
| U6a | prompt reliance: label flips between the greedy report and the `NONE`-prompt report (Exp 3 condition NONE) | 1 extra generation | from Exp 3; the NORM-override finding motivates it |
| U6b | image instability: label flips under a mild test-time augmentation (scale ±5% crop and ±10% brightness, seeded per study), RAD-DINO re-encoded | 1 extra encoding + generation **[USER D5]** | Exp 3 perturbations (blank, noise, swap) are too strong to be a per-study signal |
| U7 | style controls: `n_new_tokens`, `stop_reason == max_new_tokens`, repeated-4-gram flag (Exp 3 `language_flags`) | CPU | negative controls: the plan warns these track style |
| U8 | OOD: Mahalanobis distance of the RAD-DINO CLS token to the generator-train distribution (shrinkage covariance) | CPU/GPU minutes | plan step 3 |
| H0 | legacy heuristic `compute_hallucination_score`, default weights, class probs = G-ENC-cls | CPU | the plan's "current heuristic" baseline |

Out of scope: retrieval support (G-ENC has no RAG; Exp 5) and localization confidence (no boxes for
G-ENC; Exp 4 cannot use RAD-DINO systems).

C0r note (Exp 3): bf16 continuous decoding causes small label flips from batch composition alone.
U5/U6 flip counts are reported beside a C0r noise floor measured on 200 D studies.

## 5. Models and selection (D only)

### 5.1 Simple baselines

- **B-best**: the single signal from {U1-K-ENS3, U2, U3a, U3b, U3c} with the highest D-fit AUROC for
  E1. Chosen once on D-fit and frozen. These are the signals any deployment would have for free.
- **H0**: the legacy heuristic.
- Reported, not compared: each U signal alone; random ordering (AURC reference); the oracle (E-AURC).

### 5.2 Learned risk model R **[USER D6]**

- L2 logistic regression on standardised features, fit on D-fit.
- Features: forward selection over U1–U8 by 5-fold patient-grouped cross-validated AUROC on D-fit,
  **at most 8 features**, stopping when the CV gain is < 0.005. U7 is allowed in only if it
  improves CV AUROC by ≥ 0.01 (style guard). C chosen in the same CV over {0.01, 0.1, 1, 10}.
- **Calibration**: Platt scaling of R's logit on D-cal (isotonic as sensitivity). B-best and H0
  are calibrated the same way, so ECE comparisons are fair.
- Frozen at the end of §5: features, coefficients, scaler, calibration map, thresholds (§7), file
  SHA-256s in `ANALYSIS_FREEZE.json`.

### 5.3 Label-level model (secondary)

Per study × label: L2 logistic regression on the label's K-ENS3 probability and margin, U3a/U3b for
that label, U5 vote entropy for that label, and the label identity (one-hot). Outcome: FA or OM on
that label. Same fit/calibrate split. Operating point: suppress or flag a single finding rather than
the whole report.

## 6. Metrics

Report level, on D-cal (development) and test (confirmation):
- **Discrimination**: AUROC and AUPRC for E1 (prevalence printed beside AUPRC).
- **Selective prediction**: risk–coverage curve (coverage = share of reports released, ordered by
  calibrated risk; risk = E1 rate among released). **AURC** and E-AURC (AURC minus the oracle's).
  Count-AURC with loss E1-count and with E-GREEN on its subset.
- **Fixed coverage**: E1 rate at 90%, 80%, 70% and 50% coverage (plan deliverable: "error at 90%
  coverage").
- **Calibration**: ECE (15 equal-mass bins), Brier, calibration intercept and slope, reliability
  diagram (aggregate bins only).
- **Monotonicity**: share of adjacent coverage steps (10-point grid) where selective risk does not
  increase.
- Subgroup calibration (descriptive): AP vs PA, reference-normal vs abnormal, official-validate vs
  carve-out (val only).

Label level: the same metrics per label for the label-level model, macro-averaged over the 12 labels.

## 7. Selective-reporting thresholds (fixed on D-cal) **[USER D8]**

Three bands on calibrated risk *r*:
- **auto-draft** if *r* ≤ τ_A, where τ_A is the largest D-cal coverage at which the selective E1 rate
  is ≤ 0.5 × the overall D-cal E1 rate;
- **abstain** if *r* ≥ τ_X, where τ_X leaves 90% coverage on D-cal (top 10% risk withheld);
- **mandatory review** in between.

On test the thresholds are applied as frozen. Reported: the realised coverage of each band and the
E1 rate within each (both drift from D-cal; the drift is a result, not a reason to re-fit).

## 8. Primary endpoint, families and gate

**Primary endpoint [USER D7]:** ΔAURC(E1) = AURC(R) − AURC(B-best) on test (lower is better), paired
patient-cluster bootstrap.

Families (Holm within each):
- **F1 primary** (m = 2): ΔAURC R − B-best; ΔAURC R − H0.
- **F2 discrimination** (m = 2): ΔAUROC R − B-best; R − H0.
- **F3 signals** (m = number of single U signals): AUROC > 0.5 for each, descriptive ranking.
- **F4 label-level** (m = 1): label-level model macro-AUROC vs K-ENS3 margin alone.

**Gate "validated risk model (automatically defined error)"** (all must hold on test):
- G6-V: ReXVal V1 passed (§3.2).
- G6-a: F1 R − B-best rejected (AURC lower), and F2 R − B-best AUROC CI above 0.
- G6-b: calibrated: ECE ≤ 0.05 and calibration slope CI includes 1.
- G6-c: monotone: E1 rate at 80% coverage below the full-coverage rate (CI excludes 0), and the
  monotonicity share ≥ 0.9.

If G6-a fails but B-best alone satisfies G6-b/c, the supported claim is "a simple classifier-based
score gives calibrated selective reporting; the learned model adds nothing". If R beats H0 only, the
claim is "the legacy heuristic is outperformed".

## 9. Statistics

### 9.1 Inference
Exp 1 protocol §6: patient-cluster bootstrap, B = 2000, seed 20261015, 95% percentile intervals,
paired on identical studies, two-sided bootstrap p, Holm within families. The test bootstrap
resamples the 289 test patients; R, its calibration and thresholds are fixed (the bootstrap covers
evaluation sampling, not refitting). A second, development-only bootstrap on D-fit ∪ D-cal that
refits R in each replicate estimates optimism and is reported as such.

### 9.2 MDD (on D-cal, before test)
SE of ΔAURC and ΔAUROC from the D-cal bootstrap, scaled to test by the ratio of effective sample
sizes (N / deff; test deff is large, about 10 studies per patient):
MDD = (z₀.₉₇₅ + z₀.₈₀) × SE_test. MDDs and the D-cal effect sizes are written into
`ANALYSIS_FREEZE.json`. If the D-cal ΔAURC is below the test MDD, the report says before the test
run that the primary comparison is underpowered.

### 9.3 Seeds
One G-ENC seed (D-2b-2). The risk model is deterministic given D-fit. Claims cover this trained model.

### 9.4 G1 comparison (descriptive)
G1 seed 20261015 with its own label sources (C4-lab, G1-cls): U1–U4, U7, H0 on the same D and test
studies (Exp 2 outputs exist for full val and test). Question: does uncertainty work for a system
that ignores the image (Exp 3)? Expected: U3b (prompt deviation) carries no signal for G1. No Holm
family, no gate. **[USER D11]**

## 10. False-reassurance analysis (plan step 7)

On test: the reports in the lowest-risk auto-draft band that still have E1 = 1. Each error is
categorised by the frozen Exp 3 §7.1 automated taxonomy (language, prompt copying, visual neglect,
image-dependent misread), using the `NONE` and augmentation outputs from U6 in place of the Exp 3
counterfactuals. Aggregate counts and shares only. No human review in Experiment 6 (the Exp 3 §7.2
reviewers may be asked separately; not planned here).

## 11. Test-access plan

Prerequisites: ReXVal gate run; `DESIGN.md` and `ANALYSIS_FREEZE.json` committed; val preflight
reproduces D-cal numbers for every test script on 16 val studies. All test reads go through the
`xraybench` guard (`check_split_access(..., allow_test=True)`), one row each in
`experiments/test_access_log.csv`; no retry without a logged deviation; G-ACCESS-6 at the end.

| # | Access | GPU |
|---|---|---|
| T1 | G-ENC-cls head + U8 OOD on the test RAD-DINO cache | minutes |
| T2 | U4 teacher-forced rescoring of the existing G-ENC test outputs | yes |
| T3 | U5 sampling (K = 5) on test | yes |
| T4 | U6a `NONE`-prompt generation on test | yes |
| T5 | U6b augmentation: RAD-DINO re-encode + generation | yes |
| T6 | CheXbert labelling of T3–T5 outputs (+ reference labels already on file) | yes, short |
| T7 | GREEN on the test subset of D3 | yes |
| T8 | G1 signals (C4-lab/G1-cls probs read, U4 rescoring of the G1 test outputs) | yes, short |
| T9 | **single evaluation**: apply the frozen R, calibration and thresholds; all metrics, families, gate | CPU |

Planned test accesses: **9** (8 if D11 = no; plus 1 ReXVal record if D10 = yes). The Exp 2b G-ENC
test generations are reused, not regenerated; reading them happens inside T2 and T9.

## 12. Compute estimate (one RTX 3080 Ti 16 GB, one GPU job at a time)

Rates from earlier runs: G-ENC-class generation 0.74–0.86 s/study (Exp 2 measured, Exp 2b plan);
GREEN 4-bit ≈ 11.7 s/pair (9.6 GB reserved); generation cap 12,288 MiB (Exp 2b). D = 3,730,
test = 2,986, total 6,716 studies.

| Job | Studies | GPU-h |
|---|---|---|
| ReXVal scoring (CheXbert, RadGraph, GREEN on 200 pairs) | 200 pairs | 0.7–0.9 |
| G-ENC-cls head, OOD, CheXbert for existing outputs | 6,716 | 0.2 |
| U4 teacher-forced rescoring (G-ENC) | 6,716 | 0.3–0.6 |
| U5 sampling K = 5 | 33,580 generations | 6.9–8.0 |
| U6a `NONE` generation | 6,716 | 1.4–1.6 |
| U6b augmentation (RAD-DINO re-encode + generation) | 6,716 | 1.6–1.9 |
| CheXbert on all sampled/perturbed outputs (~47k) | | 0.3–0.5 |
| GREEN, D3 default (D-cal ≈ 1,865 + test B2 1,011) | 2,876 | 9.0–9.8 |
| G1 signals (U4 rescoring, val + test) | ~6,716 | 0.3–0.6 |
| Preflight, smoke, C0r floor (200 studies) | | 0.5 |
| **Total (defaults)** | | **≈ 21–24 GPU-h** |

Options: full test for GREEN +6.3 h; extending D to full val (D1 alternative: +7,488 studies) about
+12 h without GREEN; U5 with K = 3 saves about 2.9 h; dropping U5 saves about 7.5 h. Test-side GPU
alone (T1–T8) ≈ 10–11 h with defaults. Proposed ceiling **30 GPU-h**; the queue stops for a user
decision above it. CPU-only work (signal assembly, risk-model fitting) may run beside a GPU job.

## 13. Order of execution

1. User decisions (§14); user downloads ReXVal (and any optional set, §15).
2. Code + tests (CPU): signal module (`xraybench/exp6_signals.py`), teacher-forced rescoring, sampling
   path in `fast_greedy` (T → 0 equals greedy, CPU test model), TTA perturbation, risk model and
   metrics (`xraybench/exp6_metrics.py`: AURC, E-AURC, ECE, selective risk, bootstrap), queue runner
   with skip-if-done and VRAM logging. H0 imported from `CXRayGPT/core.py` unchanged.
3. ReXVal validation (V1–V4) → decides the primary outcome by the §3.2 fallback. Committed as
   `REXVAL_RESULTS.md` (aggregates only) before any G-ENC signal is computed on D.
4. Val GPU queue on D: G-ENC-cls, U4, U5, U6a, U6b, CheXbert, GREEN on D-cal, C0r floor.
5. D-fit: B-best choice, feature selection, R fit. D-cal: calibration, thresholds, val metrics, MDD.
   `VAL_FINDINGS.md`.
6. Promote draft → `DESIGN.md`; `ANALYSIS_FREEZE.json` (R, maps, thresholds, SHA-256s, 9 planned
   accesses); val preflight of every test script.
7. Test queue T1–T9 once; G-ACCESS-6.
8. `TEST_RESULTS.md`, figures (reliability diagram, risk–coverage with the three bands,
   false-reassurance taxonomy), PROGRESS.md entry. Frozen R handed to Experiment 7 (external).

## 14. Decisions needed

| ID | Decision | Recommended default | Alternatives |
|---|---|---|---|
| D1 | Development set | D = the 3,730 existing G-ENC val outputs, 50/50 patient split into D-fit / D-cal | full val (+7,488 studies, ~+12 GPU-h); official-validate only (1,583) |
| D2 | Primary outcome | E1: ≥ 1 CheXbert FA/OM on 12 pathology labels | E1-count; E-GREEN; include Support Devices |
| D3 | GREEN scope | D-cal + test B2 subset (1,011), ≈ 9.4 GPU-h | full test (+6.3 h); none (lose V4 fallback) |
| D4 | Self-consistency | K = 5, T = 0.7, top-p 0.95, on D and test | K = 3; off (−7.5 h) |
| D5 | Perturbation signals | U6a `NONE` prompt + U6b mild TTA | U6a only; neither |
| D6 | Risk model | L2 logistic, ≤ 8 features, Platt on D-cal | isotonic; gradient boosting (more optimism) |
| D7 | Primary endpoint | ΔAURC(E1) R − B-best | ΔAUROC; error at 90% coverage |
| D8 | Thresholds | τ_A: selective risk ≤ 0.5 × overall; τ_X: 90% coverage | fixed coverages only (80/90) |
| D9 | ReXVal acceptance | τ_b ≥ 0.30 with CI > 0 (50 clusters), fallback order E1 → GREEN → "disagreement" wording | τ_b ≥ 0.40 (stricter) |
| D10 | ReXVal / test-split overlap | log one guarded access, report the overlap count, no tuning on ReXVal | treat as external, no log entry |
| D11 | G1 comparison | yes, cheap signals only (no U5/U6/GREEN) | off (−1 access) |
| D12 | Optional downloads | ReXVal only | + RadNLI (no local radiology NLI model; would need one), + ReXErr |
| D13 | GPU ceiling | 30 GPU-h, stop-for-decision rule | 25 / 40 |

## 15. Data the user must download (PhysioNet, credentialed)

Neither ReXVal nor RadNLI is present locally (searched `data/`, `models_external/`, the Hugging Face
cache and the home directory by name).

| Dataset (PhysioNet title) | Version | Needed | Place in |
|---|---|---|---|
| **ReXVal: Radiology Report Expert Evaluation dataset** (Yu et al., 2023) | 1.0.0 | **yes** (gate V) | `data/rexval/` (git-ignored) |
| RadNLI: A Natural Language Inference Dataset for the Radiology Domain (Miura et al., 2021) | 1.0.0 | no (D12) | `data/radnli/` |
| ReXErr-v1 (synthetic error-injected MIMIC-CXR reports) | 1.0.0 | no (D12) | `data/rexerr/` |

Versions to verify on the PhysioNet pages at download; record the SHA256SUMS file next to the data
as for MIMIC-CXR. All three carry MIMIC-derived text: same DUA, local models only, aggregates only
in any document or conversation.

## 16. Limitations (to carry into the report)

- Automated error against an automated reference (CheXbert on both sides); ReXVal checks it on 50
  studies only. No location, severity or recommendation errors.
- One G-ENC seed; RAD-DINO pre-training overlap with MIMIC.
- Test has 289 patients: wide intervals; the MDD is stated before the test run.
- "Predicts automatically defined error" is the only supported wording. Clinical validation needs
  reader adjudication (Experiment 8, future work).

## Decisions recorded (2026-11-18)

User: "accept all defaults". D1-D13 take the recommended defaults in the decisions table above.
This draft becomes binding when promoted unchanged (plus this record) to `DESIGN.md`.

## Promotion record (prepared 2026-11-18; becomes binding with ANALYSIS_FREEZE.json)

Status: **ready to promote, not frozen.** The text above is `DESIGN_DRAFT.md` verbatim, decision record
included. It is promoted when `ANALYSIS_FREEZE.json` is committed (design 13 step 6). That needs the
ReXVal gate run (one guarded access, D10) and the user's go-ahead. Changes against the draft are
listed only here and in `DEVIATIONS.md`; the text above is not edited.

- **A-E6-1 (order):** the val GPU queue and the D-fit / D-cal analysis ran before the ReXVal gate,
  because ReXVal was not yet downloaded (D-E6-1). The gate rules and the fallback are unchanged
  and use no G-ENC output.
- **A-E6-2 (ordering note):** the header says the draft binds "before any Experiment 6 GPU job",
  while section 13 promotes it after the val work (step 6). The val jobs ran under the user-accepted
  draft (commit 97dead4), following section 13 and the coordinator's instruction. The val
  analysis selects nothing on test.
- **A-E6-3 (test-access mechanics):** T1 also builds the test row manifests (it reads the locked
  manifest's test IDs and the C2-lab test prompts). T2 also writes the G-ENC-cls probabilities
  (design T1 "G-ENC-cls head", same forward pass). T5 is one logged access shared by two processes
  (the TTA cache logs it; the generation verifies it with `--continue-access`). The ReXVal gate is
  the 10th logged access (D10). Planned total: **10** (T1-T9 + ReXVal).
- **A-E6-4 (GREEN reference):** E-GREEN uses `target_original` (the E1 reference), IC-E6-12.
- Implementation choices IC-E6-1 to IC-E6-16: `DEVIATIONS.md`.
- Infrastructure deviations during the val queue: D-E6-3 (allocator fragmentation OOM, expandable
  segments, 500-row chunks) and D-E6-4 (that option omitted for the torch 1.12 CheXbert env). Neither
  changes results.
- Val results (2026-11-27): `VAL_FINDINGS.md` and `val_results.json`. Frozen-object candidates and
  their SHA-256s: `ANALYSIS_FREEZE_DRAFT.json`. T9 preflight on D-cal passed (15/15).
