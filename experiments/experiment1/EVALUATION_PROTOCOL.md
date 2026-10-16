# Experiment 1 — Evaluation protocol

**Status: DRAFT — to be frozen with the locked cohort (checksum recorded in protocol.json).**
Drafted 2026-10-16. Revision plan, Experiment 1 step 7, requires this protocol to be
frozen and checksummed before any model comparison. As of this draft, no model has been
evaluated on the Experiment 1 cohort (`experiments/PROGRESS.md`).

Placeholders are marked **[TBD-n]** and listed in section 10. The protocol cannot be
frozen while any placeholder is open. Downstream experiments (2–7) inherit every rule
here. They may add experiment-specific endpoints only through the amendment rule in
section 9.

## 1. Scope and versioning

| Item | Value |
|---|---|
| Locked cohort manifest SHA-256 | **[TBD-1]** (from the final `build`; also in `cohort_summary.json`) |
| Code commit of the locked build | **[TBD-2]** |
| This protocol's SHA-256 | recorded in `protocol.json` as `evaluation_protocol_sha256` at freeze **[TBD-3]** |
| Images | MIMIC-CXR-JPG v2.1.0. SHA-256 of the original bytes is kept in `download_ledger.csv`. Images are stored resized to a 1024 px long side. |
| Metadata / split | `mimic-cxr-2.0.0-metadata.csv` (`bffbd01c…059a0f`), `mimic-cxr-2.0.0-split.csv` (`1fb1d596…2c9da8`) |
| Reports | MIMIC-CXR v2.1.0 `mimic-cxr-reports.zip`, SHA-256 verified at download (227,835 reports) |
| Primary labels | `mimic-cxr-2.0.0-chexpert.csv`, SHA-256 `efb1eac787b0b65fb40d8553c4d04861ea1899578c31c97844ba85c7d16ace1a` |
| Radiologist labels (S1) | `mimic-cxr-2.1.0-test-set-labeled.csv`, SHA-256 `9bf491397a2cb2bff79803e7d77be8b820328b82684638db236be86a8bafa061` |
| Holdout | MS-CXR v1.1.0 subjects, `holdout_ms_cxr_subjects.csv` (851 subjects), SHA-256 `4cfa0f39db8729fbd73e930d5ae0b7e6abc984305db51b756c73dc545cf63e8d` |
| Train subset | `train_subset_manifest.csv`, SHA-256 `e3e35c0654fdd070876733bb4ca9c215bc9628cb824495183887a83f833b294b`, fraction 0.4625, seed 20261015 |
| Report-text labeler | CheXbert, checkpoint SHA-256 `6550703c92d640e1e04d8105a7a185d76ece0f25fcbf033d292785bf22c0fde1`, via `StanfordAIMI/RRG_scorers@6646433b` |
| Environment | `experiments/environment/ENVIRONMENT.md` and the frozen pip lists |

Any change to a row above after the freeze is an amendment or a deviation (section 9).

## 2. Units of analysis

- **Unit of analysis: the study.** Under input condition B (`one_frontal_per_study`),
  each eligible study contributes exactly one frontal image: PA, then AP, then AP AXIAL,
  with ties broken by the lowest `dicom_id`. Each study has one label vector and one
  report target. Each study counts once in every metric.
- **Cluster: the patient (`subject_id`).** Every confidence interval, test and resampling
  step treats patients as independent clusters and keeps all of a patient's studies
  together (section 6). The test split averages 10.5 studies per patient (maximum 74;
  m\* = 22.7), so study-level i.i.d. inference is not permitted.
- **Sensitivity input condition A** (`single_frontal_single_image_study`) is evaluated
  as a declared sensitivity analysis only. It is never pooled with condition B.

## 3. Data-use rules

1. **Training** uses the final `train` split only. That is the prespecified 0.4625 subset
   unless the escalation rule in section 9 (A6) triggers.
2. **All tuning uses `val` only.** This covers thresholds, prompts, decoding settings,
   retrieval and reranking settings, calibration maps, abstention and selective-reporting
   thresholds, early stopping, checkpoint selection, hyperparameters, and the
   learning-curve escalation check. `val` is official validate plus the seeded 5%
   patient-level carve-out.
3. **Test is evaluated once per primary analysis.**
   - Every test run is appended to `test_access_log.csv` with the date, commit, model,
     config hash and purpose.
   - A test re-run is allowed only to fix a documented bug that does not depend on test
     results. It is logged as a deviation, and both results are reported.
   - No test-derived quantity (score, error case, threshold) may feed back into any model,
     prompt or setting.
4. **Holdout.** MS-CXR subjects are excluded from train and val. Gate check:
   `holdout_subjects_absent_from_train_val`. Their official-test studies stay in test,
   and Experiment 4 may use them.
5. **Leakage gates.** Before any evaluation, `cohort_summary.json` must report
   `completion_gate_passed: true`. That requires zero patient overlap, the official test
   split untouched, no unverified images, and no unresolved cross-split
   near-duplicates.
6. **MIMIC text** (reports, targets, generated reports) stays on the local machine. Only
   aggregate metrics leave it. Generated text is scored with local models only.

## 4. Reference standards

### 4.1 Classification

| Analysis | Reference | Population | Policy |
|---|---|---|---|
| **Primary** | CheXpert labeler (official table) | full condition-B test split | U-Zero: `-1` → 0, blank → 0; 14 outputs in `MIMIC_CXR_LABELS` order |
| S1 (secondary) | Radiologist report-text labels | condition-B test studies present in the radiologist file (596 at audit; recomputed on the locked cohort) | See below |
| S2 (sensitivity) | Primary reference | (a) test minus every all-blank study; (b) test minus all-blank studies without an explicit normal statement | Same as primary |
| U-Ones (sensitivity) | CheXpert labeler | full test | `-1` → 1, recomputed from `raw_label_*` |
| Condition A (sensitivity) | Primary reference | condition-A test cohort | U-Zero |

**S1 rules** (from `PRESPECIFIED_ANALYSES.md`; these bind):

- "Airspace Opacity" is mapped to "Lung Opacity". `-1` and blank map to 0.
- The 2 internally contradictory rows (No Finding = 1 together with a positive pathology;
  studies 57554917 and 58286219) are **excluded**.
- Per-label metrics are reported only for labels with ≥ 30 S1 positives. The others are
  descriptive only. At audit, No Finding, Pneumothorax and Pleural Other fall below this.
- Every model is also scored against CheXpert labels on the same S1 studies. This
  separates the effect of the reference from the effect of the subset.
- The 9 radiologist-labelled studies in val are never used as test evidence.

**S2.** At audit there were 2,288 all-blank studies in the condition-B candidates
(20 in test) and 2,275 in the characterised report set. Their category counts are fixed
in `label_audit/all_blank_summary.json`. The primary analysis keeps them as all-zero
vectors.

**Further rules:**

- No Finding is an independent output. It is never derived from the pathology outputs,
  and Support Devices never counts as an abnormality.
- The primary labels come from the full original report. This includes prior- and
  lateral-dependent statements that a frontal-only model cannot support. This is a
  declared limitation, and it is the same for every model.

### 4.2 Report generation

- **Reference target text.** The primary target variant is **[TBD-4: pending the GILBERT
  v2 evaluation and the user's choice among regex, GILBERT v1, GILBERT v2 and
  GILBERT+regex]**. The original FINDINGS/IMPRESSION targets (`report_section_rule`,
  before prior-reference removal) are a sensitivity analysis. Text-similarity and
  structure metrics (RadGraph F1, GREEN, BLEU/ROUGE) are computed against the chosen
  target variant.
- **Clinical-label reference for CheXbert metrics (placeholder rule, to be confirmed
  [TBD-5]).**
  - CheXbert F1 compares CheXbert labels of the generated report with CheXbert labels of
    the **reference report text before prior-reference cleaning**: the extracted
    FINDINGS/IMPRESSION, not the cleaned target.
  - Reason: the label-preservation check showed that cleaning removes at least one
    CheXbert positive in 7.8% (GILBERT) to 40.6% (regex) of test reports. Scoring against
    cleaned-text labels would reward omissions.
  - Scoring against cleaned-text labels is reported as a sensitivity analysis.
- **CheXbert label mapping.** U-Zero (uncertain → 0) for the primary analysis, U-Ones as
  sensitivity, matching the classification policy.

## 5. Endpoints for downstream experiments

### 5.1 Classification

- **Primary endpoint: macro-AUROC over the 9 well-powered labels** on the full test split,
  against the primary reference.
  - The labels are Atelectasis, Cardiomegaly, Consolidation, Edema, Lung Opacity,
    No Finding, Pleural Effusion, Pneumonia and Support Devices.
  - The criterion is ≥ 190 test positives and ≥ 96 positive patients, from
    `POWER_ANALYSIS.md`.
  - **The label list is fixed now.** It is not re-derived from the locked-cohort counts.
    If a listed label falls below 150 positives or 75 positive patients in the locked
    test split, this is recorded as a deviation and the list is still kept.
- **Descriptive only:** Enlarged Cardiomediastinum, Lung Lesion, Pneumothorax, Fracture
  and Pleural Other. Their point estimates and CIs are reported, but no between-model
  claim is made unless the paired cluster-bootstrap CI of the difference excludes 0, and
  even then the result is labelled exploratory.
- **Secondary endpoints:**
  - macro-AUROC over all 14 labels;
  - per-label AUROC and AUPRC, with prevalence reported beside every AUPRC and no
    comparison of AUPRC across populations with different prevalence;
  - macro-AUPRC over the 9 labels and over all 14;
  - per-label sensitivity, specificity, PPV and F1 at the val-chosen thresholds, plus
    macro-F1 over the 9 labels;
  - calibration: per-label Brier score, and ECE with 15 equal-width bins over [0, 1],
    with the macro average over the 9 labels and reliability diagrams.
- **Threshold rule (prespecified).** One threshold per label, chosen on `val` scores
  after any calibration map is applied. It is the threshold that maximises F1 for that
  label; ties go to the lowest such threshold. Youden-J thresholds are reported only as
  a sensitivity analysis. Thresholds are frozen before test evaluation.
- **Calibration maps.** Post-hoc calibration, if used, is fit on `val` and frozen. The
  primary method is per-label temperature or Platt scaling; the choice is fixed per
  experiment before fitting. Uncalibrated metrics are also reported.
- **Checkpoint selection (prespecified).** Classifiers: the highest primary endpoint on
  `val`. Report generators: the highest CheXbert micro-F1-14 on `val`.

### 5.2 Report quality

| Role | Metric |
|---|---|
| Primary report endpoint (proposed **[TBD-6]**) | CheXbert micro-F1 over 14 observations |
| Key secondary | CheXbert macro-F1-14; CheXbert micro- and macro-F1-5 (Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion); RadGraph F1 (partial reward, RRG_scorers implementation); GREEN (local GREEN-RadLlama2-7b) |
| Legacy secondary only | BLEU-1/4, ROUGE-L (comparability with prior work; never a basis for claims) |

All report metrics are computed per study, then aggregated with the patient-level
bootstrap. Decoding settings are fixed on `val` before test generation.

## 6. Statistics

- **Confidence intervals.** All CIs come from a patient-level cluster bootstrap:
  - resample `subject_id`s with replacement and keep all studies of each sampled patient;
  - B = 2000 replicates, seed 20261015, two-sided 95% percentile intervals;
  - when a label has no positives or no negatives in a replicate, that replicate is
    dropped for that label; the number of drops is reported, and more than 1% is flagged.
  - The effective N (N / deff) is reported beside every test table.
- **Model comparisons are paired.** Both models are scored on the identical study set
  with the same bootstrap index draws. Report Δ (B − A) with its 95% CI and a two-sided
  bootstrap p = min(1, (2·min(#{Δ\* ≤ 0}, #{Δ\* ≥ 0}) + 1) / (B + 1)). Comparisons on
  non-identical cases are not permitted.
- **Seeds.** Every trainable model uses at least 3 seeds: 20261015, 20261016 and
  20261017.
  - The point estimate is the mean over seeds of the test metric.
  - Patient-sampling uncertainty: in each bootstrap replicate, compute the metric for each
    seed on the same resample and average; the CI comes from these averages.
  - Seed variation is reported separately as the between-seed SD and range.
  - Paired comparisons use the seed-averaged difference.
- **Multiplicity.**
  - Each experiment prespecifies exactly one primary comparison on the primary endpoint,
    tested at α = 0.05 without correction.
  - All other contrasts are corrected with Holm within their prespecified family. Families
    are the per-label family (9 or 14 labels, per contrast), the ablation family
    (Experiment 2), the subgroup family (Experiment 7) and the secondary-metric family.
- **Effect sizes.** Absolute differences with 95% CIs are reported in every case;
  rankings alone are never reported.
- **Minimum detectable differences** (paired, 80% power, α = 0.05, r = 0.7, i.i.d.,
  `POWER_ANALYSIS.md`):
  - per-label AUROC: 0.019–0.026 for the seven most common labels, 0.034–0.042 for
    Pneumonia and Consolidation, and 0.051–0.081 for the five rarest;
  - multiply by about 1.2–1.6 for patient clustering;
  - the MDD for the 9-label macro-AUROC will be computed on the locked cohort, using
    the inter-model correlation observed on `val` **[TBD-7]**.
  - A non-significant difference smaller than the MDD is reported as "not detectable",
    not as "equivalent".

## 7. Subgroups

These are descriptive in Experiment 1, with no hypothesis tests. They are prespecified
for Experiment 7, where they form one Holm family.

| Subgroup | Levels | Split |
|---|---|---|
| View of the selected image | PA vs AP (AP AXIAL pooled with AP) | test, val |
| Validation source | official validate vs train carve-out | val only |
| Lateral image in the source study | `study_has_lateral` true vs false | test, val |
| MS-CXR subjects | studies of MS-CXR holdout subjects vs other test studies | test |
| Report-target source | `fallback` vs sectioned (`findings`, `impression`, `both`) | test, val |
| Normal vs abnormal (Experiment 7) | No Finding = 1 vs any pathology = 1 (Support Devices excluded from "abnormal") | test |

Subgroup results include n, the number of patients, prevalence and the cluster-bootstrap
CI. A subgroup with fewer than 30 positives for a label is reported only as counts for
that label.

## 8. Reproducibility record (required for every reported row)

Each row of every results table links to one record in `results/<experiment>/runs.jsonl`.
That file is kept locally, and its contents are committed only if they contain no MIMIC
text. Each record holds:

- **Code and data:** the code commit and dirty-tree flag; the cohort manifest SHA-256 and
  the protocol SHA-256.
- **Model:** checkpoint path and SHA-256, plus the base-model identifiers and revisions.
- **Run setup:** training seed; data-loader and bootstrap seeds; hardware (GPU model,
  VRAM, driver, CUDA); precision (fp32, fp16, bf16, or 4- or 8-bit quantisation); train
  and inference batch sizes.
- **Inference configuration:** image preprocessing; the prompt template and its hash;
  decoding parameters; the retriever index hash and k; the calibration map and threshold
  file hashes.
- **Evaluation:** the scorer versions (CheXbert, RadGraph, GREEN) and their hashes, the
  evaluation-script hash, the timestamp, and the matching `test_access_log.csv` entry.

Per-study predictions (study_id, subject_id, scores) are saved for every evaluated model
so that paired bootstraps can be recomputed without re-running inference.

## 9. Amendments and deviations

**Amendment rule.**

- Changes to the protocol or cohort are allowed only **before** the test evaluation of
  the analysis they affect.
- Each change is dated, gives its reason, and states whether any `val` model output was
  seen when it was decided.
- Each change is appended to the table below and to `protocol.json`.
- After a test evaluation, any change is a **deviation**. It is logged with its impact,
  and the analysis as originally specified is still reported.

**Amendments recorded so far** (all made before any model evaluation):

| ID | Date | Change | Reason |
|---|---|---|---|
| A1 | 2026-10-15 | Primary input condition changed to B, `one_frontal_per_study`. Former condition A becomes a sensitivity analysis. | Condition A was 99.8% AP, an unrepresentative sub-population. |
| A2 | 2026-10-15 | Validation enlarged with a seeded 5% patient-level carve-out of official train (seed 20261015). Official test untouched. | Official val (487 patients) is too small for tuning thresholds on rare labels. |
| A3 | 2026-10-15 | Headerless-report fallback rule `unlabeled_body_fallback` added. | About 11k free-text reports had no labelled section and would have been excluded non-randomly. |
| A4 | 2026-10-15 | Prior-reference removal changed from regex to the CXR-PRO approach (GILBERT applied to findings + impression). Final variant is [TBD-4]. | The regex missed implicit temporal language. |
| A5 | 2026-10-15/16 | Near-duplicate method changed from v1, a 64-bit dHash ≤ 4 review queue, to a validated two-stage method: kNN descriptor retrieval, then registration-tolerant SSIM/NCC confirmation, checked against positive controls and same-patient hard negatives. Final thresholds and stage-1 recall are **[TBD-8]**. At the 2026-10-16 restart, stage 2 had 99.5% sensitivity and a 0.025% false-confirm rate, and stage-1 recall was 88% against a 99% target. | v1 produced 5.86M candidate pairs and was not discriminative. |
| A6 | 2026-10-15 | Prespecified train subset at fraction 0.4625 (93,963 studies; seed 20261015). Escalation rule: train on the 50% and 100% nested prefixes. If val macro-AUROC improves by more than 0.005, or any well-powered label improves by more than 0.01, download the remainder and train the final models on full train. | Download bandwidth; test precision does not depend on train size. |
| A7 | 2026-10-15 | MS-CXR v1.1.0 subjects (851) held out of train and val. This removes 369 patients and 5,394 studies. 96 test patients remain in test. | Patient-disjoint localization evaluation for Experiment 4. |
| A8 | 2026-10-15 | Secondary analysis S1 and sensitivity analysis S2 prespecified (`PRESPECIFIED_ANALYSES.md`). | Results of the label audit. |

**Deviation log template** (`DEVIATIONS.md`, one row per deviation):

| ID | Date | Experiment / analysis | Protocol section | Planned | Actual | Reason | Test results seen before decision? (y/n) | Impact on primary result | Both versions reported? |
|---|---|---|---|---|---|---|---|---|---|

## 10. Open placeholders (must be closed before freeze)

| ID | Item |
|---|---|
| TBD-1 | Locked cohort manifest SHA-256 |
| TBD-2 | Code commit of the locked build |
| TBD-3 | This protocol's SHA-256 in `protocol.json` |
| TBD-4 | Primary report-target variant (pending the GILBERT v2 evaluation) |
| TBD-5 | Confirmation of the CheXbert reference-label rule (uncleaned reference text) |
| TBD-6 | Confirmation of CheXbert micro-F1-14 as the primary report endpoint |
| TBD-7 | MDD for the 9-label macro-AUROC on the locked cohort |
| TBD-8 | Final near-duplicate method thresholds and validation results (A5) |
