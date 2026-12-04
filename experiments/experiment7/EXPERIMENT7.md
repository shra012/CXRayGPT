# Experiment 7: external validation, subgroups and robustness (results)

Status: single-use runs complete (2026-12-04). This report gives aggregates only. The frozen design is in
`DESIGN.md`, the analysis freeze in `ANALYSIS_FREEZE.json` (09f2c8f), and deviations in `DEVIATIONS.md`
(D-E7-7: access granularity; D-E7-8: CheXpert valid reference). Result files are in `results/`. Every run used the
frozen settings. Nothing was tuned or selected on test or external data, and no run was repeated.

## G-ACCESS-7

- **MIMIC test (`experiments/test_access_log.csv`, experiment7).** 25 rows cover plan numbers T1–T17, each
  present. Rows per number: T1–T8 1 each; T9 2 (EVA + RAD-DINO caches); T10 3 and T11 3 (seeds); T12 4 (3 seeds
  + K-ENS3 ensemble); T13–T17 1 each. This matches the invocations stated in D-E7-7. **PASS.**
- **External (`external_access_log.csv`, kind = access).** IU has 18 rows, VinDr 17, CheXpert valid 17. Each
  dataset covers plan numbers 1–10: 1 = 2 rows, 2–4 = 3 rows each, 5–9 = 1 row each, and 10 = 1 row (IU 2:
  RadGraph + evaluation). **PASS.**
- There were 17 format-check rows before the freeze. They were not counted.

## Primary comparison P-E7 (IU X-ray, 3,666 studies, study-level bootstrap)

G-ENC − G1 (s20261015), CheXbert micro-F1-14 vs the IU reference text: **+0.067 (95% CI 0.057 to 0.077),
p = 0.0005. Success: the CI excludes 0.** The Exp 2b improvement carries over to IU, but it is smaller than on
MIMIC test, where the same pair differs by 0.174.

| IU | micro-F1-14 | macro-F1-14 | RadGraph F1 (partial) | IU − MIMIC test micro-F1 |
|---|---|---|---|---|
| G-ENC | 0.481 (0.465–0.498) | 0.195 | 0.293 | 0.000 |
| G1 | 0.414 (0.398–0.430) | 0.106 | 0.284 | +0.107 |
| L* (labels only) | 0.436 | 0.152 | 0.287 | +0.088 |
| LLaVA-Rad *(contaminated, descriptive)* | 0.529 | 0.364 | 0.213 | −0.033 |

- **X-sec (RadGraph F1, G-ENC − G1).** +0.008 (0.005 to 0.011), p = 0.0005, rejected (a single test).
- **Descriptive.** G-ENC − L\* = +0.045 (0.037 to 0.054). G-ENC − LLaVA-Rad = −0.048, but LLaVA-Rad is
  contaminated on IU.
- **Assertion rates.** G-ENC over-asserts No Finding (assertion rate − prevalence +0.47) and under-asserts Lung
  Opacity (−0.13).
- **Classifiers.** Macro-AUROC on the IU CheXbert labels is descriptive: K-ENS3 0.839, K-RAD 0.828, C2 0.820,
  C1 0.804, C4-lab 0.725. K-ENS3 − C2 = +0.019 (0.014 to 0.024). ECE-15 is 0.03–0.035 for all classifiers.

## VinDr-CXR test (3,000 images, radiologist labels, image-level bootstrap; clean for all systems)

| VinDr | label micro-F1 (10 labels) | macro-F1 | macro-AUROC-7 |
|---|---|---|---|
| G-ENC | 0.652 (0.634–0.669) | 0.279 | — |
| G1 | 0.579 | 0.124 | — |
| L\* | 0.613 | 0.214 | — |
| LLaVA-Rad | 0.702 (0.686–0.716) | 0.434 | — |
| K-ENS3 / K-RAD / C2 / C1 / C4-lab | — | — | 0.930 / 0.914 / 0.908 / 0.901 / 0.813 |

- **X-rep (Holm, 2 tests).** Both comparisons are rejected:
  - G-ENC − G1 = **+0.073 (0.065 to 0.082)**.
  - G-ENC − LLaVA-Rad = **−0.050 (−0.062 to −0.038)**. LLaVA-Rad is better on this clean external set.
- **X-cls (single test).** K-ENS3 − C2 = **+0.021 (0.018 to 0.025)**, p = 0.0005.
- **Calibration (descriptive).** Every classifier under-predicts on VinDr: calibration-in-the-large is +0.02 to
  +0.035, and ECE-15 is 0.056–0.069, compared with 0.03 on IU.

## CheXpert valid (200 studies; secondary, descriptive only; contaminated for G-ENC, K-ENS3, K-RAD, LLaVA-Rad)

**Do not interpret these results (D-E7-8).**

- **What is wrong.** Every classifier gives macro-AUROC-5 of 0.53–0.54, close to chance. That includes K-RAD,
  whose encoder saw CheXpert. Calibration-in-the-large is +0.12 to +0.13.
- **Likely cause.** The reference labels look misaligned with the images, judging from a structural check that
  does not use any score. The reference is the CheXpert Plus `report_fixed.json` labels (A-E7-9). These should be
  identical across images of the same study, but they differ inside 27 of the 31 multi-image studies.
- **Report label F1 (also unreliable).** G-ENC 0.326, G1 0.287, LLaVA-Rad 0.361, L\* 0.299.
- **Decision.** No rerun was made and nothing was tuned. The dataset had no hypothesis tests.

## Subgroups on MIMIC test (T1–T8; patient-cluster bootstrap with shared draws)

Each interaction is level a − level b. Holm is applied within family S (15 tests) and within S-gap (8 tests).

| Factor (a − b) | G-ENC F1 a / b | G-ENC interaction | K-ENS3 AUROC interaction | S-gap (G-ENC − LLaVA-Rad) | MDD G-ENC / K-ENS3 |
|---|---|---|---|---|---|
| S1 PA − AP | 0.395 / 0.507 | **−0.112 (−0.157, −0.071)** | **+0.058 (0.037, 0.077)** | −0.029 (−0.063, 0.006) | 0.061 / 0.032 |
| S2 portable − non-portable (AP) | 0.520 / 0.405 | **+0.115 (0.067, 0.164)** | −0.033 (−0.064, 0.001) | −0.002 | 0.079 / 0.037 |
| S3 lateral yes − no | 0.396 / 0.519 | **−0.123 (−0.160, −0.089)** | **+0.059 (0.042, 0.076)** | −0.019 | 0.055 / 0.032 |
| S4 normal − abnormal | 0.437 / 0.491 | −0.054 (−0.100, −0.007) | n/a | +0.034 | 0.076 / — |
| S5 MS-CXR yes − no | 0.516 / 0.421 | **+0.095 (0.054, 0.137)** | −0.032 (−0.057, −0.007) | +0.025 | n/e |
| S6 fallback − sectioned | 0.523 / 0.475 | +0.048 (0.013, 0.087) | −0.025 (−0.052, −0.002) | +0.029 | 0.055 / 0.044 |
| S7 F − M | 0.514 / 0.458 | +0.055 (0.009, 0.103) | +0.008 | +0.030 | 0.060 / 0.035 |
| S8 ≥75 − <60 | 0.489 / 0.478 | +0.011 (−0.050, 0.081) | −0.041 (−0.067, −0.012) | +0.013 | 0.089 / 0.043 |

- **Holm rejections in family S (6 of 15).** G-ENC: S1, S2, S3, S5. K-ENS3: S1, S3.
- **Family S-gap.** No rejection in 8 tests. The G-ENC − LLaVA-Rad gap does not change detectably across
  subgroups.
- **Below the MDD.** Interactions smaller than the MDD shown read "not detectable", not "consistent".
- **What the rejections mean.** Report quality is lower on PA studies and studies with a lateral image. Both
  factors mark outpatient-type studies, and S1 and S3 overlap heavily. Report quality is higher on portable AP
  and MS-CXR subjects. The classifier shows the opposite pattern for S1 and S3. These are associations, not
  causal effects.
- **S4 (descriptive, val thresholds).**
  - In normal studies, at least one pathology was called by G-ENC in 0.40 of studies, LLaVA-Rad 0.52 and
    K-ENS3 0.59.
  - In abnormal studies, the miss rate (no true pathology called) was G-ENC 0.44, LLaVA-Rad 0.28 and K-ENS3 0.18.

## Robustness on MIMIC audit_test (T9–T17; end-to-end; clean = Phase 7 outputs)

- **Levels.** Levels L1/L2/L3 are calibrated to SSIM 0.95/0.85/0.70; rotation uses 5/10/15°. As the user
  decided, L1–L2 is the realistic range. L3 is extreme for blur (σ 46 px) and resolution (11 px).
- **Clean micro-F1 on audit_test.** G-ENC 0.442, G1 0.287.
- **Noise, gamma, rotation (R1, R5, R6).** All systems stay flat to L3. G-ENC retains 0.99, 0.99 and 0.97.
- **Blur, JPEG, resolution at L1–L2.** G-ENC changes by at most 0.02. The exception is JPEG L2 (q 13), at −0.018.
- **Blur, JPEG, resolution at L3.** G-ENC falls to 0.296, 0.310 and 0.122.
- **Family R (Holm, 6 tests at L3; ΔG-ENC − ΔG1).** Rejected for R2 −0.041, R3 −0.141 and R4 −0.140. Not
  rejected for R1 +0.012, R5 −0.009 and R6 −0.006. G-ENC loses more in absolute terms, partly because it starts
  from a higher baseline. G1 shows no drop at R3 L3 (0.296 vs clean 0.287). Retained performance, G-ENC / G1:
  R2 0.89 / 0.84, R3 0.88 / 0.96, R4 0.76 / 0.75.
- **Family R-ext (Holm, 6 tests; 304 studies; ΔG-ENC − ΔLLaVA-Rad).** Rejected, in G-ENC's favour, for blur L2
  +0.206, blur L3 +0.318, resolution L2 +0.208 and resolution L3 +0.152. Not rejected for noise L2/L3.
  - LLaVA-Rad falls from 0.563 to 0.349 already at blur L2 (σ 3.5 px) and to 0.353 at resolution L2 (159 px).
    G-ENC stays at 0.48–0.49 under the same corruptions.
  - LLaVA-Rad outputs stayed non-empty with normal length on every corruption (e.g. 86 tokens at blur L2). Its
    noise rows match clean (0.565–0.572 vs 0.563), so the lossless-PNG input path is not the cause.
- **Classifiers (descriptive).** Macro-AUROC-9 for K-ENS3 is 0.786 clean, 0.608 at R2 L3, 0.688 at R3 L3 and
  0.585 at R4 L3. All other families and levels change it by at most 0.014. C2, C1, K-RAD and C4-lab follow the
  same pattern.

## Compute

This phase used about 26 GPU-h of generation (LLaVA-Rad 12.6, G-ENC 7.8, G1 4.6, L\* 0.9). Caches, classifiers
and labelling add an estimated 4–6 h. The experiment total is about 43–45 GPU-h, against a ceiling of 50.

## Limitations

- IU and VinDr have no patient IDs, so their bootstraps are study- or image-level.
- The IU reference labels are CheXbert labels of the report text, not radiologist labels.
- G-ENC was run with one seed.
- The decoupled robustness mode (exploratory) was not run, because it is not in the access plan.
- CheXpert valid is unusable as built (D-E7-8).
- LLaVA-Rad is contaminated on IU and CheXpert valid.
