# Experiment 6: Uncertainty and selective reporting (test results and report)

Design: `DESIGN.md` (user decisions D1-D13, 2026-11-18). Freeze: `ANALYSIS_FREEZE.json` (9755822,
user-approved 2026-11-27). Raw aggregates: `test_results.json`, `rexval_results.json`; val development:
`VAL_FINDINGS.md`, `val_results.json`. This file serves as the design's `TEST_RESULTS.md`. Aggregates only.
No MIMIC text or row-level data is included. All scorers (CheXbert, GREEN, RadGraph) ran locally.

## 1. What was tested

- **System.** G-ENC (Exp 2b ckpt100, greedy decoding), one seed.
- **Outcome.** E1: the report has at least 1 CheXbert false assertion or omission over the 12
  pathology labels, against the reference labels of `target_original`.
- **Risk model R.** Fit on D-fit and frozen before any test access: an L2 logistic regression on
  {U1 K-ENS3 entropy, U5 sampling disagreement}, Platt-calibrated on D-cal.
- **Comparators.**
  - B-best: the best single free signal, U1 K-ENS3 entropy.
  - H0: the legacy hallucination score of `CXRayGPT/core.py`.
- **Bands.** Fixed on D-cal: τ_A = 0.563 for auto-draft and τ_X = 0.971 for abstain.
- **Test set.** The full test split: 2,986 studies from 289 patients. CIs come from a
  patient-cluster bootstrap (B = 2,000, seed 20261015), with Holm correction within families.
- **Test access.** Ten planned accesses, all logged once: ReXVal, then T1-T9. T5 is logged under
  the TTA cache step, `feature_cache`. Nothing was selected or tuned on test.
- **GPU time.** 10.2 GPU-h on test and 26.1 GPU-h for the whole experiment, within the 30 h
  ceiling.

## 2. Gate V: ReXVal validation of the error definition (`REXVAL_RESULTS.md`)

| Check | Kendall τ_b [95% CI] | Rule | Result |
|---|---|---|---|
| V1: E1-count vs radiologist mean significant errors | 0.414 [0.286, 0.522] | ≥ 0.30, CI > 0 | **pass** |
| V4: GREEN significant count | 0.744 [0.661, 0.810] | ≥ 0.30, CI > 0 | pass |
| V2: FA vs false finding / OM vs omitted finding | 0.453 / 0.328 | reported | |
| Anchors (negated): BLEU-2 / RadGraph F1 | 0.428 / 0.572 | no rule | |

- **Decision.** By the design 3.2 fallback, E1 stays primary with the "error" wording, and G6-V
  passes. E1-count tracks radiologist judgement less closely than GREEN or RadGraph do. It is a
  validated but coarse error definition: it does not cover location, severity or comparisons.
- **Overlap.** 48 of the 50 ReXVal studies are in our test split, from 39 patients. Only reference
  and third-party candidate texts were scored.

## 3. Primary results (test, n = 2,986)

E1 prevalence on test is **0.841**, against 0.624 on D-cal. The shift is large.

| Risk | AUROC | AURC | E-AURC | ECE (15 equal-mass bins) | Calibration slope | Risk drop at 80% coverage |
|---|---|---|---|---|---|---|
| **R** | **0.784** | **0.690** | 0.141 | 0.037 | 0.744 | 0.031 |
| B-best (U1 K-ENS3) | 0.778 | 0.693 | 0.143 | 0.036 | 0.777 | 0.028 |
| H0 (legacy) | 0.648 | 0.762 | 0.213 | 0.123 | 0.459 | 0.020 |
| R, isotonic (sensitivity) | 0.779 | 0.693 | 0.144 | 0.032 | 0.630 | 0.030 |

The random-ranking AURC is 0.841 and the oracle AURC is 0.549.

Paired differences (patient-cluster bootstrap, Holm within families):

| Comparison | Point [95% CI] | Holm p | Result |
|---|---|---|---|
| F1: ΔAURC R − B-best | −0.0025 [−0.0055, 0.0003] | 0.076 | not significant |
| F1: ΔAURC R − H0 | −0.072 [−0.087, −0.058] | 0.001 | R better |
| F2: ΔAUROC R − B-best | +0.006 [−0.002, +0.014] | 0.13 | not significant |
| F2: ΔAUROC R − H0 | +0.136 [+0.110, +0.164] | 0.001 | R better |

- **R against B-best.** Before the test run, the freeze stated that the R − B-best comparison is
  underpowered: the test MDD for ΔAURC was 0.0032, and the D-cal effect was −0.0007. The observed
  test effect, −0.0025, lies in that range, and the CI includes 0. Combining the two signals is not
  shown to beat the best single signal.
- **R against H0.** The legacy H0 score is clearly worse than R on both ranking and calibration.

## 4. Gate G6 (design 8)

| Criterion | Test | Result |
|---|---|---|
| G6-V: ReXVal V1 | τ_b 0.414 | pass |
| G6-a: R beats B-best (F1 Holm, ΔAURC < 0, ΔAUROC CI > 0) | see §3 | **fail** |
| G6-b: ECE ≤ 0.05 and the slope CI contains 1 | ECE 0.037 [0.033, 0.058]; slope 0.744 [0.660, 0.832] | **fail** |
| G6-c: risk drop at 80% coverage CI > 0 and monotonicity ≥ 0.9 | 0.031 [0.023, 0.037]; 1.00 | pass |

- **Verdict.** R is **not a validated risk model**, so `validated_risk_model = false`.
- **G6-a.** On D-cal the gate preview had already shown that G6-a fails.
- **G6-b.** This failure is new on test. The ECE stays small, but the slope of 0.74 and the
  intercept of +0.23 show under-prediction at the low-risk end. In the lowest-risk bin the mean
  predicted risk is 0.27 and the observed rate 0.38. In the second bin they are 0.46 and 0.67.
  This is consistent with the prevalence shift from D-cal (0.62) to test (0.84). The val set
  mixes the selection and off-selection subsets, while test has more abnormal studies.

## 5. Selective reporting bands (frozen thresholds)

| Band | D-cal coverage / E1 rate | Test coverage / E1 rate |
|---|---|---|
| Auto-draft (risk < τ_A) | 44.7% / 0.311 | **14.1%** / **0.533** |
| Review | 45.3% / 0.856 | 68.5% / 0.875 |
| Abstain (risk ≥ τ_X) | 10.0% / 0.967 | 17.5% / 0.958 |

- **Auto-draft band.** The τ_A target was a selective risk of at most 0.5 × the overall rate. On
  test, the auto-draft band holds 0.63 × the overall rate, and half its reports still contain an
  error. The band ordering holds, and so does monotonicity.
- **Risk-coverage curve.** Selective risk is 0.36 at 5% coverage, 0.46 at 10%, 0.59 at 20% and
  0.74 at 50%, against 0.84 at full coverage.
- **Use.** No coverage level gives a low-error automatic tier for this system on test.

## 6. Secondary analyses

- **Single signals (F3, Holm, AUROC vs 0.5).** 19 of 21 signals differ from chance. The
  exceptions are U7 max sentence length and U4 finding-token NLL.
  - The strongest are U1 K-ENS3 (0.778), U1 C2 (0.769), U1 G-ENC-cls, U3a and U5 disagreement
    (0.763 each), U3b prompt deviation (0.755) and U5 vote entropy (0.746).
  - Teacher-forced LM signals (U4) reach 0.70-0.71. Prompt-free and TTA counterfactuals reach
    0.66 and 0.57. Style (U7) and OOD (U8) are at most 0.60 and 0.56.
  - U3c (ensemble spread) is inverted at 0.36.
  - Classifier-side uncertainty carries most of the signal. The generator's own token uncertainty
    is weaker.
- **Label level (F4).** The label-level model beats the negated K-ENS3 margin on macro AUROC:
  0.764 against 0.676, Δ +0.088 [+0.078, +0.098], p < 0.001.
- **S1 radiologist reference.** On the 589 test studies with radiologist labels, E1 prevalence is
  0.837.
  - AUROC: R 0.740, B-best 0.703, H0 0.635.
  - AURC: R 0.702, B-best 0.714, H0 0.761.
  - The ranking of methods matches the CheXbert reference, with lower AUROCs.
- **E-GREEN** (count loss on the 1,011-study test subset).
  - Count-AURC: R 4.23, B-best 4.20, H0 4.62; random 5.18, oracle 3.26.
  - R and B-best are equal within noise, and both beat H0.
- **False reassurance** (E1 errors in the auto-draft band; frozen Exp 3 taxonomy): 317 errors in
  224 reports.
  - Primary category: **prompt copying 89%** (280 confirmed by TTA), visual neglect 9.5%, image
    misread 1.3%, language 0.3%.
  - Across all errors: prompt copying 44%, visual neglect 25%, language 23%, misread 7%.
  - Low-risk errors are therefore mostly confident copies of a wrong injected label. The
    uncertainty signals cannot flag these errors, because generator and classifier agree.
- **G1 comparison (D11, descriptive; G1's own E1 0.871).**
  - G1 signals rank about as well as G-ENC's: U3a 0.781, U1 C4-lab 0.747 (1,655 covered studies),
    U3b 0.739, U1 G1-cls 0.731, U4 0.69-0.73, H0 0.677.
  - The design expected U3b (prompt deviation) to carry no signal for G1. That expectation is not
    met: U3b AUROC is 0.739 [0.704, 0.770].
  - All G1 signals are weaker than on val; for example, U3a is 0.853 on D-cal.

## 7. Conclusions

1. **The error definition is validated.** E1 passes the ReXVal gate (τ_b 0.414), so "error"
   wording is allowed. GREEN agrees more strongly with radiologists (0.744).
2. **Combining signals adds nothing.** The risk model R ranks reports usefully (AUROC 0.784) and
   clearly beats the legacy H0 score (ΔAUROC +0.136). It does not beat the single K-ENS3 entropy
   signal, as the underpowered statement made before the test run anticipated.
3. **The frozen calibration and bands do not transfer under the prevalence shift.** Calibration
   slope is 0.74, and the auto-draft band covers 14% of reports with an error rate of 0.53. The
   gate fails (G6-a, G6-b), so selective reporting is **not supported** as a safety mechanism for
   G-ENC.
4. **Most low-risk errors are prompt copying.** They come from wrong injected classifier labels
   that the generator repeats. That failure mode sits upstream, in the label source, and output
   uncertainty cannot remove it.
5. **Hand-off to Experiment 7.** The frozen R is handed to Experiment 7 (external data) as is.
   Recalibration on external data is a matter for its own protocol.

## 8. Limitations

- One G-ENC seed.
- The outcome is CheXbert-based: no location, severity or recommendation errors.
- The ReXVal validation rests on 50 studies.
- The comparison of R against B-best was underpowered by design.
- The val-test prevalence shift was not modelled; no recalibration was allowed on test.
- G1's C4-lab uncertainty covers only 1,655 test studies (the Exp 3 classifier file).
- No figures were rendered. The reliability bins and risk-coverage tables are in
  `test_results.json`.
