# Experiment 1 — power and precision justification (condition B, U-Zero)

Date: 2026-10-15. Seed: 20261015. CPU only. All numbers are for the primary input condition
`one_frontal_per_study`, using the U-Zero labels in `download_plan_B/download_plan.csv`. This
is an image-download plan, so report-target filtering has not been applied yet. It may remove
a few studies per split, and the numbers should be regenerated on the locked cohort.

Reproduce:

```
/home/shravan/anaconda3/bin/python3 scripts/make_train_subset.py          # ~1.7 min
/home/shravan/anaconda3/bin/python3 scripts/power_analysis_experiment1.py # ~2 min
```

Outputs: `power_analysis.json` (every number below), `power_analysis_tables.md` (full tables,
appended at the end of this file), `figures/train_subset_prevalence.png`,
`figures/auroc_ci_halfwidth_test_vs_val.png`, and `download_plan_B/train_subset_*`.

## 1. Bottom line

1. **Test-set and validation-set precision do not depend on how much train is downloaded.**
   Val (11,927 studies) and test (3,041 studies) are always downloaded in full, at natural
   prevalence. Everything in sections 3 and 4 is the same under the half and the full plan.
2. **A half-size train set is defensible, and the subset preserves prevalence almost exactly.**
   93,963 studies from 27,752 whole patients (46.25% of eligible train). The largest per-label
   prevalence deviation is 6.8e-6 absolute and 0.031% relative (Fracture). The PA:AP ratio is
   0.65259 vs 0.65260, and the studies-per-patient distribution is preserved exactly within
   each patient-size class.
3. **One label falls below 1,000 train positives in the subset: Pleural Other** (792 in the
   subset, 1,712 in full train). Fracture (1,787) is the next lowest. These two are the labels
   where downloading full train would help most.
4. **The binding constraint on precision is the test set, not train.** Test has 289 patients
   and 3,041 studies (10.5 studies per patient, up to 74). Under i.i.d. assumptions the AUROC
   95% CI half-widths are already 0.05–0.07 for the five rarest labels (at AUROC 0.80).
   Patient clustering inflates them further (section 4). Halving train is expected to cost
   less AUROC than that uncertainty on most labels (section 5).
5. **Recommendation: download val + test + the half subset now (108,931 images, 49.94% of
   condition B).** Prespecify a learning-curve check on validation (section 6). Download
   `train_remainder_paths.txt` if that check, or the Pleural Other and Fracture results,
   calls for it. Prefer full train if bandwidth allows, because it removes a reviewer
   objection at small cost (section 6).

## 2. Train subset: arithmetic and method

| Quantity | Value |
|---|---|
| All condition-B images (train + val + test) | 218,132 |
| Val + test (always downloaded in full) | 14,968 (11,927 + 3,041) |
| Eligible train studies / patients | 203,164 / 60,009 |
| Train fraction used (`--fraction`, default) | 0.4625 |
| Train target = round(0.4625 × 203,164) | **93,963 studies = 93,963 images** |
| Subset patients | **27,752** (46.25% of train patients) |
| Total download | 108,931 images = **49.94%** of 218,132 |
| Exact half for reference | 109,066 images, which needs 94,098 train studies (fraction 0.463163). Use `--target-total-fraction 0.5` |
| Remainder (to reach full train) | 109,201 studies / 32,257 patients, ordered in `train_remainder_paths.txt` |

**Method** (`scripts/make_train_subset.py`). The unit is the patient: all studies of a
selected patient are kept, and no patient is split.

1. **Patient profiles.** Each patient is summarised as: number of studies m; study-level
   positive counts for the 14 labels; raw-CheXpert uncertain (−1) counts for the 13 labels
   that have them (so U-Ones prevalence is preserved too); PA count; lateral-available count;
   patient-level "any positive" flags for each label; and a studies-per-patient bin. That is
   51 balanced features.
2. **Systematic sampling.** Patients are sorted by (m, rarest positive label carried, view
   pattern, seeded random key), and an equal-probability systematic sample is drawn. Handling
   the rarest label first follows iterative stratification (Sechidis, Tsoumakas & Vlahavas,
   ECML-PKDD 2011).
3. **Exact total.** Single patients are added or removed until the study count is exactly
   93,963.
4. **Balancing refinement.** Seeded swaps exchange one selected and one unselected patient
   *with the same number of studies*. A swap is accepted when it lowers the sum of squared
   standardised deviations, using SE = sqrt(p(1−p)/n·(1−f)). This is balanced sampling in the
   spirit of the cube method (Deville & Tillé, Biometrika 2004). Same-size swaps keep the
   study total and the studies-per-patient distribution unchanged. 1,407 swaps were accepted
   out of 30,000 tried.
   - Before refinement: Σz² = 74.3, max |z| = 3.70. A simple random sample would give
     Σz² ≈ 51.
   - After refinement: Σz² = 0.0075, max |z| = 0.029.
5. **Determinism.** Re-running produced byte-identical paths, manifest, remainder and
   prevalence files. Checksums are in `download_plan_B/train_subset_checksums.sha256`, which
   also hashes both inputs.

**Balance achieved** (see `figures/train_subset_prevalence.png` and
`download_plan_B/train_subset_prevalence.csv`):

- **Label prevalence (U-Zero):** max |Δ| = 6.8e-6 absolute; max relative = 0.031%
  (Fracture). Across all 51 features: max |Δ| = 3.6e-5.
- **Views:** full train has PA 80,228 / AP 122,935 / AP AXIAL 1; the subset has
  PA 37,105 / AP 56,857 / AP AXIAL 1. The PA:AP ratio is 0.652600 vs 0.652591.
- **Studies per patient:** mean 3.3856 vs 3.3858; identical quartiles, p90 (8), p99 (27)
  and max (156). Within each size class with at least 50 patients, between 44.8% and 47.1%
  of patients are selected.
- **Rare labels keep their positives in proportion.** The expected share is 0.4625; each
  label's share of full-train positives is:

  | Label | Subset share |
  |---|---|
  | Pleural Other | 0.4626 (792 / 1,712) |
  | Fracture | 0.4624 (1,787 / 3,865) |
  | Lung Lesion | 0.4625 (2,537 / 5,485) |
  | Enlarged Cardiomediastinum | 0.4626 (2,956 / 6,390) |
  | Pneumothorax | 0.4624 (4,372 / 9,454) |

**Download order (early-stop safety).** `train_subset_paths.txt` is written in download order.
`scripts/download_mimic_jpg.py` submits paths in file order with a bounded in-flight window,
so file order is the download order. The order is built in two steps:

1. **Systematic interleaving.** Strata are (studies-per-patient bin, rarest positive label,
   view pattern). Patients are shuffled within each stratum and given the key
   (studies before the patient in its stratum + m/2) / stratum studies. Sorting on this key
   interleaves strata in proportion to their study counts, so any prefix holds roughly the
   right share of every stratum.
2. **Greedy look-ahead.** Walking the interleaved list, the next patient is chosen from the
   next 1,024 candidates as the one that keeps the running prefix's standardised deviation
   smallest.

All studies of a patient are contiguous. A download that stops early is therefore a set of
whole patients plus at most one partial patient. Drop that partial patient, or finish it, so
the patient-level guarantee holds. Measured prefix balance (`train_subset_summary.json`,
`download_order.prefix_checks`):

| Prefix of subset | Studies | Patients | Max abs Δ prevalence | Max rel Δ (label) | PA share | Studies/patient |
|---|---|---|---|---|---|---|
| 5% | 4,700 | 1,506 | 0.0018 | 3.1% (Pneumothorax) | 0.3947 | 3.12 |
| 10% | 9,402 | 2,941 | 0.0008 | 2.8% (Pleural Other) | 0.3943 | 3.20 |
| 25% | 23,491 | 7,226 | 0.0003 | 1.5% (Pleural Other) | 0.3949 | 3.25 |
| 50% | 46,990 | 14,229 | 0.0003 | 0.4% | 0.3947 | 3.30 |
| 75% | 70,488 | 21,186 | 0.0002 | 0.3% | 0.3949 | 3.33 |
| 100% | 93,963 | 27,752 | 0.000007 | 0.03% | 0.3949 | 3.39 |

Full train has PA share 0.3949 and 3.39 studies per patient. Early prefixes slightly
under-represent the heaviest-utiliser patients; for example, the 5% prefix has a mean of 3.12
studies per patient. The same procedure orders the remainder, so subset + remainder is the
full train split. The subset prefixes are nested, balanced training sets, which is useful
for the learning-curve check in section 6.

## 3. Validation and test at natural prevalence (i.i.d. view)

Hanley & McNeil (1982) SE of AUROC; 95% half-width = 1.96·SE. Full per-label tables are in
the appendix and `power_analysis.json`. Selected values at AUROC 0.80, i.i.d. half-width:

| Label | Test pos / patients | Test HW | Val pos / patients | Val HW |
|---|---|---|---|---|
| Support Devices | 1,061 / 178 | 0.018 | 3,416 / 900 | 0.010 |
| Pleural Effusion | 990 / 178 | 0.018 | 2,799 / 766 | 0.010 |
| Lung Opacity | 974 / 218 | 0.018 | 2,590 / 1,104 | 0.011 |
| Pneumonia | 309 / 137 | 0.030 | 820 / 527 | 0.019 |
| Consolidation | 191 / 96 | 0.038 | 552 / 317 | 0.022 |
| Enlarged Cardiomediastinum | 132 / 87 | 0.046 | 344 / 255 | 0.028 |
| Lung Lesion | 108 / 65 | 0.051 | 345 / 214 | 0.028 |
| Pneumothorax | 94 / 40 | 0.054 | 535 / 197 | 0.023 |
| Fracture | 78 / 50 | 0.059 | 263 / 176 | 0.032 |
| Pleural Other | 52 / 25 | 0.073 | 116 / 82 | 0.049 |

At AUROC 0.90 the half-widths shrink by roughly a quarter; for example, Pleural Other on test
goes from 0.073 to 0.056.

The other metrics are estimated as follows:

- **Sensitivity and specificity.** Wilson 95% half-width at an operating point of 0.80. On
  test, sensitivity ranges from 0.024 (Support Devices) to 0.107 (Pleural Other).
  Specificity is at most 0.018 on test because negatives are plentiful.
- **AUPRC.** There is no closed form, so the SD of average precision is estimated by Monte
  Carlo: 400 draws of binormal scores with the real labels and AUROC fixed. On test at
  AUROC 0.80 the half-widths are 0.024–0.070. AUPRC itself is low for rare labels; for
  example, the expected AUPRC is about 0.11 for Pleural Other at AUROC 0.80. Report it
  alongside prevalence and never compare it across splits with different prevalence.
- **Paired minimum detectable difference** (two models on the same test set, 80% power,
  α = 0.05, assumed inter-model correlation r = 0.7, i.i.d.). It is 0.019–0.026 for the
  seven most common labels, 0.034–0.042 for Pneumonia and Consolidation, and 0.051–0.081 for
  the five rarest. This assumption needs checking with real
  model outputs.

## 4. Patient clustering (design effect)

**Why clustering matters more for test.** Test is far more clustered than train or val:

| Split | Studies per patient (mean) | Max | m* = Σm²/Σm |
|---|---|---|---|
| Test | 10.52 | 74 | 22.7 |
| Val | 3.27 | 95 | 11.1 |
| Train | 3.39 | 156 | — |

The official test split is enriched for heavy-utiliser patients. Studies from the same
patient are not independent, so i.i.d. CIs are too narrow.

**Label design effect.** For each label we estimate the pooled within-patient pairwise
correlation (ICC) of the binary label and set deff = 1 + (m* − 1)·ICC. With this ICC
estimator, deff is exactly the ratio of the cluster-robust variance of the prevalence to the
binomial variance. The one-way ANOVA ICC, which weights patients more evenly, is stored for
reference but not used.

| Test | Range |
|---|---|
| ICC | 0.019 (Enlarged Cardiomediastinum) – 0.377 (Pleural Effusion) |
| Design effect | 1.41 – 9.18 |
| Effective N | 331 – 2,158 (out of 3,041 studies) |
| Effective positives | 18 (Pneumothorax: 94 positives in 40 patients), 20 (Pleural Other) – 266 (Lung Opacity) |

On val, deff ranges from 1.0 (No Finding, negative ICC) to 9.0 (Support Devices). Persistent
findings such as devices and effusions in a few ICU patients with many studies drive the
largest values.

Feeding the effective n1 and n0 into Hanley–McNeil gives the "clustered" half-widths in
`figures/auroc_ci_halfwidth_test_vs_val.png`. At AUROC 0.80 on test these are 0.034–0.064
for the common labels and 0.054–0.125 for the rare ones. Pneumothorax (0.125) and Pleural
Other (0.119) are the worst.

**The label deff is a conservative planning bound for AUROC, not the expected inflation.**
AUROC conditions on the labels. What inflates its variance is correlation of model *errors*
within a patient, not correlation of the labels. A cluster-bootstrap simulation checks this.
It uses the real labels and patient structure, binormal scores at AUROC 0.85, and a patient
random effect that carries a share τ² of the score-noise variance. For each setting it
compares the variance from 400 patient-level bootstrap resamples with the variance from 400
study-level resamples:

| Patient-level share of score noise | Test variance ratio | Val variance ratio |
|---|---|---|
| τ² = 0 | ≈ 1.0 (0.7–1.5) | ≈ 1.0 (0.8–1.25) |
| τ² = 0.3 | median 1.5 (1.0–3.1) | median 1.6 (1.0–2.7) |
| τ² = 0.6 | median 2.5 (1.6–5.1) | median 2.2 (1.1–4.3) |

When errors are uncorrelated within a patient (τ² = 0), clustering of the labels alone
leaves AUROC variance roughly unchanged. Each ratio comes from a single synthetic draw with
B = 400, so per-label values are noisy (±20–30%, more for labels whose positives sit in a
few patients).

**Planning conclusion.** Expect the true test AUROC half-widths to fall between the i.i.d.
column and the clustered column. A realistic multiplier on the half-width is about
sqrt(1.5–2.5), roughly ×1.2–1.6. Pneumothorax, Pleural Other, Fracture and Lung Lesion
would then have half-widths of about 0.06–0.12 on test.

**Reporting rule (prespecified).** All test and val CIs must use a patient-level cluster
bootstrap (resample patients, keep all their studies) or the clustered-ROC method of
Obuchowski (Biometrics 1997). Never resample studies independently. Also report the
effective N.

**Implications for the analysis plan.**

- **Primary endpoints:** macro-AUROC over the 14 labels and the well-powered labels. On
  test these are the nine labels with at least 190 positives and at least 96 positive
  patients: Atelectasis, Cardiomegaly, Consolidation, Edema, Lung Opacity, No Finding,
  Pleural Effusion, Pneumonia, Support Devices.
- **Secondary, descriptive only:** Enlarged Cardiomediastinum, Lung Lesion, Pneumothorax,
  Fracture and Pleural Other. Show their CIs and make no between-model claims about them
  unless the cluster-bootstrap CI of the paired difference excludes 0.
- **Thresholds:** tune on val only, as the plan requires. Val has 116 to 4,130 positives per
  label (82 to 2,439 positive patients), so operating points for Pleural Other (116
  positives, 82 patients) will be noisy. The Wilson half-width of sensitivity there is about
  0.07–0.10.

## 5. Training-set size

**Positives per label, full train vs subset** (full table in the appendix):

| Label | Full train | Subset | ≥ 1,000 in subset? |
|---|---|---|---|
| Pleural Other | 1,712 | **792** | **No (flagged)** |
| Fracture | 3,865 | 1,787 | yes |
| Lung Lesion | 5,485 | 2,537 | yes |
| Enlarged Cardiomediastinum | 6,390 | 2,956 | yes |
| Pneumothorax | 9,454 | 4,372 | yes |
| Consolidation | 9,577 | 4,429 | yes |
| Pneumonia | 14,446 | 6,681 | yes |
| Common labels (Atelectasis … No Finding) | 24k–68k | 11k–31k | yes |

No label has fewer than 1,000 positives in full train.

**Published evidence (qualitative only).** Dunnmon et al., *Radiology* 2019, "Assessment of
convolutional neural networks for automated classification of chest radiographs", reported
diminishing returns from training-set size. A binary normal-vs-abnormal CXR classifier trained
on about 20,000 images performed only slightly worse than one trained on about 200,000. That
was a binary triage task, not 14-label classification, and the exact figures should be
checked against the paper before it is cited in the manuscript.

**Assumptions, not established here:**

- (a) Per-label AUROC grows roughly log-linearly with the number of positives and flattens
  past a few thousand positives. A pretrained encoder flattens the curve further.
- (b) Halving train therefore costs common labels (more than 10k subset positives) roughly
  ≤0.01 AUROC. Labels with fewer than 3k subset positives may lose more: Pleural Other,
  Fracture, Lung Lesion, Enlarged Cardiomediastinum.
- (c) Every model arm in Experiment 1 and later experiments trains on the same subset, so
  between-method comparisons stay internally valid. What changes is absolute comparability
  with published MIMIC-CXR baselines trained on all of train. Disclose it.

**Key comparison.** For common labels, the plausible loss from halving train (≤0.01, assumed)
is below the test-set i.i.d. AUROC half-width (0.018–0.023) and well below the clustered one.
The test set could not reliably detect the loss. For Pleural Other and Fracture the loss could
be larger, but those labels are already descriptive-only on test because of the
52 / 25-patient and 78 / 50-patient test positive counts.

## 6. Recommendation: half vs full

**Download val + test + the half subset now**
(`download_plan_B/train_subset_paths.txt`, 93,963 images, in balanced order). Record the
decision in `protocol.json` before any model is trained, so that it is not data-dependent.
Record the seed (20261015), the fraction (0.4625) and the SHA-256 of
`train_subset_manifest.csv` from `train_subset_checksums.sha256`. The reasons:

1. **Test and val precision are identical under both options.** They are always complete and
   at natural prevalence, and test, with clustering, is the limiting factor for every claim.
2. **The subset is a faithful miniature of train.** Prevalence (U-Zero and uncertain), view
   mix, lateral availability and studies-per-patient all match to within 0.03% relative.
3. **Only Pleural Other drops below 1,000 positives,** and that label is underpowered on test
   regardless of train size.
4. **The plan stays reversible.** `train_remainder_paths.txt` turns the subset into full
   train without re-downloading anything, and its own order is balanced.

**Prespecified escalation rule** (uses validation only):

1. Train the primary model on the 50% and 100% prefixes of the subset. These are nested and
   balanced.
2. If macro-AUROC on val improves by more than 0.005, or any well-powered label improves by
   more than 0.01, from the 50% prefix to the 100% prefix, the learning curve has not
   flattened. Download the remainder and train the final models on full train.
3. Otherwise report the half-train result with this justification and the learning-curve
   figure.

**When to prefer full train outright.** If bandwidth allows, choose full train when the
manuscript's main claim is absolute performance against published full-MIMIC baselines, or
when Pleural Other and Fracture results matter to the claims. At the S3 rate noted in
`PROGRESS.md` (about 8 images/s), the remainder (109,201 images) is roughly 3.8 hours of
download. In that case the subset is still useful as the first block of the order.

## Appendix: full tables (generated, `power_analysis_tables.md`)

Column key: HW = 95% CI half-width; "clustered" = label design-effect adjustment (a
conservative bound); "Eff." = N / deff. The simulation table reports the variance ratio of a
patient-level vs a study-level bootstrap of AUROC.

### test (3,041 studies, 289 patients, mean 10.52 studies/patient, m* = 22.7)

| Label | Pos | Neg | Prev | Pts w/ pos | ICC | Deff | Eff. N | Eff. pos | HW AUROC .80 iid | HW .80 clustered | HW AUROC .90 iid | HW .90 clustered | HW AUPRC .80 iid (clustered) | HW Sens@.80 iid (clustered) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Atelectasis | 679 | 2,362 | 0.223 | 193 | 0.077 | 2.67 | 1,140 | 255 | 0.021 | 0.034 | 0.016 | 0.026 | 0.035 (0.057) | 0.030 (0.049) |
| Cardiomegaly | 808 | 2,233 | 0.266 | 183 | 0.232 | 6.03 | 505 | 134 | 0.020 | 0.048 | 0.015 | 0.036 | 0.031 (0.076) | 0.028 (0.067) |
| Consolidation | 191 | 2,850 | 0.063 | 96 | 0.060 | 2.29 | 1,325 | 83 | 0.038 | 0.058 | 0.029 | 0.045 | 0.058 (0.088) | 0.056 (0.085) |
| Edema | 659 | 2,382 | 0.217 | 150 | 0.360 | 8.80 | 346 | 75 | 0.021 | 0.064 | 0.016 | 0.048 | 0.035 (0.104) | 0.031 (0.090) |
| Enlarged Cardiomediastinum | 132 | 2,909 | 0.043 | 87 | 0.019 | 1.41 | 2,158 | 94 | 0.046 | 0.054 | 0.035 | 0.042 | 0.062 (0.074) | 0.068 (0.080) |
| Fracture | 78 | 2,963 | 0.026 | 50 | 0.027 | 1.59 | 1,916 | 49 | 0.059 | 0.075 | 0.046 | 0.058 | 0.066 (0.084) | 0.088 (0.110) |
| Lung Lesion | 108 | 2,933 | 0.036 | 65 | 0.050 | 2.08 | 1,460 | 52 | 0.051 | 0.073 | 0.039 | 0.056 | 0.064 (0.092) | 0.075 (0.107) |
| Lung Opacity | 974 | 2,067 | 0.320 | 218 | 0.122 | 3.66 | 832 | 266 | 0.018 | 0.035 | 0.014 | 0.026 | 0.028 (0.053) | 0.025 (0.048) |
| No Finding | 539 | 2,502 | 0.177 | 176 | 0.075 | 2.62 | 1,160 | 206 | 0.023 | 0.038 | 0.018 | 0.029 | 0.041 (0.066) | 0.034 (0.054) |
| Pleural Effusion | 990 | 2,051 | 0.326 | 178 | 0.377 | 9.18 | 331 | 108 | 0.018 | 0.055 | 0.013 | 0.041 | 0.026 (0.079) | 0.025 (0.075) |
| Pleural Other | 52 | 2,989 | 0.017 | 25 | 0.076 | 2.66 | 1,144 | 20 | 0.073 | 0.119 | 0.056 | 0.092 | 0.070 (0.115) | 0.107 (0.169) |
| Pneumonia | 309 | 2,732 | 0.102 | 137 | 0.055 | 2.20 | 1,383 | 141 | 0.030 | 0.045 | 0.023 | 0.035 | 0.052 (0.077) | 0.044 (0.066) |
| Pneumothorax | 94 | 2,947 | 0.031 | 40 | 0.199 | 5.31 | 572 | 18 | 0.054 | 0.125 | 0.042 | 0.097 | 0.064 (0.149) | 0.080 (0.177) |
| Support Devices | 1,061 | 1,980 | 0.349 | 178 | 0.271 | 6.87 | 442 | 154 | 0.018 | 0.046 | 0.013 | 0.034 | 0.024 (0.064) | 0.024 (0.063) |

Cluster-bootstrap simulation (test, synthetic AUROC 0.85): variance ratio patient-bootstrap / study-bootstrap, by share of score noise that is patient-level (tau2)

| Label | tau2=0.0 | tau2=0.3 | tau2=0.6 | HW patient-bootstrap (tau2=0.3) |
|---|---|---|---|---|
| Atelectasis | 1.10 | 1.81 | 3.05 | 0.021 |
| Cardiomegaly | 0.82 | 1.57 | 4.51 | 0.019 |
| Consolidation | 1.04 | 1.41 | 1.78 | 0.033 |
| Edema | 0.81 | 1.87 | 3.49 | 0.021 |
| Enlarged Cardiomediastinum | 0.97 | 1.05 | 1.93 | 0.032 |
| Fracture | 1.01 | 1.24 | 2.25 | 0.046 |
| Lung Lesion | 0.77 | 1.23 | 1.78 | 0.044 |
| Lung Opacity | 1.13 | 1.45 | 2.46 | 0.017 |
| No Finding | 1.24 | 1.45 | 3.01 | 0.023 |
| Pleural Effusion | 1.21 | 1.71 | 5.14 | 0.017 |
| Pleural Other | 1.53 | 0.99 | 1.94 | 0.037 |
| Pneumonia | 0.76 | 2.33 | 1.60 | 0.031 |
| Pneumothorax | 0.69 | 3.11 | 1.78 | 0.085 |
| Support Devices | 0.94 | 1.54 | 5.00 | 0.019 |

### val (11,927 studies, 3,647 patients, mean 3.27 studies/patient, m* = 11.1)

| Label | Pos | Neg | Prev | Pts w/ pos | ICC | Deff | Eff. N | Eff. pos | HW AUROC .80 iid | HW .80 clustered | HW AUROC .90 iid | HW .90 clustered | HW AUPRC .80 iid (clustered) | HW Sens@.80 iid (clustered) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Atelectasis | 2,281 | 9,646 | 0.191 | 928 | 0.289 | 3.93 | 3,036 | 581 | 0.011 | 0.023 | 0.009 | 0.017 | 0.019 (0.039) | 0.016 (0.032) |
| Cardiomegaly | 2,311 | 9,616 | 0.194 | 914 | 0.342 | 4.46 | 2,672 | 518 | 0.011 | 0.024 | 0.009 | 0.018 | 0.020 (0.042) | 0.016 (0.034) |
| Consolidation | 552 | 11,375 | 0.046 | 317 | 0.161 | 2.63 | 4,543 | 210 | 0.022 | 0.036 | 0.017 | 0.028 | 0.033 (0.054) | 0.033 (0.054) |
| Edema | 1,402 | 10,525 | 0.118 | 549 | 0.344 | 4.47 | 2,665 | 313 | 0.014 | 0.030 | 0.011 | 0.023 | 0.024 (0.050) | 0.021 (0.044) |
| Enlarged Cardiomediastinum | 344 | 11,583 | 0.029 | 255 | 0.048 | 1.48 | 8,038 | 232 | 0.028 | 0.035 | 0.022 | 0.027 | 0.033 (0.040) | 0.042 (0.051) |
| Fracture | 263 | 11,664 | 0.022 | 176 | 0.218 | 3.21 | 3,720 | 82 | 0.032 | 0.058 | 0.025 | 0.045 | 0.030 (0.054) | 0.048 (0.086) |
| Lung Lesion | 345 | 11,582 | 0.029 | 214 | 0.179 | 2.81 | 4,251 | 123 | 0.028 | 0.047 | 0.022 | 0.037 | 0.034 (0.057) | 0.042 (0.070) |
| Lung Opacity | 2,590 | 9,337 | 0.217 | 1,104 | 0.291 | 3.95 | 3,021 | 656 | 0.011 | 0.021 | 0.008 | 0.016 | 0.019 (0.037) | 0.015 (0.031) |
| No Finding | 4,130 | 7,797 | 0.346 | 2,439 | -0.142 | 1.00 | 11,927 | 4,130 | 0.009 | 0.009 | 0.007 | 0.007 | 0.013 (0.013) | 0.012 (0.012) |
| Pleural Effusion | 2,799 | 9,128 | 0.235 | 766 | 0.740 | 8.49 | 1,406 | 330 | 0.010 | 0.030 | 0.008 | 0.023 | 0.018 (0.052) | 0.015 (0.043) |
| Pleural Other | 116 | 11,811 | 0.010 | 82 | 0.076 | 1.77 | 6,734 | 65 | 0.049 | 0.065 | 0.038 | 0.050 | 0.033 (0.044) | 0.072 (0.096) |
| Pneumonia | 820 | 11,107 | 0.069 | 527 | 0.083 | 1.84 | 6,472 | 445 | 0.019 | 0.025 | 0.014 | 0.019 | 0.031 (0.042) | 0.027 (0.037) |
| Pneumothorax | 535 | 11,392 | 0.045 | 197 | 0.480 | 5.86 | 2,035 | 91 | 0.023 | 0.055 | 0.018 | 0.043 | 0.032 (0.077) | 0.034 (0.081) |
| Support Devices | 3,416 | 8,511 | 0.286 | 900 | 0.792 | 9.01 | 1,324 | 379 | 0.010 | 0.029 | 0.007 | 0.022 | 0.015 (0.046) | 0.013 (0.040) |

Cluster-bootstrap simulation (val, synthetic AUROC 0.85): variance ratio patient-bootstrap / study-bootstrap, by share of score noise that is patient-level (tau2)

| Label | tau2=0.0 | tau2=0.3 | tau2=0.6 | HW patient-bootstrap (tau2=0.3) |
|---|---|---|---|---|
| Atelectasis | 0.94 | 1.60 | 2.08 | 0.011 |
| Cardiomegaly | 0.79 | 1.25 | 4.28 | 0.010 |
| Consolidation | 1.04 | 1.13 | 1.38 | 0.016 |
| Edema | 1.10 | 1.77 | 2.54 | 0.015 |
| Enlarged Cardiomediastinum | 0.80 | 1.08 | 1.12 | 0.019 |
| Fracture | 0.87 | 1.62 | 2.36 | 0.030 |
| Lung Lesion | 1.05 | 1.67 | 1.65 | 0.026 |
| Lung Opacity | 0.91 | 1.09 | 2.09 | 0.009 |
| No Finding | 0.98 | 1.80 | 2.66 | 0.009 |
| Pleural Effusion | 1.11 | 2.65 | 2.80 | 0.014 |
| Pleural Other | 1.06 | 1.01 | 1.14 | 0.029 |
| Pneumonia | 0.78 | 1.11 | 1.96 | 0.013 |
| Pneumothorax | 1.25 | 2.17 | 2.21 | 0.023 |
| Support Devices | 1.03 | 1.94 | 3.65 | 0.010 |

### train: full eligible vs prevalence-preserving subset (U-Zero positives)

| Label | Full pos | Full prev | Subset pos | Subset prev | Rel. dev. | Val pos | Flag (<1,000 subset pos) |
|---|---|---|---|---|---|---|---|
| Atelectasis | 41,245 | 0.2030 | 19,076 | 0.2030 | +1.36e-05 | 2,281 |  |
| Cardiomegaly | 39,787 | 0.1958 | 18,401 | 0.1958 | -2.28e-05 | 2,311 |  |
| Consolidation | 9,577 | 0.0471 | 4,429 | 0.0471 | -7.81e-05 | 552 |  |
| Edema | 24,303 | 0.1196 | 11,240 | 0.1196 | -8.51e-06 | 1,402 |  |
| Enlarged Cardiomediastinum | 6,390 | 0.0315 | 2,956 | 0.0315 | +2.15e-04 | 344 |  |
| Fracture | 3,865 | 0.0190 | 1,787 | 0.0190 | -3.11e-04 | 263 |  |
| Lung Lesion | 5,485 | 0.0270 | 2,537 | 0.0270 | +7.76e-05 | 345 |  |
| Lung Opacity | 45,880 | 0.2258 | 21,219 | 0.2258 | -1.98e-05 | 2,590 |  |
| No Finding | 67,634 | 0.3329 | 31,281 | 0.3329 | +1.25e-05 | 4,130 |  |
| Pleural Effusion | 48,373 | 0.2381 | 22,372 | 0.2381 | -1.92e-05 | 2,799 |  |
| Pleural Other | 1,712 | 0.0084 | 792 | 0.0084 | +2.56e-04 | 116 | YES |
| Pneumonia | 14,446 | 0.0711 | 6,681 | 0.0711 | -3.74e-05 | 820 |  |
| Pneumothorax | 9,454 | 0.0465 | 4,372 | 0.0465 | -1.05e-04 | 535 |  |
| Support Devices | 60,192 | 0.2963 | 27,839 | 0.2963 | +1.09e-05 | 3,416 |  |

