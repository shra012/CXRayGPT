# Experiment 1 report: leakage-free benchmark and cohort reconstruction

Locked 2026-10-16. Aggregates only; all row-level outputs stay in the git-ignored
`locked_cohort/`. Provenance and checksums: `FREEZE.md`. Evaluation rules:
`EVALUATION_PROTOCOL.md` (FROZEN).

**Result.** Every check of the completion gate passes (20/20 build gate checks; the
cohort was rebuilt independently and reproduced exactly, section 4). Experiment 2 may
start.

## 1. Cohort definition (one line each)

- Source: MIMIC-CXR-JPG v2.1.0, official split and CheXpert label tables, original
  MIMIC-CXR reports.
- Primary input condition B (`one_frontal_per_study`): one frontal image per study (PA >
  AP > AP AXIAL, lowest `dicom_id`); no lateral image and no prior study is given to the
  model.
- Splits: official train / official validate + seeded 5% train-patient carve-out (seed
  20261015) / official test (untouched).
- Train: prespecified, prevalence-preserving patient-level subset (fraction 0.4625,
  `POWER_ANALYSIS.md`); val and test are never subset.
- MS-CXR 1.1.0 subjects (851) removed from train and val; their test studies stay in
  test.
- Labels: 13 CheXpert observations + No Finding (14 outputs), U-Zero, blank → 0.
- Report target: `target_gilbert_v2_valsel` (prior references removed with GILBERT +
  rules selected on val; lateral-view sentences removed). Sensitivity targets
  `target_gilbert_v2` and `target_original` are manifest columns on the same rows.

## 2. Split table (plan table "Split | Patients | Studies / images | Views / priors | Label prevalence / overlap")

| Split | Patients | Studies / images | Views / priors | Label prevalence / overlap |
|---|---:|---:|---|---|
| train | 27,380 | 87,765 / 87,765 | PA 35,817 (40.8%), AP 51,947, AP AXIAL 1; no prior given; 49.9% of source studies have a lateral | prevalence below; 0 patients / studies / images shared with val or test |
| val (total) | 3,596 | 11,218 / 11,218 | PA 4,587 (40.9%), AP 6,631; no prior; 51.0% with lateral | 0 shared with train or test |
| val: official | 483 | 1,583 / 1,583 | PA 630 (39.8%), AP 953; 48.5% with lateral | — |
| val: train carve-out | 3,113 | 9,635 / 9,635 | PA 3,957 (41.1%), AP 5,678; 51.4% with lateral | — |
| test | 289 | 2,986 / 2,986 | PA 869 (29.1%), AP 2,117; no prior; 39.6% with lateral | 0 shared with train or val; 96 patients / 1,725 studies are MS-CXR subjects |
| **total** | **31,265** | **101,969 / 101,969** | PA 41,273 (40.5%), AP 60,695, AP AXIAL 1 | overlap 0 for every split pair |

Studies per patient: train 3.21, val 3.12, test 10.33 (patient-clustered inference is
mandatory; protocol section 6). "With lateral" means the source study also contained a
lateral image, which is not a model input.

**Label prevalence (%; U-Zero) by split**

| Label | train | val | val official | val carve-out | test | test positives / patients |
|---|---:|---:|---:|---:|---:|---:|
| Atelectasis | 20.1 | 18.9 | 19.6 | 18.8 | 22.4 | 669 / 192 |
| Cardiomegaly | 19.0 | 19.0 | 20.6 | 18.8 | 26.8 | 800 / 181 |
| Consolidation | 4.5 | 4.5 | 3.9 | 4.5 | 6.3 | 188 / 95 |
| Edema | 11.4 | 11.7 | 13.8 | 11.3 | 21.8 | 652 / 150 |
| Enlarged Cardiomediastinum | 3.1 | 2.9 | 3.1 | 2.8 | 4.4 | 132 / 87 |
| Fracture | 1.9 | 2.2 | 1.1 | 2.4 | 2.6 | 78 / 50 |
| Lung Lesion | 2.7 | 2.9 | 4.0 | 2.8 | 3.6 | 107 / 65 |
| Lung Opacity | 22.1 | 21.3 | 20.7 | 21.4 | 32.0 | 957 / 218 |
| No Finding | 34.5 | 35.6 | 33.5 | 36.0 | 17.4 | 521 / 172 |
| Pleural Effusion | 22.8 | 22.7 | 25.3 | 22.2 | 32.8 | 978 / 178 |
| Pleural Other | 0.8 | 0.9 | 0.8 | 0.9 | 1.7 | 51 / 25 |
| Pneumonia | 7.0 | 6.9 | 6.5 | 6.9 | 10.3 | 307 / 136 |
| Pneumothorax | 4.2 | 4.1 | 4.0 | 4.1 | 3.1 | 93 / 40 |
| Support Devices | 28.6 | 27.6 | 29.8 | 27.3 | 35.1 | 1,048 / 178 |

Val and test keep their natural prevalence. The official test split is sicker than
train/val (No Finding 17.4% vs 34.5%; Edema 21.8% vs 11.4%), as in the source data; this
is not a cohort artefact. All 9 primary-endpoint labels have ≥ 188 test positives and
≥ 95 positive patients (deviation thresholds 150 / 75 not triggered). Label
co-occurrence counts: `locked_cohort/label_overlap_counts.csv` (local).

Figure: `figures/split_label_prevalence.png`.

## 3. Patient-study-image flow and exclusions

Figure: `figures/cohort_flow.png` (copied from `locked_cohort/figures/`; aggregate
counts only, checked visually: no identifiers or text).

| Stage | Patients | Studies | Images | Removed (images) |
|---|---:|---:|---:|---:|
| Official split table after carve-out | 65,379 | 227,835 | 377,110 | — |
| Input condition B (one frontal per study) | 63,945 | 218,140 | 218,140 | 158,970 |
| MS-CXR holdout (train/val only) | 63,190 | 206,910 | 206,910 | 11,230 |
| Prespecified train subset | 31,319 | 103,393 | 103,393 | 103,517 |
| Official labels present and consistent | 31,319 | 103,393 | 103,393 | 0 |
| Non-empty primary report target | 31,268 | 102,114 | 102,114 | 1,279 |
| Image on disk, ledger ok, hashes verified | 31,268 | 102,114 | 102,114 | 0 |
| Final cohort (after duplicate removal) | 31,265 | 101,969 | 101,969 | 145 |

(The flow figure labels the report stage "Non-empty FINDINGS/IMPRESSION target"; in the
locked build that stage is the non-empty primary precomputed target.)

**Exclusion log summary** (`locked_cohort/exclusions.csv`, one row per excluded image):

| Reason | Rows | Split detail |
|---|---:|---|
| `non_frontal_image_not_input` | 115,025 | lateral and other non-frontal images |
| `train_not_in_prespecified_subset` | 103,515 | train only |
| `frontal_not_selected_lower_priority` | 25,196 | extra frontal images of a study |
| `study_without_frontal_image` | 18,749 | |
| `holdout_subject_removed` | 11,230 | train 10,696, val 534 (755 MS-CXR subjects) |
| `missing_precomputed_report_target` | 1,279 | train 1,079, val 152, test 48; every one also had an empty rule-based target (A9) |
| `confirmed_near_image_duplicate` | 145 | train 115, val 23, test 7 |
| `train_subset_patient_study_not_in_manifest` | 2 | no official label row |

No image was missing, unverified or had a hash mismatch (102,114 stored-file hashes
verified against the download ledger). No study failed the label checks.

## 4. Duplicate, overlap and reproducibility audit

Figure: `figures/duplicate_overlap_audit.png`.

- **Patient / study / image overlap** between final splits: 0 / 0 / 0 for train–val,
  train–test and val–test. Official source tables also have zero overlap, and the
  official test split is unchanged (gate checks).
- **Identifier duplicates:** 0. **Exact image SHA-256 duplicates** (original-file hash):
  0 groups within or across splits.
- **Near duplicates (frozen v3 rule):** 329,946 cross-split stage-1 candidates; 266 reach
  registered NCC ≥ 0.985; 6 confirmed (band-pass NCC), 0 manual, 0 pending. Within
  split: 362,643 candidates, 147 confirmed, 10 manual (not gating). Confirmed pairs
  remove 145 images (cross-split pairs drop both images).
- **Report-text duplicates:** 1,017 groups of identical normalized targets (8,203 rows);
  411 groups span splits, mostly short normal statements. Reported, not excluded.
- **Reproducibility (gate "the cohort can be recreated exactly").** A second build from
  scratch (same config and code commit, only `output_dir` changed, 16 workers, fresh
  feature cache) reproduced the cohort exactly: 15 of 17 output files are byte-identical,
  including `manifest.csv` (`ed6a787c…e733`), `exclusions.csv` (`b5514659…a903`),
  `near_duplicate_review.csv`, `removed_report_sentences.csv`, the data dictionary and
  all three figures. `protocol.json` differs only in `output_dir` and `cohort_summary.json`
  only in `runtime_seconds` / `peak_memory_mb`; after removing those fields both are
  identical (canonical SHA-256 `af86a54e…` and `a5901ed8…` in both builds). The scratch
  copy was deleted afterwards; per-file hashes are in `FREEZE.md`.

## 5. Completion-gate checklist

| Plan requirement | Evidence | Status |
|---|---|---|
| 1. Exact output label set; No Finding, Support Devices, uncertain, missing handling | `label_audit/LABEL_DEFINITIONS.md`, `locked_cohort/data_dictionary.json`; gate `label_schema_consistent` (0 No Finding/pathology conflicts) | PASS |
| 2. Manifest from subject/study/image/view/official split; zero subject overlap | `locked_cohort/manifest.csv`; gates `patient_overlap_is_zero`, `study_split_overlap_is_zero`, `image_split_overlap_is_zero`, `official_source_*_overlap_is_zero`, `official_test_untouched`, `metadata_identifiers_match_split` | PASS |
| 3. Exact and near duplicates (IDs, image hashes, report hashes); every exclusion documented | `locked_cohort/{duplicate_audit,near_duplicate_review,report_hash_duplicate_groups,exclusions}.csv`, `near_duplicate_validation/AMENDMENT.md`; gates `cross_split_near_duplicates_cleared`, `near_duplicate_rule_validated`, `no_missing_or_unverified_images` | PASS |
| 4. Primary input condition prespecified, not mixed | `README.md` decision 1, protocol A1; manifest has one `input_condition`; gate `one_image_per_study` | PASS |
| 5. Report targets supportable from the input; comparison statements removed | `report_targets/TARGET_RULES_v2.md`, `DEVIATIONS.md`; primary target has prior references removed (val residual core temporal 12.8%) and lateral-view sentences removed; gate `report_targets_nonempty` | PASS (automated checks only; see limitations) |
| 6. Full cohort or power-justified prevalence-preserving subset; natural val/test prevalence; tune on val only | `POWER_ANALYSIS.md`, `download_plan_B/train_subset_summary.json`; val/test not subset; gates `train_subset_manifest_fully_matched`, `train_subset_patient_level`; protocol section 3 | PASS |
| 7. Freeze and checksum manifests, data dictionary, exclusion log, evaluation protocol | `locked_cohort/checksums.sha256`, `locked_cohort/freeze_record.json`, `FREEZE.md`, `EVALUATION_PROTOCOL.md` (FROZEN) | PASS |
| Required figures | `figures/cohort_flow.png`, `figures/split_label_prevalence.png`, `figures/duplicate_overlap_audit.png` | PASS |
| Gate: cohort can be recreated exactly | independent rebuild from scratch (section 4): manifest and exclusions byte-identical | PASS |
| Gate: patient overlap is zero | gate `patient_overlap_is_zero`; 0 for all split pairs | PASS |
| Gate: label definitions internally consistent | `LABEL_DEFINITIONS.md` verdicts F1–F5; gate `label_schema_consistent` | PASS |
| Gate: report targets match the available inputs | frontal-only input, no prior: targets have prior and lateral-view statements removed; MS-CXR subjects not in train/val (gate `holdout_subjects_absent_from_train_val`) | PASS (with residual-temporal caveat) |

## 6. Sensitivity cohort (condition A, `single_frontal_single_image_study`)

Built from `cohort_config.sensitivity_single_image.json` with the same code commit,
carve-out, train subset, MS-CXR holdout and report targets (amendment A10).
`completion_gate_passed: true`, 20/20 gate checks; manifest SHA-256 `8fe6c380…1fc2`.

| Split | Patients | Studies = images | PA / AP / AP AXIAL |
|---|---:|---:|---|
| train | 11,166 | 39,078 | 45 / 39,032 / 1 |
| val | 1,427 | 4,887 | 5 / 4,882 / 0 |
| test | 248 | 1,597 | 3 / 1,594 / 0 |

- 99.9% AP (portable single-image studies): a skewed sub-population, used only as a
  declared sensitivity analysis and never pooled with condition B.
- Overlap 0 for patients, studies and images across every split pair. Near duplicates:
  0 cross-split confirmed or pending; 7 within-split confirmed (1 manual, not gating).
- 49,152 train-subset studies are not selectable under condition A (not single-image
  studies); they are counted, and no manifest study is otherwise unmatched.
- 857 candidates absent from the target file (train 723, val 101, test 33), all with an
  empty rule-based target.
- Test: 92 MS-CXR patients / 1,011 studies. The smallest of the 9 primary labels has 109
  test positives (Consolidation) and 63 positive patients, so condition-A per-label
  results for the rarer labels are imprecise.

## 7. Deviations and amendments

All were made before any model was trained or evaluated on the cohort.

- **A1** primary input condition B; condition A becomes sensitivity (A was 99.8% AP).
- **A2** validation enlarged by a seeded 5% train-patient carve-out; test untouched.
- **A3** `unlabeled_body_fallback` for ~11k headerless reports.
- **A4** prior-reference removal by GILBERT (CXR-PRO approach); final variant
  `target_gilbert_v2_valsel`.
- **A5** near-duplicate method v1 → v2 → v3 (frozen: k 5, s1 0.95, T 0.985, D 0.68/0.69;
  eval sensitivity 99.19%, hard-negative false confirms 0/4,000). v1 failed recall, v2
  over-confirmed on the real cohort, v3a failed the criterion; the evaluation half was
  seen twice for D_lo.
- **A6** prespecified train subset (0.4625) with an escalation rule to full train.
- **A7** MS-CXR subject holdout from train and val.
- **A8** S1 (radiologist reference) and S2 (all-blank studies) prespecified.
- **A9** primary/sensitivity targets from checksum-verified files; row population is the
  studies with a non-empty rule-based target (1,279 excluded, all of them also empty
  under the rule).
- **A10** condition A uses the same subset/holdout/targets; train-subset gate counts
  studies condition A cannot select.
- **Deviation (`DEVIATIONS.md`, 2026-10-16):** v2 target rules were first iterated on
  test aggregates; a val replay re-selected the primary (`target_gilbert_v2_valsel`, Rule
  3 off). Report-target quality on test is "checked", not "held-out". Rule 3 (used only
  in the sensitivity target) is CheXbert-guided and partly circular.

## 8. Limitations

- **No clinician review.** Report-target cleaning and label preservation were checked
  only automatically (CheXbert lost/spurious positives, residual temporal-term lexicon,
  kappa against the official labeler). No radiologist read the targets. Val: 12.8%
  residual core temporal terms, 5.0% of reports lose ≥ 1 CheXbert positive, 5.8% gain a
  spurious one; per-label loss of Enlarged Cardiomediastinum positives is 15.0% on val.
- **Report-target test quality is "checked", not held-out** (test: residual 19.0%, lost
  7.1%, spurious 8.4%), because the v2 rules were first tuned on test aggregates.
- **Population of report targets.** Studies whose rule-based target was empty (1,279,
  including 48 test studies) are excluded; no GILBERT target was built for them. These
  are reports consisting only of comparison language.
- **Labels come from the full original report** (including prior- and lateral-dependent
  statements) and from an automatic labeler; label noise vs a radiologist is material
  for some labels (`LABEL_DEFINITIONS.md` F6).
- **MS-CXR subjects in test.** 96 of 289 test patients (1,725 of 2,986 studies) are MS-CXR
  subjects; they are kept in test by design and form a prespecified subgroup.
- **Train subset.** Models train on 46% of eligible train patients; the escalation rule
  (A6) decides whether full train is needed. The holdout shifted train prevalence by at
  most 1.2 points (No Finding).
- **Validation composition.** 86% of val studies come from the train carve-out (a
  simple, unstratified patient shuffle; max prevalence difference vs remaining train 1.5
  points); official validate is only 483 patients. Val prevalence therefore resembles
  train, not test.
- **AP-heavy.** 59.5% of images are AP (70.9% in test); most AP films are portable/ICU
  studies. Condition A is ~99.9% AP and is a skewed sub-population.
- **Test is small in patients** (289 patients, 10.3 studies each); effective sample size
  is far below the study count.
- Near-duplicate detection misses ~0.8% of synthetic copies (mostly combined geometric +
  intensity edits); cross-split duplicates would also require an identifier error.
