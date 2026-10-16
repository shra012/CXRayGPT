# Experiment 1 bridge status

| Revision-plan ask | Legacy project state | Bridge now implemented | Remaining gate item |
|---|---|---|---|
| Exact 14-output schema | 14 outputs existed, but labels were inferred from report keywords and `No Finding` could be assigned only as a fallback name | Official CheXpert columns are read by name; raw values and the model-compatible 14-element binary vector are both frozen. `No Finding` may coexist with `Support Devices`, as it does in the official data. | Done: locked build 2026-10-16 |
| Explicit uncertainty/missing policy | Not recorded | Primary U-Zero/missing-zero policy is in `protocol.json`; raw `-1`, `0`, `1`, and blank values remain available | Done (protocol: U-Ones = declared sensitivity) |
| Patient-disjoint official splits | Test was the first half of validation rows; patient IDs were omitted from the model manifest | Official split is mandatory. A seeded 5% patient-level train→val carve-out (seed 20261015) enlarges validation; `official_split`/`split`/`split_source` record provenance. Official test is untouched (gate-checked). Source and final patient/study/image overlaps are audited and gate-checked | Done: final patient/study/image overlap 0 in `locked_cohort` |
| Subject/study/image/view manifest | Only `image_path` survived in the legacy manifest | Canonical IDs, chosen view, study image/frontal/lateral counts, `study_has_lateral`, dataset version, input condition and its role are retained | Done (val/test + train subset downloaded and verified) |
| Prespecified image condition | One apparent frontal image was chosen from a mixed study | Primary (2026-10-15): `one_frontal_per_study`, one frontal image per study chosen PA > AP > AP AXIAL, then lowest `dicom_id`. Sensitivity: `single_frontal_single_image_study` (subset of primary images; ~99.9% AP) | Done (`EXPERIMENT1_REPORT.md`) |
| Input-supportable report targets | Full derived caption/report was used even when it mentioned priors | FINDINGS/IMPRESSION extracted with a documented header rule, plus a declared `unlabeled_body_fallback` for free-text reports with no FINDINGS/IMPRESSION header. Sentences needing priors (`comparison`) or the lateral view (`lateral_view`) are removed and logged separately; empty targets are excluded with a specific reason | Done: primary target `target_gilbert_v2_valsel` (precomputed, checksum-verified); sensitivity `target_gilbert_v2`, `target_original` as manifest columns |
| Exact and near-duplicate audit | None | Identifier checks, image SHA-256 (from the download ledger's `sha256_original` when images are stored resized), stored-file verification against `sha256_stored`, normalized report SHA-256. Near duplicates: validated two-stage method (protocol amendment v3, 2026-10-16: multi-view descriptor kNN + symmetric ECC registration, confirmed by registered NCC and band-pass NCC), frozen rule with prespecified acceptance criterion; replaces the dHash queue (amendment v1 2026-10-15; v2 superseded). Missing/unverified images are logged and fail `no_missing_or_unverified_images` | Done: v3 frozen; locked build 6 cross-split confirmed, 0 pending |
| Natural validation/test prevalence | Not demonstrable from saved artifacts | Full split prevalence and label co-occurrence tables are emitted | Done (`EXPERIMENT1_REPORT.md` section 2) |
| Frozen reproducibility bundle | Small configs/checkpoints existed, without cohort provenance | Manifest, exclusions, protocol, data dictionary, audit tables, figures, input hashes, and output hashes are emitted | Done: code commit `5b3077f`, `FREEZE.md` |

## Locked cohort (2026-10-16): FROZEN

`cohort_config.json` → `locked_cohort/` (git-ignored), code commit
`5b3077f96774cb0489a121d9a2711c57921f5fcb`. `completion_gate_passed: true`, 20/20 gate
checks. Manifest SHA-256 `ed6a787c…e733`. Full aggregates: `EXPERIMENT1_REPORT.md`;
checksums and reproducibility: `FREEZE.md`.

| Split | Patients | Studies = images |
|---|---:|---:|
| train | 27,380 | 87,765 |
| val (official 483 / 1,583 + carve-out 3,113 / 9,635) | 3,596 | 11,218 |
| test | 289 | 2,986 |

Same rows as the dry run. The 1,279 candidates absent from the precomputed target file
(`missing_precomputed_report_target`) are exactly the studies with an empty rule-based
target. Near duplicates: 6 cross-split and 147 within-split pairs confirmed (145 images
removed), 0 cross-split pending. Runtime 78 min on 16 workers.

## Decisions recorded 2026-10-15

- Primary input condition is `one_frontal_per_study`. The earlier
  single-image-study condition is kept as the declared sensitivity analysis.
- Report targets are FINDINGS/IMPRESSION with comparison- and
  lateral-view-dependent sentences removed. Each removal is logged with a
  reason code.
- Validation is enlarged by a 5% seeded patient-level carve-out of
  official-train patients (`val_carveout_fraction`, `val_carveout_seed`).
- Images are stored resized. Exact duplicates use the ledger's original-file
  SHA-256 (`image_hash_ledger`), and dHash uses the stored file.
- Image-download plan for the primary condition: `download_plan_B/`, 218,132
  paths covering all splits, with the report filter ignored (image planning
  only).
- The plan-download verification run with the derived annotations as the
  report source is correctly blocked. It produced 105,225 train and 5,456
  carve-out-val targets, but 0 official-val and 0 test targets: the annotation
  export covers official-train studies only.

- Follow-up (same date): original reports are in place. Free-text reports
  without a FINDINGS/IMPRESSION header now use `unlabeled_body_fallback`: the
  paragraphs after the first paragraph of the last
  EXAMINATION/INDICATION/HISTORY/TECHNIQUE/COMPARISON section. Header text is
  never used.
- `download_plan_B_reports/` result: non-empty targets are train 200,580 /
  203,164, val 11,767 / 11,927, and test 2,993 / 3,041 (previously 2,701).
  Fallback targets: 9,174 train, 527 val, 292 test.

## Decisions and results recorded 2026-10-16

- **MS-CXR holdout enabled (user decision 2026-10-15).** All three configs set
  `holdout_subject_ids_csv = holdout_ms_cxr_subjects.csv` (851 subjects,
  SHA-256 `4cfa0f39…`). The holdout is removed from train and val only, and the
  train subset is not refilled. The official test split is unchanged; its 96
  MS-CXR patients and 1,725 final test studies are counted.
- **Near-duplicate amendment v3** (`near_duplicate_validation/AMENDMENT.md`):
  - v1 failed stage-1 recall (88.0%).
  - v2 fixed recall (99.81%) but auto-confirmed 266 cross-split
    different-patient pairs on the real cohort.
  - v3 adds band-pass NCC confirmation. Evaluation half: stage-1 recall 99.81%
    (99.72–99.87), end-to-end sensitivity 99.19% (99.02–99.33), hard-negative
    end-to-end false confirms 0/4,000. The prespecified acceptance criterion
    passes.
- **Train subset, patient level.** The 2 subset patients with extra studies
  have 2 such studies in this build (the first dry run, before the holdout,
  found 8). None has an official label row, so the applied subset is every
  labelled study of every chosen patient. Gate check
  `train_subset_patient_level`.
- **Precomputed report targets option** (`report_targets_file`, column,
  SHA-256) was implemented and tested, disabled in the dry run; enabled in the
  locked configs (see above).

### Dry-run build with all of the above (`cohort_config.dryrun.json`)

`completion_gate_passed: true`; all 20 gate checks pass.

| Split | Patients | Studies = images |
|---|---:|---:|
| train | 27,380 | 87,765 |
| val | 3,596 | 11,218 |
| val: official | 483 | 1,583 |
| val: train carve-out | 3,113 | 9,635 |
| test | 289 | 2,986 |

Patient overlap between final splits: 0.

| Exclusion reason | Rows |
|---|---:|
| `non_frontal_image_not_input` | 115,025 |
| `train_not_in_prespecified_subset` | 103,515 |
| `frontal_not_selected_lower_priority` | 25,196 |
| `study_without_frontal_image` | 18,749 |
| `holdout_subject_removed` (train 10,696, val 534; 755 subjects) | 11,230 |
| `empty_report_target_after_sentence_removal` | 1,248 |
| `confirmed_near_image_duplicate` (train 115, val 23, test 7) | 145 |
| `no_findings_or_impression_section` | 31 |
| `train_subset_patient_study_not_in_manifest` | 2 |

- **Prevalence shift from the holdout** (study candidates after the subset,
  before vs after the holdout):

  | Split | Max absolute shift | Max relative shift |
  |---|---|---|
  | train | 1.18 points (No Finding) | 8.8% (Pneumothorax) |
  | val | 0.96 points (No Finding) | 6.9% (Pneumothorax) |

- **Exact duplicates:** 0 image SHA-256 groups, within or across splits; 0
  identifier duplicates. All stored-file hashes were verified against the
  ledger.
- **Near duplicates, frozen v3 rule:**
  - Cross-split: 329,946 stage-1 candidates (6.5 per image on average; 77,043
    images have at least one). Of these, 266 reach NCC ≥ T_hi and 6 are
    confirmed; 0 manual, 0 pending.
  - Within-split: 362,643 candidates; 147 confirmed (131 same-patient) and 10
    manual (not gating).
  - The v2 rule would have confirmed 266 cross-split and 962 within-split
    pairs, dropping 832 images.
- **Report-hash duplicate groups:** 1,296 groups (9,843 rows); 525 groups span
  splits, mostly short normal statements. They are reported, not excluded.
- **Runtime:** 77 min on 16 CPU workers. Feature extraction took 3 min,
  stage-1 kNN 11 min and stage-2 registration 61 min.
- **Peak RSS:** 4.8 GB in the main process; the largest worker reached 3.8 GB,
  mostly shared copy-on-write.

## Provisional local inventory

`mimic_preprossed_annotations.json` contains 214,539 rows, 214,539 unique
image IDs, 54,494 subjects, and 114,689 studies. There are 114,056 unique
normalized caption hashes and no study has conflicting caption variants. Study
image counts are:

| Images recorded per study | Studies |
|---:|---:|
| 1 | 31,815 |
| 2 | 67,568 |
| 3 | 13,743 |
| 4 | 1,478 |
| 5 | 66 |
| 6 | 17 |
| 7 | 1 |
| 8 | 1 |

This inventory is not the experiment cohort. It cannot determine PA/AP versus
lateral views, official labels, official splits, missing image files, or visual
duplicates. The machine-readable result is `provisional_annotation_audit.json`,
whose completion flag is intentionally false.
