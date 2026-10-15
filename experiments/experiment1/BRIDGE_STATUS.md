# Experiment 1 bridge status

| Revision-plan ask | Legacy project state | Bridge now implemented | Remaining gate item |
|---|---|---|---|
| Exact 14-output schema | 14 outputs existed, but labels were inferred from report keywords and `No Finding` could be assigned only as a fallback name | Official CheXpert columns are read by name; raw values and the model-compatible 14-element binary vector are both frozen. `No Finding` may coexist with `Support Devices`, as it does in the official data. | Run the final cohort build |
| Explicit uncertainty/missing policy | Not recorded | Primary U-Zero/missing-zero policy is in `protocol.json`; raw `-1`, `0`, `1`, and blank values remain available | Add U-Ones only as a declared sensitivity analysis |
| Patient-disjoint official splits | Test was the first half of validation rows; patient IDs were omitted from the model manifest | Official split is mandatory. A seeded 5% patient-level train→val carve-out (seed 20261015) enlarges validation; `official_split`/`split`/`split_source` record provenance. Official test is untouched (gate-checked). Source and final patient/study/image overlaps are audited and gate-checked | None for planning: final-split patient overlap is 0 in `download_plan_B` |
| Subject/study/image/view manifest | Only `image_path` survived in the legacy manifest | Canonical IDs, chosen view, study image/frontal/lateral counts, `study_has_lateral`, dataset version, input condition and its role are retained | Download JPGs listed in `download_plan_B/selected_image_paths.txt` |
| Prespecified image condition | One apparent frontal image was chosen from a mixed study | Primary (2026-10-15): `one_frontal_per_study`, one frontal image per study chosen PA > AP > AP AXIAL, then lowest `dicom_id`. Sensitivity: `single_frontal_single_image_study` (subset of primary images; ~99.9% AP) | Review cohort size/prevalence after the real build |
| Input-supportable report targets | Full derived caption/report was used even when it mentioned priors | FINDINGS/IMPRESSION extracted with a documented header rule, plus a declared `unlabeled_body_fallback` for free-text reports with no FINDINGS/IMPRESSION header. Sentences needing priors (`comparison`) or the lateral view (`lateral_view`) are removed and logged separately; empty targets are excluded with a specific reason | Reports are in place and the plan with report targets is done. Review the comparison rule, which removes whole sentences: 48 test, 156 val, and 2,525 train targets become empty |
| Exact and near-duplicate audit | None | Identifier checks, image SHA-256 (from the download ledger's `sha256_original` when images are stored resized), stored-file verification against `sha256_stored`, normalized report SHA-256, dHash review queue on stored files, deterministic confirmed-duplicate exclusions. Missing/unverified images are logged and fail `no_missing_or_unverified_images` | Adjudicate any cross-split dHash candidates; reach zero missing images |
| Natural validation/test prevalence | Not demonstrable from saved artifacts | Full split prevalence and label co-occurrence tables are emitted | Inspect real-cohort outputs before freezing |
| Frozen reproducibility bundle | Small configs/checkpoints existed, without cohort provenance | Manifest, exclusions, protocol, data dictionary, audit tables, figures, input hashes, and output hashes are emitted | Put the final config and outputs under version control with a code commit ID |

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
