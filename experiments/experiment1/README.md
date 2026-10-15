# Experiment 1 — leakage-free benchmark and cohort reconstruction

This directory bridges the first revision-plan gate to executable code. The
cohort uses the official MIMIC-CXR-JPG split and CheXpert label tables. It never
creates a test set by slicing validation rows and never infers the primary labels
from report keywords.

## Prespecified design decisions (2026-10-15)

These decisions were fixed before any image download or model run. They are
recorded in `protocol.json` (`design_decision_date`, `input_conditions`,
`report_section_rule`, `sentence_removal`, `validation_carveout`,
`image_hash_policy`).

1. **Primary input condition `one_frontal_per_study`.** Every official study
   with at least one frontal image (`ViewPosition` PA, AP, or AP AXIAL)
   contributes exactly one frontal image. Selection rule: lowest view priority
   (PA = 0, AP = 1, AP AXIAL = 2), ties broken by the lexicographically lowest
   `dicom_id`. Studies with no frontal image contribute nothing. The manifest
   keeps `study_image_count`, `study_frontal_count`, `study_lateral_count`
   (LATERAL, LL, XTABLE LATERAL), `study_has_lateral`, `study_views`, and the
   chosen image's `view_position`.
2. **Sensitivity input condition `single_frontal_single_image_study`.** The
   earlier strict condition (a study with exactly one image, which is frontal)
   still runs and is now the declared sensitivity analysis, not the primary one.
   Its images are a strict subset of the primary images, so it needs no extra
   download. Note that about 99.9% of these images are AP (portable studies),
   so it is a skewed sub-population. Any other `input_condition` is rejected.
3. **Frontal-only report targets.** Targets are the FINDINGS and IMPRESSION
   text (rule below). Two kinds of sentence are removed and logged with
   reason codes in `removed_report_sentences.csv` and in the manifest columns
   `removed_comparison_sentences` / `removed_lateral_view_sentences`:
   - `comparison`: priors, comparison, interval change (`COMPARISON_RE`).
   - `lateral_view`: references to the lateral *radiograph*, such as "lateral
     view", "lateral radiograph/projection/film", "on the lateral", "seen on
     the lateral …", "PA and lateral", or "the lateral demonstrates". Anatomical
     uses of "lateral" are kept: "left lateral costophrenic angle", "lateral
     aspect", "lateral segment", "lateral chest wall", "bilateral". Lateral
     decubitus recommendations are also kept. The patterns are deliberately
     conservative and are listed in `LATERAL_VIEW_PATTERNS`, with positive and
     negative unit tests.
   A sentence can carry both codes. Rows whose target is empty are excluded
   with `missing_report_source`, `no_findings_or_impression_section`, or
   `empty_report_target_after_sentence_removal`.
4. **Validation enlargement.** `val_carveout_fraction` (0.05) and
   `val_carveout_seed` (20261015) define the carve-out. The population is every
   patient with an official-train row in the split table, taken before any
   eligibility filter, so the same patients are carved for every input
   condition. Patients are sorted as strings and permuted with
   `numpy.random.default_rng(seed)`. The first `floor(0.05·N + 0.5)` patients
   move to `val` with all of their studies. The carve-out is not stratified
   (a simple seeded patient shuffle); instead,
   `carveout_prevalence_comparison.csv` and the summary field
   `max_abs_prevalence_difference_vs_remaining_train` report how close its
   label prevalence is to the remaining train set. Provenance columns:
   `official_split`, `split` (final), and `split_source` (`official` /
   `train_carveout`). The official test split is never modified, and the gate
   check `official_test_untouched` verifies this. The patient-overlap gate
   still applies to the final splits. The carved patient list is written to
   `val_carveout_patients.csv`.
5. **Resized image storage and hashing.** Images are stored resized (1024 px
   long side) by `scripts/download_mimic_jpg.py`, which writes
   `download_ledger.csv`. When `image_hash_ledger` is set:
   - The exact-duplicate key `image_sha256` is the ledger's `sha256_original`,
     the hash of the original PhysioNet JPG before resizing.
   - dHash, used for the near-duplicate review queue, is computed from the
     stored resized file.
   - The ledger is append-only, so the last row per path is authoritative. Only
     status `ok` is usable.
   - With `compute_image_hashes`, the stored file's SHA-256 is checked against
     the ledger's `sha256_stored`.
   - Images that are missing from disk or the ledger, have a non-`ok` last row,
     have an invalid `sha256_original`, or fail the stored-hash check are logged
     as exclusions (`missing_image_file`, `image_missing_from_hash_ledger`,
     `image_ledger_status_not_ok`, `image_ledger_invalid_sha256_original`,
     `stored_image_sha256_mismatch_ledger`).
   - **Gate behaviour:** `no_missing_or_unverified_images` fails while any such
     exclusion exists. Re-run the downloader until it is zero, so the locked
     cohort never depends on random download failures.

## Other fixed choices

- Dataset: MIMIC-CXR-JPG v2.1.0. Official `validate` is normalized to `val`.
- Outputs: the 13 descriptive CheXpert observations plus `No Finding`, for 14
  binary outputs total. `Support Devices` is included.
- Uncertain (`-1`) and missing/blank labels map to 0 in the primary binary
  endpoint. Raw ternary values are retained so U-Ones can be run later as a
  declared sensitivity analysis.
- `No Finding` is mutually exclusive with positive pathology labels but may
  coexist with `Support Devices`, matching the official table semantics.
- Exact duplicates: identifier checks, report hashes, and image SHA-256 (see
  decision 5). Exact cross-split image duplicates are all excluded. Within-split
  duplicates retain one deterministic record. Perceptual dHash candidates enter
  a manual review queue, and unresolved cross-split candidates fail the gate. A
  review CSV may record each candidate as `not_duplicate` or
  `confirmed_duplicate`; the latter is removed deterministically on the next
  build.

## Report section rule

Applies to original MIMIC-CXR reports (`files/p10/p10000032/s50414267.txt`).
Rules are tried in order. `report_target_sections` records which rule produced
the target, and `report_target_source` collapses it to `findings`,
`impression`, `both`, `fallback`, `last_paragraph`, `unsectioned`, or `none`.

**Headers.** Only known section names followed by `:` count as headers
(`REPORT_SECTION_ALIASES`): FINDINGS, IMPRESSION, CONCLUSION, FINDINGS AND
IMPRESSION, EXAMINATION, INDICATION (including REASON FOR EXAM[INATION]),
HISTORY, TECHNIQUE, COMPARISON, WET READ, NOTIFICATION, RECOMMENDATION(S),
ADDENDUM, and others, plus common typos from the official MIMIC-CXR section
parser. A header must be uppercase, or Title case at the start of a line. The
`FINAL REPORT` marker line is also a boundary, so a WET READ ends there. Unknown
uppercase sub-headings (e.g. `LUNGS:`) stay inside their section.

1. **Labelled target.** Use the bodies of FINDINGS, FINDINGS AND IMPRESSION, and
   IMPRESSION/CONCLUSION, in report order. Findings-only and impression-only
   reports are valid.
2. **`unlabeled_body_fallback`** (added 2026-10-15). This applies when no
   labelled target section has text: free-text, mostly ICU/portable, reports
   whose narrative follows REASON FOR EXAMINATION or INDICATION.
   - Take the last section after `FINAL REPORT` whose header is EXAMINATION,
     INDICATION, HISTORY, TECHNIQUE, or COMPARISON.
   - Split its body into paragraphs at blank lines.
   - The first non-empty paragraph belongs to the header and is discarded.
     This also holds when the header line itself is empty.
   - Every later paragraph of that section, up to the next header, is the
     target.
   - Indication and history text never enters the target. WET READ,
     NOTIFICATION, RECOMMENDATION(S), ADDENDUM, and COMMENT sections are never
     used.

   This follows the spirit of MIT-LCP `create_section_files.py`, which falls
   back to the last paragraph, but keeps the full trailing body.
3. **`last_paragraph`.** An original report with no known header after
   `FINAL REPORT` uses its last paragraph, as in the official parser. Here the
   earlier paragraphs are often a title or unlabeled clinical history.
4. **`unsectioned`.** Derived captions with no headers and no marker are used
   whole.
5. Otherwise the target is empty. The row is excluded with
   `no_findings_or_impression_section`, which means no labelled section and an
   empty fallback.

Comparison and lateral-view sentence removal is applied after extraction in
every case. A target emptied by removal is excluded with
`empty_report_target_after_sentence_removal`.

**Sentence splitting.** Text is split at `.`, `!`, or `?` followed by
whitespace. A list marker such as `1.` does not end a sentence.

**Counts.** Per-split target-source counts and empty-target reason counts appear
in `download_plan_summary.json` (`report_target_coverage_by_split`) and in
`cohort_summary.json` (`report_targets_before_exclusion_by_split`,
`included_by_split.*.report_target_source`).

Across all 227,835 reports, sources are:

| Source | Reports |
|---|---:|
| both | 122,957 |
| impression | 66,655 |
| findings | 26,895 |
| fallback | 11,183 |
| last_paragraph | 73 |
| none | 72 |

Most `none` reports are a template quirk that puts the narrative under
RECOMMENDATION(S); the rest have only an indication.

## Required inputs

Copy `cohort_config.example.json`, then set paths to the official metadata,
split, and CheXpert CSV files, the JPG root, and the download ledger. Set
exactly one report source:

- `reports_root`: the original `mimic-cxr-reports` tree (primary), or
- `annotations_json`: the existing annotation export, explicitly recorded as a
  derived report source.

Configs in this directory:

- `cohort_config.json`: the primary analysis (`one_frontal_per_study`,
  `reports_root=data/mimic-cxr-reports`, ledger enabled).
- `cohort_config.sensitivity_single_image.json`: sensitivity condition A, with
  output in `locked_cohort_sensitivity_single_image/`.
- `cohort_config.dryrun.json`: the primary config plus the prespecified train
  subset, with output in `locked_cohort_dryrun/`. It is a dry run, not the
  locked cohort.

### Optional population restrictions

- `train_subset_manifest` + `train_subset_manifest_sha256`: a CSV of
  `(subject_id, study_id)` pairs, such as
  `download_plan_B/train_subset_manifest.csv` from `scripts/make_train_subset.py`.
  The hash is required, and the build fails before doing any work if the file's
  SHA-256 differs. The subset is applied after the carve-out and image
  selection, and before the label, report and image checks. It restricts
  final-split **train** rows only. Train studies outside the subset are logged
  as `train_not_in_prespecified_subset`. This reason is counted, but it is not
  an image-availability failure. Val and test are never subset; a manifest pair
  that maps to val or test fails the build. The gate check
  `train_subset_manifest_fully_matched` requires every manifest study to be
  among the selected train candidates. Provenance (path, SHA-256, and the
  sibling `train_subset_summary.json` seed/fraction) is recorded in
  `protocol.json` and in `cohort_summary.json` (`train_subset`).
- `holdout_subject_ids_csv` + `holdout_subject_ids_sha256` (default null): a
  subject list, for example a future MS-CXR holdout. Those subjects are removed
  from train and val and logged as `holdout_subject_removed`. They are applied
  after the carve-out, so the carve-out itself does not change. The official
  test split is never modified; holdout subjects found in test are counted.
  When set, this adds the gate check `holdout_subjects_absent_from_train_val`.

### Near-duplicate review statistics

`near_duplicate_review.csv` lists cross-split pairs first. Each pair carries
statistics computed locally:

- `pixel_correlation_256`, `ssim_256` and `mean_abs_diff_256`, computed on the
  stored files converted to grayscale and resized to 256×256;
- `same_subject`, `same_study`, `same_view`, `same_study_date` and
  `study_date_gap_days`, from the official metadata `StudyDate`;
- `same_original_dimensions`, from the ledger.

`proposed_rule_bucket` applies a **proposed, unapplied** rule
(`PROPOSED_NEAR_DUPLICATE_RULE`): r ≥ 0.98 → `confirmed_duplicate`,
r ≤ 0.90 → `not_duplicate`, otherwise `manual`. Bucket counts are written to
`near_duplicate_rule_proposal.json`. Decisions still come only from
`near_duplicate_review_csv`. Cross-split and within-split pairs are capped
separately at `max_near_duplicate_pairs`; only cross-split truncation fails the
gate.

The local `mimic_preprossed_annotations.json` covers official-train studies
only. It has no official split, view position, labels, or pixels, so it cannot
define the validation/test report cohort.

## Download planning

`plan-download` lists the JPGs the configured input condition needs for every
final split: train, val (official plus carve-out), and test. With a report
source it also applies the report-target filter, and `plan_valid_for_download`
is true only when all three splits are non-empty. With `reports_root` set, every
split has a report source.

`--ignore-report-source` is for **image-download planning only**. It skips the
report filter, so the list is a superset of every report-dependent cohort for
that condition. It is not a cohort definition. The current primary image list
was produced this way:

```bash
python scripts/build_experiment1_cohort.py plan-download \
  --config experiments/experiment1/cohort_config.json \
  --output-dir experiments/experiment1/download_plan_B --ignore-report-source
```

With reports (`download_plan_B_reports/`, `plan_valid_for_download: true`),
non-empty targets are:

| Split | Non-empty targets | Candidates | Of which fallback |
|---|---:|---:|---:|
| train | 200,580 | 203,164 | 9,174 |
| val | 11,767 | 11,927 | 527 |
| test | 2,993 | 3,041 | 292 |

That is 215,340 images in total. All 48 remaining empty test targets are
reports in which every sentence was removed as comparison-dependent.

`download_plan_B/selected_image_paths.txt` holds 218,132 relative paths, one
image per labelled study with a frontal image:

| Split | Patients | Studies | PA | AP | AP AXIAL | Studies with lateral |
|---|---:|---:|---:|---:|---:|---:|
| train | 60,009 | 203,164 | 80,228 | 122,935 | 1 | 98,106 |
| val (official 487 pts / 1,733 studies + carve-out 3,160 pts / 10,194 studies) | 3,647 | 11,927 | 4,756 | 7,171 | 0 | 5,929 |
| test | 289 | 3,041 | 883 | 2,158 | 0 | 1,199 |

Final splits have zero patient overlap. Of the 64,586 official-train patients,
3,229 were carved out; 3,160 of them have a selected study. The older
`download_plan/` folder is the superseded condition-A/annotations plan and is
kept for provenance only.

## Run

```bash
# plan with report targets (done 2026-10-15)
python scripts/build_experiment1_cohort.py plan-download \
  --config experiments/experiment1/cohort_config.json \
  --output-dir experiments/experiment1/download_plan_B_reports

# primary locked cohort, then the sensitivity cohort
python scripts/build_experiment1_cohort.py build \
  --config experiments/experiment1/cohort_config.json
python scripts/build_experiment1_cohort.py build \
  --config experiments/experiment1/cohort_config.sensitivity_single_image.json
```

The build writes:

- a manifest and a row-level exclusion log;
- the removed-sentence log;
- carve-out patients and the carve-out prevalence comparison;
- prevalence and label-overlap tables;
- exact and near-duplicate audits;
- figures, protocol, and data dictionary;
- input checksums (including the ledger) and checksums for every output.

Do not train or tune until `cohort_summary.json` says
`completion_gate_passed: true` and any dHash review queue has been adjudicated.

For adjudication, copy `near_duplicate_review.csv`, add a `decision` column with
`not_duplicate` or `confirmed_duplicate`, and set `near_duplicate_review_csv` in
the config to that reviewed file before rebuilding.

To inventory the current legacy annotation export without claiming the gate is
complete:

```bash
python scripts/build_experiment1_cohort.py audit-annotations \
  --annotations mimic_preprossed_annotations.json \
  --output experiments/experiment1/provisional_annotation_audit.json
```
