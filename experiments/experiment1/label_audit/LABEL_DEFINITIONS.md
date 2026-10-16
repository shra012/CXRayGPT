# Experiment 1 label definitions and internal-consistency audit

Revision plan step 1: define the exact output label set and document how No Finding,
Support Devices, uncertain labels and missing labels are handled.
Gate: the label definitions are internally consistent.

- Audit date: 2026-10-15. Cohort: condition B (`one_frontal_per_study`), taken from
  `experiments/experiment1/download_plan_B/download_plan.csv`. That is 218,132 studies:
  train 203,164, val 11,927 (official 1,733 plus carve-out 10,194), test 3,041.
- Generator: `scripts/audit_experiment1_labels.py`. It is read-only with respect to the
  cohort and runs on CPU. Re-run it with
  `python -I scripts/audit_experiment1_labels.py`.
- **Gate verdict: PASS.** The label definitions are internally consistent for the
  primary endpoint (U-Zero) and for the declared U-Ones sensitivity analysis.
  `label_audit_summary.json` records `gate_label_definitions_internally_consistent: true`.
- This audit changes nothing in the protocol. All recommendations are in section 6.

## 1. Sources and provenance

| File | Location | SHA-256 | Verified against official `SHA256SUMS.txt` |
|---|---|---|---|
| CheXpert labels (primary) | `mimic-cxr-2.0.0-chexpert.csv/mimic-cxr-2.0.0-chexpert.csv` | `efb1eac7…6ace1a` | yes, indirectly. The official list holds only the `.gz` (`8a827c9a…`). The official `.gz` was downloaded, its hash matched, and its decompressed bytes are identical (`cmp`) to the local CSV. |
| NegBio labels | `data/mimic-cxr-jpg-meta/mimic-cxr-2.0.0-negbio.csv.gz` | `22000d42…404623` | match |
| Radiologist test labels | `data/mimic-cxr-jpg-meta/mimic-cxr-2.1.0-test-set-labeled.csv` | `9bf49139…afa061` | match |
| README (bucket root) | `data/mimic-cxr-jpg-meta/README` | `af51555b…9795fb` | match |

The README at the 2.1.0 bucket root is the **v2.0.0 README text**. It does not describe
`mimic-cxr-2.1.0-test-set-labeled.csv`. The semantics of that file in section 4 come from
the PhysioNet MIMIC-CXR-JPG v2.1.0 project description (fetched 2026-10-15) and from
inspecting the file itself.

## 2. Output label set: data dictionary (14 binary outputs)

The index order is exactly the order of `label_vector` in the plan and the manifest.
It is `CXRayGPT1/cohort.py::MIMIC_CXR_LABELS`, which is alphabetical. This is **not** the
column order of the official CSV. Every one of the 218,132 plan `label_vector`s was
recomputed from the CheXpert table with U-Zero mapping: 0 mismatches. `label_names`
(`|`-joined) matched in every row too.

| Index | Label | Binary column | Raw column | Type | Overall n(1) | n(0) | n(-1) | n(blank) | Prev. U-Zero | Prev. U-Ones |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Atelectasis | `label_atelectasis` | `raw_label_atelectasis` | pathology | 44,205 | 1,445 | 9,961 | 162,521 | 0.203 | 0.248 |
| 1 | Cardiomegaly | `label_cardiomegaly` | `raw_label_cardiomegaly` | pathology | 42,906 | 14,670 | 5,775 | 154,781 | 0.197 | 0.223 |
| 2 | Consolidation | `label_consolidation` | `raw_label_consolidation` | pathology | 10,320 | 7,680 | 4,141 | 195,991 | 0.047 | 0.066 |
| 3 | Edema | `label_edema` | `raw_label_edema` | pathology | 26,364 | 23,567 | 12,869 | 155,332 | 0.121 | 0.180 |
| 4 | Enlarged Cardiomediastinum | `label_enlarged_cardiomediastinum` | `raw_label_enlarged_cardiomediastinum` | pathology | 6,866 | 4,888 | 8,983 | 197,395 | 0.031 | 0.073 |
| 5 | Fracture | `label_fracture` | `raw_label_fracture` | pathology | 4,206 | 853 | 543 | 212,530 | 0.019 | 0.022 |
| 6 | Lung Lesion | `label_lung_lesion` | `raw_label_lung_lesion` | pathology | 5,938 | 760 | 1,063 | 210,371 | 0.027 | 0.032 |
| 7 | Lung Opacity | `label_lung_opacity` | `raw_label_lung_opacity` | pathology | 49,444 | 2,757 | 3,647 | 162,284 | 0.227 | 0.243 |
| 8 | No Finding | `label_no_finding` | `raw_label_no_finding` | summary label | 72,303 | 0 | 0 | 145,829 | 0.331 | 0.331 |
| 9 | Pleural Effusion | `label_pleural_effusion` | `raw_label_pleural_effusion` | pathology | 52,162 | 24,955 | 5,627 | 135,388 | 0.239 | 0.265 |
| 10 | Pleural Other | `label_pleural_other` | `raw_label_pleural_other` | pathology | 1,880 | 114 | 719 | 215,419 | 0.009 | 0.012 |
| 11 | Pneumonia | `label_pneumonia` | `raw_label_pneumonia` | pathology | 15,575 | 21,882 | 17,589 | 163,086 | 0.071 | 0.152 |
| 12 | Pneumothorax | `label_pneumothorax` | `raw_label_pneumothorax` | pathology | 10,083 | 40,650 | 1,086 | 166,313 | 0.046 | 0.051 |
| 13 | Support Devices | `label_support_devices` | `raw_label_support_devices` | non-pathology observation | 64,669 | 3,352 | 233 | 149,878 | 0.296 | 0.298 |

- **Pathology labels.** The No Finding exclusivity rule uses 12 labels: indices
  0–7 and 9–12. That is all 14 outputs except No Finding (8) and Support Devices (13).
- **Per-split counts.** See `label_value_counts_by_split.csv`, which gives
  1/0/-1/blank counts, U-Zero/U-Ones prevalence and uncertainty rate for each split.

### Raw value semantics

These are the official CheXpert/NegBio semantics, kept unchanged in `raw_label_*`.

| Raw | Meaning |
|---|---|
| `1.0` | Positively mentioned in the report. |
| `0.0` | Negatively mentioned ("no pneumothorax"). |
| `-1.0` | Uncertain mention ("cannot be evaluated") or ambiguous language ("cardiac contours are stable"). |
| blank | Not mentioned in the report. |

## 3. Handling policy

| Case | Primary endpoint (U-Zero) | Declared sensitivity (U-Ones) |
|---|---|---|
| `1` | 1 | 1 |
| `0` | 0 | 0 |
| `-1` (uncertain) | 0 | 1 |
| blank (not mentioned) | 0 | 0 |
| Raw ternary | kept in `raw_label_*` | recomputed from `raw_label_*` |

- **No Finding.** The official table gives it only `1` or blank. There is never `0` or
  `-1`: 0 such values among the 218,132 studies.
  - The CheXpert definition sets `1` only when none of the 13 observations is mentioned
    as positive or uncertain **and** no phrase from CheXpert's extra `no_finding` list is
    present.
  - So No Finding is **not** the complement of the pathology labels. It must never be
    derived as `1 - max(pathology)`.
  - The model predicts it as an independent 14th output.
  - The cohort enforces mutual exclusivity: rows with No Finding = 1 and any U-Zero
    pathology = 1 are excluded as `inconsistent_no_finding`. This audit found 0 such rows.
- **Support Devices.** It is an output, but it is not a pathology. It may coexist with
  No Finding = 1, following the official semantics.
- **Missing labels.** A blank means "not mentioned" and maps to 0 under both policies.
  - A study with all 14 labels blank: CheXpert assigned nothing. The README notes 2,414
    such studies in the full table, and 2,288 are in condition B.
  - These studies stay in the cohort as an all-zero vector. See finding F3.
- **Studies with no CheXpert row.** 8 official studies have no CheXpert row because they
  have no findings or impression section. They never enter the cohort: 218,140 selected
  studies minus 218,132 labelled studies.

## 4. Radiologist-labelled test set (`mimic-cxr-2.1.0-test-set-labeled.csv`): precise semantics

- **Origin.** The file was added in MIMIC-CXR-JPG v2.1.0, together with `RECORDS`.
  These are "manually curated labels used for evaluation of CheXpert and NegBio".
  - A **single radiologist** annotated the **radiology reports** of a test subset.
  - These are report-text annotations made by a human. They are **not** image-level
    ground truth.
- **Structure.** 687 rows and 15 columns: `study_id` plus 14 labels.
  - There is **no `subject_id`**. Rows link to the cohort by `study_id`, which is unique.
  - The column order differs from the CheXpert table.
  - The CheXpert "Lung Opacity" column is named **`Airspace Opacity`**. This audit maps it
    to `Lung Opacity`.
- **Values.** Values are blank (not mentioned), `1.0` (mentioned and present), `0.0`
  (mentioned and absent) or `-1.0` (mentioned and uncertain).
  - The guidelines required a value whenever a finding was mentioned, even if uncertain,
    so that labelers can be evaluated on detecting mentions.
- **No Finding rule.** No Finding = 1 only if the impression mentions no abnormality
  at all. Support devices are not counted as abnormalities for this rule.
  - The description says reports of unclear normality (e.g. "no change from previous")
    were labelled `-1`. The file nonetheless holds **only `1` (30 rows) or blank** for
    No Finding. There is no `-1`.
- **Internal consistency of the file.** 9 rows are all blank.
  - 2 rows (study 57554917 and study 58286219, both in condition-B test) have
    No Finding = 1 together with a positive pathology: Lung Opacity and Pleural Effusion
    in the first, Edema and Fracture in the second. Both also have an uncertain Pneumonia.
  - These rows break the mutual-exclusivity rule the cohort applies to CheXpert.
- **Overlap with condition B** (`radiologist_test_set_overlap.csv`):

| Status | Studies |
|---|---:|
| official test, in condition-B **test** | **596** (19.6% of 3,041 condition-B test studies) |
| official test, no frontal image (lateral-only, not evaluable in condition B) | 80 |
| official **validate**, in condition-B val | 9 |
| not present in the official split table or the CheXpert table | 2 |

- **The subset is not a random sample of the test split.**
  - It is enriched for pathology. Under CheXpert U-Zero, No Finding prevalence is 9.6% in
    the subset against 17.7% in the whole test split. Fracture is 7.6% against 2.6%,
    Pneumothorax 7.0% against 3.1%, and Pleural Other 4.7% against 1.7%.
  - See `radiologist_subset_representativeness.csv`.

## 5. Audit findings and verdicts

### F1 — Label order and schema: **consistent**

- The 14 labels are present under identical names in the CheXpert and NegBio tables,
  and in the radiologist file after the Airspace Opacity → Lung Opacity rename.
- The order matches `cohort.py`.
- The plan's `label_vector` equals U-Zero CheXpert in 218,132 of 218,132 rows.

### F2 — No Finding mutual exclusivity: **consistent**

The cohort counts are 0 in every split and overall. The full official CheXpert and NegBio
tables also have 0 violations in all 227,827 rows.

| Check (`no_finding_consistency.csv`) | train | val | test | overall |
|---|---:|---:|---:|---:|
| No Finding = 1 and any pathology = 1 | 0 | 0 | 0 | **0** |
| No Finding = 1 and any pathology = -1 (would conflict under U-Ones) | 0 | 0 | 0 | **0** |
| No Finding = 1 under U-Ones and any pathology = 1 under U-Ones | 0 | 0 | 0 | **0** |
| No Finding value outside {1, blank} | 0 | 0 | 0 | 0 |

- No exclusions were needed: the plan reports `inconsistent_no_finding_removed: 0`.
- The U-Ones sensitivity analysis needs **no** extra No Finding rule, because CheXpert
  never sets No Finding when a pathology is uncertain.

### F3 — Studies with no positive pathology and No Finding not 1: **consistent with the definition, but a documented label-noise source**

There are 12,781 such studies (5.9%). The categories below partition them.

| Category | train | val | test | overall |
|---|---:|---:|---:|---:|
| All 14 labels blank | 2,138 | 130 | 20 | 2,288 |
| Support Devices = 1 only; No Finding not set | 2,499 | 159 | 23 | 2,681 |
| ≥1 uncertain pathology; no Support Devices = 1 | 5,226 | 322 | 91 | 5,639 |
| Only explicit negatives and blanks (No Finding suppressed by CheXpert's extra-findings list) | 2,022 | 125 | 19 | 2,166 |
| Other (Support Devices = -1 only) | 7 | 0 | 0 | 7 |

- **All-zero vectors.** Under U-Zero, 10,100 studies (4.6%) have all 14 outputs = 0.
  The split counts are train 9,393, val 577 and test 130. Under U-Ones the total falls to
  4,454.
- **Examples.** `no_finding_consistency_examples.csv` lists up to 5 study IDs per split
  and category.
- **Device-only studies.** These 2,681 studies would be "No Finding + devices" if No
  Finding were defined as an absence of pathology. CheXpert leaves No Finding blank for
  them, even though the table semantics allow No Finding together with devices. Reasons
  include uncertain or negated mentions, and the No Finding suppression list.

### F4 — Support Devices × No Finding: **consistent** (coexistence allowed)

| | train | val | test | overall |
|---|---:|---:|---:|---:|
| No Finding = 1 | 67,634 | 4,130 | 539 | 72,303 |
| No Finding = 1 and Support Devices = 1 | 9,182 | 570 | 126 | **9,878** |
| Share of No Finding = 1 studies with devices | 13.6% | 13.8% | 23.4% | 13.7% |
| No Finding = 1 and Support Devices = -1 | 37 | 2 | 0 | 39 |

- The 39 studies with No Finding = 1 and Support Devices = -1 become No Finding = 1 with
  Support Devices = 1 under U-Ones. This is allowed.
- 15.3% of Support Devices = 1 studies are also No Finding = 1. A device output must not
  be treated as evidence of abnormality.

### F5 — CheXpert vs NegBio (`chexpert_vs_negbio_agreement.csv`): **high agreement**

All values are overall, n = 218,132.

| Label | % agree (1/0/-1/blank) | κ (1/0/-1/blank) | % agree (ternary, both mentioned) | κ (ternary, both mentioned) | % agree (U-Zero) | κ (U-Zero) | κ (U-Ones) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Atelectasis | 0.992 | 0.981 | 0.970 | 0.910 | 0.9929 | 0.978 | 0.992 |
| Cardiomegaly | 0.974 | 0.944 | 0.912 | 0.834 | 0.9750 | 0.917 | 0.996 |
| Consolidation | 0.993 | 0.963 | 0.930 | 0.888 | 0.9980 | 0.978 | 0.954 |
| Edema | 0.990 | 0.978 | 0.964 | 0.944 | 0.9968 | 0.985 | 0.973 |
| Enlarged Cardiomediastinum | 0.999 | 0.994 | 0.990 | 0.985 | 0.9991 | 0.985 | 0.998 |
| Fracture | 0.996 | 0.921 | 0.846 | 0.669 | 0.9971 | 0.919 | 0.907 |
| Lung Lesion | 0.999 | 0.982 | 0.965 | 0.910 | 0.9991 | 0.983 | 0.991 |
| Lung Opacity | 0.989 | 0.972 | 0.957 | 0.798 | 0.9955 | 0.987 | 0.979 |
| No Finding | 0.983 | 0.962 | 1.000 | n/a (constant) | 0.9832 | 0.962 | 0.962 |
| Pleural Effusion | 0.993 | 0.987 | 0.981 | 0.963 | 0.9945 | 0.985 | 0.994 |
| Pleural Other | 1.000 | 0.984 | 0.968 | 0.929 | 0.9996 | 0.978 | 0.998 |
| Pneumonia | 0.994 | 0.986 | 0.976 | 0.963 | 0.9959 | 0.969 | 0.987 |
| Pneumothorax | 0.994 | 0.985 | 0.975 | 0.926 | 0.9953 | 0.944 | 0.947 |
| Support Devices | 0.992 | 0.982 | 0.989 | 0.887 | 0.9947 | 0.987 | 0.991 |

- **Ranges.** U-Zero κ runs from 0.917 (Cardiomegaly) to 0.987 (Support Devices), median
  0.978. Over the 4-category raw values κ runs from 0.921 to 0.994.
- **Ternary where both labelers mention the label.** This is the lowest agreement:
  Fracture 0.669, Lung Opacity 0.798, Cardiomegaly 0.834.
- **No Finding.** NegBio assigns No Finding more often than CheXpert does: 75,438 against
  72,303 studies.
- **Not independent validation.** The two labelers share a mention-extraction and
  negation pipeline. Their agreement bounds tool disagreement, not label accuracy.

### F6 — CheXpert labeler vs radiologist (`radiologist_vs_labeler_agreement.csv`): **moderate to excellent; label noise is material for several labels**

- **Basis.** n = 596 condition-B test studies. Both sides use the same mapping in each
  comparison: U-Zero against U-Zero, and U-Ones against U-Ones.
- **Intervals.** The kappa intervals are 1,000-sample bootstrap 95% CIs (seed 20261015).
- **Extra comparisons.** The CSV also holds Wilson CIs, PPV, CheXpert U-Ones against
  radiologist U-Zero, and NegBio against the radiologist.

| Label | Rad pos (U-Zero) | Sens | Spec | κ U-Zero (95% CI) | Rad pos (U-Ones) | Sens | Spec | κ U-Ones |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Atelectasis | 172 | 0.94 | 0.98 | 0.92 (0.88–0.95) | 207 | 0.97 | 0.99 | 0.97 |
| Cardiomegaly | 134 | 0.91 | 0.92 | 0.78 (0.72–0.83) | 170 | 0.95 | 0.98 | 0.93 |
| Consolidation | 46 | 0.91 | 0.97 | 0.81 (0.71–0.89) | 68 | 0.96 | 1.00 | 0.97 |
| Edema | 127 | 0.90 | 0.97 | 0.87 (0.81–0.91) | 165 | 0.95 | 0.97 | 0.90 |
| Enlarged Cardiomediastinum | 36 | 0.61 | 0.96 | 0.50 (0.36–0.63) | 66 | 0.73 | 0.96 | 0.67 |
| Fracture | 35 | 0.91 | 0.98 | 0.79 (0.67–0.88) | 37 | 0.92 | 0.98 | 0.82 |
| Lung Lesion | 42 | 0.81 | 0.98 | 0.75 (0.64–0.85) | 51 | 0.80 | 0.99 | 0.80 |
| Lung Opacity | 146 | 0.92 | 0.88 | 0.73 (0.67–0.79) | 146 | 0.95 | 0.86 | 0.72 |
| No Finding | 29 | 0.83 | 0.94 | 0.53 (0.39–0.65) | 29 | 0.83 | 0.94 | 0.53 |
| Pleural Effusion | 234 | 0.89 | 0.97 | 0.88 (0.83–0.91) | 255 | 0.95 | 0.99 | 0.95 |
| Pleural Other | 22 | 0.59 | 0.97 | 0.50 (0.31–0.67) | 22 | 0.82 | 0.97 | 0.63 |
| Pneumonia | 46 | 0.63 | 0.93 | 0.46 (0.33–0.58) | 122 | 0.95 | 0.95 | 0.84 |
| Pneumothorax | 25 | 0.84 | 0.96 | 0.61 (0.46–0.74) | 35 | 0.91 | 0.97 | 0.78 |
| Support Devices | 196 | 0.97 | 0.89 | 0.82 (0.77–0.86) | 196 | 0.97 | 0.89 | 0.82 |

- **U-Zero.** κ runs from 0.46 (Pneumonia) to 0.92 (Atelectasis), median 0.77.
  Sensitivity runs from 0.59 to 0.97 and specificity from 0.88 to 0.98.
- **U-Ones.** κ runs from 0.53 (No Finding) to 0.97, median 0.82.
- **Main disagreement.** The labeler and the radiologist mostly disagree on *which*
  mentions are uncertain. This is clearest for Pneumonia: 46 radiologist positives under
  U-Zero against 122 under U-Ones.
- **No Finding is a weak reference** (κ 0.53, PPV 0.42). The radiologist's rule
  ("impression mentions no abnormality at all") is stricter than CheXpert's.

### F7 — Statistical power (`underpowered_labels.csv`; threshold < 30 positives)

- **Full condition-B val and test: no label is underpowered** under either policy.
  - The smallest val count is Pleural Other with 116 positives under U-Zero.
  - The smallest test count is Pleural Other with 52.
  - Test labels with fewer than 100 positives under U-Zero have **limited precision**
    (wide CIs): Pleural Other 52, Fracture 78, Pneumothorax 94.
- **Radiologist subset (n = 596), U-Zero.** Three labels are **underpowered**:
  No Finding (29), Pneumothorax (25) and Pleural Other (22). Under U-Ones, No Finding (29)
  and Pleural Other (22) remain underpowered.
  - Eight labels have fewer than 100 positives: Consolidation, Enlarged
    Cardiomediastinum, Fracture, Lung Lesion, No Finding, Pleural Other, Pneumonia and
    Pneumothorax.

### Verdict summary

| Item | Verdict |
|---|---|
| Label order and schema (cohort.py, plan, official tables, radiologist file) | consistent |
| `label_vector` reproduces U-Zero CheXpert | consistent (0 / 218,132 mismatches) |
| No Finding exclusive of positive pathology, U-Zero | consistent (0 violations) |
| No Finding exclusive of positive pathology, U-Ones | consistent (0 violations) |
| No Finding value domain {1, blank} | consistent |
| No Finding ≠ complement of pathology (12,781 studies) | consistent with the definition; documented |
| Support Devices may coexist with No Finding (9,878 studies) | consistent with the stated policy |
| All-blank studies (2,288) mapped to an all-zero vector | consistent with the missing → 0 policy; flagged as label noise |
| CheXpert vs NegBio | high agreement (U-Zero κ 0.92–0.99) |
| Radiologist file internal No Finding exclusivity | **inconsistent in 2 of 687 rows** (outside our label source) |
| **Gate: label definitions internally consistent** | **PASS** |

## 6. Recommendations (not protocol changes)

1. **Keep the CheXpert labels (U-Zero) as the primary test reference for the whole
   condition-B test split.** Do not replace them with radiologist labels for the subset.
   - The radiologist file covers only 19.6% of test studies.
   - That subset is enriched for pathology and is not random.
   - It is a single reader labelling report text, not images.
   - It leaves three labels underpowered.
   - Mixing two reference standards inside one test set would make per-label metrics
     hard to interpret.
2. **Add a prespecified secondary analysis: "radiologist-reference subset".**
   - Scope: the 596 overlapping test studies, with radiologist labels as the reference.
   - Use the same U-Zero mapping, with U-Ones as sensitivity.
   - Report per-label metrics only for labels with ≥ 30 radiologist positives. That
     excludes No Finding, Pneumothorax and Pleural Other under U-Zero. Report those three
     descriptively or pooled.
   - Also report each model's score against CheXpert labels on the **same 596 studies**,
     so that the effect of the reference is isolated from the effect of the subset.
   - Prespecify the handling of the 2 radiologist rows that have No Finding = 1 together
     with a positive pathology. The audit suggested setting No Finding = 0 there.
     **Superseded 2026-10-15 by user decision:** these 2 rows are excluded from S1
     (see `../PRESPECIFIED_ANALYSES.md`).
   - The 9 radiologist-labelled official-validate studies sit in condition-B val. They
     must not be used as test evidence.
3. **All-zero studies.** Run an additional sensitivity analysis that drops the 2,288
   all-blank studies from evaluation (130 val studies, 20 test studies). These studies
   carry no label information but are scored as negatives for all 14 outputs.
4. **No Finding is an independent output.** Do not derive or post-process it from the
   pathology predictions. Never count Support Devices as an abnormality in any
   "normal vs abnormal" summary.
5. **Report precision for small labels.** Report CIs for every per-label metric, and
   state that the test estimates for Pleural Other (52 positives), Fracture (78) and
   Pneumothorax (94) are low-precision.
6. **Interpret per-label results against labeler agreement.** For Pneumonia, Enlarged
   Cardiomediastinum, Pleural Other and No Finding, CheXpert agrees only moderately with
   the radiologist (κ ≈ 0.46–0.53 under U-Zero). Model–reference agreement on these
   labels is bounded by reference noise.

## 7. Files

All files are in `experiments/experiment1/label_audit/`. Checksums are in `checksums.sha256`.

- `label_value_counts_by_split.csv`: per-label 1/0/-1/blank counts, prevalence under
  U-Zero and U-Ones, and uncertainty rate, by split and overall.
- `no_finding_consistency.csv`, `no_finding_consistency_examples.csv`,
  `no_finding_uones_conflicts_by_label.csv`
- `support_devices_vs_no_finding.csv`
- `chexpert_vs_negbio_agreement.csv`
- `radiologist_test_set_overlap.csv`, `radiologist_vs_labeler_agreement.csv`,
  `radiologist_subset_representativeness.csv`
- `underpowered_labels.csv`
- `label_audit_summary.json`: machine-readable verdicts, input hashes and checksum
  verification.
- `figures/prevalence_by_split_uzero_vs_uones.png`, `figures/uncertainty_rate_by_label.png`,
  `figures/labeler_agreement_kappa.png`
