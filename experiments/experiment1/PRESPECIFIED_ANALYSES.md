# Experiment 1 — prespecified label-reference analyses

Decided 2026-10-15, before any model was evaluated on the cohort.

## Primary test reference
CheXpert labeler output (official `mimic-cxr-2.0.0-chexpert.csv`), U-Zero,
missing → 0, on the full condition-B test split. See `label_audit/LABEL_DEFINITIONS.md`.

## Secondary analysis S1: radiologist reference
- Source: `mimic-cxr-2.1.0-test-set-labeled.csv` (MIMIC-CXR-JPG 2.1.0; one
  radiologist labelled the report text of 687 test studies).
- Population: the radiologist-labelled studies that are in the condition-B test
  split (596 studies at audit time; recomputed on the locked cohort).
- Contradictory rows (`No Finding` = 1 together with a positive pathology; 2
  rows at audit time: studies 57554917, 58286219) are **excluded** from S1.
- Mapping: radiologist "Airspace Opacity" = CheXpert "Lung Opacity". Uncertain
  (-1) and blank map to 0 (U-Zero), matching the primary policy.
- Metrics reported per label only where the S1 population has ≥ 30 positives;
  otherwise descriptive only. Models are scored against both the radiologist
  labels and the CheXpert labels on the same S1 studies.

## Sensitivity analysis S2: studies with no labelled observation
- Population affected: studies whose 14 CheXpert labels are all blank (2,288
  in the condition-B candidates at audit time).
- Before freezing, these reports are characterised locally (no report text
  leaves the machine): explicit normal statement, devices/lines only,
  technical/limited study, other. Counts per category are recorded.
- S2 repeats every primary classification metric (a) excluding all such
  studies and (b) excluding only those without an explicit normal statement.
  The primary analysis keeps them (blank → 0).
