# Experiment 3: deviations log

Deviations from `DESIGN.md` (promoted from `DESIGN_DRAFT.md` at the analysis freeze, 2026-11-13).
Append-only. None changes a model, checkpoint, threshold, endpoint or condition.

## D-E3-1 (2026-11-13, val): allocator option rejected in the xraygpt env

CheXbert jobs run in the `xraygpt` env (torch 1.12.1), which rejects
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ("Unrecognized CachingAllocator option").
The runners no longer set it for that env (commit 8686de4). Val only; no output was produced
by the failed attempt. No effect on results.

## D-E3-2 (2026-11-13, val): arm-E cache record folder missing

`armE_cache_raddino_val` finished its cache (complete, hashes matching) but failed writing its
run record because the record folder did not exist. Fix (commit b2d64e1): `write_record` creates
parent folders; the cache worker writes the record from a complete cache's metadata without
re-encoding. Val only. No effect on results.

## D-E3-3 (2026-11-13): DESIGN.md promoted at the analysis freeze

The draft says it becomes binding when promoted to `DESIGN.md` before any Experiment 3
generation. The val audit (both arms) ran under `DESIGN_DRAFT.md` with amendments A-E3-1 and
A-E3-2 committed beforehand (last design commit e7fe690), and the text was not changed after
that. `DESIGN.md` is a verbatim copy of that file, frozen with the analysis freeze, before any
test access. No test data was read before the freeze.

## D-E3-4 (2026-11-13, before test): test inputs at Experiment 2 Phase 7 paths

The Experiment 3 runner looked for Experiment 2 test artefacts at the val-phase paths. Phase 7
wrote them to separate test folders (C1 merged predictions, CheXbert reference labels, C4-lab
test label sets, C0 test generations and labels). Commit bbcee90 points the test split at those
folders; val paths are unchanged. Found by the test dry run; no test access happened.

## D-E3-5 (2026-11-13, before test): test condition manifests built inside the test queue

§13.1 asks for the condition manifests' SHA-256 in the freeze. The test manifests (base
perturbations, donors, injections; final per-model condition tables) are built by the frozen
code from `audit_test.csv` (hashed in the freeze) as the first CPU stages of the test queue,
and their SHA-256 values are written to `base_summary.json` / `conditions_summary.json`.
The freeze pins the code commit, the audit sets, the seeds and the inputs instead. Manifest
construction reads label tables and audit metadata only; perturbations are applied later,
inside the guarded cache access.

## D-E3-6 (2026-11-14, test): planned stop of the arm-E test queue at the K-ENS3 ensemble

The arm-E test queue stopped with `armE_ensemble_K-ENS3_test_blocked`: the ensemble job (access 8)
is planned before its member predictions exist, so the plan marks it blocked and the queue stops
by design (the same stop happened on val). All earlier jobs (accesses 1-7) finished with code 0.
Resumed with `--resume-approved D-E3-6` (standing user rule: designed queue stops are resumed and
logged). Completed jobs are skipped by their completeness check, so no access is repeated;
`--rerun-access` is not used.

## D-E3-7 (2026-11-16, step 7): review export fixes and sample size

- `export_exp3_review.py` read the test C4-lab labels from the val-phase folder; now uses
  `labels_dir_for` (same fix as D-E3-4). No test access: the export reads existing test outputs
  (access log still 37).
- Calibration round: val has no occlusion set, so no `localization` errors; 5 per category over the
  4 remaining categories gives the planned 20 items (was 4 per category = 16).
- Blinded test sample: 162 items, not 200. §7.2 takes 40 per category "all if fewer", and only 2
  `localization` errors exist (few eligible occlusion pairs for G1; see TEST_RESULTS).

## D-E3-8 (2026-11-17, step 7): exploratory automated taxonomy for G-ENC

User decision 2026-11-17, after the test results: the §7.1 automated taxonomy (rules unchanged) is
also applied to G-ENC's test outputs (one seed, C2-lab prompt labels) and reported as EXPLORATORY.
No human review of G-ENC errors; the blinded review stays on G1 as frozen. Script
`scripts/exp3_taxonomy_counts.py`, aggregates in `results/experiment3/taxonomy_test.json`. No new
test access (log still 37).

## D-E3-9 (2026-11-19, step 7): review packets sent as an AES-256 encrypted email attachment

§7.2 and the review README say packets are never e-mailed. User decision 2026-11-19: send the two
packets (calibration_val, blinded_test: packet.html, items.csv, blank forms, DUA notice) to the second
reviewer as one AES-256 encrypted zip, password shared out of band (not in the e-mail). `key.csv`
(study/subject IDs) is excluded and stays on this machine. The second reviewer is PhysioNet-credentialed
and has signed the MIMIC-CXR DUA (user). Google stores only ciphertext. No effect on the review protocol.
