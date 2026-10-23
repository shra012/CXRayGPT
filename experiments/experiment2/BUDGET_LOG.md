# Experiment 2 budget decisions after the analysis freeze

The frozen `DESIGN.md` and `PROTOCOL_AMENDMENTS.md` are checksum-pinned by the Phase 7 executor, so budget decisions made after G-FREEZE are logged here. No protocol choice changes.

## B1 (2026-10-23): GREEN on the full test set accepted
- During the Phase 7 val preflight, GREEN-RadLlama2-7b in 4-bit (P10) measured about 10–12 s per pair (16 val pairs). GREEN for G1 and G0b × 3 seeds on the 2,986 test studies therefore costs about 50–61 GPU-h, against about 9 h in DESIGN §10.
- The user chose to run GREEN as designed: full test set, both primary models, 3 seeds. The Phase 7 total is about 80–87 GPU-h, and Experiment 2 now exceeds its 150 GPU-h ceiling (D9/P4) by user decision.
- Options declined: a patient-level subset, seed 1 only, or dropping GREEN.

## B2 (2026-10-23): GREEN on a pre-registered patient-level test subset (supersedes B1)
- User decision, after B1 and before any GREEN output existed: GREEN (secondary metric of P-rep, P10) is scored for the primary pair only (G1 and G0b, all 3 seeds) on a patient-level subset of the test split instead of the full test set.
- Rationale: GREEN-RadLlama2-7b 4-bit measured about 10–12 s per pair in the val preflight, i.e. about 50–61 GPU-h on the full test set; the subset costs about 17–21 GPU-h. GREEN is a secondary metric; the G1 vs G0b comparison stays paired on identical studies with all 3 seeds.
- Subset (fixed before any GREEN output; `experiments/experiment2/subsets/green_test_subset.csv`, git-ignored; SHA-256 in `green_test_subset.sha256`; counts in `green_test_subset_summary.json`): `np.random.default_rng(20261015).permutation` over the sorted unique test `subject_id`s of the locked manifest, whole patients added in that order until ≥ 1,000 studies. Inputs: manifest `subject_id`, `study_id`, `split` only (no labels, predictions or report text). Result: **92 of 289 test patients, 1,011 of 2,986 test studies**.
- Analysis: the access-53 evaluation reports GREEN on the subset (patient cluster bootstrap within the subset, B = 2000, seed 20261015; per-seed Δs); its G1 − G0b p-value is the GREEN entry of the secondary-metric family. CheXbert, RadGraph and every other metric stay on the full test set. The 53-access list is unchanged.
- Execution: the Phase 7 queue launched before B2 is stopped at the boundary before its first GREEN job (no test access is interrupted or repeated), the val preflight is re-run with the B2 code, and the queue resumes with `--resume-approved B2` (`scripts/phase7_b2_stop_resume.sh`).
- Phase 7 estimate: about 43–47 GPU-h (generation ~24, GREEN ~17–21, other ~2), instead of 80–87.
- DESIGN.md and PROTOCOL_AMENDMENTS.md are not edited (frozen, checksum-pinned).
