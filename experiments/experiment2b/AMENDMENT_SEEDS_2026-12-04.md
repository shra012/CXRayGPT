# Amendment A-2b-SEEDS (2026-12-04): seeds 20261016 and 20261017 for G-ENC and L*

Committed before any GPU job of this amendment. It amends D-2b-2 (one seed) by adding seeds; it does not
change, replace or re-select anything that was frozen or reported for seed 20261015.

## Why

D-2b-2 (2026-11-11) ran Exp 2b with one seed. Every G-ENC claim in Experiments 2–8 therefore rests on one
trained checkpoint, and seed-to-seed variation is unmeasured. The user decided on 2026-12-04 to measure it
for the headline results before submission.

## Status of this analysis

- **Post-test sensitivity analysis.** Seed 20261015 was already evaluated on test (Exp 2b, 2026-11-12) and
  its results are final. Nothing below can change which arm, checkpoint rule, labels or decoding were
  chosen: all are fixed by `STEP2_DESIGN.md`, `TEST_FREEZE.json` and the smoke settings.
- **Reporting.** The seed-20261015 results stay the pre-registered primary results. The 3-seed results are
  reported next to them as this amendment's sensitivity analysis, whatever their direction.

## What runs (identical recipe per seed s in {20261016, 20261017})

Order: all of seed 20261016, then all of seed 20261017. One GPU job at a time (`scripts/gpu_lock.sh`).

| Step | Content | Fixed by |
|---|---|---|
| 1 | C2-lab cross-fit folds 1–5 for seed s, then label assembly with the full C2 seed-s model (Exp 2 `c2_convnext_tiny_224_seed{s}`) at its frozen P1 params | `STEP2_DESIGN.md` §6 ("labels are cross-fitted per seed, as in step 1") |
| 2 | G-ENC stage-1 alignment, then main training | step-2 recipe; micro-batch and generation batch from the existing G-ENC smoke settings |
| 3 | G-ENC val-subset generations at ckpt50 and ckpt100, CheXbert, A13 checkpoint selection | step-2 A13 rule |
| 4 | L* (G3-C2lab) training, val generations, A13 selection | step-2 `lstar` stage |
| 5 | Pre-specified confirmation rule on val (`STEP2_DESIGN.md` §6): Δ(G-ENC − L*) > 0 in 3/3 seeds, 3-seed mean ≥ +0.02, seed-paired bootstrap CI excludes 0 | reported, not a gate |
| 6 | **MIMIC test, once per seed, through the `xraybench` guard**: G-ENC and L* seed s at their A13 checkpoints, C2-lab test labels from C2 seed s, frozen decoding; CheXbert and RadGraph | `TEST_PROTOCOL.md` engine and scorers, unchanged |
| 7 | Exp 7 external: G-ENC seeds s and G1 seeds 20261016/17 (existing Exp 2 checkpoints) on IU X-ray and VinDr-CXR test | Exp 7 `ANALYSIS_FREEZE` pipeline, unchanged |
| 8 | Exp 3 arm E (G-ENC − L*) for seed s on `audit_test` | Exp 3 arm-E pipeline, unchanged |

Code change: `scripts/exp2b_step1.py` and `exp2b_step2.py` read the seed from `XRB_SEED` (default 20261015)
and the arm list from `XRB_ARMS`. Seed-20261015 paths are unchanged; new outputs carry a `_seed{s}` suffix.

## Analyses fixed now

- **Exp 2 (MIMIC test).** Primary sensitivity: 3-seed mean of the seed-paired difference G-ENC_s − G1_s
  (G1 = Exp 2 system, seed-matched), CheXbert micro-F1-14, with a seed-paired patient bootstrap (B = 2000,
  same draws for every system). Also per seed, the 3-seed mean of G-ENC − L*, and the G-ENC seed SD.
  No new Holm family: these are reported as sensitivity estimates next to the frozen results.
- **Exp 7.** 3-seed mean of G-ENC_s − G1_s on IU and VinDr, same bootstrap.
- **Exp 3.** Arm-E endpoints (OVR-FP, NORM-override, IDI) per seed and as 3-seed means.
- **Experiments 4, 5, 6 and 8 stay single-seed** and keep that limitation.

## Budget and stop rules

- About 18 GPU-h per seed for training and val (folds 1.5, align 1.8, main 9, L* 4.7, generations 1.5),
  plus about 2 GPU-h per seed for test, external and audit generations. Total about 40 GPU-h.
- The step-2 45 GPU-h ceiling applies to each seed's queue.
- A run that fails for an infrastructure reason is fixed, logged as a deviation and resumed; any change to
  a recipe setting stops the queue for a user decision.
- New MIMIC test accesses are logged by the guard and counted in the paper's access total.
