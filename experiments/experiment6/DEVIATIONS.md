# Experiment 6: deviations and implementation choices

Design: `DESIGN_DRAFT.md` (2026-11-18; D1-D13 = recommended defaults, accepted by the user 2026-11-18).
Deviations are `D-E6-n`; implementation choices that the draft leaves open are `IC-E6-n` (fixed before
any D-cal metric was computed). No frozen document of another experiment is edited.

## Deviations

**D-E6-1 (2026-11-18): order of execution, ReXVal after the val signals.** Design 13 puts the ReXVal
validation (step 3) before any G-ENC signal is computed on D. ReXVal is not downloaded (it needs the
user's PhysioNet DUA), and the coordinator instructed us to finish all work that does not need it.
The val GPU queue and the D-fit / D-cal analysis were therefore run first. The ReXVal gate code
(`xraybench/exp6_rexval.py`) is written and tested on synthetic data only. Why this cannot bias the
gate: V1-V4 use only ReXVal's own reference and third-party candidate texts. No G-ENC output and no
D result enters them, and the thresholds (τ_b ≥ 0.30, CI > 0) and the fallback order were fixed in
the draft before any signal was computed. Consequence: the val analysis is reported for E1 (the
default primary) and, as a ready fallback, for E-GREEN on D-cal. If V1 fails, the §3.2 fallback
applies unchanged, and only the outcome column used in the frozen analysis changes.

**D-E6-2 (2026-11-18): shared engine change, additive sampling path.** `xraybench/fast_greedy.py`
is used by the frozen Exp 2b and Exp 3 runs. It gained an optional `sampling=SamplingConfig(...)`
argument (default `None`), as design 4 (U5) requires. With `sampling=None` the code path is the
previous arg-max. Checks run before commit (CPU, tiny random LLaMA, 2026-11-18):
- `tests/test_exp6_llm.py::test_greedy_path_identical_to_pre_change_engine`: the outputs (text,
  `n_new_tokens`, `stop_reason`) are identical to the pre-change file
  (`git show 3d65290:xraybench/fast_greedy.py`, loaded side by side) for pruned and continuous
  loops at batch sizes 1, 3, 5 and 12. Also tested: temperature → 0 reproduces greedy, and seeded
  samples are independent of batch size and chunking. Passed.
- The existing engine tests all pass: `test_exp2_fast_greedy.py` (12), `test_exp2_generator_llm.py`
  (15), `test_exp2_generation_p7.py` (4), `test_exp2_phase7_generation.py` (1),
  `test_exp3_generation.py` (2), `test_exp2b_step2.py` (20), `test_exp8_operational.py` (4).
- `test_exp3_arm_e.py`: 18/20 pass, including every generation test. The two failures do not touch
  the decoder:
  - `RadDinoCacheTests.test_cache_raddino` also fails on a clean export of the pre-change commit
    3d65290 (pre-existing: the worker now returns a record for a complete cache instead of raising);
  - `PlannerTests.test_test_refusals` passes on the clean export and fails only in the working tree,
    because the Exp 3 test phase is complete there. This depends on the state of the tree, not on
    the code.

## Implementation choices (fixed before any D-cal metric)

- **IC-E6-1 D size.** D = 3,730 studies / 1,178 patients. D-fit = 1,925 studies / 589 patients;
  D-cal = 1,805 / 589. The draft's ≈ 1,865 for D-cal was an estimate; the patient split is
  50/50 by patients, seed 20261015 (`exp6_signals.patient_split`).
- **IC-E6-2 Reference.** The reference is CheXbert of `target_original`
  (`experiments/experiment2/runs/scoring/chexbert/ref_target_original_val.csv`), U-Zero (protocol
  4.2). U-Ones is a sensitivity analysis.
- **IC-E6-3 K-ENS3 thresholds (U2, U3a).** K-ENS3 has no frozen thresholds. Per-label F1-max
  thresholds (`metrics.f1_optimal_threshold`) are fitted on the val studies of all patients outside
  D-cal (val minus D-cal patients), with K-ENS3 seed 20261015 (seed-matched to G-ENC, as in Exp 3
  arm E).
- **IC-E6-4 Label sources.** U1-C2 uses C2 seed 20261015 probabilities through its frozen val
  temperature map (`C2_params_val.json`). U3c uses the raw member probabilities (C2, C1, K-RAD;
  seed 20261015) that K-ENS3 averages. U1-G-ENC-cls is `sigmoid(classify(RAD-DINO tokens))` of
  ckpt100.
- **IC-E6-5 U2 in the baseline pool.** B-best candidates are U1-K-ENS3, U2 margin (negated minimum
  margin), U3a, U3b and U3c. The U2 near-threshold count enters the model pool only.
- **IC-E6-6 U4 layout.** Teacher forcing uses the training layout of `build_sequences` (right
  padding, report tokens + the `###` stop ids), under bf16 autocast. Report statistics exclude the
  stop ids (`stop_nll` is kept separately). The finding-sentence NLL (negation-cue rule,
  `exp6_lm.NEGATION_CUES`) is exploratory and not in the model pool. NaNs (no finding sentence)
  are filled with the D-fit median.
- **IC-E6-7 U5 sampling.** K = 5, T = 0.7, top-p 0.95. Each row uses its own numpy generator
  seeded by sha256(20261015 | row_key), with an inverse-CDF draw, so a sample does not depend on
  batch composition. Generation batch is 24 (the frozen G-ENC value), with the same 160-token cap
  and stop rules.
- **IC-E6-8 U6b TTA.** Isotropic scale s ~ U[0.95, 1.05] about the centre (bicubic, border = image
  mean) and brightness × b ~ U[0.9, 1.1], seeded per study (`exp6_tta`). The images are re-encoded
  through RAD-DINO's own processor, which is bit-identical to the Exp 2b cache path (checked
  before caching).
- **IC-E6-9 U8 OOD.** Mahalanobis distance of the RAD-DINO CLS token (token 0 of the 145-token
  cache) to the Exp 2b generator-train cache (`train__generator_train_40pct`), with Ledoit-Wolf
  shrinkage.
- **IC-E6-10 H0.** `CXRayGPT/core.py::compute_hallucination_score` is imported unchanged, with
  default weights, `class_probs` = the 14 G-ENC-cls probabilities and `predicted_classes` = the
  labels with p ≥ 0.5.
- **IC-E6-11 C0r floor.** 200 D studies (seeded) are regenerated greedily inside the NONE job, so
  they run in a different batch composition. The label flips against the stored output are the
  noise floor for U5/U6.
- **IC-E6-12 GREEN reference.** GREEN on D-cal is scored against `target_original`, the same
  reference as E1 (Exp 2 scored GREEN against `report_target`).
- **IC-E6-13 Calibration estimate on D-cal.** Platt is fitted on all of D-cal (the frozen map). The
  D-cal ECE / slope used for the development gate preview are from a 2-fold patient cross-fit
  inside D-cal, because the in-sample ECE of the map's own fit set is optimistic.
- **IC-E6-14 Optimism bootstrap.** 200 patient-cluster replicates of D. Each replicate refits R
  with the selected features and C held fixed (the selection is not repeated) and reports the mean
  apparent-minus-original AUROC.
- **IC-E6-15 MDD test structure.** The test design effect is 1 + (m\*_test − 1) · ICC(E1, D-cal).
  m\* comes from the study-to-patient counts of the locked manifest's test split (metadata only, no
  outcome or model output), as in the Exp 1/2 MDD computations.
- **IC-E6-16 Label-level model.** L2 logistic regression on the standardised numeric features and
  the label one-hot. C is chosen from {0.01, 0.1, 1, 10} by 5-fold patient-grouped CV on D-fit;
  Platt calibration on D-cal. The baseline is the negated K-ENS3 margin.

- **IC-E6-17 Freeze and test plumbing (2026-12-02, before any test access).** `exp6_run.py freeze`
  writes `ANALYSIS_FREEZE.json` once from the draft plus `rexval_results.json`. It records the
  design 3.2 decision, the user approval and fresh SHA-256s, and it writes `REXVAL_RESULTS.md`
  (aggregates). The fallback branches are wired in advance:
  - E-GREEN primary: T7 scores the full test split, and T9 adds the count-AURC family on E-GREEN
    (same frozen risks, bootstrap and Holm).
  - "Label disagreement": wording only, and G6-V fails.
  T8 (D11) runs `exp6_g1_rescore.py` on test, which logs its own access. T9 reads the G1 test
  signals (`g1_descriptive(split="test")`; C4-lab test probabilities come from the Exp 3
  original-image rows) and checks the frozen-object SHA-256s before evaluating. The T9 val
  preflight tolerance is 1e-6 because `val_results.json` stores 6 decimals. All 15 checks pass,
  and the val G1 descriptive output reproduces to 5e-7. No numbers changed.

## Run log (infrastructure)

- **2026-11-19, smoke (48 rows per job, val):** all jobs passed. Rescoring at batch 16 peaked at
  12,010 MiB reserved, close to the 12,288 MiB cap, so the rescoring batch is 12 (the outputs do
  not depend on the batch; no deviation). The first generation smokes ran at 13-36 s/row because of
  host contention before a machine reboot (6-minute model loads, GPU mostly idle). A rerun on the
  quiet machine gave 2.6 s/row on 48 rows, which is not steady state (Exp 2b: 1.0 s/row at
  scale). The finding-sentence token mapping got an exact fast path (tested against prefix
  decoding on the real tokenizer).

**D-E6-3 (2026-11-19): CUDA OOM in `gen_U6a` (trivial infrastructure).** The first 2,000-row chunk
of the NONE/C0r generation hit the 12,288 MiB cap. The cause was allocator fragmentation: 8.4 GiB
allocated, 3.5 GiB reserved but unallocated. Fix, without changing decoding: every Exp 6 GPU job
now runs with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and generation jobs write 500-row
chunks so a restart loses less work. The generation batch stays at the frozen 24. If it OOMs again,
the rule is to step the batch down, logged here. Outputs do not depend on chunking (tested).

**D-E6-4 (2026-11-20): `chexbert_U6a` failed at start (trivial infrastructure, val only).** The
xraygpt env (torch 1.12.1, used by CheXbert) rejects `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
("Unrecognized CachingAllocator option"). This is the same issue as Exp 3 D-E3-1. Fix: the option is
set only for jobs not run with the xraygpt interpreter, so the xrb-llm generation and scoring jobs
keep it. CheXbert labelling is unchanged and the results are unaffected. The queue was resumed:
completed jobs (`gen_U6a`, `gen_U6b`, `gen_U5`) are skipped by their done-markers, not rerun.

**Test run (2026-12-02).** The ReXVal gate ran first (label, green, radgraph, gate; all rc 0;
one access). Then came the freeze (9755822) and T1-T9 once each, all rc 0. In total: 10 logged
accesses, as planned (T5 is logged under `feature_cache` by the TTA cache step) and 10.2 test GPU-h.
No deviation from the frozen plan.
