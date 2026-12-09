# Experiment 2b: deviations and incidents (dated; append only)

The frozen pre-registrations (`DESIGN.md` for step 1, `STEP2_DESIGN.md` for step 2) are not
edited. Changes and incidents are recorded here.

## D-2b-1 (2026-11-11): step-1 training killed by a Windows driver update; rerun from scratch

- **Type.** Incident. No protocol change.
- **What happened.** Windows Update installed NVIDIA driver 596.08 at about 2026-11-11T01:14Z.
  It killed `train_G1-C2lab` at about optimizer step 920 of 2,195.
- **Not out of memory.** Peak VRAM was 7.7 GB, and host RAM was free.
- **Action taken.**
  - The queue was restarted at 01:45:52Z (pid 2715). The status file has a `NOTE` line.
  - Under `DESIGN.md` §7, the queue moved the unfinished run directory aside
    (`G1-C2lab_seed20261015.incomplete-2026-11-11T014552Z`).
  - The job reran from scratch on the new driver with identical code, seed, data order and
    settings.
- **Effect.**
  - About 2.4 GPU-h of training was lost, plus about 0.5 h of idle GPU.
  - The comparator, G1 seed 20261015 (Exp 2), was trained on the old driver. A driver change
    can alter kernels and so floating-point results, but not the recipe. The difference is
    folded into the step-1 arm comparison, which is single-seed in any case.
- **Mitigation.** Step 2's generator trainer writes a resume state every 100 optimizer steps
  and continues from it after a kill (`STEP2_DESIGN.md` §5.6).
- **Recommendation to the user.** Pause or defer Windows Update driver installs while GPU
  queues run.

## D-2b-3 (2026-11-12): G-ENC generation batch 40 -> 24 after CUDA OOM

- **What happened.** `gen_G-ENC_seed20261015_valsel_ckpt50` stopped at 2026-11-12T05:38:55Z
  with `torch.OutOfMemoryError` under the 12,288 MiB generation cap. The smoke run had chosen
  batch 40 with a peak of 12,122 MiB (166 MiB margin) on 100 studies; the full val-selection
  subset needed more. No val metric existed or was read.
- **Action taken.** `runs/step2/smoke/G-ENC_settings.json` set to `gen_batch` 24, the last
  option of the frozen `GEN_BATCHES = (40, 32, 24)`; the smoke value and the reason are kept
  in the file (`gen_batch_smoke`, `gen_batch_override`; original copy `*.orig-bs40`). The
  queue was restarted; finished jobs are skipped. G-FUSE keeps batch 40 (smoke peak
  9,902 MiB).
- **Effect.** Memory setting only. Decoding (greedy, P3/P8, max tokens) is unchanged; batch
  composition can change bf16 padding numerics slightly. G-ENC generation is slower
  (about 1.5x wall time).

## D-2b-4 (2026-11-12): G-FUSE generation batch 40 -> 32 before the extend stage
- What happened. gen_G-FUSE_seed20261015_valsel_ckpt100 finished but peaked at 12,262 MiB (torch) under the 12,288 MiB generation cap, a 26 MiB margin. The extend stage generates on larger sets, where the same batch would likely hit the D-2b-3 OOM.
- Action taken. Before any G-FUSE extend job started, runs/step2/smoke/G-FUSE_settings.json set to gen_batch 32, the next option of the frozen GEN_BATCHES = (40, 32, 24); smoke value and reason kept (gen_batch_smoke, gen_batch_override; original copy *.orig-bs40). Queue not restarted; settings are read per job. Val-selection generations (batch 40) and the checkpoint selection are unchanged.
- Effect. Memory setting only. Decoding unchanged; batch composition can change bf16 padding numerics slightly.

## D-2b-2 (decided 2026-11-11, logged 2026-11-12): one seed only; no confirmation seeds before the test
- **Type.** Protocol change (user decision).
- **What changes.** `STEP2_DESIGN.md` §6 prespecified a 3-seed confirmation (seeds 20261016, 20261017 of the forward arm and of L\*) before an arm could become the test candidate. The user decided on 2026-11-11 that Exp 2b uses a single seed (20261015), with the 45 GPU-h ceiling kept. The screen's forward arm (or G1-C2lab if none) goes to the single test run under `TEST_PROTOCOL.md`.
- **Effect.** Test claims concern one trained model per arm. Seed variance (SD ≈ 0.04 on the val subset) is not covered by the bootstrap and is stated as a limitation.
- **Decided before** any step-2 val result was read (recorded as U2 in `TEST_PROTOCOL_DRAFT.md`, commit 24f10bb). Logged here at freeze time, as the draft prescribes.

## D-2b-5 (2026-11-12): test-worker module-loading fix after the val preflight stopped
- **What happened.** The val preflight (`run --stages preflight`, no test access) stopped at `pf_krad_seed20261015` with `AttributeError: 'NoneType' object has no attribute '__dict__'`. `scripts/exp2b_test_workers.py::load_script` executed `exp2b_classifier_arm.py` without registering it in `sys.modules`; Python 3.10 dataclasses need the module there. The CPU tests did not cover this path under the `xrb-llm` interpreter.
- **Action taken.** One line added to `load_script` (`sys.modules[spec.name] = mod` before `exec_module`). No logic, setting, threshold or checkpoint changed. CPU tests pass (29 passed, 3 skipped). The preflight is rerun from the start on val; the run gate requires a passed preflight with the current code fingerprint, so the fix is covered by the rerun.
- **Effect.** None on any result. `TEST_FREEZE.json` (branch, checkpoints, hashes, planned accesses) is unchanged. The access log holds no `experiment2b` row.

## D-2b-6 (2026-11-12): test run stopped on a missing run-record folder; resumed with access 2 rerun
- **What happened.** `test_cache_raddino` (test access 2/11) built and finalized the RAD-DINO test cache (2,986 rows, `complete: true`, checksums written, 18:01:50Z), then failed writing its run record: `FileNotFoundError` for `runs/test/caches/raddino_test.json.tmp`, because `runs/test/caches/` did not exist (`write_record` does not create parents; the val preflight wrote into an existing folder). The executor stopped with no retry, as designed.
- **Action taken.** No code change. Created the missing output folders for all remaining jobs (`runs/test/{caches,generations,classifier,eval,scoring/chexbert,scoring/radgraph}`). Resumed with user approval: `run --resume-approved D-2b-6 --rerun-access 2`. The cache writer finds every row done, so no test image is re-encoded; it writes the record only. The guard logs one extra access-2 row, accounted as an approved rerun.
- **Effect.** None on any result. No test metric existed or was read. Frozen settings, checkpoints and planned accesses unchanged.
- **Addendum (19:05Z).** The `--rerun-access 2` resume logged a second access-2 row (`f3c90284…`) from the guard, then the cache writer refused because the cache was already complete (no image read). The run record was then written from the finalized cache `meta.json` (same fields the worker writes, original access id `879a2983…`; no test image read, no guard call), and the run resumed without `--rerun-access`. The access log therefore holds access 2 twice; G-ACCESS-2B will report it as "logged more than once: [2]". Both rows are explained here; only the first produced data.

## D-2b-7 (2026-12-04): seeds 20261016 and 20261017 added for G-ENC and L* (amends D-2b-2)

- **What changes.** D-2b-2 kept Exp 2b at one seed. On 2026-12-04 the user decided to add seeds 20261016 and
  20261017 of G-ENC and L* with the identical recipe, as a post-test sensitivity analysis.
- **What does not change.** Seed-20261015 results, checkpoints, freeze and reported numbers stay as they are
  and remain the pre-registered primary results.
- **Plan.** `AMENDMENT_SEEDS_2026-12-04.md`, committed before any GPU job of the amendment.

## D-2b-8 (2026-12-05): seed-queue log names fixed after a 1-minute false start

- The first seed-20261016 queue start wrote its status lines and fold-1 job log under the seed-20261015
  names (`step1_queue.status`, `step1_fold1.log`, `gpu_monitor_step1_fold1.log`). It was stopped after about
  one minute of fold-1 training. The three status lines were removed from the seed-20261015 status file; the
  seed-20261015 fold-1 job log and GPU monitor log (git-ignored) were overwritten. The partial fold-1 run
  directory was moved aside as `.incomplete-`.
- Fix: the step-1/step-2 runner names carry the seed suffix (`step1_seed{s}`, `step2_seed{s}`). No recipe change.

## D-2b-9 (2026-12-06): seed queue paused and resumed; test, external and audit runners for steps 6-8

- **Pause.** At the user's request the seed queue was stopped on 2026-12-05 at 17:25Z, after
  `gen_G-ENC_seed20261016_valsel_ckpt50` finished and recorded `finished_utc`. It resumed on 2026-12-06 at 20:04Z.
  The runner skipped every finished job. No job was cut off and nothing was repeated.
- **Runners (code only, written before any test access of the amendment).**
  - Step 6: `scripts/exp2b_seeds_test.py`. It writes per-seed freezes
    (`seeds/TEST_FREEZE_SEED{s}.json`, from the A13 selections) and commits them before any access. It runs the
    unchanged Exp 2b test workers: C2-lab labels from C2 seed s, then the G-ENC and L* generations. Next come CheXbert
    and RadGraph, then one 3-seed analysis. The seed-20261015 values must reproduce `test_results.json`.
  - Step 7: `scripts/exp7_seeds_external.sh` and `exp7_seeds_eval.py`. These run the same Exp 7 workers, caches
    and realised files. The G1_s labels are C4-lab seed s, and the G-ENC_s labels are the existing C2 seed-s output.
    The seed-20261015 values must reproduce the frozen Exp 7 results.
  - Step 8: `XRB_ARME_SEED` in `xraybench/exp3_arm_e.py` and `scripts/run_experiment3_arm_e.py`. It runs the
    unchanged arm-E recipe with seed-s labels, draws and checkpoints, and seed-s C0 outputs from step 6. The
    arm-E caches and classifier outputs are shared; they already cover all three seeds.
  - Chain: `scripts/exp2b_seeds_chain.sh`.
- **Access accounting.** Kept apart from the frozen gates:
  - MIMIC worker rows log as `experiment2b_seeds` (env `XRB_TEST_EXPERIMENT` in `exp2b_test_workers.py`), so
    G-ACCESS-2B stays verifiable.
  - Exp 7 external rows go to `experiments/experiment7/external_access_log_seeds.csv` (env `XRB_EXT_ACCESS_LOG`
    in `exp7_worker.py`).
  - Arm-E rows use the model ids `armE-seed{s}:*` and the reason prefix `Exp3 arm E seed {s} planned access`.
    The seed-20261015 arm-E count stays 11. All arm-E rows still log as `experiment3`, as they do for seed
    20261015, so the raw `experiment3` row count rises by 6 (3 per seed).
  - Planned new MIMIC test accesses: 3 per seed (labels, G-ENC, L*), 1 for the MIMIC analysis and 3 per seed for
    arm E. All are added to the paper's access total.
  - With every variable unset, the frozen pipelines behave exactly as before. This was checked for the default
    arm-E paths and the plan of 11 accesses.

## D-2b-10 (2026-12-07): seed queue stopped at `extend_G3-C2lab_blocked`; lstar stage re-planned

The seed-20261016 queue stopped at 2026-12-07T02:52Z with reason `extend_G3-C2lab_blocked`, right after
`select_G3-C2lab` succeeded (selection file written, finished). Cause: `stage_lstar` builds its job list before
the stage runs, when `selection_G3-C2lab_seed20261016.json` does not exist yet, so the follow-on job is a
placeholder marked blocked. No job failed and nothing was lost. Fix (infrastructure only): `scripts/exp2b_seeds_queue.sh`
re-runs `--stages lstar` once when, and only when, the stop reason is exactly `extend_G3-C2lab_blocked`; finished
jobs are skipped. The remaining L* jobs (official-validate remainder generation, CheXbert labels, RadGraph) are the
planned ones; no selection, setting or test access changes. The queue and the step 6-8 chain were restarted.

## D-2b-11 (2026-12-08): seed MIMIC test stopped at CheXbert scoring; allocator option set per environment

The step 6-8 chain stopped at 2026-12-07T23:34Z at `chexbert_G-ENC` of the seed-20261016 MIMIC test run. Cause:
`scripts/exp2b_seeds_test.py` set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for every step, and the CheXbert
labeler runs in the `xraygpt` environment (torch 1.12), which rejects that option at import (known issue P12,
already handled in `scripts/run_experiment3_arm_e.py`). Nothing was scored. Fix (infrastructure only): the option is
now set only for steps outside the `xraygpt` environment. Planned accesses 1/3 (labels) and 2/3 (G-ENC generation) of
seed 20261016 had completed and are not repeated (their outputs exist and the runner skips finished steps); the
CheXbert step reads generated reports and the existing reference cache and is not a test access. The chain was
restarted without the training-queue wait (training finished 2026-12-07T22:26Z).

## D-2b-12 (2026-12-08): C2-lab labels of seeds 20261016/17 for Exp 7 external and Exp 3 arm E derived from stored C2 probabilities

The chain stopped at 2026-12-08T02:55Z in step 7 (seed 20261016, IU X-ray) when building the G-ENC_s condition
manifest: `scripts/exp7_seeds_external.sh` pointed at Exp 7's `C2_seed20261016.csv`, which holds probabilities only.
Exp 7 and Exp 3 arm E ran C2 for all three seeds but wrote the C2-lab binarisation (`pred_*`) only for seed
20261015, the seed whose G-ENC they evaluated. Step 8 (arm E) had the same gap for its end-to-end labels.

Fix: `scripts/exp7_c2lab_seed.py` applies `binarize_with_params` with C2 seed s's frozen `params_val.json` (the same
parameter files the MIMIC seed test labels and the arm-E seed override already use: seed 20261016 `eab54a1a...`,
seed 20261017 `7d3e9b94...`) to the stored C2 seed s probabilities and writes a copy with `pred_*` added. Before
writing it checks that the same function reproduces the stored seed-20261015 `pred_*` exactly from the stored
seed-20261015 probabilities; this held on IU, VinDr-CXR test and arm-E val and test. It reads model outputs only (no
images, no labels) and is not a test or external access; no shared Exp 7 or arm-E file is changed (outputs go to the
seed run directories). `scripts/exp7_seeds_external.sh` now uses `C2-lab_seed$S.csv` for G-ENC_s conditions;
`scripts/run_experiment3_arm_e.py` seed mode adds a CPU `c2lab` stage (val and test) and reads the end-to-end labels
from it. Default (seed 20261015) arm-E behaviour is unchanged (dry run: every job skips as complete). External access
1/3 of seed 20261016 on IU (C4-lab seed 20261016) had completed and is not repeated.

## D-2b-13 (2026-12-09): user-requested pause during arm E seed 20261017; access 2/3 repeated once

At 2026-12-08T22:44Z the user needed the GPU for an unrelated job. The seed-20261017 arm-E L* test generation had
started at 22:42:11Z and had logged planned access 2/3 (`Exp3 arm E seed 20261017 planned access 2/3: generation L*`,
22:42:19Z). It was killed after about 2.5 minutes, before writing any output; the chain and the arm-E runner were
stopped with it. Holding the job frozen was not an option because a stopped process keeps its GPU memory.

Resume (user-approved, 2026-12-09): `run_experiment3_arm_e.py` gains `--rerun-access` (passed to the existing
Runner option), and the seed-20261017 arm-E test run restarts with `--resume-approved D-2b-13 --rerun-access 2`.
Access 2/3 is therefore logged twice; the second row is the same planned access (same frozen L* seed-20261017
checkpoint, conditions manifest and decoding) and the killed attempt produced no output, so nothing was seen or
selected from it. Finished jobs (G-ENC generation, access 1/3) are skipped. The 3-seed analyses then run as planned.

## D-2b-14 (2026-12-09): Exp 7 3-seed analysis reproduction check too strict; IU evaluation access repeated once

`scripts/exp7_seeds_eval.py` stopped at 2026-12-09T05:10Z with "iu G-ENC seed 20261015 does not reproduce the frozen
Exp 7 value". The check compared the recomputed seed-20261015 micro-F1 with `results/external_iu.json` to 1e-9, but
that file stores values rounded to 6 decimals. The computation is the same code as the frozen `exp7_eval.py external`
(`label_f1_fn`, `gen_codes`, the same reference rows). Fix: tolerance 5e-7 (half a unit in the sixth decimal). The
failed run had logged its IU evaluation access (`external_access_log_seeds.csv`, 2026-12-09T05:10:43Z) and wrote no
output; with user approval the analysis was rerun, so the IU evaluation access appears twice (same fixed generation
and reference files, nothing selected) and VinDr-CXR's once.

## D-2b-15 (2026-12-09): amendment step 5 (validation confirmation rule) run after steps 6-8

The step 6-8 chain (`scripts/exp2b_seeds_chain.sh`) omitted step 5 of `AMENDMENT_SEEDS_2026-12-04.md`, the
pre-specified confirmation rule on validation (`STEP2_DESIGN.md`, Confirmation), which the amendment lists as
"reported, not a gate". It was run on 2026-12-09 with `scripts/exp2b_seeds_confirm.py` (val selection subset, 2,500
studies; each seed at its A13 checkpoint; patient bootstrap B = 2000, seed 20261015, shared draws). Validation data
only; no test access. Result (`experiments/experiment2b/seeds/val_confirmation.json`): Δ(G-ENC − L*) micro-F1-14
+0.084 / +0.047 / +0.051 for seeds 20261015/16/17, 3-seed mean +0.061 [0.051, 0.070]; all three criteria hold,
CONFIRMED. Running it after the test steps changes nothing: it gates nothing and uses no test data, and its inputs
(the A13 selections and val-subset labels) were fixed before step 6.
