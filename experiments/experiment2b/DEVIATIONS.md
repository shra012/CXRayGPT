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
