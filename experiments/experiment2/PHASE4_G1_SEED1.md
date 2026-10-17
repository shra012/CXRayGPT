# Experiment 2 Phase 4: G1 seed 20261015 (first generator run) and gate G-G1

Status: **G1 seed 20261015 trained, 1 epoch complete, 2026-10-17.** Gate G-G1 projects
**about 162 GPU-h after R1–R3**, which is over the 150 GPU-h ceiling. Under DESIGN §10 that
means **stop and ask the user**. No other generator run was started. No val report was
generated, because the decoding loop is being changed in parallel.

Scope:
- Train only. The only val output is the classifier-head prediction the script writes
  automatically at each checkpoint for the §8 G1-cls selection.
- No test data was read, `experiments/test_access_log.csv` does not exist, and no test
  feature cache exists.
- Everything here is an aggregate. No report text was printed or read.
- Run directory: `runs/G1_seed20261015_20261017T091343Z/` (git-ignored).
- Logs (git-ignored):
  - `logs/phase4_g1_seed20261015.log`, the stdout;
  - `logs/gpu_monitor_phase4_g1_seed20261015.log`, nvidia-smi every 10 s.

## 1. Pre-flight checks (before launch)

| Check | Result |
|---|---|
| G-LAB labels, seed 20261015 (`runs/c4lab_labels_seed20261015/`) | `label_manifest.json` SHA-256 `9b78f845…7e44`, as recorded in `phase3_summary.json`. All 8 listed files (`crossfit_train_labels.csv` `61edb5e4…df42`, `val_labels.csv`, `params_fold1..5`, `params_full`) match on recompute, and `verify_label_manifest` passes ✔ |
| Leakage guard (A14) | `check_training_labels` passes: 35,106 OOF rows, each from the fold model that excluded that study's patient ✔ |
| Subsets | `subsets/checksums.sha256` matches for all 4 subset files and all 3 input files (locked manifest `ed6a787c…`, train-subset manifest `e3e35c06…`, `FREEZE.md`). Generator set: 35,106 studies / 11,235 patients, all locked-train ✔ |
| Feature caches (`exp2vis_ed6a787cd3bd_blip2_eval_224_fp16`) | train Q-Former cache: 87,765 rows. val: 11,218 rows. Every file's SHA-256 was recomputed against `meta.json` ✔ |
| GPU | idle before launch (394 MiB, 0%). This was the only GPU process for the whole run |

## 2. Run settings (P3, P6, P7)

`HF_HUB_OFFLINE=1 xrb-llm/bin/python scripts/train_generator.py --variant G1 --seed 20261015
--labels-dir experiments/experiment2/runs/c4lab_labels_seed20261015 --micro-batch 8
--effective-batch 16 --precision bf16`

- Micro-batch 8 × accumulation 2, so the effective batch is 16.
- 1 epoch: 35,106 samples in 2,195 optimizer steps, with 65 warm-up steps.
- AdamW: lr 1e-4, wd 0.01, cosine to 0, clip 1.0.
- bf16 autocast and gradient checkpointing.
- Vicuna_Radiology in 4-bit NF4 with double quantisation. Non-quantised weights stay in
  fp32.
- LoRA r16/α32/0.05 on 7 module types. Trainable: LoRA + proj + head, 43,192,334
  parameters.
- Loss: 2·BCE + LM.
- Prompt: `label_injected` (SHA-256 `4f973a33…a637`), with cross-fitted C4-lab labels.
- Code commit: `bd57654`. The record has `dirty = true` only because of
  `experiments/PROGRESS.md`, which is not code. Every training-module SHA-256 is in
  `run_record.json`.
  - The other agent's commits during the run (`b077d6f`, `434bcb2`) touched only
    generation files (`fast_greedy.py`, `generate_reports.py`, a check script, tests) and
    `PROGRESS.md`. No training module changed.
  - Cosmetic: `run_records.git_info` drops the first character of the first dirty path. It
    is recorded as `xperiments/PROGRESS.md`.
- **Resume: not supported.** `train_generator.py` refuses an existing run directory. Its
  checkpoints hold only trainable weights at 50% and 100%, with no optimizer, scheduler or
  RNG state, so an interrupted run can only be restarted from scratch. To survive the agent
  session ending, the run was launched detached (`setsid nohup`). No interruption happened.

## 3. Results (aggregates)

| Item | Value |
|---|---|
| Wall time (process launch to exit) | **5.42 h** (19,522 s). Training loop 5.41 h (19,490 s of step time). Startup about 25 s; the two checkpoints with full-val classifier predictions about 6 s |
| GPU-h | **5.42** |
| Sustained trained-token rate *r* | **300.1 tok/s** (non-padding BOS + prompt + 32 image + target tokens). Last 100 steps 301. Flat at 290–313 per 10-step window from step 30 on |
| Target tokens/s; samples/s; tokens per sample | 149.8; 1.801; 166.6 (smoke run 160.8: the injected OOF labels, mean 3.2 per study, lengthen the prompt) |
| Loss (2·BCE + LM), decile means | 2.268 → 1.928 → 1.844 → 1.799 → 1.756 → 1.744 → 1.718 → 1.704 → 1.672 → 1.685. All 2,195 steps finite; slope −0.224 per 1k steps |
| LM / BCE decile means, first → last | LM 1.588 → 1.104; BCE 0.340 → 0.291 |
| Grad norm (before clipping) | max 14.2, during warm-up |
| Peak VRAM | **12,209 MiB nvidia-smi** (torch: 11,570 MiB reserved, 7,293 MiB allocated). Limit 14,848 ✔ (2,639 MiB headroom) |
| Failures / OOM / retries | none (1 attempt) |

**Checkpoints written** (§8 selection points):

| Tag | Step | SHA-256 | Full-val G1-cls macro-AUROC-9 (automatic, for §8 G1-cls selection) |
|---|---:|---|---:|
| `ckpt50.pt` | 1,098 | `e3a81f51a6554641fbeb56a9d011920599e9ed4e6e89893a0c6ab606ee68f33a` | 0.7441 |
| `ckpt100.pt` | 2,195 | `571c20a1860d1733fe3e65eba4c5a7aad91590e933b86a549368a7f35f2d1865` | 0.7502 |

- Each checkpoint is 173 MB, and its val classifier predictions (`val_cls_predictions_ckpt{50,100}.csv`)
  are hashed in `run_record.json`.
- The two val numbers are classifier aggregates only. They are not a report metric. The
  report-endpoint checkpoint is chosen later, by val-subset CheXbert micro-F1-14 (§8,
  Phase 5).
- For reference, Phase 3 measured C4 at 0.7750 and C1 at 0.8361 on the same val set.

## 4. Thermals and throttling (1,953 samples every 10 s; 1,947 busy)

| Metric | Value |
|---|---|
| GPU utilisation (busy) | mean 99% |
| Temperature | median 85 °C, max 86 °C |
| SM clock | median 1,305 MHz (smoke-run training: 1,275) |
| Power | mean 105 W against the 140 W cap |
| Throttle reasons, share of busy samples | SW thermal slowdown 98.8%, SW power cap 1.2%, HW slowdown 0%, HW thermal 0%, HW power brake 0% |

- The run was power-capped for its first few minutes and thermally throttled from then on.
  *r* is therefore the sustained, throttled rate.
- HW slowdown never fired, and the 50% stop rule was never approached.

## 5. Gate G-G1: re-projection

**Baseline.** The baseline is the `PHASE3_SUMMARY.md` projection, about 163 GPU-h after R1–R3
(162.6 exactly):

| Component | GPU-h |
|---|---:|
| Spent | 9.46 |
| Generator training, 15 runs | 74.4 |
| Val + test generation after R1–R3 | 59.2 |
| CheXbert / RadGraph scoring | 7.8 |
| GREEN | 11.7 |

The 74.4 h assumed 5.45 GPU-h per 1.0× run: 35,106 × 160.8 tok / 287 tok/s, over a
relative-cost sum of 13.65. That sum is G1 3 × 1.0 + G0b 3 × 0.9 + G2 3 × 1.0 + G4 3 × 0.9
+ G3 3 × 0.75.

**Measurement.** One 1.0× run (G1) costs **5.42 GPU-h** in wall time, 0.5% below the estimate.
- *r* is 4.6% higher than assumed (300 against 287 tok/s).
- Each sample is 3.6% longer (166.6 against 160.8 tokens).
- The two effects almost cancel.

| Item | GPU-h | Basis |
|---|---:|---|
| Spent before Phase 4 | 9.46 | `PHASE3_SUMMARY.md` |
| G1 seed 20261015 (spent) | 5.42 | measured |
| **Spent so far** | **14.88** | |
| Remaining 14 generator runs | 68.60 | 5.42 h × 12.65 relative units. G0b/G4/G3 multipliers are still estimates |
| Val + test generation, after R1–R3 | 59.2 | unchanged (P7, 1.06 s/study, batch 40). 83.8 without R1–R3 |
| Scoring (Phases 6–7) + GREEN | 7.8 + 11.7 | planning values, unmeasured |
| **Projected total** | **≈ 162.2** (≈ 186.8 without R1–R3) | 0.4 h below the Phase 3 baseline |

**G-G1 decision: projection > 150 GPU-h after R1–R3, so STOP AND ASK THE USER** (DESIGN
§10: "continue only if the projection stays ≤ 150 h (else R1–R3, then ask)").
- The overrun is about 12.2 h. Generator training has no slack left: it matches its
  estimate.
- To fit inside 150 h with nothing else changed, val + test generation must fall from 59.2
  to ≤ 47.0 GPU-h. That is ≥ 21% faster per study (≤ 0.84 s/study, against 1.06), which is
  the target for the pruned decoding loop now being built (`xraybench/fast_greedy.py`). A
  pruning speed-up must also pass its equivalence check before use.
- The other levers are user decisions, as in Phase 3: fewer ablation seeds, the G5 grid, or
  accepting more than 150 h.
- Remaining work is about 147 GPU-h, about 6.1 days of continuous single-GPU time.

No val generation, no G1 seed 20261016/20261017 run and no G0b run has started.
