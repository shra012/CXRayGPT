# Experiment 2 Phase 4: generator training queue

`scripts/run_phase4_queue.sh` trains the 14 remaining generator runs. They run one at a time,
on the only GPU job. G1 seed 20261015 is already done (`PHASE4_G1_SEED1.md`), and the queue
does not include it.

## Order and commands

The primary pairs (G1, G0b) finish every seed before any ablation starts (DESIGN §10, gate
G-G1).

| # | Variant | Seeds | Trainable (DESIGN §2) | Loss | Prompt | `--labels-dir` | Est. GPU-h each |
|---|---|---|---|---|---|---|---:|
| 1–2 | G1 | 20261016, 20261017 | LoRA + proj + head | 2·BCE + LM | label_injected | `runs/c4lab_labels_seed<S>` | 5.42 |
| 3–5 | G0b | 20261015/16/17 | proj | LM | label_free | none | 4.88 |
| 6–8 | G2 | 20261015/16/17 | LoRA + proj + head | 2·BCE + LM | label_free | none | 5.42 |
| 9–11 | G4 | 20261015/16/17 | proj + head | 2·BCE + LM | label_injected | `runs/c4lab_labels_seed<S>` | 4.88 |
| 12–14 | G3 | 20261015/16/17 | LoRA (no image path) | LM | label_only | `runs/c4lab_labels_seed<S>` | 4.07 |

Every run uses the G1 seed 20261015 settings (P3, P6, P7):

```
HF_HUB_OFFLINE=1 /home/shravan/anaconda3/envs/xrb-llm/bin/python scripts/train_generator.py \
    --variant <V> --seed <S> [--labels-dir experiments/experiment2/runs/c4lab_labels_seed<S>] \
    --micro-batch 8 --effective-batch 16 --precision bf16 --run-id <V>_seed<S>_<UTC stamp>
```

That means micro-batch 8 × accumulation 2, 4-bit NF4 Vicuna_Radiology, bf16 compute,
non-quantised weights in fp32, and checkpoints at 50% and 100%. `train_generator.py` checks
the trainable modules against `TRAINABLE_MATRIX`. Run `scripts/run_phase4_queue.sh --dry-run`
to print the exact commands and the skip decisions.

**Expected total: ≈ 68.6 GPU-h, about 2.9 days.** That is 5.42 h (the measured G1 seed 1
time) × 12.65 relative units. The G0b, G4 and G3 multipliers (0.9, 0.9, 0.75) are still
estimates.

## Checks per run

- **Labels (G1, G4, G3), before each run.**
  - The SHA-256 of `label_manifest.json` must equal the gate G-LAB hash for that seed in
    `phase3_summary.json`.
  - `verify_label_manifest` must pass (every listed file is recomputed), and the
    manifest's seed must be the run's seed.
  - `train_generator.py` repeats the manifest check and the A14 leakage guard.
- **GPU idle before each run.** Less than 1,024 MiB may be in use. The queue waits up to
  30 min, then stops.
- **nvidia-smi logging every 10 s** to `logs/gpu_monitor_phase4_<v>_seed<S>.log`: memory,
  utilisation, temperature, SM and memory clocks, power and throttle reasons.
- **Stop rules.** The queue writes a `STOPPED reason=…` line and exits if:
  - a run exits non-zero (`train_generator.py` returns 2 on a non-finite loss);
  - `ckpt100.pt` is missing after exit 0;
  - the peak VRAM is above 14,848 MiB. The peak is the higher of the nvidia-smi log maximum
    and the torch reserved peak in `run_record.json` (P6(8));
  - a label check fails;
  - the GPU is busy;
  - the queue receives a signal.

## Status and logs (git-ignored)

- `logs/phase4_queue.status` gets one line per event: `QUEUE_START`, `LABELS_OK`, `START`,
  `EXIT code=…`, `FINISH peak_smi_mib=… peak_torch_mib=…`, `SKIP`, `MOVED`, `WARN`,
  `STOPPED reason=…` and `QUEUE_DONE`. All stamps are UTC.
- `logs/phase4_queue.log` is the queue's stdout and stderr.
- `logs/phase4_<v>_seed<S>.log` is the per-run training stdout. It holds losses and rates
  only, never report text.
- Run directories are `runs/<V>_seed<S>_<stamp>/`.

```bash
cat experiments/experiment2/logs/phase4_queue.status
tail -n 3 experiments/experiment2/logs/phase4_<v>_seed<S>.log     # latest step line
tail -n 1 experiments/experiment2/logs/gpu_monitor_phase4_<v>_seed<S>.log
pgrep -af run_phase4_queue.sh; pgrep -af train_generator.py
```

## Launch and restart

```bash
cd /home/shravan/Workspace/XRayGpt
setsid nohup scripts/run_phase4_queue.sh > experiments/experiment2/logs/phase4_queue.log 2>&1 < /dev/null &
```

- **Restarting** is safe with the same command:
  - a run whose directory contains `ckpt100.pt` is skipped;
  - an incomplete directory is moved to `<dir>.incomplete-<stamp>`, and the run starts again
    from scratch, because resume is not supported;
  - old per-run logs are kept as `*.prev-<stamp>`.
- `flock` on `logs/phase4_queue.lock` stops two queues from running at once.
- **To stop the queue:** `pkill -TERM -f run_phase4_queue.sh`. It kills the current training
  run and writes `STOPPED reason=signal_TERM`. The interrupted run is restarted from scratch
  on the next launch.
