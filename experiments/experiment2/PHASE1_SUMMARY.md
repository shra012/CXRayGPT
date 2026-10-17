# Experiment 2 Phase 1 (CNN baselines): summary

Status: **STOPPED at gate G-A6, 2026-10-16.** The prespecified A6 train-subset escalation
check (protocol A6, amendment A16, `DESIGN.md` §7) **triggered**. Per DESIGN §7 and §10,
the remaining Phase 1 runs were **not started**: C1 seeds 20261016/17, C1-40, C2 and
C1-512. Escalation needs a **user decision**, because the remainder download (about 109 k
train images) requires PhysioNet AWS access.

Scope and rules:
- VAL only. No test data was read, no test inference was run, and the dataset and harness
  test guards stayed on. `experiments/test_access_log.csv` does not exist.
- Everything here is an aggregate. Raw numbers are in `phase1_summary.json` and
  `a6_check.json`.
- Metrics come from the `xraybench` harness (`scripts/evaluate_predictions.py evaluate
  --split val`) on full val (11,218 studies / 3,596 patients).
- CIs are 95%, from the patient cluster bootstrap (B = 2000, seed 20261015).
- Temperature calibration was fit on full val (P1). AUROC does not depend on it.

## 1. A6 check (G-A6)

The A6 runs used the C1 settings (P2): DenseNet-121 with ImageNet init, 224 px, fp16,
batch 64, AdamW lr 1e-4 / wd 1e-5, 5% warm-up then cosine, at most 10 epochs, patience 3
on full-val macro-AUROC-9, seed 20261015.

| Run | Train set | Studies / patients | Epochs run | Best epoch | Val macro-AUROC-9 | Val macro-AUROC-14 |
|---|---|---:|---:|---:|---|---|
| (a) | `a6_train_prefix50.csv` (SHA-256 `ee1dd546…f09f`, verified) | 43,882 / 14,003 | 8 | 4 | 0.8287 [0.8225, 0.8345] | 0.7954 [0.7878, 0.8027] |
| (b) = C1 seed 20261015 | full locked train | 87,765 / 27,380 | 7 | 3 | 0.8359 [0.8298, 0.8415] | 0.8108 [0.8028, 0.8178] |

Trigger, point estimates as prespecified (Δ = (b) − (a)):

| Quantity | Δ | Threshold | Over? |
|---|---:|---:|---|
| macro-AUROC-9 | **+0.0072** | > 0.005 | **yes** |
| Atelectasis | +0.0046 | > 0.01 | no |
| Cardiomegaly | +0.0083 | > 0.01 | no |
| Consolidation | −0.0015 | > 0.01 | no |
| Edema | +0.0009 | > 0.01 | no |
| Lung Opacity | **+0.0114** | > 0.01 | **yes** |
| No Finding | +0.0048 | > 0.01 | no |
| Pleural Effusion | +0.0034 | > 0.01 | no |
| Pneumonia | **+0.0194** | > 0.01 | **yes** |
| Support Devices | **+0.0137** | > 0.01 | **yes** |

**Result: TRIGGERED**, on the macro criterion and on 3 of the 9 labels. The 14-label
macro Δ is +0.0154 (informational).

Informational, not part of the rule: the paired val bootstrap (`xraybench compare`)
gives Δ macro-AUROC-9 = +0.0072, 95% CI [+0.0051, +0.0093], p = 0.0005. The lower CI
bound is above the 0.005 threshold. Per-label paired CIs exclude 0 for Lung Opacity
[+0.0055, +0.0171], Pneumonia [+0.0083, +0.0308] and Support Devices [+0.0104, +0.0171].
Each arm is a single seed, as A6 prescribes, so seed-to-seed variation is not part of
these CIs.

**What DESIGN §7 prescribes next (needs the user):**
1. Download the train remainder (`train_remainder_paths.txt`, about 109 k images). This
   needs PhysioNet AWS access.
2. Rebuild the cohort with full train under identical rules, logged as an amendment before
   any test access. The val and test study sets and labels must be reproduced exactly;
   otherwise stop.
3. Retrain all CNN rows (C1, C1-512, C2) and C4-lab on the new full train.
4. Unchanged: C1-40, C3, C4, C5, the generators and G-cls stay on the fixed 40% set (A12,
   A16). The generator set and folds are fixed by study ID.

DESIGN §10 marks "A6 escalation combined with central or worse throughput" as not
affordable inside 150 GPU-h without a user decision. See §3 for the measured throughput.

## 2. Completed runs

| Run | Wall time | GPU-h | Sustained train img/s (benchmark e2e) | Min/epoch incl. val (plan) | Peak VRAM, torch reserved / nvidia-smi used | Max GPU temp | Data wait |
|---|---:|---:|---|---:|---|---:|---:|
| (a) A6 prefix 50% | 25.8 min | 0.43 | 261 (333; −22%) | 3.2 (2.5) | 5,260 / 5,596 MiB | 87 °C | 0.9% |
| (b) C1 seed 20261015 | 47.4 min | 0.79 | 232 (333; −30%) | 6.7 (4.8) | 5,260 / 5,642 MiB | 87 °C | 0.6% |

Gate **G-CNN, completed runs only:** pass.
- Both runs have a run record, a best-epoch checkpoint and full-val predictions in harness
  format, under `runs/<run_id>/` (git-ignored).
- Both prediction files load with `load_classification_predictions`, 11,218 / 11,218 val
  studies.
- The harness reproduces the trainer's best-epoch macro-AUROC-9 exactly. This is an
  independent check of the label order.
- The seed-pooled C1 file (`predictions/C1_val_seeds1.csv`, model_id `C1`, 1 seed so far)
  also loads.

Seed-averaged statistics per variant (mean, between-seed SD) are **not available**. Only
C1 seed 20261015 exists, and C1-40, C2 and C1-512 were not run.

## 3. Throughput and throttling

- The GPU sat at its thermal limit (84–87 °C) for most of both runs. nvidia-smi was sampled
  every 10 s; `logs/gpu_monitor_phase1_*.log` holds the samples. Among samples at ≥ 50%
  utilisation:
  - SW thermal slowdown was flagged in 68% (run a) and 93% (run b) of them;
  - HW slowdown / HW thermal slowdown in 2–3%;
  - the median SM clock was about 1,435 MHz (min 1,080 MHz in run a, 427 MHz in run b);
  - mean power was 91–99 W.
- Sustained training throughput was 22–30% below the BENCHMARK.md end-to-end figure
  (333 img/s). That is below the 50% "throttles badly" limit.
- Per-epoch rate fell from 320 to about 250 img/s in run (a). Run (b) stayed at 216–250
  img/s.
- The loader is not the bottleneck (data wait < 1%).
- Mean GPU utilisation while busy was only 60–64%. The main process ran at about 96% CPU,
  so the per-step host overhead plus thermal clocks are the likely limit.
- A concurrent agent was building a conda env on the same machine during the runs (load
  average about 6, about 5 GB swap in use). It may account for part of the gap.

## 4. GPU-hours vs plan (DESIGN §10)

| Block | Planned central / planning | Measured | Status |
|---|---|---:|---|
| A6 (a) + C1 seed 20261015 | 1.2 / 1.4 | **1.22** | done (both early-stopped: 8 and 7 epochs) |
| C1 seeds 20261016–17 | 1.6 / 1.8 | — | not started (G-A6) |
| C1-40 × 3 | 1.0 / 1.2 | — | not started |
| C2 × 3 | 2.3 / 2.6 | — | not started |
| C1-512 × 3 | 9.7 / 11.1 | — | not started |
| **Phase 1** | 15.8 / 18.1 | 1.22 so far | stopped |

Early stopping kept the A6 block on the central estimate, even though each epoch took
28–40% longer than planned. Two factors decide whether that holds:
- **Epoch count.** A run that goes the full 10 epochs costs about 1.4× the per-epoch plan
  at the throughput measured here.
- **The 512 px rows.** C1-512 has not been measured sustained beyond the 30-step benchmark
  and makes up most of the Phase 1 budget.

## 5. Code and provenance

- Commit `587273d` adds `--train-study-list` to `scripts/train_image_classifier.py` with
  `xraybench.data.load_study_list` / `restrict_to_studies`:
  - the list's SHA-256 is verified against `subsets/checksums.sha256`;
  - a listed study outside locked train is refused;
  - path and SHA-256 are written to the run record.

  Tests are in `tests/test_train_study_list.py`; 168 pass. Commit `b6f6706` adds
  `dirty_paths` to the run record.
- Run (a) recorded commit `b6f6706` and run (b) recorded `a6c01b4`. The commit in between
  came from another agent and is documentation only (`ENV_LLM.md`, `EXTERNAL_MODELS.md`,
  `PROTOCOL_AMENDMENTS.md`, env lock file). The trainer script SHA-256 is identical in both
  records (`3c18e828…`), and no file under `xraybench/` or `scripts/train_image_classifier.py`
  changed between them.
- Both records have `dirty = true` because of the other agent's uncommitted edit to
  `experiments/PROGRESS.md`; no code was dirty. The recorded `dirty_paths` lost the first
  character of the first entry (a parsing bug in `b6f6706`, since fixed). The record reads
  `xperiments/PROGRESS.md`.
- `scripts/summarize_experiment2_phase1.py` regenerates `a6_check.json` (`a6`) and
  `phase1_summary.json` (`summary`).
- Harness evaluation records were appended to `results/experiment2/runs.jsonl` (protocol
  §8). They are untracked and not committed here.
