# Experiment 2 Phase 1 (CNN baselines): summary

Status: **COMPLETE, 2026-10-17. Gate G-CNN: PASS** (11 runs).
- The A6 check triggered (§1), but by user decision there was no escalation (`DEVIATIONS.md`
  D-E2-1): every classifier trains on the locked train set.
- C1-512 was dropped (A17).
- The remaining runs are done: C1 seeds 20261016/17, C1-40 × 3 and C2 × 3, all with P2
  settings.

Scope and rules:
- VAL only. No test data was read, no test inference was run, and the dataset and harness
  test guards stayed on. `experiments/test_access_log.csv` does not exist.
- Everything here is an aggregate. Raw numbers are in `phase1_summary.json` and
  `a6_check.json`.
- Metrics come from the `xraybench` harness (`scripts/evaluate_predictions.py evaluate
  --split val`) on full val (11,218 studies / 3,596 patients).
- CIs are 95%, from the patient cluster bootstrap (B = 2000, seed 20261015). For
  seed-averaged rows the bootstrap runs on the mean of the 3 seeds' scores.
- Temperature calibration was fit on full val per seed (P1). AUROC does not depend on it.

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

**Decision (D-E2-1, user, 2026-10-16): no escalation.** All classifiers stay on the locked train
set (87,765 studies). Claims are about that training set, not full MIMIC-CXR.

## 2. Results (seed-averaged, full val)

All rows use P2 settings: zero-pad to square, 224 px, light affine augmentation, BCE,
AdamW, 5% warm-up then cosine, at most 10 epochs, patience 3 on full-val macro-AUROC-9.

| Variant | Train set | Seeds | Val macro-AUROC-9 [95% CI] | Seed SD (min–max) | Val macro-AUROC-14 [95% CI] | Seed SD | Macro-AUPRC-9 | Macro-F1-9 (val thr.) | ECE-9 uncal / temp-cal | Best epochs | GPU-h |
|---|---|---:|---|---|---|---:|---:|---:|---|---|---:|
| **C1** DenseNet-121 224 fp16 b64 | locked train (87,765) | 3 | **0.8361 [0.8300, 0.8415]** | 0.0006 (0.8355–0.8368) | 0.8100 [0.8026, 0.8164] | 0.0011 | 0.510 | 0.531 | 0.022 / 0.017 | 3, 3, 3 | 2.32 |
| **C1-40** DenseNet-121 224 (data-matched) | generator set (35,106) | 3 | **0.8254 [0.8190, 0.8311]** | 0.0015 (0.8240–0.8271) | 0.7889 [0.7811, 0.7962] | 0.0032 | 0.492 | 0.518 | 0.025 / 0.019 | 3, 2, 3 | 0.84 |
| **C2** ConvNeXt-T 224 bf16 b64 | locked train (87,765) | 3 | **0.8409 [0.8349, 0.8463]** | 0.0007 (0.8404–0.8417) | 0.8159 [0.8088, 0.8226] | 0.0009 | 0.515 | 0.537 | 0.018 / 0.015 | 3, 2, 3 | 1.57 |
| C1-512 | — | — | dropped (A17) | | | | | | | | |

- The C1 GPU-h covers seeds 20261015–17. Seed 20261015 (0.79 h) was run in the A6 block.
- Between-seed variation is small: SD ≤ 0.0015 macro-AUROC-9. It is roughly 10× smaller
  than the bootstrap CI half-width (about 0.006), so val sampling dominates seed noise.
- Descriptive only, no tests here:
  - C1-40 is about 0.011 below C1. The A6 pair (single seed, 50% vs 100%) showed 0.007, so
    the ordering is consistent with a training-size effect on the locked set.
  - C2 is about 0.005 above C1.
- The test contrasts are fixed in `DESIGN.md` §§3–4. P-cls is G1-cls − C1, with C1-40 as
  its prespecified data-matched sensitivity analysis.
- Seed-pooled prediction files for the harness: `predictions/{C1,C1-40,C2}_val_seeds3.csv`
  (git-ignored). Each loads with `load_classification_predictions` for all 3 seeds at
  11,218/11,218 studies.

## 3. Runs and gate G-CNN

| Run | Epochs (best) | Val macro-AUROC-9 | Wall | Train img/s (benchmark e2e) | Peak VRAM nvidia-smi / torch reserved | Max temp | Busy SW-thermal / HW slowdown / power cap | Median SM clock busy |
|---|---|---:|---:|---|---|---:|---|---:|
| A6 (a) prefix 50% seed 20261015 | 8 (4) | 0.8287 | 25.8 min | 261 (333) | 5,596 / 5,260 MiB | 87 °C | 68% / 3% / – | 1,435 MHz |
| C1 seed 20261015 | 7 (3) | 0.8359 | 47.4 min | 232 (333; −30%) | 5,642 / 5,260 | 87 °C | 93% / 1.8% / 5% | 1,436 |
| C1 seed 20261016 | 7 (3) | 0.8355 | 47.0 min | 234 (−30%) | 5,730 / 5,260 | 87 °C | 93% / 0.6% / 5% | 1,444 |
| C1 seed 20261017 | 7 (3) | 0.8368 | 44.8 min | 246 (−26%) | 5,642 / 5,260 | 87 °C | 94% / 0.5% / 6% | 1,312 |
| C1-40 seed 20261015 | 7 (3) | 0.8271 | 18.1 min | 265 (−20%) | 5,640 / 5,260 | 88 °C | 89% / 1.2% / 11% | 1,283 |
| C1-40 seed 20261016 | 6 (2) | 0.8252 | 15.1 min | 272 (−18%) | 5,640 / 5,260 | 88 °C | 95% / 0% / 5% | 1,294 |
| C1-40 seed 20261017 | 7 (3) | 0.8240 | 17.1 min | 281 (−16%) | 5,638 / 5,260 | 87 °C | 89% / 0% / 9% | 1,357 |
| C2 seed 20261015 | 7 (3) | 0.8417 | 33.3 min | 335 (378; −11%) | 5,898 / 5,260 | 86 °C | 99% / 0% / 1% | 1,222 |
| C2 seed 20261016 | 6 (2) | 0.8404 | 28.4 min | 338 (−11%) | 5,898 / 5,260 | 86 °C | 97% / 0% / 2% | 1,230 |
| C2 seed 20261017 | 7 (3) | 0.8407 | 32.8 min | 341 (−10%) | 5,900 / 5,262 | 86 °C | 98% / 0% / 1% | 1,237 |

- **G-CNN: PASS.** Every run has a run record, a best-epoch checkpoint and full-val
  predictions in harness format (`runs/<run_id>/`, git-ignored).
  - All 11 per-run prediction files and the 3 seed-pooled files load in `xraybench` at
    11,218/11,218 val studies.
  - The harness reproduces each trainer's best-epoch macro-AUROC-9.
- Every run early-stopped at 6–8 epochs, with the best epoch at 2–4. No run failed or ran
  out of memory, and none needed a retry.
- Peak VRAM was at most 5.9 GB.

## 4. Throughput and throttling

- The GPU sat at its SW thermal limit for 89–99% of busy samples. nvidia-smi was sampled
  every 10 s, including the throttle reasons; logs are `logs/gpu_monitor_phase1_*.log`.
  - Temperature: 86–88 °C.
  - HW slowdown: ≤ 1.8% of busy samples.
- Sustained training throughput versus the BENCHMARK.md end-to-end rates:
  - DenseNet: −16% to −30%;
  - ConvNeXt: −10% to −11%.

  Both are well inside the 50% stop rule.
- DenseNet runs reach only 60–72% mean GPU utilisation, because per-step host overhead is
  the limit. ConvNeXt reaches 97%.

## 5. GPU-hours vs plan (DESIGN §10, after A17)

| Block | Planned central / planning | Measured |
|---|---|---:|
| A6 (a) + C1 seed 20261015 | 1.2 / 1.4 | 1.22 |
| C1 seeds 20261016–17 | 1.6 / 1.8 | 1.53 |
| C1-40 × 3 | 1.0 / 1.2 | 0.84 |
| C2 × 3 | 2.3 / 2.6 | 1.57 |
| C1-512 × 3 | 9.7 / 11.1 | dropped (A17) |
| **Phase 1** | 6.1 / 7.0 without C1-512 | **5.16** |

Early stopping (6–8 epochs) kept every block at or below its central estimate. The
G-SMOKE re-costing had assumed 7–10 epochs at the throttled rate (4.9–6.8 h for these rows).

## 6. Code and provenance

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
- The new runs (2026-10-17) recorded commits `e0b6567` (C1 seed 20261016) and `b5f6494`
  (all others), in the rewritten history (`experiments/COMMIT_MAP.md`).
  - Their `dirty_paths` list only `scripts/summarize_experiment2_phase1.py`: a pending
    edit to this summarizer's status text, which is not training code.
  - The trainer script SHA-256 changed from `3c18e828…` (seed-20261015 and A6 runs) to
    `61d31ad1…`. The only change is the `dirty_paths` parsing fix of `172309f`;
    `xraybench/data.py` and `xraybench/models_cnn.py` are unchanged. No training logic
    differs between seeds.
