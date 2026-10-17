# Experiment 2 Phase 3 (cached-feature classifiers): summary

Status: **COMPLETE, 2026-10-17. Gate G-LAB: PASS** (all 3 seeds). C3, C4, C4-lab and C5
each have 3 seeds. Phase 4 (generator training) has **not** started.

Scope and rules:
- Rows are evaluated on VAL only, on full val (11,218 studies / 3,596 patients).
- The out-of-fold (OOF) label quality is computed on the generator train set, against its
  U-Zero train labels.
- No test data was read and `experiments/test_access_log.csv` does not exist.
- Everything here is an aggregate. Raw numbers are in `phase3_summary.json`, which
  `scripts/summarize_experiment2_phase3.py` regenerates.
- Metrics come from the `xraybench` harness (`evaluate --split val`).
- CIs are 95%, from the patient cluster bootstrap (B = 2000, seed 20261015). Seed-averaged
  rows bootstrap the mean of the 3 seeds' scores.
- Calibration is per-label temperature, fit on full val per seed (P1). Thresholds are F1-max
  after calibration.

Settings (DESIGN §2, P6(5)):
- Inputs: the cached frozen EVA ViT-g / BLIP-2 Q-Former features from the `blip2_eval_224`
  transform, stored in fp16.
- Head: `llama_proj` (MiniGPT-4 init) → mean of the 32 tokens → LN → Dropout 0.1 →
  Linear(14).
- Optimisation: BCE, AdamW (lr 1e-4, wd 1e-4), 5% warm-up then cosine, patience 3 on
  full-val macro-AUROC-9.
- At most 20 epochs (C5: 10). Batch 64 (eval 512).
- Precision: fp32 for C3/C4/C4-lab; bf16 for C5.
- Code commits (rewritten history): `16d9fc3` for C3/C4/C4-lab, `fb010e8` for C5. All
  records are clean (`dirty = false`).

## 1. Gate G-LAB (A14): cross-fitted injected labels, before any generator training

| Seed | Fold models (train studies / predicted generator studies) | Full model | Label files | `label_manifest.json` SHA-256 |
|---|---|---|---|---|
| 20261015 | 5 × (80,732–80,756 / 7,009–7,033) | locked train 87,765 | `crossfit_train_labels.csv` (35,106 OOF rows), `val_labels.csv`, `params_fold1..5.json`, `params_full.json` | `9b78f845c51cf7df…` |
| 20261016 | same partitions | same | same | `f5cfed8002ed0f35…` |
| 20261017 | same partitions | same | same | `712420b4ce9abbf1…` |

- Each manifest lists the SHA-256 of every file; full hashes are in
  `phase3_summary.json` → `g_lab`. They were recomputed and verified by
  `verify_label_manifest` for all 3 seeds.
- Each of the 35,106 generator-train studies is labelled exactly once. The label comes
  from the fold model that excluded that study's patients; this is checked at assembly
  (`every_row_out_of_fold`, `folds_patient_disjoint_from_their_training_sets`).
- Val labels come from the full C4-lab model at its own P1-calibrated F1-max thresholds.
  This is what the generators will see at inference (A14).
- **No generator run exists other than the G-SMOKE smoke run.** The label manifests were
  written, and their hashes committed (`fb010e8`), before any Phase 4 run.
- Test labels for C4-lab are created only in Phase 7 (`predict-labels`, a logged access).

**Label quality: the A14 premise holds.** Training-prompt labels have the same error rate
as inference labels (seed means; the three seeds agree to within ±0.002):

| | OOF on generator train (fold models) | Val (full model) |
|---|---:|---:|
| Macro-AUROC-9 of the probabilities, pooled OOF | 0.7786 | 0.7814 (full-val row in §2) |
| Macro-AUROC-14, pooled OOF | 0.7501 | 0.7485 |
| Binarised labels vs U-Zero reference, micro-F1-14 | 0.489 | 0.490 |
| Macro-F1-9 | 0.459 | 0.467 |
| Mean positive labels per study, predicted / reference | 3.21 / 1.83 | 3.22 / 1.81 |
| Studies with "none" predicted | 0.8% | 1.0% |

The label source is weak in absolute terms, so injected prompts will be noisy:
- macro-AUROC-9 0.78, against 0.836 for C1 and 0.816 for C5;
- F1-max thresholds roughly double the number of positives.

This is the prespecified design (A14: C4-lab, chosen for cross-fitting cost). It is
reported here, not changed.

## 2. Results (seed-averaged, full val)

| Variant | Trainable | Train set | Val macro-AUROC-9 [95% CI] | Seed SD (min–max) | Macro-AUROC-14 [95% CI] | Macro-AUPRC-9 | Macro-F1-9 | ECE-9 (uncal.) | Epochs run (best) | GPU-h |
|---|---|---|---|---|---|---:|---:|---:|---|---:|
| C3 | head | generator set (35,106) | 0.7590 [0.7516, 0.7664] | 0.0001 (0.7589–0.7590) | 0.7223 [0.7136, 0.7310] | 0.385 | 0.442 | 0.018 | 20, 20, 20 (19, 19, 19) | 0.025 |
| C4 | proj + head | generator set | 0.7750 [0.7682, 0.7817] | 0.0001 (0.7749–0.7751) | 0.7391 [0.7300, 0.7475] | 0.409 | 0.460 | 0.013 | 20 × 3 (18, 19, 18) | 0.029 |
| C4-lab (full model; label source, not an endpoint row) | proj + head | locked train (87,765) | 0.7814 [0.7744, 0.7881] | 0.0001 (0.7814–0.7815) | 0.7485 [0.7398, 0.7566] | 0.419 | 0.467 | 0.012 | 20 × 3 (17, 19, 19) | 0.40 (incl. 15 fold models) |
| C5 | Q-Former + queries + proj + head | generator set | **0.8158 [0.8093, 0.8219]** | 0.0005 (0.8153–0.8162) | 0.7818 [0.7741, 0.7888] | 0.473 | 0.504 | 0.036 | 6, 7, 8 (2, 3, 4) | 1.38 (+ 0.38 ViT cache) |

Reference rows from Phase 1, same harness:

| Variant | Train set | Val macro-AUROC-9 [95% CI] |
|---|---|---|
| C1 | locked train | 0.8361 [0.8300, 0.8415] |
| C1-40 | generator set | 0.8254 [0.8190, 0.8311] |
| C2 | locked train | 0.8409 [0.8349, 0.8463] |

- The C3/C4/C4-lab curves plateau as the cosine schedule ends. Best epochs of 17–19 out
  of 20 reflect the schedule, not under-training: the last 3 epochs differ by < 0.0002.
- Seed SD is ≤ 0.0005 for every variant, because the features are deterministic and the
  head is near-convex.
- Descriptive val differences only. The tests are on test data, `DESIGN.md` §4.
  - C4 − C3 ≈ +0.016 (projection trainability).
  - C5 − C4 ≈ +0.041 (Q-Former trainability).
  - C4 − C1-40 ≈ −0.050 (frozen foundation features + projection vs CNN, matched data).
- Gate check: all 12 per-run prediction files and the 4 seed-pooled files
  (`predictions/{C3,C4,C4-lab,C5}_val_seeds3.csv`, git-ignored) load in `xraybench` at
  11,218/11,218 val studies.

## 3. ViT-token cache (C5 input) and disk

- **Disk.** 235 GB was free before the build, against about 34 GB needed (46,324 images ×
  257 × 1408 × fp16): the generator set (35,106) and val (11,218), not all of train. That
  leaves a margin of more than 40 GB, so C5 was run.
  - The cache took 31.6 GB (train 24 GB, val 7.6 GB).
  - **202 GB is free afterwards.**
- **Builds**, `cache_visual_features.py --kinds vit` (fp16, batch 32):

| Split | Images | Time | Rate | GPU peak (nvidia-smi) | SW thermal slowdown, busy samples |
|---|---:|---:|---:|---:|---:|
| train generator set | 35,106 | 17.4 min | 34–37 img/s | 3,676 MiB | 78% |
| val | 11,218 | 5.6 min | — | 3,678 MiB | 88% |

## 4. Throughput, VRAM and throttling (10 s nvidia-smi samples, `logs/gpu_monitor_phase3_*.log`)

| Job | Wall | Peak VRAM, nvidia-smi / torch reserved | Max temp | Mean util (busy) | Throttling, busy samples |
|---|---:|---|---:|---:|---|
| C4-lab cross-fit + full, per seed (6 models) | 7.3–8.8 min | 747 / 106 MiB | 78 °C | < 50% (feature-pooled fast path) | — |
| C3, C4, per run | 29–37 s | 680–728 / 58–106 MiB | ≤ 74 °C | — | — |
| C5 seed 20261015 / 20261016 / 20261017 | 23.3 / 28.0 / 31.7 min | 7,792 / 7,154 MiB | 84 °C | 63–65% | SW power cap 41–52%, HW slowdown 3–5%, SW thermal 0% |

- No run failed, ran out of memory or needed a retry.
- C5 runs about 4.5 min per epoch including val. It is partly limited by memmap reads,
  because the 32 GB cache exceeds the 23 GB of RAM.
- Throttling stayed well below the 50% stop rule throughout.

## 5. GPU-hours

| Block | Plan (DESIGN §10, central / planning) | Measured |
|---|---|---:|
| C4-lab × 3 + 15 fold models; C3, C4 × 3 | 1.5 / 2.0 | **0.45** |
| C5 × 3, including the ViT-token cache | 1.1 / 1.4 | **1.77** (cache 0.38 + training 1.38) |
| **Phase 3** | 2.6 / 3.4 | **2.22** |

### Cumulative GPU-h and updated projection (to the user)

| Item | GPU-h |
|---|---:|
| Phase 1 (A6 + C1 × 3, C1-40 × 3, C2 × 3) | 5.16 |
| Phase 2 (feature cache, G-SMOKE, probes) | 1.64 |
| P7 equivalence check (incl. failed b48 attempts) | 0.44 |
| Phase 3 | 2.22 |
| **Spent so far** | **9.46** |

The re-costed plan of ~140–145 GPU-h (G-SMOKE scenario C after R1–R3, minus C1-512) had
the same items at 2.86 h spent + 4.9 h Phase 1 + 3.4 h Phase 3 = 11.2 h. The measured
9.46 h is **1.7 h under** it.

**Projection for the rest**, using measured rates; no Phase 4 run yet:

| Item | GPU-h | Basis |
|---|---:|---|
| Generator training, 15 runs | 74.4 | P7 micro-batch 8, r ≈ 287 tok/s; scenario C assumed 296 → +2.2 h |
| Val + test generation after R1–R3 | 59.2 | **P7 measured 1.06 s/study** (bf16, batch 40). Scenario C assumed about 0.73 s/study at batch 48, which does not fit in VRAM (`P7_EQUIVALENCE.md`) → **+18.2 h**. Without R1–R3: 83.8 |
| CheXbert/RadGraph scoring (Phases 6 and 7), GREEN | 7.8 + 11.7 | planning values, unmeasured. GREEN is LLM generation and is probably understated |

- **Projected total ≈ 163 GPU-h** after R1–R3 (≈ 187 without R1–R3). That is about 18–20 h
  over the ~140–145 plan and about 13 h over the 150 GPU-h ceiling.
- Gate G-G1 (after G1 seed 20261015) replaces the training estimate with a measured wall
  time.
- The largest lever is generation. Each batch waits for its longest row: up to 160 tokens,
  against a mean of about 72.
  - A decode loop that retires finished rows would recover much of that.
  - So would scope cuts (fewer ablation seeds, the G5 grid) or accepting more than 150 h.

  Each of these is a user decision.
