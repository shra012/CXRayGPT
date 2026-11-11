# Experiment 2b, step 1: results (G1-C2lab vs G1). VAL ONLY

- **Pre-registration:** `DESIGN.md` (commit 048fa9d). Decision rule: §5.
- **Aggregates:** `step1_results.json`. Every number below comes from that file; no row-level
  data and no report text appear here.
- **Queue:** `scripts/exp2b_step1.py`, status `logs/step1_queue.status`. Started
  2026-11-10T21:00:55Z, finished 2026-11-11T08:41:27Z.
- **No test access.** No test cache, inference, generation, labelling or evaluation was run, and
  the `xraybench` guard was never called with `--test-run`.

## 1. Decision: GO (screening signal, single seed)

Population: the frozen 2,500-study val selection subset (798 patients).
Comparison: Δ = G1-C2lab ckpt100 − G1 seed 20261015 ckpt50, each at its A13 checkpoint.
Method: paired patient cluster bootstrap, B = 2000, seed 20261015, 95% percentile CI.

| Pre-registered criterion (§5) | Value | Met |
|---|---|:-:|
| Δ CheXbert micro-F1-14 (U-Zero, `target_original`) ≥ +0.02 | **+0.053** [+0.038, +0.069], p = 0.0005 | yes |
| 95% CI of that Δ excludes 0 (lower bound > 0) | lower bound +0.038 | yes |
| Δ RadGraph F1 (`partial`, vs `report_target`) ≥ 0 | **+0.030** [+0.023, +0.036] | yes |

**Verdict: GO.**

Under §5, GO only means that seeds 20261016 and 20261017 of G1-C2lab may be trained under
their own short pre-registration. Those seeds are not trained yet; see §7. Step 2 uses the
C2-lab label source, following the GO branch of its design (`STEP2_DESIGN.md` §2).

**Interpretation limit (stated in §5 before the run).**
- This is one seed. The bootstrap CI covers val sampling only, not seed-to-seed variation.
- G1's own seed SD on this subset is about 0.04 micro-F1-14. A +0.053 single-seed Δ is
  therefore a screening signal, not evidence of an effect.

## 2. Arms on the val selection subset (U-Zero; 95% CI)

| Arm | CheXbert micro-F1-14 | RadGraph F1 | U-Ones micro-F1-14 | micro-F1-14 vs `report_target` labels |
|---|---:|---:|---:|---:|
| G1 seed 20261015 ckpt50 (comparator) | 0.356 [0.336, 0.374] | 0.203 [0.193, 0.215] | 0.337 | 0.365 |
| G1-C2lab ckpt50 | 0.405 [0.386, 0.423] | 0.212 [0.202, 0.225] | 0.376 | 0.415 |
| **G1-C2lab ckpt100** (A13 choice) | **0.408** [0.392, 0.424] | **0.233** [0.221, 0.245] | 0.383 | 0.415 |

**A13 selection.** The rule picks the higher val-subset CheXbert micro-F1-14, with ties going
to ckpt100. ckpt50 scored 0.4055 and ckpt100 scored 0.4084, so ckpt100 was chosen.

**Secondary paired deltas** (G1-C2lab ckpt100 − G1; descriptive, no decision):

| Metric | Δ [95% CI] |
|---|---|
| CheXbert micro-precision-14 | +0.133 [+0.115, +0.151] |
| CheXbert micro-recall-14 | +0.008 [−0.008, +0.024] |
| CheXbert macro-F1-14 | +0.007 [−0.006, +0.021] |
| CheXbert micro-F1-5 | +0.029 [−0.005, +0.065] |
| CheXbert macro-F1-5 | −0.013 [−0.044, +0.018] |
| RadGraph F1 simple | +0.021 [+0.015, +0.028] |
| RadGraph F1 complete | +0.034 [+0.028, +0.040] |
| U-Ones micro-F1-14 | +0.046 [+0.030, +0.064] |

**Reading.**
- The micro-F1 gain comes from **precision**: 0.389 → 0.522. Recall barely moves.
- Macro-F1 and the 5-label scores do not improve detectably.
- The new label source makes the reports more conservative and more often right, but it does
  not add findings that the reports were missing.

## 3. Label quality: C2-lab vs C4-lab (D1)

Reference: the manifest U-Zero labels. OOF = out-of-fold on the 35,106 generator-train
studies.

| | C2-lab | C4-lab |
|---|---:|---:|
| OOF macro-AUROC-9 / -14 | **0.837** / 0.817 | 0.779 / 0.750 |
| OOF binary micro-F1-14 | **0.569** | 0.489 |
| OOF micro-precision / recall-14 | 0.479 / 0.701 | 0.383 / 0.676 |
| OOF mean positives per study (reference 1.83) | 2.68 | 3.22 |
| OOF exact-match rate | 0.268 | 0.215 |
| Full-val inference labels: micro-F1-14 | **0.571** | 0.490 |
| Full-val mean positives per study (reference 1.81) | 2.68 | 3.17 |

- **Agreement between the two sources** on full val: cell agreement 0.863, exact match 0.279,
  mean per-label Cohen κ 0.43 (range 0.22–0.71).
- C2-lab is better on every aggregate. Its OOF quality matches its val quality (micro-F1-14
  0.569 vs 0.571), so the cross-fitting did not leak.
- Both sources over-call positives (2.7 and 3.2 per study, against 1.8 in the reference).

## 4. Label copying (D2)

Generated-report CheXbert labels against the labels injected into the prompt, on the val
subset, pooled over the 14 labels:

| | G1 (C4-lab) | G1-C2lab (C2-lab) |
|---|---:|---:|
| Copy recall: P(generated + \| injected +) | 0.387 | 0.383 |
| Copy precision: P(injected + \| generated +) | 0.769 | **0.849** |
| Cell agreement | 0.831 | 0.865 |
| Exact-set match rate | 0.314 | 0.339 |
| Mean positives injected / generated | 3.25 / 1.63 | 2.76 / 1.25 |

**Per-label pattern** (same in both arms).
- The reports copy **Support Devices** (copy recall 0.88 for G1-C2lab), **No Finding** (0.87)
  and **Cardiomegaly** (0.57).
- They copy Pleural Effusion and Edema partly.
- They almost never state these labels, even when injected:
  - Lung Opacity (injected in 44% of studies, generated in 0.8%);
  - Pneumonia, Fracture, Lung Lesion, Pleural Other, Pneumothorax and Enlarged
    Cardiomediastinum.

**Reading.** Only about 38% of injected positives reach the report, in either arm. The
step-1 gain is consistent with fewer, more accurate injected positives (2.76 vs 3.25),
copied at the same rate, which raises precision. A stronger label source helps only through
the labels that the generator actually writes out.

## 5. Generation and training

**Generation** (P7/P8, batch 40, allocator cap 12,288 MiB):

| | ckpt50 | ckpt100 |
|---|---:|---:|
| s/study | 0.78 | 0.74 |
| Mean / median new tokens | 72.7 / 60 | 62.2 / 54 |
| Stops at the 160-token limit | 174 / 2,500 | 37 / 2,500 |
| Empty outputs | 0 | 0 |
| Peak torch reserved | 11,060 MiB | 11,022 MiB |

**Training (G1-C2lab, the completed rerun).**
- 2,195 optimizer steps over 35,106 studies.
- 5.78 h of step time; r = 276 tok/s, against G1's 300.
- Peak torch reserved 7,724 MiB (nvidia-smi 8,245).
- Injected labels: label manifest SHA-256 `340f16d5…a964`, cross-fit SHA-256 `ebe1c398…0ddb`.

## 6. Compute

| Block | GPU-h (completed jobs) |
|---|---:|
| 5 C2-lab fold models | 1.80 |
| G1-C2lab training (the completed rerun) | 5.80 |
| 2 val-subset generations | 1.08 |
| CheXbert + RadGraph scoring | 0.04 |
| **Completed jobs, total** | **8.72** |
| Killed first training attempt (22:48:58Z → about 01:14Z) | about 2.4 |
| GPU idle between the kill and the restart (→ 01:45:52Z) | about 0.5 |
| **GPU time consumed, including the restart** | **about 11.1** |

- The pre-registered estimate (`DESIGN.md` §7) was about 8 GPU-h. The completed jobs used 8.7.
- Peak nvidia-smi over all jobs was 11,553 MiB, under the 14,848 MiB limit.
- Queue wall time was 11.7 h.

## 7. Deviation and notes

**D-2b-1 (incident, no protocol change; logged in `DEVIATIONS.md`).**
- **What happened.** Windows Update installed NVIDIA driver 596.08 at about 2026-11-11T01:14Z.
  It killed `train_G1-C2lab` at about optimizer step 920 of 2,195.
- **Not out of memory.** Peak VRAM was 7.7 GB, and host RAM was free (host RAM monitor log).
- **Rerun.** The step-1 trainer cannot resume, so the queue moved the incomplete run directory
  aside (`G1-C2lab_seed20261015.incomplete-2026-11-11T014552Z`). The job reran from scratch on
  the new driver: same code, seed, data order and settings (queue restart 01:45:52Z, pid 2715,
  commit 3c9260e).
- **Comparator.** G1 seed 20261015 was trained in Exp 2 on the old driver. Driver versions can
  change kernels, and so floating-point results, but not the recipe. This difference is part of
  the arm comparison and cannot be separated from it.
- **Cost.** About 2.4 GPU-h of lost training plus about 0.5 h idle.
- **Mitigation for step 2.** The step-2 generator trainer saves a resume state (trainable
  tensors, optimizer, scheduler and RNG) every 100 optimizer steps, and the step-2 queue
  continues a killed run from it (`STEP2_DESIGN.md` §5.6).

**Limitations.**
- One seed. Val only: the val selection subset, 2,500 studies / 798 patients.
- Every Exp 2 val number, and both label sources' val quality, were known before the run
  (`DESIGN.md` §0).
- No test-split evidence exists for G1-C2lab.
- The 3-seed extension that GO permits (seeds 20261016 and 20261017, with per-seed C2-lab
  cross-fitting, about 2 × 7.6 GPU-h) is not scheduled. It needs its own short
  pre-registration and a user go-ahead.
