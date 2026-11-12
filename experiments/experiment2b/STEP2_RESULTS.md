# Experiment 2b step 2: results (validation only)

- Design: `STEP2_DESIGN.md` (frozen, sha256 aa94573e…d991). Split: val. Test access: none.
- Seed 20261015 (one seed; see D-2b-2). Labels: C2-lab (step 1 GO).
- Generator metrics: val-selection subset, 2,500 studies / 798 patients, paired patient-cluster
  bootstrap B = 2000, 97.5% CIs. Classifier metrics: official-validate stratum, 1,583 studies /
  483 patients, 98.33% CIs.
- Raw aggregates: `step2_results.json`. Queue finished 2026-11-12T16:25Z.

## Pre-gate

| Check | Value | Rule | Pass |
|---|---|---|---|
| Probe, official-validate macro-AUROC-9 | RAD-DINO 0.815 vs EVA 0.758 (Δ +0.058) | Δ ≥ 0.02 | yes |
| C2-comp sanity, full-val macro-AUROC-9 | 0.837 | ≥ 0.80 | yes |

## Generator arms (CheXbert micro-F1-14, primary)

| Model | Ckpt | micro-F1-14 | RadGraph F1 | macro-F1-14 | micro-F1-5 |
|---|---|---|---|---|---|
| G-ENC (RAD-DINO encoder) | 100 | **0.486** | **0.269** | **0.282** | 0.463 |
| G-FUSE (ConvNeXt tokens fused) | 100 | 0.468 | 0.260 | 0.261 | 0.466 |
| G\* = G1-C2lab (current system) | 100 | 0.408 | 0.233 | 0.183 | 0.337 |
| L\* = G3-C2lab (labels only, no image) | 50 | 0.402 | 0.206 | 0.212 | 0.353 |

Paired deltas (97.5% CI):

| Comparison | G-ENC | G-FUSE |
|---|---|---|
| vs G\*, micro-F1-14 | +0.078 [0.060, 0.096] | +0.060 [0.042, 0.077] |
| vs L\*, micro-F1-14 | +0.084 [0.064, 0.104] | +0.066 [0.048, 0.086] |
| vs G\*, RadGraph F1 | +0.036 [0.029, 0.044] | +0.027 [0.021, 0.033] |
| Official-validate direction vs G\* / L\* | +0.071 / +0.092 | +0.068 / +0.089 |
| Swap control (true vs swapped image), micro-F1-14 | +0.222 [0.201, 0.244] | +0.230 [0.209, 0.251] |

Criteria S1–S5 (image matters, beats current system, official-validate direction, RadGraph not
worse, pre-gate) all pass for both arms. Verdict: both GO. Forward arm by the frozen rule:
**G-ENC**. Under D-2b-2 it goes to the test without confirmation seeds.

Observation: L\* ≈ G\* (0.402 vs 0.408). With the EVA encoder, the image path added little over
the injected labels. With RAD-DINO or fused ConvNeXt tokens it adds +0.06 to +0.08.

## Classifier arms (macro-AUROC-9, official-validate)

| Model | AUROC | vs C2 (98.33% CI) | Status |
|---|---|---|---|
| **K-ENS3** | **0.847** | +0.007 [0.003, 0.011] | EXCEEDS |
| K-ENS2 | 0.842 | +0.002 [−0.002, 0.005] | MATCHES |
| K-RAD | 0.835 | −0.005 [−0.012, 0.004] | BELOW |
| C2 (current) | 0.840 | — | — |
| C1 | 0.833 | — | — |
| G1-cls | 0.741 | — | — |

All three arms are eligible (each beats G1-cls). **K\* = K-ENS3.** Full-val (0.849) and
train-carveout (0.849) agree in direction.

## Exp 4 consequence

G-ENC, K-RAD and K-ENS3 use RAD-DINO, which saw 752 of the 851 held-out MS-CXR subjects. They
cannot be used for Exp 4 (STEP2_DESIGN.md).

## Compute

29.7 GPU-h of the 45 GPU-h ceiling: train 22.4, gen 5.65, cache 0.71, smoke 0.42, RadGraph 0.26,
K-RAD 0.25, CheXbert 0.05. Max peak VRAM 14,094 MiB (RAD-DINO train cache), under the 14,848 MiB
limit. Deviations: D-2b-3 and D-2b-4 (generation batch sizes, memory only).
