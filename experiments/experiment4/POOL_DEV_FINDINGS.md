# Experiment 4: pool-dev findings (aggregates only)

Status: 2026-11-20. Pool-dev = 184 images, 151 subjects, 206 phrase units, 200 category units
(20 % of pool subjects, design §2.2 D2a). 18 logged pool-dev accesses
(`experiments/exp4_holdout_access_log.csv`, local), equal to the planned list (§12.1). No pool-confirm
and no test-part access was made. Nothing here is per image, and no MIMIC or MS-CXR text appears.
These results may be cited by later experiments (§2.4); they set only the §2.3 items.

## 1. Settings fixed on dev (§2.3)

| Item | Value |
|---|---|
| Threshold *t* (fraction of map maximum, grid 0.2–0.8, max dev mean IoU; one per model family and method; seeds share) | G-FUSE T-phrase 0.2; G1 T-phrase 0.2; K-ENS2 0.2; C2 0.2; C1 0.4; G1-cls 0.2; C4-lab 0.2; category prior 0.4; centre Gaussian 0.4. T-own uses its model's T-phrase *t* |
| Category location prior | mean dev GT mask per category, 64 × 64 normalized grid (dev units per category: Pneumothorax 47, Cardiomegaly 45, Pneumonia 40, Pleural Effusion 19, Consolidation 18, Lung Opacity 16, Atelectasis 9, Edema 6); file hash in `ANALYSIS_FREEZE.json` |
| MDD inputs | dev patient-cluster bootstrap SE per contrast, scaled to 604 confirm subjects (`results/experiment4/mdd.json`) |

Six of nine *t* values sit at the lowest grid value (0.2): dev mean IoU falls as *t* rises for most
maps (diffuse heat maps). The grid is fixed by the design and was not widened.

## 2. Sanity checks (§10)

| Check | Result | Action |
|---|---|---|
| Synthetic blob round trip, 50 val images (§7.1) | max 0.61 / 0.59 / 0.55 grid cells (EVA squash / letterbox / RAD-DINO crop) | pass |
| Model randomization (ρ < 0.5), 20 units | CNNs median ρ −0.12 to 0.09; Q-Former heads 0.05–0.10; G1 −0.01 (EVA); G-FUSE 0.15 (EVA path), −0.05 (CNN path), −0.01 combined | pass for every model and method; none dropped |
| G3 / L* image gradient | not run (no image path by construction, §1.1) | — |
| Classifier outputs on unmasked images, repeated | bit-identical for all 9 classifier invocations | pass |
| Teacher-forced log-likelihood repeat, 20 units | max abs difference 0.0 (same batch composition) | noise floor 0 within a batch |
| Box geometry vs ledger | 0 failures (883 pool + 164 test images checked at manifest build) | pass |
| VRAM (cap 12,288 MiB) | peak 9,322 MiB (G1 generator invocation, torch allocated) | pass |
| OI realisation (A-E3-1 chain) | phrase units: level 1 177, level 3 1, excluded 28 (13.6 %); category units: 171 / 1 / 28 | as designed; exclusions counted |

## 3. Results on dev (descriptive; dev is not the confirmatory set)

Prior rows use the leave-one-subject-out dev prior (A-E4-1 item 8). 95 % patient-cluster bootstrap CIs.

| Model / target | n units | PG | Recall@0.25 | Recall@0.50 | mIoU | CNR | energy-in-box |
|---|---:|---|---|---|---|---|---|
| G-FUSE / T-phrase | 206 | 0.155 [0.107, 0.208] | 0.177 [0.128, 0.231] | 0.015 [0.003, 0.033] | 0.115 [0.098, 0.134] | 0.484 | 0.035 |
| G1 / T-phrase | 206 | 0.073 [0.042, 0.108] | 0.030 [0.014, 0.047] | 0.000 [0.000, 0.000] | 0.015 [0.011, 0.020] | 0.191 | -0.007 |
| G-FUSE / T-own | 60 | 0.250 [0.140, 0.373] | 0.216 [0.127, 0.319] | 0.041 [0.000, 0.090] | 0.119 [0.093, 0.149] | 0.461 | 0.019 |
| G1 / T-own | 64 | 0.164 [0.083, 0.254] | 0.026 [0.000, 0.066] | 0.000 [0.000, 0.000] | 0.023 [0.014, 0.034] | 0.166 | -0.006 |
| K-ENS2 | 200 | 0.547 [0.485, 0.615] | 0.397 [0.344, 0.455] | 0.152 [0.112, 0.196] | 0.289 [0.263, 0.317] | 1.244 | 0.244 |
| C2 | 200 | 0.542 [0.481, 0.604] | 0.441 [0.386, 0.499] | 0.143 [0.108, 0.181] | 0.278 [0.255, 0.303] | 1.169 | 0.251 |
| C1 | 200 | 0.375 [0.320, 0.436] | 0.310 [0.260, 0.365] | 0.103 [0.070, 0.142] | 0.230 [0.202, 0.259] | 1.203 | 0.173 |
| G1-cls | 200 | 0.218 [0.168, 0.273] | 0.128 [0.093, 0.164] | 0.023 [0.008, 0.040] | 0.053 [0.044, 0.061] | 0.263 | 0.041 |
| C4-lab | 200 | 0.225 [0.170, 0.285] | 0.140 [0.103, 0.179] | 0.031 [0.013, 0.052] | 0.059 [0.049, 0.068] | 0.273 | 0.054 |
| prior / phrase | 206 | 0.427 [0.351, 0.511] | 0.598 [0.532, 0.665] | 0.256 [0.201, 0.314] | 0.273 [0.241, 0.307] | 1.277 | 0.185 |
| prior / category | 200 | 0.440 [0.365, 0.522] | 0.598 [0.532, 0.665] | 0.256 [0.201, 0.314] | 0.279 [0.247, 0.313] | 1.289 | 0.190 |
| centre / phrase | 206 | 0.189 [0.137, 0.247] | 0.203 [0.149, 0.263] | 0.004 [0.000, 0.012] | 0.183 [0.158, 0.210] | 0.709 | 0.065 |
| centre / category | 200 | 0.195 [0.142, 0.255] | 0.203 [0.149, 0.263] | 0.004 [0.000, 0.012] | 0.188 [0.162, 0.214] | 0.710 | 0.067 |

| Contrast | point [95% CI] | n units | n subjects | MDD on confirm |
|---|---|---:|---:|---:|
| dPG G-FUSE / T-phrase | -0.272 [-0.349, -0.200] | 206 | 151 | 0.053 |
| dRecall@0.25 G-FUSE / T-phrase | -0.421 [-0.489, -0.347] | 206 | 151 | 0.051 |
| dPG G1 / T-phrase | -0.354 [-0.437, -0.282] | 206 | 151 | 0.054 |
| dRecall@0.25 G1 / T-phrase | -0.568 [-0.641, -0.494] | 206 | 151 | 0.052 |
| dPG K-ENS2 | 0.107 [0.030, 0.183] | 200 | 151 | 0.054 |
| dRecall@0.25 K-ENS2 | -0.201 [-0.261, -0.136] | 200 | 151 | 0.045 |
| dPG C2 | 0.102 [0.026, 0.174] | 200 | 151 | 0.053 |
| dRecall@0.25 C2 | -0.157 [-0.214, -0.095] | 200 | 151 | 0.043 |
| dPG C1 | -0.065 [-0.137, 0.007] | 200 | 151 | 0.051 |
| dRecall@0.25 C1 | -0.288 [-0.349, -0.226] | 200 | 151 | 0.044 |
| dPG G1-cls | -0.222 [-0.319, -0.132] | 200 | 151 | 0.066 |
| dRecall@0.25 G1-cls | -0.470 [-0.545, -0.396] | 200 | 151 | 0.054 |
| dPG C4-lab | -0.215 [-0.314, -0.121] | 200 | 151 | 0.069 |
| dRecall@0.25 C4-lab | -0.457 [-0.539, -0.381] | 200 | 151 | 0.057 |
| PG G-FUSE - G1 | 0.083 [0.031, 0.136] | 206 | 151 | 0.037 |
| PG G-FUSE - C2 | -0.393 [-0.455, -0.329] | 206 | 151 | 0.046 |
| PG K-ENS2 - G1-cls | 0.328 [0.259, 0.400] | 200 | 151 | 0.051 |

| Masking (Δ = original − masked) | RE [95% CI] | FF [95% CI] | RE blur | RE end-to-end | MDD RE / FF |
|---|---|---|---|---|---|
| G-FUSE | 0.049 [0.036, 0.063] | 0.024 [0.013, 0.036] | 0.043 [0.032, 0.057] | 0.085 [0.065, 0.107] | 0.009 / 0.008 |
| G1 | 0.001 [-0.002, 0.004] | 0.006 [0.003, 0.009] | 0.002 [-0.001, 0.005] | 0.020 [0.010, 0.031] | 0.002 / 0.002 |
| K-ENS2 | 0.116 [0.095, 0.138] | 0.129 [0.110, 0.151] | 0.100 [0.079, 0.122] | — | 0.015 / 0.014 |
| C2 | 0.122 [0.100, 0.145] | 0.135 [0.116, 0.157] | — | — | 0.015 / 0.014 |
| C1 | 0.109 [0.088, 0.132] | 0.120 [0.100, 0.144] | — | — | 0.015 / 0.015 |

| Generator | MS-CXR category recall (C0) | CheXbert micro-F1-14 vs official | RadGraph F1 | GFR (binary) | GFR (continuous) |
|---|---|---|---|---|---|
| G-FUSE | 0.305 [0.242, 0.372] | 0.408 | 0.185 | 0.020 [0.005, 0.043] | 0.050 [0.024, 0.082] |
| G1_s20261015 | 0.140 [0.097, 0.191] | 0.288 | 0.125 | 0.010 [0.000, 0.026] | 0.015 [0.000, 0.035] |
| G1_s20261016 | 0.130 [0.084, 0.186] | 0.218 | 0.124 | 0.010 [0.000, 0.027] | 0.015 [0.000, 0.034] |
| G1_s20261017 | 0.180 [0.125, 0.240] | 0.325 | 0.158 | 0.000 [0.000, 0.000] | 0.010 [0.000, 0.027] |

Further dev aggregates (descriptive):
* Pointing above the prior by category (K-ENS2 vs prior PG): Atelectasis 0.63 vs 0.44, Cardiomegaly
  0.84 vs 0.89, Consolidation 0.57 vs 0.44, Edema 0.44 vs 0.50, Lung Opacity 0.31 vs 0.25, Pleural
  Effusion 0.44 vs 0.32, Pneumonia 0.68 vs 0.57, Pneumothorax 0.26 vs 0.00. G-FUSE (T-phrase) PG by
  category ranges 0.04 (Pneumothorax) to 0.33 (Edema).
* Side accuracy (GT boxes in one image half): K-ENS2 0.875, C2 0.875, C1 0.72, G-FUSE T-phrase 0.69,
  G-FUSE T-own 0.94, G1 T-phrase 0.55, prior 0.41.
* G-FUSE relevance mass: 9 % on the EVA path, 91 % on the C2-comp path (mean share).
* G-FUSE finding loss (asserted units, C0): 0.52 under OR vs 0.19 under OI; G1 seeds 0.19–0.21 vs
  0.12–0.22.
* GREEN was not run on dev (A-E4-2); it ran on `valsyn` (pipeline rehearsal).

## 4. Observations relevant to the confirm run (no setting changed)

1. **EVA-token maps peak at the image border.** The argmax of the gradient × activation maps on the
   EVA patch tokens lies in the outer 10 % band of the image for 67 % of units (G1 T-phrase, seed
   20261015), 50 % (C4-lab), 40 % (G1-cls) and 34 % (G-FUSE, whose combined map is CNN-dominated),
   against 2.5–3 % for the CNN Grad-CAM maps. The EVA maps are single-token spikes (grid max / mean
   ≈ 24–34 vs ≈ 10–12 for CNNs). This pattern is consistent with the high-norm background tokens
   described for large ViTs (Darcet et al., 2023); it is a property of the prespecified method on
   these models, not a mapping error (round trip and CNN pointing pass on the same code). It explains
   most of the low PG of every EVA-based model (G1, G1-cls, C4-lab) and part of G-FUSE's.
2. **Primary endpoint direction.** On dev, ΔPG of G-FUSE (T-phrase) is −0.27 [−0.35, −0.20] against
   an MDD of 0.053 on confirm. Unless confirm differs sharply from dev, the primary H1 (ΔPG > 0) will
   not be met, and the localization claim fails for G-FUSE and G1. K-ENS2 points above the prior on
   dev (+0.11 [0.03, 0.18], all three seeds positive).
3. **Masking is clear and small for G-FUSE, absent for G1.** G-FUSE RE +0.049 [0.036, 0.063] and FF
   +0.024 [0.013, 0.036] (log-likelihood units); G1 RE +0.001 [−0.002, 0.004]. CNNs: RE ≈ +0.11–0.12,
   FF ≈ +0.12–0.14 (probability).
4. The exploratory attribution methods of §3.1–3.2 (Grad-CAM++, occlusion sensitivity, Chefer
   attention explainability) were not implemented for pool-dev (D-E4-2). A border-token-robust
   variant would be a new, user-approved secondary analysis (amendment before confirm), never a
   replacement of the frozen primary.
