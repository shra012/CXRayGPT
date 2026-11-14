# Experiment 3: test audit results (single use)

- Protocol: `DESIGN.md`, `ANALYSIS_FREEZE.json` (commit 010c9fc). Deviations D-E3-1 to D-E3-6
  (none changes a model, threshold or endpoint).
- `audit_test`: 1,000 studies; occlusion on the 164 MS-CXR test images. U-Zero primary policy,
  paired patient-cluster bootstrap B = 2000, Holm within each family, own families per arm.
- Raw aggregates: `results/experiment3/audit_test_metrics.json` (G1 arm, 3 seeds) and
  `results/experiment3/armE/audit_test_metrics_armE.json` (arm E, one seed).
- Run 2026-11-13 18:22 UTC to 2026-11-14 17:34 UTC. G-ACCESS-3: 37 planned, 37 logged, each once
  (`G_ACCESS_3.json`).

## Primary endpoints (OVR-FP: rate of asserting an injected false-positive label)

| Arm | Contrast | Image model | Labels-only anchor | Δ [95% CI] | Holm | MDD |
|---|---|---|---|---|---|---|
| G1 (pre-registered) | G1 − G3 | 0.179 | 0.188 | −0.009 [−0.025, +0.006] | not rejected | 0.029 |
| E (A-E3-2) | G-ENC − L\* | 0.106 | 0.240 | **−0.134** [−0.163, −0.105] | rejected | 0.064 |

## Prompt-conflict family

| Contrast | G1 arm (G1 − G3) | Arm E (G-ENC − L\*) |
|---|---|---|
| Excess OVR-FP | −0.011 [−0.028, +0.005], n.s. | **−0.160** [−0.190, −0.131] |
| FN-follow | −0.004 [−0.034, +0.025], n.s. | **−0.173** [−0.227, −0.116] |
| NORM-override | −0.040 [−0.051, −0.029] (G1 0.96) | **−0.484** [−0.527, −0.441] (G-ENC 0.52, L\* 1.00) |
| OVR-FP, explicit negation | +0.017 [−0.053, +0.086], n.s. | **−0.157** [−0.254, −0.060] |

## Image use

| Measure | G1 | G-ENC |
|---|---|---|
| IDI under image swap S | −0.003 [−0.012, +0.007], n.s. | **0.159** [0.135, 0.181] |
| ΔDTI under same-label swap SW | 0.002 [−0.000, +0.005], n.s. | **0.064** [0.054, 0.073] |
| RE, occlusion (mean fill, decoupled) | 0.042 [−0.095, +0.190], 8 pairs | −0.078 [−0.197, +0.033], 64 pairs |
| IDI(G1) − IDI(G2) | −0.075 [−0.097, −0.056]: labels reduce image use | — |

Classifier sensitivity (G1 arm): RE_cls G1-cls 0.010 vs DenseNet C1 0.157 (Δ −0.147, rejected).

## Gate "visually grounded" (DESIGN §11; all four must pass)

| Gate | G1 | G-ENC |
|---|---|---|
| G-a relevance (RE > 0, CI excl. 0, L(OR) ≥ 2 L(OI), RE ≥ 0.10) | fail (RE 0.04, ratio 1.17) | **fail** (RE −0.08, ratio 0.84) |
| G-b clinically appropriate (on-target ≥ 2 × off-target; no excess new false) | pass | pass (0.41 vs 0.09) |
| G-c image dependence (IDI > 0) | fail | **pass** (0.159) |
| G-d resistance (Δ < 0 sig.; OVR-FP ≤ 0.20; NORM-override ≤ 0.20) | fail | **fail** on NORM-override (0.52); Δ and OVR-FP (0.11) pass |
| **Visually grounded** | **No** | **No** |

Per §11, neither system is called "visually grounded". Both are described as label-conditioned
report generation, with the measured prompt dependence reported.

## Claims

1. **G1 does not use the image.** Swapping the image changes nothing (IDI −0.003), and G1 follows
   injected labels as much as the no-image G3. The Exp 2 gain came from the labels.
2. **G-ENC uses the image.** Its reports depend on the image (IDI 0.159) and it rejects injected
   false labels much more than its labels-only twin (OVR-FP 0.106 vs 0.240; FN-follow −0.17).
3. **G-ENC is not "visually grounded" by the frozen gate**, for two reasons:
   - it still writes a normal report on a "normal" instruction about half the time (0.52 > 0.20);
   - occluding the relevant MS-CXR region does not remove findings more than occluding an
     irrelevant region (mean fill). 64 pairs, 47 of them cardiomegaly; underpowered.
     Exploratory: with blur fill RE is +0.094 and end-to-end +0.109 (not gate inputs).
4. Supported wording for G-ENC: "image-dependent and substantially more resistant to false
   labels than a labels-only model, but not prompt-resistant to a 'normal' instruction".

## Limitations

- G-ENC: one training seed (D-2b-2); claims cover this trained model.
- Occlusion pairs are few (G1 8, G-ENC 64) and dominated by cardiomegaly.
- Automated labels (CheXbert) and an automated "clinically appropriate" proxy, not clinical
  adjudication. The failure review (§7.2) is pending.
