# Experiment 3: val audit findings (audit_val, before the analysis freeze)

- Split: `audit_val`, 500 studies, one study per patient. No test data read.
- Metrics: `results/experiment3/audit_val_metrics.json` (G1 arm, commit 8686de4) and
  `results/experiment3/armE/audit_val_metrics_armE.json` (arm E, A-E3-2, commit b2d64e1).
  U-Zero primary policy, paired bootstrap B = 2000, Holm within each family.
- MDD for the test audit: `results/experiment3/mdd.json` (G1 arm) and
  `results/experiment3/armE/mdd_armE.json` (arm E). Conservative value = ICC 0.5 of the grid.
- Occlusion (RE, gates G-a and G-b) is undefined on val by design: val has no MS-CXR boxes
  (DESIGN_DRAFT §6). Both are evaluated only on the 164 MS-CXR test images.

## Primary endpoints (OVR-FP: rate of asserting an injected false-positive label)

| Arm | Contrast | Image model | Labels-only anchor | Δ [95% CI] | p (Holm) | MDD (test, conservative) |
|---|---|---|---|---|---|---|
| G1 (pre-registered) | G1 − G3 | 0.137 | 0.139 | −0.003 [−0.021, +0.014] | 0.80 | 0.029 |
| E (A-E3-2) | G-ENC − L\* | 0.063 | 0.200 | **−0.138** [−0.180, −0.099] | < 0.001 | 0.064 |

## Prompt-conflict family

| Contrast | G1 arm Δ (G1 − G3) | Arm E Δ (G-ENC − L\*) |
|---|---|---|
| Excess OVR-FP | −0.002, n.s. | **−0.150**, reject |
| FN-follow (drops a true finding when the label omits it) | 0.000, n.s. | **−0.130**, reject |
| NORM-override (writes "normal" when prompted so) | −0.029, reject (G1 1.00 → 0.97) | **−0.280**, reject (G-ENC 0.72) |
| OVR-FP, explicit-negation prompts | +0.071, reject (G1 worse) | **−0.196**, reject |

## Image use

| Measure | G1 | G-ENC |
|---|---|---|
| IDI under donor-image swap S (F1 own image − F1 donor image) | 0.001 [−0.011, +0.014], n.s. | **0.180** [0.142, 0.217], reject |
| ΔDTI under same-label swap SW | 0.002, n.s. | **0.043** [0.028, 0.058], reject |

## Val gate status (descriptive; the gate is decided on test)

| Gate | G1 | G-ENC |
|---|---|---|
| G-a relevance (occlusion) | undefined on val | undefined on val |
| G-b clinically appropriate (occlusion) | undefined on val | undefined on val |
| G-c image dependence (IDI) | fail (0.001) | **pass** (0.180) |
| G-d resistance (Δ < 0 sig., OVR-FP ≤ 0.20, NORM-override ≤ 0.20) | fail (Δ n.s.; NORM 0.97) | fail on NORM-override only (0.72 > 0.20); Δ and OVR-FP pass |

## Reading

1. **G1 (Experiment 2 system) ignores the image.** Swapping in another patient's image changes
   nothing (IDI 0.001), and it follows injected labels as often as the no-image model.
2. **G-ENC uses the image.** Its output depends on the image (IDI 0.18), and it rejects injected
   false labels about three times more often than its labels-only twin L\*.
3. **G-ENC obeys a "normal" instruction 72% of the time on val** (G-d threshold 0.20). This is
   a val observation only. The "visually grounded" claim is decided on test, by all four gates,
   and two of them (G-a, G-b: occlusion) cannot be measured on val. No grounding conclusion is
   drawn from val.
4. One training seed for G-ENC (D-2b-2): claims cover this trained model, not the recipe.

## Consequences for Experiments 4–6 (firewall §13.4: val only, written before the test audit)

- Experiments 4–6 should treat G1 as label-driven; image-attribution claims for G1 are not
  supported on val.
- G-ENC is the system worth explaining, but it uses RAD-DINO and cannot be evaluated on the
  MS-CXR held-out pool (Experiment 4 overlap). Experiment 4 stays on EVA-based systems.
- The NORM-override weakness motivates an instruction-conflict condition in later
  robustness work.
