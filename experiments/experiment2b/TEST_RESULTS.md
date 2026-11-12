# Experiment 2b: final test results (single use)

- Protocol: `TEST_PROTOCOL.md` (frozen 2026-11-12), `TEST_FREEZE.json`. Branch: R\* = G-ENC ckpt100,
  K\* = K-ENS3, G\* and L\* included, no GREEN.
- Test split: 2,986 studies / 289 patients (official MIMIC-CXR test, locked cohort). Paired
  patient-cluster bootstrap, B = 2000, Holm within each family.
- Raw aggregates: `test_results.json`. Access audit: `G_ACCESS_2B.json`.
- Run 2026-11-12, 17:59–21:17 UTC. Deviations: D-2b-2 (one seed), D-2b-5 (loader fix before test),
  D-2b-6 (missing record folder; access 2 logged twice).

## Report generation

| Model | CheXbert micro-F1-14 [95% CI] | RadGraph F1 | macro-F1-14 | micro-F1-5 | Precision | Recall |
|---|---|---|---|---|---|---|
| LLaVA-Rad (EXT) | **0.562** | 0.197 | **0.375** | **0.571** | **0.583** | **0.543** |
| **G-ENC (R\*)** | 0.481 [0.457, 0.502] | **0.219** | 0.264 | 0.520 | 0.544 | 0.431 |
| G0a (released XRayGPT) | 0.377 | 0.199 | 0.190 | 0.403 | 0.429 | 0.336 |
| G1-C2lab (G\*) | 0.364 | 0.172 | 0.159 | 0.347 | 0.530 | 0.278 |
| G3-C2lab (L\*, no image) | 0.348 | 0.147 | 0.178 | 0.351 | 0.417 | 0.298 |
| G1, 3-seed mean (Exp 2) | 0.322 | 0.158 | 0.155 | 0.325 | 0.387 | 0.275 |
| G1 seed 20261015 (Exp 2) | 0.307 | 0.142 | 0.160 | 0.313 | 0.366 | 0.264 |
| G0b | 0.259 | 0.143 | 0.114 | 0.221 | 0.342 | 0.209 |

### Pre-registered families (paired Δ, 95% CI, Holm)

| Family | Contrast | Δ | CI | Holm |
|---|---|---|---|---|
| F1 primary, CheXbert micro-F1-14 | G-ENC − G1 (s20261015) | **+0.174** | [+0.156, +0.192] | reject, superior |
| F1 primary | G-ENC − LLaVA-Rad | **−0.081** | [−0.097, −0.067] | not superior; gap |
| F2 secondary, RadGraph F1 | G-ENC − G1 (s20261015) | +0.077 | [+0.071, +0.083] | reject, superior |
| F2 secondary | G-ENC − LLaVA-Rad | +0.022 | [+0.015, +0.029] | reject, superior (see caveat) |
| F3 image path, CheXbert | G-ENC − G\* (G1-C2lab) | +0.117 | [+0.103, +0.130] | reject, superior |
| F3 image path | G-ENC − L\* (labels only) | +0.133 | [+0.118, +0.148] | reject, superior |

Descriptive (no Holm family): G-ENC − G1 3-seed mean +0.159 [0.143, 0.175]; G-ENC − G0a +0.104
[0.087, 0.122]; G1-C2lab − G1 s20261015 +0.058 [0.042, 0.074] (step-1 labels effect);
G1-C2lab − G3-C2lab +0.017 [0.005, 0.028] (EVA image path, small).

Sensitivity, reference = report_target: G-ENC − G1 s20261015 +0.171 [0.153, 0.188];
G-ENC − LLaVA-Rad −0.083 [−0.098, −0.069]. Same conclusions.

## Classification (macro-AUROC-9, test)

| Model | AUROC [95% CI] |
|---|---|
| **K-ENS3 (K\*)** | **0.799** [0.785, 0.810] |
| C2 | 0.788 [0.774, 0.800] |
| C1 | 0.781 [0.767, 0.793] |
| G1-cls | 0.666 [0.650, 0.682] |

K-ENS3 − C2 +0.011 [0.008, 0.014]; − C1 +0.018 [0.015, 0.021]; − G1-cls +0.133 [0.121, 0.144].
All Holm-rejected. Status vs C2: **EXCEEDS**. Caveat: K-ENS3 contains C2 and C1, so these are not
independent comparisons.

## Claims

1. **G-ENC beats our Exp 2 system on test** by +0.174 CheXbert micro-F1-14 and +0.077 RadGraph F1.
   The val effect held: it is larger on test.
2. **The image now matters.** G-ENC beats the labels-only L\* by +0.133. With the EVA encoder the
   image path added only +0.017 (G1-C2lab − G3-C2lab).
3. **LLaVA-Rad stays ahead on the primary metric**, gap −0.081 [−0.097, −0.067]. Down from −0.240
   for G1 in Exp 2: about two-thirds of the gap closed. G-ENC has higher precision than G1 but lower
   recall than LLaVA-Rad (0.431 vs 0.543), which drives the gap.
4. **RadGraph F1: G-ENC exceeds LLaVA-Rad (+0.022).** Caveat: LLaVA-Rad writes findings only, while
   the RadGraph reference is our findings + impression target, which penalises a findings-only
   model. Report as secondary, with the mismatch stated (U5: no non-inferiority claim).
5. **K-ENS3 is the better classifier on test**, +0.011 AUROC over C2.

## Limitations

- One training seed for R\* (D-2b-2). The bootstrap covers study sampling, not seed variance
  (val SD ≈ 0.04).
- R\* selected on val; the test removes winner's curse, not the seed draw.
- LLaVA-Rad differs in training data (~20×), LLM, LoRA rank and output section.
- G-ENC and K-ENS3 use RAD-DINO and are not usable for Exp 4 (MS-CXR overlap).
- G-ACCESS-2B: 12 rows logged for 11 planned; access 2 twice, both explained by D-2b-6, the second
  read no test image. All other accesses logged exactly once.
