# Experiment 2: fair baselines and factorial architecture ablation (final report)

Status: **COMPLETE 2026-10-25.** The one-time test evaluation (Phase 7) has run. Gate
G-ACCESS passed: 53 of 53 planned test accesses were logged, with no extra access
(`G_ACCESS.json`). Every number in this report comes from the two frozen test evaluations
and the val records listed in §10. Writing the report needed no new test access.

Report-text and row-level data rules (PhysioNet DUA): this report, its figures and
`experiment2_results_summary.json` hold aggregates only.

Notation:
- Δ = first − second, seed-averaged over 3 seeds; seed *s* is paired with seed *s*.
- CIs come from a paired patient cluster bootstrap: B = 2000, seed 20261015, 289 test
  patients / 2,986 studies.
- The bootstrap p-value has a resolution of 1/2001, so "p ≤ 0.0005" is its floor.
- Holm is applied within each prespecified family.

## 1. Design and what changed

### 1.1 Design (frozen `DESIGN.md`, 2026-10-16)

- **Cohort.** The locked Experiment 1 cohort, condition B (one frontal image per study),
  14 U-Zero CheXpert labels.
  - Train: 27,380 patients / 87,765 studies.
  - Val: 3,596 / 11,218.
  - Test: 289 / 2,986.
- **Shared backbone of every XRayGPT-architecture variant:**
  - EVA ViT-g/14, frozen, at 224 px;
  - BLIP-2 Q-Former with 32 query tokens, frozen except in C5;
  - `llama_proj` Linear(768→4096), initialised from MiniGPT-4;
  - Vicuna_Radiology 7B, frozen, in 4-bit NF4;
  - LoRA r16 / α32 where present;
  - a classifier head on the mean of the projected tokens.
- **Variants.** 15 trained or derived rows (§5), each with 3 seeds (20261015/16/17),
  plus two external models:
  - G0a, the released XRayGPT checkpoint;
  - EXT, LLaVA-Rad.
  Both are run for inference only.
- **Co-primaries** (A11; Bonferroni, α = 0.025 each, no gatekeeping):
  - **P-cls:** G1-cls − C1 (DenseNet-121, 224 px, ImageNet init) on test macro-AUROC
    over the 9 protocol labels.
  - **P-rep:** G1 − G0b (the XRayGPT recipe retrained on locked data) on CheXbert
    micro-F1-14. The generated report's labels are compared with CheXbert labels of
    `target_original`.
- **Holm families** (α = 0.05):
  - classification ablations (m = 6, after A17);
  - report ablations (m = 5);
  - external reference (m = 2; credits no component);
  - two secondary-metric families.
- **Credit rule (DESIGN §5)**, applied in §6. A component is credited only if all three
  hold:
  1. Holm p < 0.05;
  2. the 95% CI excludes 0 in the benefit direction;
  3. all three seed-wise Δs share that sign.
- **Selection** used val only:
  - generator checkpoints (50% or 100% of one epoch) were chosen on a prespecified
    2,500-study val subset (A13);
  - classifier epochs, F1-max thresholds and per-label temperature calibration were
    chosen on full val;
  - the RAG configuration (top-3, sentence-600) was chosen on the val subset.

### 1.2 Amendments and prespecification records (all dated before test access)

| ID | Change |
|---|---|
| A11 | Two co-primaries at α = 0.025 each |
| A12 | Generators (and every model trained with them, plus C3/C4/C5/C1-40) train on a fixed 40% patient-level prefix: 11,235 patients / 35,106 studies |
| A13 | Generator checkpoint selection on a prespecified 2,500-study val subset; separate checkpoints per endpoint for the multitask variants |
| A14 | Injected labels are cross-fitted: 5 folds, C4-lab label source, val F1-max thresholds, no 0.5 default, no top-3 fallback |
| A15 | External models are G0a and LLaVA-Rad, both VAL-ONLY contaminated: no val tuning, and they form their own reference family. CheXagent, MAIRA-2 and the legacy checkpoints are excluded |
| A16 | A6 train-subset escalation operationalised; binds classifiers only |
| A17 | C1-512 (DenseNet-121 at 512 px) dropped for budget; the classification family shrinks from 7 to 6 contrasts |
| P1–P2 | Temperature calibration; CNN recipe |
| P3, P6 | Generator recipe, decoding (greedy, 160 tokens), implementation choices |
| P5 | External-model inference settings, fixed a priori |
| P7, P8 | Throughput: bf16 inference casts (equivalence 98.4%), batch 40, continuous greedy loop (99.4% CheXbert agreement) |
| P9, P10 | Scorers (RadGraph partial F1; GREEN in 4-bit, a declared deviation from fp16); R1 not applied (full-val P-rep MDD); test-access counting |
| P11, P12 | Allocator setting `expandable_segments` after VRAM incidents; no numerical effect |
| P13 | G5 (RAG) generates at batch 8, not 40 (longer prompts ran out of memory) |

### 1.3 Deviations and budget

- **D-E2-1 (A6 escalation not applied, user decision).** DenseNet-121 on full locked train
  beat the 50% prefix by +0.0072 val macro-AUROC-9 (95% CI [+0.0051, +0.0093]), which
  triggered the rule. All classifiers nevertheless stay on the locked train set (87,765
  studies), not on all of official train.
- **B1 → B2 (`BUDGET_LOG.md`).** GREEN, a secondary metric for the primary pair only, was
  scored on a pre-registered patient-level test subset instead of the full test set: 92
  patients / 1,011 studies, chosen by seeded permutation of patient IDs without labels or
  outputs. The 53-access list did not change.
- **Compute.** Recorded GPU job time is about **159 GPU-h**:
  - generator training 71.0;
  - classifier training 5.8;
  - val generation 34.1;
  - test generation 30.1;
  - GREEN 17.5.

  This excludes feature caching, C4-lab and its fold models, scoring and idle time. It
  exceeds the 150 GPU-h ceiling, by user decision B1/B2.

## 2. Co-primary results (test, α = 0.025)

| | P-cls | P-rep |
|---|---|---|
| Contrast | G1-cls − C1 | G1 − G0b |
| Endpoint | macro-AUROC-9 | CheXbert micro-F1-14 (vs `target_original`) |
| a (comparator) | C1 **0.7808** [0.7674, 0.7925] | G0b **0.2593** [0.2409, 0.2770] |
| b (system) | G1-cls **0.6662** [0.6499, 0.6817] | G1 **0.3217** [0.3021, 0.3393] |
| Δ | **−0.1146** | **+0.0624** |
| 95% CI | [−0.1259, −0.1029] | [+0.0517, +0.0726] |
| 97.5% CI (decision) | [−0.1281, −0.1011] | [+0.0502, +0.0741] |
| p | ≤ 0.0005 | ≤ 0.0005 |
| Per-seed Δ | −0.1147 / −0.1145 / −0.1146 | +0.0538 / +0.0184 / +0.1149 |
| Prespecified MDD (`mdd.json`, val-projected, α = 0.025, power 0.8) | 0.0186 | 0.0233 |
| \|Δ\| vs MDD | 6.2 × MDD | 2.7 × MDD |
| **Decision** | **inferior** | **superior** |

Notes on the co-primaries:
- **Seed spread.** Between-seed spread is negligible for P-cls (seed SD of G1-cls
  macro-AUROC-9 0.0004). It is large for P-rep:
  - G1 micro-F1-14 per seed is 0.307 / 0.296 / 0.362 (SD 0.035);
  - G0b is 0.253 / 0.278 / 0.247 (SD 0.016);
  - the seed-20261016 Δ (+0.018) is below the MDD, though positive.
- **Val → test.** Full val gave the same direction: P-cls 0.749 vs 0.836 (Δ −0.087) and
  P-rep 0.357 vs 0.313 (Δ +0.044). Test absolute values are lower for every model; test
  is 71% AP (Experiment 1).

### 2.1 Secondary metrics of the primary pairs (one Holm family, m = 10; all reject at α = 0.05)

| Pair | Metric | a | b | Δ [95% CI] |
|---|---|---:|---:|---|
| P-cls | macro-AUROC-14 | 0.7699 | 0.6557 | −0.1142 [−0.1279, −0.0998] |
| | macro-AUPRC-9 | 0.4939 | 0.3589 | −0.1350 [−0.1501, −0.1186] |
| | macro-F1-9 (val F1-max thresholds) | 0.5101 | 0.4194 | −0.0906 [−0.1042, −0.0766] |
| | ECE-9, calibrated (lower is better) | 0.0289 | 0.0414 | +0.0125 [+0.0043, +0.0191] |
| | Brier-9 (lower is better) | 0.1304 | 0.1534 | +0.0230 [+0.0207, +0.0255] |
| P-rep | CheXbert macro-F1-14 | 0.1142 | 0.1553 | +0.0410 [+0.0350, +0.0469] |
| | CheXbert micro-F1-5 | 0.2207 | 0.3253 | +0.1047 [+0.0874, +0.1206] |
| | CheXbert macro-F1-5 | 0.1554 | 0.2425 | +0.0871 [+0.0741, +0.0994] |
| | RadGraph F1 (partial; vs `report_target`) | 0.1434 | 0.1578 | +0.0144 [+0.0108, +0.0180] |
| | GREEN (B2 subset, 1,011 studies; vs `report_target`) | 0.1361 | 0.1798 | +0.0436 [+0.0353, +0.0530] |

Per-label P-cls (Holm over the 9 protocol labels): the system is lower on all 9 (all
p_Holm ≤ 0.0045). The largest gaps are:
- Pleural Effusion −0.171;
- Consolidation −0.158;
- Pneumonia −0.136.

The smallest is Support Devices −0.064. Among the 5 descriptive labels, Fracture is the
only label whose CI includes 0 (−0.049 [−0.128, +0.028]).

### 2.2 Sensitivity analyses (prespecified; no extra hypotheses)

| Analysis | Δ [95% CI] | Per-seed Δ |
|---|---|---|
| **P-cls data-matched:** G1-cls − C1-40 (both on the 40% prefix) | −0.1047 [−0.1171, −0.0921]; 97.5% [−0.1190, −0.0905] | −0.106 / −0.105 / −0.103 |
| P-cls, Youden-J thresholds (macro-F1-9) | −0.0763 [−0.0874, −0.0658] | all negative |
| P-cls, U-Ones reference | −0.1093 [−0.1204, −0.0983] | all negative |
| P-cls, S2(a) all-blank studies excluded (2,966 studies) | −0.1150 [−0.1263, −0.1034] | all negative |
| P-cls, S2(b) (2,980 studies) | −0.1146 [−0.1259, −0.1030] | all negative |
| P-cls, S1 radiologist labels (589 studies / 267 patients; 8 labels with ≥ 30 positives) | −0.1283 [−0.1506, −0.1063] | all negative |
| P-cls, S1 studies with CheXpert labels | −0.1067 [−0.1272, −0.0853] | all negative |
| P-rep, U-Ones reference labels | +0.0710 [+0.0603, +0.0813] | +0.060 / +0.031 / +0.121 |
| P-rep, CheXbert labels of `report_target` as reference | +0.0605 [+0.0501, +0.0704] | +0.050 / +0.018 / +0.113 |
| P-rep CheXbert micro-F1-14 on the GREEN subset | +0.0779 [+0.0586, +0.0957] | +0.071 / +0.025 / +0.138 |

Both decisions are stable across every sensitivity analysis. The data-matched P-cls
contrast shows that the data asymmetry (C1 trained on 2.5× more studies) explains only
about 0.010 of the 0.115 AUROC gap.

## 3. Holm families (test)

### 3.1 Classification family (macro-AUROC-9; m = 6)

| Contrast | Isolates | a | b | Δ [95% CI] | p_Holm | Per-seed Δ | Planning MDD | Credit status |
|---|---|---:|---:|---|---:|---|---:|---|
| G1-cls − C2 | full system vs ConvNeXt-T | 0.7878 | 0.6662 | −0.1217 [−0.1329, −0.1094] | 0.003 | −0.121 / −0.122 / −0.122 | 0.021 | significant decrease |
| G4-cls − C4 | multitask LM supervision of `llama_proj` | 0.7046 | 0.6602 | −0.0444 [−0.0534, −0.0352] | 0.003 | −0.044 / −0.045 / −0.044 | 0.012 | significant decrease |
| G1-cls − G4-cls | LoRA (indirect) | 0.6602 | 0.6662 | +0.0060 [+0.0045, +0.0074] | 0.003 | +0.005 / +0.007 / +0.006 | 0.0026 | **credited** |
| C4 − C3 | projection training | 0.6820 | 0.7046 | +0.0226 [+0.0169, +0.0282] | 0.003 | +0.022 / +0.023 / +0.023 | 0.008 | **credited** |
| C5 − C4 | Q-Former trainability | 0.7046 | 0.7542 | +0.0496 [+0.0419, +0.0569] | 0.003 | +0.048 / +0.051 / +0.050 | 0.013 | **credited** |
| C4 − C1-40 | frozen foundation features + proj vs CNN, matched data | 0.7709 | 0.7046 | −0.0663 [−0.0758, −0.0567] | 0.003 | −0.067 / −0.068 / −0.065 | 0.016 | significant decrease |

Secondary-metric ablation family (Holm, m = 17, shared with RadGraph below):
- Macro-AUPRC-9 Δs have the same sign as AUROC in all six contrasts and are all
  significant.
- ECE-9 (calibrated; lower is better):
  - worse for G1-cls vs C2 (+0.013) and for G4-cls vs C4 (+0.009);
  - better for C4 vs C3 (−0.006, p_Holm 0.042);
  - not significant for LoRA (p_Holm 0.85), C5 vs C4 (p_Holm 0.079) and C4 vs C1-40
    (p_Holm 0.90).

### 3.2 Report family (CheXbert micro-F1-14; m = 5)

| Contrast | Isolates | a | b | Δ [95% CI] | p_Holm | Per-seed Δ | Planning MDD | Credit status | RadGraph Δ [95% CI] (secondary) |
|---|---|---:|---:|---|---:|---|---:|---|---|
| G1 − G2 | label injection (training-matched) | 0.2562 | 0.3217 | +0.0654 [+0.0548, +0.0761] | 0.0025 | +0.042 / +0.064 / +0.091 | 0.027 | **credited** | +0.0128 [+0.0103, +0.0152] |
| G1 − G3 | image tokens, given the same labels | 0.3169 | 0.3217 | +0.0047 [−0.0040, +0.0131] | 0.279 | −0.009 / −0.029 / +0.052 | 0.019 | not detectable at this sample size | +0.0059 [+0.0029, +0.0090] |
| G1 − G4 | LoRA | 0.2919 | 0.3217 | +0.0298 [+0.0201, +0.0391] | 0.0025 | +0.019 / **−0.012** / +0.083 | 0.027 | not credited (seed sign) | +0.0075 [+0.0039, +0.0111] |
| G5 − G1 | RAG added | 0.3217 | 0.2558 | −0.0658 [−0.0769, −0.0549] | 0.0025 | −0.043 / −0.004 / −0.151 | 0.036 | significant decrease | −0.0321 [−0.0365, −0.0281] |
| G2+inj − G2 | legacy zero-shot injection | 0.2562 | 0.3132 | +0.0570 [+0.0470, +0.0674] | 0.0025 | +0.089 / +0.048 / +0.034 | 0.028 | **credited** | −0.0055 [−0.0088, −0.0024] |

All five RadGraph Δs reject in the secondary ablation family (p_Holm ≤ 0.0085). G1 − G3
is therefore detectable on RadGraph (+0.006), but not on the endpoint that the credit rule
uses.

### 3.3 Per-row test results

**Report rows.** 3-seed mean (external models: single checkpoint); 95% CI.

| Row | Micro-F1-14 | Macro-F1-14 | Micro-F1-5 | RadGraph F1 | Seed SD (micro-F1-14) | Val-subset micro-F1-14 |
|---|---|---:|---:|---:|---:|---:|
| G1 | 0.3217 [0.3021, 0.3393] | 0.1553 | 0.3253 | 0.1578 | 0.035 | 0.352 |
| G3 | 0.3169 [0.2966, 0.3355] | 0.1370 | 0.2999 | 0.1519 | 0.007 | 0.344 |
| G2+inj | 0.3132 [0.2966, 0.3286] | 0.1678 | 0.3071 | 0.1395 | 0.037 | 0.343 |
| G4 | 0.2919 [0.2725, 0.3105] | 0.1282 | 0.2674 | 0.1504 | 0.015 | 0.333 |
| G0b | 0.2593 [0.2409, 0.2770] | 0.1142 | 0.2207 | 0.1434 | 0.016 | 0.304 |
| G2 | 0.2562 [0.2362, 0.2749] | 0.1139 | 0.2031 | 0.1450 | 0.021 | 0.298 |
| G5 | 0.2558 [0.2409, 0.2697] | 0.1235 | 0.2358 | 0.1258 | 0.041 | 0.305 |
| G0a (external) | 0.3770 [0.3531, 0.3996] | 0.1899 | 0.4026 | 0.1991 | — | not reported (A15) |
| EXT (external) | 0.5622 [0.5453, 0.5783] | 0.3747 | 0.5707 | 0.1973 | — | not reported (A15) |

The test rank order of the seven local rows matches the val-subset order except G2/G5/G0b,
which lie within 0.004 of each other on test.

## 4. External models and GREEN subset

### 4.1 External reference family (m = 2; credits no component, A15)

| Contrast | a (external) | b (G1) | Δ [95% CI] | p_Holm | RadGraph Δ |
|---|---:|---:|---|---:|---|
| G1 − G0a (released XRayGPT) | 0.3770 | 0.3217 | −0.0554 [−0.0701, −0.0405] | 0.001 | −0.0413 [−0.0461, −0.0363] |
| G1 − EXT (LLaVA-Rad) | 0.5622 | 0.3217 | −0.2405 [−0.2543, −0.2266] | 0.001 | −0.0395 [−0.0465, −0.0323] |

**Contamination and comparability caveats** (`CONTAMINATION.md`, `EXTERNAL_MODELS.md`):
- **Training data.** Both external models were trained on MIMIC-CXR official train:
  - G0a on the distributed annotation file, 114,689 studies, 100% official train;
  - LLaVA-Rad on about 697 k image–text pairs including MIMIC-CXR, with a MIMIC-trained
    BiomedCLIP-CXR encoder at 518 px.
- **Val contamination.** Official train contains most of our val: 73% (G0a) and up to 87%
  (EXT) of val patients are in their training data. Their val numbers are therefore not
  reported, and nothing was tuned on val for them.
- **Test is clean.** 0 of 289 test patients are in their training data, so the test
  contrasts above are valid as a reference.
- **Not like-for-like.** They differ from G1 by design:
  - training data volume (G0a about 3.3× our 35,106 generator studies; EXT about 20×, counted in image–text pairs);
  - epochs;
  - vision encoder and resolution;
  - output section (EXT writes findings only, but is scored against the same
    findings+impression reference labels);
  - precision and batch (fp16, batch 1).
- **G0a vs G0b.** G0a uses the same architecture as G0b (projection-only training) but was
  trained on more data. G0a − G0b is +0.118 micro-F1-14. This is descriptive, not a
  prespecified contrast.

### 4.2 GREEN (B2 pre-registered test subset: 92 patients / 1,011 studies; GREEN-RadLlama2-7b in 4-bit NF4)

| | G0b | G1 | Δ [95% CI] | Per-seed Δ |
|---|---:|---:|---|---|
| GREEN | 0.1361 [0.1138, 0.1661] | 0.1798 [0.1536, 0.2144] | +0.0436 [+0.0353, +0.0530] (p ≤ 0.0005; p_Holm 0.005 in the m = 10 family) | +0.049 / +0.025 / +0.057 |
| Matched findings per report (mean) | 0.78 | 1.03 | | |
| Clinically significant errors per report (mean) | 5.71 | 5.31 | | |

GREEN agrees in direction with CheXbert and RadGraph. Its absolute level is low for both
models: about 5 significant errors and about 1 matched finding per report.

## 5. Plan table: Variant | Trainable modules | Prompt / RAG | Primary performance | Calibration / efficiency

Column definitions:
- **Trainable** is the parameter count trained in this study.
- **Primary performance** is the test value with 95% CI:
  - macro-AUROC-9 for classifier rows;
  - CheXbert micro-F1-14 for report rows.
- **Calibration** is calibrated ECE-9 / Brier-9 (uncalibrated ECE in brackets).
- **Efficiency** is measured on the RTX 3080 Ti Laptop 16 GB:
  - training GPU-h per seed;
  - test throughput, including the vision feature pass for cached-feature rows;
  - generation s/study amortised at the stated batch;
  - peak reserved VRAM.

| Variant | Trainable modules (count) | Prompt / RAG | Primary performance (test) | Calibration / efficiency |
|---|---|---|---|---|
| C1 DenseNet-121 224 (P-cls comparator) | all (6.97 M); full locked train | — / — | AUROC-9 0.7808 [0.7674, 0.7925] | ECE 0.029 [0.033] / Brier 0.130; 0.77 GPU-h; 368 studies/s; 5.3 GB train |
| C1-40 DenseNet-121, 40% data | all (6.97 M); 40% prefix | — / — | 0.7709 [0.7573, 0.7831] | 0.034 [0.040] / 0.133; 0.28 GPU-h; 384 studies/s |
| C2 ConvNeXt-T 224 | all (27.8 M); full locked train | — / — | 0.7878 [0.7741, 0.7995] | 0.028 [0.031] / 0.129; 0.52 GPU-h; 309 studies/s |
| C3 frozen features | head (65.6 k) | — / — | 0.6820 [0.6665, 0.6970] | 0.040 [0.037] / 0.151; < 0.01 GPU-h on cached features; 40 studies/s end to end |
| C4 proj + head (BCE) | proj + head (3.22 M) | — / — | 0.7046 [0.6900, 0.7179] | 0.033 [0.033] / 0.147; < 0.01 GPU-h cached; 40 studies/s |
| C5 Q-Former trainable | Q-Former + queries + proj + head (108.4 M) | — / — | 0.7542 [0.7410, 0.7657] | 0.041 [0.051] / 0.138; 0.37 GPU-h (ViT-token cache); 37 studies/s; 7.2 GB train |
| G1-cls (system classifier) | LoRA + proj + head (43.2 M), 2·BCE + LM | injected (training) / off | 0.6662 [0.6499, 0.6817] | 0.041 [0.040] / 0.153; shares G1 training; 40 studies/s |
| G4-cls | proj + head (3.22 M), 2·BCE + LM | injected / off | 0.6602 [0.6437, 0.6756] | 0.042 [0.042] / 0.154; shares G4 training |
| **G1** full system | LoRA + proj + head (43.2 M) | label-injected (cross-fitted C4-lab labels) / off | micro-F1-14 0.3217 [0.3021, 0.3393] | 5.43 GPU-h; 0.69 s/study (b40); 14.2 GB train / 11.5 GB generation |
| **G0b** XRayGPT recipe retrained | proj (3.15 M), LM | label-free / off | 0.2593 [0.2409, 0.2770] | 4.32 GPU-h; 0.78 s/study (b40); 6.4 / 10.0 GB |
| G2 no label injection | LoRA + proj + head (43.2 M) | label-free / off | 0.2562 [0.2362, 0.2749] | 5.01 GPU-h; 0.72 s/study (b40) |
| G2+inj legacy zero-shot injection | = G2 weights | injected at inference only / off | 0.3132 [0.2966, 0.3286] | 0.67 s/study (b40) |
| G3 label-only (no image tokens) | LoRA (40.0 M) | injected, no `<Img>` / off | 0.3169 [0.2966, 0.3355] | 4.67 GPU-h; 0.74 s/study (b40) |
| G4 LoRA off | proj + head (3.22 M) | injected / off | 0.2919 [0.2725, 0.3105] | 4.24 GPU-h; 0.73 s/study (b40) |
| G5 RAG on | = G1 weights | injected + evidence block / **on** (lexical, top-3, sentence-600) | 0.2558 [0.2409, 0.2697] | 3.12 s/study (b8, P13); 8.7 GB |
| G0a released XRayGPT | none (inference only) | repository prompt / off | 0.3770 [0.3531, 0.3996] | 6.48 s/study (fp16, b1, HF loop); 13.2 GB |
| EXT LLaVA-Rad | none (inference only) | model-card findings query / off | 0.5622 [0.5453, 0.5783] | 7.45 s/study (fp16, b1); 14.3 GB |

Total parameters (approximate):
- XRayGPT-architecture generators: about 7.83–7.87 B (ViT-g 0.99 B + Q-Former 0.105 B +
  Vicuna 6.74 B in 4-bit + adapters).
- The system classifier path (C3–C5, G-cls): about 1.09 B. Vicuna and LoRA are not run
  for classification.
- CNNs: 7.0 M / 27.8 M.
- LLaVA-Rad: about 7.1 B.

Figure `figures/params_latency_vs_performance.png` plots these.

**Latency caveat.** The generation times are amortised throughput on the 2,986 test
studies under different batch sizes and decoding loops. DESIGN §13 asked for p50/p95
single-study latency, which was not measured (§8).

## 6. Credit rule, applied per component

The rule (DESIGN §5; plan gate "attribute benefit to a component only when removing it
causes a reproducible, statistically supported decline under the same cases and
settings") needs all three of:
1. Holm p < 0.05;
2. a 95% CI excluding 0 in the benefit direction;
3. the same sign in all 3 seeds.

| Component | Contrast (family) | Δ [95% CI] | p_Holm | 3 seeds same sign? | Verdict |
|---|---|---|---:|---|---|
| **Label injection** (trained and inferred with predicted labels) | G1 − G2 (report) | +0.0654 [+0.0548, +0.0761] | 0.0025 | yes | **PASS** |
| Label injection, legacy zero-shot (inference only) | G2+inj − G2 (report) | +0.0570 [+0.0470, +0.0674] | 0.0025 | yes | **PASS** (RadGraph Δ is negative, −0.006) |
| **Image path** (image tokens, given the same labels) | G1 − G3 (report) | +0.0047 [−0.0040, +0.0131] | 0.279 | no (−, −, +) | **FAIL**: not detectable at this sample size (\|Δ\| < MDD 0.019) |
| **LoRA**, report | G1 − G4 (report) | +0.0298 [+0.0201, +0.0391] | 0.0025 | no (seed 20261016 −0.012) | **FAIL** (criterion 3) |
| LoRA, classifier (indirect, via the LM-shaped projection) | G1-cls − G4-cls (classification) | +0.0060 [+0.0045, +0.0074] | 0.003 | yes | **PASS** (small: +0.006 AUROC) |
| **RAG** | G5 − G1 (report) | −0.0658 [−0.0769, −0.0549] | 0.0025 | yes, all negative | **FAIL**: significant decrease (harmful) |
| **Q-Former trainability (C5)** | C5 − C4 (classification) | +0.0496 [+0.0419, +0.0569] | 0.003 | yes | **PASS** (classification only; no Q-Former-trainable generator, D9) |
| **Projection training** (BCE) | C4 − C3 (classification) | +0.0226 [+0.0169, +0.0282] | 0.003 | yes | **PASS** |
| Multitask LM supervision of the projection | G4-cls − C4 (classification) | −0.0444 [−0.0534, −0.0352] | 0.003 | yes, all negative | **FAIL**: significant decrease |
| Frozen foundation features + projection vs CNN (matched data) | C4 − C1-40 (classification) | −0.0663 [−0.0758, −0.0567] | 0.003 | yes, all negative | **FAIL**: significant decrease |
| **Data size** (full locked train vs 40% prefix) | C1 − C1-40 (descriptive; not a prespecified contrast) | +0.0099 (difference of seed-averaged test AUROCs; no paired test CI) | — | yes (+0.009 / +0.009 / +0.011) | **NOT CREDITED**: criteria 1–2 cannot be evaluated; criterion 3 met |

Data size, in more detail:
- No paired C1 − C1-40 test CI exists, and none was computed, because that would be a new
  test analysis.
- The only paired estimate is on val: the A6 check (seed 20261015, 50% → 100%) gave
  +0.0072, 95% CI [+0.0051, +0.0093].
- The direction is consistent, but under the rule data size is reported as descriptive
  only.

Components credited under the rule:
- label injection, both as trained and as legacy zero-shot;
- projection training;
- Q-Former trainability (classification);
- an indirect LoRA effect on the classifier (+0.006 AUROC).

Components not credited:
- image tokens for the report endpoint;
- LoRA for the report endpoint;
- RAG;
- multitask LM supervision for classification;
- the frozen foundation-feature pathway relative to a CNN.

## 7. Interpretation (neutral)

1. **Injected labels drive the report gain.**
   - G1 (labels + image) and G3 (labels, no image tokens) differ by +0.005 micro-F1-14,
     a difference that is not detectable.
   - Removing label injection (G2) costs −0.065.
   - Adding predicted labels to the label-free G2 at inference alone recovers +0.057.
   - Most of P-rep's +0.062 over G0b is therefore accounted for by the label prompt.
   - The labels come from C4-lab, an image classifier on the same frozen ViT/Q-Former
     features. So "no image tokens" in G3 does not mean "no image information": image
     information reaches G3 through the predicted labels.
2. **Direct image tokens add little to report label accuracy.**
   - Image tokens add nothing detectable to CheXbert F1 once labels are given.
   - The planning MDD was 0.019, so effects below about 0.02 cannot be excluded.
   - RadGraph shows a small, significant secondary difference (+0.006).
   - The causal image-use question is the subject of Experiment 3.
3. **The pooled-Q-Former classifier is weak against CNNs.**
   - G1-cls is 0.115 AUROC below DenseNet-121 and 0.122 below ConvNeXt-T.
   - It is 0.105 below DenseNet-121 trained on the same 40% data.
   - It is also below its own BCE-only counterpart C4, because LM supervision lowers it
     by 0.044.
   - Making the Q-Former trainable (C5) recovers +0.050 but stays below every CNN.
   - The bottleneck is consistent with frozen natural-image features at 224 px. LoRA's
     classifier effect is indirect and small (+0.006), as the architecture analysis
     predicted (`ARCHITECTURE.md` §4).
   - The system classifier is also less well calibrated (ECE +0.013, Brier +0.023 vs C1).
4. **RAG is harmful on every metric measured.**
   - The legacy lexical retriever over the legacy non-MIMIC corpus lowers micro-F1-14 by
     0.066 and RadGraph by 0.032.
   - All three seeds point the same way.
   - It also costs about 4.5× generation time at the batch that fits.
5. **LoRA helps the report on average, but not reproducibly.** The Δ is +0.030 with a CI
   above 0, but one seed is negative. Seed-to-seed variation of the generators is large
   (G1 SD 0.035, G5 SD 0.041) compared with several contrasts.
6. **External models are far stronger.**
   - The released XRayGPT (G0a) exceeds G1 by 0.055 micro-F1-14 and LLaVA-Rad by 0.240,
     both on a clean test set.
   - The retrained XRayGPT recipe (G0b; 40% data, 1 epoch) is 0.118 below the released
     checkpoint. The P-rep "superior" decision is therefore relative to a
     budget-matched retrain, not to XRayGPT as released.

## 8. Completion-gate assessment against the plan

| Plan item (Experiment 2) | Status |
|---|---|
| 1. Strong image-only classifier, identical split and label policy | Done: DenseNet-121 (C1) and ConvNeXt-T (C2), 3 seeds each. DenseNet-121 at 512 px dropped (A17). Locked train, not all of official train (D-E2-1) |
| 2. Reproduce XRayGPT locally; one contemporary public report model under the same preprocessing and test cases | Done: G0b (local retrain), G0a (released) and LLaVA-Rad (EXT) on the same 2,986 test studies. External models use their native preprocessing, as prespecified. No unmatched published numbers are used as evidence |
| 3. Trainable-module matrix with losses and gradient paths | Done: `ARCHITECTURE.md` §3; DESIGN §2 |
| 4. Matched variants: image-only; no label injection; label-only; RAG off/on; LoRA off/on; Q-Former/projection trainability | Done: C1/C2; G2; G3; G5; G4; C3/C4/C5. Q-Former trainability is tested for classification only (D9) |
| 5. Fixed data, prompts, decoding, thresholds and scripts | Done, with exceptions that are recorded: G5 batch 8 (P13); generators on 40% data vs CNNs on locked train (A12, sensitivity C1-40) |
| 6. ≥ 3 seeds, prespecified val selection | Done: 3 seeds for every trained row; selection on val only (A13); G-FREEZE before test |
| 7. Paired patient-level bootstrap and multiplicity correction | Done: B = 2000 patient clusters; Holm per family; Bonferroni across the co-primaries |
| Figure: ablation forest plot with 95% CIs | Done: `figures/ablation_forest_plot.png` |
| Figure: parameter/latency vs clinical performance | Done: `figures/params_latency_vs_performance.png`, with amortised throughput only. Single-study p50/p95 latency was not measured (DESIGN §13 gap) |
| One-time test access | Done: G-ACCESS 53/53, no extra access, no re-run |
| **Gate: attribute benefit only after a reproducible, statistically supported decline on removal under the same cases and settings** | **Met procedurally.** Every component got a prespecified verdict on identical test cases (§6). Credit is given only where all three criteria hold |

Experiment 2 is complete. The ablation substitutes automated metrics for clinical
judgement, and its results show where the gains come from (label prompts), not that the
reports are clinically correct. Experiment 3 (causal image-use audit) can now start its
test phase, which depended on G-ACCESS.

## 9. Limitations

- **Compute.** All work ran on a single RTX 3080 Ti Laptop GPU (16 GB, thermally
  throttled about 30%). This forced:
  - 4-bit Vicuna;
  - no ViT fine-tuning;
  - no Q-Former-trainable generator;
  - one training epoch;
  - dropping C1-512;
  - GREEN on a subset.

  The total was about 159 GPU-h, over the 150 GPU-h ceiling by user decision.
- **Generator data.** Every generator trained on a 40% patient-level prefix (35,106
  studies) for 1 epoch. Absolute report quality, and the gap to the external models, may
  differ at full data and training length.
- **Half-size train set and D-E2-1.** The locked train set is the Experiment 1 subset
  (about 46% of eligible train patients). The A6 escalation triggered (+0.0072 val AUROC)
  but was not applied, so the CNN baselines are probably below their full-MIMIC
  performance. P-cls is biased against the system by data volume; the data-matched
  sensitivity (−0.105) shows this does not change the decision.
- **Automated metrics only.**
  - CheXbert labels, RadGraph F1 and GREEN are screening tools.
  - No clinician read any generated report.
  - No clinical-error or utility claim is possible.
  - CheXbert micro-F1-14 compares extracted labels and ignores everything else in the
    report.
- **Experiment 1 test-tuning incident.** The v2 report-target rules (`report_target`,
  used as the training target and as the RadGraph/GREEN reference) were first iterated on
  test aggregates (Experiment 1 deviation). The primary P-rep reference is unaffected,
  because it uses CheXbert labels of `target_original`. The RadGraph, GREEN and
  `report_target` sensitivity results are evaluated against a reference whose test
  quality is "checked", not held out.
- **G5 batch size.** G5 ran at batch 8, every other generator at batch 40 (P13). Greedy
  decoding is unchanged, but bf16 batch-composition effects could differ slightly. The
  RAG grid was also reduced (R2) to top-k {3, 5} × sentence-600.
- **GREEN.** Scored on a 92-patient / 1,011-study subset (B2), with the GREEN model in
  4-bit NF4 instead of fp16 (P10). Its CI is wider, and its absolute values may not match
  published fp16 GREEN.
- **External-model val contamination.** G0a and LLaVA-Rad trained on official train,
  which includes most of our val patients. Their val results are not reported, and no
  setting was tuned for them. Their test results are valid but not like-for-like (§4.1).
  LLaVA-Rad outputs findings only.
- **Seed variation.** Seed variation of the generators is large relative to several
  report contrasts. Three seeds give a coarse picture of training variability, and the
  rule's same-sign criterion is strict at n = 3.
- **Small test population.** 289 test patients (design effect m* ≈ 22). The test is
  71% AP. The planning MDDs (0.019–0.036 micro-F1) bound what "not detectable" can rule
  out.
- **Label source.** Label injection quality depends on C4-lab (val macro-AUROC-9 about
  0.78), and the cross-fitted training labels approximate, but do not equal, the
  inference label error.
- **Latency.** Only amortised throughput was recorded; no p50/p95 single-study latency
  and no shadow-deployment measurement exist (Experiment 8).

## 10. Claim-control implications for the manuscript

**May be stated now**, with the CIs, the locked benchmark and the 40%-data/1-epoch context:
- On a leakage-free, patient-disjoint MIMIC-CXR benchmark, the fine-tuned label-injected
  system (G1) has higher CheXbert micro-F1-14 than the XRayGPT recipe retrained under the
  same data and budget (G0b): +0.062, 97.5% CI [+0.050, +0.074]. Secondary metrics and
  all sensitivity analyses agree.
- This gain is attributable to injecting predicted labels into the prompt (credited).
  With the same labels, image tokens add no detectable CheXbert F1.
- The system's pooled-Q-Former classifier is inferior to a DenseNet-121 baseline
  (−0.115 macro-AUROC-9, 97.5% CI [−0.128, −0.101]), including at matched training data.
- Projection training and Q-Former trainability improve that classifier (credited).
  Multitask LM supervision lowers it. LoRA's classifier effect is indirect and small.
- The legacy RAG component lowers report metrics (significant decrease).
- On the same test cases, the released XRayGPT and LLaVA-Rad score higher than the
  system on CheXbert micro-F1-14 and RadGraph F1.

**May not be stated:**
- that the system's reports are visually grounded or use patient-specific image evidence
  (G1 − G3 not detectable; Experiments 3–4 required);
- that RAG improves accuracy, grounding or faithfulness;
- that LoRA improves report quality (not reproducible across seeds);
- that the multitask design improves classification;
- that the system classifier matches or beats CNN baselines;
- that the system is superior to XRayGPT as released, to LLaVA-Rad, or to any published
  model. The P-rep superiority is over a budget-matched retrain only;
- any clinical-utility, clinical-accuracy, hallucination-detection, generalisability or
  deployability claim. There was no clinician review, and the evidence is automated
  metrics on one institution;
- comparisons of absolute AUROCs with published full-MIMIC baselines (D-E2-1).

**Required wording changes** follow from these: describe the report gain as
label-prompt-driven; describe the classifier as weaker than standard CNNs; drop or
reframe RAG as not beneficial; describe the external comparison as unfavourable.

## 11. Files

- **This report:** `EXPERIMENT2_REPORT.md`.
- **Aggregates:**
  - `experiment2_results_summary.json` (with the source-file SHA-256s);
  - `G_ACCESS.json`.
- **Figures:**
  - `figures/ablation_forest_plot.png`;
  - `figures/params_latency_vs_performance.png`.

  They are built by `scripts/exp2_report_summary.py` and `scripts/exp2_report_figures.py`
  from the result JSONs only.
- **Test evaluations** (git-ignored, local):
  - `runs/scoring/test/eval/P-cls_classification_family_test.json`;
  - `runs/scoring/test/eval/P-rep_report_external_families_test.json`.
- **Frozen records:**
  - `DESIGN.md`;
  - `PROTOCOL_AMENDMENTS.md`;
  - `ANALYSIS_FREEZE.{md,json}`;
  - `results/experiment2/mdd.json`;
  - `DEVIATIONS.md`;
  - `BUDGET_LOG.md`.
