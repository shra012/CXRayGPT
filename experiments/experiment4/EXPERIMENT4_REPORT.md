# Experiment 4: anatomical grounding and localization on MS-CXR (report)

Status: **DRAFT 2026-12-02.** The pool-confirm sections (§2–§6) are complete and final. The test-part
section (§7) is a placeholder: the single-use test-part run (21 guard-logged accesses) is in
progress, and §7, §8 (access gate) and the budget are filled in after it finishes. Every number
comes from committed aggregate files (§10). Writing this report needed no new access and no GPU job.

Data rules (PhysioNet DUA): this report holds aggregates only. No MIMIC report text, no image and
no row-level value is in it. Example panels stay local and git-ignored.

Notation:
- PG = pointing game; ΔPG = model PG − category-prior PG on identical units. The prior is the dev
  prior, frozen at the analysis freeze (afe9b27).
- Recall@*t* = share of units with a predicted box of IoU ≥ *t*. The threshold for each model and target was fixed on dev.
- RE = Δ(OR) − Δ(OI); FF = Δ(OP) − Δ(OI). Δ = original − masked score. OR = region masked;
  OI = intensity-matched control mask (A-E3-1 chain); OP = the model's own top region masked.
- CIs: patient-cluster bootstrap, B = 2000, 95% percentile intervals. The p-value floor is 0.0005.
- 3-seed models (G1, C2, C1, G1-cls, C4-lab, K-ENS2 members) report seed-averaged values. Seed
  credit means every seed has the same sign.
- Holm is applied within each prespecified family (DESIGN §9.2; family B by A-E4-4).

## 1. Design and what changed

- Design: `DESIGN.md` (verbatim copy of the draft, user decisions D1–D12 of 2026-11-18).
- Analysis freeze: `ANALYSIS_FREEZE.json/.md` (afe9b27, after pool-dev). Addendum
  `FREEZE_ADDENDUM.json/.md` (934833c): A-E4-4 and A-E4-5 were added before any confirm access.
- Amendments (`AMENDMENTS.md`):
  - A-E4-1: implementation choices fixed before any pool image was opened.
  - A-E4-2: measured rates and VRAM; compute section revised.
  - A-E4-3: compute after pool-dev; reductions for the single-use runs.
  - A-E4-4: border-robust secondary analysis (family B), user decision.
  - A-E4-5: exploratory attribution methods dropped; G-ENC, K-RAD and K-ENS3 built for the test
    part, user decision.
- Deviations (`DEVIATIONS.md`):
  - D-E4-1: 973 phrase units, not 971.
  - D-E4-2: missing paths, resolved by A-E4-5.
  - D-E4-3: CPU analysis fixes made without any new access.
  - D-E4-4: `valsyn` G-FUSE run repeated.
  - D-E4-5: the G1 seed 20261015 confirm job was repeated after the machine shutdown (one extra
    ledger row; no result read).
  - D-E4-6: the test queue was paused between jobs (no job interrupted, no repeated access).
- Splits: the MS-CXR holdout pool is split by subject into two parts:
  - dev: 184 images, 151 subjects, 206 phrase units, 200 category units;
  - confirm: 699 images, 604 subjects, 767 phrase units, 745 category units.

  The test part has 164 images, 96 subjects, 189 phrase units and 188 category units.
- Settings fixed on dev only: thresholds, the prior and the OI levels. Nothing was tuned on
  confirm or test.

## 2. Primary endpoint (pool-confirm)

ΔPG of G-FUSE (T-phrase, gradient × activation) vs the category prior. H1: ΔPG > 0.

| Contrast | n units / subjects | ΔPG [95% CI] | p | MDD |
|---|---:|---|---|---:|
| G-FUSE T-phrase − prior | 767 / 604 | **−0.318 [−0.358, −0.276]** | 0.0005 (wrong direction) | 0.060 |

**H1 is not supported.** G-FUSE points inside the annotated box less often than the anatomical
prior (PG 0.159 vs 0.477). The difference is large and well above the MDD.

## 3. Localization (pool-confirm; Plan table)

| Model / target | n | PG | Recall@0.25 | Recall@0.50 | mIoU | CNR | energy-in-box |
|---|---:|---|---|---|---|---|---|
| G-FUSE / T-phrase | 767 | 0.159 [0.134, 0.187] | 0.222 [0.193, 0.252] | 0.021 [0.012, 0.032] | 0.121 [0.113, 0.130] | 0.564 | 0.039 |
| G1 / T-phrase | 767 | 0.073 [0.057, 0.089] | 0.029 [0.020, 0.038] | 0.005 [0.002, 0.009] | 0.016 [0.014, 0.018] | 0.189 | −0.007 |
| G-FUSE / T-own | 247 | 0.182 [0.136, 0.233] | 0.220 [0.174, 0.271] | 0.010 [0.000, 0.023] | 0.122 [0.110, 0.135] | 0.508 | 0.018 |
| G1 / T-own | 247 | 0.094 [0.062, 0.130] | 0.028 [0.011, 0.049] | 0.003 [0.000, 0.010] | 0.021 [0.016, 0.026] | 0.178 | −0.015 |
| K-ENS2 | 745 | 0.583 [0.550, 0.618] | 0.404 [0.372, 0.435] | 0.144 [0.125, 0.164] | 0.290 [0.276, 0.304] | 1.249 | 0.242 |
| C2 | 745 | 0.591 [0.559, 0.624] | 0.484 [0.453, 0.516] | 0.150 [0.131, 0.169] | 0.285 [0.272, 0.298] | 1.162 | 0.252 |
| C1 | 745 | 0.366 [0.335, 0.399] | 0.301 [0.274, 0.329] | 0.094 [0.079, 0.109] | 0.228 [0.213, 0.242] | 1.237 | 0.163 |
| G1-cls | 745 | 0.191 [0.164, 0.220] | 0.163 [0.140, 0.187] | 0.028 [0.018, 0.039] | 0.057 [0.051, 0.063] | 0.279 | 0.039 |
| C4-lab | 745 | 0.206 [0.177, 0.239] | 0.154 [0.130, 0.179] | 0.031 [0.020, 0.043] | 0.060 [0.054, 0.067] | 0.292 | 0.055 |
| prior / phrase | 767 | 0.477 [0.439, 0.514] | 0.634 [0.601, 0.671] | 0.257 [0.228, 0.286] | 0.285 [0.268, 0.302] | 1.340 | 0.191 |
| prior / category | 745 | 0.490 [0.451, 0.529] | 0.633 [0.600, 0.670] | 0.257 [0.228, 0.286] | 0.292 [0.275, 0.310] | 1.343 | 0.197 |
| centre / phrase | 767 | 0.193 [0.163, 0.223] | 0.204 [0.178, 0.230] | 0.009 [0.004, 0.016] | 0.183 [0.171, 0.196] | 0.746 | 0.066 |
| centre / category | 745 | 0.199 [0.169, 0.229] | 0.204 [0.178, 0.230] | 0.009 [0.004, 0.016] | 0.188 [0.176, 0.201] | 0.749 | 0.068 |

T-own covers units where the model's own C0 report names the category.

### 3.1 Per-category PG (descriptive, point estimates)

| Category | G-FUSE | G1 | K-ENS2 | C2 | prior (phrase) |
|---|---:|---:|---:|---:|---:|
| Atelectasis | 0.26 | 0.02 | 0.68 | 0.65 | 0.37 |
| Cardiomegaly | 0.28 | 0.13 | 0.88 | 0.89 | 0.90 |
| Consolidation | 0.12 | 0.05 | 0.64 | 0.64 | 0.35 |
| Edema | 0.17 | 0.08 | 0.61 | 0.62 | 0.54 |
| Lung Opacity | 0.11 | 0.06 | 0.51 | 0.51 | 0.14 |
| Pleural Effusion | 0.11 | 0.10 | 0.58 | 0.56 | 0.43 |
| Pneumonia | 0.16 | 0.08 | 0.72 | 0.73 | 0.47 |
| Pneumothorax | 0.08 | 0.03 | 0.17 | 0.20 | 0.27 |

The CNN maps beat the prior in every category except Cardiomegaly (where they tie) and
Pneumothorax (where they fall below it). No system passes the gate (§5), so DESIGN §11 allows no
per-category localization wording.

## 4. Holm families (pool-confirm)

### 4.1 Family L (key secondary localization; m = 7)

| Contrast | Point [95% CI] | p (Holm) | Credit |
|---|---|---|---|
| ΔPG K-ENS2 | +0.093 [0.054, 0.131] | 0.0035 | **yes** (seeds +0.093 / +0.094 / +0.093) |
| ΔPG C2 | +0.101 [0.063, 0.138] | 0.0035 | **yes** (seeds +0.089 / +0.111 / +0.102) |
| ΔPG C1 | −0.124 [−0.163, −0.085] | 0.0035 | no (wrong direction) |
| ΔPG G1 T-phrase | −0.405 [−0.442, −0.365] | 0.0035 | no (wrong direction) |
| ΔPG G1-cls | −0.298 [−0.346, −0.250] | 0.0035 | no (wrong direction) |
| ΔRecall@0.25 G-FUSE | −0.412 [−0.452, −0.371] | 0.0035 | no (wrong direction) |
| ΔRecall@0.25 K-ENS2 | −0.229 [−0.263, −0.196] | 0.0035 | no (wrong direction) |

Other ΔRecall@0.25 (descriptive, not in family L):
- G1: −0.605
- C2: −0.149
- C1: −0.332
- G1-cls: −0.470
- C4-lab: −0.479

All are below the prior.

### 4.2 Family M (masking)

| Model | RE [95% CI] | FF [95% CI] | RE blur | RE end-to-end | MDD RE / FF |
|---|---|---|---|---|---|
| G-FUSE | **0.053 [0.046, 0.060]** | **0.023 [0.017, 0.029]** | 0.045 [0.038, 0.052] | 0.091 [0.081, 0.103] | 0.010 / 0.008 |
| G1 | −0.000 [−0.002, 0.001] (Holm p 0.437) | 0.004 [0.003, 0.006] | 0.000 [−0.001, 0.002] | 0.016 [0.011, 0.021] | 0.002 / 0.002 |
| K-ENS2 | **0.134 [0.121, 0.148]** | **0.149 [0.135, 0.164]** | 0.128 [0.115, 0.143] | — | 0.018 / 0.019 |
| C2 | 0.141 [0.128, 0.155] | 0.146 [0.132, 0.161] | — | — | 0.019 / 0.019 |
| C1 | 0.126 [0.113, 0.140] | 0.142 [0.129, 0.156] | — | — | 0.018 / 0.018 |

Family M contains the G-FUSE, K-ENS2 and G1 rows. All are credited except G1 RE. The C2 and C1
rows are descriptive.

OI levels (A-E3-1 chain), phrase units:
- level 1: 674
- level 3: 5
- excluded (level 4): 88

Category units: 652 / 4 / 89.

G-FUSE therefore uses the annotated region: masking it lowers the teacher-forced phrase likelihood
more than an intensity-matched control mask does. G-FUSE's own map is also faithful to a small
degree. G1 shows no region use.

### 4.3 Family C (model contrasts, PG)

| Contrast | Point [95% CI] | p (Holm) |
|---|---|---|
| G-FUSE − G1 | +0.086 [0.058, 0.117] | 0.0015 |
| G-FUSE − C2 | −0.431 [−0.470, −0.394] | 0.0015 |
| K-ENS2 − G1-cls | +0.391 [0.356, 0.428] | 0.0015 |

Fusing the CNN tokens into the generator improves pointing over G1, but G-FUSE stays far below the
CNN classifier it fuses.

### 4.4 Family B (A-E4-4 border-robust secondary)

The outer 10% band is set to zero for every map and for the prior. This was committed before any
confirm access.

| Contrast | Point [95% CI] | p (Holm) | Credit |
|---|---|---|---|
| ΔPG G-FUSE T-phrase | −0.282 [−0.323, −0.238] | 0.0025 | no |
| ΔPG G1 T-phrase | −0.324 [−0.365, −0.283] | 0.0025 | no |
| ΔPG G1-cls | −0.224 [−0.273, −0.173] | 0.0025 | no |
| ΔPG C4-lab | −0.176 [−0.226, −0.126] | 0.0025 | no |
| ΔPG K-ENS2 | +0.098 [0.059, 0.136] | 0.0025 | **yes** |

Removing the border band raises G-FUSE PG (0.159 → 0.196) but not to the prior. The border
artefact seen on dev (POOL_DEV_FINDINGS.md) does not explain the primary result.

## 5. Completion gate "localizes findings" (DESIGN §11; pool-confirm)

| System | L-a ΔPG | L-b ΔRecall@0.25 | L-c RE | L-d FF | Pass |
|---|---|---|---|---|---|
| G-FUSE | ✗ (−0.318) | ✗ (−0.412) | ✓ (0.053) | ✓ (0.023) | **fail** |
| K-ENS2 | ✓ (+0.093) | ✗ (−0.229) | ✓ (0.134) | ✓ (0.149) | **fail** |
| G1 | ✗ (−0.405) | ✗ (−0.605) | ✗ (−0.000) | ✓ (0.004) | **fail** |

L-e (descriptive) is in §6. No system earns the "localizes findings" claim. G1 and G-ENC already
lost "grounded" through Exp 3. G-FUSE cannot reach "grounded" here (DESIGN §11).

K-ENS2 points above the prior and uses the region causally. Its thresholded boxes, however, overlap
the annotation less often than the prior's box does (L-b).

## 6. Report correctness on the same cases (L-e, descriptive)

| Generator | MS-CXR category recall (C0) | CheXbert micro-F1-14 vs official | RadGraph F1 | GFR binary | GFR continuous |
|---|---|---|---|---|---|
| G-FUSE | 0.332 [0.295, 0.369] | 0.414 | 0.210 | 0.015 [0.007, 0.024] | 0.040 [0.027, 0.054] |
| G1 seed 20261015 | 0.177 [0.149, 0.205] | 0.308 | 0.125 | 0.004 [0.000, 0.009] | 0.011 [0.004, 0.019] |
| G1 seed 20261016 | 0.130 [0.105, 0.157] | 0.232 | 0.126 | 0.001 [0.000, 0.004] | 0.003 [0.000, 0.007] |
| G1 seed 20261017 | 0.179 [0.150, 0.206] | 0.349 | 0.159 | 0.001 [0.000, 0.004] | 0.003 [0.000, 0.007] |

GREEN (local model; G-FUSE only per R3): mean 0.186 over 699 images.

G-FUSE finding loss when the region is masked:
- OR: 0.449 [0.384, 0.512], n = 247
- OI: 0.197 [0.145, 0.251], n = 208

GFR is the share of pairs that are correct, localized and causal. It is 1.5% for G-FUSE and below
0.5% for G1.

## 7. Test part (descriptive only; DESIGN §11) — PENDING

To be filled from `scripts/exp4_analysis.py --part test` (family T, no gate):
- G-ENC (test only, RAD-DINO);
- K-RAD and K-ENS3;
- the pool models on 164 images.

Settings are frozen from dev and the addendum. The test part is cardiomegaly-heavy, so it supports
descriptive statements only.

## 8. Accesses and checks

- Pool ledger (`experiments/exp4_holdout_access_log.csv`, local):
  - dev: 18 of 18 planned;
  - confirm: 19 rows = 18 planned + 1 repeat (D-E4-5; the interrupted G1 seed 20261015 run, no
    result read).
- Test ledger (guard, `count_test_accesses(experiment="experiment4")`): **PENDING**, 21 planned.
  The D-E4-6 pause caused no repeat.
- Confirm sanity checks:
  - every repeat invocation was bit-identical (classifiers) or had max abs diff 0.0
    (generators);
  - peak VRAM was ≤ 10,453 MiB, under the 12,288 MiB cap;
  - the RAD-DINO crop exclusions do not apply on confirm.

## 9. Budget (GPU, from run records)

| Stage | Records | GPU-h |
|---|---:|---:|
| valsyn (val only, rehearsal) | 11 | 5.46 |
| pool-dev | 15 | 1.89 |
| pool-confirm | 16 | 8.70 (+ the interrupted G1 run, not recorded) |
| test part | — | PENDING |

## 10. Limitations

- The pointing-game unit is a single phrase or category box. The prior is strong for cardiomegaly
  (0.90), which compresses ΔPG for that category.
- Generator maps are gradient × activation on EVA tokens (16×16), which is coarser than the
  classifier Grad-CAM (7×7 upsampled). On dev the maps peaked at the image border; this was
  addressed by family B.
- OI excluded 88 of 767 phrase units (no intensity-matched control). RE and FF cover the rest.
- Exploratory attribution methods were dropped by A-E4-5.
- One G-FUSE seed only.

## 11. Source files

- `results/experiment4/pool_confirm_summary.json`: confirm aggregates (frozen settings, freeze
  commit afe9b27).
- `results/experiment4/pool_dev_summary.json`, `mdd.json`, `mdd_addendum.json`,
  `manifest_summary.json`, `roundtrip_check_val.json`.
- Test summary: PENDING.
