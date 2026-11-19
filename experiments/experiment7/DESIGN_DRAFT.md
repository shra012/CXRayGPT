# Experiment 7: external validation, subgroups and robustness (design draft)

Status: **DRAFT, 2026-11-18.** Docs only. No Experiment 7 code exists, no Experiment 7 model
output has been produced or seen, nothing ran on the GPU, and no test-split metric was computed.
The only data touched while drafting were **aggregate counts**: subgroup sizes per split from
the locked manifest joined to the MIMIC-CXR-JPG metadata (view, procedure description, lateral,
No Finding, report-target source, MS-CXR membership, per-label positive counts), computed on the
CPU. No MIMIC text or row-level data appears here. External datasets were checked by listing
and size only.

Items marked **[USER Dn]** need a decision before the freeze (§13). Everything else is a
proposal that becomes binding when this draft is promoted to `DESIGN.md` and committed, with
`ANALYSIS_FREEZE.json`, before any Experiment 7 test or external access.

Inherits, unchanged:
- `experiments/experiment1/EVALUATION_PROTOCOL.md` (FROZEN): units (§2), data-use rules (§3),
  reference standards (§4), statistics (§6), and the **subgroup table in §7, which already
  declares the Experiment 7 subgroup family as one Holm family**.
- Experiment 2 / 2b decoding and scoring settings: greedy, 160 new tokens, bf16 batch 40 (P7),
  continuous loop (P8), VRAM stop rule 14,848 MiB (P6(8), P11). The scorer code is the 2b test
  commit. LLaVA-Rad uses the Exp 2 P5 settings (model-card findings query, fp16, HF loop).
- Experiment 3 perturbation code (`xraybench/perturbations.py`) and its seeding rule.

Experiment 7 amendments are numbered **A-E7-n**, deviations **D-E7-n**
(`experiments/experiment7/DEVIATIONS.md`, created at freeze). No frozen file of another
experiment is edited.

## 0. Question and what is at stake

Experiments 2b and 3 established, on the MIMIC test split only:
- **G-ENC** (RAD-DINO 145 tokens → MLP → Vicuna_Radiology + LoRA, C2-lab injected labels):
  CheXbert micro-F1-14 0.481, +0.174 over the Exp 2 system G1, −0.081 behind LLaVA-Rad;
  image-dependent (IDI 0.159) but not "visually grounded".
- **K-ENS3** (C2 + C1 + K-RAD ensemble): macro-AUROC-9 0.799, +0.011 over C2.

Open questions:
1. **External validity.** Do these numbers, and the G-ENC − G1 and G-ENC − LLaVA-Rad
   contrasts, hold on data from another hospital, country and acquisition mix?
2. **Subgroups.** The test split is 71% AP (2,117 / 2,986), mostly portable inpatient films.
   Is the performance carried by one acquisition type or by abnormal studies?
3. **Robustness.** How fast does each system degrade under graded image corruption (noise,
   blur, compression, resolution, contrast, rotation)? Exp 3 measured causal probes (blank,
   noise replacement, swap, occlusion), not graded severity curves.

Claims controlled: "generalises to external data" (only for datasets that are clean for the
system, §3), "performance is consistent across view / setting / normal-abnormal / sex / age",
and "robust to <corruption> up to severity k". Without a passing result these claims are
removed; the paper then states the measured gap.

## 1. Systems

| Code | System | Role | Needs on external images |
|---|---|---|---|
| **G-ENC** | Exp 2b R\*, ckpt100, one seed (D-2b-2) | primary report system | RAD-DINO cache; C2 labels for the prompt (full C2 seed 20261015, as on val) |
| **K-ENS3** | Exp 2b K\* (C2 + C1 + K-RAD) | primary classifier | C1, C2, K-RAD inference; val-frozen thresholds and calibration |
| **G1** | Exp 2 system, seed 20261015 | comparator for "does the 2b gain transfer" | EVA/Q-Former cache; C4-lab labels |
| **LLaVA-Rad** | EXT, inference only | external reference | own encoder; 7.45 s/study, 14.3 GB (Exp 2 measured) |
| L\* | G3-C2lab, labels only | descriptive: image-path contribution externally | C2 labels only |
| C2, C1 | CNN baselines | descriptive; components of K-ENS3 | — |
| G0a | released XRayGPT | **excluded by default [USER D10]**: trained on OpenI (= IU X-ray) | — |

No model is retrained, fine-tuned, re-thresholded or recalibrated on external data. Thresholds
and calibration maps are the val-frozen Exp 2b ones.

## 2. External datasets

### 2.1 Inventory and access status (checked 2026-11-18, listing and size only)

| Dataset | Content | Reference | Licence / access | Local? | Size to download |
|---|---|---|---|---|---|
| **IU X-ray (Open-i, NLM)** | 3,955 reports, 7,470 images (frontal + lateral), Indiana network, mostly outpatient PA | report text (FINDINGS / IMPRESSION) → CheXbert labels; MeSH tags | public; NLM Open-i terms (redistributed under CC BY-NC-ND 4.0; verify) | **Partial: only `openl_preprossed_annotations.json` (6,423 image–caption records, XRayGPT's stage-2 summaries; no images, no original reports). Not usable as a reference.** | PNG archive ≈ 1.3 GB + report XML ≈ 10 MB |
| **CheXpert test** (Stanford AIMI) | 500 studies / 500 patients, 668 images | consensus of 5 board-certified radiologists, our 14 observations | Stanford Research Use Agreement (AIMI); free registration | no | < 1 GB (verify) |
| **VinDr-CXR test** (PhysioNet) | 3,000 images, Vietnam, adult, mostly PA | consensus of 5 radiologists; 22 local labels with boxes + 6 global labels | PhysioNet credentialed + DUA (user is credentialed; sign the project DUA) | no | DICOM, test subset ≈ 30–40 GB (est.; full release ≈ 200 GB) |
| CheXpert Plus | 223,228 image–report pairs, 64,725 patients (= CheXpert train/valid images) | report text | Stanford Research Use Agreement | no | hundreds of GB; chunked |
| MIMIC-IV `hosp/patients` | `gender`, `anchor_age`, `anchor_year` per `subject_id` | for S7 sex / S8 age | PhysioNet credentialed, **separate MIMIC-IV DUA** | **no** (a 111-row demo-sized table exists in an unrelated repo; not usable) | `patients.csv.gz` ≈ 3 MB |

Not considered: NIH ChestX-ray14, PadChest, BRAX (all in RAD-DINO pre-training, §3); MIMIC-
derived sets (not external).

### 2.2 Label mapping to our 14 labels

- **IU X-ray:** CheXbert (same revision, U-Zero) on the original FINDINGS + IMPRESSION text →
  14 labels, exactly as `target_original` on MIMIC. Sanity check only (not an endpoint):
  Cohen's κ against MeSH-derived labels where a MeSH term maps unambiguously.
- **CheXpert test:** same 14 observation names; consensus labels are binary. Direct.
- **VinDr-CXR** (fixed now; hierarchy rule: a parent is positive if any mapped child is):

| Ours | VinDr source labels | Note |
|---|---|---|
| Atelectasis | Atelectasis | direct |
| Cardiomegaly | Cardiomegaly | direct |
| Consolidation | Consolidation | direct |
| Edema | Edema | direct, rare |
| Pleural Effusion | Pleural effusion | direct |
| Pneumothorax | Pneumothorax | direct |
| Pneumonia | Pneumonia (global) | direct |
| No Finding | No finding (global) | direct |
| Lung Lesion | Nodule/Mass, Lung cavity, Lung cyst, Lung tumor (global) | union |
| Lung Opacity | Lung Opacity, Infiltration, ILD, Pulmonary fibrosis + children (Consolidation, Atelectasis, Edema, Pneumonia, Lung Lesion) | CheXpert hierarchy |
| Fracture | Rib fracture, Clavicle fracture | union |
| Pleural Other | Pleural thickening | approximate |
| Enlarged Cardiomediastinum | Aortic enlargement, Mediastinal shift | **approximate; descriptive only** |
| Support Devices | — | not annotated → **excluded** (VinDr macro-AUROC over 8 labels) |

- Per protocol §7: a label with < 30 positives in a dataset is reported as counts only and
  dropped from that dataset's macro average. The label set per dataset is fixed from label
  counts at the build (counts only, no model output), before any inference.

### 2.3 Report-section compatibility

| Dataset | Reference text | Model output | Mismatch handling |
|---|---|---|---|
| MIMIC test | findings + impression (`target_original` for CheXbert) | G-ENC/G1: findings+impression style; LLaVA-Rad: findings only | as Exp 2b (declared) |
| IU X-ray | original FINDINGS + IMPRESSION; `XXXX` de-identification tokens kept; studies with both sections empty excluded | same | **[USER D8]** original text (default) vs a GILBERT-cleaned variant (sensitivity) |
| CheXpert test, VinDr | none (labels only) | generated text → CheXbert → 14 labels | report quality = label F1 vs radiologist labels; no RadGraph |

Input rule on every external set = MIMIC condition B: one frontal image per study (PA > AP,
lowest file name tiebreak). VinDr DICOM → 8-bit by the DICOM VOI LUT (window centre/width;
MONOCHROME1 inverted), resized to 1,024 px long side as the MIMIC JPGs; IU PNG resized the same
way. The conversion is fixed before inference and hashed.

## 3. Contamination: system × dataset

Sources: `experiments/experiment2/CONTAMINATION.md`, `experiments/experiment2b/ENCODER_OPTIONS.md`
§2.1 (RAD-DINO image list: MIMIC 368,960 (100% official train), **CheXpert 223,648, NIH 112,120,
PadChest 136,787, BRAX 41,260**). 223,648 = CheXpert train 223,414 + valid 234 exactly, so the
CheXpert **test** set is not in it.

| System (component) | MIMIC test | IU X-ray | CheXpert test | VinDr-CXR test | CheXpert Plus |
|---|---|---|---|---|---|
| G-ENC: RAD-DINO (image SSL) | clean (verified) | clean (not listed) | clean (train+valid only) | clean (not listed) | **CONTAMINATED (all images)** |
| G-ENC: Vicuna_Radiology (text) | clean (0% 12-gram) | **UNVERIFIED** → 12-gram check vs IU reports (§12) | n/a (no text) | n/a | unverified |
| G-ENC: C2 labels, generator LoRA | clean | clean | clean | clean | clean |
| K-ENS3 (K-RAD via RAD-DINO; C1, C2) | clean | clean | clean | clean | **CONTAMINATED** |
| G1 (EVA, Q-Former, MiniGPT-4 proj, C4-lab) | clean | clean (Vicuna caveat as above) | clean | clean | clean |
| LLaVA-Rad (CXR-697K, 7 public sets + private) | clean (paper) | **VERIFY**: if Open-i is listed, contaminated (no official split) | **VERIFY**: clean if only CheXpert train used | **VERIFY**: clean if only VinDr train used | likely CONTAMINATED |
| G0a released XRayGPT | clean | **CONTAMINATED** (stage 2 on 3,403 OpenI summaries) | clean | clean | clean |
| CheXbert (scorer) | — | out of domain (fine) | not used for reference | not used for reference | **trained on CheXpert reports** |

Rules:
- A contaminated cell is reported as a descriptive row, flagged, outside every Holm family.
- **CheXpert Plus is contaminated for both primary systems → not used by default [USER D1].**
- LLaVA-Rad cells marked VERIFY are resolved from the LLaVA-Rad paper's dataset table before
  the freeze and recorded in `experiments/experiment7/CONTAMINATION_E7.md`. If LLaVA-Rad saw
  IU X-ray, every G-ENC − LLaVA-Rad contrast on IU becomes descriptive.
- Local checks (CPU): RAD-DINO `training_images.csv` file names vs the IU / VinDr / CheXpert-test
  file lists (expected 0 matches); verbatim 12-gram overlap between the local Vicuna_Radiology
  radiology-conversation sample and IU reports (same method as Exp 2; IU is public, but only
  rates are recorded).

## 4. Subgroups on the MIMIC test split

Every subgroup analysis reads **existing** per-study test outputs (Exp 2 / 2b Phase 7 files).
No new inference, but each is a **new test analysis**: pre-registered here and logged as a test
access (§10). Sizes below are from the locked manifest (counts only).

| ID | Factor | Levels (test studies / patients) | Source | Protocol §7? |
|---|---|---|---|---|
| S1 | View | PA 869 / 203 vs AP 2,117 / 269 (AP AXIAL pooled with AP) | manifest | yes |
| S2 | Setting within AP | AP portable 1,765 / 253 vs AP non-portable ≈ 335 / ≈ 147 (17 AP with missing or placeholder description excluded) | metadata `PerformedProcedureStepDescription` contains "PORT" | **new (A-E7-1)** |
| S3 | Lateral in source study | yes 1,182 / 237 vs no 1,804 / 257 | manifest | yes |
| S4 | Normal vs abnormal | No Finding 521 / 172 vs any pathology 2,315; 150 with neither are excluded and counted | manifest labels (Support Devices not "abnormal") | yes |
| S5 | MS-CXR subjects | 1,725 / 96 vs 1,261 / 193 | holdout file | yes |
| S6 | Report-target source | fallback 293 / 125 vs sectioned 2,693 / 289 | manifest | yes |
| S7 | Sex | F vs M (expected ≈ 140 patients each) | MIMIC-IV `patients.gender` | **conditional on D2** |
| S8 | Age at study | < 60, 60–74, ≥ 75 (bands fixed now; age = `anchor_age` + study year − `anchor_year`, capped 91) | MIMIC-IV | **conditional on D2** |
| V1 | Val source (val only) | official validate 1,583 / 483 vs carve-out 9,635 / 3,113 | manifest | yes; descriptive (val) |

Notes:
- **View and setting are nearly collinear**: 1,765 of 1,771 portable studies are AP; only 6 PA
  are portable. S2 is therefore defined *within AP*, so it separates setting from view.
- Label sufficiency (≥ 30 positives per label for macro-AUROC-9, protocol §7): every level
  passes except S6 fallback (No Finding 16 positives) and S2 AP non-portable (Consolidation,
  Pneumonia < 30). There the AUROC endpoint uses the labels with ≥ 30 positives in **both**
  levels of the factor (fixed now from these counts); the full-9 value is descriptive.
- S4: macro-AUROC is undefined inside the normal level. S4 endpoints are report metrics and,
  for classifiers, the per-level false-positive rate (normals) and miss rate (abnormals) at the
  val-frozen thresholds.
- Race/ethnicity (MIMIC-IV `admissions.race`) is **not** included by default [USER D2].
- Val (official-validate stratum only, to avoid RAD-DINO carve-out optimism) gives the same
  subgroup estimates for development and for the interaction MDD (§8). No subgroup threshold or
  model choice is made from them.

## 5. Robustness curves

Graded, deterministic corruptions (seed = hash(seed 20261015, study_id, family, level)), applied
to the stored 1,024 px image before each model's own preprocessing.

| Family | Parameter | Levels |
|---|---|---|
| R1 Gaussian noise | additive σ (grey levels) | 3 levels, SSIM-calibrated |
| R2 Gaussian blur | σ (px at 1,024) | 3, SSIM-calibrated |
| R3 JPEG re-compression | quality q | 3, SSIM-calibrated |
| R4 Resolution | down-sample to long side s, up-sample back | 3, SSIM-calibrated |
| R5 Contrast | gamma γ (> 1 and < 1 pooled by |log γ|) | 3, SSIM-calibrated |
| R6 Rotation | degrees (sign seeded) | 5°, 10°, 15° (fixed) |

- **Val selection, model-free [USER D7]:** for R1–R5 the levels are those giving mean SSIM
  0.95, 0.85 and 0.70 to the original on `audit_val` (500 studies), found by bisection on the
  CPU. No model output enters the choice, so no system is favoured.
- **Val sweep (development, descriptive):** all systems on `audit_val` over a denser grid (5
  levels per family) to show curve shape, pipeline sanity and the noise floor (C0r, as Exp 3).
- **Test (confirmatory):** `audit_test` (the frozen Exp 3 set, 1,000 studies / 288 patients) at
  the 3 frozen levels per family = 18 conditions. Clean outputs (C0) are the Phase 7 files.
- **Mode:** end-to-end primary (C2 / C4-lab labels recomputed on the corrupted image, as
  deployed); decoupled (original labels in the prompt) exploratory for G-ENC only.
- **LLaVA-Rad** at 7.45 s/study is costly: reduced to R1, R2, R4 × levels 2 and 3 on a fixed
  300-patient-cluster subset of `audit_test` (≈ 1,000 → about 300 studies; fixed by patient hash)
  [USER D4].

## 6. Metrics

| Area | Primary | Secondary / descriptive |
|---|---|---|
| Reports with reference text (MIMIC, IU) | CheXbert micro-F1-14 (U-Zero) | macro-F1-14, micro-F1-5, precision, recall, RadGraph F1 (partial); GREEN off |
| Reports without text (CheXpert test, VinDr) | label micro-F1 over the dataset's label set, generated-report CheXbert labels vs radiologist labels | per-label F1, precision, recall |
| Classification | macro-AUROC-9 (CheXpert test, MIMIC subgroups); macro-AUROC-8 (VinDr, no Support Devices) | per-label AUROC, AUPRC with prevalence, macro-F1 at val thresholds |
| Calibration shift (K-ENS3, C1, C2) | ECE-15 and Brier per label, macro over labels | calibration-in-the-large (observed − mean predicted), calibration slope (logistic on logit p), sensitivity/specificity at val thresholds vs MIMIC test; reliability diagrams |
| Report "calibration" (G-ENC, LLaVA-Rad) | per-label assertion rate − reference prevalence | — |
| Transfer gap | external metric − MIMIC test metric, per system | difference in gaps between systems |
| Robustness | metric at each level; Δ from clean (paired, same studies) | retained performance = mean over levels of metric / clean; per-label flip rates vs C0r floor |

## 7. Primary comparison **[USER D3]**

Protocol §6 requires exactly one primary comparison at α = 0.05.

**Proposed P-E7: G-ENC − G1 (s20261015), CheXbert micro-F1-14 on IU X-ray** (external, has
reports, clean for both systems pending the Vicuna 12-gram check). It asks whether the Exp 2b
improvement transfers out of MIMIC. Alternative: G-ENC − LLaVA-Rad on IU (only if VERIFY gives
clean). Success: CI excludes 0 in favour of G-ENC. If the Vicuna check finds overlap ≥ 1% of IU
reports, P-E7 moves to the same contrast on CheXpert test (label F1 vs radiologists).

## 8. Statistics

- **Bootstrap.** B = 2000, seed 20261015, percentile 95% CIs, paired across systems.
  - MIMIC: patient cluster (protocol §6).
  - CheXpert test: patient = study.
  - IU X-ray: no patient IDs; study-level bootstrap, limitation stated.
  - VinDr: image level (one image per study, no patient IDs); limitation stated.
- **Subgroup interaction.** For factor F with levels a, b: Δ_a − Δ_b of the endpoint
  (single system: metric_a − metric_b; contrast: (G-ENC − LLaVA-Rad)_a − (…)_b). Patients with
  studies in both levels are resampled once and contribute to both levels in the same
  replicate. Two-sided bootstrap p as protocol §6. S8 (3 levels): ≥ 75 vs < 60 is the tested
  contrast; 60–74 descriptive.
- **Holm families (α = 0.05 within each).**
  - **S (protocol §7 subgroup family):** interaction for S1–S6 (+ S7, S8) × {G-ENC micro-F1-14,
    K-ENS3 macro-AUROC} (S4: G-ENC only) = 11 tests (15 with S7–S8).
  - **S-gap:** interaction of G-ENC − LLaVA-Rad micro-F1-14 for the same factors (6 / 8 tests).
  - **X-rep:** G-ENC − LLaVA-Rad on IU (if clean), CheXpert test, VinDr; G-ENC − G1 on CheXpert
    test and VinDr (≤ 5 tests).
  - **X-cls:** K-ENS3 − C2 macro-AUROC on CheXpert test and VinDr (2 tests).
  - **X-sec:** RadGraph F1 on IU, G-ENC − G1 and − LLaVA-Rad (2 tests).
  - **R:** per family R1–R6 at level 3, Δ-from-clean of G-ENC vs Δ-from-clean of G1 (6 tests);
    G-ENC vs LLaVA-Rad on the reduced subset (6 tests) as a separate family R-ext.
  - Descriptive (CIs, no test): calibration shift, transfer gaps, L\*, C1, C2, contaminated
    rows, val curves, per-level estimates.
- **MDD (before any access, written to `experiments/experiment7/mdd.json`).**
  - External: paired MDD at 80% power from n and the val inter-system correlation of per-study
    scores (official-validate stratum).
  - Interaction: SD of the interaction estimate from the val bootstrap (official validate),
    scaled by √(n_val / n_test) per level; reported beside each S result.
  - Expected order (protocol MDD × 1.2–1.6 for clustering, subgroup n ≈ 300–2,100): interactions
    smaller than ≈ 0.04–0.08 micro-F1 will not be detectable; such results read "not detectable",
    never "consistent".
- **Seeds.** G-ENC one seed (D-2b-2); G1 seed 20261015 to stay paired with Exp 2b. Bootstrap
  covers sampling only.

## 9. Firewall

- Nothing from an external set, a test subgroup or a test robustness result feeds back into any
  model, prompt, threshold, calibration map or later design.
- Each external dataset is a single-use test set: no pipeline debugging on its scores. Pipeline
  preflight = a 16-study check on MIMIC val plus a 20-image external **format** check (non-empty
  output, shapes, VRAM), whose outputs are not scored and are deleted.

## 10. Test-access plan

### 10.1 Precondition

Exp 2b and Exp 3 G-ACCESS passed (done). Committed before the first access: `DESIGN.md`,
`CONTAMINATION_E7.md`, `mdd.json`, subgroup assignment table (hash only; the table itself is
git-ignored), robustness condition manifests, external manifests and label maps (hashes), all
listed in `ANALYSIS_FREEZE.json`.

### 10.2 MIMIC test accesses (`experiments/test_access_log.csv`, experiment = `experiment7`)

| # | Access | Count |
|---|---|---:|
| T1–T6 | subgroup evaluation S1 … S6, one `evaluate --test-run` per factor over existing Phase 7 outputs (all systems) | 6 |
| T7–T8 | S7 sex, S8 age (only if D2 = yes; else not run and recorded) | 0–2 |
| T9 | robustness: corrupted `audit_test` images, RAD-DINO + EVA caches | 1 |
| T10–T13 | robustness: C2 (labels + K-ENS3 part), C1, K-RAD, C4-lab on corrupted images | 4 |
| T14 | robustness: G-ENC generation, all 18 conditions | 1 |
| T15 | robustness: G1 generation, all 18 conditions | 1 |
| T16 | robustness: LLaVA-Rad generation, reduced set (if D4 = yes) | 0–1 |
| T17 | robustness evaluation (one invocation, families R, R-ext) | 1 |
| | **Total** | **14–17** |

`count_test_accesses(experiment="experiment7")` must equal the frozen list before reporting
(G-ACCESS-7). An extra access is a deviation.

### 10.3 External accesses (`experiments/experiment7/external_access_log.csv`, new, same guard)

Per dataset (IU, CheXpert test, VinDr): image cache 1; classifier/label inference (C1, C2, K-RAD,
C4-lab) 4; generation G-ENC, G1, LLaVA-Rad, L\* 4; evaluation 1 = **10 per dataset, 30 total**.
Each runs once; no retry without a logged deviation. The guard (`xraybench`) is extended to the
external manifests before the freeze.

## 11. Compute plan (one RTX 3080 Ti Laptop 16 GB, one GPU job at a time)

Rates (measured): G-ENC 1.0 s/study (planning, Exp 3 arm E), G1 0.71, L\* 0.67, LLaVA-Rad 7.45
(fp16, b1, 14.3 GB peak), RAD-DINO cache 20 img/s, CNN 150 img/s, CheXbert 40 texts/s, RadGraph
8 texts/s. Thermal margin × 1.15.

| Block | Content | GPU-h central |
|---|---|---:|
| E1 IU X-ray (≈ 3,400 studies after exclusions; count at build) | caches 0.1; G-ENC 0.94; G1 0.67; L\* 0.63; LLaVA-Rad 7.0; CheXbert + RadGraph 0.5 | 9.8 |
| E2 CheXpert test (500) | G-ENC, G1, L\* 0.33; LLaVA-Rad 1.0; rest 0.05 | 1.4 |
| E3 VinDr test (3,000) | G-ENC 0.83; G1 0.6; L\* 0.56; LLaVA-Rad 6.2; rest 0.15 | 8.3 |
| R-val | `audit_val` 500 × 6 families × 5 levels: G-ENC 4.2, G1 3.0, caches/classifiers 0.4 | 7.6 |
| R-test | `audit_test` 1,000 × 18 conditions: G-ENC 5.0, G1 3.6, caches/classifiers 0.5, scoring 0.3 | 9.4 |
| R-ext | LLaVA-Rad 300 studies × 6 conditions (test) + 150 × 6 (val) | 5.6 |
| Subgroups | CPU only (existing outputs and scores) | 0 |
| **Total** | | **≈ 42 central / ≈ 48 planning** |

- Proposed ceiling **50 GPU-h [USER D9]**, about 2.5 days continuous.
- Reductions in order if a gate projects over: (1) drop R-ext (−5.6); (2) drop LLaVA-Rad on VinDr
  (−6.2; VinDr has no reports); (3) drop G1 from R-val (−3.0); (4) R-val 3 levels instead of 5.
- Disk: ≈ 45 GB downloads (VinDr dominates) + ≈ 10 GB caches; 290 GB free at last check.

## 12. Sanity checks (pipeline gates, not endpoints)

- External conversion: pixel statistics (mean/SD after resize) per dataset vs MIMIC val, logged.
- Corruption code: unit tests on synthetic images (SSIM monotone in level; level 0 = identity
  bit-exact; seeds reproducible).
- RAD-DINO list vs external file names: expected 0 matches.
- Vicuna_Radiology 12-gram overlap with IU reports: rate recorded; ≥ 1% triggers §7 fallback.
- Noise floor C0r (200 `audit_test` studies regenerated) reused from Exp 3 where identical.

## 13. Decisions needed from the user

| ID | Decision | Recommended default |
|---|---|---|
| **D1** | External datasets and download order | **1 IU X-ray** (public, ≈ 1.3 GB; images + original reports), **2 CheXpert test** (AIMI registration, small, radiologist consensus), **3 VinDr-CXR test only** (PhysioNet DUA, ≈ 30–40 GB). **CheXpert Plus: skip** (contaminated for G-ENC/K-ENS3, likely LLaVA-Rad; very large) |
| **D2** | MIMIC-IV `patients` table for S7/S8 | **Yes**: sign the MIMIC-IV DUA, download `hosp/patients.csv.gz` only. If not available at freeze, S7/S8 stay pre-registered as conditional and are run later only by a dated amendment logged before their access. Race: not included |
| **D3** | Primary comparison | **G-ENC − G1, CheXbert micro-F1-14, IU X-ray** (fallback: CheXpert test) |
| **D4** | LLaVA-Rad scope | all three external sets (yes); robustness reduced set R-ext (yes, first to drop) |
| **D5** | Subgroup family | S = interactions S1–S6 (+S7, S8) × {G-ENC micro-F1, K-ENS3 AUROC}; S-gap separate |
| **D6** | Portable definition | within AP: portable vs non-portable (procedure description) |
| **D7** | Robustness levels | 6 families; R1–R5 at val SSIM 0.95 / 0.85 / 0.70 (model-free); rotation 5/10/15°; end-to-end primary |
| **D8** | IU reference text | original FINDINGS + IMPRESSION; GILBERT-cleaned as sensitivity |
| **D9** | GPU ceiling | 50 GPU-h |
| **D10** | G0a released XRayGPT | exclude (trained on OpenI; CheXpert/VinDr add little) |
| **D11** | VinDr boxes for an Exp-3-style occlusion probe of G-ENC (MS-CXR is contaminated for RAD-DINO; VinDr is not) | defer to Exp 4 planning; not in Exp 7 |
| **D12** | LLaVA-Rad dataset table check (VERIFY cells, §3) | do before freeze; contaminated cells become descriptive |

## 14. Out of scope and limitations

- No clinical reader; external references are automated (CheXbert on IU) or expert labels
  without reports (CheXpert test, VinDr).
- One G-ENC seed; no seed variance in any CI.
- IU and VinDr lack patient IDs; study/image bootstrap may understate uncertainty.
- VinDr mapping is approximate for Lung Opacity, Pleural Other and Enlarged Cardiomediastinum;
  no Support Devices.
- Subgroups on 289 test patients: interactions below ≈ 0.04–0.08 are not detectable.
- Robustness corruptions are synthetic; they do not model real scanner or protocol shift.
- Fairness claims (sex, age) are limited to performance differences; no causal attribution.

## 15. Order of execution

1. **Now (CPU, docs):** this draft → user decisions D1–D12.
2. **User downloads:** IU X-ray, CheXpert test, VinDr-CXR test; MIMIC-IV `patients` (D2).
3. **CPU build:** external manifests and conversion; label maps and per-dataset label counts;
   contamination checks (§3, §12); MIMIC subgroup assignment table (git-ignored); MIMIC-IV join
   (aggregate coverage only); corruption code + tests; SSIM level selection on `audit_val`;
   guard extension; MDD from val.
4. **GPU val:** R-val sweep (descriptive), external pipeline preflight on MIMIC val + 20-image
   format checks.
5. **Analysis freeze:** `DESIGN.md`, `CONTAMINATION_E7.md`, `mdd.json`, manifests,
   `ANALYSIS_FREEZE.json` committed.
6. **Single-use runs:** subgroup accesses T1–T8 (CPU) → external E1–E3 → robustness test T9–T17.
7. **G-ACCESS-7**, results (`TEST_RESULTS.md`), report, `PROGRESS.md` update.

## Decisions recorded (2026-11-18)

User: "accept all defaults". D1-D12 take the recommended defaults in the decisions table above.
This draft becomes binding when promoted unchanged (plus this record) to `DESIGN.md`.

## Amendment A-E7-1 (2026-11-19, before any external access): CheXpert test → CheXpert validation (secondary)

- **Why:** the CheXpert test images (500 studies) could not be obtained: they are not on Stanford AIMI's
  Redivis (CheXlocalize holds only annotations and Grad-CAM maps; CheXpert Plus holds train + valid), and
  public sources disagree on whether they were ever released. The test labels alone (public GitHub
  `rajpurkarlab/cheXpert-test-set-labels`, 500 studies) are kept locally but unused.
- **Replacement (user decision 2026-11-19):** the CheXpert **validation** set from CheXpert Plus on Redivis
  (`aimi.chexpert_plus:5yyj:v1_0`, `png_valid`: 234 frontal/lateral PNGs, 200 studies; MD5 verified),
  with CheXpert Plus report-derived labels (`report_fixed.json`, all 234 images covered; SHA256 recorded).
  Reference = labels of the full report (analogous to MIMIC `target_original`).
- **Contamination:** RAD-DINO was pre-trained on CheXpert train **and valid** → G-ENC, K-ENS3 and K-RAD are
  contaminated on this set: **descriptive only**, no confirmatory contrast. Clean: G1, G0b, C1, C2
  (MIMIC-only training; EVA pre-trained on general web images). LLaVA-Rad: per D12 check.
- **Role:** secondary external set, below IU X-ray (primary, D3) and VinDr-CXR. The primary comparison
  G-ENC − G1 on IU X-ray is unchanged. Small (200 studies): interpreted with wide intervals.
- Access is single-use like the other external sets; nothing is selected on it.

## Decisions recorded (2026-11-19, before the freeze)

- **Robustness level 3 (D7 follow-up):** keep the model-free SSIM levels exactly as selected on
  `audit_val` (0.95 / 0.85 / 0.70), including blur L3 (σ ≈ 46 px) and resolution L3 (≈ 11 px), which
  effectively destroy the image. L3 is reported as a breakdown stress point; conclusions rest on L1–L2.
  (User, 2026-11-19.)
- **LLaVA-Rad on IU X-ray (D12):** the LLaVA-Rad paper states Open-I was held out, but its model card
  lists Open-I. Treated as contaminated: LLaVA-Rad IU results are descriptive only, no confirmatory
  contrast. VinDr-CXR stays clean for LLaVA-Rad; the primary G-ENC − G1 contrast on IU is unaffected.
  (User, 2026-11-19.)
- Numbering note: the CheXpert-validation amendment appended on 2026-11-19 is **A-E7-1b** (an A-E7-1
  already existed in this draft); `DEVIATIONS.md` uses that name.
