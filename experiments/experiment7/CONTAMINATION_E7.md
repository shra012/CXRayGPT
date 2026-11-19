# Experiment 7: contamination, system x external dataset (resolved before the freeze)

Status: 2026-11-18. Resolves the VERIFY / UNVERIFIED cells of `DESIGN.md` section 3 (D12). Local
checks: `scripts/exp7_build.py contamination` -> `build/contamination_checks.json` (aggregates only).

## Evidence

**RAD-DINO image list** (`microsoft/rad-dino@110cbc18` `training_images.csv`, sha256 `baab4b9b…db007`,
882,775 rows, downloaded to `data/external/rad-dino-list/`):
- Top-level sources: MIMIC 368,960; CheXpert 223,648; PadChest 136,787; NIH 112,120; BRAX 41,260. No other source.
- Open-i / IU-like paths (`CXR<n>_`, `IM-nnnn`, "openi", "indiana"): **0**. VinDr-like paths (32-hex `.dicom`, "vindr"): **0**.
- CheXpert paths are flat (`Chexpert/p<patient>_s<study>_view…`): patients 1-64,740 (train + valid; 234 rows in
  the valid range 64,541-64,740), **0 rows in the test patient range 64,741-65,240**.

**Vicuna_Radiology verbatim 12-gram overlap with IU references** (FINDINGS + IMPRESSION, 3,593 of 3,666 IU
reports have >= 12 words; same method as `experiments/experiment2/CONTAMINATION.md`):
- `Healthcare_Radiology_vicuna_conversational_sample.json` (28,914 records, 5.14 M distinct 12-grams): **0 / 3,593 (0.0%)**.
- `HealthCareMagic-100k_vicuna_conversational_sample.json` (112,165 records, 18.7 M distinct 12-grams): **0 / 3,593 (0.0%)**.
- Below the 1% threshold: the D3 primary comparison stays on IU (no fallback to CheXpert test).

**LLaVA-Rad** (D12):
- Paper (arXiv 2403.08002v5, Suppl. Table 4): encoder (BiomedCLIP-CXR) pre-training on CheXpert 190,999, BraX,
  CandidPTX, VinDR 15,000, JF Healthcare, MIMIC-CXR, PadChest, "using only the train split for pre-training the
  image encoder"; projector + LoRA stages on MIMIC-CXR train only. Open-I is described as "fully held out during
  model development" and used as an evaluation set (n = 2,163). The official CheXpert test set (500) and VinDr test
  set (3,000) are not mentioned; VinDr 15,000 = the size of the official VinDr train split.
- Model card data summary (`models_external/llava-rad/data_summary_card.md`, updated 24-Nov-2025) lists under
  "Image training data content": GPT-4/rule-processed MIMIC-CXR, **"Open-I dataset"**, CheXpert images and reports
  (CheXpert Plus DOI), and the private US-CXR set. This contradicts the paper on Open-I.
- Decision (conservative, D12 "contaminated cells become descriptive"): **IU is treated as CONTAMINATED for
  LLaVA-Rad**; CheXpert test and VinDr test are **clean** (train splits only, encoder stage only), with the residual
  caveat that the card does not restate splits.

## Resolved table

| System (component) | MIMIC test | IU X-ray | CheXpert test | VinDr-CXR test |
|---|---|---|---|---|
| G-ENC: RAD-DINO | clean | **clean** (0 matches) | **clean** (0 test-range patients) | **clean** (0 matches) |
| G-ENC: Vicuna_Radiology | clean | **clean** (0.0% 12-gram) | n/a | n/a |
| G-ENC: C2 labels, LoRA | clean | clean | clean | clean |
| K-ENS3 (K-RAD via RAD-DINO; C1, C2) | clean | clean | clean | clean |
| G1 (EVA, Q-Former, MiniGPT-4 proj, C4-lab; Vicuna) | clean | clean | clean | clean |
| LLaVA-Rad | clean (paper) | **CONTAMINATED (model card lists Open-I; paper says held out): descriptive** | clean (train split, encoder) | clean (train split, encoder) |
| G0a released XRayGPT | clean | CONTAMINATED (excluded, D10) | clean | clean |

Consequences (DESIGN.md sections 3, 7, 8):
- P-E7 (G-ENC - G1, micro-F1-14, IU) stays primary: both systems clean on IU.
- G-ENC - LLaVA-Rad on IU leaves the X-rep and X-sec Holm families and is reported as a flagged descriptive row.
  X-rep = G-ENC - LLaVA-Rad on CheXpert test and VinDr + G-ENC - G1 on CheXpert test and VinDr (4 tests);
  X-sec = RadGraph F1 on IU, G-ENC - G1 only (1 test); G-ENC - LLaVA-Rad RadGraph on IU descriptive.
- CheXbert (scorer) is out of domain on IU (fine) and is not the reference on CheXpert test / VinDr.

## Addendum 2026-11-19: CheXpert validation replaces CheXpert test (design amendment A-E7-1b)

| System | CheXpert valid |
|---|---|
| G-ENC (RAD-DINO pre-training includes CheXpert valid: 234 rows in patients 64,541-64,740) | **CONTAMINATED: descriptive** |
| K-ENS3, K-RAD (RAD-DINO) | **CONTAMINATED: descriptive** |
| G1, C1, C2, L* image-free | clean |
| LLaVA-Rad (paper: CheXpert train split for the encoder, valid-derived n = 63 for evaluation; card: CheXpert Plus images and reports, which include valid) | **treated as CONTAMINATED: descriptive** |

The CheXpert test column above is moot (images unavailable).
