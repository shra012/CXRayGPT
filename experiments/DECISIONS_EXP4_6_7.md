# Decisions for Experiments 4, 6 and 7

One sheet. Each row has a recommended default. Write `ok` to accept, or your choice. Source tables:
`experiment4/DESIGN_DRAFT.md` §16, `experiment6/DESIGN_DRAFT.md` §14, `experiment7/DESIGN_DRAFT.md` §13.

**User decision 2026-11-18: "accept all defaults" for Experiments 4, 6 and 7.**

## Experiment 4: localization on MS-CXR (about 13 GPU-h, ceiling 20)

| ID | Decision | Recommended default | Your answer |
|---|---|---|---|
| **D1** | Eligible systems: G-FUSE (primary generator), G1 ×3, K-ENS2 ×3 (primary classifier), C1/C2/G1-cls/C4-lab secondary; G-ENC/K-ENS3/K-RAD excluded from the pool, test part only | **as listed**; RAD-DINO systems secondary on the test part, never pooled | ok (default) |
| **D2** | Pool split: (a) 20% subject-level pool-dev + 80% confirm; (b) no dev, everything fixed a priori (*t* = 0.5, prior from MS-CXR test part, MDD a priori); (c) tune on Chest ImaGenome val only | **(a)** | ok (default) |
| **D3** | Use the 164-image MS-CXR test part (21 logged test accesses; only clean set for G-ENC) | **yes**, secondary family T | ok (default) |
| **D4** | Generator target: T-phrase (MS-CXR phrase, teacher-forced) primary; T-own (own asserted sentence) secondary | **as listed** | ok (default) |
| **D5** | Attribution: gradient × activation / Grad-CAM primary for all models; Chefer attention explainability exploratory; no IG | **as listed** | ok (default) |
| **D6** | Primary endpoint ΔPG G-FUSE vs category prior; gate L-a..L-d with ΔPG ≥ 0.05 | **as listed** | ok (default) |
| **D7** | Masking mode for generators: decoupled primary, end-to-end secondary; mean fill primary, blur sensitivity | **as listed** (consistent with Exp 3) | ok (default) |
| **D8** | GREEN on pool C0 reports (G-FUSE + G1 s20261015, +5.4 GPU-h) or CheXbert/RadGraph only | **GREEN on**, drop first if over ceiling (R3) | ok (default) |
| **D9** | Download Chest ImaGenome (silver val proxy for MDD/thresholds; secondary val analysis). Not present locally. VinDr-CXR also absent | **defer** both (D2 = a makes it unnecessary; VinDr to Exp 7) | ok (default) |
| **D10** | Plan step 2 region output: (a) post-hoc heatmap + boxes + deterministic side/zone statement, no training; (b) train a box/heatmap head on Chest ImaGenome silver boxes (locked train) | **(a)**; (b) as a later, separately pre-registered follow-up | ok (default) |
| **D11** | GPU ceiling | **20 GPU-h** | ok (default) |
| **D12** | Follow-up Exp 3-style audit of G-FUSE so "grounded" can be evaluated for a clean system | **decide after Exp 4 confirm**; not budgeted here | ok (default) |

## Experiment 6: uncertainty and selective reporting (about 21-24 GPU-h, ceiling 30)

| ID | Decision | Recommended default | Alternatives | Your answer |
|---|---|---|---|---|
| D1 | Development set | D = the 3,730 existing G-ENC val outputs, 50/50 patient split into D-fit / D-cal | full val (+7,488 studies, ~+12 GPU-h); official-validate only (1,583) | ok (default) |
| D2 | Primary outcome | E1: ≥ 1 CheXbert FA/OM on 12 pathology labels | E1-count; E-GREEN; include Support Devices | ok (default) |
| D3 | GREEN scope | D-cal + test B2 subset (1,011), ≈ 9.4 GPU-h | full test (+6.3 h); none (lose V4 fallback) | ok (default) |
| D4 | Self-consistency | K = 5, T = 0.7, top-p 0.95, on D and test | K = 3; off (−7.5 h) | ok (default) |
| D5 | Perturbation signals | U6a `NONE` prompt + U6b mild TTA | U6a only; neither | ok (default) |
| D6 | Risk model | L2 logistic, ≤ 8 features, Platt on D-cal | isotonic; gradient boosting (more optimism) | ok (default) |
| D7 | Primary endpoint | ΔAURC(E1) R − B-best | ΔAUROC; error at 90% coverage | ok (default) |
| D8 | Thresholds | τ_A: selective risk ≤ 0.5 × overall; τ_X: 90% coverage | fixed coverages only (80/90) | ok (default) |
| D9 | ReXVal acceptance | τ_b ≥ 0.30 with CI > 0 (50 clusters), fallback order E1 → GREEN → "disagreement" wording | τ_b ≥ 0.40 (stricter) | ok (default) |
| D10 | ReXVal / test-split overlap | log one guarded access, report the overlap count, no tuning on ReXVal | treat as external, no log entry | ok (default) |
| D11 | G1 comparison | yes, cheap signals only (no U5/U6/GREEN) | off (−1 access) | ok (default) |
| D12 | Optional downloads | ReXVal only | + RadNLI (no local radiology NLI model; would need one), + ReXErr | ok (default) |
| D13 | GPU ceiling | 30 GPU-h, stop-for-decision rule | 25 / 40 | ok (default) |

## Experiment 7: external, subgroups, robustness (about 42-48 GPU-h, ceiling 50)

| ID | Decision | Recommended default | Your answer |
|---|---|---|---|
| **D1** | External datasets and download order | **1 IU X-ray** (public, ≈ 1.3 GB; images + original reports), **2 CheXpert test** (AIMI registration, small, radiologist consensus), **3 VinDr-CXR test only** (PhysioNet DUA, ≈ 30–40 GB). **CheXpert Plus: skip** (contaminated for G-ENC/K-ENS3, likely LLaVA-Rad; very large) | ok (default) |
| **D2** | MIMIC-IV `patients` table for S7/S8 | **Yes**: sign the MIMIC-IV DUA, download `hosp/patients.csv.gz` only. If not available at freeze, S7/S8 stay pre-registered as conditional and are run later only by a dated amendment logged before their access. Race: not included | ok (default) |
| **D3** | Primary comparison | **G-ENC − G1, CheXbert micro-F1-14, IU X-ray** (fallback: CheXpert test) | ok (default) |
| **D4** | LLaVA-Rad scope | all three external sets (yes); robustness reduced set R-ext (yes, first to drop) | ok (default) |
| **D5** | Subgroup family | S = interactions S1–S6 (+S7, S8) × {G-ENC micro-F1, K-ENS3 AUROC}; S-gap separate | ok (default) |
| **D6** | Portable definition | within AP: portable vs non-portable (procedure description) | ok (default) |
| **D7** | Robustness levels | 6 families; R1–R5 at val SSIM 0.95 / 0.85 / 0.70 (model-free); rotation 5/10/15°; end-to-end primary | ok (default) |
| **D8** | IU reference text | original FINDINGS + IMPRESSION; GILBERT-cleaned as sensitivity | ok (default) |
| **D9** | GPU ceiling | 50 GPU-h | ok (default) |
| **D10** | G0a released XRayGPT | exclude (trained on OpenI; CheXpert/VinDr add little) | ok (default) |
| **D11** | VinDr boxes for an Exp-3-style occlusion probe of G-ENC (MS-CXR is contaminated for RAD-DINO; VinDr is not) | defer to Exp 4 planning; not in Exp 7 | ok (default) |
| **D12** | LLaVA-Rad dataset table check (VERIFY cells, §3) | do before freeze; contaminated cells become descriptive | ok (default) |

## Downloads (status 2026-11-18)

| Data | For | Status | Who |
|---|---|---|---|
| MIMIC-IV 3.1 `hosp/patients.csv.gz` | Exp 7 age/sex | **downloaded** (`data/external/mimic-iv-3.1/`) | done |
| IU X-ray (Open-i) images + reports | Exp 7 primary external | **downloaded** from the Hugging Face mirror `ykumards/open-i` (official NLM link is broken): 3,851 reports, 3,689 with a frontal image, 2.0 GB, SHA256SUMS recorded (`data/external/iu-xray-hf/`) | done |
| ReXVal 1.0.0 | Exp 6 error-definition check | **downloaded** via PhysioNet AWS access point (5 files, SHA256SUMS verified), `data/external/rexval-dataset-1.0.0/` | done |
| VinDr-CXR 1.0.0 (test only) | Exp 7 external | **downloaded** via PhysioNet AWS access point: test (3,000 DICOMs, 33.5 GB) + annotations, 3,004 files, SHA256 verified | done |
| RadNLI 1.0.0 | Exp 6 optional (off by default) | blocked (403); only if D12 changes | user signs |
| CheXpert test set | Exp 7 external | labels **downloaded** (500 studies, public GitHub repo); images pending: Stanford AIMI CheXlocalize download | user downloads |
| Chest ImaGenome | Exp 4 optional (deferred) | not needed with the defaults | none |

