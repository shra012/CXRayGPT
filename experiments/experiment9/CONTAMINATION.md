# Experiment 9: training-data contamination check for the four public report generators

Date: 2026-12-09. Status: pre-design evidence note (not a frozen document).

Scope: for LLaVA-Rad, CheXOne, MedGemma 1.5 4B, MAIRA-2 and (added 2026-12-09) UniRG-CXR, could the TRAINING data include
(a) our official MIMIC-CXR-JPG v2.1.0 test patients/studies (1,000-study `audit_test` set, drawn
from 2,986 test studies / 289 patients in the locked cohort), (b) our 164 MS-CXR images that lie
in the official test split (96 patients), (c) IU X-ray (Open-I), (d) the VinDr-CXR test split.

Method: public papers, model cards, repositories and data-release pages (quoted below with URLs),
plus ID-level overlap checks on local files. Only ID lists were compared; no model was run, no
test-split inference was done, and no row-level data is reproduced here (counts only).

## 1. Summary table

Labels: **clean** = developer states the data/split was held out, and local IDs agree where checkable;
**likely clean** = held out by stated split policy but not verifiable at ID level, or a residual
path exists; **contaminated** = the training data provably contains the items (count given);
**unknown** = no usable statement.

| Model | (a) MIMIC official test (audit set, 1,000) | (b) 164 MS-CXR test images | (c) IU X-ray | (d) VinDr-CXR test |
|---|---|---|---|---|
| LLaVA-Rad | **clean** (official split; release test = 289 patients) | **clean** (images are in official test; MS-CXR not used) | **likely clean** (paper: "fully held out"; 2025 data card lists Open-I, conflict) | **likely clean** (VinDr train only, encoder stage) |
| CheXOne | **likely clean** (official splits stated; residual paths via MIMIC-derived datasets) | **likely clean** (its 964 MS-CXR samples = exactly the MS-CXR phrases in official MIMIC *train*; local check) | **clean** (explicitly excluded) | **likely clean** (VinDr-CXR used in training; official split stated) |
| MedGemma 1.5 4B | **likely clean** for the 2,461 "MAIRA test set" cases (explicitly held out); **unknown** for official-test studies outside it | **likely clean** (MS-CXR not in training list); **unknown** via Chest ImaGenome boxes | **likely clean** (not listed; base model web data unknown) | **likely clean** (not listed) |
| MAIRA-2 | **contaminated, partial**: 117 / 1,000 audit studies have their image in MAIRA-2 training (MS-CXR phrase grounding); rest clean | **contaminated**: 117 / 164 images (68 / 96 patients) are in the MS-CXR v1.1.0 *train* fold; 47 images (28 patients) held out | **clean** (fully held out) | **clean** (VinDr not used) |
| UniRG-CXR | **likely clean** (trained on "the training splits of MIMIC-CXR"; ID lists not released) | **clean** (MS-CXR not used; images in official test) | **contaminated**: trained on all IU except the 590 ReXrank IU test studies; 3,076 / 3,666 of our Exp 7 IU studies are in its training data | **likely clean** (VinDr not mentioned) |

UniRG-CXR, CheXpert Plus (extra question): **likely clean** for the 200-study ReXrank CheXpert Plus
test set (official CheXpert Plus held-out split; the CheXpert Plus training split was used for
training). By the same split, our local CheXpert valid set is likely clean and the CheXpert test set
(not part of CheXpert Plus) is clean; neither is an Exp 9 set.

## 2. Local ID-level overlap checks (counts only)

Inputs: `data/ms-cxr/MS_CXR_Local_Alignment_v1.1.0.csv` (has a `split` column; 1,448 box rows,
1,160 unique image-phrase pairs, 1,047 images), the official `mimic-cxr-2.0.0-split.csv`, the
locked-cohort manifest and `experiments/experiment3/audit_sets/audit_test.csv` (git-ignored).

MS-CXR v1.1.0 fold x official MIMIC split, unique images:

| official split \ MS-CXR fold | train | val | test | total |
|---|---|---|---|---|
| train | 619 | 128 | 131 | 878 |
| validate | 1 | 0 | 4 | 5 |
| test | **117** | **27** | **20** | **164** |

Same table in unique image-phrase pairs: official test 136 / 29 / 24 (= 189); official train
678 / 140 / 146 (= 964); official validate 1 / 0 / 6 (= 7). MS-CXR fold totals: train 815,
val 169, test 176 phrase pairs (MAIRA-2 Table 1 reports 817 train / 176 test; the test number
matches exactly).

Our 164 MS-CXR official-test images (96 patients):
- MS-CXR train fold: 117 images, 68 patients, 136 phrases.
- MS-CXR val fold: 27 images, 18 patients, 29 phrases.
- MS-CXR test fold: 20 images, 10 patients, 24 phrases.
- The fold split is patient-level: no patient of the 164 has images in both the train fold and a held-out fold.
- Held-out (val + test fold): 47 images, 28 patients, 62 boxes.

Our 1,000-study `audit_test` set (288 patients; the 164 MS-CXR studies are inside it, same images):
- 117 audit studies are MS-CXR train-fold studies; their 68 patients account for 300 audit studies.
- 700 audit studies (220 patients) share no patient with an MS-CXR train-fold image.
- 684 / 1,000 audit studies have a Findings section in our section parse (relevant to MedGemma, below).

CheXOne cross-check: CheXOne Supplementary Table S3 lists "Phrase Grounding | MS-CXR | 964".
Locally, the number of MS-CXR image-phrase pairs whose image is in the **official MIMIC train split**
is exactly **964**. This is strong evidence that CheXOne split MS-CXR by the official MIMIC split, so
none of our 164 official-test MS-CXR images are in its MS-CXR training data.

UniRG-CXR IU check: the public ReXrank IU test list (`ReXRank_IUXray_test.json`,
https://github.com/rajpurkarlab/ReXrank, IU is public data, not PhysioNet) has 590 studies. All 590 are
in our local IU X-ray copy (3,851 studies) and in our Exp 7 IU evaluation set (3,666 studies). The
other 3,076 Exp 7 IU studies fall in the "rest" that UniRG-CXR trains on. IU has no patient IDs, so
patient-level overlap between the 590 and the training remainder cannot be ruled out.

Not checkable locally (no file on disk): the LLaVA-Rad MIMIC-CXR annotation JSONs, the Chest
ImaGenome and MIMIC-CXR-VQA split files, the CheXinstruct-v2 text release, and VinDr-CXR train IDs.
`data/cxr-pro` is not used by any of the four models.

## 3. Evidence per model

### LLaVA-Rad (microsoft/llava-rad; Nat. Commun. 2025; arXiv 2403.08002)
- PhysioNet release https://physionet.org/content/llava-rad-mimic-cxr-annotation/1.0.0/: "consists of
  three JSON files, corresponding to the train, validation, and test splits"; its statistics table is
  "across official MIMIC-CXR splits": test 289 patients, 3,041 studies, 3,403 AP/PA DICOMs, 2,461
  rule-based reports; train 63,169 patients. The 289 test patients equal our official test patients.
- Paper (https://arxiv.org/html/2403.08002v5): pre-training of the image encoder used 697,435 pairs
  (MIMIC-CXR 353,350; CheXpert 190,999; PadChest 89,540; BraX 19,309; CANDID-PTX 19,237; VinDr 15,000;
  JF Healthcare 10,000), adhering to "the original train/val/test splits provided by each contributing
  public dataset"; stages 2 and 3 use "only using MIMIC-CXR training data"; "the Open-I dataset was
  fully held out during model development". VinDr 15,000 = size of the VinDr-CXR train split.
- Conflict: the local model data card `models_external/llava-rad/data_summary_card.md` (24-Nov-2025)
  lists "Open-I dataset is publicly accessible ..." under image training data content. The paper is
  explicit that Open-I was held out; we treat IU as likely clean and record the conflict.
- MS-CXR is not mentioned; our 164 images are in the official test split, so not in training.

### CheXOne (StanfordAIMI/CheXOne; arXiv 2604.00493)
- Paper (https://arxiv.org/html/2604.00493): "To ensure evaluation integrity and prevent data leakage,
  we strictly adhered to the official or established training, validation, and test splits for all
  constituent datasets"; "the IU Xray dataset was intentionally excluded from the training corpus".
- Supplementary Table S3 (CheXinstruct-v2): MS-CXR 964 (phrase grounding; also localized abnormality
  description and localized disease identification), 527 (phrase extraction and grounding); VinDr-CXR
  30,282 (abnormality grounding) and 17,880 (localized disease identification); many MIMIC-CXR-derived
  tasks including MIMIC-CXR-VQA (open 253,487; closed 156,580).
- Evaluation: MS-CXR phrase grounding n=127, VinDr-CXR abnormality grounding n=743, MIMIC findings
  generation n=2,347 ("standardized test partition"), IU X-ray n=590 (OOD).
- Repo https://github.com/YBZh/CheXOne: training texts released on Google Drive; no split description.
- Residual risk for (a): MIMIC-derived datasets with their own splits (MIMIC-CXR-VQA, Chest ImaGenome
  derived tasks) are not split-audited by the authors in the paper. VinDr: the train/test assignment is
  not stated at ID level; by the official-split statement the 3,000-image test split should be unseen.

### MedGemma 1.5 4B (google/medgemma-1.5-4b-it; arXiv 2507.05201, 2604.05081)
- Model card (local `models_external/medgemma-1.5-4b-it/README.md`): "trained on diverse public datasets
  including MIMIC-CXR (chest X-rays and reports), ChestImaGenome: Set of bounding boxes ... for
  MIMIC-CXR, SLAKE ..."; also lists MS-CXR-T, ChestX-ray14 and proprietary data. MS-CXR, VinDr-CXR and
  IU X-ray / Open-I are not listed.
- MedGemma 1 report (https://arxiv.org/html/2507.05201): Table 1 MIMIC-CXR 231,483 training examples;
  evaluation on "MIMIC-CXR (Med-Gemini test set)" 1,532 and "MIMIC-CXR (MAIRA test set)" 2,461, the
  latter "with the same set of test cases as reported in Hyland et al. (2023)" (MAIRA-1: "We use the
  standard MIMIC-CXR test split"; 285 subjects / 2,210 studies / 2,461 DICOMs). No statement on which
  MIMIC split was used for training.
- MedGemma 1.5 report (https://arxiv.org/html/2604.05081): "All evaluations were conducted using data
  sources or splits of data sources that were completely held out from MedGemma training"; Chest
  ImaGenome 39,968 examples in RL; Chest ImaGenome localization eval 10,000.
- Med-Gemini (https://arxiv.org/html/2405.03162), whose test sets MedGemma reuses: "Datasets were split
  into train, validation, and test sets by patient identifier when available"; "We used the MIMIC-CXR
  training set (237,912 images)" (close to the official-train AP/PA count, 237,972).
- Gaps: (i) the held-out guarantee is per evaluation case; official-test studies outside the MAIRA and
  Med-Gemini test sets (e.g. our 316 / 1,000 audit studies without a Findings section) are not covered
  by any statement; (ii) Chest ImaGenome has its own patient split, so its training fold may contain
  official-test images (image + anatomy boxes, no report text); not checkable without its split file.

### MAIRA-2 (microsoft/maira-2; arXiv 2406.04449)
- Appendix B.1 (https://arxiv.org/pdf/2406.04449): "We follow the official MIMIC-CXR split, with the
  exception of studies in MS-CXR, which are not well-distributed across the official MIMIC-CXR splits.
  For MS-CXR, we create and share a patient-level split stratified by pathology, age, and sex: MS-CXR
  v1.1.0 ... Studies in the MS-CXR test and validation folds are not used in training – otherwise we
  follow the official MIMIC-CXR split."
- Table 1: MIMIC-CXR FindGen test 285 patients / 2,461 samples (same as MAIRA-1's official test);
  MS-CXR PhraseGround train 595 patients / 817 samples, test 128 / 176; IU-Xray "used as a fully
  held-out external evaluation set". VinDr-CXR is not a training or evaluation dataset.
- Appendix D.4: "Because the final MAIRA-2 model was trained with a part of MS-CXR, we report results
  on ... our new held-out test split (176 phrases, 155 images)"; its intersection with ChEX's
  official-val/test MS-CXR samples is only 24 images, consistent with our local count that most
  official-test MS-CXR images sit in the v1.1.0 train fold.
- Appendix B.3: image encoder Rad-DINO-MAIRA-2 (BRAX, ChestX-ray8, CheXpert, MIMIC-CXR, PadChest,
  USMix) "excluded from the training set all images used for evaluation"; no VinDr, no IU.
- Consequence: the 117 MS-CXR train-fold images of our 164 (and the same 117 audit studies) were seen
  in training as image + MS-CXR phrase + boxes for phrase grounding. Whether those studies were also
  used for findings generation is not stated; the unchanged FindGen test count (2,461 = MAIRA-1) suggests
  the MIMIC FindGen test set was not reduced, but this is an inference.

### UniRG-CXR (microsoft/UniRG-CXR; Qwen3-VL-8B base, SFT + RL; arXiv 2601.17151)
- Model card https://huggingface.co/microsoft/UniRG-CXR: no training-data statement; points to the paper.
- Paper (https://arxiv.org/html/2601.17151): "UniRG-CXR is trained on the training splits of
  MIMIC-CXR"; "We use the official ReXrank MIMIC test set, which includes 2,347 studies, for
  evaluation"; "Our training data consists of the training splits from MIMIC-CXR, CheXpert Plus,
  ReXGradient and IU"; "The SFT training is performed over four datasets: MIMIC, CheXpert-Plus,
  ReXGradient and IU" (same sentence for RL).
- IU: "We follow the ReXrank split and evaluate on the test set of 590 studies and train with the rest
  as the train set"; only a separate generalization-study variant "exclude[s] the IU-Xray training set".
  We assume the released checkpoint is the main model (trained on IU); the model card does not say.
- CheXpert Plus: "We adopt the ReXrank test set, which follows the official CheXpert Plus test split
  and contains 200 studies"; "The CheXpert Plus training split is used for training UniRG-CXR."
- MS-CXR, VinDr-CXR, PadChest: not mentioned. No patient-level leakage check is described for the
  public datasets (only the private evaluation set is stated to have "no overlap").

### All models: base-model pretraining
Base models (Vicuna/LLaVA for LLaVA-Rad, Qwen2.5-VL-3B for CheXOne, Qwen3-VL-8B for UniRG-CXR, Gemma 3 for MedGemma, Vicuna/
Rad-DINO for MAIRA-2) were pretrained on web data. IU X-ray / Open-I images and reports are freely
downloadable without a DUA, so web-scale exposure cannot be excluded for (c); MIMIC and VinDr need
credentialed access, so web exposure is less likely. This affects (c) for every model.

## 4. Recommended labels for Experiment 9 results

| Model | MIMIC audit (swap, blank, indication) | MS-CXR region masking (164) | IU X-ray | VinDr-CXR |
|---|---|---|---|---|
| LLaVA-Rad | confirmatory | confirmatory | descriptive (external; paper vs data-card conflict) | descriptive (external) |
| CheXOne | confirmatory, with stated residual risk | confirmatory | descriptive (external) | descriptive (in-distribution source; test assumed unseen) |
| MedGemma 1.5 4B | confirmatory on the 684 Findings-present studies; full 1,000 as sensitivity, or descriptive for the 316 others | confirmatory, pending a Chest ImaGenome split check | descriptive (external) | descriptive (external) |
| UniRG-CXR | confirmatory, with stated residual risk (split statement only) | confirmatory | **not usable as external**: descriptive only, restricted to the 590 ReXrank IU test studies; the 3,076 others excluded or reported as in-training | descriptive (external) |
| MAIRA-2 | confirmatory on the 883 non-MS-CXR-train-fold studies (primary) or the 700 patient-disjoint studies (stricter sensitivity); the 117 train-fold studies descriptive | confirmatory only on the 47 held-out images (28 patients; MS-CXR val + test folds); the 117 train-fold images descriptive (report both, never pool as confirmatory) | descriptive (external; developer-declared held out, cleanest IU case) | descriptive (external) |

General rule: IU X-ray and VinDr-CXR are external checks and stay descriptive for all models, because
web-scale base-model exposure (IU) and missing ID-level train lists (VinDr) cannot be excluded.
Pre-register a per-model contamination stratum flag (MS-CXR fold, Findings-present) before any
Exp 9 test access, so these subsets are fixed without looking at outcomes.

## 5. Open questions / recommended steps (need a download or the user)

1. Download the LLaVA-Rad MIMIC-CXR Annotations (PhysioNet, credentialed) and count overlap of its
   train/dev JSON image IDs with our 2,986 official-test studies (expected 0).
2. Download the Chest ImaGenome v1.0.0 split files (PhysioNet) and count how many of our audit
   studies / 164 MS-CXR images are in its train fold (affects MedGemma; also CheXOne via derived tasks).
3. Optional: the MIMIC-CXR-VQA split (EHRXQA, PhysioNet) for the CheXOne residual risk.
4. The CheXinstruct-v2 text release is on Google Drive (non-PhysioNet host) and contains
   MIMIC-derived text; downloading it to check IDs needs the user's decision under the DUA rules.
5. Whether MAIRA-2 used MS-CXR train-fold studies for findings generation (not only phrase grounding)
   is not stated; could be asked of the authors.
6. UniRG-CXR: confirm which checkpoint was released (main model trained on IU, or the IU-excluded
   variant); the model card does not say. Could be asked of the authors or checked in the repo.
7. VinDr-CXR: no developer releases a per-image training list; we rely on the official-split statements.

## Update 2026-12-09: ID-level checks with the downloaded split files

Files (PhysioNet AWS access points, checksums verified, kept in git-ignored `data/downloads/exp9_splits/`): the
LLaVA-Rad MIMIC-CXR Annotations v1.0.0 train/dev/test files and the Chest ImaGenome v1.0.0 silver split CSVs.
Counts only.

**LLaVA-Rad: clean (confirmed).** Its train (613,240 entries) and dev files contain none of our 2,986 test studies,
289 test patients, 1,000 audit studies or 164 MS-CXR test images; its test file contains 2,983 of our test
studies (all 289 patients, 998 audit studies, all 164 MS-CXR images).

**Chest ImaGenome uses its own patient split** that places part of the official MIMIC test split in its train fold:

| Our set | ImaGenome train | ImaGenome valid | ImaGenome test |
|---|---|---|---|
| Test split, 2,986 studies / 289 patients | 1,964 / 192 | 284 / 29 | 697 / 62 |
| Audit set, 1,000 studies | 666 | 99 | 214 |
| MS-CXR test images, 164 | 107 | 15 | 39 |

Audit studies whose patient is not in the ImaGenome train fold: **334 studies / 96 patients**.

**Consequence for MedGemma 1.5** (trained on Chest ImaGenome; fold not stated): the confirmatory MIMIC population
becomes the 334 patient-disjoint audit studies (all 1,000 and the 684 Findings-present studies as sensitivity);
MS-CXR masking has 54 clean images, below the 30-pair-per-category rule, so it is descriptive. CheXOne's
MIMIC-derived training tasks (if any use ImaGenome) carry the same residual risk; not stated by its authors.
