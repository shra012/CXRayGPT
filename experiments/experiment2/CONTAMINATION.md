# Experiment 2: pretrained-weight contamination audit

Status: draft, 2026-10-16. Covers every pretrained or provided weight that an Experiment 2
baseline or variant might reuse.

Local checks are aggregate counts only, against the official split table and the locked
manifest. Scripts are kept in the session scratchpad and are not part of the repo. External
facts come from papers and model cards, cited inline. "Unverified" means the source does
not say and nothing local could settle it.

## 1. Why this matters for our locked splits

| Our split | Composition | Consequence |
|---|---|---|
| **test** | official MIMIC-CXR test, 289 patients / 2,986 studies | Any model whose training touched official-test patients is **test-contaminated** and cannot be a primary comparator. |
| **val** | official validate (483 patients) + 5% patient carve-out of **official train** (3,113 patients; 86% of val studies) | Any model trained on official train has very likely seen most val patients. Its val metrics are optimistic, so val cannot fairly tune or select it, and it must not feed the MDD inter-model correlation. |
| **MS-CXR holdout** | 851 subjects removed from train/val (Experiment 4 test set); 96 of them are in our test | Models trained on MS-CXR or on official-train images of these subjects are contaminated **for Experiment 4**. |

**New local finding: the MS-CXR v1.1.0 split is not aligned with the official MIMIC split.**
Cross-tabulating `MS_CXR_Local_Alignment_v1.1.0.csv` against `mimic-cxr-2.0.0-split.csv`
(rows = MS-CXR split, columns = official split):

| MS-CXR split | official test | official train | official validate |
|---|---:|---:|---:|
| train | 169 | 850 | 1 |
| val | 34 | 178 | 0 |
| test | 28 | 180 | 8 |

MS-CXR **train** contains 117 images that are exactly our test-input images, from 117 test
studies and **68 of our 289 test patients**. MS-CXR val adds 27 more images from 18
patients. Any model trained on the MS-CXR train split, as released, has therefore seen
images of 68 test patients, together with phrase and box text taken from their reports.

## 2. Verdicts per weight

Legend: **CLEAN** = no MIMIC exposure. **VAL-ONLY** = trained on official train, which
touches our val but not our test. **TEST RISK** = official-test exposure shown or plausible.

### 2.1 Components of the legacy / XRayGPT pipeline

| Weight | Trained on | MIMIC-CXR? Which split | Test | Val | Exp 4 | Verdict |
|---|---|---|---|---|---|---|
| **EVA ViT-g/14** (`eva_vit_g.pth`, BLIP-2/MiniGPT-4 visual encoder) | Natural-image web data. EVA masked-image pretraining on about 29.6 M public images (ImageNet-21K, CC12M, CC3M, Objects365, COCO, ADE20K). The BLIP-2 ViT-g is the EVA-CLIP ViT-g trained on LAION-400M (EVA, arXiv 2211.07636; BLIP-2, arXiv 2301.12597) | No. MIMIC is credentialed and not on the open web. Stray web CXR images cannot be excluded, but none would be MIMIC | none | none | none | **CLEAN.** Reusable. |
| **BLIP-2 Q-Former + query tokens** (`blip2_pretrained_flant5xxl.pth`) | 129 M images: COCO, VG, CC3M, CC12M, SBU, 115 M LAION-400M (BLIP-2, arXiv 2301.12597) | No | none | none | none | **CLEAN.** |
| **`prerained_minigpt4_7b_weights.pth`** (local) | **Verified locally.** The embedded config is MiniGPT-4 stage 2: `cc_sbu_align` dataset, `freeze_vit/qformer: true`, base `vicuna-7b`, 5 epochs × 200 iterations, batch 12. Stage 1 (per MiniGPT-4, arXiv 2304.10592) used about 5 M LAION/CC/SBU pairs. It contains only `llama_proj` (4096×768 + bias) plus buffers | No | none | none | none | **CLEAN.** Caveat: it was aligned to the original Vicuna-7B, not Vicuna_Radiology. **It is not the XRayGPT MIMIC checkpoint.** |
| **Vicuna_Radiology_fp16** (XRayGPT "RadVicuna", local) | Vicuna-7B v1 fine-tuned on 100 k patient–doctor conversations and "20k" (paper) / "~30k" (README) radiology conversations (XRayGPT, arXiv 2306.07971; https://github.com/mbzuai-oryx/XRayGPT). Text only | Source of the radiology conversations not stated. Local sample files: 112,165 HealthCareMagic + 28,914 radiology conversations. The radiology file is dominated by MRI/CT/ultrasound Q&A and has 5 MIMIC-style `___` placeholders in 44.7 M characters. **Verbatim 12-gram overlap with MIMIC report text = 0%** (3,000 sampled train, 3,000 sampled val, all 2,986 test original targets) | Low; text-only; not proven | Low | Low | **CLEAN (low residual risk).** The released weights' exact training set is unpublished; we checked only the distributed sample files. |
| **XRayGPT released checkpoint** (MIMIC stage 1 + OpenI stage 2; **not present locally**) | Paper: stage 1 on "MIMIC-CXR train set with 213,514 image text pairs" (elsewhere "114,690 reports / 241k images"), stage 2 on 3,403 OpenI summaries. **Local check of the distributed `mimic_preprossed_annotations.json`:** 214,539 images, 114,689 studies, 54,494 subjects, **100% official train** | Official train only | **0 of 289 test patients, 0 test studies** | **2,626 of 3,113 carve-out patients (73% of all val patients; 47% of val studies)**; 0 official-validate patients | **718 of 851 MS-CXR holdout subjects** | **VAL-ONLY.** Usable on test as the published-model baseline, with decoding fixed a priori rather than tuned on val. **Not usable for Experiment 4.** Assumes the released checkpoint was trained on this distributed file (not provable). |
| **Legacy checkpoints** `head_only.pt`, `head_only_14k.pt`, `lora.pt`, `lora_14k.pt` | Legacy manifest `build_mimic14_manifest` from `data/mimic_cxr_aug_{train,validate}.csv`. Those CSVs are absent from this repo and their provenance is undocumented. Labels from the regex `extract_mimic14_labels`. Legacy test = **first half of legacy validate rows**; legacy val = second half. Epoch and threshold selection on legacy val. ViT ran on CPU in fp32, Vicuna in int8, eval used random crops (ARCHITECTURE.md) | Pool = official train + validate, by evidence: the 17,510-image export of this pool (`notebook_outputs/compare_test_dataset`) is 17,349 official-train + 161 validate + **0 test** images. Every legacy evaluation case in `artifacts/results` (31 patients) is official validate, and 29 of those are in our val | Official test probably never used (no test images in pool or evaluations), but the training rows cannot be verified | **Contaminated.** The legacy pool export covers 546 of our val patients (466 carve-out + 80 official validate) and 4,115 train patients. Thresholds and epochs were selected on official-validate patients that are now in our val | possible (MS-CXR subjects in official train) | **MUST RETRAIN.** Reasons: (i) probable training on our val patients and selection on them; (ii) regex label policy ≠ locked U-Zero CheXpert labels; (iii) different and nondeterministic preprocessing; (iv) one seed, no run record; (v) the LoRA stage was initialised from head-only, which confounds the ablation. At most one optional, clearly labelled descriptive row ("manuscript system as built") on test, outside every hypothesis family. |

### 2.2 Image-only classifier initialisations

| Weight | Trained on | MIMIC? | Verdict |
|---|---|---|---|
| **DenseNet-121 ImageNet** (torchvision `IMAGENET1K_V1`, `densenet121-a639ec97.pth`, cached) | ImageNet-1k | No | **CLEAN.** Primary image-only baseline initialisation. |
| **ConvNeXt-Tiny ImageNet** (torchvision `IMAGENET1K_V1`, `convnext_tiny-983f1562.pth`, cached) | ImageNet-1k | No | **CLEAN.** "Modern" image-only baseline. (timm ImageNet-22k variants are also clean.) |
| **TorchXRayVision** `densenet121-res224-mimic_ch`, `-mimic_nb`, `-all` (and `resnet50-res512-all`) | The `-all` models include MIMIC-CXR among several CXR datasets. The training script makes a **random 80/20 patient split** (`GroupShuffleSplit(train_size=0.8, random_state=seed)`) and does **not** use the official MIMIC split (https://github.com/mlmed/torchxrayvision, `scripts/train_model.py`). That the `-all` weights include MIMIC is from the repo README and is not re-verified per weight | Yes. Random patient split, so about 80% of official-test patients are expected in training | **TEST RISK.** Not usable on our test. |
| TorchXRayVision `-nih`, `-pc`, `-chex`, `-rsna` | NIH ChestX-ray14, PadChest, CheXpert, RSNA respectively | No MIMIC | **CLEAN wrt MIMIC.** Optional CXR-pretrained initialisation as an exploratory sensitivity baseline (domain-pretraining effect). Different label sets; heads re-initialised. |

### 2.3 Candidate external report models

| Model | Training data | MIMIC split | Test | Val | Exp 4 | Verdict |
|---|---|---|---|---|---|---|
| **LLaVA-Rad** (microsoft/llava-rad; arXiv 2403.08002) | 697 k image–text pairs, including 353,350 MIMIC-CXR pairs. BiomedCLIP-CXR encoder plus Vicuna-7B-v1.5; generates findings | "We adhere to the original train/val/test splits"; "To avoid data contamination, we only used the training split of MIMIC-CXR" for the encoder; "official MIMIC-CXR test set for evaluation". Its split table (63,169 train patients / 213,365 studies; 289 test patients / 3,041 studies) **matches our candidate counts exactly** (PROGRESS.md: 213,366 / 63,169; 3,041 / 289) | **Clean** per paper; no patient-overlap check is reported, but the official split is patient-disjoint | **VAL-ONLY** (official train contains our carve-out) | official-train MS-CXR subjects seen | **RECOMMENDED contemporary report model.** Findings-only output vs our findings+impression target is a declared mismatch. Research-use licence. 7B: fp16 ≈ 14 GB (tight on 16 GB); 8-bit/4-bit inference changes precision vs the paper. |
| **CheXagent** (StanfordAIMI; arXiv 2401.12208) | CheXinstruct: 65 datasets / 34 tasks, about 8.5 M samples. Vision encoder SigLIP (WebLi) then CXR training. Language decoder pretraining includes MIMIC-IV notes | "We strictly followed the official or traditional dataset splits"; MIMIC-IV studies in MIMIC-CXR val/test excluded from decoder pretraining | **Plausible risk, unverified.** CheXinstruct includes MIMIC-derived task datasets with their own splits. If MS-CXR grounding is included with its released splits, the model has seen 117 of our test images (68 patients, §1). Whether MS-CXR is in CheXinstruct is not confirmed here | VAL-ONLY at least | likely | **EXPLORATORY ONLY**, after the CheXinstruct source list is checked for MS-CXR, Chest ImaGenome and MIMIC-VQA splits. Never a primary comparator. |
| **MAIRA-2** (microsoft/maira-2; arXiv 2406.04449) | MIMIC-CXR 55,218 ungrounded + **595 grounded examples "from the MS-CXR phrase grounding dataset"**, PadChest, private USMix. Encoder RAD-DINO-MAIRA-2 (re-trained; data not stated). The original RAD-DINO used 368,960 MIMIC images (= the official-train image count) and excluded MAIRA val/test | Paper: "We split all datasets into training and evaluation subsets by patient". Alignment with the official split is not stated | **TEST RISK (plausible).** If the 595 grounded examples come from the released MS-CXR train split, which has 1,020 rows / 595 subjects (matching "595"), it includes 117 of our test images from 68 patients | VAL-ONLY at least | yes | **EXCLUDE** from primary and secondary families. It is also designed for frontal + lateral + prior + indication input, which mismatches condition B. MSRLA research licence. |

### 2.4 Scoring models (not comparators; noted for completeness)

These affect every model equally and do not change any comparator verdict.

- **CheXbert**: trained on CheXpert reports.
- **RadGraph**: trained on a few hundred MIMIC-CXR/CheXpert reports.
- **GREEN-RadLlama2-7b**: trained on GPT-4-annotated report pairs that include MIMIC-CXR.
- **GILBERT**: the target cleaner.

Possible exposure of these scorers to official-test report text is not verified. Report it
as a limitation of the absolute metric values. It is not a comparator contamination.

## 3. Rules adopted for Experiment 2 (proposed)

1. **Primary comparators must be test-clean.** Our own trainings on locked train,
   ImageNet-initialised CNNs, the EVA/BLIP-2/MiniGPT-4/Vicuna_Radiology stack, the XRayGPT
   released checkpoint and LLaVA-Rad qualify.
2. **VAL-ONLY models get no val tuning.** For the XRayGPT released checkpoint and
   LLaVA-Rad, decoding and prompts are fixed **a priori** from their model cards or repos
   and recorded before any generation. Their val metrics are reported as "optimistic, train
   overlap". They are excluded from the val-based MDD correlation.
3. **The legacy checkpoints are retrained.** Every Experiment 2 variant starts from the
   CLEAN components (EVA ViT-g, BLIP-2 Q-Former, MiniGPT-4 `llama_proj`, Vicuna_Radiology)
   and trains on locked train only.
4. **No TEST-RISK weight touches test** for any reported comparison: TorchXRayVision
   MIMIC/all weights, MAIRA-2, and CheXagent until verified.
5. **Carry forward to Experiment 4:**
   - The MS-CXR released splits are not patient-aligned with official MIMIC. Experiment 4
     must define its evaluation set by our holdout (subject level), not by MS-CXR's split
     column.
   - The XRayGPT released checkpoint, LLaVA-Rad, CheXagent and MAIRA-2 are all
     Experiment 4–contaminated.

## 4. Open uncertainties (cannot be settled offline)

- Whether the released XRayGPT checkpoint was trained on exactly the distributed annotation
  file.
- The exact source of Vicuna_Radiology's radiology conversations.
- CheXinstruct's dataset list and splits for MIMIC-derived tasks.
- How MAIRA-2 assigned MS-CXR and MIMIC patients to its training subset.
- Which datasets went into the TorchXRayVision `-all` weights, per weight.

Sources:
- XRayGPT: https://arxiv.org/abs/2306.07971 and https://github.com/mbzuai-oryx/XRayGPT
- BLIP-2: https://arxiv.org/abs/2301.12597
- EVA: https://arxiv.org/abs/2211.07636
- MiniGPT-4: https://arxiv.org/abs/2304.10592
- LLaVA-Rad: https://arxiv.org/abs/2403.08002 and https://huggingface.co/microsoft/llava-rad
- CheXagent: https://arxiv.org/abs/2401.12208
- MAIRA-2: https://arxiv.org/abs/2406.04449 and https://huggingface.co/microsoft/maira-2
- RAD-DINO: https://huggingface.co/microsoft/rad-dino
- TorchXRayVision: https://github.com/mlmed/torchxrayvision and
  https://raw.githubusercontent.com/mlmed/torchxrayvision/master/scripts/train_model.py
