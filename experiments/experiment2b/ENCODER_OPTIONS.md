# Experiment 2b, step 2: chest-X-ray image encoder options (research note)

Status: research note, 2026-11-10. **It is not a pre-registration.** It ranks candidate
encoders to replace or augment the frozen EVA ViT-g/14 + BLIP-2 Q-Former image path of G1.
The companion design draft is `STEP2_DESIGN_DRAFT.md`.

How this note was made:
- CPU only. No model weights were downloaded. Model cards, configs and HF API metadata were
  fetched with `curl`, and papers were read from their arXiv HTML pages.
- One local check used real data (§2.1): the public RAD-DINO training-image list was
  streamed and matched against the official MIMIC-CXR split, our locked manifest and the
  MS-CXR holdout. The file was processed in memory and not stored, and only aggregate
  counts were printed. No MIMIC text was read.
- "Unverified" means that neither the cited source nor a local check settles the point.

## 0. Why the encoder

From `experiments/experiment2/EXPERIMENT2_REPORT.md`:
- **Image tokens add nothing detectable to reports once labels are given.** G1 − G3 is
  +0.005 micro-F1-14 on test, 95% CI [−0.004, +0.013].
- **The image path is weak as a classifier.** On full val, macro-AUROC-9 is:
  - C3 frozen features + head: 0.759;
  - C4 projection + head: 0.775;
  - C5 trainable Q-Former: 0.816;
  - G1-cls: 0.750;
  - C1 DenseNet-121: 0.836;
  - C2 ConvNeXt-T: 0.841.

  On test, G1-cls is 0.666 against C1's 0.781.
- **The target system is far ahead.** LLaVA-Rad (EXT) scores 0.562 test micro-F1-14,
  against G1's 0.322.
- **What differs.** EXT's encoder is a CXR-trained ViT-B/14 at 518 px (1,369 tokens). Ours is
  a general-domain ViT-g/14 at 224 px, squash-resized and compressed to 32 Q-Former tokens.

## 1. Contamination rules (from `experiments/experiment2/CONTAMINATION.md` §1, unchanged)

| Our split | Composition | Rule for an encoder trained on MIMIC |
|---|---|---|
| test | official test, 289 patients / 2,986 studies | **Any official-test exposure disqualifies** the encoder from any system that will be evaluated on our test |
| val | official validate (483 patients / 1,583 studies) + 5% carve-out of **official train** (3,113 patients / 9,635 studies; 86% of val studies) | Official-train exposure is acceptable, with a val caveat: val metrics are optimistic on the carve-out stratum. The official-validate stratum stays clean if the encoder used official train only |
| MS-CXR holdout (Exp 4) | 851 subjects removed from train/val | An encoder that saw these subjects makes any system built on it **Exp-4-contaminated** |

Verdict labels:
- **CLEAN**: no MIMIC exposure.
- **VAL-ONLY**: official train only.
- **TEST RISK**: official-test exposure shown or plausible.
- **UNVERIFIED**: the split used is not documented.

## 2. Ranking (summary)

| Rank | Encoder | Test verdict | Val verdict | Exp 4 | Why this rank |
|---:|---|---|---|---|---|
| **1** | **RAD-DINO** (`microsoft/rad-dino`) | **CLEAN, verified locally** (0 / 289 test patients) | VAL-ONLY: all 3,113 carve-out patients seen; 0 / 483 official-validate | contaminated (752 / 851) | Strongest documented report-generation evidence under a matched LLaVA-style pipeline. Image-only SSL, so no report text was seen. MIT licence. Public training list. Native `transformers` support. 346 MB download |
| **2** | **BiomedCLIP-CXR-518** (LLaVA-Rad's encoder; already local) | CLEAN per paper (official train only); not verifiable (no image list) | VAL-ONLY (paper); trained contrastively **on the reports** of carve-out patients | contaminated (official-train MS-CXR subjects) | The encoder of the 0.562 target system. No download. Restrictive Microsoft Research licence; the "minus_sm" run-name suffix is unexplained; stronger val optimism (text-supervised) |
| **3** | **Own CNN feature maps** (C2 ConvNeXt-T / C1 DenseNet-121), *fused* as extra tokens next to EVA/Q-Former | **CLEAN** (trained on locked train only) | **CLEAN** if retrained on the generator-train complement (§3.7) | **CLEAN** | Best val classifiers we have (0.841 / 0.836) and fully clean. But 224 px, 49 tokens, trained only on the 14 labels: likely redundant with the injected C2 labels from step 1. Cheapest arm |
| 4 | MedImageInsight (`lion-ai/MedImageInsights`, unofficial mirror of the Azure release) | **UNVERIFIED**: 203,170 MIMIC image–text pairs, split not stated | unverified | unverified | Strong evidence (53.6 micro-F1-14 with a 0.07 B decoder), but the MIMIC split is not documented, the HF copy is a third-party mirror, and integration needs custom DaViT/UniCL code. Usable only after the split is confirmed |
| 5 | TorchXRayVision DenseNet-121, non-MIMIC weights (`-nih`, `-pc`, `-chex`, `-rsna`) | CLEAN | CLEAN | CLEAN | Clean CXR-domain features, but 224 px, trained on other label sets and sites, and probably weaker than our own C1/C2 on our labels. Fallback or sensitivity only |
| 6 | BiomedCLIP general (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) | CLEAN (PMC-15M; no MIMIC) | CLEAN | CLEAN | Fully clean, but under the same pipeline it is no better than general CLIP on MIMIC report generation (macro-F1-14 24.9 vs 24.7) |
| excl. | CheXagent vision encoder (`StanfordAIMI/XraySigLIP__vit-l-16-siglip-384__webli`) | **TEST RISK** | VAL-ONLY at least | likely | Trained on 1.05 M image–text pairs from CheXinstruct, which lists MS-CXR with its own splits. The MS-CXR train split holds 117 of our test images (68 patients). CC-BY-NC-4.0 |
| excl. | CXR Foundation / ELIXR (`google/cxr-foundation`) | **TEST RISK / UNVERIFIED** | unverified | unverified | MIMIC-CXR "243,324 images of 60,523 unique patients", split not stated. Gated HAI-DEF terms. TensorFlow SavedModel at 1024 px |

**Recommendation.**
- **Primary: RAD-DINO.**
- **Second: BiomedCLIP-CXR.** The choice between the two goes to a cheap linear-probe screen
  on the official-validate stratum (design §3).
- **Low-cost arm:** CNN-token fusion (the user's earlier idea). It is the only option that
  keeps val, test and Exp 4 all clean.

### 2.1 Local verification of RAD-DINO's training set (aggregate counts only)

- **Source.** `training_images.csv` from `microsoft/rad-dino` @ `110cbc18d5133582e320b43d53bf5c44e410c936`
  (94.9 MB of file paths; no weights). It was streamed through a matcher against:
  - `mimic-cxr-2.0.0-split.csv`;
  - `experiments/experiment1/locked_cohort/manifest.csv`;
  - `experiments/experiment1/holdout_ms_cxr_subjects.csv`.
- **Rows per source:**
  - MIMIC-CXR 368,960;
  - CheXpert 223,648;
  - NIH 112,120;
  - PadChest 136,787;
  - BRAX 41,260.

  This matches the model card.

| Check | Result |
|---|---|
| MIMIC rows matched to an official-split dicom_id | 368,960 / 368,960 (0 unmatched) |
| Official split of those images | **100% `train`** (0 validate, 0 test) |
| Our locked **test** | 0 / 2,986 images; **0 / 289 patients** |
| Our locked **val**, official-validate stratum | 0 / 483 patients |
| Our locked **val**, train carve-out stratum | **3,113 / 3,113 patients** (9,635 / 11,218 val images) |
| Our locked **train** | 87,765 / 87,765 images (expected: official train) |
| MS-CXR holdout subjects | **752 / 851** have at least one image in RAD-DINO training |

**Verdict: CLEAN for test (verified), VAL-ONLY, Exp-4-contaminated.** The official-validate
stratum of val (483 patients / 1,583 studies) is encoder-unseen, the same way test is. The
design uses it as the uncontaminated val check.

## 3. Per-encoder details

Throughput is an **estimate** for our RTX 3080 Ti Laptop (thermally throttled). The
reference point is the measured EVA ViT-g/14 + Q-Former cache build at about 40 img/s, 224 px.

FLOP estimates for one forward pass (ViT ≈ layers × (24·N·d² + 4·N²·d)):

| Encoder | Configuration | FLOPs per image |
|---|---|---:|
| EVA-g | 224 px; N 257, d 1408, 39 layers | ≈ 0.52 TFLOP |
| ViT-B/14 | 518 px; N 1370, d 768, 12 layers | ≈ 0.30 TFLOP |
| SigLIP-L/16 | 512 px; N 1024, d 1024, 24 layers | ≈ 0.72 TFLOP |

So a ViT-B/14 at 518 should cache at least as fast as EVA-g did. Measure it in the smoke run.

### 3.1 RAD-DINO (rank 1)

- **Architecture.** DINOv2 ViT-B/14:
  - 12 layers, width 768, 86.6 M parameters;
  - `Dinov2Model` in `transformers`. The `xrb-llm` env has 4.44.2, which supports it.
  - Card and config: https://huggingface.co/microsoft/rad-dino.
- **Input.** Native `BitImageProcessor`:
  - shortest edge resized to 518 (bicubic), then centre-crop 518×518;
  - mean/std 0.5307 / 0.2583.

  The centre crop trims the long axis of portrait CXRs. This is the same as LLaVA-Rad.
- **Output.** CLS 1×768 plus patches **37×37×768 = 1,369 tokens** (model-card example).
  The layer to use is fixed in the design: the last layer, `last_hidden_state`. That
  MAIRA-1 used the same layer is our understanding and was not re-checked here.
- **Training data.** 882,775 images from MIMIC-CXR, CheXpert, NIH, PadChest and BRAX. DINOv2
  SSL, image-only, no text. MIMIC: official train only (verified, §2.1). The checkpoint was
  selected by linear probing on the validation sets of the paper's evaluation datasets.
- **Licence.** MIT, with "research purposes only, not for clinical practice". Not gated.
- **Weights.**
  - `model.safetensors`, 346,345,912 bytes (revision `110cbc18…`). The download is
    **needed**.
  - Optional: `pip install rad-dino`. Not needed; plain `transformers` is enough.
- **Size and VRAM.** 0.17 GB in fp16. Caching at batch 64 should need < 4 GB.
- **Throughput (estimate).** 40–70 img/s, so 46,324 studies (40% generator prefix + full
  val) take about 15–20 min.
- **Integration.** Cache last-layer patch tokens, fixed-pool them (design: 12×12 + CLS =
  145 tokens), then a new `mlp2x_gelu` projector (768→4096→4096) into Vicuna. EVA and the
  Q-Former are dropped from this arm.

  Code needed:
  - a new cache transform tag;
  - a variable token count in `XRayGenerator` and `prompt_lengths`;
  - an MLP projector option.

  Effort: about 1–2 days.
- **Evidence.**
  - **Matched-pipeline comparison.** Pérez-García et al., Nat Mach Intell 2025, Table 2,
    https://arxiv.org/html/2401.10815v3. Setup: frozen encoder → 2-layer MLP → Vicuna-7B
    v1.5, findings, official MIMIC test (N = 2,461). CheXbert **macro-F1-14**:

    | Encoder | Macro-F1-14 [95% CI] |
    |---|---|
    | RAD-DINO | **31.9** [30.4, 33.3] |
    | BioViL-T | 28.4 |
    | CheXzero | 26.2 |
    | BiomedCLIP | 24.9 |
    | CLIP@224 | 24.7 |
    | general DINOv2@518 | 18.6 |

    RG_ER is 22.8 for RAD-DINO against 20.3 for CLIP@224. The general DINOv2 row shows that
    resolution alone does not help; domain training is what matters.
  - **System level.** MAIRA-1 (RAD-DINO + Vicuna-7B) reaches 55.7 micro-F1-14, against
    LLaVA-Rad's 57.3 (LLaVA-Rad paper, Table 1, https://arxiv.org/abs/2403.08002). These
    are different systems, so this is not a matched encoder comparison.
  - **Classification.** Best linear-probe aggregate on VinDr-CXR, and strong on
    CANDID-PTX and RSNA (same paper, Tables 1a–b).

### 3.2 BiomedCLIP-CXR-518 (rank 2)

- **Architecture.**
  - open_clip with timm trunk `vit_base_patch14_dinov2.lvd142m`, the same ViT-B/14 shape
    as RAD-DINO. Initialised from DINOv2, then CLIP-trained with a PubMedBERT text tower.
  - Local config: `models_external/llava-rad/biomedclipcxr_518.json`.
  - Checkpoint: `biomedclipcxr_518_checkpoint.pt`, 2.36 GB. It holds 197.3 M parameters,
    including the text tower and optimizer state; the vision tower is about 86 M.
  - Details: `experiments/experiment2/EXTERNAL_MODELS.md` §4.3.
- **Input.** 518 px: shorter side resize + centre crop, CLIP mean/std.
- **Output.** LLaVA-Rad uses **layer −2 patch tokens, 1,369×768** (verified on CPU in
  Exp 2).
- **Training data.** "CXR-697K" from seven public datasets plus a private US set.
  - The LLaVA-Rad paper says they "adhere to the original train/val/test splits … using
    only the train split for pre-training the image encoder", and "To avoid data
    contamination, we only used the training split of MIMIC-CXR"
    (https://arxiv.org/html/2403.08002v5).
  - The run name is `train_mimic_cxr_1m_minus_sm_from_scratch-…-ep16`. "minus_sm" is
    undocumented.
  - **No image list is published**, so the split cannot be checked locally.
  - Training is contrastive against report text, including the reports of our carve-out
    val patients.
- **Verdict.** Test CLEAN per the paper (unverified locally). VAL-ONLY. Exp-4-contaminated.
  Val optimism is likely **stronger than for RAD-DINO**: the encoder was trained to match
  carve-out images to their own reports.
- **Licence.**
  - The HF LICENSE file is Apache-2.0, but the model card says research use only.
  - The code repo is under the Microsoft Research License: non-commercial, **no
    redistribution** of code or models.
  - Already downloaded; not gated (EXTERNAL_MODELS.md §4.1).
- **Weights.** Local, hash-verified (`698b1afc…4319`). **No download needed.**
- **Throughput (estimate).** As RAD-DINO, 40–70 img/s.
- **Integration.** Same as RAD-DINO, but the loader goes through open_clip and the
  LLaVA-Rad offline-cache shim (EXTERNAL_MODELS.md, "Offline cache shim"). Load the vision
  trunk only.
- **Evidence.**
  - The 0.562 micro-F1-14 of LLaVA-Rad on our own test (Exp 2 EXT) is the system-level
    result.
  - LLaVA-Rad Fig. 5A: BiomedCLIP-CXR > BiomedCLIP-MIMIC-CXR > BiomedCLIP > CLIP as the
    LLaVA-Rad encoder. Numbers are only in the figure (not extracted).
  - **No published head-to-head with RAD-DINO was found.**
- **Optional add-on (not recommended).** LLaVA-Rad's own `mlp2x_gelu` projector is local in
  `non_lora_trainables.bin`. It was trained for Vicuna-7B-v1.5 (Llama-2), not for
  Vicuna_Radiology (LLaMA-1), and on MIMIC train including our carve-out. So it is not a
  sound initialiser for our LLM.

### 3.3 CheXagent vision encoder (excluded)

- **Architecture.** SigLIP-Large (ViT-L/16, 24 layers, width 1024), extended from 384 to
  **512 px**: 32×32 = 1,024 tokens.
  - CheXagent-2-3b passes these through a learned 256-query attention `Resampler`
    (`modeling_visual.py`) into Phi-2 (hidden 2560).
  - Encoder repo `StanfordAIMI/XraySigLIP__vit-l-16-siglip-384__webli`: 2.6 GB,
    **CC-BY-NC-4.0**, not gated.
  - Full model `StanfordAIMI/CheXagent-2-3b`: 12.6 GB, MIT.
- **Training data.** 1,052,257 image–text pairs from CheXinstruct, "strictly adhered to the
  data split defined in CheXinstruct" (https://arxiv.org/html/2401.12208v2).
  - CheXinstruct lists MS-CXR, MS-CXR-T, MIMIC-CXR-VQA, MIMIC-Diff-VQA, MIMIC-NLE and others,
    each with its own split.
  - The released MS-CXR train split holds 117 of our test images (68 patients;
    CONTAMINATION.md §1).
  - Whether those pairs reached the encoder stage is unverified.
- **Verdict.** **TEST RISK.** Excluded, which is consistent with the Exp 2 decision D4.
- **Throughput (estimate).** About 25–35 img/s.
- **Evidence.** CheXagent scores 39.3 micro-F1-14 (LLaVA-Rad Table 1), weaker than MAIRA-1
  and LLaVA-Rad.

### 3.4 MedImageInsight (rank 4; usable only after the split is verified)

- **Architecture.** Two-tower UniCL model:
  - DaViT image encoder, 360 M parameters;
  - text encoder, 252 M parameters.

  Pretraining images were standardised to 512×512 without keeping the aspect ratio. The
  report-generation fine-tune used 480×480 (https://arxiv.org/html/2410.06542v1). The
  token or feature-map shape for an LLM bridge is not documented on the card; it would
  need code inspection.
- **Training data.** 14 domains. MIMIC-CXR contributes **203,170 image–text pairs**
  (Table 8); **the split is not stated**. The report-generation results are on the official
  test split, which suggests, but does not prove, that test was excluded from pretraining.
- **Verdict.** **UNVERIFIED**, treated as TEST RISK until the split is confirmed.
- **Licence and weights.**
  - Official distribution is via Azure AI Foundry.
  - The HF repo `lion-ai/MedImageInsights` is a **third-party mirror** (MIT tag, not
    gated). The vision model `.pt` is 2.46 GB.
  - The mirror's provenance is an extra risk.
- **Evidence.** 53.6 micro-F1-14 single-image with a 0.07 B decoder; 56.3 on the
  frontal-only test (Table 5).
- **Integration.** High: custom DaViT/UniCL code from the mirror.
- **Throughput.** Unknown; about 20–40 img/s guessed.

### 3.5 CXR Foundation / ELIXR (excluded)

- **Architecture.**
  - EfficientNet-L2 image model (SupCon + CLIP + BLIP-2 losses) plus a BERT text side.
  - ELIXR-B output is **32×768 query tokens**, the same shape as our Q-Former, so it would
    be a drop-in replacement in principle.
  - ELIXR-C gives pooled or spatial embeddings.
  - TensorFlow SavedModels: `elixr-c-v2-pooled`, `pax-elixr-b-text`.
  - Input is about 1024 px ("1024x1024 recommended").
  - Card: https://developers.google.com/health-ai-developer-foundations/cxr-foundation/model-card.
- **Training data.** 821,544 CXRs, from:
  - "MIMIC-CXR, comprising of 243,324 images of 60,523 unique patients";
  - a private US academic medical centre;
  - private Indian hospitals.

  **The MIMIC split is not stated.** 60,523 patients is close to all MIMIC-CXR patients.
- **Verdict.** **TEST RISK / UNVERIFIED.**
- **Access and integration.**
  - **Gated** on HF: HAI-DEF terms, click-through.
  - TensorFlow in a PyTorch stack.
  - EfficientNet-L2 at 1024 px would be slow on our GPU (estimate about 5–15 img/s).
  - Excluded.

### 3.6 TorchXRayVision, non-MIMIC weights (rank 5)

- **Architecture.** DenseNet-121 at 224 px, 1-channel input scaled to [−1024, 1024]. Output
  is a 7×7×1024 feature map (49 tokens), or a 1024-d pooled vector.
- **Training data.** One public dataset per weight: NIH, PadChest, CheXpert, RSNA.
  - The `-all`, `-mimic_ch` and `-mimic_nb` weights are **TEST RISK**: random 80/20 patient
    split, not the official split (CONTAMINATION.md §2.2).
- **Verdict.** `-nih`, `-pc`, `-chex`, `-rsna` are **CLEAN**.
- **Licence and weights.** Repo Apache-2.0. The weight terms follow the source datasets
  (unverified). About 30 MB each; not downloaded; `pip install torchxrayvision`.
- **Throughput.** About 300+ img/s (cf. measured C1 368 studies/s).
- **Expected strength.** Below our own C1/C2, which are trained on our exact labels and
  site. Fallback, or sensitivity for "CXR-domain but non-MIMIC".

### 3.7 Our own CNNs: C2 ConvNeXt-T and C1 DenseNet-121 (rank 3, fusion arm)

- **Architecture.**
  - **ConvNeXt-T at 224 px**, zero-pad to square (P2):
    - stage-4 map 7×7×768, i.e. 49 tokens;
    - stage-3 map 14×14×384, i.e. 196 tokens.
  - **DenseNet-121**: 7×7×1024.
- **Training data.** Locked train only (87,765 studies), with early stopping on full val.
  - **CLEAN for val, test and Exp 4.** MS-CXR holdout subjects are excluded from locked
    train.
  - **Caveat: in-sample features.** The existing C2/C1 models were trained on all generator
    studies. Their features on those studies are in-sample, while val and test features
    are not. The generator would then learn to trust features that are cleaner on train
    than at inference.
  - **Fix.** Retrain ConvNeXt-T on the **complement** of the generator set, i.e. locked
    train minus the 11,235 generator patients: 52,659 studies. Call it "C2-comp". Its
    features are then out-of-sample on every generator-train, val and test study, all from
    one model.
  - Step 1's five fold models cannot be used for this: their feature spaces differ from
    fold to fold.
- **Evidence.** Best val classifiers available: C2 0.841 and C1 0.836 val macro-AUROC-9.
  Test: C2 0.788, C1 0.781.
- **Limitation.** Trained only on 14 labels, at 224 px. **If step 1 injects C2 labels, C2
  tokens may add nothing beyond those labels.** The "image must matter" criterion (design
  §6) is built to detect exactly that.
- **Size and throughput.**
  - 27.8 M parameters; about 300 studies/s.
  - Cache: 49×768 fp16 = 75 KB/study, about 3.5 GB for 46 k studies.
  - C2-comp training: about 0.35 GPU-h, scaled from C2's 0.52 GPU-h at 60% of the data.
- **Integration.** Lowest effort of all:
  - keep the EVA → Q-Former → `llama_proj` path (32 tokens);
  - add 49 CNN tokens through a second, new `mlp2x_gelu` projector;
  - concatenate them inside `<Img>…</Img>`.

### 3.8 BiomedCLIP general (rank 6)

- **Architecture.** ViT-B/16 at 224 px, 196 patch tokens × 768. open_clip; MIT; not gated.
  `open_clip_pytorch_model.bin` is 784 MB.
- **Training data.** PMC-15M figure–caption pairs, of which about 222 k contain X-rays. No
  MIMIC. LLaVA-Rad found no noticeable overlap with MIMIC train.
- **Verdict.** CLEAN.
- **Evidence.** Matched pipeline (RAD-DINO Table 2): macro-F1-14 24.9 vs CLIP@224 24.7.
  It does not help on IU-Xray either (7.1). Not worth a GPU arm.

### 3.9 Others noted, not ranked

- **BioViL-T** (`microsoft/BiomedVLP-BioViL-T`; MIT; ResNet-50 at 512 px, 196 tokens):
  - macro-F1-14 28.4 in RAD-DINO Table 2;
  - trained on MIMIC-CXR with temporal pairs; the split is not checked here.
- **RAD-DINO-MAIRA-2** (`microsoft/rad-dino-maira-2`): its training data is undocumented,
  and MAIRA-2 used MS-CXR grounding data (CONTAMINATION.md §2.3). Excluded.
- **CheXzero:** macro-F1-14 26.2, at 224 px with 49 tokens. Not checked further.

## 4. Downloads that a GPU arm would need (none done)

| Item | Size | Gated | Needed for |
|---|---:|---|---|
| `microsoft/rad-dino` `model.safetensors` + `config.json` + `preprocessor_config.json` @ `110cbc18…` | 346 MB | no | primary arm |
| BiomedCLIP-CXR | 0 (local) | — | second arm or probe |
| TorchXRayVision `-chex` / `-nih` weights | about 30 MB each | no | optional sensitivity only |
| MedImageInsight, CheXagent encoder, CXR Foundation | 2.5 GB / 2.6 GB / TF models | mirror / no / **yes** | not recommended |

## 5. Sources

- RAD-DINO card and files: https://huggingface.co/microsoft/rad-dino. API at revision `110cbc18d5133582e320b43d53bf5c44e410c936`.
- RAD-DINO paper: https://arxiv.org/abs/2401.10815, HTML v3 (Table 2, report generation). Also https://doi.org/10.1038/s42256-024-00965-w.
- LLaVA-Rad paper: https://arxiv.org/abs/2403.08002, HTML v5 (encoder data and splits, Table 1 incl. MAIRA-1 and CheXagent).
- LLaVA-Rad code and weights: https://github.com/microsoft/LLaVA-Rad and https://huggingface.co/microsoft/llava-rad (local copies, EXTERNAL_MODELS.md §4).
- CheXagent: https://arxiv.org/abs/2401.12208 (HTML v2), https://huggingface.co/StanfordAIMI/CheXagent-2-3b, https://huggingface.co/StanfordAIMI/XraySigLIP__vit-l-16-siglip-384__webli.
- MedImageInsight: https://arxiv.org/abs/2410.06542 (HTML v1, Tables 5 and 8), https://huggingface.co/lion-ai/MedImageInsights.
- CXR Foundation: https://huggingface.co/google/cxr-foundation (gated) and https://developers.google.com/health-ai-developer-foundations/cxr-foundation/model-card. ELIXR: https://arxiv.org/abs/2308.01317.
- BiomedCLIP: https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224.
- TorchXRayVision: https://github.com/mlmed/torchxrayvision.
- BioViL-T: https://huggingface.co/microsoft/BiomedVLP-BioViL-T.
- Local: `experiments/experiment2/{EXPERIMENT2_REPORT,CONTAMINATION,EXTERNAL_MODELS,ARCHITECTURE}.md`, `experiments/experiment2/subsets/subsets_summary.json`, `experiments/experiment2b/DESIGN.md` (step 1).
