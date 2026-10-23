# Experiment 2: external models and code (provenance, hashes, preprocessing)

Status: 2026-10-16. Everything listed here sits under `models_external/` (git-ignored,
`.gitignore:43`) or in existing local caches. Weights were inspected on the CPU only, with
`torch.load(..., weights_only=True)`. No MIMIC data was used. Contamination verdicts are
from `CONTAMINATION.md`. Run-time setup is in `ENV_LLM.md` (env `xrb-llm`).

Disk added under `models_external/`: about 16.2 GB (XRayGPT code 51 MB, XRayGPT checkpoint
37 MB, LLaVA-Rad 2.6 GB, LLaVA-Rad code 1.3 MB, Vicuna-7B-v1.5 12.6 GiB). The env adds
6.3 GB.

## 0. Summary

| Item | Local path | Source / revision | Licence / terms | Gated? | Verdict (CONTAMINATION.md) |
|---|---|---|---|---|---|
| XRayGPT code | `models_external/XrayGPT-src` | github.com/mbzuai-oryx/XrayGPT @ `d0baa6a075671090bc3581def91d75e4501931e8` (2024-08-08) | README: **CC BY-NC-SA 4.0**. No LICENSE file. LAVIS-derived files carry BSD-3 headers | no | code only |
| XRayGPT released checkpoint (G0a) | `models_external/xraygpt_release/xraygpt_pretrained1.pth` | README "Launching Demo" SharePoint link (anonymous) | CC BY-NC-SA 4.0 (repo) | no | **VAL-ONLY**; Exp 4–contaminated |
| Vicuna_Radiology_fp16 (XRayGPT LLM) | `Vicuna_Radiology_fp16/` (existing, **identical to the release**, §2.3) | README "vicuna_weights" SharePoint link | LLaMA-1-derived (Vicuna v1); research use | no | CLEAN (low residual risk) |
| LLaVA-Rad weights (EXT) | `models_external/llava-rad` | HF `microsoft/llava-rad` @ `dcdbc6caf6806c9acb66e12a827a39c86e00f6a7` | HF LICENSE file: Apache-2.0. Model card: **research use only**, also bound by LLaMA, Vicuna and GPT-4 terms, not for clinical use | **no** (public, no click-through) | **VAL-ONLY**; Exp 4–contaminated |
| LLaVA-Rad code | `models_external/llava-rad-src` | github.com/microsoft/LLaVA-Rad @ `1fc44096cc5766c28d8a3329240c8423100ce3df` (2025-04-01) | **Microsoft Research License**: non-commercial research only; **no redistribution** of code or models; publication allowed if no substantial portion of the Materials is included | no | code only |
| Vicuna-7B-v1.5 (LLaVA-Rad base LLM) | `models_external/vicuna-7b-v1.5` | HF `lmsys/vicuna-7b-v1.5` @ `3321f76e3f527bd14065daf69dad9344000a201d` | **Llama 2 Community License** | no | text-only general LLM; not a MIMIC model |
| BiomedBERT config + tokenizer (LLaVA-Rad text tower config) | HF cache | HF `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract` @ `d673b8835373c6fa116d6d8006b33d48734e305d` (config, tokenizer_config, vocab only) | MIT | no | tokenizer only, unused for findings generation |
| EVA ViT-g, BLIP-2 Q-Former, MiniGPT-4 proj, bert-base-uncased | existing caches (§3) | LAVIS / MiniGPT-4 URLs | BSD-3 (LAVIS), MiniGPT-4 BSD-3 | no | CLEAN |

**Nothing needs user action.** Nothing is gated or behind a login. The licences restrict
use to non-commercial research and forbid redistributing the LLaVA-Rad code and models. Do
not commit or share `models_external/`.

## 1. XRayGPT code

- Clone: `git clone --depth 1 https://github.com/mbzuai-oryx/XrayGPT models_external/XrayGPT-src`,
  HEAD `d0baa6a075671090bc3581def91d75e4501931e8`, "Update README.md", 2024-08-08.
- Read-only reference. It is a MiniGPT-4 fork (LAVIS registry). `xraygpt/models/mini_gpt4.py`
  is the model; `modeling_llama.py` is a vendored transformers-4.28 LLaMA; `Qformer.py`
  comes from BLIP-2.
- It runs unchanged in `xrb-llm` (transformers 4.44.2); see ENV_LLM.md §5.2.
- Upstream pins are in `xraygpt_requirements.txt`: torch 2.0.0, transformers from git
  `3d3204c`, peft 0.2.0, bitsandbytes 0.37.0, timm 0.6.13.
- This resolves the ARCHITECTURE.md **[upstream]** items:
  - The eval processor `blip2_image_eval` is Resize((224,224), bicubic) → ToTensor →
    Normalize(CLIP mean (0.48145466, 0.4578275, 0.40821073), std (0.26862954, 0.26130258,
    0.27577711)). It is deterministic and does not crop. `eval_configs/xraygpt_eval.yaml`
    selects it (`datasets.openi.vis_processor.train.name: blip2_image_eval`).
  - The train processor `blip2_image_train` is RandomResizedCrop(224, scale 0.5–1.0,
    bicubic), as stated.
  - `low_resource: True` in upstream XRayGPT loads Vicuna in **fp16** with
    `device_map="auto"` and **no 8-bit**. `vit_to_cpu()` runs EVA ViT-g on the CPU in fp32.
    The int8 Vicuna in the legacy CXRayGPT checkpoints came from the legacy code, not from
    upstream XRayGPT.

## 2. XRayGPT released checkpoint (G0a)

### 2.1 File

| File | Size (bytes) | sha256 |
|---|---:|---|
| `xraygpt_release/xraygpt_pretrained1.pth` | 37,906,474 | `13d541670ada1f952a969a1f8fca1608c7072c5379c6e2a1533ffea939190f45` |

- Source: `https://mbzuaiac-my.sharepoint.com/:u:/g/personal/omkar_thawakar_mbzuai_ac_ae/EbGJZmueJkFAstU965buWs8B7T8tLcks7N-P79gsExRH0Q`.
  This is the README "Launching Demo → pretrained xraygpt checkpoints" link; it resolves to
  `Documents/XrayGPT/xraygpt_pretrained1.pth`.
- Download: `curl -L -c cj -b cj "<link>?download=1"`. It needs the cookie jar and no
  login.
- The upstream pages publish no checksum, so the sha256 above is our own record at
  download time.

### 2.2 Contents (CPU inspection) vs ARCHITECTURE.md

- Top-level keys are `model`, `optimizer`, `config`, `scaler` and `epoch` (= 1).
- `model` holds 35 entries, but only **`llama_proj.weight` (4096×768) and
  `llama_proj.bias` (4096), fp32**, are learned. That is 3,149,824 parameters, the same as
  ARCHITECTURE.md §1.3. The rest are buffers: `Qformer.bert.embeddings.position_ids`
  (1×512) and 32 LLaMA `rotary_emb.inv_freq` (64).
- So the release is a **`llama_proj`-only** checkpoint, exactly like
  `prerained_minigpt4_7b_weights.pth`. ViT, Q-Former and Vicuna come from their own sources
  (§3, §2.3).
- Optimizer: AdamW, 2 parameter groups (weight wd 0.05, bias wd 0), state only for those 2
  tensors, step **29,991**, last lr 2.31e-5. AMP scaler is present. This confirms
  stage-1-style training of `llama_proj` only, with everything else frozen.
- Embedded config:
  - `arch mini_gpt4`, `model_type pretrain_vicuna`, `freeze_vit/qformer: true`,
    `num_query_token 32`, `image_size 224`, `vit_precision fp16`.
  - `llama_model .../MiniGPT-4/Vicuna_Radiology/`, `max_txt_len 160`, `end_sym "###"`,
    `prompt_template "###Patient: {} ###Doctor: "`, `prompt_path prompts/alignment.txt`.
  - Run: `init_lr 3e-5`, `min_lr 1e-5`, `warmup 15000`, `iters_per_epoch 15000`,
    `max_epoch 5`, `batch_size_train 18`, `world_size 8`.
  - Dataset key `cc_sbu_align` with storage `.../MiniGPT-4/dataset/mimic`.
  - `output_dir "output/minigpt4_stage3_all_v2.2(mimic_chatgpt)_radiology_finetune"`.
  - Initialised from `.../minigpt4_stage3_all_v1.7(mimic_default)_radiologyvicuna_finetune/.../checkpoint_1.pth`.
- Interpretation (inferred, not documented upstream):
  - The released file is a **MIMIC-trained `llama_proj`**, at about 2 epochs × 15,000
    iterations × 144 samples/iteration.
  - The embedded config names MIMIC storage, not OpenI. So it is unclear whether this file
    went through the README's "stage 2 OpenI" fine-tune.
  - Either way it is official-train-only MIMIC exposure. That is the VAL-ONLY verdict.
- Compared with the local MiniGPT-4 projection (`prerained_minigpt4_7b_weights.pth`,
  sha256 `017a9ed5…dbcc6`), both fp32:
  - `llama_proj.weight`: relative difference ‖Δ‖/‖W_minigpt4‖ = 0.456, cosine 0.895.
  - `llama_proj.bias`: relative difference 0.141, cosine 0.990.
  - So the XRayGPT projection is a fine-tune of a MiniGPT-4-like projection, and **the
    local MiniGPT-4 file is not the XRayGPT release**, as CONTAMINATION.md says.
- Shape compatibility: Q-Former output 32×768 (verified with the BLIP-2 weights on CPU) →
  `llama_proj` 768→4096 → Vicuna hidden size 4096. This matches ARCHITECTURE.md §1.

### 2.3 Which Vicuna it expects: the local `Vicuna_Radiology_fp16` is the released one

- The embedded config names `Vicuna_Radiology`. The README "vicuna_weights" link resolves
  to `Documents/XrayGPT/Vicuna_Radiology.zip` (12,431,969,337 bytes).
- We did not download the 12.4 GB zip. Instead we fetched only its last 64 KiB with an HTTP
  range request and parsed the zip central directory. It holds a single folder,
  `Vicuna_Radiology_fp16/`, dated 2023-04-29.
- **Every member matches the local copy in both uncompressed size and CRC-32:**

| File | Size (bytes) | CRC-32 (zip = local) | Local sha256 |
|---|---:|---|---|
| config.json | 547 | 6ceda56c | `5adbbd5defc63ebe57e2e909a0328466cd75f3775ec78a51496ebeb079a3eba0` |
| generation_config.json | 137 | 05fb9b51 | `a23652fc622a27b8863c39f524707796967095b2a85f334561b11422f71445a2` |
| special_tokens_map.json | 435 | b3da893b | `2ea88203b955648951a454e73a73967ff77ba4e79ae8ceb4400d4ab2cb040777` |
| tokenizer.model | 499,723 | 298fc8d4 | `9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347` |
| tokenizer_config.json | 727 | 69f96c24 | `bd87e244d21d45c358e5d822aeb2efd4e4d60127e43b648ed3efe7823fd35060` |
| pytorch_model.bin.index.json | 26,788 | 0c495cdc | `aca3c1facc89d12311a667c32e85ac86e625990992ea8a189e3b036ba371b931` |
| pytorch_model-00001-of-00002.bin | 9,976,634,558 | ab6aa8fc | `d22e70c3160b760b8963c125f0cc3e2efa3fd788ff86fb6fcf01486080d9d11a` |
| pytorch_model-00002-of-00002.bin | 3,500,315,539 | 78df591c | `10f52a05be451fdb9f87b68d77d48d5085878307b4e009ee4d610100d2ead999` |

- So the local folder is the released XRayGPT Vicuna, and no re-download is needed.
  CRC-32 is not cryptographic, but 8/8 size and CRC matches plus identical names and dates
  rule out any accidental difference.
- The README says "pytorch_model-0000x-of-00003.bin"; the actual release has 2 shards.
- The model is Vicuna **v1** (LLaMA-1): `max_position_embeddings 2048`, `rms_norm_eps 1e-6`.
  The tokenizer is identical to Vicuna-7B-v1.5's: same `tokenizer.model` sha256
  `9e556afd…d347`.

### 2.4 G0a preprocessing, prompt, decoding (upstream defaults, to be fixed a priori per A15)

**Image path.**
- `blip2_image_eval`: Resize((224,224), bicubic), with **no aspect-preserving pad**, so
  non-square CXRs are squashed. Then ToTensor and CLIP mean/std normalisation.
- EVA ViT-g/14, 257 tokens → `ln_vision` → frozen Q-Former (32 queries) → `llama_proj`
  → 32 image embeddings.
- Weights: `eva_vit_g.pth` and `blip2_pretrained_flant5xxl.pth` (§3).

**LLM.** Vicuna_Radiology fp16. Tokenizer: slow `LlamaTokenizer`, `pad = eos`. BOS is added
to the first text segment only.

**Prompt, two upstream variants (choose one a priori):**
1. **Demo / chat path** (`demo.py` → `Chat`, `CONV_VISION`). The full string, with the
   image embeddings spliced in at `<ImageHere>`:
   `You are an experienced Doctor, give the following medical scan: <Img>ImageContent</Img>. You will be able to see the medical scan once I provide it to you. Please answer my questions.###Patient: <Img><ImageHere></Img> {question}###Doctor:`
   The demo does not fix `{question}`; the user types it.
2. **Training format** (`mini_gpt4.forward`): `###Patient: <Img><ImageHere></Img> {instruction} ###Doctor: `,
   with BOS, no system prompt, and `{instruction}` drawn at random from the 15 lines of
   `prompts/alignment.txt` (sha256 `4fd73de0…74a4`). Line 2, "Take a look at this chest
   x-ray and describe the findings and impression.", is the instruction closest to a
   findings + impression target.

A third, model-level eval helper (`MiniGPT4.answer`/`get_context_emb` in `mini_gpt4.py`) is
internally inconsistent: it appends the Doctor turn before the image and picks a random
prompt. **Do not use it.**

**Decoding (demo defaults).**
- `Chat.answer`: `do_sample=True`, `top_p 0.9`, `temperature 1.0` (demo slider default),
  `num_beams 1`, `max_new_tokens 300`, `min_length 1`, `repetition_penalty 1.0`,
  `length_penalty 1`, `max_length 2000`.
- Stops on `###`, as token ids [835] or [2277, 29937].
- Post-processing: strip a leading `<unk>`/`<s>`, split on `###`, take the text after
  `Doctor:`, and replace "ChatDoctor" with "XrayGPT".
- The upstream default is **stochastic**. For a reproducible G0a, DESIGN.md's "generic
  decoding fixed a priori" (greedy) must be declared as a departure from the demo default
  before any generation.

**Output style.** Short summary-style "findings + impression" prose. The training targets
were the GPT-cleaned `mimic_preprossed_annotations.json` summaries.

## 3. Shared CLEAN components (already local; recorded for completeness)

| File | Size (bytes) | sha256 | Source |
|---|---:|---|---|
| `~/.cache/torch/hub/checkpoints/eva_vit_g.pth` | 2,025,249,237 | `99d2bb36c6b52c94fe6e2e12373afb27de57ae81378c3d8c53bf0e83b0f4275f` | `https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth` |
| `~/.cache/torch/hub/checkpoints/blip2_pretrained_flant5xxl.pth` | 433,481,467 | `4b3839ea6c617f315ead9bf4036bbb0f0cf6bf62695ecfc14968ea626af03a29` | `https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth` |
| `prerained_minigpt4_7b_weights.pth` (repo root) | 37,907,201 | `017a9ed588a11ed383711003cf50cf675191420a04689f682fb56fa9bbb8dcbb` | MiniGPT-4 7B stage-2 checkpoint (README link `https://drive.google.com/file/d/1RY9jV0dyqLX-o38LrumkKRh6Jtaop58R`) |
| HF cache `bert-base-uncased` | config + tokenizer | snapshot `86b5e0934494bd15c9632b12f734a8a67f723594` | Q-Former BertConfig/BertTokenizer |

Re-verified 2026-10-16 for the Phase 2-5 code (CPU, `sha256sum`): the three weight files above plus
`xraygpt_release/xraygpt_pretrained1.pth` match the recorded hashes, so **no download was
needed**. Upstream loads them from the LAVIS URLs (`eva_vit.create_eva_vit_g`,
`mini_gpt4.MiniGPT4.__init__` `q_former_model`); the legacy code used the same torch-hub cache.
`xraybench/visual_backbone.py` loads them from the local paths with `torch.load(weights_only=True)`
and checks these hashes before use (`EVA_VIT_G_SHA256`, `BLIP2_QFORMER_SHA256`,
`MINIGPT4_PROJ_SHA256`, `XRAYGPT_RELEASE_SHA256`). CPU load check: EVA ViT-g (39 blocks) loads
with 0 missing keys (17 unexpected = block 39 + head, dropped as upstream); the Q-Former loads
with 0 missing / 0 unexpected keys, 105,162,240 parameters incl. the 32 query tokens; outputs
1 x 257 x 1408 (ViT) and 1 x 32 x 768 (Q-Former).

## 4. LLaVA-Rad (EXT)

### 4.1 Sources and terms

- Weights: `https://huggingface.co/microsoft/llava-rad`, revision
  `dcdbc6caf6806c9acb66e12a827a39c86e00f6a7` (last modified 2026-05-15). Public and **not
  gated**; downloaded with `huggingface-cli download --revision … --local-dir
  models_external/llava-rad` (hf_transfer).
- Code: `https://github.com/microsoft/LLaVA-Rad` @ `1fc44096cc5766c28d8a3329240c8423100ce3df`
  ("Update paper citation", 2025-04-01), shallow clone at `models_external/llava-rad-src`.
- Paper: arXiv 2403.08002; Nature Communications 16:3108 (2025),
  doi:10.1038/s41467-025-58344-x.
- Terms. Three documents conflict; read them together:
  1. The HF repo's `LICENSE` file is Apache-2.0 (sha256 `cfc7749b…d30`).
  2. The model card says "data, code, and model checkpoints are licensed and intended for
     **research use only**", also "subject to … Terms of Use of LLaMA, Vicuna, and GPT-4",
     and "not … in direct clinical care".
  3. The code repo's `LICENSE` is the Microsoft Research License Terms: non-commercial
     research use; no distribution of source, object code or models; publication allowed
     if "no material or substantial portion of the Materials is included".
- Consequence: use locally for research only, never redistribute weights or code, and do
  not commit `models_external/`. No agreement or click-through is required to download.
- The LLaVA-Rad *training data* (PhysioNet `llava-rad-mimic-cxr-annotation`) does need a
  PhysioNet DUA, but zero-shot inference does not need it.

### 4.2 Files

| File | Size (bytes) | sha256 (= HF LFS sha256, verified) |
|---|---:|---|
| `llava-rad/adapter_model.bin` | 319,971,402 | `b8d0649a878cff912d0347775d047fec1215e22c1aed740454d2f32165331103` |
| `llava-rad/non_lora_trainables.bin` | 39,864,496 | `1b87a97a84e803896db2720857d71f1a782f4f108c9f2d5eba06cb1ba660f9f8` |
| `llava-rad/biomedclipcxr_518_checkpoint.pt` | 2,363,054,683 | `698b1afcaf07365ec60bcaba3f1e96f556f5c40e5f405db424bb4a9221144319` |
| `llava-rad/config.json` | 1,202 | `32ee9465e8bbac8e0c229e4b9675d81a69c6c4bc27e9eae901060ac25121e8bd` |
| `llava-rad/adapter_config.json` | 521 | `aeb33fc9de95edc54aa5e0f1a05713c1cd67bacf6251d2d5471f5f43225f7db4` |
| `llava-rad/biomedclipcxr_518.json` | 546 | `9b352278eb262827745b8a94691edc1427653dfcb101099821f49282a1f61633` |
| `llava-rad/README.md` (model card) | 14,058 | `1e400221774ed7b7498110f41ea85a39215eb09a50cc49d3eaeff41fd89d8af5` |
| `llava-rad/data_summary_card.md` | 4,686 | `0b7fc8a798adff7cfe63259d3e3e71e738e7e2065ccc117e9e8c24e53b03875c` |
| `vicuna-7b-v1.5/pytorch_model-00001-of-00002.bin` | 9,976,634,558 | `4133d2fcc5f31286881ea50806d95b721d016b533036a99dedce3f8fe88520e6` |
| `vicuna-7b-v1.5/pytorch_model-00002-of-00002.bin` | 3,500,315,539 | `d261d3c35e92d3070d1e61ed821ebfca812a847d2a880757d82728acf005c5ac` |
| `vicuna-7b-v1.5/tokenizer.model` | 499,723 | `9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347` |

Base-LLM revision: `lmsys/vicuna-7b-v1.5` @ `3321f76e3f527bd14065daf69dad9344000a201d`. The shard sha256 values match HF LFS. A CPU smoke load of its tokenizer and config worked: LlamaTokenizer vocab 32000, bos 1, eos 2, pad 0; 4096 context.
LLaVA-Rad's `config.json` and `adapter_config.json` name it as `_name_or_path` /
`base_model_name_or_path`.

### 4.3 Architecture (verified on CPU)

**Vision: BiomedCLIP-CXR.**
- Built with open_clip; timm trunk `vit_base_patch14_dinov2.lvd142m` (not pretrained;
  weights from the checkpoint), 518 px, patch 14, 12 blocks, width 768, 1369 patch tokens.
  The text tower is BiomedBERT, 256 context, and is unused for generation.
- The checkpoint has 197.3 M parameters, fp32, plus optimizer and scaler state.
- Its run name is `train_mimic_cxr_1m_minus_sm_from_scratch-PubMedBERT_256-timm-vit_base_patch14_dinov2_518-lr5e-5-gbsz8192-ep16-aug1-20240229T063717`,
  epoch 16.
- LLaVA-Rad uses hidden state **layer −2, patch tokens only**: 1369×768 (verified).

**Projector.** `mlp2x_gelu`: Linear(768→4096) → GELU → Linear(4096→4096), 19.93 M
parameters, bf16, in `non_lora_trainables.bin`.

**LLM.**
- `lmsys/vicuna-7b-v1.5` (Llama-2-based, 4096 context, `rms_norm_eps 1e-5`).
- Plus LoRA **r 64, α 128**, dropout 0.05 on q/k/v/o/gate/up/down × 32 layers: 448
  tensors, 159.9 M parameters, bf16.
- `load_pretrained_model(model_path, model_base, "llavarad")` loads the base in fp16,
  loads the projector, then applies and `merge_and_unload()`s the LoRA.
- `mm_use_im_start_end False`, `image_aspect_ratio "square"`.

### 4.4 Preprocessing, prompt, decoding (from the code repo and model card; fix a priori per A15)

**Image.**
- open_clip preprocess: `Resize(518, bicubic)` on the **shorter side** → `CenterCrop(518)`
  → RGB → ToTensor → Normalize(CLIP mean/std, the same constants as XRayGPT). Then `.half()`.
- With `image_aspect_ratio "square"` there is no padding, so the **long axis of non-square
  CXRs is centre-cropped**. This differs from XRayGPT, which squashes, and from our CNNs,
  which pad (P2). It is recorded as each model's own preprocessing (DESIGN §5).

**Conversation template** `conv_mode "v1"` (`conv_vicuna_v1`):
`A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: <image>\n{query} ASSISTANT:`
- sep `" "`, sep2 `"</s>"`.
- `<image>` becomes `IMAGE_TOKEN_INDEX`, which is replaced by the 1369 projected tokens.

**Query** (the official MIMIC test loader `mimic_test_findings` →
`data_loader_mimic_reason_findings`):
- With an indication:
  `Provide a description of the findings in the radiology image given the following indication: {reason}`,
  where `reason` has newlines replaced by spaces.
- Without one: `Provide a description of the findings in the radiology image.`
- The model-card example instead uses `Describe the findings of the chest x-ray.\n`.
- The official test filter keeps AP/PA views only, `generate_method == "rule-based"` and
  non-empty findings.
- Whether we pass an indication is a decision for the EXT runner: our locked cohort's
  inputs are images only under condition B. It must be fixed before generation.

**Decoding.**
- `scripts/eval.sh` → `model_mimic_cxr.py`: `--temperature 0` gives `do_sample=False`
  (greedy), `num_beams 1`, `top_p None`, `max_new_tokens 256`, `use_cache=True`,
  `batch_size 8` with `group_by_length`.
- Output is decoded with `skip_special_tokens`. The model-card example uses
  `max_new_tokens 1024` with a `</s>` stopping criterion.
- Paper precision is fp16. A 4-bit or 8-bit load (`load_4bit`/`load_8bit` in the builder)
  would be a declared deviation.

**Output.** **Findings section only.** Our target is findings + impression; this is the
declared mismatch (DESIGN_DRAFT §2).

**Fit on 16 GB.** The fp16 7B is about 13.5 GB, plus the vision tower about 0.4 GB, plus
the KV cache for about 1,400 image tokens + prompt + 256 new tokens. That likely fits only
at batch 1–2, which must be measured when the GPU is free. The builder's LoRA merge happens
on the loaded fp16 model.

**Runtime notes.**
- The import shim is required with transformers 4.44 (ENV_LLM.md §6).
- `/tmp/biomed_clip/ckpt.pt` (2.3 GB) is written on every load.
- Set `HF_HUB_OFFLINE=1`: the BiomedBERT config, tokenizer and vocab are cached at
  revision `d673b88…`.

### 4.5 Contamination note (from CONTAMINATION.md §2.3, A15)

- LLaVA-Rad trained on 697 k image–text pairs, including MIMIC-CXR, and says it adheres to
  the official train/val/test splits. Its MIMIC split table (213,365 train studies; 3,041
  test studies / 289 patients) matches our candidate counts exactly.
- **Test: clean** per the paper. The official split is patient-disjoint.
- **Val: VAL-ONLY.** Official train contains our 5% carve-out: up to all 3,113 carve-out
  patients, 87% of val patients. Therefore:
  - no prompt, decoding or threshold tuning on val;
  - at most a pipeline check on ≤ 500 val-subset studies;
  - excluded from the MDD correlation;
  - val numbers labelled "optimistic (train-patient overlap)".
- **Experiment 4: contaminated.** It saw official-train MS-CXR subjects.
- New detail: the BiomedCLIP-CXR checkpoint's run name says it was trained on
  `mimic_cxr_1m_minus_sm`, so the vision encoder also saw MIMIC-CXR. The paper says it used
  only the MIMIC training split for the encoder, so this does not change the test-clean
  verdict. The exact meaning of "minus_sm" is undocumented.

## 5. XRayGPT contamination note (from CONTAMINATION.md §2.1, A15)

- Released checkpoint: trained on MIMIC-CXR official train via the distributed
  `mimic_preprossed_annotations.json`. That file is 100% official train, with **0 of 289
  test patients**, but **2,626 of 3,113 carve-out patients** (73% of val patients) and
  **718 of 851 MS-CXR holdout subjects**.
- So it is **VAL-ONLY** (same val restrictions as §4.5) and **not usable for Experiment 4**.
- This assumes the released checkpoint was trained on that distributed file, which cannot
  be proven. The embedded config only says `dataset/mimic`.
- Vicuna_Radiology (used by G0a and by every locally trained G-variant) is **CLEAN (low
  residual risk)**. It is text-only; 0% verbatim 12-gram overlap was found with sampled
  MIMIC targets. Its exact training set is unpublished.
- EVA ViT-g, the BLIP-2 Q-Former and the MiniGPT-4 projection are **CLEAN**.

### Offline cache shim for LLaVA-Rad (2026-10-23)
LLaVA-Rad's vision tower loads `biomedclipcxr_518.json` and its checkpoint from the Hugging Face Hub by repo id. Pipeline jobs run with `HF_HUB_OFFLINE=1`, so the first EXT job failed (no network access; no output written). The hash-verified local files in `models_external/llava-rad/` are now registered in the local HF cache by symlink under the pinned revision `dcdbc6caf6806c9acb66e12a827a39c86e00f6a7` (`~/.cache/huggingface/hub/models--microsoft--llava-rad/snapshots/<rev>/`, plus `refs/main`). No file was downloaded or modified, and model content is unchanged.
