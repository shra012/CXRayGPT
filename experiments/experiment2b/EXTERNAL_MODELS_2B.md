# Experiment 2b: external model weights (step 2)

Approved by the user on 2026-11-10 (`STEP2_DESIGN_DRAFT.md` §12). Weights live under
`models_external/`, which is git-ignored, and are never committed or redistributed. Evidence
and contamination verdicts: `ENCODER_OPTIONS.md` §2.1 and §3.1.

## 1. RAD-DINO (`microsoft/rad-dino`)

- **Downloaded:** 2026-11-10 with `huggingface_hub` 0.25.2 (`hf_hub_download`, xrb-llm env),
  into `models_external/rad-dino/`. The full record, `download_record.json`, is in the same folder.
- **Revision:** `110cbc18d5133582e320b43d53bf5c44e410c936`. It was pinned in the request, and
  the API returned the same commit.
- **Licence:** MIT (`LICENSE`, Copyright (c) Microsoft Corporation). The model card says
  "RAD-DINO is shared for research purposes only. It is **not meant to be used for clinical
  practice**." Not gated.
- **Files downloaded:** weights + configs + card. **Not downloaded:** `training_images.csv`
  (already streamed for `ENCODER_OPTIONS.md` §2.1, not stored), `backbone_compatible.safetensors`,
  `dino_head.safetensors`, and the training code and configs.

| File | Bytes | SHA-256 (local) | Verified against |
|---|---:|---|---|
| `model.safetensors` | 346,345,912 | `dbfb9f54459c38773505de64a6ab7807bdcb392610fe1e697166342e43fb91ae` | HF LFS sha256: identical |
| `config.json` | 879 | `89daf9751d9576d586dedf9543c1083211611fa3a36908db7a799b3ce7c68ede` | git blob `8a941aae…0001`: identical |
| `preprocessor_config.json` | 756 | `c537fc995c30e2353f07253899618d60e9eae3d5f82473778602c007c6523b56` | git blob `cd049e01…df22b`: identical |
| `README.md` | 9,258 | `b2e30be71810db49214d14994ee83ba49e47ec5b9fede2ede12589e9f252ccda` | git blob `914d4798…660a`: identical |
| `LICENSE` | 1,072 | `18d3bb3458bb9dabcdf5e74dacf256a339b8a6486338ab09a97ba865d3214928` | git blob `631a2b25…d171`: identical |
| `.gitattributes` | 1,575 | `e0e74b43685c5f1c21d1a783d6d63d09c0b8bdc06c920731bf4d6cc6dc4e2906` | git blob `792cc1c4…36ac2`: identical |

How the files were verified:
- LFS files: the local SHA-256 was compared with the `lfs.sha256` that the HF API reports at
  that revision.
- Small files: the local git blob SHA-1 (`sha1("blob <len>\0" + bytes)`) was compared with the
  API's `blob_id`.

The three files that the code loads (`model.safetensors`, `config.json`,
`preprocessor_config.json`) are pinned in `xraybench/encoders_2b.py` (`RADDINO_SHA256`). They are
re-verified on every encoder build unless `--no-verify-weights` is passed (that flag is for
tests only).

**Configuration (from the files).**
- Model: `Dinov2Model` (transformers 4.41 at save time; loads in the xrb-llm env's 4.44.2).
  ViT-B/14, 12 layers, hidden 768, 12 heads, MLP ratio 4, `layerscale_value` 1.0, no SwiGLU,
  `image_size` 518, fp32. 86,580,480 parameters (counted).
- Processor: `BitImageProcessor`:
  - shortest edge 518, `resample` 3 (bicubic), centre-crop 518×518;
  - rescale 1/255, mean 0.5307 / std 0.2583 per channel;
  - `do_convert_rgb`.

**CPU smoke (2026-11-10, `CUDA_VISIBLE_DEVICES=`, fp32):**
- The weights loaded with the SHA-256 check in 8 s.
- One synthetic 518×518 tensor gave `last_hidden_state` **1 × 1370 × 768**: CLS + 37 × 37 =
  **1,369 patch tokens**, dim 768. The pooled cache layout (CLS + 12×12) is 1 × 145 × 768, all
  values finite.
- One synthetic 1024 × 820 greyscale JPEG went through the processor and gave 3 × 518 × 518.

## 2. BiomedCLIP-CXR (already local; probe only)

- Not downloaded again. File `models_external/llava-rad/biomedclipcxr_518_checkpoint.pt`, SHA-256
  `698b1afc…4319`, as in `experiments/experiment2/EXTERNAL_MODELS.md` §4.
- Step 2 builds only its vision trunk:
  - timm `vit_base_patch14_dinov2`, 518 px, `num_classes=0`;
  - weights = the checkpoint's `module.visual.trunk.*` tensors, with 0 missing and 0 unexpected
    keys;
  - 86,579,712 parameters.
- Loading uses `torch.load(weights_only=True, mmap=True)` with the numpy safe globals listed in
  `ENV_LLM.md` §7.
- CPU smoke: hidden state −2 is 1 × 1370 × 768, pooled 1 × 145 × 768.
- Licence and contamination are unchanged (`ENCODER_OPTIONS.md` §3.2).
