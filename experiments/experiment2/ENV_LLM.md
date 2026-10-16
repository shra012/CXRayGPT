# Experiment 2: LLM software environment (`xrb-llm`)

Status: created and verified 2026-10-16. Nothing in this environment has touched MIMIC data
yet. All tests below used random tensors or tiny random models.

## 1. Purpose

`xrb-llm` is the single environment for every Experiment 2 job that involves a 7B
language model:
- 4-bit (NF4) QLoRA training of the G-variants: EVA ViT-g / BLIP-2 Q-Former → `llama_proj`
  → Vicuna_Radiology, with LoRA via PEFT.
- 4-bit or fp16 inference for the trained generators.
- Zero-shot inference of the two external baselines: G0a (released XRayGPT) and EXT
  (LLaVA-Rad). See `EXTERNAL_MODELS.md`.

It replaces two older environments for this work:
- `xraygpt`: bitsandbytes 0.37, which has no 4-bit support.
- `base`: transformers 5.3, which torchao breaks.

Classifier-only jobs (C1/C2) keep using `base`, as in `BENCHMARK.md`.

## 2. Activate

```bash
source /home/shravan/anaconda3/etc/profile.d/conda.sh
conda activate xrb-llm          # prefix: /home/shravan/anaconda3/envs/xrb-llm (6.3 GB)
export HF_HUB_ENABLE_HF_TRANSFER=1   # optional: fast HF downloads (hf-transfer installed)
```

The exact package list is in `experiments/environment/requirements_xrb-llm_frozen.txt.lock`
(`pip freeze`, 85 packages).

## 3. How it was built (reproducible)

```bash
conda create -y -n xrb-llm python=3.10          # -> Python 3.10.22
conda activate xrb-llm
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.26.4 transformers==4.44.2 tokenizers==0.19.1 peft==0.12.0 accelerate==0.34.2 \
  bitsandbytes==0.44.1 sentencepiece==0.2.0 protobuf==4.25.5 timm==1.0.9 einops==0.8.0 einops-exts==0.0.4 \
  open-clip-torch==2.23.0 scikit-learn==1.5.2 pandas==2.2.3 pyarrow==17.0.0 pillow==10.4.0 \
  opencv-python-headless==4.10.0.84 safetensors==0.4.5 huggingface-hub==0.25.2 hf-transfer==0.1.8 \
  gdown==5.2.0 omegaconf==2.3.0 iopath==0.1.10 scipy==1.14.1 tqdm pyyaml
# imports needed by the upstream XRayGPT package (G0a):
pip install webdataset==0.2.86 scikit-image==0.24.0 matplotlib==3.9.2 decord==0.6.0
```

`pip check` reports no broken requirements. **torchao is not installed**, and neither is
flash-attn: there is no `nvcc` in WSL, and it is not needed because Llama runs with the
default SDPA attention.

## 4. Pinned stack and why

| Package | Version | Reason |
|---|---|---|
| python | 3.10.22 | the version LLaVA-Rad uses |
| torch / torchvision | 2.4.1+cu121 / 0.19.1+cu121 | CUDA 12.1 wheel; cuDNN 9.1.0. The WSL driver (596.08, CUDA 13.x) runs it. LLaVA-Rad's README says training was tested on torch 2.4.1 |
| transformers | 4.44.2 | 4.4x line. Runs the XRayGPT vendored LLaMA/Q-Former code unchanged and the LLaVA-Rad code with a 2-part import shim (§6) |
| tokenizers | 0.19.1 | matches transformers 4.44 |
| peft | 0.12.0 | QLoRA (`prepare_model_for_kbit_training`, LoRA); reads LLaVA-Rad's PEFT-0.4 `adapter_model.bin` |
| bitsandbytes | 0.44.1 | NF4 4-bit with double quantisation; ≥ 0.43 as required |
| accelerate | 0.34.2 | `device_map` loading for k-bit models |
| numpy | 1.26.4 | < 2 for the older reference code (iopath, decord, open_clip 2.23) |
| timm | 1.0.9 | EVA ViT helpers (XRayGPT) and the BiomedCLIP-CXR trunk `vit_base_patch14_dinov2` (LLaVA-Rad) |
| open-clip-torch | 2.23.0 | the exact version LLaVA-Rad pins for its BiomedCLIP-CXR vision tower |
| sentencepiece | 0.2.0 | LLaMA tokenizers (slow `LlamaTokenizer`, as both upstreams use) |
| others | see lock file | einops 0.8.0, scikit-learn 1.5.2, pandas 2.2.3, pyarrow 17.0.0, pillow 10.4.0, opencv-python-headless 4.10.0.84, safetensors 0.4.5, huggingface-hub 0.25.2, hf-transfer 0.1.8, gdown 5.2.0, omegaconf 2.3.0, iopath 0.1.10, scipy 1.14.1 |

## 5. Verification results (2026-10-16)

All checks ran from scripts in the session scratchpad; none are in the repo.

### 5.1 CUDA and 4-bit on this GPU (tiny GPU test)

The GPU was shared with another running job, so the test stayed within 41 MB peak and
2–3 s.

| Check | Result |
|---|---|
| `torch.cuda.is_available()` | True. NVIDIA GeForce RTX 3080 Ti Laptop GPU, capability (8, 6), `is_bf16_supported()` True |
| `bnb.nn.Linear4bit` NF4 vs fp16 reference (512×512) | works. Weight stored as packed uint8; relative output error 0.091, the expected order for 4-bit on random weights |
| Tiny LLaMA (2 layers, hidden 256) saved, then reloaded with `BitsAndBytesConfig(load_in_4bit, nf4, double_quant)` | 14/14 linear layers became `Linear4bit` |
| QLoRA: `prepare_model_for_kbit_training(gradient_checkpointing=True)` + LoRA r16/α32 on q,k,v,o,gate,up,down; 5 AdamW steps | **fp16 compute:** loss 6.990 → 6.557. **bf16 compute** (the DESIGN.md setting): 6.989 → 6.557. Gradients flow, loss falls |
| 4-bit `generate()` | works |
| Peak GPU memory / wall time | 40.1 MB / 2.4 s (fp16), 3.1 s (bf16) |

Expected harmless warnings:
- bitsandbytes warns "hidden dimension not a multiple of 64" for the toy sizes only. 7B
  dimensions are multiples of 64.
- transformers warns that tuple `past_key_values` is deprecated. Both upstream codebases use
  legacy tuple caches. In 4.44 this is still supported and was verified bit-for-bit (§5.2).

**Not tested yet:** a full 7B 4-bit load on the GPU, throughput, and real VRAM. That is the
Phase 2 QLoRA smoke run, which has to wait until the GPU is free.

### 5.2 Upstream-code compatibility (CPU only, tiny random models)

| Codebase | Test | Result |
|---|---|---|
| XRayGPT (`models_external/XrayGPT-src`, commit `d0baa6a`) | `import xraygpt` (registry, builders, processors, tasks) | OK, after adding webdataset, scikit-image, matplotlib and decord |
| | vendored 4.28-era `modeling_llama.LlamaForCausalLM` under transformers 4.44: `generate(inputs_embeds=…)` with KV cache vs a no-cache argmax loop | identical tokens; max logit difference 1.7e-5 |
| | `Blip2Base.init_Qformer(32, 1408)` (bert-base-uncased config from the local HF cache), then the BLIP-2 Q-Former weights from `blip2_pretrained_flant5xxl.pth` | 105.14 M parameters, 0 missing / 0 unexpected keys; output 1×32×768 |
| | `Blip2ImageEvalProcessor(224)` | Resize((224,224), bicubic) → ToTensor → CLIP mean/std. Deterministic |
| | Vicuna_Radiology `LlamaTokenizer` | vocab 32000, bos 1, eos 2, pad 0; `###` → [835] |
| LLaVA-Rad (`models_external/llava-rad-src`, commit `1fc4409`) | `import llava` **without** a shim | **fails**, for 2 reasons: (a) `AutoConfig.register("llava", …)` collides with the native `llava` model type in transformers ≥ 4.36; (b) the unused MPT module imports `transformers.models.bloom.modeling_bloom._expand_mask`, which no longer exists |
| | with the shim in §6: tiny `LlavaLlamaForCausalLM` + dummy vision tower + `mlp2x_gelu` projector, `generate(input_ids with IMAGE_TOKEN_INDEX, images=…)` vs a no-cache loop | identical tokens; max logit difference 1.4e-5; training loss finite; `AutoConfig` resolves `model_type: llava` to LLaVA-Rad's `LlavaConfig` |
| | BiomedCLIP-CXR vision tower built through open_clip 2.23 from the released checkpoint, CPU forward on a 518 px random tensor | layer −2 patch features 1×1369×768, matching the projector input (768) |

## 6. Required LLaVA-Rad import shim (no edits to upstream code)

The Experiment 2 EXT runner must run this **before** `import llava`. It is verified in §5.2.

```python
import sys, types
from transformers import AutoConfig, AutoModelForCausalLM
_rc, _rm = AutoConfig.register, AutoModelForCausalLM.register
AutoConfig.register = staticmethod(lambda mt, c, exist_ok=False: _rc(mt, c, exist_ok=True))
AutoModelForCausalLM.register = classmethod(lambda cls, c, m, exist_ok=False: _rm.__func__(cls, c, m, exist_ok=True))
_stub = types.ModuleType("llava.model.language_model.llava_mpt")   # MPT path unused by LLaVA-Rad
_stub.LlavaMPTForCausalLM = type("LlavaMPTForCausalLM", (), {})
_stub.LlavaMPTConfig = type("LlavaMPTConfig", (), {})
sys.modules["llava.model.language_model.llava_mpt"] = _stub
sys.path.insert(0, "<repo>/models_external/llava-rad-src")
```

Effect: `exist_ok=True` makes LLaVA-Rad's `LlavaConfig` override the native transformers
`llava` entry, because `_extra_content` is checked first. Only in-process; nothing on disk
changes.

Fallback if a later full-weight check disagrees with the paper: build a separate env with
LLaVA-Rad's own pins (transformers 4.31.0, peft 0.4.0, bitsandbytes 0.41.0, open-clip-torch
2.23.0, timm 0.9.12) on torch 2.4.1.

## 7. Other runtime notes

- LLaVA-Rad's `remove_transformer_pooler_weights` writes a 2.3 GB copy of the BiomedCLIP-CXR
  checkpoint to `/tmp/biomed_clip/ckpt.pt` on every load. A runner can pre-strip it once
  and pass that path instead.
- LLaVA-Rad's vision tower config also needs the `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`
  config and tokenizer, revision `d673b8835373c6fa116d6d8006b33d48734e305d`. This is now in
  the HF cache. Set `HF_HUB_OFFLINE=1` for test-time runs so nothing is fetched silently.
- Upstream XRayGPT `low_resource: True` loads Vicuna in **fp16** with `device_map="auto"`
  and runs the EVA ViT on the CPU in fp32. The legacy CXRayGPT int8 path is not upstream
  behaviour (see `EXTERNAL_MODELS.md` §2.4).
- Load untrusted checkpoints with `torch.load(..., weights_only=True)`. The BiomedCLIP-CXR
  checkpoint additionally needs `torch.serialization.add_safe_globals([_codecs.encode,
  numpy.core.multiarray.scalar, numpy.dtype, <numpy dtype classes>])`, because its pickle
  holds numpy scalars in the optimizer and scaler state.

## 8. Phase 2-5 code: tests and how to run them (2026-10-16)

The Experiment 2 Phase 2-5 code (`scripts/cache_visual_features.py`,
`train_cached_classifier.py`, `train_generator.py`, `generate_reports.py`, `smoke_qlora.py`;
`xraybench/{visual_backbone,visual_features,cached_classifiers,generator,generator_prompts,
generator_data,rag_hook,external_models,run_records}.py`; vendored EVA ViT-g / Q-Former in
`xraybench/third_party/xraygpt/` with its `NOTICE`) has CPU tests on synthetic data and tiny
random models only:

```bash
# base env: the whole suite; the LLM tests skip cleanly (no transformers 4.x / peft there)
CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/
# xrb-llm env (no pytest installed; the tests are unittest-based): every Experiment 2 test
CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tests /home/shravan/anaconda3/envs/xrb-llm/bin/python \
    -m unittest discover -s tests -p 'test_exp2_*.py'
```

`tests/test_exp2_generator_llm.py` needs transformers 4.x + peft and the local
`Vicuna_Radiology_fp16/tokenizer.model` (tokenizer only; the LLM is a 2-layer random LLaMA).
The vendored Q-Former imports transformers-4.x BERT helpers, so the C5 Q-Former test also runs
only in `xrb-llm`. Set `HF_HUB_OFFLINE=1`; `bert-base-uncased` is read from the HF cache, with
the identical transformers default `BertConfig` as an offline fallback (recorded in the cache
metadata).
