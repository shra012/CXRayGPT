# Experiment 9: inference environments (2026-12-09)

Three conda envs run the five public report generators. `xraybench/exp9_models.py` imports no model
library at module import, so the same adapter module loads in all three.

| Model key | HF repo | Env | Why |
|---|---|---|---|
| `chexone` | StanfordAIMI/CheXOne | `xrb-vlm` | Qwen2.5-VL; runs on 4.51.3 |
| `medgemma` | google/medgemma-1.5-4b-it | `xrb-vlm` | Gemma-3; runs on 4.51.3 |
| `maira2` | microsoft/maira-2 | `xrb-vlm` | card: transformers >=4.48,<4.52, tested 4.51.3 |
| `unirg` | microsoft/UniRG-CXR | `xrb-vlm2` | card: transformers==4.57.1 (Qwen3-VL), python 3.12 |
| `llava-rad` | microsoft/llava-rad | `xrb-llm` (existing, unchanged) | its own `llava` code on transformers 4.44.2 (Exp 7 path) |

Hardware: RTX 3080 Ti Laptop 16 GB, driver 610.60 (CUDA UMD 13.3), WSL2. All GPU jobs go through
`bash scripts/gpu_lock.sh`. The existing envs `xrb-llm` and `xraygpt` were not modified.

## xrb-vlm (python 3.10.22)

Created with `conda create -n xrb-vlm python=3.10`, then
`pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124` and
`pip install transformers==4.51.3 accelerate bitsandbytes qwen-vl-utils pillow pandas numpy einops timm sentencepiece protobuf huggingface_hub`.

```
torch==2.6.0+cu124
torchvision==0.21.0+cu124
transformers==4.51.3
tokenizers==0.21.4
accelerate==1.15.0
bitsandbytes==0.50.2
qwen-vl-utils==0.0.14
safetensors==0.8.0
huggingface_hub==0.36.2
sentencepiece==0.2.3
protobuf==7.36.2
einops==0.8.2
timm==1.0.32
pillow==12.3.0
pandas==2.3.3
numpy==2.2.6
```

## xrb-vlm2 (python 3.12.16), UniRG-CXR only

Created with `conda create -n xrb-vlm2 python=3.12`, then
`pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126` and
`pip install transformers==4.57.1 accelerate==1.12.0 qwen-vl-utils==0.0.14 bitsandbytes pillow pandas numpy huggingface_hub`
(the UniRG-CXR card pins transformers 4.57.1, accelerate 1.12.0, torchvision 0.24.1, qwen-vl-utils 0.0.14).

```
torch==2.9.1+cu126
torchvision==0.24.1+cu126
transformers==4.57.1
tokenizers==0.22.2
accelerate==1.12.0
bitsandbytes==0.50.2
qwen-vl-utils==0.0.14
safetensors==0.8.0
huggingface_hub==0.36.2
pillow==13.0.0
pandas==3.1.2
numpy==2.5.4
```

## xrb-llm (existing, LLaVA-Rad only)

torch 2.4.1+cu121, transformers 4.44.2, accelerate 0.34.2, bitsandbytes 0.44.1, python 3.10.22; full
freeze in `experiments/environment/requirements_xrb-llm_frozen.txt.lock`.

Full `pip freeze` of the new envs (local only; `*.lock` is git-ignored): `experiments/environment/requirements_xrb-vlm_frozen.txt.lock`,
`experiments/environment/requirements_xrb-vlm2_frozen.txt.lock`.

## xrb-vllm (python 3.12), vLLM benchmark only

Created 2026-12-09 with `conda create -n xrb-vllm python=3.12` and
`pip install vllm==0.11.2 transformers==4.57.1 qwen-vl-utils==0.0.14 pillow pandas`, which gives
vllm 0.11.2, torch 2.9.0+cu128, transformers 4.57.1, xformers 0.0.33.post1 and flashinfer-python 0.5.2.
It is used only by `scripts/exp9_vllm_bench.py`. The frozen Exp 9 engines are the HF paths above.
