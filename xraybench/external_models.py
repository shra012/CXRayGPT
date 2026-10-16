"""Inference adapters for the two external reference models (A15, P5; inference only).

* **G0a, released XRayGPT** (``xraygpt_pretrained1.pth``, sha256 13d54167...0f45): the released
  ``llama_proj`` on our cached Q-Former features (same upstream ``blip2_image_eval`` 224 px
  transform and fp16 ViT as the release config ``vit_precision: fp16``), with the local
  ``Vicuna_Radiology_fp16`` in **fp16** (P5), no LoRA, no head. Prompt ``g0a_xraygpt``
  (upstream default system message + upstream training format with the first
  ``alignment.txt`` instruction), greedy, 300 new tokens, upstream post-processing (cut at
  ``###``, text after ``Doctor:``, "ChatDoctor" -> "XrayGPT"). Built on
  :class:`xraybench.generator.XRayGenerator` with the ``G0a`` inference variant.
* **EXT, LLaVA-Rad** (``models_external/llava-rad`` + ``vicuna-7b-v1.5``): its own code
  (``models_external/llava-rad-src``, Microsoft Research License: not vendored, imported at run
  time with the ENV_LLM.md section 6 shim), fp16, batch 1, 518 px BiomedCLIP-CXR preprocessing
  (its image processor: shortest-side resize + centre crop), ``conv_vicuna_v1``, query
  ``Provide a description of the findings in the radiology image.`` without an indication,
  greedy, 256 new tokens; output = findings only (declared limitation).

No tuning on val (A15): settings are fixed here and in the prompt files; val use is limited to a
pipeline check on <= 500 val-selection-subset studies (enforced by ``generate_reports.py``).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from . import REPO_ROOT
from .generator_prompts import INFERENCE_VARIANTS, load_template

LLAVA_RAD_SRC = REPO_ROOT / "models_external" / "llava-rad-src"
LLAVA_RAD_WEIGHTS = REPO_ROOT / "models_external" / "llava-rad"
VICUNA_15 = REPO_ROOT / "models_external" / "vicuna-7b-v1.5"
EXT_SETTINGS = {"conv_mode": "v1", "max_new_tokens": 256, "do_sample": False, "num_beams": 1, "precision": "fp16",
                "batch_size": 1, "indication": None, "image_size": 518}
G0A_SETTINGS = {"precision": "fp16", "quantization": None, "max_new_tokens": 300, "decoding": "greedy",
                "template": "g0a_xraygpt", "postprocess": "xraygpt_upstream"}


def build_g0a(llm_path, *, proj_path=None, verify_sha: bool = True, device_map=None):
    """XRayGenerator for G0a (released projection, fp16 Vicuna_Radiology)."""
    from . import generator as gm
    from . import visual_backbone as vb

    proj_path = proj_path or vb.XRAYGPT_RELEASE_PATH
    tok = gm.load_tokenizer(llm_path)
    llm = gm.load_vicuna(llm_path, quantize_4bit=False, for_training=False, torch_dtype=torch.float16,
                         device_map=device_map or {"": 0})
    llm.eval()
    proj = vb.load_llama_proj_init(proj_path, vb.XRAYGPT_RELEASE_SHA256 if verify_sha else None)
    model = gm.XRayGenerator(llm, tok, INFERENCE_VARIANTS["G0a"], proj_init=proj)
    model.llama_proj.to(llm.get_input_embeddings().weight.device)
    return model, {"proj": {"path": str(proj_path), "sha256": vb.XRAYGPT_RELEASE_SHA256}, **G0A_SETTINGS}


# ------------------------------------------------------------------ LLaVA-Rad
def install_llava_shim(src: Path = LLAVA_RAD_SRC) -> None:
    """ENV_LLM.md section 6: let LLaVA-Rad's ``llava`` config override the native one; stub MPT."""
    from transformers import AutoConfig, AutoModelForCausalLM

    if getattr(AutoConfig, "_xraybench_shim", False):
        return
    _rc, _rm = AutoConfig.register, AutoModelForCausalLM.register
    AutoConfig.register = staticmethod(lambda mt, c, exist_ok=False: _rc(mt, c, exist_ok=True))
    AutoModelForCausalLM.register = classmethod(lambda cls, c, m, exist_ok=False: _rm.__func__(cls, c, m, exist_ok=True))
    stub = types.ModuleType("llava.model.language_model.llava_mpt")
    stub.LlavaMPTForCausalLM = type("LlavaMPTForCausalLM", (), {})
    stub.LlavaMPTConfig = type("LlavaMPTConfig", (), {})
    sys.modules["llava.model.language_model.llava_mpt"] = stub
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    AutoConfig._xraybench_shim = True


def ext_prompt(query: str, conv_mode: str = "v1") -> str:
    """The exact LLaVA-Rad prompt string (``model_mimic_cxr.eval_model``)."""
    install_llava_shim()
    from llava.constants import DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + query.replace("<image>", "").strip())
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


class LlavaRadAdapter:
    """Batch-1 greedy findings generation with LLaVA-Rad's own loader and preprocessing."""

    def __init__(self, model_path: Path = LLAVA_RAD_WEIGHTS, model_base: Path = VICUNA_15, device: str = "cuda"):
        install_llava_shim()
        from llava.mm_utils import get_model_name_from_path
        from llava.model.builder import load_pretrained_model
        from llava.utils import disable_torch_init

        disable_torch_init()
        name = get_model_name_from_path(str(model_path))
        if not name.startswith("llavarad"):
            raise RuntimeError(f"model name {name!r} is not 'llavarad'")
        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            str(model_path), str(model_base), name, False, False, device=device)
        self.device = device
        self.query, self.query_sha256 = load_template("ext_llavarad_query")
        self.prompt = ext_prompt(self.query, EXT_SETTINGS["conv_mode"])

    def record(self) -> Dict[str, object]:
        return {**EXT_SETTINGS, "query_sha256": self.query_sha256, "model_path": str(LLAVA_RAD_WEIGHTS),
                "model_base": str(VICUNA_15)}

    @torch.no_grad()
    def generate(self, image_paths: Sequence[Path]) -> List[Dict[str, object]]:
        from PIL import Image
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.conversation import SeparatorStyle, conv_templates
        from llava.mm_utils import tokenizer_image_token

        conv = conv_templates[EXT_SETTINGS["conv_mode"]]
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        out = []
        for path in image_paths:
            input_ids = tokenizer_image_token(self.prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
            image = Image.open(path).convert("RGB")
            pixel = self.image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
            ids = self.model.generate(input_ids.unsqueeze(0).to(self.device),
                                      images=pixel.unsqueeze(0).half().to(self.device), do_sample=False,
                                      temperature=None, top_p=None, num_beams=1,
                                      max_new_tokens=EXT_SETTINGS["max_new_tokens"], use_cache=True).cpu()
            new = ids[0, input_ids.shape[0]:]
            text = self.tokenizer.decode(new, skip_special_tokens=True).strip()
            if text.endswith(stop_str):
                text = text[: -len(stop_str)]
            n_new = int((new != self.tokenizer.pad_token_id).sum()) if self.tokenizer.pad_token_id is not None else len(new)
            out.append({"text": text.strip(), "n_new_tokens": n_new,
                        "stop_reason": "max_new_tokens" if len(new) >= EXT_SETTINGS["max_new_tokens"] else "eos"})
        return out
