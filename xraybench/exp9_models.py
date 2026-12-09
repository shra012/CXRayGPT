"""Experiment 9 (image-use audit of public CXR report generators): uniform inference adapters.

Five public models behind one interface::

    h = load_model("chexone" | "medgemma" | "maira2" | "unirg" | "llava-rad", device="cuda",
                   quant=None | "8bit" | "4bit")
    text = generate(h, frontal_pil, indication=None | "Shortness of breath.", max_new_tokens=None)
    texts = generate_batch(h, [pil, ...], [ind, ...])          # batched where the model supports it
    h.record()                                                  # settings + HF revision sha, for run records

Every call is greedy (``do_sample=False``, ``num_beams=1``) and returns the findings text only.
Each model keeps its official chat template / processor; only the user text is ours where the
card gives no report prompt. The exact templates are module constants (``TEMPLATES``) so they
can be frozen; ``build_user_text`` is the only place that inserts the indication.

Environments
------------
* ``chexone``, ``medgemma``, ``maira2``: conda env ``xrb-vlm`` (transformers 4.51.3;
  MAIRA-2 requires >=4.48,<4.52). See ``experiments/experiment9/ENV.md``.
* ``unirg``: conda env ``xrb-vlm2`` only (python 3.12, transformers 4.57.1, as the UniRG-CXR card
  requires; Qwen3-VL is not in 4.51).
* ``llava-rad``: conda env ``xrb-llm`` only (transformers 4.44.2 + ``models_external/llava-rad-src``
  through :mod:`xraybench.external_models`; it does not import under 4.51). Same interface.

This module imports no model library at import time, so it is importable in all three envs.
"""
from __future__ import annotations

import json
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import REPO_ROOT

MODELS_DIR = REPO_ROOT / "models_external"
MODEL_DIRS = {
    "chexone": MODELS_DIR / "chexone",                 # StanfordAIMI/CheXOne (Qwen2.5-VL-3B)
    "medgemma": MODELS_DIR / "medgemma-1.5-4b-it",     # google/medgemma-1.5-4b-it (Gemma-3 4B)
    "maira2": MODELS_DIR / "maira-2",                  # microsoft/maira-2 (RAD-DINO + Vicuna-7B)
    "unirg": MODELS_DIR / "unirg-cxr",                 # microsoft/UniRG-CXR (Qwen3-VL-8B)
    "llava-rad": MODELS_DIR / "llava-rad",             # microsoft/llava-rad (+ lmsys/vicuna-7b-v1.5)
}
HF_REPOS = {"chexone": "StanfordAIMI/CheXOne", "medgemma": "google/medgemma-1.5-4b-it",
            "maira2": "microsoft/maira-2", "unirg": "microsoft/UniRG-CXR",
            "llava-rad": "microsoft/llava-rad"}

# ---------------------------------------------------------------- prompt templates (freeze these)
# The indication, when given, is inserted verbatim (stripped) at {indication}. When it is None the
# "no indication" form is used: no history line at all (CheXOne, MedGemma, LLaVA-Rad) or the
# processor's own "N/A" section (MAIRA-2).
TEMPLATES: Dict[str, Dict[str, Optional[str]]] = {
    # CheXOne card, "Inference Mode: Instruct" (no reasoning suffix, no \boxed{}). The card has no
    # indication field: the history goes in a line before the official instruction.
    "chexone": {
        "system": None,  # Qwen2.5-VL chat template default system message is used
        "no_indication": "Write an example findings section for the CXR.",
        "with_indication": "Clinical history: {indication}\nWrite an example findings section for the CXR.",
    },
    # MedGemma 1.5 card gives no CXR report-generation prompt ("Describe this X-ray" only). Ours asks
    # for the findings section explicitly; no system turn (the 1.5 card example uses none).
    "medgemma": {
        "system": None,
        "no_indication": "Write the findings section of a radiology report for this chest X-ray.",
        "with_indication": "Clinical history: {indication}\n"
                           "Write the findings section of a radiology report for this chest X-ray.",
    },
    # MAIRA-2: official processor prompt (non-grounded reporting), frontal only, no prior, no lateral.
    # Indication goes in its own INDICATION section; technique / comparison / prior report = None, which
    # the processor renders as "N/A". The user text is built by Maira2Processor, not here.
    "maira2": {"system": None, "no_indication": "<processor: indication=N/A>",
               "with_indication": "<processor: indication={indication}>"},
    # UniRG-CXR card prompt: three content parts [text "context" intro, image, instruction]. The card shows
    # no indication format; ours adds one text part "Clinical history: ..." right after the image (inside
    # the "context"). Output "Findings: ... Impression: ..." is cut to the findings (postprocess).
    "unirg": {
        "system": None,  # Qwen3-VL chat template (no default system message)
        "context": "This is a radiology report generation task. Here is the context:",
        "history": "Clinical history: {indication}\n",
        "no_indication": "Given the image and the context, directly provide the report in the following format:\n"
                         "Findings: [write the findings] Impression: [write the impression]\n"
                         "Now write the report in the format above.",
        "with_indication": "Given the image and the context, directly provide the report in the following format:\n"
                           "Findings: [write the findings] Impression: [write the impression]\n"
                           "Now write the report in the format above.",
    },
    # LLaVA-Rad: the Exp 7 query (prompt file ext_llavarad_query, conv_vicuna_v1). It was trained without
    # an indication field: the history goes in a line before the official query.
    "llava-rad": {
        "system": None,  # conv_vicuna_v1 system message
        "no_indication": "Provide a description of the findings in the radiology image.",
        "with_indication": "Clinical history: {indication}\n"
                           "Provide a description of the findings in the radiology image.",
    },
}
DEFAULT_MAX_NEW_TOKENS = {"chexone": 512, "medgemma": 512, "maira2": 300, "unirg": 512, "llava-rad": 256}
CHEXONE_MAX_PIXELS = 512 * 512          # card: align with training
CHEXONE_MIN_PIXELS = 256 * 28 * 28      # card default comment
UNIRG_PIXELS = 262144                   # card: min_pixels = max_pixels = 262144 (512*512)
MAIRA2_SECTIONS = {"technique": None, "comparison": None, "prior_report": None}


def build_user_text(name: str, indication: Optional[str]) -> str:
    """The exact user text for ``name`` (MAIRA-2: a placeholder; its processor builds the prompt)."""
    t = TEMPLATES[name]
    ind = (indication or "").strip()
    return t["with_indication"].format(indication=ind) if ind else t["no_indication"]


# ---------------------------------------------------------------- output post-processing
_BOXED = re.compile(r"\\boxed\{(.*)\}", re.S)
_FINDINGS_HDR = re.compile(r"^\s*(?:#+\s*)?\**\s*findings\s*\**\s*:?\s*\**\s*", re.I)
_IMPRESSION = re.compile(r"(?:^|\s)(?:#+\s*)?\**\s*impression\s*\**\s*:", re.I)


def postprocess(name: str, text: str) -> str:
    """Findings text only. CheXOne: unwrap ``\\boxed{...}`` if present. CheXOne / MedGemma: drop a
    leading "Findings:" header (markdown or plain) and cut at an "IMPRESSION:" header (MedGemma appends
    one). MAIRA-2 / LLaVA-Rad: strip only."""
    text = text.strip()
    if name == "chexone":
        m = _BOXED.search(text)
        if m:
            text = m.group(1).strip()
    if name in ("chexone", "medgemma", "unirg"):
        text = _FINDINGS_HDR.sub("", text, count=1).strip()
        m = _IMPRESSION.search(text)
        if m:
            text = text[: m.start()].strip()
    return text


# ---------------------------------------------------------------- revision lookup
def hf_revision(local_dir: Path) -> Optional[str]:
    """Commit sha the local_dir snapshot was downloaded at (huggingface_hub local-dir metadata)."""
    for f in ("config.json.metadata", "model.safetensors.index.json.metadata", "README.md.metadata"):
        p = Path(local_dir) / ".cache" / "huggingface" / "download" / f
        if p.exists():
            return p.read_text().splitlines()[0].strip()
    return None


# ---------------------------------------------------------------- handle
@dataclass
class Handle:
    name: str
    model: Any
    processor: Any
    device: str
    dtype: str
    quant: Optional[str]
    revision: Optional[str]
    load_seconds: float
    extra: Dict[str, Any] = field(default_factory=dict)

    def record(self) -> Dict[str, Any]:
        return {"model": self.name, "hf_repo": HF_REPOS[self.name], "revision": self.revision,
                "local_dir": str(MODEL_DIRS[self.name].relative_to(REPO_ROOT)), "dtype": self.dtype,
                "quant": self.quant, "decoding": "greedy", "do_sample": False, "num_beams": 1,
                "default_max_new_tokens": DEFAULT_MAX_NEW_TOKENS[self.name], "templates": TEMPLATES[self.name],
                **self.extra}


def _torch_dtype(dtype: str):
    import torch

    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]


def _bnb(quant: str, dtype: str, skip: Sequence[str]):
    from transformers import BitsAndBytesConfig

    if quant == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=list(skip))
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=_torch_dtype(dtype), llm_int8_skip_modules=list(skip))


UNIRG_PATCH_EMBED_LINEAR = True


def _patch_embed_as_linear(model) -> str:
    """torch 2.9 + cuDNN runs the Qwen3-VL bf16 Conv3d patch embedding (kernel == stride) in ~8 s per
    image on this GPU. The conv is a per-patch matmul, so it is replaced by the identical linear map
    (same weights, flattened in the conv's C,T,P,P order); only the accumulation order differs."""
    import types

    import torch.nn.functional as F

    pe = model.model.visual.patch_embed

    def forward(self, hidden_states):
        w = self.proj.weight
        x = hidden_states.to(w.dtype).reshape(-1, w[0].numel())
        return F.linear(x, w.reshape(w.shape[0], -1), self.proj.bias)

    pe.forward = types.MethodType(forward, pe)
    return "conv3d as linear (same weights)"


def load_model(name: str, device: str = "cuda", dtype: str = "bf16", quant: Optional[str] = None) -> Handle:
    """Load one model. ``quant``: None (``dtype`` weights) or "4bit" (bitsandbytes NF4, vision tower,
    projector and lm_head kept in ``dtype``)."""
    if name not in MODEL_DIRS:
        raise ValueError(f"unknown model {name!r}; one of {sorted(MODEL_DIRS)}")
    if quant not in (None, "8bit", "4bit"):
        raise ValueError("quant must be None, '8bit' or '4bit'")
    t0 = time.time()
    path = str(MODEL_DIRS[name])
    extra: Dict[str, Any] = {}
    if name == "llava-rad":
        if quant or dtype != "fp16":
            raise ValueError("llava-rad runs as in Exp 7: fp16, no quantization")
        from .external_models import EXT_SETTINGS, LLAVA_RAD_SRC, LlavaRadAdapter

        ad = LlavaRadAdapter(device=device)
        rev = hf_revision(MODEL_DIRS[name])
        import subprocess

        src = subprocess.run(["git", "-C", str(LLAVA_RAD_SRC), "rev-parse", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
        extra = {"llava_rad_src_commit": src, "exp7_settings": EXT_SETTINGS, "base": "models_external/vicuna-7b-v1.5"}
        return Handle(name, ad, None, device, "fp16", None, rev, time.time() - t0, extra)

    import torch
    from transformers import AutoProcessor

    tdt = _torch_dtype(dtype)
    kw: Dict[str, Any] = {"torch_dtype": tdt, "device_map": {"": device}}
    if name == "chexone":
        from transformers import Qwen2_5_VLForConditionalGeneration

        if quant:
            kw["quantization_config"] = _bnb(quant, dtype, ["visual", "lm_head"])
        # config.json was saved by transformers 4.56 (nested text_config dict, which 4.51 cannot read);
        # the flat top-level keys hold the same values, so the nested copy is dropped. Weight keys are
        # in the 4.51 layout (model.layers.*, visual.*).
        from transformers import Qwen2_5_VLConfig

        cfg = json.loads((MODEL_DIRS[name] / "config.json").read_text())
        cfg.pop("text_config", None)
        kw["config"] = Qwen2_5_VLConfig(**cfg)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, **kw)
        proc = AutoProcessor.from_pretrained(path, min_pixels=CHEXONE_MIN_PIXELS, max_pixels=CHEXONE_MAX_PIXELS)
        extra = {"min_pixels": CHEXONE_MIN_PIXELS, "max_pixels": CHEXONE_MAX_PIXELS,
                 "repetition_penalty": model.generation_config.repetition_penalty}
    elif name == "medgemma":
        from transformers import AutoModelForImageTextToText

        if quant:
            kw["quantization_config"] = _bnb(quant, dtype, ["vision_tower", "multi_modal_projector", "lm_head"])
        model = AutoModelForImageTextToText.from_pretrained(path, **kw)
        proc = AutoProcessor.from_pretrained(path)
    elif name == "unirg":
        from transformers import Qwen3VLForConditionalGeneration

        if quant:
            kw["quantization_config"] = _bnb(quant, dtype, ["visual", "lm_head"])
        kw["dtype"] = kw.pop("torch_dtype")
        model = Qwen3VLForConditionalGeneration.from_pretrained(path, **kw)
        proc = AutoProcessor.from_pretrained(path, min_pixels=UNIRG_PIXELS, max_pixels=UNIRG_PIXELS)
        extra = {"min_pixels": UNIRG_PIXELS, "max_pixels": UNIRG_PIXELS,
                 "patch_embed": _patch_embed_as_linear(model) if UNIRG_PATCH_EMBED_LINEAR else "conv3d"}
    else:  # maira2
        from transformers import AutoModelForCausalLM

        if quant:
            kw["quantization_config"] = _bnb(quant, dtype, ["vision_tower", "multi_modal_projector", "lm_head"])
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, **kw)
        proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        extra = {"sections": MAIRA2_SECTIONS, "get_grounding": False, "views": "current frontal only"}
    proc.tokenizer.padding_side = "left"   # batched generation
    model.eval()
    import transformers

    extra.update({"transformers": transformers.__version__, "torch": torch.__version__})
    return Handle(name, model, proc, device, dtype, quant, hf_revision(MODEL_DIRS[name]), time.time() - t0, extra)


# ---------------------------------------------------------------- inputs
def _rgb(img):
    return img.convert("RGB") if img.mode != "RGB" else img


def build_inputs(h: Handle, frontals: Sequence[Any], indications: Sequence[Optional[str]]):
    """Model inputs for a batch (left-padded). Also returns the rendered prompt strings."""
    p = h.processor
    if h.name == "maira2":
        texts, images = [], []
        for img, ind in zip(frontals, indications):
            t, ims = p.format_reporting_input(current_frontal=img, current_lateral=None, prior_frontal=None,
                                              indication=(ind or "").strip() or None, get_grounding=False,
                                              **MAIRA2_SECTIONS)
            texts.append(t)
            images += ims
        return p(text=texts, images=images, return_tensors="pt", padding=True), texts
    msgs = []
    for img, ind in zip(frontals, indications):
        if h.name == "unirg":
            t = TEMPLATES["unirg"]
            content = [{"type": "text", "text": t["context"]}, {"type": "image", "image": _rgb(img)}]
            if (ind or "").strip():
                content.append({"type": "text", "text": t["history"].format(indication=ind.strip())})
            content.append({"type": "text", "text": build_user_text("unirg", ind)})
        else:
            content = [{"type": "image", "image": _rgb(img)}, {"type": "text", "text": build_user_text(h.name, ind)}]
        msgs.append([{"role": "user", "content": content}])
    texts = [p.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    if h.name in ("chexone", "unirg"):
        from qwen_vl_utils import process_vision_info

        image_inputs = []
        for m in msgs:
            ims, _ = process_vision_info(m)   # as on both cards; the processor then resizes to its pixel bounds
            image_inputs += ims
        enc = p(text=texts, images=image_inputs, padding=True, return_tensors="pt")
    else:  # medgemma
        enc = p(text=texts, images=[[_rgb(i)] for i in frontals], padding=True, return_tensors="pt")
    return enc, texts


# ---------------------------------------------------------------- generation
def generate_batch(h: Handle, frontals: Sequence[Any], indications: Optional[Sequence[Optional[str]]] = None,
                   max_new_tokens: Optional[int] = None, return_meta: bool = False):
    """Greedy findings for a batch of frontal PIL images. Returns texts (or dicts with meta)."""
    indications = list(indications) if indications is not None else [None] * len(frontals)
    mnt = max_new_tokens or DEFAULT_MAX_NEW_TOKENS[h.name]
    if h.name == "llava-rad":
        return [_llava_one(h, f, i, mnt, return_meta) for f, i in zip(frontals, indications)]
    import torch

    enc, _ = build_inputs(h, frontals, indications)
    enc = enc.to(h.device)
    if "pixel_values" in enc and enc["pixel_values"].is_floating_point():
        enc["pixel_values"] = enc["pixel_values"].to(_torch_dtype(h.dtype))
    gen_kw = {"max_new_tokens": mnt, "do_sample": False, "num_beams": 1, "use_cache": True,
              "temperature": None, "top_p": None, "top_k": None}
    with torch.inference_mode():
        out = h.model.generate(**enc, **gen_kw)
    new = out[:, enc["input_ids"].shape[1]:]
    tok = h.processor.tokenizer
    res = []
    eos = h.model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    for row in new:
        ids = row.tolist()
        n = next((k + 1 for k, t in enumerate(ids) if t in eos), len(ids))
        raw = tok.decode(row, skip_special_tokens=True)
        if h.name == "maira2":
            raw = h.processor.convert_output_to_plaintext_or_grounded_sequence(raw.lstrip())
        text = postprocess(h.name, raw)
        stop = "eos" if any(t in eos for t in ids) else "max_new_tokens"
        res.append({"text": text, "raw": raw, "n_new_tokens": n, "stop_reason": stop} if return_meta else text)
    return res


def generate(h: Handle, frontal: Any, indication: Optional[str] = None, max_new_tokens: Optional[int] = None) -> str:
    """Greedy findings text for one frontal PIL image."""
    return generate_batch(h, [frontal], [indication], max_new_tokens)[0]


def _llava_one(h: Handle, img, indication, mnt, return_meta):
    """LLaVA-Rad keeps its own preprocessing: the PIL image is written as a lossless PNG and passed by
    path (as Exp 7 does for corrupted images); the prompt is rebuilt with the Exp 9 query."""
    from .external_models import EXT_SETTINGS, ext_prompt

    ad = h.model
    if mnt != EXT_SETTINGS["max_new_tokens"]:
        raise ValueError("llava-rad max_new_tokens is fixed at the Exp 7 value (256)")
    ad.prompt = ext_prompt(build_user_text("llava-rad", indication), EXT_SETTINGS["conv_mode"])
    with tempfile.TemporaryDirectory() as d:
        q = Path(d) / "img.png"
        _rgb(img).save(q)
        r = ad.generate([q])[0]
    r = {**r, "raw": r["text"], "text": postprocess("llava-rad", r["text"])}
    return r if return_meta else r["text"]


def prompt_preview(name: str, indication: Optional[str]) -> str:
    """Rendered prompt string without loading weights (processor / tokenizer only)."""
    if name == "llava-rad":
        from .external_models import ext_prompt

        return ext_prompt(build_user_text(name, indication))
    from PIL import Image
    from transformers import AutoProcessor

    kw = {"trust_remote_code": True} if name == "maira2" else {}
    if name == "chexone":
        kw = {"min_pixels": CHEXONE_MIN_PIXELS, "max_pixels": CHEXONE_MAX_PIXELS}
    if name == "unirg":
        kw = {"min_pixels": UNIRG_PIXELS, "max_pixels": UNIRG_PIXELS}
    h = Handle(name, None, AutoProcessor.from_pretrained(str(MODEL_DIRS[name]), **kw), "cpu", "bf16", None, None, 0.0)
    return build_inputs(h, [Image.new("L", (512, 512))], [indication])[1][0]


if __name__ == "__main__":  # print the rendered templates (no weights loaded)
    import sys

    for n in sys.argv[1:] or ["chexone", "medgemma", "maira2"]:
        for ind in (None, "Shortness of breath."):
            print(json.dumps({"model": n, "indication": ind, "prompt": prompt_preview(n, ind)}))
