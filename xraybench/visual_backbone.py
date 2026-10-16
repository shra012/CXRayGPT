"""Frozen image path of the Experiment 2 system: EVA ViT-g/14 -> ln_vision -> BLIP-2 Q-Former.

DESIGN.md section 2 (shared backbone): a deterministic 224 px transform (the legacy
random-crop train processor is removed) -> EVA ViT-g/14 (fp16, frozen) -> BLIP-2 Q-Former
with 32 query tokens -> 32 x 768. ``llama_proj`` (768 -> 4096) is *not* part of this module:
it is trainable in most variants and lives in ``xraybench.cached_classifiers`` /
``xraybench.generator``.

The construction follows upstream XRayGPT / MiniGPT-4 (``xraygpt/models/blip2.py``,
``mini_gpt4.py`` at commit d0baa6a0): ``init_Qformer(32, 1408, cross_attention_freq=2)`` with
the bert-base-uncased config, the Q-Former text heads removed (``cls``, word and position
embeddings, text FFNs), BLIP-2 weights from ``blip2_pretrained_flant5xxl.pth`` loaded
non-strictly, an fp32-computing ``LayerNorm`` as ``ln_vision``, and the ViT weights converted
to fp16 (``vit_precision: fp16``). The vendored model code is in
``xraybench/third_party/xraygpt`` (CC BY-NC-SA 4.0 / BSD-3, see its NOTICE).

Image transform (fixed a priori; "per backbone family", DESIGN_DRAFT section 5):
``blip2_eval_224`` = upstream ``Blip2ImageEvalProcessor(224)``: PIL RGB ->
``Resize((224, 224), bicubic)`` (no aspect-preserving pad, the upstream behaviour) ->
``ToTensor`` -> ``Normalize(CLIP mean/std)``. It is deterministic. ``letterbox_224_clip``
(zero-pad to square, then the same resize/normalisation) is provided only as a documented
alternative; it is not the default.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
TORCH_HUB = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch")) / "hub" / "checkpoints"

# Weights (EXTERNAL_MODELS.md section 3 and 2.1; all re-hashed 2026-10-16, identical).
EVA_VIT_G_PATH = TORCH_HUB / "eva_vit_g.pth"
EVA_VIT_G_SHA256 = "99d2bb36c6b52c94fe6e2e12373afb27de57ae81378c3d8c53bf0e83b0f4275f"
EVA_VIT_G_URL = "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth"
BLIP2_QFORMER_PATH = TORCH_HUB / "blip2_pretrained_flant5xxl.pth"
BLIP2_QFORMER_SHA256 = "4b3839ea6c617f315ead9bf4036bbb0f0cf6bf62695ecfc14968ea626af03a29"
BLIP2_QFORMER_URL = ("https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/"
                     "blip2_pretrained_flant5xxl.pth")
MINIGPT4_PROJ_PATH = REPO_ROOT / "prerained_minigpt4_7b_weights.pth"
MINIGPT4_PROJ_SHA256 = "017a9ed588a11ed383711003cf50cf675191420a04689f682fb56fa9bbb8dcbb"
XRAYGPT_RELEASE_PATH = REPO_ROOT / "models_external" / "xraygpt_release" / "xraygpt_pretrained1.pth"
XRAYGPT_RELEASE_SHA256 = "13d541670ada1f952a969a1f8fca1608c7072c5379c6e2a1533ffea939190f45"
VICUNA_RADIOLOGY_PATH = REPO_ROOT / "Vicuna_Radiology_fp16"

NUM_QUERY_TOKENS = 32
QFORMER_DIM = 768
VIT_DIM = 1408
VIT_TOKENS = 257          # 16 x 16 patches + CLS at 224 px
IMAGE_SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
TRANSFORMS = ("blip2_eval_224", "letterbox_224_clip")
DEFAULT_TRANSFORM = "blip2_eval_224"


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_weights(path, expected: str, what: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"{what}: sha256 mismatch for {path} ({actual[:12]}... != {expected[:12]}...)")
    return actual


# ------------------------------------------------------------------ transforms
def build_image_transform(name: str = DEFAULT_TRANSFORM, size: int = IMAGE_SIZE) -> Callable[[str], torch.Tensor]:
    """Return ``path -> 3 x size x size float32`` (deterministic)."""
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms.functional import InterpolationMode

    if name not in TRANSFORMS:
        raise ValueError(f"unknown transform {name!r}; choose from {TRANSFORMS}")
    tail = transforms.Compose([
        transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])

    def load(path) -> torch.Tensor:
        with Image.open(path) as im:
            im = im.convert("RGB")       # stored JPEGs are grey; replicated to 3 channels (upstream)
            if name == "letterbox_224_clip":
                w, h = im.size
                side = max(w, h)
                canvas = Image.new("RGB", (side, side), (0, 0, 0))
                canvas.paste(im, ((side - w) // 2, (side - h) // 2))
                im = canvas
            return tail(im)

    load.transform_name = name  # type: ignore[attr-defined]
    return load


# ------------------------------------------------------------------ modules
class LayerNorm(nn.LayerNorm):
    """BLIP-2 LayerNorm: computes in fp32, returns the input dtype (blip2.py)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        return super().forward(x.type(torch.float32)).type(orig)


def qformer_bert_config(num_query_token: int = NUM_QUERY_TOKENS, vision_width: int = VIT_DIM,
                        cross_attention_freq: int = 2, **overrides):
    """bert-base-uncased config with the BLIP-2 cross-attention settings.

    Upstream calls ``BertConfig.from_pretrained("bert-base-uncased")``; the local HF cache is
    tried first (offline), and the transformers defaults (numerically identical to
    bert-base-uncased: vocab 30522, 12 x 768, 12 heads, FFN 3072, 512 positions) are the
    fallback, so no network access is ever needed."""
    from transformers import BertConfig

    try:
        cfg = BertConfig.from_pretrained("bert-base-uncased", local_files_only=True)
        cfg.xraybench_config_source = "hf_cache:bert-base-uncased"
    except Exception:  # noqa: BLE001 - offline fallback, recorded
        cfg = BertConfig()
        cfg.xraybench_config_source = "transformers_default_bert_base"
    cfg.encoder_width = vision_width
    cfg.add_cross_attention = True
    cfg.cross_attention_freq = cross_attention_freq
    cfg.query_length = num_query_token
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class QFormerEncoder(nn.Module):
    """BLIP-2 Q-Former + learned queries, MiniGPT-4 configuration: ViT tokens -> (B, 32, 768).

    ``vit_tokens`` must already be ``ln_vision``-normalised (that is what the feature cache
    stores, so C5 can train this module on cached ViT tokens)."""

    def __init__(self, bert_config=None, num_query_token: int = NUM_QUERY_TOKENS):
        super().__init__()
        from .third_party.xraygpt.qformer import BertLMHeadModel

        cfg = bert_config or qformer_bert_config(num_query_token)
        qformer = BertLMHeadModel(config=cfg)
        # MiniGPT-4 removes the text-side parts (they are unused for query-only encoding).
        qformer.cls = None
        qformer.bert.embeddings.word_embeddings = None
        qformer.bert.embeddings.position_embeddings = None
        for layer in qformer.bert.encoder.layer:
            layer.output = None
            layer.intermediate = None
        self.Qformer = qformer
        self.query_tokens = nn.Parameter(torch.zeros(1, num_query_token, cfg.hidden_size))
        self.query_tokens.data.normal_(mean=0.0, std=cfg.initializer_range)
        self.config = cfg

    def forward(self, vit_tokens: torch.Tensor) -> torch.Tensor:
        atts = torch.ones(vit_tokens.shape[:-1], dtype=torch.long, device=vit_tokens.device)
        query = self.query_tokens.expand(vit_tokens.shape[0], -1, -1)
        out = self.Qformer.bert(query_embeds=query, encoder_hidden_states=vit_tokens,
                                encoder_attention_mask=atts, return_dict=True)
        return out.last_hidden_state

    def load_blip2(self, path=BLIP2_QFORMER_PATH, ln_vision: Optional[nn.Module] = None) -> Dict[str, object]:
        """Load ``Qformer.*``/``query_tokens`` (and ``ln_vision.*`` if given) from a BLIP-2 checkpoint."""
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        own = {k: v for k, v in state.items() if k.startswith("Qformer.") or k == "query_tokens"}
        msg = self.load_state_dict(own, strict=False)
        unexpected = list(msg.unexpected_keys)
        missing = list(msg.missing_keys)
        if ln_vision is not None:
            ln_vision.load_state_dict({"weight": state["ln_vision.weight"], "bias": state["ln_vision.bias"]})
        # Upstream loads non-strictly; the removed text parts are the only expected leftovers.
        bad_missing = [k for k in missing if "position_ids" not in k]
        if bad_missing:
            raise RuntimeError(f"Q-Former weights missing {len(bad_missing)} keys, e.g. {bad_missing[:3]}")
        return {"missing": missing, "unexpected_n": len(unexpected), "unexpected_examples": unexpected[:5],
                "ignored_other_keys": sorted({k.split(".")[0] for k in state if k not in own})}


class VisualBackbone(nn.Module):
    """Frozen EVA ViT-g + ln_vision + Q-Former (eval mode, no grads).

    ``encode(images)`` returns ``{"vit": (B, 257, 1408) post-ln_vision, "qformer": (B, 32, 768)}``.
    ``precision='fp16'`` is the upstream setting (fp16 ViT weights, fp16 autocast on CUDA).
    ``precision='fp32'`` keeps fp32 weights (CPU, as upstream ``vit_to_cpu``)."""

    def __init__(self, visual_encoder: nn.Module, ln_vision: nn.Module, qformer: QFormerEncoder,
                 precision: str = "fp16", info: Optional[dict] = None):
        super().__init__()
        if precision not in ("fp16", "fp32"):
            raise ValueError("precision must be fp16 or fp32")
        self.visual_encoder, self.ln_vision, self.qformer = visual_encoder, ln_vision, qformer
        self.precision = precision
        self.info = info or {}
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):  # frozen: always eval (upstream disabled_train)
        return super().train(False)

    def _autocast(self, device: torch.device):
        if device.type == "cuda" and self.precision == "fp16":
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def encode(self, images: torch.Tensor, want_vit: bool = True) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        images = images.to(device)
        if self.precision == "fp16" and device.type == "cuda":
            images = images.half()
        with self._autocast(device):
            vit = self.ln_vision(self.visual_encoder(images))
            q = self.qformer(vit)
        out = {"qformer": q}
        if want_vit:
            out["vit"] = vit
        return out

    @classmethod
    def build(cls, *, eva_path=EVA_VIT_G_PATH, qformer_path=BLIP2_QFORMER_PATH, precision: str = "fp16",
              device: str = "cuda", verify_sha: bool = True, img_size: int = IMAGE_SIZE) -> "VisualBackbone":
        from .third_party.xraygpt.eva_vit import create_eva_vit_g

        info = {"eva_vit_g": {"path": str(eva_path)}, "blip2_qformer": {"path": str(qformer_path)},
                "precision": precision, "img_size": img_size, "drop_path_rate": 0.0}
        if verify_sha:
            info["eva_vit_g"]["sha256"] = verify_weights(eva_path, EVA_VIT_G_SHA256, "eva_vit_g.pth")
            info["blip2_qformer"]["sha256"] = verify_weights(qformer_path, BLIP2_QFORMER_SHA256,
                                                             "blip2_pretrained_flant5xxl.pth")
        vit = create_eva_vit_g(img_size, drop_path_rate=0.0, use_checkpoint=False, precision=precision,
                               weights_path=str(eva_path))
        inc = vit.incompatible_keys
        info["eva_vit_g"]["missing_keys"] = list(inc.missing_keys)
        info["eva_vit_g"]["unexpected_keys_n"] = len(inc.unexpected_keys)   # block 39 + head (upstream drops them)
        ln_vision = LayerNorm(vit.num_features)
        qformer = QFormerEncoder()
        info["blip2_qformer"]["load"] = qformer.load_blip2(qformer_path, ln_vision=ln_vision)
        info["blip2_qformer"]["bert_config_source"] = getattr(qformer.config, "xraybench_config_source", None)
        model = cls(vit, ln_vision, qformer, precision=precision, info=info)
        return model.to(device)


def load_llama_proj_init(path=MINIGPT4_PROJ_PATH, expected_sha256: Optional[str] = MINIGPT4_PROJ_SHA256
                         ) -> Dict[str, torch.Tensor]:
    """``llama_proj.{weight,bias}`` (fp32) from a MiniGPT-4 / XRayGPT projection checkpoint."""
    if expected_sha256 is not None:
        verify_weights(path, expected_sha256, Path(path).name)
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    out = {"weight": state["llama_proj.weight"].float(), "bias": state["llama_proj.bias"].float()}
    if tuple(out["weight"].shape) != (4096, QFORMER_DIM):
        raise RuntimeError(f"unexpected llama_proj shape {tuple(out['weight'].shape)}")
    return out


def tensor_digest(t: torch.Tensor) -> str:
    """sha256 of a tensor's bytes (for run records of initial weights)."""
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().float().numpy()).tobytes()).hexdigest()
