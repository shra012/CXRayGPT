"""Experiment 2b step 2: frozen image encoders for the token caches (STEP2_DESIGN_DRAFT sections 1, 3, 4).

* **RAD-DINO** (``microsoft/rad-dino`` @ ``110cbc18``, MIT, research use only;
  ``EXTERNAL_MODELS_2B.md``): ``transformers.Dinov2Model`` (ViT-B/14, 12 layers, 768), its own
  ``BitImageProcessor`` (shortest edge -> 518 bicubic, centre-crop 518, rescale 1/255,
  mean/std 0.5307 / 0.2583, grey -> RGB). ``last_hidden_state`` (after the final LayerNorm) is
  CLS + 37 x 37 patches; the cache keeps CLS + the 12 x 12 adaptive average pool of the patch
  grid = **145 x 768** (:func:`pool_cls_grid`).
* **BiomedCLIP-CXR** (LLaVA-Rad's vision tower; local, hash-verified in Exp 2): the timm
  ``vit_base_patch14_dinov2`` trunk at 518 px with the checkpoint's ``visual.trunk`` weights;
  hidden state **layer -2** (output of block 11 of 12, no final norm; LLaVA-Rad's
  ``mm_vision_select_layer``), pooled the same way. Preprocessing = open_clip's 518 eval
  transform (shorter side -> 518 bicubic, centre-crop, CLIP mean/std). Probe only unless it wins
  the P-gate.
* **C2-comp** (ConvNeXt-T, P2 recipe, trained on locked train minus the generator patients):
  stage-4 map ``features(x)`` = 768 x 7 x 7 before the classifier head, flattened row-major to
  **49 x 768**. Input = the P2 eval transform (letterbox to 224, ImageNet normalisation; the
  ``LockedCohortDataset`` path, no augmentation).

All encoders are frozen (eval mode, no grads). Nothing here reads MIMIC data by itself.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F

from . import REPO_ROOT

# ------------------------------------------------------------------ weights (EXTERNAL_MODELS_2B.md)
RADDINO_DIR = REPO_ROOT / "models_external" / "rad-dino"
RADDINO_REPO = "microsoft/rad-dino"
RADDINO_REVISION = "110cbc18d5133582e320b43d53bf5c44e410c936"
RADDINO_SHA256 = {
    "model.safetensors": "dbfb9f54459c38773505de64a6ab7807bdcb392610fe1e697166342e43fb91ae",
    "config.json": "89daf9751d9576d586dedf9543c1083211611fa3a36908db7a799b3ce7c68ede",
    "preprocessor_config.json": "c537fc995c30e2353f07253899618d60e9eae3d5f82473778602c007c6523b56",
}
BCLIPCXR_CKPT = REPO_ROOT / "models_external" / "llava-rad" / "biomedclipcxr_518_checkpoint.pt"
BCLIPCXR_SHA256 = "698b1afcaf07365ec60bcaba3f1e96f556f5c40e5f405db424bb4a9221144319"
BCLIPCXR_TIMM = "vit_base_patch14_dinov2"
BCLIPCXR_SELECT_LAYER = -2

IMAGE_SIZE_518 = 518
POOL_GRID = 12
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_raddino(directory=RADDINO_DIR) -> Dict[str, str]:
    out = {}
    for name, want in RADDINO_SHA256.items():
        got = sha256_file(Path(directory) / name)
        if got != want:
            raise RuntimeError(f"rad-dino {name}: sha256 mismatch ({got[:12]}... != {want[:12]}...)")
        out[name] = got
    return out


# ------------------------------------------------------------------ pooling
def pool_cls_grid(hidden: torch.Tensor, grid: int = POOL_GRID) -> torch.Tensor:
    """(B, 1 + S*S, D) [CLS, row-major patches] -> (B, 1 + grid*grid, D) fp32:
    CLS, then ``adaptive_avg_pool2d`` of the S x S patch grid to ``grid`` x ``grid`` (row-major)."""
    if hidden.dim() != 3:
        raise ValueError("expected (B, tokens, dim)")
    cls, patches = hidden[:, :1].float(), hidden[:, 1:].float()
    b, n, d = patches.shape
    side = int(round(n ** 0.5))
    if side * side != n:
        raise ValueError(f"{n} patch tokens do not form a square grid")
    x = patches.transpose(1, 2).reshape(b, d, side, side)
    pooled = F.adaptive_avg_pool2d(x, grid).flatten(2).transpose(1, 2)
    return torch.cat([cls, pooled], dim=1)


def probe_vector(tokens: torch.Tensor, source: str) -> torch.Tensor:
    """P-gate probe input (design section 3): EVA = mean of the 32 Q-Former tokens; RAD-DINO /
    BiomedCLIP-CXR = [CLS (+) mean of the 144 pooled tokens]."""
    t = tokens.float()
    if source == "qformer":
        return t.mean(dim=1)
    return torch.cat([t[:, 0], t[:, 1:].mean(dim=1)], dim=1)


def _autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision in ("fp16", "bf16"):
        return torch.autocast("cuda", dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
    return contextlib.nullcontext()


# ------------------------------------------------------------------ RAD-DINO
def build_raddino_transform(directory=RADDINO_DIR) -> Callable[[str], torch.Tensor]:
    """``path -> 3 x 518 x 518`` float32 through RAD-DINO's own ``BitImageProcessor``."""
    from PIL import Image
    from transformers import AutoImageProcessor

    proc = AutoImageProcessor.from_pretrained(str(directory), local_files_only=True)

    def load(path) -> torch.Tensor:
        with Image.open(path) as im:
            im = im.convert("RGB")
            return proc(images=im, return_tensors="pt")["pixel_values"][0]

    load.processor_config = proc.to_dict()  # type: ignore[attr-defined]
    return load


def raddino_processor_record(directory=RADDINO_DIR) -> Dict[str, object]:
    cfg = json.loads((Path(directory) / "preprocessor_config.json").read_text())
    return {k: cfg.get(k) for k in ("image_processor_type", "size", "crop_size", "resample", "do_center_crop",
                                    "do_rescale", "rescale_factor", "do_normalize", "image_mean", "image_std",
                                    "do_convert_rgb")}


class FrozenTokenEncoder(nn.Module):
    """Base: frozen, always eval, ``encode(images) -> {source: (B, T, D) fp32}``."""

    source = "?"

    def train(self, mode: bool = True):
        return super().train(False)

    def _freeze(self):
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()


class RadDinoEncoder(FrozenTokenEncoder):
    source = "raddino"

    def __init__(self, model: nn.Module, precision: str = "fp16", info: Optional[dict] = None):
        super().__init__()
        self.model, self.precision, self.info = model, precision, info or {}
        self._freeze()

    @classmethod
    def build(cls, directory=RADDINO_DIR, *, precision: str = "fp16", device: str = "cuda",
              verify_sha: bool = True) -> "RadDinoEncoder":
        from transformers import Dinov2Model

        info = {"repo": RADDINO_REPO, "revision": RADDINO_REVISION, "dir": str(directory),
                "processor": raddino_processor_record(directory), "precision": precision}
        if verify_sha:
            info["sha256"] = verify_raddino(directory)
        model = Dinov2Model.from_pretrained(str(directory), local_files_only=True, torch_dtype=torch.float32)
        info["parameters"] = int(sum(p.numel() for p in model.parameters()))
        info["layer"] = "last_hidden_state (after final LayerNorm)"
        return cls(model, precision, info).to(device)

    @torch.no_grad()
    def hidden(self, images: torch.Tensor) -> torch.Tensor:
        device = next(self.parameters()).device
        with _autocast(device, self.precision):
            return self.model(pixel_values=images.to(device)).last_hidden_state

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {self.source: pool_cls_grid(self.hidden(images))}


# ------------------------------------------------------------------ BiomedCLIP-CXR (probe; optional arm)
def build_openclip518_transform(size: int = IMAGE_SIZE_518) -> Callable[[str], torch.Tensor]:
    """open_clip 2.23 eval transform at 518 (``image_transform(518, is_train=False)``)."""
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms.functional import InterpolationMode

    tf = transforms.Compose([transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
                             transforms.CenterCrop(size), transforms.ToTensor(),
                             transforms.Normalize(CLIP_MEAN, CLIP_STD)])

    def load(path) -> torch.Tensor:
        with Image.open(path) as im:
            return tf(im.convert("RGB"))

    return load


def _bclip_safe_globals():
    import _codecs

    import numpy

    return [_codecs.encode, numpy.core.multiarray.scalar, numpy.dtype] + [
        type(numpy.dtype(t)) for t in ("float32", "float64", "int64", "int32", "bool")]


class BiomedClipCxrEncoder(FrozenTokenEncoder):
    source = "biomedclipcxr"

    def __init__(self, trunk: nn.Module, precision: str = "fp16", info: Optional[dict] = None,
                 select_layer: int = BCLIPCXR_SELECT_LAYER):
        super().__init__()
        self.trunk, self.precision, self.info, self.select_layer = trunk, precision, info or {}, select_layer
        self._freeze()

    @staticmethod
    def make_trunk(img_size: int = IMAGE_SIZE_518, **kw) -> nn.Module:
        import timm

        return timm.create_model(BCLIPCXR_TIMM, pretrained=False, img_size=img_size, num_classes=0, **kw)

    @classmethod
    def build(cls, checkpoint=BCLIPCXR_CKPT, *, precision: str = "fp16", device: str = "cuda",
              verify_sha: bool = True) -> "BiomedClipCxrEncoder":
        info = {"checkpoint": str(checkpoint), "timm_model": BCLIPCXR_TIMM, "img_size": IMAGE_SIZE_518,
                "select_layer": BCLIPCXR_SELECT_LAYER, "precision": precision,
                "preprocessing": "open_clip 518 eval: Resize(518, bicubic, shorter side) -> CenterCrop(518) -> CLIP mean/std"}
        if verify_sha:
            got = sha256_file(checkpoint)
            if got != BCLIPCXR_SHA256:
                raise RuntimeError("biomedclipcxr checkpoint sha256 mismatch")
            info["sha256"] = got
        torch.serialization.add_safe_globals(_bclip_safe_globals())
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        prefix = "module.visual.trunk."
        trunk_state = {k[len(prefix):]: v.float() for k, v in state.items() if k.startswith(prefix)}
        trunk = cls.make_trunk()
        msg = trunk.load_state_dict(trunk_state, strict=False)
        missing = [k for k in msg.missing_keys]
        if missing or msg.unexpected_keys:
            raise RuntimeError(f"BiomedCLIP-CXR trunk load: missing {missing[:3]}, unexpected {list(msg.unexpected_keys)[:3]}")
        info["parameters"] = int(sum(p.numel() for p in trunk.parameters()))
        return cls(trunk, precision, info).to(device)

    @torch.no_grad()
    def hidden(self, images: torch.Tensor) -> torch.Tensor:
        """Hidden state ``select_layer`` of [embeddings, block 1..12] (LLaVA-Rad VisionTower)."""
        device = next(self.parameters()).device
        v = self.trunk
        with _autocast(device, self.precision):
            h = v.norm_pre(v._pos_embed(v.patch_embed(images.to(device))))
            states = [h]
            for blk in v.blocks:
                h = blk(h)
                states.append(h)
            return states[self.select_layer]

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {self.source: pool_cls_grid(self.hidden(images))}


# ------------------------------------------------------------------ C2-comp (ConvNeXt-T stage 4)
class ConvNeXtStage4Encoder(FrozenTokenEncoder):
    source = "c2comp"

    def __init__(self, model: nn.Module, precision: str = "fp32", info: Optional[dict] = None):
        super().__init__()
        self.model, self.precision, self.info = model, precision, info or {}
        self._freeze()

    @classmethod
    def build(cls, checkpoint, *, expected_sha256: Optional[str] = None, precision: str = "fp32",
              device: str = "cuda") -> "ConvNeXtStage4Encoder":
        from .models_cnn import build_model

        got = sha256_file(checkpoint)
        if expected_sha256 is not None and got != expected_sha256:
            raise RuntimeError(f"C2-comp checkpoint sha256 {got[:12]}... != recorded {expected_sha256[:12]}...")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = build_model("convnext_tiny", pretrained=False)
        model.load_state_dict(payload["model"])
        info = {"checkpoint": str(checkpoint), "checkpoint_sha256": got, "architecture": "convnext_tiny",
                "layer": "features (stage 4, 768 x 7 x 7, before avgpool/LayerNorm2d/Linear)",
                "precision": precision, "preprocessing": "P2 eval: letterbox to 224 (zero pad), ImageNet mean/std",
                "payload_meta": {k: payload.get(k) for k in ("model_id", "variant", "seed", "epochs")}}
        return cls(model, precision, info).to(device)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """``images``: (B, 3, 224, 224) ImageNet-normalised (``xraybench.data.normalize_batch``)."""
        device = next(self.parameters()).device
        with _autocast(device, self.precision):
            fmap = self.model.features(images.to(device))
        return {self.source: fmap.float().flatten(2).transpose(1, 2)}
