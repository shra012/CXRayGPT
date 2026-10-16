"""ImageNet-pretrained CNN classifiers for the 14-label multi-label task (Experiment 2).

Backbones come from torchvision with ImageNet-1k weights; the classification head is
replaced by a freshly initialised ``Linear(features, 14)`` producing logits (BCE with
logits). Inputs are 3-channel ImageNet-normalised tensors (grey replicated, see
``xraybench.data``).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
import torchvision

from xraybench import LABELS

MODEL_SPECS = {
    "densenet121": {
        "builder": torchvision.models.densenet121,
        "weights": torchvision.models.DenseNet121_Weights.IMAGENET1K_V1,
    },
    "convnext_tiny": {
        "builder": torchvision.models.convnext_tiny,
        "weights": torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
    },
}


def build_model(name: str, *, num_classes: int = len(LABELS), pretrained: bool = True) -> nn.Module:
    if name not in MODEL_SPECS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[name]
    model = spec["builder"](weights=spec["weights"] if pretrained else None)
    if name == "densenet121":
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        nn.init.zeros_(model.classifier.bias)
    else:  # convnext_tiny: classifier = [LayerNorm2d, Flatten, Linear]
        old = model.classifier[2]
        model.classifier[2] = nn.Linear(old.in_features, num_classes)
        nn.init.trunc_normal_(model.classifier[2].weight, std=0.02)
        nn.init.zeros_(model.classifier[2].bias)
    return model


def weights_record(name: str) -> dict:
    """Identifier, URL and local-file SHA-256 of the pretrained weights (run record)."""
    weights = MODEL_SPECS[name]["weights"]
    url = weights.url
    local = Path(torch.hub.get_dir()) / "checkpoints" / Path(url).name
    sha = None
    if local.exists():
        h = hashlib.sha256()
        with open(local, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                h.update(block)
        sha = h.hexdigest()
    return {
        "architecture": name,
        "weights": f"{type(weights).__name__}.{weights.name}",
        "url": url,
        "file_sha256": sha,
        "torchvision": torchvision.__version__,
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
