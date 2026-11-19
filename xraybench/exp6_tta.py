"""Experiment 6 U6b: mild, seeded test-time augmentation of a stored chest X-ray (DESIGN_DRAFT 4, D5).

One augmentation per study: isotropic scale about the image centre by s ~ U[0.95, 1.05] (PIL affine,
bicubic; the uncovered border after a zoom-out is filled with the image mean) and brightness x b ~
U[0.9, 1.1], clipped to uint8. Parameters come from ``perturbations.rng_for(seed, "exp6_tta", study_id)``,
so they do not depend on order or batch. Pure numpy / PIL.
"""
from __future__ import annotations

import json
from typing import Dict, Sequence

import numpy as np
import pandas as pd

SEED = 20261015
SCALE = (0.95, 1.05)
BRIGHTNESS = (0.9, 1.1)


def params_for(study_id: str, seed: int = SEED) -> Dict[str, float]:
    from .perturbations import rng_for

    rng = rng_for(seed, "exp6_tta", str(study_id))
    return {"scale": float(rng.uniform(*SCALE)), "brightness": float(rng.uniform(*BRIGHTNESS))}


def realise(study_ids: Sequence[str], seed: int = SEED) -> pd.DataFrame:
    rows = [{"key": f"tta|{s}", "kind": "tta", "study_id": str(s), "ok": "1",
             "params_json": json.dumps(params_for(s, seed))} for s in study_ids]
    return pd.DataFrame(rows)


def apply(gray: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    """uint8 H x W -> augmented uint8 H x W (same size)."""
    from PIL import Image

    g = np.asarray(gray)
    if g.ndim != 2 or g.dtype != np.uint8:
        raise ValueError("expected a 2-D uint8 grayscale image")
    s, b = float(params["scale"]), float(params["brightness"])
    h, w = g.shape
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    # output (x, y) samples input ((x - cx)/s + cx, (y - cy)/s + cy)
    coeffs = (1 / s, 0.0, cx - cx / s, 0.0, 1 / s, cy - cy / s)
    fill = int(round(float(g.mean())))
    im = Image.fromarray(np.ascontiguousarray(g), mode="L").transform((w, h), Image.AFFINE, coeffs,
                                                                         resample=Image.BICUBIC, fillcolor=fill)
    out = np.asarray(im, dtype=np.float64) * b
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def describe(seed: int = SEED) -> Dict[str, object]:
    return {"scale": list(SCALE), "brightness": list(BRIGHTNESS), "seed": seed,
            "rng": "perturbations.rng_for(seed, 'exp6_tta', study_id): uniform scale, then uniform brightness",
            "geometry": "PIL affine about the centre, bicubic, border = image mean", "intensity": "x b, round, clip 0-255"}
