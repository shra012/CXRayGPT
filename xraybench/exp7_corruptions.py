"""Experiment 7 robustness corruptions R1-R6 (DESIGN.md section 5): graded, deterministic, uint8 in/out.

Every corruption maps a 2-D ``uint8`` grey image (the stored 1,024 px image, before any model's own
preprocessing) to a ``uint8`` image of the same shape. The parameter scale of each family:

| Family | ``param`` | identity |
|---|---|---|
| R1 Gaussian noise | additive sigma (grey levels) | 0 |
| R2 Gaussian blur | sigma in pixels of the stored image | 0 |
| R3 JPEG re-compression | quality q (OpenCV, 1..100) | q >= 101 (no re-encode) |
| R4 Resolution | target long side s (px): INTER_AREA down to s, INTER_LINEAR back | s >= long side |
| R5 Contrast | a = abs(log gamma); gamma = exp(+a) or exp(-a), sign seeded | 0 |
| R6 Rotation | degrees about the centre, sign seeded, bilinear, black border | 0 |

Randomness (noise field, gamma sign, rotation sign) comes from
``perturbations.rng_for(20261015, "exp7", family, study_id, level)``: seed, study and level, as
DESIGN.md section 5 fixes. The identity parameter returns a bit-exact copy.

``mean_ssim`` is the model-free level criterion (D7): structural similarity of the corrupted to the
original image (``skimage.metrics.structural_similarity``, data range 255, default 7 x 7 window).
No model output enters any level choice.
"""
from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np

from .perturbations import rng_for

SEED = 20261015
FAMILIES = ("R1", "R2", "R3", "R4", "R5", "R6")
FAMILY_NAMES = {"R1": "gaussian_noise", "R2": "gaussian_blur", "R3": "jpeg", "R4": "resolution",
                "R5": "contrast_gamma", "R6": "rotation"}
IDENTITY = {"R1": 0.0, "R2": 0.0, "R3": 101.0, "R4": 1.0e9, "R5": 0.0, "R6": 0.0}
SSIM_FAMILIES = ("R1", "R2", "R3", "R4", "R5")       # levels chosen by SSIM on audit_val
SSIM_TARGETS = (0.95, 0.85, 0.70)                     # frozen test levels 1, 2, 3 (D7)
ROTATION_LEVELS = (5.0, 10.0, 15.0)                   # R6 fixed (D7)
# val development sweep (descriptive): 5 levels; v2..v4 are the frozen test levels
VAL_SSIM_TARGETS = (0.975, 0.95, 0.85, 0.70, 0.55)
VAL_ROTATION_LEVELS = (2.5, 5.0, 10.0, 15.0, 20.0)
# bisection brackets (param where SSIM ~ 1, param where SSIM is low); R3 / R4 decrease with param
BRACKETS = {"R1": (0.0, 120.0), "R2": (0.0, 200.0), "R3": (1.0, 100.0), "R4": (2.0, 1024.0), "R5": (0.0, 3.0)}
INTEGER_PARAM = {"R3": True, "R4": True}
DECREASING = {"R3", "R4"}          # larger param = milder corruption


def _check(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError("expected a 2-D uint8 grey image")
    return np.ascontiguousarray(img)


def rng(family: str, study_id: str, level) -> np.random.Generator:
    return rng_for(SEED, "exp7", family, str(study_id), str(level))


def is_identity(family: str, param: float, shape=None) -> bool:
    if family == "R3":
        return float(param) >= 101
    if family == "R4":
        return shape is not None and int(round(param)) >= max(shape)
    return float(param) == 0.0


def r1_noise(img, sigma, g):
    x = img.astype(np.float64) + g.normal(0.0, float(sigma), size=img.shape)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def r2_blur(img, sigma, g=None):
    import cv2

    return cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma), borderType=cv2.BORDER_REFLECT)


def r3_jpeg(img, q, g=None):
    import cv2

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(round(q))])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def r4_resolution(img, s, g=None):
    import cv2

    h, w = img.shape
    r = float(s) / max(h, w)
    small = cv2.resize(img, (max(1, int(round(w * r))), max(1, int(round(h * r)))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def r5_gamma(img, a, g):
    sign = 1.0 if g.random() < 0.5 else -1.0
    gamma = float(np.exp(sign * float(a)))
    lut = np.clip(np.rint(255.0 * (np.arange(256) / 255.0) ** gamma), 0, 255).astype(np.uint8)
    return lut[img]


def r6_rotation(img, deg, g):
    import cv2

    sign = 1.0 if g.random() < 0.5 else -1.0
    h, w = img.shape
    m = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), sign * float(deg), 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


_FN: Dict[str, Callable] = {"R1": r1_noise, "R2": r2_blur, "R3": r3_jpeg, "R4": r4_resolution, "R5": r5_gamma,
                            "R6": r6_rotation}


def corrupt(img: np.ndarray, family: str, param: float, *, study_id: str, level) -> np.ndarray:
    """Corrupted copy of ``img`` (identity parameter: bit-exact copy)."""
    if family not in _FN:
        raise ValueError(f"unknown family {family!r}")
    img = _check(img)
    if is_identity(family, param, img.shape):
        return img.copy()
    out = _FN[family](img, param, rng(family, study_id, level))
    if out.shape != img.shape or out.dtype != np.uint8:
        raise RuntimeError(f"{family}: shape/dtype changed")
    return out


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    return float(structural_similarity(a, b, data_range=255))


def mean_ssim(images: Sequence[np.ndarray], ids: Sequence[str], family: str, param: float, level, pool=None) -> float:
    jobs = [(img, family, param, sid, level) for img, sid in zip(images, ids)]
    vals = pool.map(_ssim_job, jobs) if pool is not None else [_ssim_job(j) for j in jobs]
    return float(np.mean(vals))


def _ssim_job(job) -> float:
    img, family, param, sid, level = job
    return ssim(img, corrupt(img, family, param, study_id=sid, level=level))


def bisect_level(f: Callable[[float], float], family: str, target: float, *, iters: int = 14) -> Dict[str, object]:
    """Parameter whose mean SSIM ``f(param)`` is closest to ``target`` (bisection on a monotone curve).

    Returns the parameter, its mean SSIM, and whether the target lies inside the bracket (if not,
    the bracket end is returned and flagged)."""
    lo, hi = BRACKETS[family]
    dec = family in DECREASING           # SSIM increases with param
    integer = INTEGER_PARAM.get(family, False)
    mild, harsh = (hi, lo) if dec else (lo, hi)
    s_harsh = f(harsh)
    if s_harsh > target:
        return {"param": harsh, "ssim": s_harsh, "reachable": False, "evals": 1}
    a, b = mild, harsh                   # f(a) >= target >= f(b)
    evals, seen = 1, {harsh: s_harsh}
    for _ in range(iters):
        mid = (a + b) / 2.0
        if integer:
            mid = float(int(round(mid)))
            if mid in (a, b):
                break
        s = seen[mid] if mid in seen else f(mid)
        seen[mid] = s
        evals += 1
        if s >= target:
            a = mid
        else:
            b = mid
    cand = {p: s for p, s in seen.items() if p in (a, b)}
    for p in (a, b):
        if p not in cand:
            cand[p] = f(p)
            evals += 1
    best = min(cand, key=lambda p: abs(cand[p] - target))
    return {"param": float(best), "ssim": float(cand[best]), "reachable": True, "evals": evals}
