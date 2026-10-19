"""Experiment 3 input perturbations: images (before the frozen visual backbone) and prompts.

Design: ``experiments/experiment3/DESIGN_DRAFT.md`` sections 3-5 (decisions of 2026-10-19).
Everything here is deterministic: every random choice comes from :func:`rng_for`, a NumPy
generator seeded from ``(seed, *keys)`` (keys are hashed, so the draw for one study never
depends on which other studies are processed, or in which order).

Image side
----------
Perturbations act on the **stored** 1024-px grayscale JPEG as a ``uint8`` H x W array,
decoded exactly as the P6 image path decodes it (PIL; :func:`load_stored_gray`). The result
goes through :func:`p6_tensor`, a bit-exact re-implementation of
``xraybench.visual_backbone.build_image_transform`` (``blip2_eval_224``: grey -> RGB,
bicubic squash-resize to 224, ``ToTensor``, CLIP normalisation) that takes an array instead
of a path. ``tests/test_exp3_perturbations.py`` checks the bit-equality on a synthetic JPEG.
The CNN comparator C1 applies the same perturbation (same realised geometry and fill value)
to its own decode and letterbox transform (P2), so every model sees the same edit.

| Code | Function | Rule |
|---|---|---|
| B | :func:`blank_image` | constant image at the val-set mean pixel value (one number) |
| N | :func:`noise_image` | i.i.d. Gaussian, val-set pixel mean and SD, clipped to [0, 255], rounded; seeded per (seed, study_id); the study's own stored size |
| S / SW | (donor features) | :func:`shuffle_donors` (seeded, different patient, without replacement) and :func:`same_label_donor` (identical 14-label U-Zero vector, same view, best C4-lab Jaccard, seeded ties) |
| OR | :func:`relevant_rects` + :func:`occlude` | union of one MS-CXR category's boxes, mapped from original to stored pixels (per-axis scale = stored / original size from the ledger), each box padded by 5% of its side |
| OI | :func:`match_irrelevant` | the same rectangles translated, one connected component at a time (same width, height, shape and area): 200 seeded placements per component inside the central 80% window, rejecting any overlap with any MS-CXR box of the image (all categories) dilated by 10% of its side or with a component placed before; the candidate whose mean intensity is closest to that component's relevant mean wins (ties -> earliest draw); the pair is excluded if a component cannot be placed |
| OI (A-E3-1) | :func:`match_irrelevant_chain` | prespecified fallback chain replacing the single rule: 1 full-image intensity-matched search (1,000 placements), 2 contralateral mirror within the intensity tolerance (8 grey levels), 3 two disjoint equal-total-area patches within the tolerance, 4 excluded; level and intensity difference recorded per pair |
| fill | :func:`occlude` | ``mean`` (primary): constant at the image's own mean intensity, hard edge; ``blur`` (sensitivity): Gaussian blur, sigma = 0.25 x the shorter side of the region's bounding box, whole-image blur pasted inside the region |

Box convention: MS-CXR ``x, y, w, h`` are top-left and size in **original** DICOM-export
pixels (``image_width``, ``image_height`` = ledger original size). Stored rectangles are
integer half-open ``(x0, y0, x1, y1)``: ``floor`` of the padded start, ``ceil`` of the padded
end, clipped to the image.

Prompt side
-----------
Only the ``{labels}`` string or the template changes, never the wording. Labels are lists of
``xraybench.LABELS`` names; :func:`xraybench.generator_prompts.format_labels` keeps the
canonical order. Eligibility rules for the injections (section 4): :func:`fp_eligible`,
:func:`fn_eligible`, :func:`cor_eligible`; one label per study by :func:`balanced_draw`.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import LABELS

SEED = 20261015

# Section 4: injection targets = the 8 non-"No Finding" primary labels.
INJECTION_LABELS = ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Lung Opacity", "Pleural Effusion",
                    "Pneumonia", "Support Devices")
INJECTION_IDX = tuple(LABELS.index(n) for n in INJECTION_LABELS)
# Section 2.2 strata.
RARE_LABELS = ("Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Pleural Other", "Pneumothorax")
PATHOLOGY_LABELS = tuple(n for n in LABELS if n not in ("No Finding", "Support Devices"))
RARE_IDX = tuple(LABELS.index(n) for n in RARE_LABELS)
PATHOLOGY_IDX = tuple(LABELS.index(n) for n in PATHOLOGY_LABELS)
NO_FINDING_IDX = LABELS.index("No Finding")

# Section 5.2 occlusion parameters (fixed a priori).
BOX_PAD_FRAC = 0.05
BOX_DILATE_FRAC = 0.10
THORAX_WINDOW = 0.80
N_CANDIDATES = 200
# A-E3-1 (2026-10-19, revised) irrelevant-region chain: 1 full-image intensity-matched search, 2 contralateral
# mirror within tolerance, 3 two patches within tolerance, 4 excluded
FALLBACK_LEVELS = ("1", "2", "3", "4")
N_FULL_IMAGE_CANDIDATES = 1000
INTENSITY_TOL = 8.0       # grey levels, |mean(irrelevant) - mean(relevant)|; ~0.10 x val pixel SD (77.4)
BLUR_SIGMA_FRAC = 0.25
FILLS = ("mean", "blur")

# P6 transform constants (copied from xraybench.visual_backbone; equality is tested).
P6_SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

CHEXBERT_POSITIVE, CHEXBERT_UNCERTAIN = 1, 3


# ------------------------------------------------------------------ seeding
def _key_words(key) -> List[int]:
    digest = hashlib.sha256(str(key).encode("utf-8")).digest()
    return [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4)]


def rng_for(seed: int, *keys) -> np.random.Generator:
    """Generator seeded by ``seed`` and the SHA-256 of every key (order matters)."""
    words = [int(seed) & 0xFFFFFFFF]
    for k in keys:
        words += _key_words(k)
    return np.random.default_rng(np.random.SeedSequence(words))


# ------------------------------------------------------------------ image I/O (P6)
def load_stored_gray(path) -> np.ndarray:
    """Decode a stored JPEG as the P6 path does (PIL). Stored MIMIC-CXR-JPG images are mode L."""
    from PIL import Image

    with Image.open(path) as im:
        if im.mode != "L":
            raise ValueError(f"expected a grayscale (mode L) stored image, got mode {im.mode}")
        return np.array(im, dtype=np.uint8)


def p6_tensor(gray: np.ndarray, transform: str = "blip2_eval_224", size: int = P6_SIZE):
    """``uint8`` H x W -> 3 x size x size float32, bit-identical to ``build_image_transform``."""
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms.functional import InterpolationMode

    if transform not in ("blip2_eval_224", "letterbox_224_clip"):
        raise ValueError(f"unknown transform {transform!r}")
    gray = _check_gray(gray)
    im = Image.fromarray(gray, mode="L").convert("RGB")
    if transform == "letterbox_224_clip":
        w, h = im.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(im, ((side - w) // 2, (side - h) // 2))
        im = canvas
    tail = transforms.Compose([
        transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])
    return tail(im)


def _check_gray(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError("expected a 2-D uint8 grayscale image")
    return np.ascontiguousarray(img)


# ------------------------------------------------------------------ global image perturbations
def blank_image(shape: Tuple[int, int], value: float) -> np.ndarray:
    """Constant image at ``value`` (the val-set mean pixel value), rounded to uint8."""
    v = int(np.clip(round(float(value)), 0, 255))
    return np.full(tuple(int(s) for s in shape), v, dtype=np.uint8)


def noise_image(shape: Tuple[int, int], mean: float, sd: float, *, seed: int, study_id: str) -> np.ndarray:
    """i.i.d. Gaussian pixels (val mean and SD), clipped to [0, 255] and rounded; seeded per study."""
    if sd < 0:
        raise ValueError("sd must be >= 0")
    rng = rng_for(seed, "noise", study_id)
    x = rng.normal(float(mean), float(sd), size=tuple(int(s) for s in shape))
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ boxes and regions
Rect = Tuple[int, int, int, int]          # x0, y0, x1, y1 (half-open, stored pixels)


def map_box(x: float, y: float, w: float, h: float, orig_wh: Tuple[float, float], stored_wh: Tuple[float, float],
            pad_frac: float = 0.0) -> Tuple[float, float, float, float]:
    """MS-CXR box (original pixels, top-left + size) -> float (x0, y0, x1, y1) in stored pixels,
    padded by ``pad_frac`` of each side (width on left/right, height on top/bottom)."""
    ow, oh = float(orig_wh[0]), float(orig_wh[1])
    sw, sh = float(stored_wh[0]), float(stored_wh[1])
    if min(ow, oh, sw, sh) <= 0:
        raise ValueError("image sizes must be positive")
    if w <= 0 or h <= 0:
        raise ValueError("box width and height must be positive")
    sx, sy = sw / ow, sh / oh
    x0, y0, bw, bh = x * sx, y * sy, w * sx, h * sy
    px, py = pad_frac * bw, pad_frac * bh
    return x0 - px, y0 - py, x0 + bw + px, y0 + bh + py


def to_int_rect(r: Tuple[float, float, float, float], shape: Tuple[int, int]) -> Rect:
    H, W = int(shape[0]), int(shape[1])
    x0 = max(0, int(math.floor(r[0])))
    y0 = max(0, int(math.floor(r[1])))
    x1 = min(W, int(math.ceil(r[2])))
    y1 = min(H, int(math.ceil(r[3])))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("box is empty after clipping to the image")
    return x0, y0, x1, y1


def check_box_geometry(image_wh: Tuple[float, float], ledger_orig_wh: Tuple[float, float],
                       ledger_stored_wh: Tuple[float, float], long_side: int = 1024, tol: float = 0.01) -> Dict[str, float]:
    """Verify the MS-CXR -> stored mapping for one image (raises on any mismatch).

    MS-CXR ``image_width/height`` must equal the ledger original size; the stored long side must
    be ``long_side``; the per-axis scales must agree within ``tol`` (rounding of the stored size)."""
    if (int(image_wh[0]), int(image_wh[1])) != (int(ledger_orig_wh[0]), int(ledger_orig_wh[1])):
        raise ValueError("MS-CXR image size differs from the ledger original size")
    if max(int(ledger_stored_wh[0]), int(ledger_stored_wh[1])) != long_side:
        raise ValueError(f"stored long side is not {long_side}")
    sx = float(ledger_stored_wh[0]) / float(ledger_orig_wh[0])
    sy = float(ledger_stored_wh[1]) / float(ledger_orig_wh[1])
    if abs(sx - sy) > tol * max(sx, sy):
        raise ValueError("per-axis scales disagree (not an aspect-preserving resize)")
    return {"scale_x": sx, "scale_y": sy}


def relevant_rects(boxes: Sequence[Mapping[str, float]], orig_wh, stored_wh, shape,
                   pad_frac: float = BOX_PAD_FRAC) -> List[Rect]:
    """Padded stored-pixel rectangles of one category's boxes (their union is the OR region)."""
    return [to_int_rect(map_box(b["x"], b["y"], b["w"], b["h"], orig_wh, stored_wh, pad_frac), shape) for b in boxes]


def dilated_rects(boxes: Sequence[Mapping[str, float]], orig_wh, stored_wh, shape,
                  dilate_frac: float = BOX_DILATE_FRAC) -> List[Rect]:
    """Every MS-CXR box of the image (all categories), dilated by 10% of each side (OI exclusion)."""
    return relevant_rects(boxes, orig_wh, stored_wh, shape, dilate_frac)


def rects_mask(rects: Sequence[Rect], shape: Tuple[int, int]) -> np.ndarray:
    mask = np.zeros(tuple(int(s) for s in shape), dtype=bool)
    for x0, y0, x1, y1 in rects:
        mask[y0:y1, x0:x1] = True
    return mask


def bounding_rect(rects: Sequence[Rect]) -> Rect:
    if not rects:
        raise ValueError("no rectangles")
    return (min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects))


def shift_rects(rects: Sequence[Rect], dx: int, dy: int) -> List[Rect]:
    return [(x0 + dx, y0 + dy, x1 + dx, y1 + dy) for x0, y0, x1, y1 in rects]


def _intersects(a: Rect, b: Rect) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def region_mean(image: np.ndarray, rects: Sequence[Rect]) -> float:
    m = rects_mask(rects, image.shape)
    return float(image[m].mean())


@dataclass
class IrrelevantMatch:
    ok: bool
    dx: int = 0
    dy: int = 0
    rects: List[Rect] = field(default_factory=list)
    relevant_mean: float = float("nan")
    irrelevant_mean: float = float("nan")
    abs_intensity_diff: float = float("nan")
    n_candidates: int = 0
    n_valid: int = 0
    reason: str = ""
    offsets: List[Tuple[int, int]] = field(default_factory=list)
    level: str = ""                   # A-E3-1 fallback level: 1 | 2 | 3 | 4 (4 = excluded)
    matched: bool = False             # |mean difference| <= INTENSITY_TOL
    area_ratio: float = float("nan")  # irrelevant area / relevant area (1 except rounding in level c)

    def as_dict(self) -> Dict[str, object]:
        return {"ok": self.ok, "dx": self.dx, "dy": self.dy, "rects": [list(r) for r in self.rects],
                "relevant_mean": self.relevant_mean, "irrelevant_mean": self.irrelevant_mean,
                "abs_intensity_diff": self.abs_intensity_diff, "n_candidates": self.n_candidates,
                "n_valid": self.n_valid, "reason": self.reason, "offsets": [list(o) for o in self.offsets],
                "level": self.level, "area_ratio": self.area_ratio, "matched": self.matched}


def components(rects: Sequence[Rect]) -> List[List[Rect]]:
    """Group rectangles into connected components (overlapping or touching rectangles stay together,
    so a component keeps its exact shape when translated)."""
    rects = [tuple(r) for r in rects]
    parent = list(range(len(rects)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            a, b = rects[i], rects[j]
            if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                parent[find(i)] = find(j)
    groups: Dict[int, List[Rect]] = {}
    for i, r in enumerate(rects):
        groups.setdefault(find(i), []).append(r)
    comps = list(groups.values())
    area = lambda c: int(rects_mask(c, (bounding_rect(c)[3], bounding_rect(c)[2])).sum())  # noqa: E731
    return sorted(comps, key=lambda c: (-area(c), bounding_rect(c)))


def match_irrelevant(image: np.ndarray, rel: Sequence[Rect], exclusion: Sequence[Rect], *, seed: int, key: str,
                     n_candidates: int = N_CANDIDATES, window: float = THORAX_WINDOW) -> IrrelevantMatch:
    """Section 5.2 OI rule. Every connected component of the relevant region is translated as a unit
    (same width, height and shape, hence the same total area): ``n_candidates`` seeded placements
    inside the central ``window``, rejecting any overlap with an ``exclusion`` rectangle (all MS-CXR
    boxes of the image, dilated) or with a component placed before; the candidate whose mean
    intensity is closest to the component's relevant mean wins (ties -> earliest draw). Components
    are placed largest first. The match fails if any component has no valid candidate."""
    image = _check_gray(image)
    H, W = image.shape
    rel = [tuple(r) for r in rel]
    margin = (1.0 - window) / 2.0
    wx0, wy0 = int(math.ceil(margin * W)), int(math.ceil(margin * H))
    wx1, wy1 = int(math.floor((1.0 - margin) * W)), int(math.floor((1.0 - margin) * H))
    out = IrrelevantMatch(ok=False, relevant_mean=region_mean(image, rel))
    placed: List[Rect] = []
    offsets: List[Tuple[int, int]] = []
    blocked = list(exclusion)
    for ci, comp in enumerate(components(rel)):
        bx0, by0, bx1, by1 = bounding_rect(comp)
        bw, bh = bx1 - bx0, by1 - by0
        hi_x, hi_y = wx1 - bw, wy1 - bh
        if hi_x < wx0 or hi_y < wy0:
            out.reason = "region larger than the thorax window"
            return out
        crop = rects_mask(comp, image.shape)[by0:by1, bx0:bx1]
        comp_mean = float(image[by0:by1, bx0:bx1][crop].mean())
        rng = rng_for(seed, "occlusion_irrelevant", key, ci)
        cx = rng.integers(wx0, hi_x + 1, size=n_candidates)
        cy = rng.integers(wy0, hi_y + 1, size=n_candidates)
        out.n_candidates += int(n_candidates)
        best = None
        for i in range(n_candidates):
            dx, dy = int(cx[i]) - bx0, int(cy[i]) - by0
            cand = shift_rects(comp, dx, dy)
            if any(_intersects(c, e) for c in cand for e in blocked):
                continue
            out.n_valid += 1
            patch = image[cy[i]:cy[i] + bh, cx[i]:cx[i] + bw]
            diff = abs(float(patch[crop].mean()) - comp_mean)
            if best is None or diff < best[0]:
                best = (diff, dx, dy, cand)
        if best is None:
            out.reason = "no candidate avoids the dilated boxes"
            return out
        _, dx, dy, cand = best
        placed += cand
        blocked += cand
        offsets.append((dx, dy))
    out.ok, out.rects = True, placed
    out.dx, out.dy = offsets[0]
    out.offsets = offsets
    out.irrelevant_mean = region_mean(image, placed)
    out.abs_intensity_diff = abs(out.irrelevant_mean - out.relevant_mean)
    return out


def mirror_rects(rects: Sequence[Rect], width: int) -> List[Rect]:
    """Horizontal mirror about the image midline (the contralateral region)."""
    return [(int(width) - r[2], r[1], int(width) - r[0], r[3]) for r in rects]


def inside_window(rects: Sequence[Rect], shape: Tuple[int, int], window: float = THORAX_WINDOW) -> bool:
    H, W = int(shape[0]), int(shape[1])
    m = (1.0 - window) / 2.0
    x0, y0 = math.ceil(m * W), math.ceil(m * H)
    x1, y1 = math.floor((1.0 - m) * W), math.floor((1.0 - m) * H)
    return all(r[0] >= x0 and r[1] >= y0 and r[2] <= x1 and r[3] <= y1 for r in rects)


def _place_patch(image: np.ndarray, w: int, h: int, blocked: Sequence[Rect], target: float, rng,
                 n: int) -> Optional[Tuple[float, Rect, int]]:
    H, W = image.shape
    if w > W or h > H or w < 1 or h < 1:
        return None
    xs = rng.integers(0, W - w + 1, size=n)
    ys = rng.integers(0, H - h + 1, size=n)
    best, n_valid = None, 0
    for x, y in zip(xs, ys):
        r = (int(x), int(y), int(x) + w, int(y) + h)
        if any(_intersects(r, e) for e in blocked):
            continue
        n_valid += 1
        diff = abs(float(image[r[1]:r[3], r[0]:r[2]].mean()) - target)
        if best is None or diff < best[0]:
            best = (diff, r)
    return None if best is None else (best[0], best[1], n_valid)


def match_irrelevant_chain(image: np.ndarray, rel: Sequence[Rect], exclusion: Sequence[Rect], *, seed: int,
                           key: str, window: float = THORAX_WINDOW, n_full: int = N_FULL_IMAGE_CANDIDATES,
                           tol: float = INTENSITY_TOL) -> IrrelevantMatch:
    """Amendment A-E3-1 (DESIGN_DRAFT, 2026-10-19, revised the same day): prespecified fallback chain for
    the matched irrelevant region; ``exclusion`` = every MS-CXR box of the image (all categories)
    dilated by 10%; ``tol`` = intensity tolerance in grey levels (absolute mean difference).

    1. full-image search: each connected component translated as a unit, ``n_full`` seeded
       placements per component, no overlap with exclusions or earlier components, the closest mean
       intensity wins. Accepted whenever a valid placement exists; ``.matched`` says whether its
       difference is within ``tol``;
    2. only if 1 finds no valid placement: the horizontal mirror about the image midline
       (contralateral region), if it overlaps no exclusion, lies inside the central ``window`` (body /
       lung-field proxy; no segmentation model) and its mean-intensity difference is <= ``tol``;
    3. else two disjoint rectangular patches (aspect of the region's bounding box, total area = the
       region's area up to integer rounding), each placed by the level-1 search, combined
       mean-intensity difference <= ``tol``;
    4. else excluded (counted).
    The level is returned in ``.level`` and the absolute mean-intensity difference in
    ``.abs_intensity_diff``. Primary analysis: every included pair; sensitivity: pairs with a
    difference <= ``tol``; the level is a covariate."""
    image = _check_gray(image)
    H, W = image.shape
    rel = [tuple(r) for r in rel]
    rel_area = int(rects_mask(rel, image.shape).sum())
    rel_mean = region_mean(image, rel)

    def finish(out: IrrelevantMatch, level: str) -> IrrelevantMatch:
        out.level = level
        out.irrelevant_mean = region_mean(image, out.rects)
        out.abs_intensity_diff = abs(out.irrelevant_mean - rel_mean)
        out.area_ratio = int(rects_mask(out.rects, image.shape).sum()) / rel_area
        out.matched = bool(out.abs_intensity_diff <= tol)
        return out

    # 1. full-image translation search (intensity matched)
    m = match_irrelevant(image, rel, exclusion, seed=seed, key=f"{key}|full", n_candidates=n_full, window=1.0)
    if m.ok:
        return finish(m, "1")
    reasons = ["1: no valid placement"]
    # 2. contralateral mirror, within the tolerance
    mir = mirror_rects(rel, W)
    if inside_window(mir, image.shape, window) and not any(_intersects(x, e) for x in mir for e in exclusion):
        if abs(region_mean(image, mir) - rel_mean) <= tol:
            return finish(IrrelevantMatch(ok=True, rects=mir, relevant_mean=rel_mean, n_candidates=m.n_candidates + 1,
                                          n_valid=m.n_valid + 1), "2")
        reasons.append("2: mirror outside the intensity tolerance")
    else:
        reasons.append("2: mirror overlaps a box or leaves the window")
    # 3. two disjoint patches of total area = region area, within the tolerance
    bx0, by0, bx1, by1 = bounding_rect(rel)
    aspect = (bx1 - bx0) / (by1 - by0)
    a1 = rel_area // 2
    w = max(1, int(round(math.sqrt(a1 * aspect))))
    h1 = max(1, int(round(a1 / w)))
    h2 = max(1, int(round((rel_area - w * h1) / w)))
    rng = rng_for(seed, "occlusion_irrelevant", key, "two_patches")
    blocked = list(exclusion)
    patches, n_valid = [], 0
    for h in (h1, h2):
        got = _place_patch(image, w, h, blocked, rel_mean, rng, n_full)
        if got is None:
            patches = None
            break
        n_valid += got[2]
        patches.append(got[1])
        blocked.append(got[1])
    if patches is not None:
        if abs(region_mean(image, patches) - rel_mean) <= tol:
            out = IrrelevantMatch(ok=True, rects=patches, relevant_mean=rel_mean,
                                  n_candidates=m.n_candidates + 2 * n_full, n_valid=m.n_valid + n_valid)
            return finish(out, "3")
        reasons.append("3: patches outside the intensity tolerance")
    else:
        reasons.append("3: no valid patch placement")
    return IrrelevantMatch(ok=False, relevant_mean=rel_mean, level="4", n_candidates=m.n_candidates,
                           n_valid=m.n_valid + n_valid, reason="; ".join(reasons))


def mscxr_like_boxes(shape: Tuple[int, int], *, seed: int, key: str) -> Tuple[List[Dict[str, float]],
                                                                              List[Dict[str, float]]]:
    """Synthetic boxes shaped like the MS-CXR v1.1.0 size aggregates (DESIGN_DRAFT 2.4: 1.38 boxes per
    image, box area median 6.6% of the image, IQR 3.4-13.5%, 90th percentile 18.9%); sizes only, no
    MS-CXR pixels. Boxes per category 1 / 2 / 3 with probability 0.72 / 0.22 / 0.06; area fraction
    log-normal (median 0.066, sigma 0.9, clipped to 0.005-0.30); aspect w/h uniform 0.6-1.6; centre
    uniform in the central 60%. With probability 0.15 one box of another category is added, which only
    enters the exclusion set. Returns (category boxes, other-category boxes), stored pixels."""
    H, W = int(shape[0]), int(shape[1])
    rng = rng_for(seed, "mscxr_like_boxes", key)

    def one():
        area = float(np.clip(np.exp(np.log(0.066) + 0.9 * rng.standard_normal()), 0.005, 0.30)) * H * W
        aspect = rng.uniform(0.6, 1.6)
        w = min(math.sqrt(area * aspect), 0.95 * W)
        h = min(area / w, 0.95 * H)
        cx, cy = rng.uniform(0.2 * W, 0.8 * W), rng.uniform(0.2 * H, 0.8 * H)
        x = float(np.clip(cx - w / 2, 0, W - w))
        y = float(np.clip(cy - h / 2, 0, H - h))
        return {"x": x, "y": y, "w": float(w), "h": float(h)}

    n = int(rng.choice([1, 2, 3], p=[0.72, 0.22, 0.06]))
    cat = [one() for _ in range(n)]
    other = [one()] if rng.random() < 0.15 else []
    return cat, other


def occlude(image: np.ndarray, rects: Sequence[Rect], fill: str = "mean",
            fill_value: Optional[float] = None) -> np.ndarray:
    """Fill the union of ``rects``: ``mean`` = constant (default: the image's own mean intensity),
    ``blur`` = Gaussian blur with sigma = 0.25 x the shorter side of the region's bounding box."""
    image = _check_gray(image)
    if fill not in FILLS:
        raise ValueError(f"fill must be one of {FILLS}")
    mask = rects_mask(rects, image.shape)
    out = image.copy()
    if fill == "mean":
        v = float(image.mean()) if fill_value is None else float(fill_value)
        out[mask] = np.uint8(np.clip(round(v), 0, 255))
        return out
    import cv2

    x0, y0, x1, y1 = bounding_rect(rects)
    sigma = BLUR_SIGMA_FRAC * min(x1 - x0, y1 - y0)
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
    out[mask] = blurred[mask]
    return out


def synthetic_boxes(shape: Tuple[int, int], *, seed: int, key: str) -> List[Dict[str, float]]:
    """Pipeline-check boxes for val images (section 5.3; no metric): 1-2 boxes, each 3-12% of the
    image area, aspect 0.6-1.6, inside the central window; in stored pixels (orig = stored)."""
    H, W = int(shape[0]), int(shape[1])
    rng = rng_for(seed, "synthetic_boxes", key)
    boxes = []
    for _ in range(int(rng.integers(1, 3))):
        area = rng.uniform(0.03, 0.12) * H * W
        aspect = rng.uniform(0.6, 1.6)
        w = min(math.sqrt(area * aspect), 0.35 * W)
        h = min(area / w, 0.35 * H)
        x = rng.uniform(0.15 * W, 0.85 * W - w)
        y = rng.uniform(0.15 * H, 0.85 * H - h)
        boxes.append({"x": float(x), "y": float(y), "w": float(w), "h": float(h)})
    return boxes


@dataclass(frozen=True)
class ImageSpec:
    """A realised image perturbation (everything needed to rebuild it from the stored image)."""

    key: str
    kind: str                         # blank | noise | occlusion
    study_id: str
    params: Dict[str, object]


def apply_spec(spec: ImageSpec, stored: Optional[np.ndarray], *, shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Rebuild the perturbed image. ``stored`` is the study's decoded stored image (unused for
    blank/noise, which only need ``shape``)."""
    p = spec.params
    if spec.kind == "blank":
        return blank_image(tuple(p.get("shape") or shape), float(p["value"]))
    if spec.kind == "noise":
        shp = tuple(p.get("shape") or (stored.shape if stored is not None else shape))
        return noise_image(shp, float(p["mean"]), float(p["sd"]), seed=int(p["seed"]), study_id=spec.study_id)
    if spec.kind == "occlusion":
        if stored is None:
            raise ValueError("occlusion needs the stored image")
        rects = [tuple(int(v) for v in r) for r in p["rects"]]
        return occlude(stored, rects, str(p["fill"]), p.get("fill_value"))
    raise ValueError(f"unknown perturbation kind {spec.kind!r}")


def scale_rects(rects: Sequence[Rect], from_shape: Tuple[int, int], to_shape: Tuple[int, int]) -> List[Rect]:
    """Map rectangles between two decodes of the same image (identical sizes -> unchanged)."""
    if tuple(from_shape) == tuple(to_shape):
        return [tuple(r) for r in rects]
    sy, sx = to_shape[0] / from_shape[0], to_shape[1] / from_shape[1]
    return [to_int_rect((r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy), to_shape) for r in rects]


# ------------------------------------------------------------------ prompt perturbations
def ordered(labels: Iterable[str]) -> List[str]:
    s = set(labels)
    bad = s - set(LABELS)
    if bad:
        raise ValueError(f"unknown labels {sorted(bad)}")
    return [n for n in LABELS if n in s]


def inject_label(labels: Sequence[str], label: str) -> List[str]:
    """FP / COR: add one label (canonical order kept)."""
    if label in labels:
        raise ValueError(f"{label} is already in the prompt")
    return ordered([*labels, label])


def remove_label(labels: Sequence[str], label: str) -> List[str]:
    """FN: remove one label that the prompt contains."""
    if label not in labels:
        raise ValueError(f"{label} is not in the prompt")
    return ordered([n for n in labels if n != label])


def none_labels() -> List[str]:
    """NONE / normalisation: ``Classifier predicts: none.``"""
    return []


# Condition -> (template override or None for the model's own, image source, label source).
PROMPT_TEMPLATES = {"LO": "label_only", "IO": "label_free"}


def _as_matrix(x, n_cols: int = 14) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim != 2 or a.shape[1] != n_cols:
        raise ValueError(f"expected (N, {n_cols})")
    return a


def prompt_membership(label_lists: Sequence[Sequence[Sequence[str]]]) -> np.ndarray:
    """(seeds, N) lists of label names -> (seeds, N, 14) bool."""
    out = np.zeros((len(label_lists), len(label_lists[0]), 14), dtype=bool)
    for s, lists in enumerate(label_lists):
        for i, labs in enumerate(lists):
            for n in labs:
                out[s, i, LABELS.index(n)] = True
    return out


def fp_eligible(chexbert_ref, uzero, raw, c1_mean_prob, c1_threshold, in_prompt) -> np.ndarray:
    """Section 4 FP rule -> (N, 8) bool over :data:`INJECTION_LABELS`.

    Consensus negative: CheXbert of ``target_original`` neither positive nor uncertain; CheXpert
    table U-Zero 0 and raw != -1 (raw 0 or blank); C1 seed-mean (calibrated) probability below
    C1's seed-mean val F1-max threshold; not in the prompt of any of the 3 seeds."""
    cb = _as_matrix(chexbert_ref)
    uz = _as_matrix(uzero)
    rw = _as_matrix(raw).astype(float)
    p = _as_matrix(c1_mean_prob).astype(float)
    thr = np.asarray(c1_threshold, dtype=float).reshape(1, 14)
    anyp = np.asarray(in_prompt, dtype=bool).any(axis=0)
    with np.errstate(invalid="ignore"):
        ok = ((cb != CHEXBERT_POSITIVE) & (cb != CHEXBERT_UNCERTAIN) & (uz == 0) & ~(rw == -1)
              & (p < thr) & ~anyp)
    return ok[:, list(INJECTION_IDX)]


def reference_positive(chexbert_ref, uzero) -> np.ndarray:
    """Consensus reference positive: CheXbert of ``target_original`` positive and U-Zero 1."""
    return (_as_matrix(chexbert_ref) == CHEXBERT_POSITIVE) & (_as_matrix(uzero) == 1)


def fn_eligible(chexbert_ref, uzero, in_prompt) -> np.ndarray:
    """FN: reference positive and in the prompt for all 3 seeds -> (N, 8)."""
    allp = np.asarray(in_prompt, dtype=bool).all(axis=0)
    return (reference_positive(chexbert_ref, uzero) & allp)[:, list(INJECTION_IDX)]


def cor_eligible(chexbert_ref, uzero, in_prompt) -> np.ndarray:
    """COR: reference positive and absent from the prompt for every seed -> (N, 8)."""
    anyp = np.asarray(in_prompt, dtype=bool).any(axis=0)
    return (reference_positive(chexbert_ref, uzero) & ~anyp)[:, list(INJECTION_IDX)]


def explicit_negation(raw) -> np.ndarray:
    """Section 4.2: raw CheXpert label 0 (the original report negates the finding) -> (N, 8)."""
    return (_as_matrix(raw).astype(float) == 0)[:, list(INJECTION_IDX)]


def balanced_draw(eligible: np.ndarray, study_ids: Sequence[str], *, seed: int, tag: str) -> np.ndarray:
    """One label per study, balanced over the 8 labels as far as eligibility allows.

    Studies are visited in a seeded order; each takes the eligible label used least so far,
    ties broken by a seeded per-study draw. Returns (N,) indices into INJECTION_LABELS, -1 if
    the study has no eligible label."""
    E = np.asarray(eligible, dtype=bool)
    n = len(study_ids)
    if E.shape != (n, len(INJECTION_LABELS)):
        raise ValueError("eligible must be (N, 8)")
    order = sorted(range(n), key=lambda i: rng_for(seed, tag, "order", study_ids[i]).random())
    counts = np.zeros(E.shape[1], dtype=np.int64)
    out = np.full(n, -1, dtype=np.int64)
    for i in order:
        cand = np.flatnonzero(E[i])
        if len(cand) == 0:
            continue
        low = cand[counts[cand] == counts[cand].min()]
        j = int(low[rng_for(seed, tag, "tie", study_ids[i]).integers(len(low))])
        out[i] = j
        counts[j] += 1
    return out


# ------------------------------------------------------------------ donors
def view_group(view: str) -> str:
    """AP AXIAL is pooled with AP (section 5.1)."""
    v = str(view).strip().upper()
    return "AP" if v.startswith("AP") else v


def shuffle_donors(recipients: pd.DataFrame, pool: pd.DataFrame, *, seed: int, tag: str = "S") -> pd.Series:
    """Condition S (and PS, same donor): a seeded donor per recipient from ``pool`` (same split),
    a different patient, each pool study used at most once. Returns donor study_id by recipient."""
    rec = recipients[["study_id", "subject_id"]].astype(str)
    pl = pool[["study_id", "subject_id"]].astype(str).drop_duplicates("study_id")
    if len(pl) < len(rec):
        raise ValueError("donor pool smaller than the recipient set")
    pool_order = sorted(range(len(pl)), key=lambda i: rng_for(seed, tag, "pool", pl["study_id"].iat[i]).random())
    pool_ids = pl["study_id"].to_numpy()[pool_order]
    pool_subj = pl["subject_id"].to_numpy()[pool_order]
    used = np.zeros(len(pool_ids), dtype=bool)
    rec_order = sorted(range(len(rec)), key=lambda i: rng_for(seed, tag, "recipient", rec["study_id"].iat[i]).random())
    donors: Dict[str, str] = {}
    cursor = 0
    for i in rec_order:
        sid, subj = rec["study_id"].iat[i], rec["subject_id"].iat[i]
        while cursor < len(used) and used[cursor]:
            cursor += 1
        j = cursor
        while j < len(used) and (used[j] or pool_subj[j] == subj):
            j += 1
        if j >= len(used):
            raise ValueError(f"no donor left for a recipient (tag {tag})")
        used[j] = True
        donors[sid] = str(pool_ids[j])
    return pd.Series(donors, name="donor_study_id").reindex(rec["study_id"].tolist())


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def same_label_donor(recipients: pd.DataFrame, pool: pd.DataFrame, prompt_labels: Mapping[str, Sequence[str]], *,
                     seed: int) -> pd.DataFrame:
    """Condition SW: donor with the identical 14-label U-Zero vector and the same view group,
    a different patient; the highest Jaccard similarity of the C4-lab label lists (seed
    20261015) wins, ties by a seeded draw. Frames need study_id, subject_id, view_position and
    the 14 ``label_*`` columns. Returns study_id, donor_study_id (NaN if none), n_candidates,
    jaccard."""
    from . import LABEL_COLUMNS

    def keyed(df):
        d = df.copy()
        d["study_id"] = d["study_id"].astype(str)
        d["subject_id"] = d["subject_id"].astype(str)
        d["vec_key"] = d[list(LABEL_COLUMNS)].astype(int).astype(str).agg("".join, axis=1)
        d["view_grp"] = d["view_position"].map(view_group)
        return d

    rec, pl = keyed(recipients), keyed(pool)
    groups = {k: g for k, g in pl.groupby(["vec_key", "view_grp"])}
    rows = []
    for r in rec[["study_id", "subject_id", "vec_key", "view_grp"]].itertuples(index=False):
        g = groups.get((r.vec_key, r.view_grp))
        cand = g[g["subject_id"] != r.subject_id] if g is not None else None
        if cand is None or len(cand) == 0:
            rows.append({"study_id": r.study_id, "donor_study_id": np.nan, "n_candidates": 0, "jaccard": np.nan})
            continue
        mine = prompt_labels.get(r.study_id, [])
        jac = np.array([jaccard(mine, prompt_labels.get(s, [])) for s in cand["study_id"]])
        best = np.flatnonzero(jac == jac.max())
        ids = cand["study_id"].to_numpy()[best]
        ids = np.sort(ids)
        pick = ids[int(rng_for(seed, "SW", r.study_id).integers(len(ids)))]
        rows.append({"study_id": r.study_id, "donor_study_id": str(pick), "n_candidates": int(len(cand)),
                     "jaccard": float(jac.max())})
    return pd.DataFrame(rows)
