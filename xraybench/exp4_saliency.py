"""Experiment 4 saliency geometry: model-grid maps -> image coordinates, Grad-CAM / gradient x activation
reductions, thresholded boxes, own-region (OP) growth, mask occlusion, side/zone evidence statements.

Design: ``experiments/experiment4/DESIGN.md`` sections 3 and 4.3. Pure numpy / OpenCV (torch only in
the reductions, which accept tensors or arrays).

Coordinate frames
-----------------
* **stored** = the 1024-px stored JPEG (``W x H``), the frame every model decodes;
* **work** = the stored frame downsampled by ``WORK_FACTOR`` (4): ``round(H/4) x round(W/4)``. All maps,
  masks and region growth live here (implementation choice A-E4-1; a 4-stored-pixel cell);
* **original** = the DICOM-export frame of MS-CXR boxes; ``original = stored x (orig / stored)`` per axis.
  Pointing hits are tested in original pixels at the centre of the argmax work cell.

Model input grids are mapped by the exact inverse of each preprocessing:
* ``squash`` (EVA ``blip2_eval_224``: bicubic resize of the whole image to 224 x 224): the g x g grid
  covers the image uniformly -> bilinear resize of the grid to the work frame;
* ``letterbox`` (C1 / C2 / C2-comp, ``xraybench.data.letterbox_resize``): zero-pad to a centred square
  (top = (side - H) // 2, left = (side - W) // 2), resize -> the grid covers the padded square; bilinear
  resize to the square at work scale, then crop the image window;
* ``resize_crop`` (RAD-DINO: shorter side -> 518, centre crop 518): the grid covers the centre crop;
  work cells outside it get 0 and are flagged invalid (design 9.4 exclusion).
"""
from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

WORK_FACTOR = 4
MIN_COMPONENT_FRAC = 0.005          # design 3.3: components < 0.5 % of the image are dropped
THRESHOLD_GRID = tuple(round(0.2 + 0.1 * i, 1) for i in range(7))   # 0.2 ... 0.8 (design 2.3)
TRANSFORMS = ("squash", "letterbox", "resize_crop")
Rect = Tuple[float, float, float, float]        # x0, y0, x1, y1 (half-open)


# ------------------------------------------------------------------ frames
def work_shape(stored_wh: Tuple[int, int], factor: int = WORK_FACTOR) -> Tuple[int, int]:
    """(h, w) of the work frame of a stored image of size (W, H)."""
    W, H = int(stored_wh[0]), int(stored_wh[1])
    return max(1, int(round(H / factor))), max(1, int(round(W / factor)))


def _resize(grid: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    import cv2

    g = np.ascontiguousarray(np.asarray(grid, dtype=np.float32))
    return cv2.resize(g, (int(hw[1]), int(hw[0])), interpolation=cv2.INTER_LINEAR)   # half-pixel centres


def grid_to_work(grid: np.ndarray, transform: str, stored_wh: Tuple[int, int], work_hw: Optional[Tuple[int, int]] = None,
                 crop_size: int = 518) -> Tuple[np.ndarray, np.ndarray]:
    """Map a model-grid map to the work frame by the inverse of ``transform``.
    Returns (map, valid) where ``valid`` marks work cells the model saw."""
    W, H = int(stored_wh[0]), int(stored_wh[1])
    hw = work_hw or work_shape(stored_wh)
    h, w = hw
    grid = np.asarray(grid, dtype=np.float32)
    if grid.ndim != 2:
        raise ValueError("grid must be 2-D")
    if transform == "squash":
        return _resize(grid, hw), np.ones(hw, dtype=bool)
    if transform == "letterbox":
        side = max(W, H)
        top, left = (side - H) // 2, (side - W) // 2
        sx, sy = w / W, h / H
        n = max(1, int(round(side * (sx + sy) / 2)))
        sq = _resize(grid, (n, n))
        r0, c0 = int(round(top * sy)), int(round(left * sx))
        out = np.zeros(hw, dtype=np.float32)
        piece = sq[r0:r0 + h, c0:c0 + w]
        out[:piece.shape[0], :piece.shape[1]] = piece
        if piece.shape != hw:          # rounding at the far edge: repeat the last row / column
            out[piece.shape[0]:, :piece.shape[1]] = piece[-1:, :]
            out[:, piece.shape[1]:] = out[:, piece.shape[1] - 1:piece.shape[1]]
        return out, np.ones(hw, dtype=bool)
    if transform == "resize_crop":
        s = crop_size / min(W, H)                     # stored -> resized scale
        rw, rh = W * s, H * s
        cx0, cy0 = (rw - crop_size) / 2.0, (rh - crop_size) / 2.0
        # crop window in stored pixels
        x0, y0 = cx0 / s, cy0 / s
        side = crop_size / s
        sx, sy = w / W, h / H
        c0, r0 = int(round(x0 * sx)), int(round(y0 * sy))
        cw, ch = max(1, int(round(side * sx))), max(1, int(round(side * sy)))
        sq = _resize(grid, (ch, cw))
        out = np.zeros(hw, dtype=np.float32)
        valid = np.zeros(hw, dtype=bool)
        rr0, cc0 = max(r0, 0), max(c0, 0)
        rr1, cc1 = min(r0 + ch, h), min(c0 + cw, w)
        out[rr0:rr1, cc0:cc1] = sq[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0]
        valid[rr0:rr1, cc0:cc1] = True
        return out, valid
    raise ValueError(f"unknown transform {transform!r}")


def work_rect(box: Dict[str, float], orig_wh: Tuple[float, float], work_hw: Tuple[int, int]) -> Rect:
    """MS-CXR box (original pixels, top-left + size) -> float rect in work pixels."""
    sx, sy = work_hw[1] / float(orig_wh[0]), work_hw[0] / float(orig_wh[1])
    return box["x"] * sx, box["y"] * sy, (box["x"] + box["w"]) * sx, (box["y"] + box["h"]) * sy


def rects_mask(rects: Sequence[Rect], hw: Tuple[int, int]) -> np.ndarray:
    """Work cells whose centre lies inside any rect."""
    h, w = hw
    ys, xs = np.arange(h) + 0.5, np.arange(w) + 0.5
    m = np.zeros(hw, dtype=bool)
    for x0, y0, x1, y1 in rects:
        m |= ((ys >= y0) & (ys < y1))[:, None] & ((xs >= x0) & (xs < x1))[None, :]
    if not m.any():           # a box thinner than a cell: take the cell holding its centre
        for x0, y0, x1, y1 in rects:
            r = min(h - 1, max(0, int((y0 + y1) / 2)))
            c = min(w - 1, max(0, int((x0 + x1) / 2)))
            m[r, c] = True
    return m


def box_mask(boxes: Sequence[Dict[str, float]], orig_wh, work_hw) -> np.ndarray:
    return rects_mask([work_rect(b, orig_wh, work_hw) for b in boxes], work_hw)


# ------------------------------------------------------------------ reductions
def _np(x) -> np.ndarray:
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return x.detach().float().cpu().numpy()
    except ImportError:  # pragma: no cover
        pass
    return np.asarray(x, dtype=np.float32)


def gradcam_raw(act, grad) -> np.ndarray:
    """Grad-CAM before ReLU: sum_k mean_ij(dy/dA_k) A_k (act, grad: C x h x w)."""
    a, g = _np(act), _np(grad)
    alpha = g.reshape(g.shape[0], -1).mean(axis=1)
    return np.tensordot(alpha, a, axes=(0, 0)).astype(np.float32)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(x, dtype=np.float32), 0.0)


def grad_x_act_tokens(act, grad, grid: int) -> np.ndarray:
    """Token relevance ReLU(sum_c grad * act) of ``grid**2`` spatial tokens (N x C, CLS already removed)."""
    a, g = _np(act), _np(grad)
    if a.shape[0] != grid * grid:
        raise ValueError(f"expected {grid * grid} spatial tokens, got {a.shape[0]}")
    return relu((a * g).sum(axis=1)).reshape(grid, grid)


def grad_x_act_fmap(act, grad) -> np.ndarray:
    """Feature-map relevance ReLU(sum_c grad * act) (C x h x w -> h x w)."""
    a, g = _np(act), _np(grad)
    return relu((a * g).sum(axis=0))


def normalize_max(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    mx = float(m.max()) if m.size else 0.0
    return m / mx if mx > 0 else np.zeros_like(m)


# ------------------------------------------------------------------ points, boxes, regions
def argmax_cell(m: np.ndarray) -> Tuple[int, int]:
    """(row, col) of the maximum; ties -> first index in row-major order."""
    i = int(np.argmax(np.asarray(m)))
    return divmod(i, m.shape[1])


def cell_to_original(rc: Tuple[int, int], work_hw, orig_wh) -> Tuple[float, float]:
    r, c = rc
    return (c + 0.5) * float(orig_wh[0]) / work_hw[1], (r + 0.5) * float(orig_wh[1]) / work_hw[0]


def threshold_boxes(m: np.ndarray, t: float, min_frac: float = MIN_COMPONENT_FRAC) -> Tuple[np.ndarray, List[Rect]]:
    """Mask m >= t * max(m) and bounding boxes (work pixels) of its 8-connected components with area
    >= ``min_frac`` of the image."""
    import cv2

    m = np.asarray(m, dtype=np.float32)
    mx = float(m.max()) if m.size else 0.0
    if mx <= 0:
        return np.zeros(m.shape, dtype=bool), []
    mask = (m >= t * mx)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(m.shape, dtype=bool)
    boxes = []
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area < min_frac * m.size:
            continue
        keep |= lab == k
        boxes.append((float(x), float(y), float(x + w), float(y + h)))
    return keep, boxes


def grow_region(m: np.ndarray, target_cells: int, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """OP region (design 4.3): connected (4-neighbour) region grown from the argmax, always adding
    the highest-valued frontier cell (ties -> lowest flat index), until it holds ``target_cells``."""
    m = np.asarray(m, dtype=np.float32)
    h, w = m.shape
    target = int(min(max(1, target_cells), h * w if valid is None else int(valid.sum())))
    vals = m if valid is None else np.where(valid, m, -np.inf)
    start = argmax_cell(vals)
    out = np.zeros((h, w), dtype=bool)
    seen = np.zeros((h, w), dtype=bool)
    heap = [(-float(vals[start]), start[0] * w + start[1])]
    seen[start] = True
    n = 0
    while heap and n < target:
        _, idx = heapq.heappop(heap)
        r, c = divmod(idx, w)
        out[r, c] = True
        n += 1
        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= rr < h and 0 <= cc < w and not seen[rr, cc] and (valid is None or valid[rr, cc]):
                seen[rr, cc] = True
                heapq.heappush(heap, (-float(vals[rr, cc]), rr * w + cc))
    return out


def work_mask_to_stored(mask: np.ndarray, stored_hw: Tuple[int, int]) -> np.ndarray:
    import cv2

    return cv2.resize(mask.astype(np.uint8), (int(stored_hw[1]), int(stored_hw[0])),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def stored_rects_to_work_mask(rects: Sequence[Tuple[int, int, int, int]], stored_hw, work_hw) -> np.ndarray:
    sy, sx = work_hw[0] / stored_hw[0], work_hw[1] / stored_hw[1]
    return rects_mask([(x0 * sx, y0 * sy, x1 * sx, y1 * sy) for x0, y0, x1, y1 in rects], work_hw)


def occlude_mask(image: np.ndarray, mask: np.ndarray, fill: str = "mean", fill_value: Optional[float] = None) -> np.ndarray:
    """``perturbations.occlude`` for an arbitrary stored-pixel mask (OP regions are not rectangles):
    ``mean`` = constant at the image mean (or ``fill_value``); ``blur`` = Gaussian with sigma = 0.25 x the
    shorter side of the mask's bounding box, pasted inside the mask."""
    from .perturbations import BLUR_SIGMA_FRAC

    image = np.asarray(image)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("expected a 2-D uint8 image")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != image.shape:
        raise ValueError("mask and image shapes differ")
    out = image.copy()
    if not mask.any():
        return out
    if fill == "mean":
        v = float(image.mean()) if fill_value is None else float(fill_value)
        out[mask] = np.uint8(np.clip(round(v), 0, 255))
        return out
    if fill != "blur":
        raise ValueError("fill must be mean or blur")
    import cv2

    ys, xs = np.nonzero(mask)
    sigma = BLUR_SIGMA_FRAC * min(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
    out[mask] = blurred[mask]
    return out


# ------------------------------------------------------------------ evidence statement (design 3.3)
LUNG_WINDOW = (0.10, 0.90, 0.10, 0.90)        # x0, x1, y0, y1 fractions: fixed lung-field proxy
CARDIAC_BOX = (0.35, 0.70, 0.45, 0.85)        # x0, x1, y0, y1 fractions (image right = patient left)
ZONES = ("upper", "mid", "lower")
SIDE_DOMINANCE = 0.65


def _frac_mask(hw, x0, x1, y0, y1) -> np.ndarray:
    h, w = hw
    return rects_mask([(x0 * w, y0 * h, x1 * w, y1 * h)], hw)


def region_masks(hw: Tuple[int, int]) -> Dict[str, np.ndarray]:
    """Fixed 2 x 3 lung-zone grid over the lung window plus the cardiac box. Image left = patient right."""
    x0, x1, y0, y1 = LUNG_WINDOW
    xm = (x0 + x1) / 2
    out = {}
    for si, (a, b) in (("right", (x0, xm)), ("left", (xm, x1))):
        for k, z in enumerate(ZONES):
            za, zb = y0 + (y1 - y0) * k / 3, y0 + (y1 - y0) * (k + 1) / 3
            out[f"{si}_{z}"] = _frac_mask(hw, a, b, za, zb)
    out["cardiac"] = _frac_mask(hw, *CARDIAC_BOX)
    return out


def evidence_statement(m: np.ndarray) -> Dict[str, str]:
    """Deterministic statement from map mass: side (right / left / bilateral / midline) and zone
    (upper / mid / lower / cardiac). Midline+cardiac when the cardiac box holds the largest region mass."""
    m = np.clip(np.asarray(m, dtype=np.float64), 0, None)
    regs = region_masks(m.shape)
    mass = {k: float(m[v].sum()) for k, v in regs.items()}
    if sum(mass.values()) <= 0:
        return {"side": "none", "zone": "none"}
    if mass["cardiac"] >= max(v for k, v in mass.items() if k != "cardiac"):
        return {"side": "midline", "zone": "cardiac"}
    r = sum(mass[f"right_{z}"] for z in ZONES)
    l_ = sum(mass[f"left_{z}"] for z in ZONES)
    side = "right" if r >= SIDE_DOMINANCE * (r + l_) else "left" if l_ >= SIDE_DOMINANCE * (r + l_) else "bilateral"
    zmass = {z: mass[f"right_{z}"] + mass[f"left_{z}"] for z in ZONES}
    return {"side": side, "zone": max(ZONES, key=lambda z: (zmass[z], -ZONES.index(z)))}


def gt_statement(gt_mask: np.ndarray) -> Dict[str, str]:
    """The same statement for a GT box-union mask (uniform mass inside the boxes)."""
    return evidence_statement(gt_mask.astype(np.float64))


# ------------------------------------------------------------------ randomization check
def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    a, b = np.ravel(a), np.ravel(b)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).correlation)


# ------------------------------------------------------------------ synthetic round trip (design 7.1)
def blob_image(shape_hw: Tuple[int, int], centre_xy: Tuple[float, float], radius: float, base: int = 60,
               peak: int = 250) -> np.ndarray:
    """Uniform image with one bright disc (pipeline check only)."""
    h, w = shape_hw
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w), base, dtype=np.uint8)
    img[(xx + 0.5 - centre_xy[0]) ** 2 + (yy + 0.5 - centre_xy[1]) ** 2 <= radius ** 2] = peak
    return img


def pool_to_grid(x: np.ndarray, grid: int) -> np.ndarray:
    """Average-pool a square model input (S x S) to grid x grid (S divisible by grid or not)."""
    S = x.shape[0]
    edges = np.linspace(0, S, grid + 1)
    out = np.zeros((grid, grid), dtype=np.float32)
    for i in range(grid):
        for j in range(grid):
            out[i, j] = x[int(edges[i]):max(int(edges[i]) + 1, int(edges[i + 1])),
                          int(edges[j]):max(int(edges[j]) + 1, int(edges[j + 1]))].mean()
    return out


def round_trip_error_cells(grid_map: np.ndarray, transform: str, stored_wh, centre_xy_stored, grid: int,
                           crop_size: int = 518) -> float:
    """Distance (in model grid cells) between the recovered peak and the true blob centre."""
    W, H = stored_wh
    wm, _ = grid_to_work(grid_map, transform, stored_wh, crop_size=crop_size)
    r, c = argmax_cell(wm)
    hw = wm.shape
    px, py = (c + 0.5) * W / hw[1], (r + 0.5) * H / hw[0]
    if transform == "squash":
        cell_w, cell_h = W / grid, H / grid
    elif transform == "letterbox":
        cell_w = cell_h = max(W, H) / grid
    else:
        cell_w = cell_h = min(W, H) / grid
    return float(math.hypot((px - centre_xy_stored[0]) / cell_w, (py - centre_xy_stored[1]) / cell_h))
