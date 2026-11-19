"""Experiment 4 localization metrics, category location prior, dev threshold choice, bootstrap and MDD.

Design: ``experiments/experiment4/DESIGN.md`` sections 4, 5, 9 and 2.3. Maps arrive in the work
frame (:mod:`xraybench.exp4_saliency`); GT boxes in MS-CXR original pixels.

Per-unit quantities (:func:`unit_metrics`):
* ``pg_hit``: argmax work cell, its centre mapped to original pixels, inside any GT box (no tolerance);
* ``iou``: IoU of the thresholded map mask (``t`` x max) with the GT box-union mask (work cells);
* ``recall@tau``: GT boxes matched one-to-one by thresholded-component boxes with IoU >= tau
  (greedy by IoU, highest first), as matched / n_gt (pooled as a ratio of sums);
* ``cnr`` = |mu_in - mu_out| / sqrt(var_in + var_out); ``energy`` = mass inside the GT union / total
  mass - GT area fraction;
* ``side_ok``: for units whose GT boxes lie wholly in one image half: map mass on that half > other.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import exp4_saliency as sal

PRIOR_GRID = 64
IOU_TAUS = (0.10, 0.25, 0.50)
Z_MDD = 1.959963984540054 + 0.8416212335729143     # two-sided alpha 0.05, power 0.80


# ------------------------------------------------------------------ boxes
def box_iou(a: sal.Rect, b: sal.Rect) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def greedy_matches(pred: Sequence[sal.Rect], gt: Sequence[sal.Rect], tau: float) -> int:
    """One-to-one matches with IoU >= tau, greedy by IoU (highest first; ties -> lowest indices)."""
    cand = sorted(((box_iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)),
                  key=lambda t: (-t[0], t[1], t[2]))
    used_p, used_g, n = set(), set(), 0
    for iou, i, j in cand:
        if iou < tau:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        n += 1
    return n


# ------------------------------------------------------------------ per unit
def pointing_hit(m: np.ndarray, boxes: Sequence[Mapping[str, float]], orig_wh, valid: Optional[np.ndarray] = None) -> int:
    vals = m if valid is None else np.where(valid, m, -np.inf)
    px, py = sal.cell_to_original(sal.argmax_cell(vals), m.shape, orig_wh)
    return int(any(b["x"] <= px < b["x"] + b["w"] and b["y"] <= py < b["y"] + b["h"] for b in boxes))


def side_of_boxes(boxes: Sequence[Mapping[str, float]], orig_w: float) -> Optional[str]:
    """'right' (image left half = patient right) / 'left' when every box lies wholly in one half."""
    half = orig_w / 2.0
    if all(b["x"] + b["w"] <= half for b in boxes):
        return "right"
    if all(b["x"] >= half for b in boxes):
        return "left"
    return None


def unit_metrics(m: np.ndarray, boxes: Sequence[Mapping[str, float]], orig_wh, t: Optional[float] = None,
                 valid: Optional[np.ndarray] = None) -> Dict[str, float]:
    m = np.clip(np.asarray(m, dtype=np.float64), 0, None)
    hw = m.shape
    gt = sal.box_mask(boxes, orig_wh, hw)
    out: Dict[str, float] = {"pg_hit": pointing_hit(m, boxes, orig_wh, valid), "n_gt": len(boxes),
                             "gt_area_frac": float(gt.mean())}
    tot = m.sum()
    inn, outv = m[gt], m[~gt]
    out["energy"] = float(inn.sum() / tot - gt.mean()) if tot > 0 else float("nan")
    out["cnr"] = (float(abs(inn.mean() - outv.mean()) / math.sqrt(inn.var() + outv.var()))
                  if inn.size and outv.size and (inn.var() + outv.var()) > 0 else float("nan"))
    side = side_of_boxes(boxes, orig_wh[0])
    if side is not None:
        half = hw[1] // 2
        r, l_ = m[:, :half].sum(), m[:, hw[1] - half:].sum()
        out["side_ok"] = float((r > l_) if side == "right" else (l_ > r))
    else:
        out["side_ok"] = float("nan")
    st, gs = sal.evidence_statement(m), sal.gt_statement(gt)
    out["stmt_side_ok"] = float(st["side"] == gs["side"])
    out["stmt_zone_ok"] = float(st["zone"] == gs["zone"])
    if t is not None:
        out.update(threshold_metrics(m, boxes, orig_wh, t, gt))
    return out


def threshold_metrics(m: np.ndarray, boxes, orig_wh, t: float, gt: Optional[np.ndarray] = None) -> Dict[str, float]:
    hw = m.shape
    gt = sal.box_mask(boxes, orig_wh, hw) if gt is None else gt
    mask, pboxes = sal.threshold_boxes(m, t)
    union = (mask | gt).sum()
    out = {"iou": float((mask & gt).sum() / union) if union else 0.0, "n_pred_boxes": len(pboxes)}
    gboxes = [sal.work_rect(b, orig_wh, hw) for b in boxes]
    for tau in IOU_TAUS:
        out[f"matched@{tau:.2f}"] = greedy_matches(pboxes, gboxes, tau)
    return out


def iou_at(m: np.ndarray, gt: np.ndarray, t: float) -> float:
    mask, _ = sal.threshold_boxes(m, t)
    union = (mask | gt).sum()
    return float((mask & gt).sum() / union) if union else 0.0


# ------------------------------------------------------------------ category location prior (design 4.4)
def normalized_gt(boxes: Sequence[Mapping[str, float]], orig_wh, grid: int = PRIOR_GRID) -> np.ndarray:
    return sal.box_mask(boxes, orig_wh, (grid, grid)).astype(np.float64)


def fit_prior(units: Iterable[Tuple[str, Sequence[Mapping[str, float]], Tuple[float, float]]],
              grid: int = PRIOR_GRID) -> Dict[str, np.ndarray]:
    """Mean GT mask per category in normalized coordinates (``units``: (category, boxes, orig_wh))."""
    acc: Dict[str, np.ndarray] = {}
    n: Dict[str, int] = {}
    for cat, boxes, wh in units:
        acc[cat] = acc.get(cat, np.zeros((grid, grid))) + normalized_gt(boxes, wh, grid)
        n[cat] = n.get(cat, 0) + 1
    return {c: (acc[c] / n[c]).astype(np.float32) for c in acc}


def prior_map(prior: Mapping[str, np.ndarray], category: str, work_hw) -> np.ndarray:
    return sal._resize(prior[category], work_hw)


def centre_gaussian(work_hw, sigma_frac: float = 0.25) -> np.ndarray:
    h, w = work_hw
    yy, xx = np.mgrid[0:h, 0:w]
    s = sigma_frac * min(h, w)
    return np.exp(-(((xx + 0.5 - w / 2) ** 2 + (yy + 0.5 - h / 2) ** 2) / (2 * s * s))).astype(np.float32)


# ------------------------------------------------------------------ dev threshold (design 2.3 item 1)
def choose_threshold(maps_and_gts: Sequence[Tuple[np.ndarray, np.ndarray]],
                     grid: Sequence[float] = sal.THRESHOLD_GRID) -> Dict[str, object]:
    """t in the grid maximizing mean IoU over dev units; ties -> smaller t."""
    res = {}
    for t in grid:
        res[float(t)] = float(np.mean([iou_at(m, g, t) for m, g in maps_and_gts])) if maps_and_gts else float("nan")
    best = max(res, key=lambda t: (res[t], -t))
    return {"t": best, "mean_iou_by_t": res, "n_units": len(maps_and_gts)}


# ------------------------------------------------------------------ bootstrap
def boot_weights(subject_ids: Sequence[str], n_boot: int = 2000, seed: int = 20261015):
    from .stats import PatientBootstrap

    return PatientBootstrap(np.asarray(subject_ids), n_boot=n_boot, seed=seed)


def boot_mean(values: np.ndarray, boot, den: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Point, percentile 95% CI, bootstrap SE and two-sided p (sign) of a (ratio of) mean(s);
    NaN values are dropped from both numerator and denominator."""
    v = np.asarray(values, dtype=np.float64)
    d = np.ones_like(v) if den is None else np.asarray(den, dtype=np.float64)
    ok = ~np.isnan(v) & ~np.isnan(d)
    v, d = np.where(ok, v, 0.0), np.where(ok, d, 0.0)
    if d.sum() == 0:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan"),
                "n": 0, "p_value": float("nan")}
    point = float(v.sum() / d.sum())
    reps = []
    for rows in boot.chunks():
        W = boot.weights(rows)
        reps.append((W @ v) / np.maximum(W @ d, 1e-12))
    r = np.concatenate(reps)
    lo, hi = np.percentile(r, [2.5, 97.5])
    p = min(1.0, 2 * min(float((r <= 0).mean()), float((r >= 0).mean())))
    return {"point": point, "ci_low": float(lo), "ci_high": float(hi), "se": float(r.std(ddof=1)),
            "n": int(ok.sum()), "p_value": max(p, 1.0 / (len(r) + 1))}


def mdd_scaled(se_dev: float, n_subj_dev: int, n_subj_target: int) -> Dict[str, float]:
    """MDD (80 % power, two-sided 0.05) on a target set: SE scaled by sqrt(n_dev / n_target) subjects
    (the dev patient-cluster bootstrap SE carries the intra-patient correlation)."""
    se_t = float(se_dev) * math.sqrt(n_subj_dev / n_subj_target)
    return {"se_dev": float(se_dev), "se_target": se_t, "mdd": Z_MDD * se_t,
            "n_subjects_dev": int(n_subj_dev), "n_subjects_target": int(n_subj_target)}
