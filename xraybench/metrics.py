"""Classification metrics for the frozen Experiment 1 protocol (section 5.1).

Every metric here is *bootstrap-weight aware*: it takes a weight matrix ``W`` of shape
``(b, N)`` (one row per bootstrap replicate, one column per study; entry = how many times
the study's patient was drawn) and returns one value per row. ``W=None`` means the
observed data (a single row of ones). The cluster bootstrap in ``xraybench.stats``
therefore never materialises resampled datasets; it only builds weight rows, and all
replicates of a chunk are scored with a few matrix operations.

Conventions (documented once, used everywhere)
----------------------------------------------
- Labels ``y`` are binary {0, 1}; scores ``s`` are probabilities (or any monotone score
  for AUROC/AUPRC).
- **AUROC**: Mann-Whitney with ties counted 1/2 (identical to
  ``sklearn.metrics.roc_auc_score``).
- **AUPRC**: average precision, sum over distinct thresholds of (R_n - R_{n-1}) P_n,
  no interpolation (identical to ``sklearn.metrics.average_precision_score``).
  Prevalence is always reported beside it.
- **Threshold rule**: a study is predicted positive iff ``score >= threshold``.
  ``f1_optimal_threshold`` picks, among the observed score values, the one maximising F1;
  ties go to the **lowest** such threshold (protocol 5.1). ``youden_threshold`` does the
  same for Youden's J (sensitivity analysis only). Thresholds are chosen on ``val``
  scores *after* calibration and frozen before test.
- **Brier** = mean (p - y)^2. **ECE** = sum_b (n_b / N) |mean(y_b) - mean(p_b)| over
  15 equal-width bins on [0, 1]; bin b = floor(15 p), p = 1 goes into the last bin.
  Positive-class (binary, per label) ECE.
- **Drop rule (protocol 6)**: when a label has no positives or no negatives in a
  replicate, every per-label metric of that label is NaN for that replicate ("dropped");
  any macro average containing a dropped label is NaN for that replicate. PPV is also NaN
  when nothing is predicted positive. The bootstrap counts NaNs as dropped replicates.
- **Macro averages**: unweighted mean over the listed labels (9 primary labels from
  protocol 5.1, or all 14).
- **Calibration** (protocol 5.1): per-label temperature or Platt scaling on the logit of
  the score, fit on ``val`` by maximum likelihood (no target smoothing), then frozen. The
  slope is constrained positive (a = 1/T > 0; Platt a in [1e-4, 1e4]), so every map is
  strictly increasing and AUROC/AUPRC are unchanged by calibration; the calibrated
  variant therefore reuses the ranking of the uncalibrated scores (``rank_structures``).
  The method is chosen per experiment before fitting. Uncalibrated metrics are always
  reported too.
"""
from __future__ import annotations

import dataclasses
import json
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import ECE_BINS, LABELS, PRIMARY_LABELS

MetricFn = Callable[[Optional[np.ndarray]], Dict[str, np.ndarray]]


# --------------------------------------------------------------------- helpers
def as_weights(W: Optional[np.ndarray], n: int) -> np.ndarray:
    """Normalise ``W`` to a float64 ``(b, n)`` matrix (None -> one row of ones)."""
    if W is None:
        return np.ones((1, n), dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    if W.ndim == 1:
        W = W[None, :]
    if W.shape[1] != n:
        raise ValueError(f"weights have {W.shape[1]} columns, expected {n}")
    return W


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _check_binary(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.size and not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be binary 0/1")
    return y.astype(np.float64)


class _RankStructure:
    """Score order and tie groups of one (y, s) pair, reused across replicate chunks."""

    def __init__(self, y: np.ndarray, s: np.ndarray):
        y = _check_binary(y)
        s = np.asarray(s, dtype=np.float64)
        if y.shape != s.shape or y.ndim != 1:
            raise ValueError("y and s must be 1-D arrays of the same length")
        if not np.isfinite(s).all():
            raise ValueError("scores must be finite")
        self.n = len(y)
        self.order = np.argsort(s, kind="mergesort")
        ss = s[self.order]
        self.starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]]) if self.n else np.zeros(0, int)
        self.has_ties = len(self.starts) < self.n
        self.y_sorted = y[self.order]
        self._cache = None

    def group_sums(self, W: np.ndarray):
        """Per tie-group positive and negative weight, ascending score: (b, G) each."""
        Ws = np.take(W, self.order, axis=1)          # np.take: ~4x faster than fancy indexing
        pos = Ws * self.y_sorted
        neg = Ws - pos
        if self.has_ties:
            pos = np.add.reduceat(pos, self.starts, axis=1)
            neg = np.add.reduceat(neg, self.starts, axis=1)
        return pos, neg

    def compute(self, W: np.ndarray):
        """(auroc, ap, w_pos, w_neg) for weight matrix W; one-entry cache on the identical
        W object (it keeps a reference, so ids cannot be recycled), which lets several
        metric functions sharing this structure score a chunk once."""
        if self._cache is not None and self._cache[0] is W:
            return self._cache[1]
        gp, gn = self.group_sums(W)
        cgp, cgn = np.cumsum(gp, axis=1), np.cumsum(gn, axis=1)
        wp, wn = cgp[:, -1].copy(), cgn[:, -1].copy()
        # AUROC numerator: sum_g gp_g (neg weight strictly below + 1/2 tied neg weight)
        auc_num = (gp * (cgn - 0.5 * gn)).sum(axis=1)
        valid = (wp > 0) & (wn > 0)
        auc = np.where(valid, _safe_div(auc_num, wp * wn), np.nan)
        # AP: at threshold s_g, TP = weight of positives with score >= s_g (same for FP)
        tp = wp[:, None] - cgp + gp
        fp = wn[:, None] - cgn + gn
        den = tp + fp
        prec = np.zeros_like(tp)
        np.divide(tp, den, out=prec, where=den > 0)
        ap = np.where(valid, _safe_div((gp * prec).sum(axis=1), wp), np.nan)
        res = (auc, ap, wp, wn)
        self._cache = (W, res)
        return res


def ranking_metrics(y, s, W=None, structure: Optional[_RankStructure] = None):
    """Weighted AUROC and average precision; returns ``(auroc, ap, w_pos, w_neg)``, each (b,).

    NaN where the replicate has no positive or no negative weight (drop rule)."""
    st = structure or _RankStructure(y, s)
    return st.compute(as_weights(W, st.n))


def auroc(y, s, W=None) -> np.ndarray:
    """Weighted AUROC per replicate row (ties = 1/2); scalar-like (1,) array for W=None."""
    return ranking_metrics(y, s, W)[0]


def average_precision(y, s, W=None) -> np.ndarray:
    """Weighted average precision (AUPRC) per replicate row."""
    return ranking_metrics(y, s, W)[1]


# -------------------------------------------------------- threshold selection
def _desc_groups(y, s):
    y = _check_binary(y).astype(np.int64)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    ss, ys = s[order], y[order]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    ends = np.r_[starts[1:], len(ss)] - 1
    tp = np.cumsum(ys)[ends]
    fp = (ends + 1) - tp
    return ss[starts], tp, fp, int(ys.sum()), int(len(ys) - ys.sum())


def f1_optimal_threshold(y, s) -> Dict[str, float]:
    """Protocol 5.1 threshold: maximise F1 over observed score values (positive iff
    ``s >= t``); ties -> lowest threshold. F1 is compared exactly (integer ratios)."""
    thr, tp, fp, n_pos, _ = _desc_groups(y, s)
    if n_pos == 0:
        return {"threshold": float("nan"), "f1": float("nan"), "n_ties": 0}
    num, den = 2 * tp, tp + fp + n_pos          # F1 = 2TP / (2TP + FP + FN) = 2TP / (TP + FP + P)
    # exact comparison: a/b > c/d <=> a*d > c*b (all positive integers)
    best = 0
    for i in range(1, len(thr)):
        if num[i] * den[best] >= num[best] * den[i]:   # '>=': later = lower threshold wins ties
            best = i
    n_ties = int(sum(num[i] * den[best] == num[best] * den[i] for i in range(len(thr))))
    return {"threshold": float(thr[best]), "f1": float(num[best] / den[best]), "n_ties": n_ties}


def youden_threshold(y, s) -> Dict[str, float]:
    """Youden-J threshold (sensitivity analysis): max TPR - FPR; ties -> lowest threshold."""
    thr, tp, fp, n_pos, n_neg = _desc_groups(y, s)
    if n_pos == 0 or n_neg == 0:
        return {"threshold": float("nan"), "youden_j": float("nan"), "n_ties": 0}
    j_int = tp * n_neg - fp * n_pos            # J * P * N, exact integers
    best_val = j_int.max()
    idx = np.flatnonzero(j_int == best_val)
    best = int(idx[-1])
    return {"threshold": float(thr[best]), "youden_j": float(best_val / (n_pos * n_neg)),
            "n_ties": int(len(idx))}


def choose_thresholds(Y, S, label_names: Sequence[str] = LABELS) -> Dict[str, Dict[str, Dict[str, float]]]:
    """F1-optimal (primary) and Youden (sensitivity) thresholds for every label column."""
    Y, S = np.asarray(Y), np.asarray(S, dtype=np.float64)
    return {
        "f1": {name: f1_optimal_threshold(Y[:, j], S[:, j]) for j, name in enumerate(label_names)},
        "youden": {name: youden_threshold(Y[:, j], S[:, j]) for j, name in enumerate(label_names)},
    }


def confusion_at_thresholds(Y, S, thresholds, W=None):
    """Weighted TP, FP, FN, TN at per-label thresholds; each (b, L)."""
    Y = np.asarray(Y, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    if Y.ndim == 1:
        Y, S = Y[:, None], S[:, None]
    t = np.asarray(thresholds, dtype=np.float64).reshape(1, -1)
    pred = (S >= t).astype(np.float64)      # NaN threshold -> nothing predicted positive
    W = as_weights(W, Y.shape[0])
    tp = W @ (Y * pred)
    fp = W @ ((1 - Y) * pred)
    fn = W @ (Y * (1 - pred))
    tn = W @ ((1 - Y) * (1 - pred))
    return tp, fp, fn, tn


def threshold_metrics(Y, S, thresholds, W=None) -> Dict[str, np.ndarray]:
    """Sensitivity, specificity, PPV, NPV, F1 at fixed thresholds; each (b, L)."""
    tp, fp, fn, tn = confusion_at_thresholds(Y, S, thresholds, W)
    valid = ((tp + fn) > 0) & ((fp + tn) > 0)
    out = {
        "sensitivity": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp),
        "ppv": _safe_div(tp, tp + fp),
        "npv": _safe_div(tn, tn + fn),
        "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
    }
    return {k: np.where(valid, v, np.nan) for k, v in out.items()}


# ----------------------------------------------------------------- calibration
def ece_bin_index(p, n_bins: int = ECE_BINS) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if ((p < 0) | (p > 1)).any():
        raise ValueError("probabilities must lie in [0, 1]")
    return np.minimum((p * n_bins).astype(np.int64), n_bins - 1)


def brier(Y, P, W=None) -> np.ndarray:
    """Weighted Brier score per label: (b, L)."""
    Y = np.asarray(Y, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    if Y.ndim == 1:
        Y, P = Y[:, None], P[:, None]
    W = as_weights(W, Y.shape[0])
    return _safe_div(W @ (P - Y) ** 2, W.sum(axis=1, keepdims=True))


def ece(Y, P, W=None, n_bins: int = ECE_BINS) -> np.ndarray:
    """Weighted expected calibration error per label, equal-width bins: (b, L).

    sum_b (n_b/N)|ybar_b - pbar_b| = sum_b |sum_y_b - sum_p_b| / N (no division by n_b)."""
    Y = np.asarray(Y, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    if Y.ndim == 1:
        Y, P = Y[:, None], P[:, None]
    W = as_weights(W, Y.shape[0])
    total = W.sum(axis=1)
    out = np.empty((W.shape[0], Y.shape[1]))
    eye = np.eye(n_bins)
    for j in range(Y.shape[1]):
        onehot = eye[ece_bin_index(P[:, j], n_bins)]                    # (N, bins)
        diff = W @ (onehot * (Y[:, j] - P[:, j])[:, None])              # sum_y - sum_p per bin
        out[:, j] = np.abs(diff).sum(axis=1)
    return _safe_div(out, total[:, None])


def reliability_table(y, p, n_bins: int = ECE_BINS) -> List[Dict[str, float]]:
    """Aggregate reliability-diagram data for one label (bin counts and means only)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    idx = ece_bin_index(p, n_bins)
    rows = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        rows.append({"bin": b, "lo": b / n_bins, "hi": (b + 1) / n_bins, "n": n,
                     "mean_pred": float(p[m].mean()) if n else None,
                     "frac_pos": float(y[m].mean()) if n else None})
    return rows


_EPS = 1e-7


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1 - _EPS)
    return np.log(p) - np.log1p(-p)


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=np.float64)))


@dataclasses.dataclass
class CalibrationMap:
    """Per-label map p -> sigmoid(a * logit(p) + b). Temperature: a = 1/T, b = 0."""

    method: str
    label_names: List[str]
    a: List[float]
    b: List[float]
    fit_info: Optional[List[Dict[str, object]]] = None

    def apply(self, P) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64)
        if self.method == "none":
            return P.copy()
        a = np.asarray(self.a).reshape(1, -1)
        b = np.asarray(self.b).reshape(1, -1)
        return _sigmoid(a * _logit(P) + b)

    def to_dict(self) -> Dict[str, object]:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1, sort_keys=True)

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "CalibrationMap":
        return cls(method=d["method"], label_names=list(d["label_names"]), a=list(d["a"]),
                   b=list(d["b"]), fit_info=d.get("fit_info"))

    @classmethod
    def identity(cls, label_names: Sequence[str] = LABELS) -> "CalibrationMap":
        n = len(label_names)
        return cls("none", list(label_names), [1.0] * n, [0.0] * n, None)


def _fit_one(y, p, method: str):
    from scipy.optimize import minimize

    z = _logit(p)
    sgn = 2.0 * np.asarray(y, dtype=np.float64) - 1.0
    n = len(z)

    def nll(theta):
        a, b = (theta[0], theta[1]) if method == "platt" else (theta[0], 0.0)
        t = sgn * (a * z + b)
        loss = np.logaddexp(0.0, -t).sum() / n
        g = -sgn * _sigmoid(-t) / n                  # d loss / d u, u = a z + b
        grad = [float((g * z).sum())] + ([float(g.sum())] if method == "platt" else [])
        return loss, np.asarray(grad)

    if method == "platt":
        res = minimize(nll, x0=np.array([1.0, 0.0]), jac=True, method="L-BFGS-B",
                       bounds=[(1e-4, 1e4), (None, None)])   # a > 0: strictly increasing map
        a, b = float(res.x[0]), float(res.x[1])
    else:
        res = minimize(nll, x0=np.array([1.0]), jac=True, method="L-BFGS-B",
                       bounds=[(1e-4, 1e4)])
        a, b = float(res.x[0]), 0.0
    return a, b, {"converged": bool(res.success), "nll": float(res.fun), "n_iter": int(res.nit),
                  **({"temperature": 1.0 / a} if method == "temperature" else {})}


def fit_calibration(Y, P, method: str, label_names: Sequence[str] = LABELS) -> CalibrationMap:
    """Fit a per-label calibration map on VAL predictions (protocol 5.1)."""
    if method not in ("none", "temperature", "platt"):
        raise ValueError(f"unknown calibration method {method!r}")
    if method == "none":
        return CalibrationMap.identity(label_names)
    Y, P = np.asarray(Y), np.asarray(P, dtype=np.float64)
    a, b, info = [], [], []
    for j in range(P.shape[1]):
        aj, bj, ij = _fit_one(Y[:, j], P[:, j], method)
        a.append(aj)
        b.append(bj)
        info.append(ij)
    return CalibrationMap(method, list(label_names), a, b, info)


# --------------------------------------------------- composite metric function
def make_rank_structures(Y, S) -> List[_RankStructure]:
    """Per-label score order / tie structures (shareable between metric functions)."""
    Y, S = np.asarray(Y), np.asarray(S, dtype=np.float64)
    return [_RankStructure(Y[:, j], S[:, j]) for j in range(Y.shape[1])]


def _macro(per_label: np.ndarray, idx: Sequence[int]) -> np.ndarray:
    """Unweighted mean over columns ``idx``; NaN if any constituent is NaN (drop rule)."""
    return per_label[:, list(idx)].mean(axis=1)


def classification_metric_fn(Y, S, thresholds_f1=None, thresholds_youden=None,
                             label_names: Sequence[str] = LABELS,
                             primary_labels: Sequence[str] = PRIMARY_LABELS,
                             with_calibration_metrics: bool = True,
                             rank_structures: Optional[Sequence[_RankStructure]] = None) -> MetricFn:
    """Build ``fn(W) -> {metric_name: (b,) array}`` for one model on one study set.

    Keys: ``auroc/<label>``, ``auprc/<label>``, ``brier/<label>``, ``ece/<label>``,
    ``{sensitivity,specificity,ppv,npv,f1}@{f1,youden}/<label>`` (when thresholds given),
    ``macro_auroc_9`` (primary endpoint), ``macro_auroc_14``, ``macro_auprc_9``,
    ``macro_auprc_14``, ``macro_f1_9`` / ``macro_f1_14`` (at F1 thresholds),
    ``macro_ece_9``, ``macro_ece_14``, ``macro_brier_9``, ``macro_brier_14``.
    ``_9`` macros use ``primary_labels`` present in ``label_names``; ``_14`` uses all
    columns (named ``_14`` only when there are 14).

    ``rank_structures`` (from ``make_rank_structures(Y, S_uncalibrated)``) lets a calibrated
    variant share AUROC/AUPRC computation with the uncalibrated one (strictly increasing
    calibration maps preserve the ranking)."""
    Y = np.asarray(Y)
    S = np.asarray(S, dtype=np.float64)
    if Y.shape != S.shape or Y.ndim != 2:
        raise ValueError("Y and S must be (N, L) arrays of the same shape")
    names = list(label_names)
    if len(names) != Y.shape[1]:
        raise ValueError("label_names length does not match columns")
    structures = (list(rank_structures) if rank_structures is not None
                  else make_rank_structures(Y, S))
    prim = [names.index(n) for n in primary_labels if n in names]
    all_idx = list(range(len(names)))
    tag_all = "14" if len(names) == 14 else str(len(names))
    tag_prim = str(len(prim))
    Yf = Y.astype(np.float64)

    def fn(W=None):
        W = as_weights(W, Y.shape[0])
        out: Dict[str, np.ndarray] = {}
        au = np.empty((W.shape[0], len(names)))
        ap = np.empty_like(au)
        for j, st in enumerate(structures):
            au[:, j], ap[:, j], _, _ = st.compute(W)
        valid = ~np.isnan(au)                 # label has positives and negatives in replicate
        per = {"auroc": au, "auprc": ap}
        if with_calibration_metrics:
            per["brier"] = np.where(valid, brier(Yf, S, W), np.nan)
            per["ece"] = np.where(valid, ece(Yf, S, W), np.nan)
        for tag, thr in (("f1", thresholds_f1), ("youden", thresholds_youden)):
            if thr is None:
                continue
            tm = threshold_metrics(Yf, S, thr, W)
            for k, v in tm.items():
                per[f"{k}@{tag}"] = v
        for metric, arr in per.items():
            for j, name in enumerate(names):
                out[f"{metric}/{name}"] = arr[:, j]
        for metric in ("auroc", "auprc") + (("ece", "brier") if with_calibration_metrics else ()):
            if prim:
                out[f"macro_{metric}_{tag_prim}"] = _macro(per[metric], prim)
            out[f"macro_{metric}_{tag_all}"] = _macro(per[metric], all_idx)
        if "f1@f1" in per:
            if prim:
                out[f"macro_f1_{tag_prim}"] = _macro(per["f1@f1"], prim)
            out[f"macro_f1_{tag_all}"] = _macro(per["f1@f1"], all_idx)
        return out

    return fn


def prevalence_table(Y, subject_idx, label_names: Sequence[str] = LABELS) -> Dict[str, Dict[str, float]]:
    """Aggregate per-label counts: n, positives, prevalence, positive patients."""
    Y = np.asarray(Y)
    subject_idx = np.asarray(subject_idx)
    out = {}
    for j, name in enumerate(label_names):
        y = Y[:, j].astype(bool)
        out[name] = {"n": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean()) if len(y) else float("nan"),
                     "n_pos_patients": int(len(np.unique(subject_idx[y])))}
    return out
