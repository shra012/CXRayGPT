"""Experiment 6: error outcomes, uncertainty signals, development split, risk models and thresholds.

``experiments/experiment6/DESIGN_DRAFT.md`` sections 2-5 and 7. Pure numpy / pandas / scikit-learn
(no torch, no data access): the runner (``scripts/exp6_run.py``) loads the files and passes arrays.
Every signal is oriented so that **higher = riskier**. No report text is handled here except by
:func:`style_signals` and :func:`h0_scores`, which return numbers only.

Outcome (3.1): 12 pathology labels (the 14 minus No Finding and Support Devices), U-Zero binarised
CheXbert codes of the generated report vs the reference (CheXbert of ``target_original``).
FA = generated 1, reference 0; OM = generated 0, reference 1. E1 = any FA/OM; E1-count = number of
FA + OM; E-rare = any FA/OM on the five descriptive (rare) labels of protocol 5.1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import DESCRIPTIVE_LABELS, LABELS
from . import exp6_metrics as M

SEED = 20261015
RISK_LABELS = tuple(n for n in LABELS if n not in ("No Finding", "Support Devices"))      # 12
RISK_IDX = tuple(LABELS.index(n) for n in RISK_LABELS)
RARE_LABELS = tuple(DESCRIPTIVE_LABELS)                                                   # 5
RARE_IDX12 = tuple(RISK_LABELS.index(n) for n in RARE_LABELS)
NEAR_MARGIN = 0.5                                       # U2 count of labels within 0.5 logit of the threshold

# Model selection (5.2, D6)
C_GRID = (0.01, 0.1, 1.0, 10.0)
MAX_FEATURES = 8
MIN_GAIN = 0.005
STYLE_MIN_GAIN = 0.01
N_FOLDS = 5
BASELINE_POOL = ("U1_kens3", "U2_margin", "U3a", "U3b", "U3c")             # B-best candidates (5.1)
STYLE_FEATURES = ("U7_len", "U7_maxlen", "U7_repeat")
# Signals entering forward selection (U1-U8); exploratory U4 finding-sentence NLL and H0 are excluded.
MODEL_POOL = ("U1_kens3", "U1_c2", "U1_gcls", "U2_margin", "U2_near", "U3a", "U3b", "U3c",
              "U4_nll_mean", "U4_nll_max", "U4_ent_mean", "U5_vote_ent", "U5_disagree",
              "U6a_flips", "U6b_flips", "U7_len", "U7_maxlen", "U7_repeat", "U8_ood")


# ------------------------------------------------------------------ outcomes
def binarize_codes(codes) -> np.ndarray:
    """CheXbert codes (0 blank, 1 pos, 2 neg, 3 uncertain), LABELS order -> U-Zero binary."""
    c = np.asarray(codes)
    if c.size and not np.isin(c, (0, 1, 2, 3)).all():
        raise ValueError("CheXbert codes must be in {0, 1, 2, 3}")
    return (c == 1).astype(np.int8)


def outcomes(gen_bin, ref_bin) -> Dict[str, np.ndarray]:
    """(N, 14) binary generated / reference -> FA, OM (N, 12) and the report-level outcomes."""
    g = np.asarray(gen_bin)[:, RISK_IDX].astype(np.int8)
    r = np.asarray(ref_bin)[:, RISK_IDX].astype(np.int8)
    fa = ((g == 1) & (r == 0)).astype(np.int8)
    om = ((g == 0) & (r == 1)).astype(np.int8)
    err = fa | om
    return {"fa": fa, "om": om, "err": err, "E1": err.any(1).astype(np.int8),
            "E1_count": err.sum(1).astype(np.int64), "FA_count": fa.sum(1).astype(np.int64),
            "OM_count": om.sum(1).astype(np.int64),
            "E_rare": err[:, list(RARE_IDX12)].any(1).astype(np.int8),
            "ref_normal": (r.sum(1) == 0).astype(np.int8)}


# ------------------------------------------------------------------ development split (2, D1)
def patient_split(subject_ids, seed: int = SEED, fraction: float = 0.5) -> np.ndarray:
    """Boolean mask: True = D-fit. Seeded permutation of the sorted unique patients; the first
    ``round(fraction · n_patients)`` patients are D-fit, the rest D-cal."""
    s = np.asarray(subject_ids).astype(str)
    pats = np.unique(s)
    perm = np.random.default_rng(seed).permutation(len(pats))
    fit = set(pats[perm[: int(round(fraction * len(pats)))]].tolist())
    return np.array([x in fit for x in s], dtype=bool)


def patient_folds(subject_ids, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Fold index per study, patients assigned round-robin over a seeded permutation."""
    s = np.asarray(subject_ids).astype(str)
    pats, inv = np.unique(s, return_inverse=True)
    perm = np.random.default_rng(seed + 1).permutation(len(pats))
    fold_of = np.empty(len(pats), dtype=np.int64)
    fold_of[perm] = np.arange(len(pats)) % n_folds
    return fold_of[inv]


# ------------------------------------------------------------------ classifier-based signals
def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def binary_entropy(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def u1_entropy(P14) -> np.ndarray:
    """U1: mean binary entropy (bits) over the 12 risk labels."""
    return binary_entropy(np.asarray(P14)[:, RISK_IDX]).mean(1)


def margins(P14, thr14) -> np.ndarray:
    """|logit p - logit t| per risk label (N, 12)."""
    P = np.asarray(P14)[:, RISK_IDX]
    t = np.asarray(thr14)[list(RISK_IDX)]
    return np.abs(_logit(P) - _logit(t)[None, :])


def u2_margin(P14, thr14) -> Tuple[np.ndarray, np.ndarray]:
    """U2: (negated minimum margin, number of labels within NEAR_MARGIN logit)."""
    m = margins(P14, thr14)
    return -m.min(1), (m < NEAR_MARGIN).sum(1).astype(np.float64)


def f1max_thresholds(Y14, P14) -> np.ndarray:
    """Per-label F1-max thresholds (xraybench.metrics.f1_optimal_threshold), NaN-safe (0.5 if no positive)."""
    from .metrics import f1_optimal_threshold

    Y, P = np.asarray(Y14), np.asarray(P14)
    out = np.full(Y.shape[1], 0.5)
    for j in range(Y.shape[1]):
        if 0 < Y[:, j].sum() < len(Y):
            out[j] = float(f1_optimal_threshold(Y[:, j], P[:, j])["threshold"])
    return out


def disagreement(A14, B14, idx: Sequence[int] = RISK_IDX) -> np.ndarray:
    """Number of risk labels where two binary label vectors differ (U3a, U3b, U6 flips)."""
    A, B = np.asarray(A14)[:, list(idx)], np.asarray(B14)[:, list(idx)]
    return (A != B).sum(1).astype(np.float64)


def u3c_spread(member_probs: Sequence[np.ndarray]) -> np.ndarray:
    """U3c: SD over ensemble members of the member logits, averaged over the 12 risk labels."""
    Z = np.stack([_logit(np.asarray(p)[:, RISK_IDX]) for p in member_probs])     # (m, N, 12)
    return Z.std(0, ddof=0).mean(1)


# ------------------------------------------------------------------ sampling / perturbation signals
def u5_self_consistency(sample_bins: np.ndarray, greedy_bin: np.ndarray) -> Dict[str, np.ndarray]:
    """``sample_bins`` (K, N, 14) binary labels of K sampled reports; ``greedy_bin`` (N, 14).

    U5_vote_ent: per-label binary entropy of the positive vote share over the K samples, mean over
    the 12 risk labels. U5_disagree: mean over samples of the number of risk labels that differ from
    the greedy report. Also returns the per-label vote entropy (N, 12) for the label-level model."""
    S = np.asarray(sample_bins)[:, :, RISK_IDX].astype(np.float64)
    G = np.asarray(greedy_bin)[:, RISK_IDX].astype(np.float64)
    share = S.mean(0)
    K = S.shape[0]
    ent = np.where((share > 0) & (share < 1), binary_entropy(share), 0.0)
    return {"U5_vote_ent": ent.mean(1), "U5_disagree": (S != G[None]).sum(2).mean(0),
            "vote_ent_label": ent, "vote_share_label": share, "K": K}


def mahalanobis_fit(X: np.ndarray) -> Dict[str, np.ndarray]:
    """Ledoit-Wolf shrinkage covariance of the reference (generator-train) CLS tokens."""
    from sklearn.covariance import LedoitWolf

    lw = LedoitWolf().fit(np.asarray(X, dtype=np.float64))
    return {"mean": lw.location_, "precision": lw.precision_, "shrinkage": float(lw.shrinkage_)}


def mahalanobis(X: np.ndarray, fit: Mapping[str, np.ndarray]) -> np.ndarray:
    D = np.asarray(X, dtype=np.float64) - fit["mean"][None, :]
    return np.sqrt(np.einsum("ij,jk,ik->i", D, fit["precision"], D).clip(min=0))


# ------------------------------------------------------------------ text-derived controls (numbers only)
def style_signals(texts: Sequence[str], n_new_tokens: Sequence[int], stop_reasons: Sequence[str]) -> Dict[str, np.ndarray]:
    """U7: length in new tokens, hit the 160-token cap, a word 4-gram repeated >= 3 times (Exp 3 rule)."""
    from .exp3_review import repeated_ngram

    return {"U7_len": np.asarray(n_new_tokens, dtype=np.float64),
            "U7_maxlen": np.array([s == "max_new_tokens" for s in stop_reasons], dtype=np.float64),
            "U7_repeat": np.array([repeated_ngram(t) for t in texts], dtype=np.float64)}


def h0_scores(texts: Sequence[str], P14: np.ndarray, core_module, threshold: float = 0.5) -> Dict[str, np.ndarray]:
    """H0: ``CXRayGPT/core.py`` ``compute_hallucination_score`` with default weights, unchanged.
    ``class_probs`` = the 14 G-ENC-cls probabilities, ``predicted_classes`` = labels with p >= 0.5."""
    out = {"H0": [], "H0_class_entropy": [], "H0_meaning_gap": []}
    for t, p in zip(texts, np.asarray(P14)):
        pred = [LABELS[j] for j in range(len(LABELS)) if p[j] >= threshold]
        r = core_module.compute_hallucination_score(p, "" if t is None else str(t), predicted_classes=pred or None)
        out["H0"].append(r["hallucination_score"])
        out["H0_class_entropy"].append(r["class_entropy"])
        out["H0_meaning_gap"].append(r["class_meaning_gap"])
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


# ------------------------------------------------------------------ baselines and the risk model (5.1, 5.2)
def best_single(signals: Mapping[str, np.ndarray], y, pool: Sequence[str] = BASELINE_POOL) -> Dict[str, object]:
    aucs = {k: M.auroc(y, signals[k]) for k in pool}
    best = max(aucs, key=lambda k: (aucs[k], -pool.index(k)))
    return {"name": best, "auroc_fit": aucs}


class Standardizer:
    def __init__(self, mean, sd):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.sd = np.asarray(sd, dtype=np.float64)

    @classmethod
    def fit(cls, X):
        X = np.asarray(X, dtype=np.float64)
        sd = X.std(0)
        return cls(X.mean(0), np.where(sd > 0, sd, 1.0))

    def __call__(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean) / self.sd


def _fit_lr(X, y, C):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=5000).fit(X, y)


def cv_auroc(X: np.ndarray, y: np.ndarray, folds: np.ndarray, C: float) -> float:
    """Pooled out-of-fold AUROC; the scaler is fitted inside each training fold."""
    oof = np.zeros(len(y))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        sc = Standardizer.fit(X[tr])
        m = _fit_lr(sc(X[tr]), y[tr], C)
        oof[te] = m.decision_function(sc(X[te]))
    return M.auroc(y, oof)


@dataclass
class RiskModel:
    features: List[str]
    C: float
    scaler: Standardizer
    coef: np.ndarray
    intercept: float
    selection_path: List[Dict[str, object]] = field(default_factory=list)

    def decision(self, signals: Mapping[str, np.ndarray]) -> np.ndarray:
        X = np.column_stack([np.asarray(signals[f], dtype=np.float64) for f in self.features])
        return self.scaler(X) @ self.coef + self.intercept

    def to_dict(self) -> Dict[str, object]:
        return {"features": self.features, "C": self.C, "scaler_mean": self.scaler.mean.tolist(),
                "scaler_sd": self.scaler.sd.tolist(), "coef": self.coef.tolist(), "intercept": self.intercept,
                "selection_path": self.selection_path}

    @classmethod
    def from_dict(cls, d) -> "RiskModel":
        return cls(list(d["features"]), float(d["C"]), Standardizer(d["scaler_mean"], d["scaler_sd"]),
                   np.asarray(d["coef"], dtype=np.float64), float(d["intercept"]), list(d.get("selection_path", [])))


def fit_fixed(signals: Mapping[str, np.ndarray], y, features: Sequence[str], C: float) -> RiskModel:
    X = np.column_stack([np.asarray(signals[f], dtype=np.float64) for f in features])
    sc = Standardizer.fit(X)
    m = _fit_lr(sc(X), np.asarray(y), C)
    return RiskModel(list(features), float(C), sc, m.coef_[0].astype(np.float64), float(m.intercept_[0]))


def forward_select(signals: Mapping[str, np.ndarray], y, subject_ids, pool: Sequence[str] = MODEL_POOL, *,
                   c_grid: Sequence[float] = C_GRID, max_features: int = MAX_FEATURES, min_gain: float = MIN_GAIN,
                   style: Sequence[str] = STYLE_FEATURES, style_gain: float = STYLE_MIN_GAIN,
                   n_folds: int = N_FOLDS, seed: int = SEED) -> RiskModel:
    """Design 5.2: forward selection by 5-fold patient-grouped CV AUROC (C maximised in the same CV at
    every step), at most ``max_features``, stop when the gain is < ``min_gain``; a style (U7) feature
    needs a gain >= ``style_gain``. Final fit on all rows with the chosen C."""
    y = np.asarray(y).astype(int)
    folds = patient_folds(subject_ids, n_folds, seed)
    chosen: List[str] = []
    best_auc, best_C = 0.5, 1.0
    path: List[Dict[str, object]] = []
    while len(chosen) < max_features:
        cand = []
        for f in pool:
            if f in chosen:
                continue
            X = np.column_stack([np.asarray(signals[g], dtype=np.float64) for g in chosen + [f]])
            scores = {C: cv_auroc(X, y, folds, C) for C in c_grid}
            C_f = max(c_grid, key=lambda c: (scores[c], -c_grid.index(c)))
            cand.append((scores[C_f], f, C_f))
        if not cand:
            break
        cand.sort(key=lambda t: (-t[0], pool.index(t[1])))
        added = None
        for auc, f, C_f in cand:          # best eligible candidate (a style feature needs the larger gain)
            need = style_gain if f in style else min_gain
            if auc - best_auc >= need:
                added = (auc, f, C_f)
                break
            if f not in style:
                break                     # best non-style candidate fails the gain rule: stop
        if added is None:
            path.append({"step": len(chosen) + 1, "stopped": True, "best_candidate": cand[0][1],
                         "cv_auroc": cand[0][0], "gain": cand[0][0] - best_auc})
            break
        best_auc, f, best_C = added[0], added[1], added[2]
        chosen.append(f)
        path.append({"step": len(chosen), "added": f, "cv_auroc": best_auc, "C": best_C})
    if not chosen:
        raise RuntimeError("forward selection chose no feature")
    model = fit_fixed(signals, y, chosen, best_C)
    model.selection_path = path
    return model


# ------------------------------------------------------------------ thresholds (7, D8)
def band_thresholds(risk_cal, y, *, auto_factor: float = 0.5, abstain_coverage: float = 0.9) -> Dict[str, float]:
    """τ_A: largest coverage whose selective E1 rate <= auto_factor × overall rate (risk value of the last
    released report; -inf if none). τ_X: the risk value of the first withheld report at 90% coverage."""
    r = np.asarray(risk_cal, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(r)
    curve = M.selective_risk_curve(y, r)
    rs = np.sort(r, kind="mergesort")
    ok = np.flatnonzero(curve <= auto_factor * y.mean() + 1e-12)
    if len(ok):
        k = int(ok.max()) + 1
        # do not split a tied block: τ_A is the risk of the k-th report; all reports <= τ_A are released
        tau_a = float(rs[k - 1])
        if k < n and rs[k] == tau_a:
            lower = rs[rs < tau_a]
            tau_a = float(lower.max()) if len(lower) else -math.inf
    else:
        tau_a = -math.inf
    kx = int(round(abstain_coverage * n))
    tau_x = float(rs[kx]) if kx < n else math.inf
    return {"tau_A": tau_a, "tau_X": tau_x, "auto_factor": auto_factor, "abstain_coverage": abstain_coverage}


def apply_bands(risk_cal, th: Mapping[str, float]) -> np.ndarray:
    """0 = auto-draft (r <= τ_A), 2 = abstain (r >= τ_X), 1 = mandatory review."""
    r = np.asarray(risk_cal, dtype=np.float64)
    band = np.ones(len(r), dtype=np.int8)
    band[r <= th["tau_A"]] = 0
    band[r >= th["tau_X"]] = 2
    return band


def band_summary(band, y) -> Dict[str, Dict[str, float]]:
    band, y = np.asarray(band), np.asarray(y, dtype=np.float64)
    out = {}
    for code, name in ((0, "auto_draft"), (1, "review"), (2, "abstain")):
        m = band == code
        out[name] = {"n": int(m.sum()), "coverage": float(m.mean()), "e1_rate": float(y[m].mean()) if m.any() else math.nan}
    return out


# ------------------------------------------------------------------ label-level model (5.3)
LABEL_FEATURES = ("p_kens3", "margin", "u3a", "u3b", "vote_ent")


def label_rows(P14, thr14, gen_bin, k_bin, prompt_bin, vote_ent12) -> np.ndarray:
    """Long design matrix (N·12, 5 + 12): per study × risk label the numeric features + label one-hot."""
    P = np.asarray(P14)[:, RISK_IDX]
    N = P.shape[0]
    m = margins(P14, thr14)
    g = np.asarray(gen_bin)[:, RISK_IDX]
    u3a = (g != np.asarray(k_bin)[:, RISK_IDX]).astype(np.float64)
    u3b = (g != np.asarray(prompt_bin)[:, RISK_IDX]).astype(np.float64)
    num = np.stack([P, m, u3a, u3b, np.asarray(vote_ent12)], axis=2).reshape(N * 12, 5)
    onehot = np.tile(np.eye(12), (N, 1))
    return np.hstack([num, onehot])


def macro_label_auroc(err12: np.ndarray, score12: np.ndarray) -> Dict[str, object]:
    per = {RISK_LABELS[j]: M.auroc(err12[:, j], score12[:, j]) for j in range(12)}
    vals = [v for v in per.values() if not math.isnan(v)]
    return {"macro": float(np.mean(vals)) if vals else math.nan, "per_label": per, "n_defined": len(vals)}


# ------------------------------------------------------------------ false reassurance (design 10)
def language_flags(text: str, stop_reason: str) -> Dict[str, bool]:
    """Experiment 3 section 7.1 language rule (no stop, repeated 4-gram, temporal phrase, empty)."""
    from .exp3_review import language_flags as lf

    return lf(text, stop_reason)


FR_CATEGORIES = ("language", "prompt_copying", "visual_neglect", "image_misread")


def false_reassurance(err12: np.ndarray, gen14, prompt14, ref14, none14, tta14, lang) -> Dict[str, object]:
    """Frozen Exp 3 7.1 taxonomy (``exp3_review.classify_error``) on label-level errors, with the U6
    counterfactuals in place of the Exp 3 ones: NONE plays the role of the blank-image condition (B) and the
    TTA re-encode that of the swap (S) in the image-independence rule, i.e. visual neglect = the status is
    identical in the original, NONE and TTA reports; prompt copying = generated status equals a wrong prompt
    status. Aggregate counts only (primary category = first rule that fires)."""
    from collections import Counter

    from .exp3_review import classify_error

    g, pr, rf = (np.asarray(x)[:, RISK_IDX] for x in (gen14, prompt14, ref14))
    nb, tb = np.asarray(none14)[:, RISK_IDX], np.asarray(tta14)[:, RISK_IDX]
    prim, allc, conf = Counter(), Counter(), 0
    n = 0
    for i, j in zip(*np.nonzero(np.asarray(err12))):
        cats, c = classify_error(lang={"any": bool(lang[i])}, gen=int(g[i, j]), prompt=int(pr[i, j]), ref=int(rf[i, j]),
                                 gen_S=int(tb[i, j]), gen_B=int(nb[i, j]), gen_C0=int(g[i, j]))
        prim[cats[0]] += 1
        for cc in cats:
            allc[cc] += 1
        conf += int(c)
        n += 1
    return {"n_errors": n, "n_reports": int(np.asarray(err12).any(1).sum()),
            "primary": {k: int(prim.get(k, 0)) for k in FR_CATEGORIES},
            "primary_share": {k: (prim.get(k, 0) / n if n else None) for k in FR_CATEGORIES},
            "any": {k: int(allc.get(k, 0)) for k in FR_CATEGORIES}, "prompt_copy_confirmed_tta": int(conf)}
