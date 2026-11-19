"""Experiment 6 metrics: selective prediction, calibration, discrimination, bootstrap, MDD, ReXVal τ_b.

``experiments/experiment6/DESIGN_DRAFT.md`` sections 3.2, 6, 7, 8 and 9. Pure numpy / scipy; no data
access. Conventions: every score is oriented so that **higher = riskier**; a report is *released*
in increasing order of risk, so coverage c keeps the ``round(c·n)`` lowest-risk reports.

* Risk–coverage curve and AURC: ties in the score are resolved by their **expectation** over random
  tie-breaking (the loss inside a tied block is replaced by the block mean before the cumulative
  sum), so a constant score gives AURC = mean loss exactly and the ordering of tied studies (e.g.
  file order) cannot leak into the metric.
* E-AURC = AURC − AURC(oracle), oracle = sorted by the loss itself.
* ECE: 15 **equal-mass** bins (``np.array_split`` of the probability-sorted rows), |mean y − mean p|
  weighted by bin size. Note: Experiment 1's classifier ECE uses equal-width bins; Experiment 6
  fixes equal-mass (design 6).
* Calibration intercept (calibration-in-the-large, offset logistic) and slope (logistic of y on
  logit p), unpenalised Newton–Raphson.
* Monotonicity share: on the 10-point coverage grid 1.0, 0.9, …, 0.1, the share of the 9 adjacent
  steps (c → c − 0.1) whose selective risk does not increase.
* Cluster bootstrap: the protocol draws of :class:`xraybench.stats.PatientBootstrap` (B = 2000, seed
  20261015), realised by **index expansion** (each replicate = the studies of the drawn patients,
  with multiplicity), which is exact for rank-based metrics like AURC.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

ECE_BINS_E6 = 15
COVERAGE_POINTS = (0.9, 0.8, 0.7, 0.5)
MONO_GRID = tuple(round(1.0 - 0.1 * i, 1) for i in range(10))        # 1.0 .. 0.1
LOGIT_EPS = 1e-6


# ------------------------------------------------------------------ helpers
def _as1d(x, dtype=np.float64) -> np.ndarray:
    a = np.asarray(x, dtype=dtype).reshape(-1)
    return a


def logit(p) -> np.ndarray:
    p = np.clip(_as1d(p), LOGIT_EPS, 1 - LOGIT_EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(z) -> np.ndarray:
    z = _as1d(z)
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------ discrimination
def auroc(y, s) -> float:
    """Mann–Whitney AUROC with mid-ranks (ties count 1/2); NaN if one class is absent."""
    from scipy.stats import rankdata

    y = _as1d(y)
    s = _as1d(s)
    n1 = float((y == 1).sum())
    n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return math.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y, s) -> float:
    """Average precision (step-wise, ties grouped: precision evaluated at the end of each tied block)."""
    y = _as1d(y)
    s = _as1d(s)
    n1 = y.sum()
    if n1 == 0:
        return math.nan
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    last = np.r_[ss[1:] != ss[:-1], True]                # end of each tied block
    tp_b, k_b = tp[last], k[last]
    d_tp = np.diff(np.r_[0.0, tp_b])
    return float(np.sum(d_tp * (tp_b / k_b)) / n1)


# ------------------------------------------------------------------ selective prediction
def _tie_mean(loss: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Losses ordered by ascending score, each tied block replaced by its mean."""
    order = np.argsort(score, kind="mergesort")
    l, s = loss[order], score[order]
    if len(s) == 0:
        return l
    start = np.r_[True, s[1:] != s[:-1]]
    block = np.cumsum(start) - 1
    sums = np.bincount(block, weights=l)
    cnt = np.bincount(block)
    return (sums / cnt)[block]


def selective_risk_curve(loss, score) -> np.ndarray:
    """Expected selective risk after releasing the k lowest-risk reports, k = 1..n."""
    loss, score = _as1d(loss), _as1d(score)
    l = _tie_mean(loss, score)
    return np.cumsum(l) / np.arange(1, len(l) + 1)


def aurc(loss, score) -> float:
    c = selective_risk_curve(loss, score)
    return float(c.mean()) if len(c) else math.nan


def aurc_oracle(loss) -> float:
    loss = _as1d(loss)
    return aurc(loss, loss)


def e_aurc(loss, score) -> float:
    return aurc(loss, score) - aurc_oracle(loss)


def risk_at_coverage(loss, score, coverage: float) -> float:
    loss = _as1d(loss)
    n = len(loss)
    k = int(round(coverage * n))
    if k < 1:
        return math.nan
    return float(selective_risk_curve(loss, score)[k - 1])


def coverage_for_score(score, tau: float) -> float:
    return float((_as1d(score) <= tau).mean())


def monotonicity_share(loss, score, grid: Sequence[float] = MONO_GRID) -> float:
    curve = selective_risk_curve(loss, score)
    n = len(curve)
    r = [curve[max(int(round(c * n)), 1) - 1] for c in grid]
    steps = [r[i + 1] <= r[i] + 1e-12 for i in range(len(r) - 1)]
    return float(np.mean(steps))


def risk_coverage_table(loss, score, grid: Sequence[float] = tuple(round(0.05 * i, 2) for i in range(1, 21))
                        ) -> List[Dict[str, float]]:
    """Aggregate risk–coverage points (no row data)."""
    curve = selective_risk_curve(loss, score)
    n = len(curve)
    return [{"coverage": float(c), "selective_risk": float(curve[max(int(round(c * n)), 1) - 1])} for c in grid]


# ------------------------------------------------------------------ calibration
def ece_equal_mass(y, p, n_bins: int = ECE_BINS_E6) -> float:
    y, p = _as1d(y), _as1d(p)
    order = np.argsort(p, kind="mergesort")
    tot = 0.0
    for idx in np.array_split(order, n_bins):
        if len(idx):
            tot += len(idx) * abs(y[idx].mean() - p[idx].mean())
    return float(tot / len(y))


def reliability_bins(y, p, n_bins: int = ECE_BINS_E6) -> List[Dict[str, float]]:
    y, p = _as1d(y), _as1d(p)
    order = np.argsort(p, kind="mergesort")
    return [{"n": int(len(i)), "mean_p": float(p[i].mean()), "mean_y": float(y[i].mean())}
            for i in np.array_split(order, n_bins) if len(i)]


def brier(y, p) -> float:
    y, p = _as1d(y), _as1d(p)
    return float(np.mean((p - y) ** 2))


def _logistic_newton(X: np.ndarray, y: np.ndarray, offset: Optional[np.ndarray] = None, iters: int = 100,
                     ridge: float = 0.0) -> np.ndarray:
    beta = np.zeros(X.shape[1])
    off = np.zeros(len(y)) if offset is None else offset
    for _ in range(iters):
        eta = X @ beta + off
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1 - mu), 1e-12, None)
        g = X.T @ (y - mu) - ridge * beta
        H = (X * w[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def calibration_intercept_slope(y, p) -> Dict[str, float]:
    """Slope: logistic y ~ a + b·logit(p). Intercept: calibration-in-the-large (y ~ a + offset logit p)."""
    y, z = _as1d(y), logit(p)
    if y.min() == y.max():
        return {"intercept": math.nan, "slope": math.nan}
    a_b = _logistic_newton(np.c_[np.ones_like(z), z], y)
    a0 = _logistic_newton(np.ones((len(z), 1)), y, offset=z)
    return {"intercept": float(a0[0]), "slope": float(a_b[1])}


class Platt:
    """p = sigmoid(a + b·x) fitted by maximum likelihood (unpenalised) on (x, y)."""

    def __init__(self, a: float = 0.0, b: float = 1.0):
        self.a, self.b = float(a), float(b)

    @classmethod
    def fit(cls, x, y) -> "Platt":
        x, y = _as1d(x), _as1d(y)
        beta = _logistic_newton(np.c_[np.ones_like(x), x], y)
        return cls(beta[0], beta[1])

    def __call__(self, x) -> np.ndarray:
        return sigmoid(self.a + self.b * _as1d(x))

    def to_dict(self) -> Dict[str, float]:
        return {"method": "platt", "a": self.a, "b": self.b}


class Isotonic:
    """Isotonic (non-decreasing) map x -> p, PAV via scikit-learn, clipped outside the fitted range."""

    def __init__(self, x_knots, y_knots):
        self.x = _as1d(x_knots)
        self.y = _as1d(y_knots)

    @classmethod
    def fit(cls, x, y) -> "Isotonic":
        from sklearn.isotonic import IsotonicRegression

        ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(_as1d(x), _as1d(y))
        return cls(ir.X_thresholds_, ir.y_thresholds_)

    def __call__(self, x) -> np.ndarray:
        return np.interp(_as1d(x), self.x, self.y)

    def to_dict(self) -> Dict[str, object]:
        return {"method": "isotonic", "x": self.x.tolist(), "y": self.y.tolist()}


# ------------------------------------------------------------------ the report-level metric set
def report_metrics(y, risk, *, count=None, extra_loss: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, float]:
    """All design-6 point metrics of one calibrated risk score ``risk`` for binary outcome ``y``."""
    y, risk = _as1d(y), _as1d(risk)
    out = {"n": int(len(y)), "prevalence": float(y.mean()), "auroc": auroc(y, risk), "auprc": auprc(y, risk),
           "aurc": aurc(y, risk), "aurc_oracle": aurc_oracle(y), "aurc_random": float(y.mean()),
           "e_aurc": e_aurc(y, risk), "ece": ece_equal_mass(y, risk), "brier": brier(y, risk),
           "monotonicity_share": monotonicity_share(y, risk)}
    out.update(calibration_intercept_slope(y, risk))
    for c in COVERAGE_POINTS:
        out[f"risk_at_{int(round(c * 100))}"] = risk_at_coverage(y, risk, c)
    out["risk_at_100"] = float(y.mean())
    out["risk_drop_80"] = out["risk_at_100"] - out["risk_at_80"]
    if count is not None:
        out["aurc_count"] = aurc(count, risk)
        out["e_aurc_count"] = e_aurc(count, risk)
    for k, v in (extra_loss or {}).items():
        out[f"aurc_{k}"] = aurc(v, risk)
    return out


# ------------------------------------------------------------------ cluster bootstrap (index expansion)
class ClusterResampler:
    """Protocol draws (``PatientBootstrap``) turned into study-index replicates."""

    def __init__(self, subject_ids, n_boot: int = 2000, seed: int = 20261015):
        from .stats import PatientBootstrap

        self.boot = PatientBootstrap(np.asarray(subject_ids), n_boot=n_boot, seed=seed)
        order = np.argsort(self.boot.study_patient, kind="mergesort")
        counts = np.bincount(self.boot.study_patient, minlength=self.boot.n_patients)
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        self._rows = [order[starts[p]:starts[p] + counts[p]] for p in range(self.boot.n_patients)]

    @property
    def n_boot(self) -> int:
        return self.boot.n_boot

    def indices(self, b: int) -> np.ndarray:
        return np.concatenate([self._rows[p] for p in self.boot.draws[b]])

    def describe(self) -> Dict[str, object]:
        d = self.boot.describe()
        d["realisation"] = "index expansion (studies of each drawn patient, with multiplicity)"
        return d


def bootstrap_metrics(fn: Callable[[np.ndarray], Mapping[str, float]], res: ClusterResampler,
                      n_boot: Optional[int] = None) -> Dict[str, np.ndarray]:
    """{metric: (B,) replicates} of ``fn(idx)``; ``fn(np.arange(n))`` is the point estimate."""
    B = res.n_boot if n_boot is None else min(n_boot, res.n_boot)
    reps: Dict[str, np.ndarray] = {}
    for b in range(B):
        vals = fn(res.indices(b))
        for k, v in vals.items():
            if k not in reps:
                reps[k] = np.full(B, np.nan)
            reps[k][b] = v
    return reps


def summarise_reps(point: float, reps: np.ndarray) -> Dict[str, float]:
    from .stats import paired_p_value, summarise

    s = summarise(point, reps)
    s["p_value"] = paired_p_value(reps)
    return s


# ------------------------------------------------------------------ MDD (design 9.2)
def mdd_scaled(se_dev: float, n_eff_dev: float, n_eff_test: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """MDD on test from a development SE: SE_test = SE_dev · sqrt(n_eff_dev / n_eff_test)."""
    from .stats import mdd_from_sd

    return mdd_from_sd(se_dev * math.sqrt(n_eff_dev / n_eff_test), alpha, power)


def effective_n(y, subject_ids) -> Dict[str, float]:
    """N / deff for a binary study-level outcome (ICC of ``y`` within patients, protocol 6)."""
    from .stats import design_effect

    d = design_effect(np.asarray(y).reshape(-1, 1), subject_ids, label_names=("y",))
    lab = d["labels"]["y"]
    return {"n": d["n_studies"], "n_patients": d["n_patients"], "m_star": d["m_star"], "icc": lab["icc"],
            "deff": lab["deff"], "n_eff": lab["effective_n"]}


# ------------------------------------------------------------------ ReXVal (design 3.2)
def kendall_tau_b(x, y) -> float:
    from scipy.stats import kendalltau

    t = kendalltau(_as1d(x), _as1d(y), variant="b")
    return float(t.statistic if hasattr(t, "statistic") else t[0])
