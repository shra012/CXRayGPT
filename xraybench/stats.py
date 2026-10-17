"""Statistics for the frozen Experiment 1 protocol (section 6).

Patient-level cluster bootstrap
-------------------------------
- Patients = unique ``subject_id`` sorted ascending; ``P`` patients, ``N`` studies.
- Draws: ``rng = np.random.default_rng(seed)`` (seed 20261015),
  ``draws = rng.integers(0, P, size=(B, P))`` (B = 2000). Replicate r takes every study of
  each drawn patient; a study's weight is the number of times its patient was drawn. The
  draws depend only on (seed, B, set of patients), so two models scored on the identical
  study set share them (paired comparisons).
- CIs: two-sided 95% percentile intervals (``np.percentile``, linear interpolation) over
  the non-dropped replicates.
- Dropped replicates: a replicate in which a metric is undefined (NaN; e.g. a label with
  no positives or no negatives, see ``xraybench.metrics``) is dropped for that metric. The
  number dropped is reported and ``drop_flag`` is set when more than 1% are dropped.
- Paired comparison (B - A): Δ* per replicate from the same draws; two-sided p =
  min(1, (2 min(#{Δ* <= 0}, #{Δ* >= 0}) + 1) / (B' + 1)), B' = replicates where Δ* is
  defined (B' = B unless replicates were dropped).
- Seeds: the point estimate is the mean over seeds; in each replicate every seed is scored
  on the same resample and averaged (CI from these averages); between-seed SD and range are
  reported separately (``seed_spread``). Paired comparisons use seed-averaged differences.
  A replicate is dropped for the seed average if any seed's value is undefined.
- Multiplicity: ``holm`` (step-down Holm-Bonferroni) within a prespecified family.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterator, Mapping, Optional, Sequence

import numpy as np

from . import ALPHA, BOOTSTRAP_SEED, CI_LEVEL, DROP_FLAG_FRACTION, N_BOOTSTRAP, POWER, PRIMARY_LABELS, LABELS

MetricFn = Callable[[Optional[np.ndarray]], Dict[str, np.ndarray]]


# ------------------------------------------------------------- bootstrap draws
class PatientBootstrap:
    """Cluster-bootstrap weight generator over patients (protocol 6)."""

    def __init__(self, subject_ids, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED):
        subject_ids = np.asarray(subject_ids)
        if subject_ids.ndim != 1 or len(subject_ids) == 0:
            raise ValueError("subject_ids must be a non-empty 1-D array (one per study)")
        self.patients, self.study_patient = np.unique(subject_ids, return_inverse=True)
        self.n_patients = len(self.patients)
        self.n_studies = len(subject_ids)
        self.n_boot = int(n_boot)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.draws = rng.integers(0, self.n_patients, size=(self.n_boot, self.n_patients))

    def patient_counts(self, rows: Sequence[int]) -> np.ndarray:
        rows = np.asarray(rows)
        b, P = len(rows), self.n_patients
        flat = (np.arange(b)[:, None] * P + self.draws[rows]).ravel()
        return np.bincount(flat, minlength=b * P).reshape(b, P).astype(np.float64)

    def weights(self, rows: Sequence[int]) -> np.ndarray:
        """Study weights (len(rows), N) for the given replicate indices."""
        return np.take(self.patient_counts(rows), self.study_patient, axis=1)

    def chunks(self, chunk_size: Optional[int] = None) -> Iterator[np.ndarray]:
        """Replicate index chunks sized to keep a (chunk, N) float64 matrix near 32 MB."""
        if chunk_size is None:
            chunk_size = max(16, min(self.n_boot, int(4e6 // max(self.n_studies, 1))))
        for lo in range(0, self.n_boot, chunk_size):
            yield np.arange(lo, min(lo + chunk_size, self.n_boot))

    def describe(self) -> Dict[str, object]:
        return {"method": "patient-level cluster bootstrap", "n_boot": self.n_boot, "seed": self.seed,
                "n_patients": self.n_patients, "n_studies": self.n_studies,
                "draws": "np.random.default_rng(seed).integers(0, n_patients, size=(n_boot, n_patients)); "
                         "patients = sorted unique subject_id", "ci": "percentile, two-sided 95%"}


# ------------------------------------------------------------------- summaries
def percentile_ci(values: np.ndarray, level: float = CI_LEVEL):
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(v, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def paired_p_value(delta_reps: np.ndarray) -> float:
    """Protocol 6: p = min(1, (2 min(#{Δ*<=0}, #{Δ*>=0}) + 1) / (B + 1)), NaNs excluded."""
    d = np.asarray(delta_reps, dtype=np.float64)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    k = min(int((d <= 0).sum()), int((d >= 0).sum()))
    return float(min(1.0, (2 * k + 1) / (len(d) + 1)))


def summarise(point: float, reps: np.ndarray, level: float = CI_LEVEL,
              keep_replicates: bool = False) -> Dict[str, object]:
    reps = np.asarray(reps, dtype=np.float64)
    n_drop = int(np.isnan(reps).sum())
    lo, hi = percentile_ci(reps, level)
    valid = reps[~np.isnan(reps)]
    out = {"point": float(point), "ci_low": lo, "ci_high": hi,
           "se_boot": float(valid.std(ddof=1)) if len(valid) > 1 else float("nan"),
           "n_boot": int(len(reps)), "n_dropped": n_drop,
           "drop_fraction": n_drop / len(reps) if len(reps) else float("nan"),
           "drop_flag": bool(len(reps) and n_drop / len(reps) > DROP_FLAG_FRACTION)}
    if keep_replicates:
        out["replicates"] = reps
    return out


def _point(fn: MetricFn, n: int) -> Dict[str, float]:
    return {k: float(np.asarray(v).reshape(-1)[0]) for k, v in fn(np.ones((1, n))).items()}


def bootstrap_replicates(fns: Mapping[str, MetricFn], boot: PatientBootstrap,
                         chunk_size: Optional[int] = None) -> Dict[str, Dict[str, np.ndarray]]:
    """Replicates of several metric functions on the *same* draws: {fn_name: {metric: (B,)}}."""
    reps: Dict[str, Dict[str, np.ndarray]] = {name: {} for name in fns}
    for rows in boot.chunks(chunk_size):
        W = boot.weights(rows)
        for name, fn in fns.items():
            for k, v in fn(W).items():
                if k not in reps[name]:
                    reps[name][k] = np.full(boot.n_boot, np.nan)
                reps[name][k][rows] = v
    return reps


def bootstrap(fn: MetricFn, boot: PatientBootstrap, chunk_size: Optional[int] = None,
              keep_replicates: bool = False, level: float = CI_LEVEL) -> Dict[str, Dict[str, object]]:
    """Point estimate + cluster-bootstrap CI for every metric returned by ``fn``."""
    point = _point(fn, boot.n_studies)
    reps = bootstrap_replicates({"m": fn}, boot, chunk_size)["m"]
    return {k: summarise(point[k], reps[k], level, keep_replicates) for k in point}


def paired_bootstrap(fn_a: MetricFn, fn_b: MetricFn, boot: PatientBootstrap,
                     chunk_size: Optional[int] = None, keep_replicates: bool = False,
                     level: float = CI_LEVEL) -> Dict[str, Dict[str, object]]:
    """Paired comparison Δ = B - A on identical studies and identical draws (protocol 6).

    Returns {metric: {"a": summary, "b": summary, "delta": summary + p_value}}."""
    pa, pb = _point(fn_a, boot.n_studies), _point(fn_b, boot.n_studies)
    reps = bootstrap_replicates({"a": fn_a, "b": fn_b}, boot, chunk_size)
    out = {}
    for k in pa:
        if k not in pb:
            continue
        ra, rb = reps["a"][k], reps["b"][k]
        d = rb - ra
        delta = summarise(pb[k] - pa[k], d, level, keep_replicates)
        delta["p_value"] = paired_p_value(d)
        out[k] = {"a": summarise(pa[k], ra, level, keep_replicates),
                  "b": summarise(pb[k], rb, level, keep_replicates), "delta": delta}
    return out


# ------------------------------------------------------------------------ seeds
def seed_average_fn(fns: Sequence[MetricFn]) -> MetricFn:
    """Seed-averaged metric function: per replicate, mean over seeds of each metric
    (NaN if any seed is undefined). Keys = intersection over seeds."""
    fns = list(fns)
    if not fns:
        raise ValueError("need at least one seed")
    if len(fns) == 1:
        return fns[0]

    def fn(W=None):
        outs = [f(W) for f in fns]
        keys = [k for k in outs[0] if all(k in o for o in outs[1:])]
        return {k: np.mean(np.stack([o[k] for o in outs]), axis=0) for k in keys}

    return fn


def seed_spread(points_per_seed: Mapping[object, Mapping[str, float]]) -> Dict[str, Dict[str, float]]:
    """Between-seed mean, SD (ddof=1), min, max, range of point estimates."""
    seeds = list(points_per_seed)
    keys = [k for k in points_per_seed[seeds[0]] if all(k in points_per_seed[s] for s in seeds)]
    out = {}
    for k in keys:
        v = np.array([points_per_seed[s][k] for s in seeds], dtype=np.float64)
        out[k] = {"n_seeds": len(v), "mean": float(np.mean(v)),
                  "sd": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
                  "min": float(np.min(v)), "max": float(np.max(v)), "range": float(np.ptp(v)),
                  "per_seed": {str(s): float(x) for s, x in zip(seeds, v)}}
    return out


# ----------------------------------------------------------------- multiplicity
def holm(p_values, alpha: float = ALPHA):
    """Holm step-down adjusted p-values. Accepts a dict {name: p} or a sequence.

    adj_(i) = max_{j<=i} min(1, (m - j + 1) p_(j)) on ascending p; reject iff adj <= alpha.
    NaN p-values are left out of m and returned as NaN / not rejected."""
    is_map = isinstance(p_values, Mapping)
    names = list(p_values.keys()) if is_map else list(range(len(p_values)))
    p = np.array([p_values[n] for n in names] if is_map else list(p_values), dtype=np.float64)
    adj = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    m = len(ok)
    if m:
        order = ok[np.argsort(p[ok], kind="mergesort")]
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * p[i]))
            adj[i] = running
    reject = (adj <= alpha) & ~np.isnan(adj)
    if is_map:
        return {n: {"p": float(p[i]), "p_holm": float(adj[i]), "reject": bool(reject[i])}
                for i, n in enumerate(names)}
    return adj, reject


# --------------------------------------------------------- clustering summaries
def icc_pairwise(y, patient_idx) -> float:
    """Pooled within-patient pairwise correlation of a binary label (as in
    scripts/power_analysis_experiment1.py): deff = 1 + (m*-1) ICC equals the cluster-robust
    / binomial variance ratio of the prevalence."""
    y = np.asarray(y, dtype=np.float64)
    m = np.bincount(patient_idx).astype(np.float64)
    s = np.bincount(patient_idx, weights=y)
    p = y.mean()
    pairs = (m * (m - 1)).sum()
    if pairs == 0 or p in (0.0, 1.0):
        return float("nan")
    return float(((s * (s - 1)).sum() / pairs - p ** 2) / (p * (1 - p)))


def design_effect(Y, subject_ids, label_names: Sequence[str] = LABELS) -> Dict[str, object]:
    """Per-label design effect and effective N = N / deff (protocol 6, 'effective N')."""
    Y = np.asarray(Y)
    if Y.ndim == 1:
        Y = Y[:, None]
    _, pidx = np.unique(np.asarray(subject_ids), return_inverse=True)
    m = np.bincount(pidx).astype(np.float64)
    m_star = float((m ** 2).sum() / m.sum())
    out = {"n_studies": int(len(pidx)), "n_patients": int(len(m)), "studies_per_patient_mean": float(m.mean()),
           "studies_per_patient_max": int(m.max()), "m_star": m_star, "labels": {}}
    for j, name in enumerate(label_names):
        icc = icc_pairwise(Y[:, j], pidx)
        deff = 1.0 + (m_star - 1.0) * max(icc, 0.0) if not math.isnan(icc) else float("nan")
        n1 = int(Y[:, j].sum())
        out["labels"][name] = {"icc": icc, "deff": deff, "effective_n": len(pidx) / deff if deff == deff else float("nan"),
                               "effective_positives": n1 / deff if deff == deff else float("nan")}
    return out


# --------------------------------------------------------------------------- MDD
def _z(q: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(q))


def mdd_from_sd(sd_delta: float, alpha: float = ALPHA, power: float = POWER) -> float:
    """Minimum detectable difference, two-sided: (z_{1-α/2} + z_power) · SD(Δ̂)."""
    return (_z(1 - alpha / 2) + _z(power)) * float(sd_delta)


def hanley_mcneil_var(auc: float, n1: float, n0: float) -> float:
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    return float((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0))


def _spearman_within_class(y, sa, sb) -> float:
    from scipy.stats import spearmanr

    rs = []
    for c in (0, 1):
        m = y == c
        if m.sum() > 2:
            rs.append(float(spearmanr(sa[m], sb[m]).statistic))
    return float(np.mean(rs)) if rs else float("nan")


def mdd_paired_macro_auroc(Y_val, S_a_val, S_b_val, subject_val, label_names: Sequence[str] = LABELS,
                           primary_labels: Sequence[str] = PRIMARY_LABELS, n_boot: int = N_BOOTSTRAP,
                           seed: int = BOOTSTRAP_SEED, alpha: float = ALPHA, power: float = POWER,
                           target_Y=None, target_subject=None) -> Dict[str, object]:
    """MDD of the paired 9-label macro-AUROC (protocol 6, closed TBD-7).

    Inputs are VAL predictions of two models (A, B) on identical val studies; ``S_a_val`` /
    ``S_b_val`` are (N, 14) arrays or lists of them (one per seed; metrics are then
    seed-averaged per replicate, as in protocol 6). Steps:

    1. Paired patient-level cluster bootstrap on val (same draws for A and B) of the
       per-label AUROCs and the macro-AUROC over ``primary_labels``.
    2. Inter-model correlation: ``r_macro`` = correlation of the A and B macro-AUROC
       replicates; per label ``r_auroc`` (same, per label) and ``r_scores`` (Hanley-McNeil
       style: mean within-class Spearman correlation of the two models' scores).
    3. ``mdd_val`` = (z_{1-α/2} + z_power) · SD(Δ*_macro) on val.
    4. Optional projection to a target split's label structure (labels and patient ids
       only; no target predictions are read): per label k the val bootstrap SD of Δ_k is
       scaled by sqrt(V_HM(θ_k; target counts) / V_HM(θ_k; val counts)) (Hanley-McNeil
       variance, θ_k = mean val AUROC of A and B), keeping the val correlation matrix of the
       Δ_k; SD(Δ_macro) = sqrt(1ᵀ Σ 1) / K. Two variants: 'iid' (raw counts) and 'deff'
       (counts divided by each split's label design effect, carrying the extra patient
       clustering of the target split). The larger is reported as ``mdd_target_conservative``.
    5. For comparison with POWER_ANALYSIS.md, the per-label analytic paired MDD
       (z+z)·sqrt(2 SE²(1-r)) with the observed ``r_auroc`` on the target counts.
    """
    from .metrics import classification_metric_fn

    Y_val = np.asarray(Y_val)
    names = list(label_names)
    prim = [n for n in primary_labels if n in names]
    pidx = [names.index(n) for n in prim]
    Yp = Y_val[:, pidx]

    def seeds_of(S_):
        lst = list(S_) if isinstance(S_, (list, tuple)) else [S_]
        return [np.asarray(x, dtype=np.float64) for x in lst]

    seeds_a, seeds_b = seeds_of(S_a_val), seeds_of(S_b_val)

    def model_fn(seeds):
        return seed_average_fn([classification_metric_fn(Yp, x[:, pidx], label_names=prim, primary_labels=prim,
                                                         with_calibration_metrics=False) for x in seeds])

    fa, fb = model_fn(seeds_a), model_fn(seeds_b)
    S_a_val, S_b_val = np.mean(seeds_a, axis=0), np.mean(seeds_b, axis=0)   # for r_scores only
    boot = PatientBootstrap(subject_val, n_boot=n_boot, seed=seed)
    reps = bootstrap_replicates({"a": fa, "b": fb}, boot)
    macro_key = f"macro_auroc_{len(prim)}"
    pa, pb = _point(fa, boot.n_studies), _point(fb, boot.n_studies)
    ra, rb = reps["a"][macro_key], reps["b"][macro_key]
    ok = ~(np.isnan(ra) | np.isnan(rb))
    d = (rb - ra)[ok]
    zsum = _z(1 - alpha / 2) + _z(power)
    out: Dict[str, object] = {
        "endpoint": macro_key, "labels": prim, "alpha": alpha, "power": power, "z_sum": zsum,
        "n_seeds": [len(seeds_a), len(seeds_b)],
        "bootstrap": boot.describe(),
        "val": {
            "auroc_a": pa[macro_key], "auroc_b": pb[macro_key], "delta_b_minus_a": pb[macro_key] - pa[macro_key],
            "sd_a": float(np.std(ra[ok], ddof=1)), "sd_b": float(np.std(rb[ok], ddof=1)),
            "sd_delta": float(np.std(d, ddof=1)), "r_macro": float(np.corrcoef(ra[ok], rb[ok])[0, 1]),
            "n_dropped": int((~ok).sum()),
        },
    }
    out["val"]["mdd"] = zsum * out["val"]["sd_delta"]
    # per-label quantities
    D = np.stack([reps["b"][f"auroc/{n}"] - reps["a"][f"auroc/{n}"] for n in prim], axis=1)
    okl = ~np.isnan(D).any(axis=1)
    D = D[okl]
    cov_val = np.cov(D, rowvar=False)
    sd_val = np.sqrt(np.diag(cov_val))
    denom = np.outer(sd_val, sd_val)
    corr_val = np.where(denom > 0, cov_val / np.where(denom > 0, denom, 1.0), 0.0)
    np.fill_diagonal(corr_val, 1.0)
    per_label = {}
    for j, n in enumerate(prim):
        a_r, b_r = reps["a"][f"auroc/{n}"], reps["b"][f"auroc/{n}"]
        okj = ~(np.isnan(a_r) | np.isnan(b_r))
        per_label[n] = {
            "auroc_a": pa[f"auroc/{n}"], "auroc_b": pb[f"auroc/{n}"],
            "sd_delta_val": float(sd_val[j]), "mdd_val": zsum * float(sd_val[j]),
            "r_auroc": float(np.corrcoef(a_r[okj], b_r[okj])[0, 1]),
            "r_scores": _spearman_within_class(Yp[:, j], S_a_val[:, pidx[j]], S_b_val[:, pidx[j]]),
            "val_n_pos": int(Yp[:, j].sum()), "val_n_neg": int(len(Yp) - Yp[:, j].sum()),
        }
    out["per_label"] = per_label
    out["val"]["label_delta_correlation_mean_offdiag"] = float(
        (corr_val.sum() - len(prim)) / max(len(prim) * (len(prim) - 1), 1))
    if target_Y is not None:
        tY = np.asarray(target_Y)[:, pidx]
        de_v = design_effect(Yp, subject_val, prim)["labels"]
        de_t_all = design_effect(tY, target_subject, prim)
        de_t = de_t_all["labels"]
        res = {}
        for variant in ("iid", "deff"):
            scale = np.empty(len(prim))
            for j, n in enumerate(prim):
                theta = 0.5 * (per_label[n]["auroc_a"] + per_label[n]["auroc_b"])
                n1v, n0v = per_label[n]["val_n_pos"], per_label[n]["val_n_neg"]
                n1t, n0t = float(tY[:, j].sum()), float(len(tY) - tY[:, j].sum())
                if variant == "deff":
                    n1v, n0v = n1v / de_v[n]["deff"], n0v / de_v[n]["deff"]
                    n1t, n0t = n1t / de_t[n]["deff"], n0t / de_t[n]["deff"]
                scale[j] = math.sqrt(hanley_mcneil_var(theta, max(n1t, 1.0), max(n0t, 1.0))
                                     / hanley_mcneil_var(theta, max(n1v, 1.0), max(n0v, 1.0)))
            sd_t = sd_val * scale
            cov_t = corr_val * np.outer(sd_t, sd_t)
            sd_macro = float(math.sqrt(cov_t.sum()) / len(prim))
            res[variant] = {"sd_delta_macro": sd_macro, "mdd": zsum * sd_macro,
                            "per_label_variance_scale": dict(zip(prim, (scale ** 2).tolist())),
                            "per_label_mdd": dict(zip(prim, (zsum * sd_t).tolist()))}
        analytic = {}
        for j, n in enumerate(prim):
            theta = 0.5 * (per_label[n]["auroc_a"] + per_label[n]["auroc_b"])
            n1t, n0t = float(tY[:, j].sum()), float(len(tY) - tY[:, j].sum())
            r = per_label[n]["r_auroc"]
            se_iid = math.sqrt(hanley_mcneil_var(theta, n1t, n0t))
            dt = de_t[n]["deff"]
            se_cl = math.sqrt(hanley_mcneil_var(theta, max(n1t / dt, 1.0), max(n0t / dt, 1.0)))
            analytic[n] = {"r": r, "mdd_iid": zsum * math.sqrt(2 * se_iid ** 2 * (1 - r)),
                           "mdd_clustered": zsum * math.sqrt(2 * se_cl ** 2 * (1 - r))}
        out["target"] = {"n_studies": int(len(tY)), "n_patients": de_t_all["n_patients"],
                         "m_star": de_t_all["m_star"], "projection": res,
                         "mdd_target_conservative": max(res["iid"]["mdd"], res["deff"]["mdd"]),
                         "analytic_per_label_hanley_mcneil": analytic,
                         "note": "target labels and patient ids only; no target-split predictions used"}
    return out


def icc_continuous(x, patient_idx) -> float:
    """Pooled within-patient pairwise correlation of a continuous per-study value (the
    continuous analogue of ``icc_pairwise``): sum over same-patient ordered pairs i != j of
    (x_i - x̄)(x_j - x̄), divided by the number of such pairs and by var(x)."""
    x = np.asarray(x, dtype=np.float64)
    patient_idx = np.asarray(patient_idx)
    xc = x - x.mean()
    var = float((xc ** 2).mean())
    m = np.bincount(patient_idx).astype(np.float64)
    pairs = float((m * (m - 1)).sum())
    if pairs == 0 or var == 0:
        return float("nan")
    s = np.bincount(patient_idx, weights=xc)
    s2 = np.bincount(patient_idx, weights=xc ** 2)
    return float(((s ** 2 - s2).sum() / pairs) / var)


def _m_star(subject_ids) -> float:
    _, pidx = np.unique(np.asarray(subject_ids), return_inverse=True)
    m = np.bincount(pidx).astype(np.float64)
    return float((m ** 2).sum() / m.sum())


def mdd_paired_report(fn_a: MetricFn, fn_b: MetricFn, subject_val, key: str, *, delta_influence=None,
                      label_icc: Optional[float] = None, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED,
                      alpha: float = ALPHA, power: float = POWER, target_subject=None) -> Dict[str, object]:
    """MDD of a paired report endpoint (DESIGN.md section 6.2; e.g. CheXbert micro-F1-14).

    1. Paired patient-level cluster bootstrap on val (same draws for A and B) of the
       seed-averaged metric ``key``: SD of each model, correlation r of the replicates and
       SD(Δ*) = SE_val(Δ).
    2. Optional projection to a target split (patient ids only; no target predictions):
       SE_target = SE_val · sqrt(n_eff,val / n_eff,target), n_eff = N / deff,
       deff = 1 + (m* - 1) · max(ICC, 0) with the split's own m* and the val ICC. Variants:
       'delta_influence' (ICC of the per-study linearised Δ contributions,
       ``report_metrics.micro_f1_influence``) and 'label' (``label_icc``, e.g. the mean
       per-label ICC of the reference labels). ``mdd_target_conservative`` is the larger.
    MDD = (z_{1-α/2} + z_power) · SE; at α = 0.025 (co-primaries, A11) z-sum = 3.08."""
    boot = PatientBootstrap(subject_val, n_boot=n_boot, seed=seed)
    reps = bootstrap_replicates({"a": fn_a, "b": fn_b}, boot)
    pa, pb = _point(fn_a, boot.n_studies), _point(fn_b, boot.n_studies)
    ra, rb = reps["a"][key], reps["b"][key]
    ok = ~(np.isnan(ra) | np.isnan(rb))
    d = (rb - ra)[ok]
    zsum = _z(1 - alpha / 2) + _z(power)
    sd_delta = float(np.std(d, ddof=1))
    out: Dict[str, object] = {
        "endpoint": key, "alpha": alpha, "power": power, "z_sum": zsum, "bootstrap": boot.describe(),
        "val": {"point_a": pa[key], "point_b": pb[key], "delta_b_minus_a": pb[key] - pa[key],
                "sd_a": float(np.std(ra[ok], ddof=1)), "sd_b": float(np.std(rb[ok], ddof=1)),
                "sd_delta": sd_delta, "r": float(np.corrcoef(ra[ok], rb[ok])[0, 1]),
                "n_dropped": int((~ok).sum()), "mdd": zsum * sd_delta,
                "n_studies": boot.n_studies, "n_patients": boot.n_patients, "m_star": _m_star(subject_val)},
    }
    _, pidx_val = np.unique(np.asarray(subject_val), return_inverse=True)
    iccs: Dict[str, float] = {}
    if delta_influence is not None:
        iccs["delta_influence"] = icc_continuous(delta_influence, pidx_val)
    if label_icc is not None:
        iccs["label"] = float(label_icc)
    out["val"]["icc"] = iccs
    if target_subject is not None:
        n_t, ms_t = int(len(target_subject)), _m_star(target_subject)
        n_v, ms_v = boot.n_studies, out["val"]["m_star"]
        proj = {}
        for name, icc in iccs.items():
            icc0 = max(icc, 0.0) if icc == icc else 0.0
            deff_v, deff_t = 1 + (ms_v - 1) * icc0, 1 + (ms_t - 1) * icc0
            ne_v, ne_t = n_v / deff_v, n_t / deff_t
            se_t = sd_delta * math.sqrt(ne_v / ne_t)
            proj[name] = {"icc": icc, "deff_val": deff_v, "deff_target": deff_t, "n_eff_val": ne_v,
                          "n_eff_target": ne_t, "se_delta_target": se_t, "mdd": zsum * se_t}
        out["target"] = {"n_studies": n_t, "n_patients": int(len(np.unique(target_subject))), "m_star": ms_t,
                         "projection": proj,
                         "mdd_target_conservative": max(p["mdd"] for p in proj.values()) if proj else float("nan"),
                         "note": "target patient ids only; no target-split predictions or labels used"}
    return out
