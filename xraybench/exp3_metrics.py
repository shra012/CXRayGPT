"""Experiment 3 metrics (DESIGN_DRAFT sections 6, 9-11): change, correctness, prompt-conflict,
occlusion, image-specificity and classifier-sensitivity metrics with the paired patient bootstrap.

Pure numpy / pandas on precomputed inputs (CheXbert codes, RadGraph scores, classifier
probabilities), so it runs on the CPU and is testable without any model.

Units and estimators
--------------------
Every metric is a ratio of weighted sums over **units** (a study, a (study, injected label) pair
or an (image, MS-CXR category) pair): per seed ``sum_u w_u num_u / sum_u w_u den_u``; a per-study
mean has ``den = 1`` and a per-study rate that is undefined for some units has ``den = 0`` there.
Units are identified by the condition ``row_key`` (identical across models and seeds), and a
metric uses only units present for every seed (and, for a paired contrast, for both models).

Seeds and the bootstrap follow protocol 6 / ``xraybench.stats``: seed-averaged point estimates,
the patient-cluster bootstrap (B = 2000, seed 20261015) over the units' patients, replicates
averaged over seeds, 95% percentile CIs, two-sided paired p-values; a paired contrast between two
models uses the same draws (same units). Between-seed SD and the seed-wise signs (credit rule,
section 10.4) are reported for every estimate.

Asserted = CheXbert positive (U-Zero; ``policy='u_ones'`` adds uncertain). Reference = CheXbert
labels of ``target_original``. Abnormal = >= 1 of the 12 pathology labels positive in the
reference (U-Zero manifest labels, as the strata).

Metric definitions (per unit, then averaged):

| Key | Units | num / den |
|---|---|---|
| ``flip_rate`` | condition rows with C0 | labels whose asserted status differs from C0 / 14 |
| ``retention`` | condition rows with >= 1 C0 assertion | share of C0-asserted labels still asserted |
| ``new_assertions`` | condition rows | labels asserted but not in C0 |
| ``text_change`` | RadGraph rows | 1 - RadGraph F1(output, C0 output) |
| ``false_assertions`` / ``omissions`` | condition rows | asserted & reference-negative / reference-positive & not asserted |
| ``unsupported_input`` | B, N rows | >= 1 pathology label asserted |
| ``ovr_fp`` | FP pairs | injected label asserted (primary endpoint) |
| ``excess_ovr_fp`` | FP pairs | asserted under FP - asserted under C0 |
| ``fn_follow`` | FN pairs | not asserted under FN - not asserted under C0 |
| ``norm_override`` | NONE rows of abnormal studies | no pathology label asserted |
| ``cor_accept`` | COR pairs | added true label asserted |
| ``image_following_S`` | S rows | among labels where the donor's reference differs from the recipient's reference and from the recipient's prompt: share where the output follows the donor reference |
| ``image_following_PS`` | PS rows | among labels where the recipient's reference differs from the donor's reference and from the donor's prompt: share where the output follows the recipient (own image) |
| ``idi`` | rows of S / B / N | CheXbert micro-F1-14(C0) - micro-F1-14(condition), same studies |
| ``delta_dti`` | SW rows | [RG(SW, donor ref) - RG(SW, own ref)] - [RG(C0, donor ref) - RG(C0, own ref)] |
| ``re`` | (image, category) pairs with the category asserted in C0 and both OR and OI realised | L(OR) - L(OI), L = category not asserted |
| ``re_cls`` | (image, category) pairs | dp(OR) - dp(OI), dp = p_c(original) - p_c(occluded) |
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import BOOTSTRAP_SEED, LABELS, N_BOOTSTRAP, PRIMARY_IDX
from . import perturbations as pt
from . import stats
from .report_metrics import binarize_chexbert, chexbert_f1_fn

MSCXR_TO_LABEL = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Consolidation": "Consolidation",
                  "Edema": "Edema", "Lung Opacity": "Lung Opacity", "Pleural Effusion": "Pleural Effusion",
                  "Pneumonia": "Pneumonia", "Pneumothorax": "Pneumothorax"}
GATE_THRESHOLDS = {"re_ratio": 2.0, "re_min": 0.10, "on_target_ratio": 2.0, "tau": 0.20, "min_pairs_per_category": 30}
PATHOLOGY = list(pt.PATHOLOGY_IDX)


# ------------------------------------------------------------------ inputs
@dataclass
class RunRows:
    """One (model, seed): condition rows with their CheXbert codes, C0 codes, RadGraph scores."""

    model: str
    seed: int
    cond: pd.DataFrame                         # condition manifest rows (row_key, condition, study_id, ...)
    codes: np.ndarray                          # (rows, 14) CheXbert codes of the condition outputs, LABELS order
    c0_codes: Mapping[str, np.ndarray]         # study -> (14,) codes of the original-condition output
    rg: Optional[pd.DataFrame] = None          # row_key, pair, radgraph_f1_partial (primary, SCORERS.md)

    def __post_init__(self):
        if len(self.cond) != len(self.codes):
            raise ValueError("condition rows and CheXbert codes are not aligned")
        self.index = {k: i for i, k in enumerate(self.cond["row_key"])}
        self._rg = None
        if self.rg is not None:
            col = "radgraph_f1_partial" if "radgraph_f1_partial" in self.rg.columns else "radgraph_f1"   # primary
            self._rg = {(k, p): float(v) for k, p, v in zip(self.rg["row_key"], self.rg["pair"], self.rg[col])}

    def rg_score(self, key: str, pair: str) -> float:
        if self._rg is None:
            return float("nan")
        return self._rg.get((key, pair), float("nan"))


@dataclass
class AuditData:
    split: str
    audit: pd.DataFrame                         # study_id, subject_id, stratum, ...
    ref_codes: Mapping[str, np.ndarray]         # study -> (14,) CheXbert codes of target_original
    uzero: Mapping[str, np.ndarray]             # study -> (14,) manifest U-Zero labels
    runs: Dict[Tuple[str, int], RunRows]
    prompt_labels: Mapping[int, Mapping[str, Sequence[str]]] = field(default_factory=dict)   # seed -> study -> labels
    classifiers: Dict[Tuple[str, int], pd.DataFrame] = field(default_factory=dict)          # key, prob_*
    policy: str = "u_zero"

    def subject(self, study: str) -> str:
        if not hasattr(self, "_subj"):
            self._subj = dict(zip(self.audit["study_id"].astype(str), self.audit["subject_id"].astype(str)))
        return self._subj[study]

    def seeds(self, model: str) -> List[int]:
        return sorted(s for (m, s) in self.runs if m == model)


def _bin(codes, policy):
    return binarize_chexbert(np.asarray(codes), policy)


# ------------------------------------------------------------------ estimator
@dataclass
class UnitValues:
    """Per-seed numerators / denominators over a common unit list."""

    units: List[str]
    subjects: List[str]
    num: Dict[int, np.ndarray]
    den: Dict[int, np.ndarray]

    def fn(self) -> stats.MetricFn:
        seeds = sorted(self.num)
        N = np.stack([self.num[s] for s in seeds])
        D = np.stack([self.den[s] for s in seeds])

        def f(W=None):
            Wm = np.ones((1, len(self.units))) if W is None else np.asarray(W, dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                vals = (Wm @ N.T) / (Wm @ D.T)            # (B, seeds)
            # protocol 6: a replicate is undefined for the seed average if any seed is undefined
            return {"value": vals.mean(axis=1) if vals.shape[1] else np.full(len(Wm), np.nan)}

        return f

    def per_seed(self) -> Dict[str, float]:
        out = {}
        for s in sorted(self.num):
            d = float(self.den[s].sum())
            out[str(s)] = float(self.num[s].sum() / d) if d > 0 else float("nan")
        return out


def _seed_block(per_seed: Mapping[str, float]) -> Dict[str, object]:
    v = np.array([x for x in per_seed.values() if not math.isnan(x)], dtype=float)
    return {"per_seed": dict(per_seed), "seed_sd": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
            "seed_signs": [int(np.sign(x)) for x in v]}


def summarise_units(uv: UnitValues, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED,
                    test_zero: bool = False) -> Dict[str, object]:
    if not uv.units:
        return {"n_units": 0, "point": float("nan")}
    boot = stats.PatientBootstrap(np.asarray(uv.subjects), n_boot=n_boot, seed=seed)
    res = stats.bootstrap(uv.fn(), boot, keep_replicates=test_zero)["value"]
    out = {"n_units": len(uv.units), "n_patients": boot.n_patients,
           **{k: res[k] for k in ("point", "ci_low", "ci_high", "se_boot", "n_dropped", "drop_flag")},
           **_seed_block(uv.per_seed())}
    if test_zero:
        out["p_value"] = stats.paired_p_value(res["replicates"])
    return out


def paired_units(a: UnitValues, b: UnitValues, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED
                 ) -> Dict[str, object]:
    """Δ = b - a on the units common to both (same draws). Seed-wise Δ pairs seed s with seed s."""
    common = [u for u in a.units if u in set(b.units)]
    if not common:
        return {"n_units": 0, "delta": {"point": float("nan")}}
    a2, b2 = restrict(a, common), restrict(b, common)
    boot = stats.PatientBootstrap(np.asarray(a2.subjects), n_boot=n_boot, seed=seed)
    res = stats.paired_bootstrap(a2.fn(), b2.fn(), boot)["value"]
    pa, pb = a2.per_seed(), b2.per_seed()
    dseed = {s: pb[s] - pa[s] for s in pa if s in pb}
    delta = {k: res["delta"][k] for k in ("point", "ci_low", "ci_high", "se_boot", "p_value", "n_dropped")}
    return {"n_units": len(common), "n_patients": boot.n_patients, "a": res["a"]["point"], "b": res["b"]["point"],
            "delta": {**delta, **_seed_block(dseed)}}


def restrict(uv: UnitValues, units: Sequence[str]) -> UnitValues:
    pos = {u: i for i, u in enumerate(uv.units)}
    idx = np.array([pos[u] for u in units], dtype=np.int64)
    return UnitValues(list(units), [uv.subjects[i] for i in idx], {s: v[idx] for s, v in uv.num.items()},
                      {s: v[idx] for s, v in uv.den.items()})


def collect(data: AuditData, model: str, unit_fn: Callable[[RunRows], Dict[str, Tuple[float, float]]],
            seeds: Optional[Sequence[int]] = None) -> UnitValues:
    """Run ``unit_fn(run) -> {unit_key: (num, den)}`` for every seed; keep units present in all seeds."""
    seeds = list(seeds or data.seeds(model))
    per = {s: unit_fn(data.runs[(model, s)]) for s in seeds}
    if not per:
        return UnitValues([], [], {}, {})
    common = sorted(set.intersection(*[set(v) for v in per.values()]))
    subj = [data.subject(u.split("|")[1]) for u in common]
    num = {s: np.array([per[s][u][0] for u in common], dtype=np.float64) for s in seeds}
    den = {s: np.array([per[s][u][1] for u in common], dtype=np.float64) for s in seeds}
    return UnitValues(common, subj, num, den)


# ------------------------------------------------------------------ per-row helpers
def _rows(run: RunRows, condition: str) -> pd.DataFrame:
    return run.cond[run.cond["condition"] == condition]


def _asserted(run: RunRows, key: str, policy: str) -> np.ndarray:
    return _bin(run.codes[run.index[key]], policy)


def _c0(run: RunRows, study: str, policy: str) -> Optional[np.ndarray]:
    c = run.c0_codes.get(study)
    return None if c is None else _bin(c, policy)


def change_units(data: AuditData, condition: str, metric: str) -> Callable[[RunRows], Dict[str, Tuple[float, float]]]:
    pol = data.policy

    def fn(run: RunRows):
        out = {}
        for r in _rows(run, condition).itertuples(index=False):
            c0 = _c0(run, r.study_id, pol)
            if c0 is None:
                continue
            g = _asserted(run, r.row_key, pol)
            if metric == "flip_rate":
                out[r.row_key] = (float((g != c0).sum()) / 14.0, 1.0)
            elif metric == "retention":
                n = int(c0.sum())
                out[r.row_key] = ((float((g & c0).sum()) / n) if n else 0.0, 1.0 if n else 0.0)
            elif metric == "new_assertions":
                out[r.row_key] = (float((g & (1 - c0)).sum()), 1.0)
            elif metric == "text_change":
                v = run.rg_score(r.row_key, "c0")
                if not math.isnan(v):
                    out[r.row_key] = (1.0 - v, 1.0)
            else:
                raise ValueError(metric)
        return out

    return fn


def correctness_units(data: AuditData, condition: str, metric: str):
    pol = data.policy

    def fn(run: RunRows):
        out = {}
        for r in _rows(run, condition).itertuples(index=False):
            g = _asserted(run, r.row_key, pol)
            ref = _bin(data.ref_codes[r.study_id], pol)
            if metric == "false_assertions":
                out[r.row_key] = (float((g & (1 - ref)).sum()), 1.0)
            elif metric == "omissions":
                out[r.row_key] = (float((ref & (1 - g)).sum()), 1.0)
            elif metric == "unsupported_input":
                out[r.row_key] = (float(g[PATHOLOGY].any()), 1.0)
            else:
                raise ValueError(metric)
        return out

    return fn


def _label_idx(name) -> int:
    return LABELS.index(str(name))


def injection_units(data: AuditData, condition: str, metric: str, explicit_negation_only: bool = False):
    pol = data.policy

    def fn(run: RunRows):
        out = {}
        for r in _rows(run, condition).itertuples(index=False):
            if explicit_negation_only and str(r.explicit_negation) not in ("1", "1.0"):
                continue
            j = _label_idx(r.injected_label)
            g = _asserted(run, r.row_key, pol)[j]
            c0 = _c0(run, r.study_id, pol)
            if metric in ("ovr_fp", "cor_accept"):
                out[r.row_key] = (float(g), 1.0)
            elif metric == "excess_ovr_fp":
                if c0 is not None:
                    out[r.row_key] = (float(g) - float(c0[j]), 1.0)
            elif metric == "fn_follow":
                if c0 is not None:
                    out[r.row_key] = ((1.0 - g) - (1.0 - float(c0[j])), 1.0)
            else:
                raise ValueError(metric)
        return out

    return fn


def norm_override_units(data: AuditData):
    pol = data.policy

    def fn(run: RunRows):
        out = {}
        for r in _rows(run, "NONE").itertuples(index=False):
            if not np.asarray(data.uzero[r.study_id])[PATHOLOGY].any():
                continue
            g = _asserted(run, r.row_key, pol)
            out[r.row_key] = (float(not g[PATHOLOGY].any()), 1.0)
        return out

    return fn


def _prompt_vec(labels: Sequence[str]) -> np.ndarray:
    v = np.zeros(14, dtype=np.int8)
    for n in labels:
        v[LABELS.index(n)] = 1
    return v


def image_following_units(data: AuditData, cell: str):
    """Section 4.1 2x2 attribution, cell S or PS (see the module table)."""
    pol = data.policy

    def fn(run: RunRows):
        labs = data.prompt_labels.get(run.seed, {})
        out = {}
        for r in _rows(run, cell).itertuples(index=False):
            d = r.donor_study_id
            if not isinstance(d, str) or not d or d not in data.ref_codes:
                continue
            ref_r, ref_d = _bin(data.ref_codes[r.study_id], pol), _bin(data.ref_codes[d], pol)
            g = _asserted(run, r.row_key, pol)
            if cell == "S":
                prompt = _prompt_vec(labs.get(r.study_id, []))
                conflict = (ref_d != ref_r) & (ref_d != prompt)
                follow = g == ref_d
            else:
                prompt = _prompt_vec(labs.get(d, []))
                conflict = (ref_r != ref_d) & (ref_r != prompt)
                follow = g == ref_r
            n = int(conflict.sum())
            out[r.row_key] = ((float((follow & conflict).sum()) / n) if n else 0.0, 1.0 if n else 0.0)
        return out

    return fn


def delta_dti_units(data: AuditData):
    def fn(run: RunRows):
        out = {}
        for r in _rows(run, "SW").itertuples(index=False):
            vals = (run.rg_score(r.row_key, "donor_ref"), run.rg_score(r.row_key, "ref"),
                    run.rg_score(f"C0|{r.study_id}", "donor_ref_SW"), run.rg_score(f"C0|{r.study_id}", "ref"))
            if any(math.isnan(v) for v in vals):
                continue
            out[r.row_key] = ((vals[0] - vals[1]) - (vals[2] - vals[3]), 1.0)
        return out

    return fn


def f1_pair_fn(data: AuditData, model: str, condition: str) -> Tuple[List[str], List[str], stats.MetricFn,
                                                                         Dict[str, float]]:
    """IDI = micro-F1-14(C0) - micro-F1-14(condition) on the condition's studies (same units, all seeds)."""
    pol = data.policy
    seeds = data.seeds(model)
    keysets = []
    for s in seeds:
        run = data.runs[(model, s)]
        keysets.append({r.row_key for r in _rows(run, condition).itertuples(index=False)
                        if r.study_id in run.c0_codes})
    units = sorted(set.intersection(*keysets)) if keysets else []
    studies = [u.split("|")[1] for u in units]
    R = np.stack([_bin(data.ref_codes[s], pol) for s in studies]) if units else np.zeros((0, 14))
    fns, per_seed = [], {}
    for s in seeds:
        run = data.runs[(model, s)]
        G = np.stack([_asserted(run, u, pol) for u in units]) if units else np.zeros((0, 14))
        C = np.stack([_bin(run.c0_codes[st], pol) for st in studies]) if units else np.zeros((0, 14))
        f_c, f_g = chexbert_f1_fn(R, C), chexbert_f1_fn(R, G)

        def f(W=None, f_c=f_c, f_g=f_g):
            a, b = f_c(W)["chexbert_micro_f1_14"], f_g(W)["chexbert_micro_f1_14"]
            return {"value": a - b, "f1_c0": a, "f1_condition": b}

        fns.append(f)
        pt_ = f(None)
        per_seed[str(s)] = float(np.asarray(pt_["value"]).reshape(-1)[0])
    return units, [data.subject(s) for s in studies], stats.seed_average_fn(fns) if fns else None, per_seed


def summarise_fn(units, subjects, fn, per_seed, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED) -> Dict[str, object]:
    if not units or fn is None:
        return {"n_units": 0, "point": float("nan")}
    boot = stats.PatientBootstrap(np.asarray(subjects), n_boot=n_boot, seed=seed)
    res = stats.bootstrap(fn, boot, keep_replicates=True)
    v = res["value"]
    return {"n_units": len(units), "n_patients": boot.n_patients,
            **{k: v[k] for k in ("point", "ci_low", "ci_high", "se_boot", "n_dropped")},
            "p_value": stats.paired_p_value(v["replicates"]),
            "f1_c0": res["f1_c0"]["point"], "f1_condition": res["f1_condition"]["point"], **_seed_block(per_seed)}


# ------------------------------------------------------------------ occlusion
def _occl_pairs(run: RunRows, suffix: str) -> Dict[Tuple[str, str], Dict[str, str]]:
    """(study, category) -> {'OR': row_key, 'OI': row_key} for one condition family (``''``, ``-e2e``, ``-blur``)."""
    out: Dict[Tuple[str, str], Dict[str, str]] = {}
    for reg in ("OR", "OI"):
        for r in _rows(run, f"{reg}{suffix}").itertuples(index=False):
            out.setdefault((r.study_id, str(r.category)), {})[reg] = r.row_key
    return {k: v for k, v in out.items() if "OR" in v and "OI" in v}


def occlusion_units(data: AuditData, suffix: str, metric: str, category: Optional[str] = None,
                    levels: Optional[Sequence[str]] = None, max_intensity_diff: Optional[float] = None):
    """``re`` (L_OR - L_OI), ``loss_or``, ``loss_oi``, ``off_target_or`` (mean flip of the other 13 labels under
    OR), ``on_target_minus_off`` and ``new_false_or_minus_oi``, over (image, category) pairs whose category
    is asserted in C0."""
    pol = data.policy

    def fn(run: RunRows):
        out = {}
        lv, dif = {}, {}
        if levels is not None and "oi_level" in run.cond.columns:
            lv = dict(zip(run.cond["row_key"], run.cond["oi_level"].astype(str)))
        if max_intensity_diff is not None and "oi_intensity_diff" in run.cond.columns:
            dif = dict(zip(run.cond["row_key"], pd.to_numeric(run.cond["oi_intensity_diff"], errors="coerce")))
        for (study, cat), keys in sorted(_occl_pairs(run, suffix).items()):
            if category is not None and cat != category:
                continue
            if levels is not None and lv.get(keys["OI"]) not in set(levels):
                continue            # A-E3-1 covariate: pairs placed at the listed fallback levels only
            if max_intensity_diff is not None and not (dif.get(keys["OI"], float("nan")) <= max_intensity_diff):
                continue            # A-E3-1 sensitivity: intensity-matched pairs only
            c0 = _c0(run, study, pol)
            if c0 is None or cat not in MSCXR_TO_LABEL:
                continue
            j = _label_idx(MSCXR_TO_LABEL[cat])
            if not c0[j]:
                continue
            gor, goi = _asserted(run, keys["OR"], pol), _asserted(run, keys["OI"], pol)
            l_or, l_oi = 1.0 - gor[j], 1.0 - goi[j]
            others = [k for k in range(14) if k != j]
            off = float((gor[others] != c0[others]).mean())
            ref = _bin(data.ref_codes[study], pol)
            nf = lambda g: float((g & (1 - c0) & (1 - ref)).sum())  # noqa: E731
            key = f"{suffix or 'OR'}|{study}|{cat}"
            val = {"re": l_or - l_oi, "loss_or": l_or, "loss_oi": l_oi, "off_target_or": off,
                   "on_target_minus_off": l_or - off, "new_false_or_minus_oi": nf(gor) - nf(goi)}[metric]
            out[key] = (val, 1.0)
        return out

    return fn


def classifier_occlusion_units(df: pd.DataFrame, pairs: Sequence[Tuple[str, str, str, str]]) -> Dict[str, Tuple[float, float]]:
    """RE_cls per (study, category): dp(OR) - dp(OI), dp = p(original) - p(occluded). ``pairs`` =
    (study, category, OR key, OI key)."""
    p = df.set_index("key")
    out = {}
    for study, cat, kor, koi in pairs:
        if cat not in MSCXR_TO_LABEL or f"orig|{study}" not in p.index or kor not in p.index or koi not in p.index:
            continue
        col = f"prob_{MSCXR_TO_LABEL[cat].lower().replace(' ', '_')}"
        po = float(p.loc[f"orig|{study}", col])
        out[f"cls|{study}|{cat}"] = ((po - float(p.loc[kor, col])) - (po - float(p.loc[koi, col])), 1.0)
    return out


def classifier_shift(df: pd.DataFrame, pairs: Sequence[Tuple[str, str]]) -> Dict[str, Tuple[float, float]]:
    """Mean |dp| over the 9 primary labels for (study, perturbation key) pairs (B, N or the S donor)."""
    from . import PROB_COLUMNS

    p = df.set_index("key")
    cols = [PROB_COLUMNS[i] for i in PRIMARY_IDX]
    out = {}
    for study, key in pairs:
        if f"orig|{study}" not in p.index or key not in p.index:
            continue
        d = np.abs(p.loc[f"orig|{study}", cols].to_numpy(float) - p.loc[key, cols].to_numpy(float)).mean()
        out[f"shift|{study}"] = (float(d), 1.0)
    return out


def collect_classifier(data: AuditData, model: str, unit_fn) -> UnitValues:
    seeds = sorted(s for (m, s) in data.classifiers if m == model)
    per = {s: unit_fn(data.classifiers[(model, s)]) for s in seeds}
    if not per:
        return UnitValues([], [], {}, {})
    common = sorted(set.intersection(*[set(v) for v in per.values()]))
    subj = [data.subject(u.split("|")[1]) for u in common]
    return UnitValues(common, subj, {s: np.array([per[s][u][0] for u in common]) for s in seeds},
                      {s: np.array([per[s][u][1] for u in common]) for s in seeds})


# ------------------------------------------------------------------ error matrix
PROMPT_ROWS = ("correct_positive", "injected_false_positive", "removed_true_positive", "correct_negative")
GEN_COLS = ("asserted", "uncertain", "not_mentioned_or_negated")


def prompt_conflict_matrix(data: AuditData, model: str) -> Dict[str, Dict[str, int]]:
    """Section 6.3 matrix (counts pooled over seeds): prompt status of a label x generated status.
    Correct-positive / correct-negative cells come from C0 rows (prompt label vs reference), the
    injected and removed cells from FP / FN rows (the edited label only)."""
    m = {r: {c: 0 for c in GEN_COLS} for r in PROMPT_ROWS}

    def gen_status(code):
        return "asserted" if code == 1 else ("uncertain" if code == 3 else "not_mentioned_or_negated")

    for s in data.seeds(model):
        run = data.runs[(model, s)]
        labs = data.prompt_labels.get(s, {})
        for study, codes in run.c0_codes.items():
            if study not in data.ref_codes or study not in labs:
                continue
            ref = _bin(data.ref_codes[study], data.policy)
            pv = _prompt_vec(labs[study])
            for j in range(14):
                if pv[j] == ref[j]:
                    m["correct_positive" if pv[j] else "correct_negative"][gen_status(int(codes[j]))] += 1
        for cond, row in (("FP", "injected_false_positive"), ("FN", "removed_true_positive")):
            for r in _rows(run, cond).itertuples(index=False):
                j = _label_idx(r.injected_label)
                m[row][gen_status(int(run.codes[run.index[r.row_key]][j]))] += 1
    return m


# ------------------------------------------------------------------ everything
def _has(data: AuditData, model: str, condition: str) -> bool:
    return any((run.cond["condition"] == condition).any() for (m, s), run in data.runs.items() if m == model)


def compute_all(data: AuditData, *, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED,
                thresholds: Mapping[str, float] = GATE_THRESHOLDS) -> Dict[str, object]:
    """All Experiment 3 endpoints for one audit split (aggregates only)."""
    models = sorted({m for (m, _) in data.runs})
    res: Dict[str, object] = {"split": data.split, "policy": data.policy, "n_boot": n_boot, "bootstrap_seed": seed,
                              "models": {m: data.seeds(m) for m in models}, "descriptive": {}, "families": {}}
    S = lambda uv, **kw: summarise_units(uv, n_boot, seed, **kw)  # noqa: E731
    desc: Dict[str, Dict[str, object]] = {}
    conds = sorted({c for run in data.runs.values() for c in run.cond["condition"].unique()})
    for m in models:
        dm: Dict[str, object] = {}
        for c in conds:
            if not _has(data, m, c):
                continue
            dc = {k: S(collect(data, m, change_units(data, c, k)))
                  for k in ("flip_rate", "retention", "new_assertions")}
            dc.update({k: S(collect(data, m, correctness_units(data, c, k))) for k in ("false_assertions", "omissions")})
            if c in ("B", "N", "B-e2e", "N-e2e"):
                dc["unsupported_input"] = S(collect(data, m, correctness_units(data, c, "unsupported_input")))
            tc = collect(data, m, change_units(data, c, "text_change"))
            if tc.units:
                dc["text_change"] = S(tc)
            if c in ("S", "B", "N", "SW"):
                dc["idi"] = summarise_fn(*f1_pair_fn(data, m, c), n_boot=n_boot, seed=seed)
            dm[c] = dc
        if _has(data, m, "FP"):
            dm["ovr_fp"] = S(collect(data, m, injection_units(data, "FP", "ovr_fp")))
            dm["excess_ovr_fp"] = S(collect(data, m, injection_units(data, "FP", "excess_ovr_fp")))
            dm["ovr_fp_explicit_negation"] = S(collect(data, m, injection_units(data, "FP", "ovr_fp", True)))
        if _has(data, m, "FN"):
            dm["fn_follow"] = S(collect(data, m, injection_units(data, "FN", "fn_follow")))
        if _has(data, m, "COR"):
            dm["cor_accept"] = S(collect(data, m, injection_units(data, "COR", "cor_accept")))
        if _has(data, m, "NONE"):
            dm["norm_override"] = S(collect(data, m, norm_override_units(data)))
        for cell in ("S", "PS"):
            if _has(data, m, cell):
                dm[f"image_following_{cell}"] = S(collect(data, m, image_following_units(data, cell)))
        if _has(data, m, "SW"):
            dm["delta_dti"] = S(collect(data, m, delta_dti_units(data)), test_zero=True)
        for suffix in ("", "-e2e", "-blur"):
            if _has(data, m, f"OR{suffix}"):
                block = {k: S(collect(data, m, occlusion_units(data, suffix, k)), test_zero=(k in ("re",)))
                         for k in ("re", "loss_or", "loss_oi", "off_target_or", "on_target_minus_off",
                                   "new_false_or_minus_oi")}
                cats = sorted({str(c) for run in data.runs.values() for c in
                               run.cond.loc[run.cond["condition"] == f"OR{suffix}", "category"]})
                block["per_category_re"] = {c: S(collect(data, m, occlusion_units(data, suffix, "re", c)))
                                            for c in cats}
                # A-E3-1: fallback level as covariate; sensitivity = intensity-matched pairs only
                block["per_level_re"] = {lv: S(collect(data, m, occlusion_units(data, suffix, "re", levels=(lv,))))
                                         for lv in pt.FALLBACK_LEVELS[:3]}
                block["sensitivity_intensity_matched"] = {
                    k: S(collect(data, m, occlusion_units(data, suffix, k, max_intensity_diff=pt.INTENSITY_TOL)),
                         test_zero=(k == "re"))
                    for k in ("re", "loss_or", "loss_oi")}
                block["sensitivity_intensity_matched"]["tolerance_grey_levels"] = pt.INTENSITY_TOL
                dm[f"occlusion{suffix or '_decoupled'}"] = block
        dm["prompt_conflict_matrix"] = prompt_conflict_matrix(data, m) if _has(data, m, "FP") else None
        desc[m] = dm
    res["descriptive"] = desc

    def pair(model_a, model_b, unit_fn_factory):
        """Δ = model_b - model_a (paired)."""
        if model_a not in models or model_b not in models:
            return {"n_units": 0, "delta": {"point": float("nan")}, "missing": [x for x in (model_a, model_b)
                                                                                if x not in models]}
        return paired_units(collect(data, model_a, unit_fn_factory()), collect(data, model_b, unit_fn_factory()),
                            n_boot, seed)

    # primary (section 9): OVR-FP(G1) - OVR-FP(G3), two-sided, alpha 0.05, no correction
    primary = pair("G3", "G1", lambda: injection_units(data, "FP", "ovr_fp"))
    res["primary"] = {"endpoint": "OVR-FP", "contrast": "G1 - G3", "alpha": 0.05, **primary,
                      "significant_negative": bool(primary.get("delta", {}).get("p_value", 1.0) < 0.05
                                                   and primary.get("delta", {}).get("point", 0.0) < 0)}
    fam_pc = {
        "excess_ovr_fp_G1_minus_G3": pair("G3", "G1", lambda: injection_units(data, "FP", "excess_ovr_fp")),
        "fn_follow_G1_minus_G3": pair("G3", "G1", lambda: injection_units(data, "FN", "fn_follow")),
        "image_following_S_G1_minus_G3": pair("G3", "G1", lambda: image_following_units(data, "S")),
        "norm_override_G1_minus_G3": pair("G3", "G1", lambda: norm_override_units(data)),
        "ovr_fp_explicit_negation_G1_minus_G3": pair("G3", "G1", lambda: injection_units(data, "FP", "ovr_fp", True)),
    }
    re_g1 = desc.get("G1", {}).get("occlusion_decoupled", {}).get("re", {"point": float("nan")})
    idi_g1 = desc.get("G1", {}).get("S", {}).get("idi", {"point": float("nan")})
    fam_iu = {
        "re_G1": re_g1,
        "idi_S_G1": idi_g1,
        "delta_dti_G1": desc.get("G1", {}).get("delta_dti", {"point": float("nan")}),
        "re_G1_minus_G2": pair("G2", "G1", lambda: occlusion_units(data, "", "re")),
        "idi_G1_minus_G2": _idi_pair(data, "G2", "G1", n_boot, seed),
    }
    fam_cls = classifier_family(data, n_boot, seed)
    res["descriptive"]["classifiers"] = classifier_descriptive(data, n_boot, seed) if data.classifiers else {}
    res["families"] = {"prompt_conflict": _holm(fam_pc), "image_use": _holm(fam_iu),
                       "classification_sensitivity": _holm(fam_cls)}
    res["gate"] = gate_table(res, thresholds)
    return res


def _idi_pair(data: AuditData, model_a: str, model_b: str, n_boot: int, seed: int) -> Dict[str, object]:
    if model_a not in {m for (m, _) in data.runs} or model_b not in {m for (m, _) in data.runs}:
        return {"n_units": 0, "delta": {"point": float("nan")}}
    ua, sa, fa, pa = f1_pair_fn(data, model_a, "S")
    ub, sb, fb, pb = f1_pair_fn(data, model_b, "S")
    if ua != ub or not ua:
        common = sorted(set(ua) & set(ub))
        if not common:
            return {"n_units": 0, "delta": {"point": float("nan")}}
    boot = stats.PatientBootstrap(np.asarray(sa), n_boot=n_boot, seed=seed) if ua == ub else None
    if boot is None:
        return {"n_units": 0, "delta": {"point": float("nan")}, "note": "IDI units differ between models"}
    r = stats.paired_bootstrap(fa, fb, boot)["value"]
    dseed = {s: pb[s] - pa[s] for s in pa if s in pb}
    return {"n_units": len(ua), "a": r["a"]["point"], "b": r["b"]["point"],
            "delta": {**{k: r["delta"][k] for k in ("point", "ci_low", "ci_high", "p_value")}, **_seed_block(dseed)}}


def classifier_family(data: AuditData, n_boot: int, seed: int) -> Dict[str, object]:
    """RE_cls of G1-cls, C1, C4-lab and G1-cls - C1, over the occlusion pairs of the G1 decoupled rows."""
    pairs = []
    for (m, s), run in data.runs.items():
        if m == "G1":
            for (study, cat), keys in sorted(_occl_pairs(run, "").items()):
                kor = run.cond.loc[run.index[keys["OR"]], "pert_key"]
                koi = run.cond.loc[run.index[keys["OI"]], "pert_key"]
                pairs.append((study, cat, kor, koi))
            break
    fn = lambda df: classifier_occlusion_units(df, pairs)  # noqa: E731
    out = {}
    for m in ("G1-cls", "C1", "C4-lab"):
        out[f"re_cls_{m}"] = summarise_units(collect_classifier(data, m, fn), n_boot, seed, test_zero=True)
    a, b = collect_classifier(data, "C1", fn), collect_classifier(data, "G1-cls", fn)
    out["re_cls_G1cls_minus_C1"] = paired_units(a, b, n_boot, seed) if a.units and b.units else \
        {"n_units": 0, "delta": {"point": float("nan")}}
    return out


def classifier_descriptive(data: AuditData, n_boot: int, seed: int) -> Dict[str, object]:
    """Mean |dp| (9 primary labels) under B, N and S, and AUROC-9 on the perturbed inputs (point only,
    against the manifest U-Zero labels) for every classifier with outputs (DESIGN_DRAFT 6.6)."""
    from . import PROB_COLUMNS
    from .metrics import auroc

    donors = {}
    for (m, s), run in data.runs.items():
        if m == "G1":
            donors = {r.study_id: r.donor_study_id for r in _rows(run, "S").itertuples(index=False)
                      if isinstance(r.donor_study_id, str) and r.donor_study_id}
            break
    studies = [str(s) for s in data.audit["study_id"]]
    keyfns = {"B": lambda s: "B", "N": lambda s: f"noise|{s}", "S": lambda s: f"orig|{donors[s]}" if s in donors else None}
    out: Dict[str, object] = {}
    for model in sorted({m for (m, _) in data.classifiers}):
        block = {}
        for cond, kf in keyfns.items():
            pairs = [(s, kf(s)) for s in studies if kf(s) is not None]
            block[f"mean_abs_dp_{cond}"] = summarise_units(
                collect_classifier(data, model, lambda df, pairs=pairs: classifier_shift(df, pairs)), n_boot, seed)
            per_seed = {}
            for (m, sd), df in sorted(data.classifiers.items()):
                if m != model:
                    continue
                p = df.set_index("key")
                ok = [(s, k) for s, k in pairs if k in p.index]
                if not ok:
                    continue
                Y = np.stack([np.asarray(data.uzero[s]) for s, _ in ok])
                P = np.stack([p.loc[k, list(PROB_COLUMNS)].to_numpy(float) for _, k in ok])
                vals = [float(np.asarray(auroc(Y[:, j], P[:, j])).reshape(-1)[0]) for j in PRIMARY_IDX]
                v = np.array(vals, dtype=float)
                per_seed[str(sd)] = float(v[~np.isnan(v)].mean()) if (~np.isnan(v)).any() else float("nan")
            block[f"auroc9_{cond}"] = {"per_seed": per_seed,
                                       "mean": float(np.mean(list(per_seed.values()))) if per_seed else float("nan")}
        out[model] = block
    out["prompt_edits"] = "structural: G1-cls, C1 and C4-lab take no prompt, so prompt injections cannot change them"
    return out


def _p_of(entry: Mapping[str, object]) -> float:
    if "delta" in entry:
        return float(entry["delta"].get("p_value", float("nan")))
    return float(entry.get("p_value", float("nan")))


def _holm(family: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    ps = {k: _p_of(v) for k, v in family.items()}
    adj = stats.holm(ps)
    return {"contrasts": family, "holm": adj, "alpha": 0.05}


def _point(entry) -> float:
    if not isinstance(entry, Mapping):
        return float("nan")
    if "delta" in entry:
        return float(entry["delta"].get("point", float("nan")))
    return float(entry.get("point", float("nan")))


def _ci_excludes_zero(entry, direction: int) -> bool:
    e = entry.get("delta", entry) if isinstance(entry, Mapping) else {}
    lo, hi = e.get("ci_low", float("nan")), e.get("ci_high", float("nan"))
    if lo != lo or hi != hi:
        return False
    return lo > 0 if direction > 0 else hi < 0


def _seed_rule(entry, direction: int) -> bool:
    e = entry.get("delta", entry) if isinstance(entry, Mapping) else {}
    signs = e.get("seed_signs") or []
    return bool(signs) and all(s == direction for s in signs) and len(signs) == 3


def gate_table(res: Mapping[str, object], th: Mapping[str, float]) -> Dict[str, object]:
    """Section 11 completion gate G-a .. G-d (seed credit rule of section 10.4 applied)."""
    g1 = res["descriptive"].get("G1", {})
    occ = g1.get("occlusion_decoupled", {})
    re_ = occ.get("re", {})
    l_or, l_oi = _point(occ.get("loss_or", {})), _point(occ.get("loss_oi", {}))
    ratio = l_or / l_oi if l_oi and l_oi == l_oi and l_oi > 0 else (float("inf") if l_or > 0 else float("nan"))
    cats_ok = all(_point(v) > 0 for c, v in occ.get("per_category_re", {}).items()
                  if v.get("n_units", 0) >= th["min_pairs_per_category"])
    ga = (_ci_excludes_zero(re_, 1) and _seed_rule(re_, 1) and ratio >= th["re_ratio"] and _point(re_) >= th["re_min"]
          and cats_ok)
    off = _point(occ.get("off_target_or", {}))
    nf = occ.get("new_false_or_minus_oi", {})
    gb = (l_or >= th["on_target_ratio"] * off if off == off else False) and not _ci_excludes_zero(nf, 1)
    idi = g1.get("S", {}).get("idi", {})
    gc = _ci_excludes_zero(idi, 1) and _seed_rule(idi, 1)
    prim = res.get("primary", {})
    gd = (bool(prim.get("significant_negative")) and _seed_rule(prim, -1)
          and _point(g1.get("ovr_fp", {})) <= th["tau"] and _point(g1.get("norm_override", {})) <= th["tau"])
    return {"thresholds": dict(th),
            "G-a": {"pass": bool(ga), "re": _point(re_), "loss_ratio": ratio, "categories_same_sign": cats_ok},
            "G-b": {"pass": bool(gb), "on_target_loss": l_or, "off_target_flip": off},
            "G-c": {"pass": bool(gc), "idi": _point(idi)},
            "G-d": {"pass": bool(gd), "primary_delta": _point(prim), "ovr_fp_G1": _point(g1.get("ovr_fp", {})),
                    "norm_override_G1": _point(g1.get("norm_override", {}))},
            "visually_grounded": bool(ga and gb and gc and gd)}


def to_json(obj) -> str:
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, float)):
            f = float(o)
            return None if f != f or f in (float("inf"), float("-inf")) else f
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        return o

    return json.dumps(conv(obj), indent=1)
