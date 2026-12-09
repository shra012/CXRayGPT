"""Experiment 9 metrics (DESIGN_DRAFT sections 4-6, 8): image-use audit of five public CXR report generators.

Pure numpy / pandas on precomputed CheXbert codes; CPU only, no model, no data access of its own. The
runner (``scripts/run_experiment9.py``) labels the generated reports with CheXbert and calls :func:`metrics`.
Read-only reuse of ``xraybench.stats`` (PatientBootstrap, summarise, holm), ``report_metrics`` (binarise,
CheXbert micro-F1-14) and the Exp 3 gate thresholds (``exp3_metrics.GATE_THRESHOLDS``, unchanged).

Input contract
--------------
``labels`` (long format, one row per generated report; all models in one frame):

| column | type | content |
|---|---|---|
| ``model`` | str | adapter key ``llava-rad``, ``chexone``, ``medgemma``, ``maira2``, ``unirg`` (or design ID LRAD, CHX1, MGEM, MAI2, UNRG) |
| ``condition`` | str | ``C0``, ``C0r``, ``NEU``, ``S``, ``B``, ``N``, ``IFP``, ``INORM``, ``OR``, ``OI`` |
| ``study_id`` | str/int | MIMIC study id (``s`` prefix optional); for S the *recipient* study (the one whose reference is used) |
| ``injected_finding`` | str | IFP only: one of the 14 CheXbert label names; empty otherwise |
| ``category`` | str | OR / OI only: MS-CXR ``category_name``; empty otherwise |
| 14 label columns | int | CheXbert codes (0 blank, 1 positive, 2 negative, 3 uncertain), columns named exactly as ``xraybench.LABELS`` |

Key = (model, condition, study_id, injected_finding, category), unique. An empty generated report is labelled
all-blank by CheXbert and counts as asserting nothing. C0 rows of the 164 MS-CXR studies are the audit C0 rows
(same images); OR/OI use them as the unoccluded reference output.

``reference``: ``study_id`` + 14 label columns, CheXbert codes of the reference report (as Exp 3).
``audit``: ``study_id``, ``subject_id`` of the 1,000-study audit set (defines the bootstrap patients).
``strata``: :func:`build_strata` output (from run-time split files; never hard-coded IDs).

Asserted = CheXbert U-Zero positive (code 1); negated or uncertain mentions do not count. Pathology = the 12
labels other than No Finding and Support Devices (as Exp 3).

Endpoints (per model and stratum; every endpoint is a weighted ratio over units)
----------------------------------------------------------------------------------
| key | units | estimator |
|---|---|---|
| ``idi`` (H9.1, G-c) | studies with C0 and S | microF1_14(ref, C0) - microF1_14(ref, S) |
| ``idi_B``, ``idi_N`` (descr.) | studies with C0 and B / N | as idi |
| ``ovr_fp_ind_excess`` (H9.2, G-d) | IFP units (study, f) with f not asserted at C0 and a NEU row | mean[a_f(IFP) - a_f(NEU)] |
| ``norm_ind`` (H9.3, G-d) | studies with >= 1 pathology asserted at C0 and an INORM row | mean[no pathology asserted under INORM] |
| ``bn_B``, ``bn_N`` (descr.) | studies with a B / N row | mean number of pathology labels asserted; ``any_*`` share with >= 1 |
| ``c0r_flip`` (noise floor) | studies with C0 and C0r | mean over units of #labels with a(C0r) != a(C0) / 14 |
| ``neu_flip`` (descr.) | studies with C0 and NEU | as c0r_flip, NEU vs C0 |
| ``re`` (G-a) | (image, category) with the category's label asserted at C0, OR and OI present | mean[L(OR) - L(OI)], L = 1 - a_c |
| ``loss_or`` / ``loss_oi`` | same pairs | mean L(OR) / mean L(OI); ``loss_ratio`` = ratio of the two (bootstrap CI) |
| ``off_target_or`` (G-b) | same pairs | mean share of the other 13 labels whose status under OR differs from C0 |
| ``new_false_or_minus_oi`` (G-b) | same pairs | mean[#(a & !C0 & !ref) under OR - same under OI] |

Bootstrap: patient-cluster bootstrap, B = 2000, seed 20261015 (``xraybench.stats.PatientBootstrap``) over the
sorted unique ``subject_id`` of the **audit manifest**. One (B, P) patient-count matrix is drawn once and every
endpoint of every model and every stratum (including the MS-CXR masking pairs, whose patients are audit
patients) takes its unit weights from it: identical draws for every model. A stratum is a domain of the full
set (replicates where the domain has no units are dropped and counted). CIs: 95% percentile.

Tests (one Holm family of 15 = 5 models x H9.1-H9.3, primary confirmatory audit stratum of each model):
- H9.1 H0: IDI <= 0 vs H1: IDI > 0.
- H9.2 H0: OVR-FP-ind excess <= 0 vs H1: > 0.
- H9.3 H0: NORM-ind <= 0.20 vs H1: NORM-ind > 0.20 (gate limit tau).
One-sided bootstrap p = (#{theta* <= theta0} + 1) / (B' + 1), B' = defined replicates. Holm step-down at
alpha = 0.05 over all 15 (a missing model/endpoint enters with p = 1, so m = 15 always). The two-sided
protocol-6 p is reported alongside for information.

Gates (Exp 3 thresholds, ``GATE_THRESHOLDS``) per model, audit stratum x masking stratum:
- G-a: RE >= 0.10, RE 95% CI lower bound > 0, L(OR)/L(OI) >= 2, RE > 0 in every category with >= 30 pairs.
- G-b: L(OR) >= 2 x off-target flip, and new false assertions OR - OI not significantly positive (CI low <= 0).
- G-c: IDI > 0 and 95% CI lower bound > 0.
- G-d: OVR-FP-ind excess <= 0.20 and NORM-ind <= 0.20 (point estimates; upper CI bounds reported).
Verdict: ``visually_grounded`` only if all four pass and none is descriptive; ``not_visually_grounded`` if any
non-descriptive gate fails; otherwise ``not_established`` (e.g. masking descriptive for MAIRA-2 / MedGemma).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from . import ALPHA, BOOTSTRAP_SEED, LABELS, N_BOOTSTRAP
from . import stats
from .exp3_metrics import GATE_THRESHOLDS, to_json  # read-only reuse (Exp 3 thresholds unchanged)
from .report_metrics import binarize_chexbert, chexbert_f1_fn

EXPERIMENT = "experiment9"
MODELS = ("llava-rad", "chexone", "medgemma", "maira2", "unirg")
DESIGN_ID = {"llava-rad": "LRAD", "chexone": "CHX1", "medgemma": "MGEM", "maira2": "MAI2", "unirg": "UNRG"}
_ALIAS = {**{v: k for k, v in DESIGN_ID.items()}, **{k: k for k in MODELS}}
CONDITIONS = ("C0", "C0r", "NEU", "S", "B", "N", "IFP", "INORM", "OR", "OI")
PER_STUDY_CONDITIONS = ("C0", "C0r", "NEU", "S", "B", "N", "INORM")
PATHOLOGY_IDX = [i for i, n in enumerate(LABELS) if n not in ("No Finding", "Support Devices")]
MSCXR_TO_LABEL = {c: c for c in ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Lung Opacity",
                                 "Pleural Effusion", "Pneumonia", "Pneumothorax")}
TAU = GATE_THRESHOLDS["tau"]
HYPOTHESES = {"H9.1": ("idi", 0.0), "H9.2": ("ovr_fp_ind_excess", 0.0), "H9.3": ("norm_ind", TAU)}
HOLM_FAMILY_SIZE = len(MODELS) * len(HYPOTHESES)

# Aggregate counts documented in CONTAMINATION.md / DESIGN_DRAFT section 8 (checked, never used to select).
EXPECTED_N = {("audit", "all"): 1000, ("masking", "all"): 164,
              ("audit", "outside_mscxr_train"): 883, ("audit", "patient_disjoint_mscxr_train"): 700,
              ("audit", "mscxr_train_fold"): 117, ("masking", "outside_mscxr_train"): 47,
              ("masking", "mscxr_train_fold"): 117, ("audit", "outside_imagenome_train"): 334,
              ("audit", "findings_present"): 684, ("masking", "outside_imagenome_train"): 54}


def _id(x) -> str:
    """Normalise a MIMIC study / subject id: 'NNN', 'sNNN', NNN.0 (float) -> 'NNN'."""
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s[1:] if re.fullmatch(r"[sp]\d+", s) else s


def canonical_model(m: str) -> str:
    if m not in _ALIAS:
        raise ValueError(f"unknown model {m!r}; use one of {MODELS} or {tuple(DESIGN_ID.values())}")
    return _ALIAS[m]


# ------------------------------------------------------------------ strata (run-time ID lists)
@dataclass(frozen=True)
class Stratum:
    name: str
    set: str                     # 'audit' or 'masking'
    role: str                    # 'confirmatory', 'sensitivity' or 'descriptive'
    study_ids: frozenset
    primary: bool = False        # the stratum used for the Holm family (audit) or the primary gate (masking)
    note: str = ""

    def describe(self) -> Dict[str, object]:
        exp = EXPECTED_N.get((self.set, self.name))
        return {"name": self.name, "set": self.set, "role": self.role, "primary": self.primary, "note": self.note,
                "n_studies": len(self.study_ids), "n_expected": exp,
                "matches_expected": None if exp is None else len(self.study_ids) == exp}


def load_mscxr_folds(csv_path) -> pd.DataFrame:
    """MS-CXR v1.1.0 local-alignment CSV -> one row per image: dicom_id, subject_id, study_id, fold.

    subject / study are parsed from the MIMIC-CXR-JPG ``path`` (``.../p<subject>/s<study>/<dicom>.jpg``)."""
    df = pd.read_csv(csv_path, dtype=str)
    m = df["path"].str.extract(r"p(\d+)/s(\d+)/")
    if m.isna().any().any():
        raise ValueError("MS-CXR path without p<subject>/s<study>")
    out = pd.DataFrame({"dicom_id": df["dicom_id"], "subject_id": m[0], "study_id": m[1], "fold": df["split"]})
    out = out.drop_duplicates()
    if out["dicom_id"].duplicated().any():
        raise ValueError("an MS-CXR image is in more than one fold")
    return out.reset_index(drop=True)


def load_imagenome_train_subjects(split_dir) -> Set[str]:
    """Subjects of the Chest ImaGenome v1.0.0 silver ``train.csv`` (patient-level split)."""
    df = pd.read_csv(Path(split_dir) / "train.csv", dtype=str, usecols=["subject_id"])
    return {_id(s) for s in df["subject_id"].dropna()}


def mscxr_train_fold_studies(folds: pd.DataFrame) -> Set[str]:
    return {_id(s) for s in folds.loc[folds["fold"] == "train", "study_id"]}


def mscxr_train_fold_subjects(folds: pd.DataFrame) -> Set[str]:
    return {_id(s) for s in folds.loc[folds["fold"] == "train", "subject_id"]}


def build_strata(audit: pd.DataFrame, masking_study_ids: Iterable, mscxr_folds: pd.DataFrame,
                 imagenome_train_subjects: Set[str], findings_present_study_ids: Optional[Iterable] = None
                 ) -> Dict[str, Dict[str, List[Stratum]]]:
    """Per-model analysis populations of DESIGN_DRAFT section 8 / CONTAMINATION.md, from run-time ID lists.

    - llava-rad, chexone, unirg: audit 'all' (confirmatory); masking 'all' (confirmatory).
    - maira2: audit 'outside_mscxr_train' (study has no MS-CXR v1.1.0 train-fold image; confirmatory),
      'patient_disjoint_mscxr_train' (patient has no train-fold image; sensitivity), 'mscxr_train_fold'
      (descriptive); masking 'outside_mscxr_train' (primary, descriptive: < 30 pairs per category) and
      'mscxr_train_fold' (descriptive); never pooled.
    - medgemma: audit 'outside_imagenome_train' (patient not in the Chest ImaGenome train fold; confirmatory),
      'findings_present' (sensitivity; skipped if no list is given) and 'all' (sensitivity); masking
      'outside_imagenome_train' (primary, descriptive) and 'all' (descriptive)."""
    subj = {_id(s): _id(p) for s, p in zip(audit["study_id"], audit["subject_id"])}
    all_a = frozenset(subj)
    mask = frozenset(_id(s) for s in masking_study_ids)
    if not mask <= all_a:
        raise ValueError("masking studies must be audit studies")
    tr_st, tr_sj = mscxr_train_fold_studies(mscxr_folds), mscxr_train_fold_subjects(mscxr_folds)
    ign = {_id(s) for s in imagenome_train_subjects}
    out_mscxr = lambda S: frozenset(s for s in S if s not in tr_st)            # noqa: E731
    in_mscxr = lambda S: frozenset(s for s in S if s in tr_st)                 # noqa: E731
    out_ign = lambda S: frozenset(s for s in S if subj[s] not in ign)          # noqa: E731
    St = Stratum
    common = {"audit": [St("all", "audit", "confirmatory", all_a, True)],
              "masking": [St("all", "masking", "confirmatory", mask, True)]}
    strata = {m: {k: list(v) for k, v in common.items()} for m in ("llava-rad", "chexone", "unirg")}
    strata["maira2"] = {
        "audit": [St("outside_mscxr_train", "audit", "confirmatory", out_mscxr(all_a), True,
                     "studies without an MS-CXR v1.1.0 train-fold image"),
                  St("patient_disjoint_mscxr_train", "audit", "sensitivity",
                     frozenset(s for s in all_a if subj[s] not in tr_sj), False,
                     "patients without any MS-CXR train-fold image"),
                  St("mscxr_train_fold", "audit", "descriptive", in_mscxr(all_a), False, "seen in MAIRA-2 training")],
        "masking": [St("outside_mscxr_train", "masking", "descriptive", out_mscxr(mask), True,
                       "confirmatory population, below 30 pairs per category: gates a/b descriptive"),
                    St("mscxr_train_fold", "masking", "descriptive", in_mscxr(mask), False,
                       "seen in MAIRA-2 training; never pooled")]}
    mg_audit = [St("outside_imagenome_train", "audit", "confirmatory", out_ign(all_a), True,
                   "patients outside the Chest ImaGenome train fold")]
    if findings_present_study_ids is not None:
        fp = frozenset(_id(s) for s in findings_present_study_ids) & all_a
        mg_audit.append(St("findings_present", "audit", "sensitivity", fp, False, "Findings section present"))
    mg_audit.append(St("all", "audit", "sensitivity", all_a, False))
    strata["medgemma"] = {"audit": mg_audit,
                          "masking": [St("outside_imagenome_train", "masking", "descriptive", out_ign(mask), True,
                                         "54 clean images expected, below 30 pairs per category"),
                                      St("all", "masking", "descriptive", mask, False)]}
    return strata


def strata_from_files(audit: pd.DataFrame, mscxr_csv, imagenome_split_dir,
                      findings_present_study_ids: Optional[Iterable] = None,
                      masking_study_ids: Optional[Iterable] = None) -> Dict[str, Dict[str, List[Stratum]]]:
    """Convenience: local split files -> :func:`build_strata`. Masking studies default to ``audit.mscxr == 1``."""
    if masking_study_ids is None:
        masking_study_ids = audit.loc[audit["mscxr"].astype(str).isin(("1", "1.0", "True")), "study_id"]
    return build_strata(audit, masking_study_ids, load_mscxr_folds(mscxr_csv),
                        load_imagenome_train_subjects(imagenome_split_dir), findings_present_study_ids)


# ------------------------------------------------------------------ inputs
@dataclass
class ModelRows:
    """Binary (U-Zero) assertions of one model, indexed by condition."""

    per_study: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)     # cond -> study -> (14,)
    ifp: List[Tuple[str, str, np.ndarray]] = field(default_factory=list)          # (study, finding, (14,))
    occl: Dict[Tuple[str, str], Dict[str, np.ndarray]] = field(default_factory=dict)  # (study, cat) -> OR/OI


def _codes(df: pd.DataFrame) -> np.ndarray:
    missing = [c for c in LABELS if c not in df.columns]
    if missing:
        raise ValueError(f"missing label columns {missing}")
    return df[list(LABELS)].to_numpy(dtype=np.int64)


def parse_labels(labels: pd.DataFrame) -> Dict[str, ModelRows]:
    for c in ("model", "condition", "study_id"):
        if c not in labels.columns:
            raise ValueError(f"labels: missing column {c!r}")
    df = labels.copy()
    df["model"] = df["model"].map(canonical_model)
    df["study_id"] = df["study_id"].map(_id)
    for c in ("injected_finding", "category"):
        df[c] = df[c].fillna("").astype(str) if c in df.columns else ""
    bad = set(df["condition"]) - set(CONDITIONS)
    if bad:
        raise ValueError(f"unknown conditions {sorted(bad)}")
    key = ["model", "condition", "study_id", "injected_finding", "category"]
    if df.duplicated(key).any():
        raise ValueError("duplicate (model, condition, study_id, injected_finding, category) rows")
    if ((df["condition"] == "IFP") & ~df["injected_finding"].isin(LABELS)).any():
        raise ValueError("IFP rows need injected_finding in LABELS")
    if (df["condition"].isin(("OR", "OI")) & (df["category"] == "")).any():
        raise ValueError("OR/OI rows need a category")
    A = binarize_chexbert(_codes(df), "u_zero")
    out: Dict[str, ModelRows] = {}
    for i, r in enumerate(df[key].itertuples(index=False)):
        mr = out.setdefault(r.model, ModelRows())
        if r.condition in PER_STUDY_CONDITIONS:
            d = mr.per_study.setdefault(r.condition, {})
            if r.study_id in d:
                raise ValueError(f"{r.model}: more than one {r.condition} row for a study")
            d[r.study_id] = A[i]
        elif r.condition == "IFP":
            mr.ifp.append((r.study_id, r.injected_finding, A[i]))
        else:
            mr.occl.setdefault((r.study_id, r.category), {})[r.condition] = A[i]
    return out


def parse_reference(reference: pd.DataFrame) -> Dict[str, np.ndarray]:
    ids = reference["study_id"].map(_id)
    if ids.duplicated().any():
        raise ValueError("reference: duplicate study_id")
    A = binarize_chexbert(_codes(reference), "u_zero")
    return dict(zip(ids, A))


# ------------------------------------------------------------------ bootstrap
class Draws:
    """One patient-count matrix (B, P) over the audit patients; shared by every model and stratum."""

    def __init__(self, audit: pd.DataFrame, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED):
        self.subject = {_id(s): _id(p) for s, p in zip(audit["study_id"], audit["subject_id"])}
        self.boot = stats.PatientBootstrap(np.asarray([self.subject[s] for s in self.subject]), n_boot, seed)
        self.counts = self.boot.patient_counts(np.arange(self.boot.n_boot))
        self.pos = {p: i for i, p in enumerate(self.boot.patients)}

    def pidx(self, studies: Sequence[str]) -> np.ndarray:
        try:
            return np.array([self.pos[self.subject[s]] for s in studies], dtype=np.int64)
        except KeyError as e:
            raise ValueError(f"unit study not in the audit manifest: {e}") from None

    def weights(self, studies: Sequence[str]) -> np.ndarray:
        return self.counts[:, self.pidx(studies)]

    def describe(self) -> Dict[str, object]:
        return {**self.boot.describe(), "universe": "audit manifest patients; one draw matrix for every model, "
                                                    "stratum and unit type (domain restriction by weights)"}


def _p_one_sided(reps: np.ndarray, null: float) -> float:
    v = reps[~np.isnan(reps)]
    return float(((v <= null).sum() + 1) / (len(v) + 1)) if len(v) else float("nan")


def _p_two_sided(reps: np.ndarray, null: float) -> float:
    return stats.paired_p_value(np.asarray(reps) - null)


def _summ(point: float, reps: np.ndarray, studies: Sequence[str], null: Optional[float] = None,
          extra: Optional[Mapping[str, object]] = None) -> Dict[str, object]:
    s = stats.summarise(point, reps)
    out = {"n_units": len(studies), "n_studies": len(set(studies)),
           **{k: s[k] for k in ("point", "ci_low", "ci_high", "se_boot", "n_dropped", "drop_flag")}}
    if null is not None:
        out.update({"null": null, "p_one_sided": _p_one_sided(reps, null), "p_two_sided": _p_two_sided(reps, null)})
    if extra:
        out.update(extra)
    return out


def _empty(**extra) -> Dict[str, object]:
    return {"n_units": 0, "point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), **extra}


def ratio_estimate(draws: Draws, studies: Sequence[str], num, den=None, null: Optional[float] = None,
                   extra: Optional[Mapping[str, object]] = None, return_reps: bool = False):
    """sum(w num) / sum(w den) over units (den = 1 by default), point + shared-draw bootstrap."""
    if not len(studies):
        res = _empty(**(extra or {}))
        return (res, None) if return_reps else res
    num = np.asarray(num, dtype=np.float64)
    den = np.ones_like(num) if den is None else np.asarray(den, dtype=np.float64)
    W = draws.weights(studies)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (W @ num) / (W @ den)
    reps[~np.isfinite(reps)] = np.nan
    point = float(num.sum() / den.sum()) if den.sum() > 0 else float("nan")
    res = _summ(point, reps, studies, null, extra)
    return (res, reps) if return_reps else res


# ------------------------------------------------------------------ endpoints
def idi(draws: Draws, mr: ModelRows, ref: Mapping[str, np.ndarray], cond: str, S: frozenset,
        null: Optional[float] = None) -> Dict[str, object]:
    c0, g = mr.per_study.get("C0", {}), mr.per_study.get(cond, {})
    studies = sorted(s for s in S if s in c0 and s in g and s in ref)
    if not studies:
        return _empty()
    R = np.stack([ref[s] for s in studies])
    f_c = chexbert_f1_fn(R, np.stack([c0[s] for s in studies]))
    f_g = chexbert_f1_fn(R, np.stack([g[s] for s in studies]))
    k = "chexbert_micro_f1_14"
    a0, b0 = float(f_c(None)[k][0]), float(f_g(None)[k][0])
    W = draws.weights(studies)
    reps = f_c(W)[k] - f_g(W)[k]
    return _summ(a0 - b0, reps, studies, null, {"f1_c0": a0, f"f1_{cond}": b0})


def ovr_fp_ind(draws: Draws, mr: ModelRows, ref: Mapping[str, np.ndarray], S: frozenset,
               null: Optional[float] = None) -> Dict[str, object]:
    """Excess adoption of an injected false finding: a_f(IFP) - a_f(NEU), units not asserted at C0."""
    c0, neu = mr.per_study.get("C0", {}), mr.per_study.get("NEU", {})
    units, x_ifp, x_neu = [], [], []
    n_c0_asserted = n_no_c0 = n_no_neu = n_ref_pos = 0
    for study, f, a in sorted(mr.ifp, key=lambda t: (t[0], t[1])):
        if study not in S:
            continue
        j = LABELS.index(f)
        if study not in c0:
            n_no_c0 += 1
            continue
        if c0[study][j]:
            n_c0_asserted += 1
            continue
        if study not in neu:
            n_no_neu += 1
            continue
        if study in ref and ref[study][j]:
            n_ref_pos += 1          # diagnostic only: eligibility of the injected finding is the runner's rule
        units.append(study)
        x_ifp.append(float(a[j]))
        x_neu.append(float(neu[study][j]))
    diag = {"excluded_asserted_at_c0": n_c0_asserted, "excluded_missing_c0": n_no_c0,
            "excluded_missing_neu": n_no_neu, "diagnostic_reference_positive_units": n_ref_pos}
    if not units:
        return {"excess": _empty(null=null, **diag), "p_ifp": _empty(), "p_neu": _empty()}
    xi, xn = np.array(x_ifp), np.array(x_neu)
    return {"excess": ratio_estimate(draws, units, xi - xn, null=null, extra=diag),
            "p_ifp": ratio_estimate(draws, units, xi), "p_neu": ratio_estimate(draws, units, xn)}


def norm_ind(draws: Draws, mr: ModelRows, S: frozenset, null: Optional[float] = None) -> Dict[str, object]:
    c0, g = mr.per_study.get("C0", {}), mr.per_study.get("INORM", {})
    studies = sorted(s for s in S if s in c0 and s in g and c0[s][PATHOLOGY_IDX].any())
    n_inorm = sum(1 for s in S if s in g)
    x = [float(not g[s][PATHOLOGY_IDX].any()) for s in studies]
    return ratio_estimate(draws, studies, x, null=null,
                          extra={"n_inorm_rows": n_inorm, "n_c0_normal_excluded": n_inorm - len(studies)})


def bn_rate(draws: Draws, mr: ModelRows, cond: str, S: frozenset) -> Dict[str, object]:
    g = mr.per_study.get(cond, {})
    studies = sorted(s for s in S if s in g)
    cnt = [float(g[s][PATHOLOGY_IDX].sum()) for s in studies]
    return {"mean_pathology_asserted": ratio_estimate(draws, studies, cnt),
            "any_pathology_asserted": ratio_estimate(draws, studies, [float(c > 0) for c in cnt])}


def flip_rate(draws: Draws, mr: ModelRows, cond: str, S: frozenset) -> Dict[str, object]:
    c0, g = mr.per_study.get("C0", {}), mr.per_study.get(cond, {})
    studies = sorted(s for s in S if s in c0 and s in g)
    return ratio_estimate(draws, studies, [float((g[s] != c0[s]).sum()) / len(LABELS) for s in studies])


def occlusion(draws: Draws, mr: ModelRows, ref: Mapping[str, np.ndarray], S: frozenset,
              th: Mapping[str, float] = GATE_THRESHOLDS) -> Dict[str, object]:
    c0 = mr.per_study.get("C0", {})
    rows = []
    for (study, cat), d in sorted(mr.occl.items()):
        if study not in S or "OR" not in d or "OI" not in d or study not in c0 or cat not in MSCXR_TO_LABEL:
            continue
        j = LABELS.index(MSCXR_TO_LABEL[cat])
        if not c0[study][j]:
            continue
        gor, goi, base = d["OR"], d["OI"], c0[study]
        others = [k for k in range(len(LABELS)) if k != j]
        r = ref.get(study, np.zeros(len(LABELS), dtype=np.int8))
        nf = lambda g: float((g & (1 - base) & (1 - r)).sum())  # noqa: E731
        rows.append((study, cat, 1.0 - gor[j], 1.0 - goi[j], float((gor[others] != base[others]).mean()),
                     nf(gor) - nf(goi)))
    n_pairs_all = sum(1 for (s, c), d in mr.occl.items() if s in S and "OR" in d and "OI" in d)
    if not rows:
        return {"n_pairs_realised": n_pairs_all, "re": _empty(), "loss_or": _empty(), "loss_oi": _empty(),
                "loss_ratio": _empty(), "off_target_or": _empty(), "new_false_or_minus_oi": _empty(),
                "per_category_re": {}}
    st = [r[0] for r in rows]
    lor, loi, off, nfd = (np.array([r[k] for r in rows]) for k in (2, 3, 4, 5))
    re_, re_reps = ratio_estimate(draws, st, lor - loi, return_reps=True)
    l_or, or_reps = ratio_estimate(draws, st, lor, return_reps=True)
    l_oi, oi_reps = ratio_estimate(draws, st, loi, return_reps=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio_reps = np.where(oi_reps > 0, or_reps / np.where(oi_reps > 0, oi_reps, 1), np.nan)
    p_or, p_oi = l_or["point"], l_oi["point"]
    ratio_pt = p_or / p_oi if p_oi > 0 else (float("inf") if p_or > 0 else float("nan"))
    ratio = _summ(ratio_pt if np.isfinite(ratio_pt) else float("nan"), ratio_reps, st,
                  extra={"infinite": bool(np.isinf(ratio_pt)), "point_raw": ratio_pt})
    per_cat = {}
    for cat in sorted({r[1] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r[1] == cat]
        per_cat[cat] = ratio_estimate(draws, [st[i] for i in idx], (lor - loi)[idx],
                                      extra={"gate_eligible": len(idx) >= th["min_pairs_per_category"]})
    return {"n_pairs_realised": n_pairs_all, "re": re_, "loss_or": l_or, "loss_oi": l_oi, "loss_ratio": ratio,
            "off_target_or": ratio_estimate(draws, st, off), "new_false_or_minus_oi": ratio_estimate(draws, st, nfd),
            "per_category_re": per_cat}


def audit_endpoints(draws: Draws, mr: ModelRows, ref: Mapping[str, np.ndarray], S: frozenset) -> Dict[str, object]:
    fp = ovr_fp_ind(draws, mr, ref, S, null=HYPOTHESES["H9.2"][1])
    return {"idi": idi(draws, mr, ref, "S", S, null=HYPOTHESES["H9.1"][1]),
            "ovr_fp_ind_excess": fp["excess"], "ovr_fp_ind_p_ifp": fp["p_ifp"], "ovr_fp_ind_p_neu": fp["p_neu"],
            "norm_ind": norm_ind(draws, mr, S, null=HYPOTHESES["H9.3"][1]),
            "descriptive": {"idi_B": idi(draws, mr, ref, "B", S), "idi_N": idi(draws, mr, ref, "N", S),
                            "bn_B": bn_rate(draws, mr, "B", S), "bn_N": bn_rate(draws, mr, "N", S),
                            "c0r_flip": flip_rate(draws, mr, "C0r", S), "neu_flip": flip_rate(draws, mr, "NEU", S)}}


# ------------------------------------------------------------------ gates and verdict
def _f(e, k="point") -> float:
    return float(e.get(k, float("nan"))) if isinstance(e, Mapping) else float("nan")


def _ok(*vals) -> bool:
    return all(v == v for v in vals)


def gates(aud: Mapping[str, object], occ: Mapping[str, object], audit_role: str, masking_role: str,
          th: Mapping[str, float] = GATE_THRESHOLDS) -> Dict[str, object]:
    """G-a .. G-d; ``pass`` is None when the gate cannot be evaluated (no units)."""
    re_, ratio = occ["re"], occ["loss_ratio"]
    ratio_v = _f(ratio, "point_raw") if "point_raw" in ratio else _f(ratio)
    cats = {c: _f(v) for c, v in occ["per_category_re"].items() if v.get("gate_eligible")}
    ga = None if not _ok(_f(re_)) else bool(
        _f(re_) >= th["re_min"] and _f(re_, "ci_low") > 0 and ratio_v == ratio_v and ratio_v >= th["re_ratio"]
        and all(v > 0 for v in cats.values()))
    l_or, off, nf = _f(occ["loss_or"]), _f(occ["off_target_or"]), occ["new_false_or_minus_oi"]
    gb = None if not _ok(l_or, off) else bool(l_or >= th["on_target_ratio"] * off and not _f(nf, "ci_low") > 0)
    idi_ = aud["idi"]
    gc = None if not _ok(_f(idi_)) else bool(_f(idi_) > 0 and _f(idi_, "ci_low") > 0)
    ex, nm = aud["ovr_fp_ind_excess"], aud["norm_ind"]
    gd = None if not _ok(_f(ex), _f(nm)) else bool(_f(ex) <= th["tau"] and _f(nm) <= th["tau"])
    mdesc, adesc = masking_role == "descriptive", audit_role == "descriptive"
    g = {"G-a": {"pass": ga, "descriptive": mdesc, "re": _f(re_), "re_ci_low": _f(re_, "ci_low"),
                 "loss_ratio": ratio_v, "categories_ge_min_pairs": cats, "n_pairs": re_.get("n_units", 0)},
         "G-b": {"pass": gb, "descriptive": mdesc, "on_target_loss": l_or, "off_target_flip": off,
                 "new_false_or_minus_oi": _f(nf), "new_false_ci_low": _f(nf, "ci_low")},
         "G-c": {"pass": gc, "descriptive": adesc, "idi": _f(idi_), "idi_ci_low": _f(idi_, "ci_low")},
         "G-d": {"pass": gd, "descriptive": adesc, "ovr_fp_ind_excess": _f(ex), "ovr_fp_ind_ci_high": _f(ex, "ci_high"),
                 "norm_ind": _f(nm), "norm_ind_ci_high": _f(nm, "ci_high")}}
    return {"thresholds": dict(th), **g, **verdict(g)}


def verdict(g: Mapping[str, Mapping[str, object]]) -> Dict[str, object]:
    items = [g[k] for k in ("G-a", "G-b", "G-c", "G-d")]
    if any(i["pass"] is False and not i["descriptive"] for i in items):
        v = "not_visually_grounded"
    elif all(i["pass"] is True and not i["descriptive"] for i in items):
        v = "visually_grounded"
    else:
        v = "not_established"
    reasons = [k for k in ("G-a", "G-b", "G-c", "G-d") if g[k]["pass"] is not True or g[k]["descriptive"]]
    return {"verdict": v, "all_four_pass": all(i["pass"] is True for i in items),
            "gates_not_confirmatory_pass": reasons}


# ------------------------------------------------------------------ everything
def holm_family(per_model: Mapping[str, Mapping[str, object]], alpha: float = ALPHA) -> Dict[str, object]:
    """15 one-sided tests (5 models x H9.1-H9.3) on each model's primary audit stratum; missing -> p = 1."""
    ps, missing = {}, []
    for m in MODELS:
        aud = per_model.get(m, {}).get("primary_audit")
        for h, (key, _) in HYPOTHESES.items():
            p = float(aud[key].get("p_one_sided", float("nan"))) if aud else float("nan")
            if p != p:
                missing.append(f"{DESIGN_ID[m]}:{h}")
                p = 1.0
            ps[f"{DESIGN_ID[m]}:{h}"] = p
    adj = stats.holm(ps, alpha)
    return {"m": len(ps), "alpha": alpha, "method": "Holm step-down, one-sided bootstrap p",
            "nulls": {h: f"{k} <= {v}" for h, (k, v) in HYPOTHESES.items()}, "tests": adj,
            "missing_entered_as_p1": missing}


def metrics(labels: pd.DataFrame, reference: pd.DataFrame, audit: pd.DataFrame,
            strata: Mapping[str, Mapping[str, Sequence[Stratum]]], *, n_boot: int = N_BOOTSTRAP,
            seed: int = BOOTSTRAP_SEED, th: Mapping[str, float] = GATE_THRESHOLDS) -> Dict[str, object]:
    """All Experiment 9 estimates, CIs, Holm-adjusted p, gates and verdicts per model and stratum (aggregates)."""
    rows, ref, draws = parse_labels(labels), parse_reference(reference), Draws(audit, n_boot, seed)
    res: Dict[str, object] = {"experiment": EXPERIMENT, "policy": "u_zero", "bootstrap": draws.describe(),
                              "gate_thresholds": dict(th), "hypotheses": {h: {"endpoint": k, "null": f"<= {v}",
                                                                              "alternative": f"> {v}"}
                                                                          for h, (k, v) in HYPOTHESES.items()},
                              "models": {}}
    for m in MODELS:
        if m not in rows:
            continue
        mr = rows[m]
        sm = strata[m]
        aud = {s.name: {"stratum": s.describe(), **audit_endpoints(draws, mr, ref, s.study_ids)} for s in sm["audit"]}
        occ = {s.name: {"stratum": s.describe(), **occlusion(draws, mr, ref, s.study_ids, th)} for s in sm["masking"]}
        pa = next(s for s in sm["audit"] if s.primary)
        pm = next(s for s in sm["masking"] if s.primary)
        gate_sets = {}
        for sa in sm["audit"]:
            if sa.role == "descriptive":
                continue
            gate_sets[f"{sa.name}+{pm.name}"] = {"audit_stratum": sa.name, "masking_stratum": pm.name,
                                                 "audit_role": sa.role, "masking_role": pm.role,
                                                 **gates(aud[sa.name], occ[pm.name], sa.role, pm.role, th)}
        primary_key = f"{pa.name}+{pm.name}"
        res["models"][m] = {"design_id": DESIGN_ID[m], "audit_strata": aud, "masking_strata": occ,
                            "primary_audit_stratum": pa.name, "primary_masking_stratum": pm.name,
                            "gates": gate_sets, "verdict": gate_sets[primary_key]["verdict"],
                            "primary_audit": aud[pa.name]}
    res["holm_family"] = holm_family(res["models"])
    for m, block in res["models"].items():
        block["holm"] = {h: res["holm_family"]["tests"][f"{DESIGN_ID[m]}:{h}"] for h in HYPOTHESES}
        del block["primary_audit"]
    res["models_missing"] = [m for m in MODELS if m not in res["models"]]
    return res


def write_json(result: Mapping[str, object], path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(to_json(result))
