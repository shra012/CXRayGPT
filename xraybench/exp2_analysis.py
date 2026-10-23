"""Experiment 2 Phase 7 analyses: one guarded ``evaluate`` access per analysis (DESIGN.md 3-6, 9.4).

``scripts/evaluate_predictions.py analysis --spec <json> --split test --test-run --reason "..."``
runs one of the two frozen analyses of ``ANALYSIS_FREEZE.json`` (planned accesses 52 and 53):

* ``kind = "classification"`` (P-cls + classification family): every classification row (seed-
  averaged, frozen val params), the co-primary **P-cls** (G1-cls − C1, macro-AUROC-9, two-sided
  α = 0.025, 97.5% decision interval + 95% CI), its data-matched sensitivity contrast (G1-cls −
  C1-40), the classification Holm family (macro-AUROC-9, α = 0.05), the P-cls per-label AUROC-9
  family, and the protocol sensitivity analyses of P-cls (S1 radiologist labels, S2(a)/(b),
  U-Ones, Youden-J thresholds).
* ``kind = "report"`` (P-rep + report + external families): every report row, the co-primary
  **P-rep** (G1 − G0b, CheXbert micro-F1-14 vs ``target_original`` labels, U-Zero), its
  sensitivity analyses (``report_target`` reference, U-Ones), the report Holm family, the
  external-reference family, the P-rep per-label family, and the two families that span both
  analyses, from the aggregate results JSON of the classification analysis (``joint_with``):
  the secondary-metric family of the primary pairs and the secondary ablation family.

Every paired contrast uses the patient cluster bootstrap on identical studies and draws
(B = 2000, seed 20261015), seed-averaged; per-seed Δs (seed s vs seed s) feed the credit rule
(DESIGN 5). Inputs are validated (files, sha256, model ids, seeds, study coverage by ID) **before**
the access is logged; nothing is computed from test labels or predictions before the guard.
Output: one results JSON (aggregates only) plus one ``runs.jsonl`` record. ``--split val`` runs the
same code on val (Phase 7 preflight; no access)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import LABELS, PRIMARY_LABELS, RAW_LABEL_COLUMNS
from . import report_metrics as R
from . import stats as S

SPEC_VERSION = 1
KINDS = ("classification", "report")
CLS_ENDPOINT = "macro_auroc_9"
REP_ENDPOINT = "chexbert_micro_f1_14"
PCLS_SECONDARY = ("macro_auroc_14", "macro_auprc_9", "macro_f1_9", "macro_ece_9", "macro_brier_9")
PREP_SECONDARY = ("chexbert_macro_f1_14", "chexbert_micro_f1_5", "chexbert_macro_f1_5", "radgraph_f1", "green")
CLS_ABLATION_SECONDARY = ("macro_auprc_9", "macro_ece_9")
REP_ABLATION_SECONDARY = ("radgraph_f1",)
LOWER_IS_BETTER = {"macro_ece_9", "macro_ece_14", "macro_brier_9", "macro_brier_14"}
NF, SD = "No Finding", "Support Devices"
PATHOLOGY = [n for n in LABELS if n not in (NF, SD)]


class AnalysisSpecError(ValueError):
    pass


# ------------------------------------------------------------------ helpers
def _sha256(path) -> str:
    from .evaluate import sha256_file

    return sha256_file(path)


def _strip(obj):
    """Drop bootstrap replicate arrays before writing JSON."""
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k != "replicates"}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _ids_and_seeds(path, cols=("study_id", "model_id", "seed", "split")) -> pd.DataFrame:
    head = pd.read_csv(path, nrows=0).columns
    use = [c for c in cols if c in head]
    return pd.read_csv(path, usecols=use)


def _check_file(path, *, expect_model: Optional[str], expect_seeds: Optional[Sequence[int]], split: str,
                pop_ids: np.ndarray, what: str) -> Dict[str, object]:
    """Pre-access structural check of a per-study file (ID columns only)."""
    p = Path(path)
    if not p.exists():
        raise AnalysisSpecError(f"{what}: missing file {p}")
    df = _ids_and_seeds(p)
    for c in ("study_id", "model_id", "seed"):
        if c not in df.columns:
            raise AnalysisSpecError(f"{what}: column {c} missing")
    mids = df["model_id"].dropna().unique()
    if len(mids) != 1 or (expect_model is not None and str(mids[0]) != expect_model):
        raise AnalysisSpecError(f"{what}: model_id {list(mids)[:3]} != expected {expect_model!r}")
    if "split" in df.columns and set(df["split"].astype(str)) != {split}:
        raise AnalysisSpecError(f"{what}: rows of another split")
    seeds = sorted(int(s) for s in df["seed"].unique())
    if expect_seeds is not None and seeds != sorted(int(s) for s in expect_seeds):
        raise AnalysisSpecError(f"{what}: seeds {seeds} != expected {sorted(expect_seeds)}")
    for s_, g in df.groupby("seed"):
        ids = g["study_id"].to_numpy(dtype=np.int64)
        if pd.Index(ids).duplicated().any():
            raise AnalysisSpecError(f"{what}: duplicate study ids (seed {s_})")
        if not np.isin(pop_ids, ids).all():
            raise AnalysisSpecError(f"{what}: seed {s_} lacks {int((~np.isin(pop_ids, ids)).sum())} studies")
    return {"path": str(p), "sha256": _sha256(p), "model_id": str(mids[0]), "seeds": seeds}


def _check_ref(path, pop_ids: np.ndarray, what: str) -> Dict[str, object]:
    p = Path(path)
    if not p.exists():
        raise AnalysisSpecError(f"{what}: missing file {p}")
    ids = pd.read_csv(p, usecols=["study_id"])["study_id"].to_numpy(dtype=np.int64)
    if not np.isin(pop_ids, ids).all():
        raise AnalysisSpecError(f"{what}: lacks {int((~np.isin(pop_ids, ids)).sum())} studies")
    return {"path": str(p), "sha256": _sha256(p)}


def holm_block(pvals: Mapping[str, float], alpha: float = 0.05) -> Dict[str, object]:
    if not pvals:
        return {}
    return {"alpha": alpha, "m": len(pvals), "tests": S.holm(dict(pvals), alpha=alpha)}


def per_seed_delta(fa: Mapping[int, Callable], fb: Mapping[int, Callable], n: int, keys: Sequence[str]
                   ) -> Optional[Dict[str, Dict[str, float]]]:
    """Seed-matched point Δ (seed s of B minus seed s of A) for ``keys``; None without common seeds."""
    common = sorted(set(fa) & set(fb))
    if not common or len(fa) != len(fb):
        return None
    out = {}
    for s_ in common:
        pa, pb = S._point(fa[s_], n), S._point(fb[s_], n)
        out[str(s_)] = {k: pb[k] - pa[k] for k in keys if k in pa and k in pb}
    return out


def contrast_summary(paired: Mapping[str, Mapping[str, object]], endpoint: str, *, seed_deltas, mdd: Optional[float],
                     alpha_decision: float = 0.05, decision_level: Optional[float] = None) -> Dict[str, object]:
    """Endpoint Δ, CI(s), p, seed-sign check and the MDD-based 'not detectable' flag (protocol 6)."""
    d = paired[endpoint]["delta"]
    out = {"endpoint": endpoint, "a": _strip(paired[endpoint]["a"]), "b": _strip(paired[endpoint]["b"]),
           "delta": _strip(d), "p_value": d["p_value"]}
    lo, hi = d["ci_low"], d["ci_high"]
    if decision_level is not None:
        lo, hi = S.percentile_ci(d["replicates"], decision_level)
        out["decision_interval"] = {"level": decision_level, "ci_low": lo, "ci_high": hi}
    if seed_deltas is not None:
        vals = [v[endpoint] for v in seed_deltas.values()]
        out["per_seed_delta"] = {s_: v[endpoint] for s_, v in seed_deltas.items()}
        out["all_seeds_positive"] = bool(all(v > 0 for v in vals))
        out["all_seeds_negative"] = bool(all(v < 0 for v in vals))
    includes_zero = bool(lo <= 0 <= hi)
    out["interval_includes_zero"] = includes_zero
    out["mdd"] = mdd
    out["not_detectable"] = bool(includes_zero and mdd is not None and abs(d["point"]) < mdd)
    return out


def credit(summary: Dict[str, object], p_holm: Optional[float]) -> Dict[str, object]:
    """DESIGN 5: credited iff Holm p < 0.05, the 95% CI excludes 0 on the benefit side (Δ > 0) and all
    three seed-wise Δs are positive. Otherwise 'not detectable' (CI includes 0 and |Δ| < MDD) or not
    credited."""
    d = summary["delta"]
    c1 = p_holm is not None and p_holm < 0.05
    c2 = d["ci_low"] > 0
    c3 = bool(summary.get("all_seeds_positive"))
    if c1 and c2 and c3:
        status = "credited"
    elif summary.get("not_detectable"):
        status = "not detectable at this sample size"
    elif p_holm is not None and p_holm < 0.05 and d["ci_high"] < 0 and summary.get("all_seeds_negative"):
        status = "not credited: significant decrease"
    else:
        status = "not credited"
    return {"holm_p_lt_0.05": bool(c1), "ci95_excludes_0_benefit": bool(c2), "all_seed_deltas_positive": c3,
            "status": status}


def primary_decision(summary: Dict[str, object], alpha: float) -> str:
    p, pt = summary["p_value"], summary["delta"]["point"]
    if p < alpha:
        return "superior" if pt > 0 else "inferior"
    return "not detectable at this sample size" if summary.get("not_detectable") else "no significant difference"


# ------------------------------------------------------------------ spec validation (pre-access)
def load_spec(path) -> Dict[str, object]:
    spec = json.loads(Path(path).read_text())
    if spec.get("spec_version") != SPEC_VERSION or spec.get("kind") not in KINDS:
        raise AnalysisSpecError("unknown analysis spec version or kind")
    return spec


def validate(spec: Mapping[str, object], split: str, manifest: pd.DataFrame, study_ids=None) -> Dict[str, object]:
    """Structural checks of every input before the access is logged (IDs, model ids, seeds, sha256)."""
    from .evaluate import select_population

    if spec.get("split") != split:
        raise AnalysisSpecError(f"spec is for split {spec.get('split')!r}, not {split!r}")
    pop, _ = select_population(manifest, split, study_ids=study_ids)
    pop_ids = pop["study_id"].to_numpy(dtype=np.int64)
    inputs: Dict[str, str] = {}
    files: Dict[str, object] = {}
    rows = spec["rows"]
    if spec["kind"] == "classification":
        for row, r in rows.items():
            info = _check_file(r["predictions"], expect_model=row, expect_seeds=r.get("seeds"), split=split,
                               pop_ids=pop_ids, what=f"{row} predictions")
            pp = Path(r["params"])
            if not pp.exists():
                raise AnalysisSpecError(f"{row}: params file missing")
            par = json.loads(pp.read_text())
            psha = _sha256(pp)
            if r.get("params_sha256") and psha != r["params_sha256"]:
                raise AnalysisSpecError(f"{row}: params sha256 differs from the frozen value")
            if par.get("model_id") not in (None, row):
                raise AnalysisSpecError(f"{row}: params are for {par.get('model_id')!r}")
            missing = [s_ for s_ in info["seeds"] if str(s_) not in par["seeds"]]
            if missing:
                raise AnalysisSpecError(f"{row}: no frozen params for seeds {missing}")
            files[row] = {"predictions": info, "params": {"path": str(pp), "sha256": psha}}
            inputs[r["predictions"]], inputs[r["params"]] = info["sha256"], psha
        s1 = spec.get("s1")
        if s1:
            p = Path(s1["radiologist_labels"])
            if not p.exists():
                raise AnalysisSpecError("S1 radiologist label file missing")
            raw_cols = list(pd.read_csv(p, nrows=0).columns)
            renamed = {s1.get("rename", {}).get(c, c) for c in raw_cols}
            if not set(LABELS) <= renamed or "study_id" not in raw_cols:
                raise AnalysisSpecError("S1 radiologist label file lacks label columns")
            inputs[str(p)] = _sha256(p)
        s2b = spec.get("s2b")
        if s2b:
            p = Path(s2b["characterisation"])
            if not p.exists() or not {"study_id", "category"} <= set(pd.read_csv(p, nrows=0).columns):
                raise AnalysisSpecError("S2(b) characterisation file missing or malformed")
            inputs[str(p)] = _sha256(p)
    else:
        files["ref_labels"] = _check_ref(spec["ref_labels"], pop_ids, "reference labels")
        inputs[spec["ref_labels"]] = files["ref_labels"]["sha256"]
        for name, path in (spec.get("ref_labels_sensitivity") or {}).items():
            files[f"ref_{name}"] = _check_ref(path, pop_ids, f"sensitivity reference {name}")
            inputs[path] = files[f"ref_{name}"]["sha256"]
        for row, r in rows.items():
            info = _check_file(r["labels"], expect_model=r.get("model_id"), expect_seeds=r.get("seeds"), split=split,
                               pop_ids=pop_ids, what=f"{row} labels")
            files[row] = {"labels": info}
            inputs[r["labels"]] = info["sha256"]
            for kind in ("radgraph", "green"):
                if r.get(kind):
                    si = _check_file(r[kind], expect_model=info["model_id"], expect_seeds=info["seeds"], split=split,
                                     pop_ids=pop_ids, what=f"{row} {kind}")
                    files[row][kind] = si
                    inputs[r[kind]] = si["sha256"]
        gsub = spec.get("green_subset")
        if gsub:
            from .evaluate import load_study_list

            sub_ids, sub_sha = load_study_list(gsub["study_list"], checksums_path=gsub["checksums"])
            sub_ids = np.asarray(sub_ids, dtype=np.int64)
            if not np.isin(sub_ids, pop_ids).all():
                raise AnalysisSpecError("GREEN subset lists studies outside the evaluated population")
            files["green_subset"] = {"study_list": {"path": gsub["study_list"], "sha256": sub_sha,
                                                    "n_studies": int(len(sub_ids))}}
            inputs[gsub["study_list"]] = sub_sha
            for row, path in gsub["rows"].items():
                if row not in rows:
                    raise AnalysisSpecError(f"GREEN subset row {row!r} is not a report row")
                si = _check_file(path, expect_model=files[row]["labels"]["model_id"],
                                 expect_seeds=files[row]["labels"]["seeds"], split=split, pop_ids=sub_ids,
                                 what=f"{row} green (subset)")
                files["green_subset"][row] = si
                inputs[path] = si["sha256"]
        jw = spec.get("joint_with")
        if jw:
            p = Path(jw["results"])
            if not p.exists():
                raise AnalysisSpecError("joint_with: classification results JSON missing")
            res = json.loads(p.read_text())
            if res.get("analysis_id") != jw.get("analysis_id") or res.get("population", {}).get("split") != split:
                raise AnalysisSpecError("joint_with: results JSON is for another analysis or split")
            inputs[str(p)] = _sha256(p)
    contrasts = [spec["primary"], *spec.get("contrasts", []), *spec.get("primary_sensitivity_contrasts", []),
                 *[c for fam in (spec.get("families") or {}).values() for c in fam]]
    for c in contrasts:
        for k in ("a", "b"):
            if c[k] not in rows:
                raise AnalysisSpecError(f"contrast {c.get('id')}: unknown row {c[k]!r}")
    return {"files": files, "inputs": inputs, "n_population": int(len(pop_ids))}


# ------------------------------------------------------------------ classification
class _Cls:
    def __init__(self, Y, P: Mapping[str, Mapping[int, np.ndarray]], params: Mapping[str, dict]):
        from .evaluate import _variant_fns

        self.Y, self.P, self.params = Y, P, params
        self._vf = _variant_fns

    def fns(self, row: str, Y=None, wrap: Optional[Callable] = None) -> Dict[int, Callable]:
        params = self.params[row]
        variant = "calibrated" if params["calibration_method"] != "none" else "uncalibrated"
        Y = self.Y if Y is None else Y
        f = self._vf(Y, self.P[row], params, variant)
        return {s_: (wrap(g) if wrap else g) for s_, g in f.items()}

    def subset(self, mask: np.ndarray, Y_sub: np.ndarray) -> "_Cls":
        return _Cls(Y_sub, {r: {s_: P[mask] for s_, P in per.items()} for r, per in self.P.items()}, self.params)


def _with_extra_macros(eligible: Optional[Sequence[str]] = None) -> Callable:
    """Adds macro F1-9 at the Youden thresholds and (S1) the macro-AUROC over eligible labels."""
    def wrap(f):
        def g(W=None):
            out = dict(f(W))
            out["macro_f1_9_youden"] = np.mean(np.stack([out[f"f1@youden/{n}"] for n in PRIMARY_LABELS]), axis=0)
            if eligible:
                out["macro_auroc_s1_eligible"] = np.mean(np.stack([out[f"auroc/{n}"] for n in eligible]), axis=0)
            return out
        return g
    return wrap


def _paired_cls(cls: _Cls, a: str, b: str, boot, *, Y=None, wrap=None, keep=False, mdd=None, decision_level=None,
                endpoint=CLS_ENDPOINT):
    fa, fb = cls.fns(a, Y, wrap), cls.fns(b, Y, wrap)
    n = len(cls.Y if Y is None else Y)
    paired = S.paired_bootstrap(S.seed_average_fn(list(fa.values())), S.seed_average_fn(list(fb.values())), boot,
                                keep_replicates=keep or decision_level is not None)
    sd = per_seed_delta(fa, fb, n, [endpoint, *PCLS_SECONDARY, *CLS_ABLATION_SECONDARY])
    summ = contrast_summary(paired, endpoint, seed_deltas=sd, mdd=mdd, decision_level=decision_level)
    return {"a": a, "b": b, "delta": "b - a", "summary": summ, "paired": _strip(paired), "per_seed_delta_all": sd}


def run_classification(spec, pop, Y, manifest, split, boot) -> Dict[str, object]:
    from .evaluate import classification_results, load_classification_predictions, population_summary, reference_labels

    sid = pop["subject_id"].to_numpy()
    P, params, coverage = {}, {}, {}
    for row, r in spec["rows"].items():
        params[row] = json.loads(Path(r["params"]).read_text())
        mid, P[row], coverage[row] = load_classification_predictions(r["predictions"], pop, split, manifest)
        if mid != row:
            raise AnalysisSpecError(f"{row}: predictions are for {mid!r}")
    cls = _Cls(Y, P, params)
    out: Dict[str, object] = {"population_summary": population_summary(pop, Y), "rows": {}}
    for row in spec["rows"]:
        res = classification_results(Y, sid, P[row], params[row], boot=boot)
        res["coverage"] = coverage[row]
        res["params_sha256"] = params[row].get("sha256")
        out["rows"][row] = res
    pr = spec["primary"]
    prim = _paired_cls(cls, pr["a"], pr["b"], boot, mdd=pr.get("mdd"), decision_level=1 - pr["alpha"])
    prim.update(id=pr["id"], alpha=pr["alpha"], decision=primary_decision(prim["summary"], pr["alpha"]))
    prim["secondary_p_values"] = {m: prim["paired"][m]["delta"]["p_value"] for m in PCLS_SECONDARY}
    prim["per_label"] = {"auroc_9": holm_block({n: prim["paired"][f"auroc/{n}"]["delta"]["p_value"]
                                                for n in PRIMARY_LABELS}),
                         "auroc_14_descriptive": {n: prim["paired"][f"auroc/{n}"]["delta"] for n in LABELS}}
    out["primary"] = prim
    out["primary_sensitivity_contrasts"] = {}
    for c in spec.get("primary_sensitivity_contrasts", []):
        r = _paired_cls(cls, c["a"], c["b"], boot, mdd=c.get("mdd"), decision_level=1 - pr["alpha"])
        r.update(id=c["id"], note=c.get("note"))
        out["primary_sensitivity_contrasts"][c["id"]] = r
    fam: Dict[str, object] = {}
    for c in spec.get("contrasts", []):
        r = _paired_cls(cls, c["a"], c["b"], boot, mdd=c.get("mdd"))
        r.update(id=c["id"], isolates=c.get("isolates"), component=c.get("component"))
        r["ablation_secondary_p_values"] = {m: r["paired"][m]["delta"]["p_value"] for m in CLS_ABLATION_SECONDARY}
        fam[c["id"]] = r
    holm = holm_block({k: v["summary"]["p_value"] for k, v in fam.items()})
    for k, v in fam.items():
        v["holm"] = holm["tests"][k] if holm else None
        v["credit"] = credit(v["summary"], v["holm"]["p_holm"] if v["holm"] else None)
    out["family"] = {"name": spec.get("family_name", "classification"), "endpoint": CLS_ENDPOINT, "holm": holm,
                     "contrasts": fam}
    out["sensitivity"] = _cls_sensitivity(spec, cls, pop, Y, manifest, split, pr)
    return out


def _guarded(name: str, fn: Callable[[], Dict[str, object]]) -> Dict[str, object]:
    """Sensitivity analyses are descriptive: an error is recorded instead of aborting the access."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}", "analysis": name}


def _cls_sensitivity(spec, cls: _Cls, pop, Y, manifest, split, pr) -> Dict[str, object]:
    from .evaluate import reference_labels

    a, b = pr["a"], pr["b"]
    sid = pop["subject_id"].to_numpy()
    out: Dict[str, object] = {}

    def youden():
        boot = S.PatientBootstrap(sid, spec["n_boot"], spec["boot_seed"])
        r = _paired_cls(cls, a, b, boot, wrap=_with_extra_macros(), endpoint="macro_f1_9_youden")
        return {"note": "Youden-J thresholds (val-fit, frozen) instead of F1-max", **r}

    def u_ones():
        Yu = reference_labels(pop, "u_ones")
        boot = S.PatientBootstrap(sid, spec["n_boot"], spec["boot_seed"])
        return {"note": "U-Ones reference (-1 -> 1), frozen params", **_paired_cls(cls, a, b, boot, Y=Yu)}

    def s2(which: str):
        raw_blank = pop[list(RAW_LABEL_COLUMNS)].isna().all(axis=1).to_numpy()
        excl = raw_blank.copy()
        info = {"all_blank_in_population": int(raw_blank.sum())}
        if which == "b":
            ch = pd.read_csv(spec["s2b"]["characterisation"], usecols=["study_id", "category"])
            cat = dict(zip(ch["study_id"].astype(np.int64), ch["category"].astype(str)))
            ids = pop["study_id"].to_numpy(dtype=np.int64)
            keep_cat = spec["s2b"].get("keep_category", "a_normal")
            normal = np.array([cat.get(int(s_)) == keep_cat for s_ in ids])
            info["all_blank_without_category"] = int(sum(1 for s_, bl in zip(ids, raw_blank) if bl and int(s_) not in cat))
            excl = raw_blank & ~normal
        mask = ~excl
        info["excluded"] = int(excl.sum())
        sub = cls.subset(mask, Y[mask])
        boot = S.PatientBootstrap(sid[mask], spec["n_boot"], spec["boot_seed"])
        return {"note": f"S2({which})", **info, "n_studies": int(mask.sum()),
                "n_patients": int(len(np.unique(sid[mask]))), **_paired_cls(sub, a, b, boot)}

    out["youden"] = _guarded("youden", youden)
    out["u_ones"] = _guarded("u_ones", u_ones)
    out["s2a"] = _guarded("s2a", lambda: s2("a"))
    if spec.get("s2b"):
        out["s2b"] = _guarded("s2b", lambda: s2("b"))
    if spec.get("s1"):
        out["s1"] = _guarded("s1", lambda: _s1(spec, cls, pop, Y, a, b))
    return out


def _s1(spec, cls: _Cls, pop, Y, a, b) -> Dict[str, object]:
    """S1 (protocol 4.1): radiologist report-text labels on the condition-B test studies in the
    radiologist file, minus internally contradictory rows; both references on the same studies."""
    s1 = spec["s1"]
    rad = pd.read_csv(s1["radiologist_labels"]).rename(columns=s1.get("rename", {}))
    rad["study_id"] = rad["study_id"].astype(np.int64)
    contradictory = rad[(rad[NF] == 1) & (rad[PATHOLOGY] == 1).any(axis=1)]["study_id"].tolist()
    listed = sorted(int(x) for x in s1.get("exclude_studies", []))
    excl = set(contradictory) | set(listed)
    rad = rad[~rad["study_id"].isin(excl)].set_index("study_id")
    ids = pop["study_id"].to_numpy(dtype=np.int64)
    mask = np.isin(ids, rad.index.to_numpy())
    Yr = (rad.loc[ids[mask], list(LABELS)].to_numpy(dtype=np.float64) == 1).astype(np.int8)
    pos = {n: int(Yr[:, j].sum()) for j, n in enumerate(LABELS)}
    eligible = [n for n in PRIMARY_LABELS if pos[n] >= int(s1.get("min_positives", 30))]
    sub_r = cls.subset(mask, Yr)
    sub_c = cls.subset(mask, Y[mask])
    sid = pop["subject_id"].to_numpy()[mask]
    wrap = _with_extra_macros(eligible)
    out = {"n_studies": int(mask.sum()), "n_patients": int(len(np.unique(sid))),
           "excluded_contradictory": sorted(int(x) for x in contradictory),
           "excluded_listed_match": sorted(int(x) for x in contradictory) == listed,
           "positives_per_label": pos, "eligible_primary_labels": eligible,
           "note": "per-label metrics only where >= 30 S1 positives; others descriptive"}
    for name, sub in (("radiologist", sub_r), ("chexpert_same_studies", sub_c)):
        boot = S.PatientBootstrap(sid, spec["n_boot"], spec["boot_seed"])
        out[name] = _paired_cls(sub, a, b, boot, wrap=wrap)
    return out


# ------------------------------------------------------------------ report
class _Rep:
    def __init__(self, ref, gens, extras):
        self.ref, self.gens, self.extras = ref, gens, extras    # extras: {row: {kind: {seed: cols}}}

    def fns(self, row: str, pol: str, kinds: Sequence[str], ref=None) -> Dict[int, Callable]:
        ref = self.ref if ref is None else ref
        out = {}
        for s_, g in self.gens[row].items():
            extra = [R.per_study_mean_fns(self.extras[row][k][s_]) for k in kinds]
            out[s_] = R.combine_fns(R.chexbert_metric_fns(ref, g)[pol], *extra)
        return out

    def kinds(self, *rows) -> List[str]:
        return [k for k in ("radgraph", "green") if all(k in self.extras[r] for r in rows)]


def _paired_rep(rep: _Rep, a: str, b: str, boot, *, pol="u_zero", ref=None, kinds=None, mdd=None,
                decision_level=None) -> Dict[str, object]:
    kinds = rep.kinds(a, b) if kinds is None else kinds
    fa, fb = rep.fns(a, pol, kinds, ref), rep.fns(b, pol, kinds, ref)
    n = len(rep.ref if ref is None else ref)
    paired = S.paired_bootstrap(S.seed_average_fn(list(fa.values())), S.seed_average_fn(list(fb.values())), boot,
                                keep_replicates=decision_level is not None)
    sd = per_seed_delta(fa, fb, n, [REP_ENDPOINT, *PREP_SECONDARY, "green_matched", "green_sig_total"])
    summ = contrast_summary(paired, REP_ENDPOINT, seed_deltas=sd, mdd=mdd, decision_level=decision_level)
    return {"a": a, "b": b, "delta": "b - a", "policy": pol, "per_study_scores": list(kinds), "summary": summ,
            "paired": _strip(paired), "per_seed_delta_all": sd}


def run_report(spec, pop, manifest, split, boot) -> Dict[str, object]:
    from .evaluate import load_label_file, load_score_file, report_results

    sid = pop["subject_id"].to_numpy()
    ref = load_label_file(spec["ref_labels"], pop, split, manifest, per_seed=False)
    sens_refs = {k: load_label_file(p, pop, split, manifest, per_seed=False)
                 for k, p in (spec.get("ref_labels_sensitivity") or {}).items()}
    gens, extras, model_ids = {}, {}, {}
    for row, r in spec["rows"].items():
        mid, gens[row], _ = load_label_file(r["labels"], pop, split, manifest)
        model_ids[row] = mid
        extras[row] = {}
        for kind in ("radgraph", "green"):
            if r.get(kind):
                smid, per_seed, _, meta = load_score_file(r[kind], pop, split, kind, manifest)
                if smid != mid:
                    raise AnalysisSpecError(f"{row}: {kind} scores are for {smid!r}, not {mid!r}")
                if sorted(per_seed) != sorted(gens[row]):
                    raise AnalysisSpecError(f"{row}: {kind} seeds differ from the label seeds")
                extras[row][kind] = per_seed
    rep = _Rep(ref, gens, extras)
    out: Dict[str, object] = {"model_ids": model_ids, "rows": {}}
    for row in spec["rows"]:
        fns = {s_: [R.per_study_mean_fns(extras[row][k][s_]) for k in ("radgraph", "green") if k in extras[row]]
               for s_ in gens[row]}
        res = {"primary": report_results(ref, gens[row], sid, boot=boot, extra_fns=fns),
               "per_study_scores": sorted(extras[row]), "seeds": sorted(int(s_) for s_ in gens[row]),
               "sensitivity_references": {k: report_results(rr_, gens[row], sid, boot=boot)
                                          for k, rr_ in sens_refs.items()}}
        out["rows"][row] = res
    pr = spec["primary"]
    prim = _paired_rep(rep, pr["a"], pr["b"], boot, mdd=pr.get("mdd"), decision_level=1 - pr["alpha"])
    prim.update(id=pr["id"], alpha=pr["alpha"], decision=primary_decision(prim["summary"], pr["alpha"]))
    prim["secondary_p_values"] = {m: prim["paired"][m]["delta"]["p_value"] for m in PREP_SECONDARY
                                  if m in prim["paired"]}
    prim["per_label"] = {"chexbert_f1_14": holm_block({n: prim["paired"][f"chexbert_f1/{n}"]["delta"]["p_value"]
                                                       for n in LABELS})}
    prim["sensitivity"] = {"u_ones": _guarded("u_ones", lambda: _paired_rep(rep, pr["a"], pr["b"], boot, pol="u_ones"))}
    for k, rr_ in sens_refs.items():
        prim["sensitivity"][f"reference_{k}"] = _guarded(
            k, lambda rr_=rr_: _paired_rep(rep, pr["a"], pr["b"], boot, ref=rr_, kinds=[]))
    out["primary"] = prim
    families: Dict[str, object] = {}
    for fam_name, contrasts in (spec.get("families") or {}).items():
        fam = {}
        for c in contrasts:
            r = _paired_rep(rep, c["a"], c["b"], boot, mdd=c.get("mdd"))
            r.update(id=c["id"], isolates=c.get("isolates"), component=c.get("component"))
            r["ablation_secondary_p_values"] = {m: r["paired"][m]["delta"]["p_value"] for m in REP_ABLATION_SECONDARY
                                                if m in r["paired"]}
            fam[c["id"]] = r
        holm = holm_block({k: v["summary"]["p_value"] for k, v in fam.items()})
        credits = spec.get("credit_families", [])
        for k, v in fam.items():
            v["holm"] = holm["tests"][k] if holm else None
            if fam_name in credits:
                v["credit"] = credit(v["summary"], v["holm"]["p_holm"] if v["holm"] else None)
            else:
                v["credit"] = {"status": "credits no component (external reference, A15)"}
        families[fam_name] = {"endpoint": REP_ENDPOINT, "holm": holm, "contrasts": fam}
    out["families"] = families
    if spec.get("green_subset"):
        out["green_subset"] = _green_subset(spec, manifest, split, prim)
    if spec.get("joint_with"):
        out["joint_families"] = _joint_families(spec, out)
    return out


def _green_subset(spec, manifest, split, prim) -> Dict[str, object]:
    """B2: GREEN for the primary pair on the pre-registered patient-level test subset (patient bootstrap
    within the subset, same B and seed). Its G1 - G0b p-value is the GREEN entry of the P-rep secondary
    metrics (and so of the joint secondary family of the primary pairs)."""
    from .evaluate import load_label_file, load_score_file, load_study_list, report_results, select_population

    g = spec["green_subset"]
    ids, sha = load_study_list(g["study_list"], checksums_path=g["checksums"])
    pop, pinfo = select_population(manifest, split, study_ids=ids)
    sid = pop["subject_id"].to_numpy()
    boot = S.PatientBootstrap(sid, spec["n_boot"], spec["boot_seed"])
    ref = load_label_file(spec["ref_labels"], pop, split, manifest, per_seed=False)
    gens, extras = {}, {}
    for row, path in g["rows"].items():
        mid, gens[row], _ = load_label_file(spec["rows"][row]["labels"], pop, split, manifest)
        smid, per_seed, _, meta = load_score_file(path, pop, split, "green", manifest)
        if smid != mid or sorted(per_seed) != sorted(gens[row]):
            raise AnalysisSpecError(f"{row}: GREEN subset scores do not match the label file (model or seeds)")
        extras[row] = {"green": per_seed}
    rep = _Rep(ref, gens, extras)
    out = {"decision": g.get("decision"), "note": g.get("note"),
           "population": {**pinfo, "study_list": {"path": g["study_list"], "sha256": sha}},
           "rows": {row: report_results(ref, gens[row], sid, boot=boot,
                                        extra_fns={s_: [R.per_study_mean_fns(extras[row]["green"][s_])]
                                                   for s_ in gens[row]}) for row in g["rows"]}}
    a, b = spec["primary"]["a"], spec["primary"]["b"]
    if a in g["rows"] and b in g["rows"]:
        c = _paired_rep(rep, a, b, boot, kinds=["green"])
        c["summary_green"] = contrast_summary(c["paired"], "green", seed_deltas=c["per_seed_delta_all"], mdd=None)
        out["primary_pair"] = c
        prim["secondary_p_values"]["green"] = c["paired"]["green"]["delta"]["p_value"]
        prim["secondary_population"] = {"green": "B2 patient-level test subset (green_subset)",
                                        "others": "full test"}
    return out


def _joint_families(spec, rep_out) -> Dict[str, object]:
    """Families spanning both analyses (DESIGN 3 secondary metrics of the primary pairs; DESIGN 4
    secondary ablation family), from the aggregate p-values of the classification results JSON."""
    cres = json.loads(Path(spec["joint_with"]["results"]).read_text())["results"]
    sec = {f"P-cls/{m}": p for m, p in cres["primary"]["secondary_p_values"].items()}
    sec.update({f"P-rep/{m}": p for m, p in rep_out["primary"]["secondary_p_values"].items()})
    abl = {}
    for cid, c in cres["family"]["contrasts"].items():
        for m, p in c["ablation_secondary_p_values"].items():
            abl[f"{cid}/{m}"] = p
    for fam_name in spec.get("credit_families", []):
        for cid, c in rep_out["families"].get(fam_name, {}).get("contrasts", {}).items():
            for m, p in c["ablation_secondary_p_values"].items():
                abl[f"{cid}/{m}"] = p
    return {"secondary_primary_pairs": {**holm_block(sec), "source_classification_results": spec["joint_with"]},
            "secondary_ablation": holm_block(abl),
            "note": "ECE/Brier: lower is better (Δ sign reversed in interpretation); p-values are two-sided"}


# ------------------------------------------------------------------ entry point
def run_analysis(args) -> Dict[str, object]:
    """``evaluate_predictions.py analysis``: validate -> guard (one access) -> compute -> write."""
    from .evaluate import (RESULTS_DIR, _manifest, append_jsonl, build_run_record, guard_split_access,
                           load_study_list, reference_labels, select_population, sha256_json, write_json)

    spec = load_spec(args.spec)
    spec["n_boot"], spec["boot_seed"] = int(args.n_boot), int(args.boot_seed)
    manifest, minfo = _manifest(args)
    study_ids, slist = None, None
    if spec.get("study_list"):
        if args.split != "val":
            raise AnalysisSpecError("a study list is for the val preflight only; test analyses use the full split")
        study_ids, sha = load_study_list(spec["study_list"], checksums_path=spec.get("study_list_checksums")
                                         or Path(spec["study_list"]).parent / "checksums.sha256")
        slist = {"path": spec["study_list"], "sha256": sha}
    val = validate(spec, args.split, manifest, study_ids)
    inputs = {**val["inputs"], str(args.spec): _sha256(args.spec)}
    seeds = sorted({int(s_) for f in val["files"].values() if isinstance(f, dict)
                    for v in f.values() if isinstance(v, dict) for s_ in v.get("seeds", [])})
    access_id = guard_split_access(args.split, args.test_run, args.reason, model_id=spec["analysis_id"],
                                   experiment=args.experiment, analysis="evaluate", seeds=seeds,
                                   config_hash=sha256_json(spec), inputs_sha256=sha256_json(inputs),
                                   log_path=Path(args.test_access_log))
    t0 = time.time()
    pop, pinfo = select_population(manifest, args.split, study_ids=study_ids)
    sid = pop["subject_id"].to_numpy()
    boot = S.PatientBootstrap(sid, args.n_boot, args.boot_seed)
    if spec["kind"] == "classification":
        Y = reference_labels(pop, "u_zero")
        results = run_classification(spec, pop, Y, manifest, args.split, boot)
    else:
        results = run_report(spec, pop, manifest, args.split, boot)
    out = Path(args.out)
    res = {"analysis_id": spec["analysis_id"], "kind": spec["kind"], "spec": {k: v for k, v in spec.items()},
           "population": {**pinfo, "study_list": slist}, "inputs_checked": val["files"], "results": results,
           "test_access_id": access_id, "runtime_seconds": round(time.time() - t0, 2)}
    record = build_run_record(experiment=args.experiment, analysis="evaluate", model_ids=list(spec["rows"]),
                              split=args.split, seeds=seeds, manifest_info=minfo, args_dict=vars(args),
                              inputs_sha256=inputs, access_id=access_id, results_path=out, boot=boot,
                              study_list=slist)
    res["record"] = record
    write_json(out, res)
    append_jsonl(Path(args.runs_jsonl) if args.runs_jsonl else RESULTS_DIR / args.experiment / "runs.jsonl", record)
    return res


def summary_lines(res: Mapping[str, object]) -> List[str]:
    """Aggregate console lines (primary contrast and family Holm decisions)."""
    r = res["results"]
    p = r["primary"]
    s = p["summary"]
    di = s.get("decision_interval", {})
    lines = [f"{p['id']}: delta {s['endpoint']} ({p['b']} - {p['a']}) {s['delta']['point']:+.4f} "
             f"95% [{s['delta']['ci_low']:+.4f}, {s['delta']['ci_high']:+.4f}] "
             f"{100 * di.get('level', 0):.1f}% [{di.get('ci_low', float('nan')):+.4f}, {di.get('ci_high', float('nan')):+.4f}] "
             f"p={s['p_value']:.4f} -> {p['decision']}"]
    fams = {"classification": r["family"]} if "family" in r else r.get("families", {})
    for name, fam in fams.items():
        for cid, c in fam["contrasts"].items():
            cs = c["summary"]
            lines.append(f"  [{name}] {cid}: {cs['delta']['point']:+.4f} [{cs['delta']['ci_low']:+.4f}, "
                         f"{cs['delta']['ci_high']:+.4f}] p_holm={c['holm']['p_holm'] if c['holm'] else float('nan'):.4f} "
                         f"{c['credit']['status']}")
    lines.append(f"runtime {res['runtime_seconds']} s")
    return lines
