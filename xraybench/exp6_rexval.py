"""Experiment 6 gate V: validation of the automated error definition on ReXVal (DESIGN_DRAFT 3.2).

**Status: code ready, data not downloaded.** ReXVal (PhysioNet, Yu et al. 2023) needs the user's DUA
signature; nothing here reads it until ``data/rexval/`` exists. The rules are fixed before download:

* V1 (required): Kendall τ_b between E1-count (FA + OM over the 12 risk labels, CheXbert U-Zero,
  candidate vs reference) and the mean radiologist count of **clinically significant** errors (all
  categories) >= 0.30, with the 95% bootstrap CI (clusters = the 50 studies) above 0.
* V2 (reported): FA count vs "false prediction of finding", OM count vs "omission of finding".
* V3 (reported): AUROC of E1-count for "radiologist mean significant count above the ReXVal median".
* V4 (GREEN): the same τ_b for E-GREEN (GREEN significant-error count); qualifies if >= 0.30 (CI > 0).
* Anchors (no rule): BLEU-2 and RadGraph F1 (negated, so higher = more error) against the same counts.
* Fallback: V1 → primary E1; else V4 → primary E-GREEN; else "CheXbert label disagreement" wording.

ReXVal file layout is not known for certain before download. :func:`normalise_annotations` takes an
explicit column mapping (``ANNOTATION_COLUMNS`` holds the expected PhysioNet names; verify them at
download and log any change as a deviation, never as a tuning step). Every function here works on
numbers; no text is printed. All scorers run locally (CheXbert, GREEN, RadGraph).
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from . import exp6_metrics as M

TAU_MIN = 0.30
N_BOOT = 2000
SEED = 20261015
# Error categories of ReXVal (6): the two that map to FA / OM.
CATEGORY_FALSE_FINDING = 1           # "false prediction of finding"
CATEGORY_OMITTED_FINDING = 2         # "omission of finding"
# Expected long-format columns (one row per rater x study x candidate x category); verify at download.
ANNOTATION_COLUMNS = {"study": "study_number", "candidate": "candidate_type", "rater": "rater_index",
                      "category": "error_category", "significant": "clinically_significant",
                      "count": "num_errors"}


def normalise_annotations(df: pd.DataFrame, mapping: Mapping[str, str] = ANNOTATION_COLUMNS) -> pd.DataFrame:
    missing = [v for v in mapping.values() if v not in df.columns]
    if missing:
        raise ValueError(f"ReXVal annotation file lacks columns {missing}; update the mapping and log a deviation")
    out = df[[mapping[k] for k in ("study", "candidate", "rater", "category", "significant", "count")]].copy()
    out.columns = ["study", "candidate", "rater", "category", "significant", "count"]
    out["significant"] = out["significant"].astype(int).astype(bool)
    out["count"] = pd.to_numeric(out["count"], errors="raise").astype(float)
    out["category"] = out["category"].astype(int)
    return out


def radiologist_pairs(ann: pd.DataFrame) -> pd.DataFrame:
    """Per (study, candidate): mean over raters of significant errors (all categories), of significant
    false-finding and omitted-finding errors, and of all errors."""
    raters = ann.groupby(["study", "candidate"])["rater"].nunique().rename("n_raters")

    def per_rater(mask, name):
        s = ann[mask].groupby(["study", "candidate", "rater"])["count"].sum()
        full = s.unstack("rater").reindex(raters.index).fillna(0.0)
        return full.sum(1).div(raters).rename(name)

    sig = ann["significant"]
    cols = [per_rater(sig, "rad_sig"), per_rater(sig & (ann["category"] == CATEGORY_FALSE_FINDING), "rad_sig_ff"),
            per_rater(sig & (ann["category"] == CATEGORY_OMITTED_FINDING), "rad_sig_om"),
            per_rater(pd.Series(True, index=ann.index), "rad_all"), raters]
    return pd.concat(cols, axis=1).reset_index()


def _tau_with_ci(a, b, clusters, n_boot: int = N_BOOT, seed: int = SEED) -> Dict[str, float]:
    a, b, clusters = np.asarray(a, float), np.asarray(b, float), np.asarray(clusters)
    point = M.kendall_tau_b(a, b)
    res = M.ClusterResampler(clusters, n_boot=n_boot, seed=seed)
    reps = np.full(n_boot, np.nan)
    for i in range(n_boot):
        idx = res.indices(i)
        if np.ptp(a[idx]) > 0 and np.ptp(b[idx]) > 0:
            reps[i] = M.kendall_tau_b(a[idx], b[idx])
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return {"tau_b": point, "ci_low": float(lo), "ci_high": float(hi), "n_pairs": int(len(a)),
            "n_clusters": int(len(np.unique(clusters))), "n_dropped": int(np.isnan(reps).sum())}


def gate(pairs: pd.DataFrame, *, n_boot: int = N_BOOT, seed: int = SEED, tau_min: float = TAU_MIN) -> Dict[str, object]:
    """``pairs`` columns: study, rad_sig, rad_sig_ff, rad_sig_om, e1_count, fa_count, om_count and optional
    green_sig, radgraph_f1, bleu2. Returns V1-V4, the anchors and the fallback decision (aggregates only)."""
    cl = pairs["study"].to_numpy()
    out: Dict[str, object] = {"rule": {"tau_min": tau_min, "ci": "95% percentile, cluster bootstrap over studies",
                                       "n_boot": n_boot, "seed": seed}}
    v1 = _tau_with_ci(pairs["e1_count"], pairs["rad_sig"], cl, n_boot, seed)
    v1["pass"] = bool(v1["tau_b"] >= tau_min and v1["ci_low"] > 0)
    out["V1"] = v1
    out["V2"] = {"fa_vs_false_finding": _tau_with_ci(pairs["fa_count"], pairs["rad_sig_ff"], cl, n_boot, seed),
                 "om_vs_omitted_finding": _tau_with_ci(pairs["om_count"], pairs["rad_sig_om"], cl, n_boot, seed)}
    hi = (pairs["rad_sig"] > pairs["rad_sig"].median()).astype(int)
    out["V3"] = {"auroc_e1count_above_median": M.auroc(hi, pairs["e1_count"]), "n_above": int(hi.sum())}
    if "green_sig" in pairs:
        v4 = _tau_with_ci(pairs["green_sig"], pairs["rad_sig"], cl, n_boot, seed)
        v4["pass"] = bool(v4["tau_b"] >= tau_min and v4["ci_low"] > 0)
        out["V4"] = v4
    anchors = {}
    for col, sign in (("bleu2", -1.0), ("radgraph_f1", -1.0)):
        if col in pairs:
            anchors[col] = _tau_with_ci(sign * pairs[col].to_numpy(float), pairs["rad_sig"], cl, n_boot, seed)
    out["anchors_negated"] = anchors
    out["decision"] = decide(v1["pass"], (out.get("V4") or {}).get("pass", False))
    return out


def decide(v1_pass: bool, v4_pass: bool) -> Dict[str, object]:
    """Design 3.2 fallback order, fixed in advance."""
    if v1_pass:
        return {"primary_outcome": "E1", "wording": "automatically defined error", "gate_G6V": True,
                "green_scope": "D-cal + test B2 subset (D3 default)"}
    if v4_pass:
        return {"primary_outcome": "E-GREEN", "wording": "automatically defined error (GREEN)", "gate_G6V": False,
                "green_scope": "D-cal + full test (D3 alternative)"}
    return {"primary_outcome": "E1", "wording": "CheXbert label disagreement with the reference (no 'error' wording)",
            "gate_G6V": False, "green_scope": "D-cal + test B2 subset (D3 default)"}


def bleu2(hyp: str, ref: str) -> float:
    """Sentence BLEU-2 (uniform 1-/2-gram weights, NLTK method1 smoothing), lower-cased word tokens."""
    import re

    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    h = re.findall(r"\w+", str(hyp).lower())
    r = re.findall(r"\w+", str(ref).lower())
    if not h or not r:
        return 0.0
    return float(sentence_bleu([r], h, weights=(0.5, 0.5), smoothing_function=SmoothingFunction().method1))
