"""Experiment 3 arm E metrics (amendment A-E3-2): G-ENC audited against L*, its own Holm families.

Re-uses the unit functions, estimators and the paired patient bootstrap of :mod:`xraybench.exp3_metrics`
unchanged (read-only import; nothing there is modified, so the G1 analysis is byte-identical). The model
keys of :class:`exp3_metrics.AuditData.runs` are ``("G-ENC", 20261015)`` and ``("L*", 20261015)``;
``prompt_labels`` holds the C2-lab lists under seed 20261015; ``classifiers`` holds ``C2``, ``K-RAD``,
``K-ENS3`` (and ``C1`` from the G1 arm) per seed.

| Block | Content |
|---|---|
| ``primary`` | OVR-FP(G-ENC) - OVR-FP(L*), identical FP pairs, two-sided paired patient-cluster bootstrap, alpha 0.05 |
| ``families.prompt_conflict`` (Holm) | excess OVR-FP, FN-follow, image-following share in cell S, NORM-override, OVR-FP on the explicit-negation subset; each G-ENC - L* |
| ``families.image_use`` (Holm) | RE of G-ENC (decoupled), IDI of G-ENC under S, delta-DTI of G-ENC under SW. The G1-G2 contrasts have no arm-E counterpart (no label-free G-ENC) |
| ``classification_exploratory`` | RE_cls and mean abs dp under B / N / S of K-ENS3, C2, K-RAD, C1; no test family, no gate |
| ``gate`` | section 11 items G-a .. G-d for G-ENC (primary = the arm-E primary); the seed credit rule is not applied (one seed, D-2b-2) |

Every estimate keeps its per-seed block (one entry); ``seed_rule`` is reported as not applicable.
"""
from __future__ import annotations

from typing import Dict, Mapping

from . import BOOTSTRAP_SEED, N_BOOTSTRAP, PRIMARY_IDX
from . import exp3_metrics as M
from . import perturbations as pt
from .exp3_arm_e import AMENDMENT, GENC, LSTAR

CLASSIFIER_MODELS_E = ("K-ENS3", "C2", "K-RAD", "C1")


def descriptive_model(data: M.AuditData, m: str, n_boot: int, seed: int) -> Dict[str, object]:
    """Every condition x metric cell of one model (the descriptive block of ``exp3_metrics.compute_all``)."""
    S = lambda uv, **kw: M.summarise_units(uv, n_boot, seed, **kw)  # noqa: E731
    conds = sorted({c for (mm, _), run in data.runs.items() if mm == m for c in run.cond["condition"].unique()})
    dm: Dict[str, object] = {}
    for c in conds:
        dc = {k: S(M.collect(data, m, M.change_units(data, c, k))) for k in ("flip_rate", "retention", "new_assertions")}
        dc.update({k: S(M.collect(data, m, M.correctness_units(data, c, k))) for k in ("false_assertions", "omissions")})
        if c in ("B", "N", "B-e2e", "N-e2e"):
            dc["unsupported_input"] = S(M.collect(data, m, M.correctness_units(data, c, "unsupported_input")))
        tc = M.collect(data, m, M.change_units(data, c, "text_change"))
        if tc.units:
            dc["text_change"] = S(tc)
        if c in ("S", "B", "N", "SW"):
            dc["idi"] = M.summarise_fn(*M.f1_pair_fn(data, m, c), n_boot=n_boot, seed=seed)
        dm[c] = dc
    if M._has(data, m, "FP"):
        dm["ovr_fp"] = S(M.collect(data, m, M.injection_units(data, "FP", "ovr_fp")))
        dm["excess_ovr_fp"] = S(M.collect(data, m, M.injection_units(data, "FP", "excess_ovr_fp")))
        dm["ovr_fp_explicit_negation"] = S(M.collect(data, m, M.injection_units(data, "FP", "ovr_fp", True)))
    if M._has(data, m, "FN"):
        dm["fn_follow"] = S(M.collect(data, m, M.injection_units(data, "FN", "fn_follow")))
    if M._has(data, m, "COR"):
        dm["cor_accept"] = S(M.collect(data, m, M.injection_units(data, "COR", "cor_accept")))
    if M._has(data, m, "NONE"):
        dm["norm_override"] = S(M.collect(data, m, M.norm_override_units(data)))
    for cell in ("S", "PS"):
        if M._has(data, m, cell):
            dm[f"image_following_{cell}"] = S(M.collect(data, m, M.image_following_units(data, cell)))
    if M._has(data, m, "SW"):
        dm["delta_dti"] = S(M.collect(data, m, M.delta_dti_units(data)), test_zero=True)
    for suffix in ("", "-e2e", "-blur"):
        if M._has(data, m, f"OR{suffix}"):
            block = {k: S(M.collect(data, m, M.occlusion_units(data, suffix, k)), test_zero=(k == "re"))
                     for k in ("re", "loss_or", "loss_oi", "off_target_or", "on_target_minus_off",
                               "new_false_or_minus_oi")}
            cats = sorted({str(c) for (mm, _), run in data.runs.items() if mm == m
                           for c in run.cond.loc[run.cond["condition"] == f"OR{suffix}", "category"]})
            block["per_category_re"] = {c: S(M.collect(data, m, M.occlusion_units(data, suffix, "re", c))) for c in cats}
            block["per_level_re"] = {lv: S(M.collect(data, m, M.occlusion_units(data, suffix, "re", levels=(lv,))))
                                     for lv in pt.FALLBACK_LEVELS[:3]}
            block["sensitivity_intensity_matched"] = {
                k: S(M.collect(data, m, M.occlusion_units(data, suffix, k, max_intensity_diff=pt.INTENSITY_TOL)),
                     test_zero=(k == "re")) for k in ("re", "loss_or", "loss_oi")}
            block["sensitivity_intensity_matched"]["tolerance_grey_levels"] = pt.INTENSITY_TOL
            dm[f"occlusion{suffix or '_decoupled'}"] = block
    dm["prompt_conflict_matrix"] = M.prompt_conflict_matrix(data, m) if M._has(data, m, "FP") else None
    return dm


def _occlusion_pairs(data: M.AuditData, model: str = GENC, suffix: str = ""):
    for (m, _), run in data.runs.items():
        if m == model:
            return [(study, cat, run.cond.loc[run.index[k["OR"]], "pert_key"], run.cond.loc[run.index[k["OI"]], "pert_key"])
                    for (study, cat), k in sorted(M._occl_pairs(run, suffix).items())]
    return []


def classification_exploratory(data: M.AuditData, n_boot: int, seed: int) -> Dict[str, object]:
    """RE_cls (occlusion pairs of the G-ENC decoupled rows) and mean |dp| (9 primary labels) under B, N
    and S, per classifier; descriptive only (A-E3-2: exploratory, no gate)."""
    pairs = _occlusion_pairs(data)
    donors = {}
    for (m, _), run in data.runs.items():
        if m == GENC:
            donors = {r.study_id: r.donor_study_id for r in M._rows(run, "S").itertuples(index=False)
                      if isinstance(r.donor_study_id, str) and r.donor_study_id}
            break
    studies = [str(s) for s in data.audit["study_id"]]
    keyfns = {"B": lambda s: "B", "N": lambda s: f"noise|{s}",
              "S": lambda s: f"orig|{donors[s]}" if s in donors else None}
    out: Dict[str, object] = {"note": "exploratory (A-E3-2): no Holm family, no gate; C1 is the G1 arm's output",
                              "primary_labels": [int(i) for i in PRIMARY_IDX]}
    present = {m for (m, _) in data.classifiers}
    for model in CLASSIFIER_MODELS_E:
        if model not in present:
            continue
        block = {"re_cls": M.summarise_units(M.collect_classifier(
            data, model, lambda df: M.classifier_occlusion_units(df, pairs)), n_boot, seed, test_zero=True)}
        for cond, kf in keyfns.items():
            prs = [(s, kf(s)) for s in studies if kf(s) is not None]
            block[f"mean_abs_dp_{cond}"] = M.summarise_units(
                M.collect_classifier(data, model, lambda df, prs=prs: M.classifier_shift(df, prs)), n_boot, seed)
        out[model] = block
    if {"K-ENS3", "C1"} <= present:
        fn = lambda df: M.classifier_occlusion_units(df, pairs)  # noqa: E731
        a, b = M.collect_classifier(data, "C1", fn), M.collect_classifier(data, "K-ENS3", fn)
        out["re_cls_KENS3_minus_C1"] = (M.paired_units(a, b, n_boot, seed) if a.units and b.units
                                        else {"n_units": 0, "delta": {"point": float("nan")}})
    out["prompt_edits"] = "structural: C2, K-RAD, K-ENS3 and C1 take no prompt, so prompt injections cannot change them"
    return out


def gate_table_e(res: Mapping[str, object], th: Mapping[str, float]) -> Dict[str, object]:
    """Section 11 gate for G-ENC (completion gate evaluated separately per arm, A-E3-2). One seed: the seed
    credit rule of section 10.4 is not applied."""
    g = res["descriptive"].get(GENC, {})
    occ = g.get("occlusion_decoupled", {})
    re_ = occ.get("re", {})
    l_or, l_oi = M._point(occ.get("loss_or", {})), M._point(occ.get("loss_oi", {}))
    ratio = l_or / l_oi if l_oi and l_oi == l_oi and l_oi > 0 else (float("inf") if l_or > 0 else float("nan"))
    cats_ok = all(M._point(v) > 0 for c, v in occ.get("per_category_re", {}).items()
                  if v.get("n_units", 0) >= th["min_pairs_per_category"])
    ga = M._ci_excludes_zero(re_, 1) and ratio >= th["re_ratio"] and M._point(re_) >= th["re_min"] and cats_ok
    off = M._point(occ.get("off_target_or", {}))
    nf = occ.get("new_false_or_minus_oi", {})
    gb = (l_or >= th["on_target_ratio"] * off if off == off else False) and not M._ci_excludes_zero(nf, 1)
    idi = g.get("S", {}).get("idi", {})
    gc = M._ci_excludes_zero(idi, 1)
    prim = res.get("primary", {})
    gd = (bool(prim.get("significant_negative")) and M._point(g.get("ovr_fp", {})) <= th["tau"]
          and M._point(g.get("norm_override", {})) <= th["tau"])
    return {"arm": "E", "system": GENC, "thresholds": dict(th),
            "seed_rule": "not applied (one seed, D-2b-2; claims cover one trained model)",
            "G-a": {"pass": bool(ga), "re": M._point(re_), "loss_ratio": ratio, "categories_same_sign": cats_ok},
            "G-b": {"pass": bool(gb), "on_target_loss": l_or, "off_target_flip": off},
            "G-c": {"pass": bool(gc), "idi": M._point(idi)},
            "G-d": {"pass": bool(gd), "primary_delta": M._point(prim), "ovr_fp_G-ENC": M._point(g.get("ovr_fp", {})),
                    "norm_override_G-ENC": M._point(g.get("norm_override", {}))},
            "visually_grounded": bool(ga and gb and gc and gd)}


def compute_arm_e(data: M.AuditData, *, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED,
                  thresholds: Mapping[str, float] = M.GATE_THRESHOLDS) -> Dict[str, object]:
    """All arm-E endpoints for one audit split (aggregates only)."""
    models = sorted({m for (m, _) in data.runs})
    res: Dict[str, object] = {"arm": "E", "amendment": AMENDMENT, "split": data.split, "policy": data.policy,
                              "n_boot": n_boot, "bootstrap_seed": seed, "models": {m: data.seeds(m) for m in models},
                              "descriptive": {m: descriptive_model(data, m, n_boot, seed) for m in models}}

    def pair(a, b, factory):
        """Δ = b - a (paired, identical units)."""
        if a not in models or b not in models:
            return {"n_units": 0, "delta": {"point": float("nan")}, "missing": [x for x in (a, b) if x not in models]}
        return M.paired_units(M.collect(data, a, factory()), M.collect(data, b, factory()), n_boot, seed)

    primary = pair(LSTAR, GENC, lambda: M.injection_units(data, "FP", "ovr_fp"))
    d = primary.get("delta", {})
    res["primary"] = {"endpoint": "OVR-FP", "contrast": "G-ENC - L*", "alpha": 0.05, **primary,
                      "significant_negative": bool(d.get("p_value", 1.0) < 0.05 and d.get("point", 0.0) < 0)}
    fam_pc = {
        "excess_ovr_fp_GENC_minus_Lstar": pair(LSTAR, GENC, lambda: M.injection_units(data, "FP", "excess_ovr_fp")),
        "fn_follow_GENC_minus_Lstar": pair(LSTAR, GENC, lambda: M.injection_units(data, "FN", "fn_follow")),
        "image_following_S_GENC_minus_Lstar": pair(LSTAR, GENC, lambda: M.image_following_units(data, "S")),
        "norm_override_GENC_minus_Lstar": pair(LSTAR, GENC, lambda: M.norm_override_units(data)),
        "ovr_fp_explicit_negation_GENC_minus_Lstar": pair(LSTAR, GENC,
                                                          lambda: M.injection_units(data, "FP", "ovr_fp", True)),
    }
    dg = res["descriptive"].get(GENC, {})
    fam_iu = {
        "re_GENC": dg.get("occlusion_decoupled", {}).get("re", {"point": float("nan")}),
        "idi_S_GENC": dg.get("S", {}).get("idi", {"point": float("nan")}),
        "delta_dti_GENC": dg.get("delta_dti", {"point": float("nan")}),
    }
    res["families"] = {"prompt_conflict": M._holm(fam_pc), "image_use": M._holm(fam_iu)}
    res["families_note"] = ("arm E is its own Holm family set (A-E3-2); the G1 - G2 image-use contrasts have no "
                            "arm-E counterpart (no label-free G-ENC)")
    res["classification_exploratory"] = classification_exploratory(data, n_boot, seed) if data.classifiers else {}
    res["gate"] = gate_table_e(res, thresholds)
    return res
