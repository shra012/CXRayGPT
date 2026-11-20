#!/usr/bin/env python3
"""Experiment 4 CPU analysis of one part (valsyn | dev): dev settings (design 2.3), metrics, checks, MDD.

Reads the worker outputs below ``experiments/experiment4/runs/<part>/`` and writes
* ``runs/<part>/analysis/unit_metrics.csv`` (row level, git-ignored),
* ``runs/<part>/analysis/prior_maps.npz`` (category location prior, dev only, git-ignored; hash frozen),
* ``runs/<part>/analysis/summary.json`` (aggregates only: thresholds, PG / ΔPG / Recall / IoU / CNR, masking
  effects, report correctness, sanity checks, MDD inputs scaled to pool-confirm).

Definitions follow ``experiments/experiment4/DESIGN.md`` sections 4, 5, 9 and A-E4-1 (implementation).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from xraybench import LABELS, PROB_COLUMNS  # noqa: E402
from xraybench import exp4_design as d4  # noqa: E402
from xraybench import exp4_metrics as m4  # noqa: E402
from xraybench import exp4_saliency as sal  # noqa: E402

SEEDS = d4.SEEDS
S0 = d4.SEED
N_CONFIRM_SUBJECTS = 604
CAT_COL = {c: PROB_COLUMNS[LABELS.index(c)] for c in d4.CATEGORIES}


def load_units(part):
    import exp4_worker as W

    return W.load_units(part)


def npz(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ maps
def map_sources(part: str) -> Dict[str, dict]:
    """model -> {'kind': 'category'|'phrase'|'own', 'grids': {unit_id: [(grid, transform), ...]}}."""
    rd = d4.RUNS / part
    out: Dict[str, dict] = {}
    for s in SEEDS:
        z = npz(rd / "cnn" / f"maps_seed{s}.npz")
        if z:
            u2 = {k.split("|")[0]: v for k, v in z.items() if k.endswith("|C2raw")}
            u1 = {k.split("|")[0]: v for k, v in z.items() if k.endswith("|C1raw")}
            out[f"C2_s{s}"] = {"kind": "category", "grids": {u: [(sal.relu(v), "letterbox")] for u, v in u2.items()}}
            out[f"C1_s{s}"] = {"kind": "category", "grids": {u: [(sal.relu(v), "letterbox")] for u, v in u1.items()}}
            out[f"K-ENS2_s{s}"] = {"kind": "category", "grids": {u: [(sal.relu(0.5 * (u2[u] + u1[u])), "letterbox")]
                                                                 for u in u2 if u in u1}}
        for mdl in ("G1-cls", "C4-lab"):
            z = npz(rd / "qcls" / f"maps_{mdl}_seed{s}.npz")
            if z:
                out[f"{mdl}_s{s}"] = {"kind": "category", "grids": {k.split("|")[0]: [(v, "squash")] for k, v in z.items()}}
    zk = npz(rd / "krad" / "maps_krad.npz")
    for s in SEEDS:
        kr = {k.split("|")[0]: v for k, v in zk.items() if k.endswith(f"|KRADraw|{s}")}
        if not kr:
            continue
        out[f"K-RAD_s{s}"] = {"kind": "category", "grids": {u: [(sal.relu(v), "resize_crop")] for u, v in kr.items()}}
        z = npz(rd / "cnn" / f"maps_seed{s}.npz")
        out[f"K-ENS3_s{s}"] = {"kind": "category", "grids": {
            u: [(v, "resize_crop_signed"), (z[f"{u}|C2raw"], "letterbox_signed"), (z[f"{u}|C1raw"], "letterbox_signed")]
            for u, v in kr.items() if f"{u}|C2raw" in z}}
    for tag, name in [(f"G1_seed{s}", f"G1_s{s}") for s in SEEDS] + [(f"G-FUSE_seed{S0}", "G-FUSE"),
                                                                       (f"G-ENC_seed{S0}", "G-ENC")]:
        z = npz(rd / "gen" / f"maps_{tag}.npz")
        if not z:
            continue
        for tgt in ("phrase", "own"):
            g: Dict[str, list] = {}
            for k, v in z.items():
                u, t, path = k.split("|")
                if t == tgt:
                    g.setdefault(u, []).append((v, {"eva": "squash", "cnn": "letterbox", "rad": "resize_crop"}[path]))
            out[f"{name}|{'T-phrase' if tgt == 'phrase' else 'T-own'}"] = {"kind": "phrase" if tgt == "phrase" else "own",
                                                                            "grids": g}
    return out


def work_map(grids, stored_wh, with_valid: bool = False):
    """Sum of the mapped grids on the work frame. Transforms ending in ``_signed`` are summed signed and the
    ReLU is applied to the total (K-ENS3); ``valid`` = cells seen by every member (RAD-DINO crop)."""
    hw = sal.work_shape(stored_wh)
    mp = np.zeros(hw, dtype=np.float32)
    valid = np.ones(hw, dtype=bool)
    signed = False
    for g, tr in grids:
        base = tr.replace("_signed", "")
        signed |= tr.endswith("_signed")
        w, v = sal.grid_to_work(g, base, stored_wh, hw)
        mp += w
        valid &= v
    if signed:
        mp = sal.relu(mp)
    return (mp, valid) if with_valid else mp


BAND = 0.10          # A-E4-4: outer band width (fraction of each side)


def band_mask(hw) -> np.ndarray:
    h, w = hw
    m = np.zeros(hw, dtype=bool)
    r0, r1, c0, c1 = int(round(BAND * h)), int(round((1 - BAND) * h)), int(round(BAND * w)), int(round((1 - BAND) * w))
    m[r0:r1, c0:c1] = True
    return m


def family(model: str) -> str:
    """Threshold family: one t per (model, method); seeds share it, T-own uses its model's T-phrase t."""
    base, _, tgt = model.replace("#border", "").partition("|")
    base = base.rsplit("_s", 1)[0] if "_s" in base and base.rsplit("_s", 1)[1].isdigit() else base
    return base + ("|T-phrase" if tgt else "")       # T-own shares its model's T-phrase threshold


# ------------------------------------------------------------------ prior (leave-one-subject-out on dev)
class Prior:
    def __init__(self, units: pd.DataFrame, img: pd.DataFrame):
        self.sum: Dict[str, np.ndarray] = {}
        self.n: Dict[str, int] = {}
        self.by_subj: Dict[tuple, np.ndarray] = {}
        self.n_subj: Dict[tuple, int] = {}
        for u in units.itertuples(index=False):
            r = img.loc[u.dicom_id]
            g = m4.normalized_gt(u.boxes, (r["orig_w"], r["orig_h"]))
            self.sum[u.category] = self.sum.get(u.category, 0) + g
            self.n[u.category] = self.n.get(u.category, 0) + 1
            k = (u.category, u.subject_id)
            self.by_subj[k] = self.by_subj.get(k, 0) + g
            self.n_subj[k] = self.n_subj.get(k, 0) + 1

    def maps(self) -> Dict[str, np.ndarray]:
        return {c: (self.sum[c] / self.n[c]).astype(np.float32) for c in self.sum}

    def loso(self, category: str, subject: str) -> Optional[np.ndarray]:
        k = (category, subject)
        n = self.n.get(category, 0) - self.n_subj.get(k, 0)
        if n <= 0:
            return None
        return ((self.sum[category] - self.by_subj.get(k, 0)) / n).astype(np.float32)


# ------------------------------------------------------------------ per-unit metrics for every model and t
def all_unit_metrics(part: str, m, sources, frozen_prior: Optional[Dict[str, np.ndarray]] = None):
    """Per-unit metrics at every t for every model, its border-robust variant (``#border``, A-E4-4), the
    category prior (LOSO on dev, frozen dev prior otherwise) and the centre Gaussian."""
    img = m["images"].set_index("dicom_id")
    units = {"category": m["category_units"].set_index("unit_id"), "phrase": m["phrase_units"].set_index("unit_id")}
    units["own"] = units["category"]
    prior = None if frozen_prior is not None else Prior(m["category_units"], img)
    rows = []
    band_only: Dict[str, int] = {"category": 0, "phrase": 0}
    rad_excl: Dict[str, int] = {}

    def measure(model, kind, uid, u, mp, valid=None):
        r = img.loc[u["dicom_id"]]
        orig = (r["orig_w"], r["orig_h"])
        gt = sal.box_mask(u["boxes"], orig, mp.shape)
        for name, mm in ((model, mp), (model + "#border", mp * band_mask(mp.shape))):
            base = m4.unit_metrics(mm, u["boxes"], orig, valid=valid)
            row = {"model": name, "kind": kind, "unit_id": uid, "subject_id": u["subject_id"],
                   "dicom_id": u["dicom_id"], "category": u["category"], **base}
            for t in sal.THRESHOLD_GRID:
                tm = m4.threshold_metrics(mm, u["boxes"], orig, t, gt)
                row[f"iou@{t}"] = tm["iou"]
                for tau in m4.IOU_TAUS:
                    row[f"matched@{tau:.2f}@{t}"] = tm[f"matched@{tau:.2f}"]
            rows.append(row)

    for model, src in sources.items():
        U = units[src["kind"]]
        for uid, grids in src["grids"].items():
            u = U.loc[uid]
            r = img.loc[u["dicom_id"]]
            mp, valid = work_map(grids, (int(r["stored_w"]), int(r["stored_h"])), with_valid=True)
            if not valid.all():
                gt = sal.box_mask(u["boxes"], (r["orig_w"], r["orig_h"]), mp.shape)
                if not (gt & valid).any():             # design 9.4: GT outside the model's crop -> excluded
                    rad_excl[model] = rad_excl.get(model, 0) + 1
                    continue
            measure(model, src["kind"], uid, u, mp, None if valid.all() else valid)
    for kind in ("category", "phrase"):
        for uid, u in units[kind].iterrows():
            r = img.loc[u["dicom_id"]]
            hw = sal.work_shape((int(r["stored_w"]), int(r["stored_h"])))
            if not (sal.box_mask(u["boxes"], (r["orig_w"], r["orig_h"]), hw) & band_mask(hw)).any():
                band_only[kind] += 1
            pm = frozen_prior.get(u["category"]) if frozen_prior is not None else prior.loso(u["category"], u["subject_id"])
            if pm is not None:
                measure(f"prior|{kind}", kind, uid, u, sal._resize(pm, hw))
            measure(f"centre|{kind}", kind, uid, u, m4.centre_gaussian(hw))
    return pd.DataFrame(rows), prior, band_only, rad_excl


def choose_thresholds(df: pd.DataFrame) -> Dict[str, dict]:
    out = {}
    df = df.assign(fam=[family(m) if not m.startswith(("prior", "centre")) else m for m in df["model"]])
    df = df[~df["model"].str.endswith("|T-own") & ~df["model"].str.endswith("#border")]
    for fam, g in df.groupby("fam"):
        res = {float(t): float(g[f"iou@{t}"].mean()) for t in sal.THRESHOLD_GRID}
        best = max(res, key=lambda t: (res[t], -t))
        out[fam] = {"t": best, "mean_iou_by_t": res, "n_unit_model_rows": int(len(g))}
    return out


def t_for(model: str, th: Dict[str, dict]) -> float:
    model = model.replace("#border", "")
    if model.startswith(("prior", "centre")):
        return th[model]["t"]
    fam = family(model)
    if fam in th:
        return th[fam]["t"]
    raise KeyError(f"no threshold for {model}")


def apply_thresholds(df: pd.DataFrame, th) -> pd.DataFrame:
    ts = [t_for(mm, th) for mm in df["model"]]
    df = df.copy()
    df["t"] = ts
    df["iou"] = [r[f"iou@{t}"] for (_, r), t in zip(df.iterrows(), ts)]
    for tau in m4.IOU_TAUS:
        df[f"matched@{tau:.2f}"] = [r[f"matched@{tau:.2f}@{t}"] for (_, r), t in zip(df.iterrows(), ts)]
    return df


# ------------------------------------------------------------------ aggregation helpers
def seed_mean(df: pd.DataFrame, models: List[str], col: str) -> pd.Series:
    """Per-unit mean over seeds (units present for every model)."""
    piv = df[df["model"].isin(models)].pivot_table(index="unit_id", columns="model", values=col)
    if any(m_.endswith("|T-own") for m_ in models):     # asserted sets differ by seed: pooled, descriptive
        return piv.mean(axis=1)
    return piv.dropna().mean(axis=1)


def summarize(values: pd.Series, subj: pd.Series, n_boot=2000, den: Optional[pd.Series] = None) -> dict:
    v = values.dropna()
    if not len(v):
        return {"n": 0}
    b = m4.boot_weights(subj.loc[v.index].to_numpy(), n_boot=n_boot)
    r = m4.boot_mean(v.to_numpy(), b, None if den is None else den.loc[v.index].to_numpy())
    r["n_subjects"] = int(subj.loc[v.index].nunique())
    return r


def _credit(e: dict, positive: bool = True) -> dict:
    lo, hi = e.get("ci_low"), e.get("ci_high")
    ok = lo is not None and lo == lo and lo > 0
    seeds = e.get("by_seed")
    seed_ok = None if not seeds or len(seeds) < 2 else all(v > 0 for v in seeds.values())
    return {"ci_excludes_0_positive": bool(ok), "all_seeds_positive": seed_ok,
            "credit": bool(ok and (seed_ok is None or seed_ok))}


def families_and_gate(S: dict, part: str):
    """Design 9.2 Holm families and the 11 gate (confirm), or family T (test part)."""
    from xraybench.stats import holm

    C, M = S["contrasts"], S["masking"]

    CB = S.get("border_robust", {}).get("contrasts", {})

    def get(name):
        if name.startswith("B:"):
            return CB.get(name[2:], {})
        if name.startswith(("RE ", "FF ")):
            k, fam = name.split(" ", 1)
            return M.get(fam, {}).get(k, {})
        return C.get(name, {})

    if part == "confirm":
        fams = {"primary": ["dPG G-FUSE|T-phrase"],
                "L": ["dPG K-ENS2", "dPG C2", "dPG C1", "dPG G1|T-phrase", "dPG G1-cls", "dRecall@0.25 G-FUSE|T-phrase",
                      "dRecall@0.25 K-ENS2"],
                "M": ["RE G-FUSE", "FF G-FUSE", "RE K-ENS2", "FF K-ENS2", "RE G1", "FF G1"],
                "C": ["PG G-FUSE - G1", "PG G-FUSE - C2", "PG K-ENS2 - G1-cls"],
                "B (A-E4-4, border-robust, secondary)": ["B:dPG G-FUSE|T-phrase", "B:dPG G1|T-phrase", "B:dPG G1-cls",
                                                         "B:dPG C4-lab", "B:dPG K-ENS2"]}
    else:
        fams = {"T": ["dPG G-FUSE|T-phrase", "RE G-FUSE", "dPG K-ENS2", "RE K-ENS2", "dPG G-ENC|T-phrase", "RE G-ENC",
                      "dPG K-ENS3", "RE K-ENS3"]}
    out = {}
    for fam, names in fams.items():
        es = {n: get(n) for n in names}
        hp = holm({n: e.get("p_value", float("nan")) for n, e in es.items()})
        out[fam] = [{"contrast": n, "point": e.get("point"), "ci_low": e.get("ci_low"), "ci_high": e.get("ci_high"),
                     "p_value": e.get("p_value"), "p_holm": hp[n]["p_holm"], "holm_reject": hp[n]["reject"],
                     "n": e.get("n"), "n_subjects": e.get("n_subjects"), "by_seed": e.get("by_seed"), **_credit(e)}
                    for n, e in es.items()]
    gate = {}
    if part == "confirm":
        for sysn, dpg, rec, mk in (("G-FUSE", "dPG G-FUSE|T-phrase", "dRecall@0.25 G-FUSE|T-phrase", "G-FUSE"),
                                   ("K-ENS2", "dPG K-ENS2", "dRecall@0.25 K-ENS2", "K-ENS2"),
                                   ("G1", "dPG G1|T-phrase", "dRecall@0.25 G1|T-phrase", "G1")):
            a, b = C.get(dpg, {}), C.get(rec, {})
            c, d = M.get(mk, {}).get("RE", {}), M.get(mk, {}).get("FF", {})
            ga = _credit(a)
            la = ga["credit"] and (a.get("point") or 0) >= 0.05
            crit = {"L-a": la, "L-b": _credit(b)["credit"], "L-c": _credit(c)["credit"], "L-d": _credit(d)["credit"]}
            gate[sysn] = {"criteria": crit, "pass": all(crit.values()),
                          "values": {"dPG": a.get("point"), "dRecall@0.25": b.get("point"), "RE": c.get("point"),
                                     "FF": d.get("point")}}
    return out, gate


def frozen_settings():
    fz = json.loads((d4.E4 / "ANALYSIS_FREEZE.json").read_text())
    ds = fz["dev_settings"]
    pp = REPO / ds["prior_maps"]["path"]
    if d4.sha256_file(pp) != ds["prior_maps"]["sha256"]:
        raise SystemExit("dev prior maps differ from the analysis freeze")
    th = {k: {"t": float(v)} for k, v in ds["thresholds"].items()}
    # A-E4-5: test-part-only systems inherit a frozen t (no dev data exist for them)
    th["G-ENC|T-phrase"] = {"t": th["G-FUSE|T-phrase"]["t"], "rule": "A-E4-5: G-FUSE t"}
    th["K-RAD"] = {"t": th["K-ENS2"]["t"], "rule": "A-E4-5: K-ENS2 t"}
    th["K-ENS3"] = {"t": th["K-ENS2"]["t"], "rule": "A-E4-5: K-ENS2 t"}
    return th, npz(pp), fz


def analyze(part: str, frozen: bool = False) -> dict:
    m = load_units(part)
    rd = d4.RUNS / part
    out_dir = rd / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = map_sources(part)
    fz = None
    if frozen:
        th, prior_maps, fz = frozen_settings()
        df, prior, band_only, rad_excl = all_unit_metrics(part, m, sources, frozen_prior=prior_maps)
    else:
        df, prior, band_only, rad_excl = all_unit_metrics(part, m, sources)
        th = choose_thresholds(df)
    df = apply_thresholds(df, th)
    df.to_csv(out_dir / "unit_metrics.csv", index=False)
    is_b = df["model"].str.endswith("#border")
    df_main = df[~is_b]
    df_border = df[is_b].assign(model=lambda d: d["model"].str.replace("#border", "", regex=False))
    if frozen:
        pm = prior_maps
    else:
        pm = prior.maps()
    if frozen or not (out_dir / "prior_maps.npz").exists():     # never overwrite the frozen dev prior file
        np.savez_compressed(out_dir / "prior_maps.npz", **pm)
    else:
        old = npz(out_dir / "prior_maps.npz")
        if set(old) != set(pm) or any(not np.array_equal(old[k], pm[k]) for k in pm):
            raise SystemExit("recomputed dev prior differs from the stored (frozen) prior maps")
    subj_of = pd.concat([m["category_units"].set_index("unit_id")["subject_id"],
                         m["phrase_units"].set_index("unit_id")["subject_id"]])
    subj_of = subj_of[~subj_of.index.duplicated()]
    S: Dict[str, object] = {"part": part, "frozen_settings": bool(frozen), "thresholds": th,
                            "prior_maps_sha256": d4.sha256_file(out_dir / "prior_maps.npz"),
                            "prior_n_units": {c: int(n) for c, n in prior.n.items()} if prior is not None else None,
                            "rad_dino_crop_exclusions": rad_excl}

    def loc_contrasts(df):
        def col(model, c):
            g = df[df["model"] == model].set_index("unit_id")[c]
            return g

        # ---- localization per model (seed-averaged for 3-seed families)
        fams = {"G-FUSE|T-phrase": ["G-FUSE|T-phrase"], "G1|T-phrase": [f"G1_s{s}|T-phrase" for s in SEEDS],
                "G-FUSE|T-own": ["G-FUSE|T-own"], "G1|T-own": [f"G1_s{s}|T-own" for s in SEEDS],
                "G-ENC|T-phrase": ["G-ENC|T-phrase"], "G-ENC|T-own": ["G-ENC|T-own"],
            **{f: [f"{f}_s{s}" for s in SEEDS] for f in ("K-ENS2", "C2", "C1", "G1-cls", "C4-lab", "K-RAD", "K-ENS3")},
                "prior|phrase": ["prior|phrase"], "prior|category": ["prior|category"],
                "centre|phrase": ["centre|phrase"], "centre|category": ["centre|category"]}
        loc = {}
        for f, models in fams.items():
            models = [x for x in models if (df["model"] == x).any()]
            if not models:
                continue
            e = {}
            for c in ("pg_hit", "iou", "cnr", "energy", "side_ok", "stmt_side_ok", "stmt_zone_ok"):
                e[c] = summarize(seed_mean(df, models, c), subj_of)
            for tau in m4.IOU_TAUS:
                num = seed_mean(df, models, f"matched@{tau:.2f}")
                den = seed_mean(df, models, "n_gt")
                e[f"recall@{tau:.2f}"] = summarize(num, subj_of, den=den)
            if len(models) > 1:
                e["pg_by_seed"] = {mm: float(col(mm, "pg_hit").mean()) for mm in models}
            e["pg_by_category"] = {c: float(v) for c, v in df[df["model"].isin(models)].groupby("category")["pg_hit"].mean().items()}
            loc[f] = e

        # ---- ΔPG vs prior (paired) and ΔRecall@0.25
        def delta(models, prior_name, c, den=None):
            a = seed_mean(df, models, c)
            b = col(prior_name, c)
            common = a.index.intersection(b.index)
            if den is None:
                return summarize(a.loc[common] - b.loc[common], subj_of), a.loc[common] - b.loc[common]
            da = seed_mean(df, models, den).loc[common]
            db = col(prior_name, den).loc[common]
            # ratio-of-sums difference: per-unit (matched_a - matched_b) over n_gt (same boxes)
            return summarize(a.loc[common] - b.loc[common], subj_of, den=da), None

        contrasts = {}
        deltas = {}
        for f, kind in (("G-FUSE|T-phrase", "phrase"), ("G1|T-phrase", "phrase"), ("K-ENS2", "category"), ("C2", "category"),
                        ("C1", "category"), ("G1-cls", "category"), ("C4-lab", "category"), ("G-ENC|T-phrase", "phrase"),
                        ("K-RAD", "category"), ("K-ENS3", "category")):
            models = [x for x in fams[f] if (df["model"] == x).any()]
            if not models:
                continue
            r, d = delta(models, f"prior|{kind}", "pg_hit")
            contrasts[f"dPG {f}"] = r
            deltas[f] = d
            seeds_pts = {mm: float((col(mm, "pg_hit") - col(f"prior|{kind}", "pg_hit")).dropna().mean()) for mm in models}
            contrasts[f"dPG {f}"]["by_seed"] = seeds_pts
            r, _ = delta(models, f"prior|{kind}", "matched@0.25", den="n_gt")
            contrasts[f"dRecall@0.25 {f}"] = r
            contrasts[f"dRecall@0.25 {f}"]["by_seed"] = {
                mm: float(((col(mm, "matched@0.25") - col(f"prior|{kind}", "matched@0.25")).sum())
                          / max(col(mm, "n_gt").reindex(col(f"prior|{kind}", "n_gt").index).sum(), 1)) for mm in models}
        # model contrasts (family C)
        cu = m["category_units"].set_index(["dicom_id", "category"])["unit_id"]
        ph = m["phrase_units"].set_index("unit_id")

        def on_phrase(models_cat):
            v = seed_mean(df, models_cat, "pg_hit")
            idx = [cu.get((ph.loc[u, "dicom_id"], ph.loc[u, "category"])) for u in ph.index]
            return pd.Series([v.get(i, np.nan) for i in idx], index=ph.index)

        gf = seed_mean(df, ["G-FUSE|T-phrase"], "pg_hit")
        g1 = seed_mean(df, [f"G1_s{s}|T-phrase" for s in SEEDS], "pg_hit")
        if len(gf) and len(g1):
            contrasts["PG G-FUSE - G1"] = summarize((gf - g1).dropna(), subj_of)
        c2p = on_phrase([f"C2_s{s}" for s in SEEDS])
        if len(gf):
            contrasts["PG G-FUSE - C2"] = summarize((gf - c2p.loc[gf.index]).dropna(), subj_of)
        ke, gc = seed_mean(df, [f"K-ENS2_s{s}" for s in SEEDS], "pg_hit"), seed_mean(df, [f"G1-cls_s{s}" for s in SEEDS], "pg_hit")
        if len(ke) and len(gc):
            contrasts["PG K-ENS2 - G1-cls"] = summarize((ke - gc).dropna(), subj_of)
        return loc, contrasts

    def col(model, c):
        return df_main[df_main["model"] == model].set_index("unit_id")[c]

    loc, contrasts = loc_contrasts(df_main)
    S["localization"] = loc
    loc_b, contrasts_b = loc_contrasts(df_border)
    S["border_robust"] = {"rule": "A-E4-4: map cells in the outer 10% band set to 0 (all models and the prior)",
                           "localization": loc_b, "contrasts": contrasts_b,
                           "units_gt_inside_band_only": band_only}

    # ---- masking (design 4.3): generators (phrase units, decoupled T-phrase LL) and classifiers (Δp)
    mask = {}
    for tag, name, seeds in ((f"G-FUSE_seed{S0}", "G-FUSE", [S0]), (f"G-ENC_seed{S0}", "G-ENC", [S0]),
                             *[(f"G1_seed{s}", f"G1_s{s}", [s]) for s in SEEDS]):
        p = rd / "gen" / f"phrase_{tag}.csv"
        if not p.exists():
            continue
        g = pd.read_csv(p, dtype={"unit_id": str}).set_index("unit_id")
        eff = pd.DataFrame({"RE": g["ll_OI"] - g["ll_OR"], "FF": g["ll_OI"] - g["ll_OP"], "FFgap": g["ll_OR"] - g["ll_OP"],
                            "dOR": g["ll_orig"] - g["ll_OR"], "dOI": g["ll_orig"] - g["ll_OI"], "dOP": g["ll_orig"] - g["ll_OP"]})
        if "ll_OR_e2e" in g:
            eff["RE_e2e"] = g.get("ll_OI_e2e") - g["ll_OR_e2e"]
        if "ll_ORb" in g:
            eff["RE_blur"] = g["ll_OIb"] - g["ll_ORb"]
        mask[name] = eff
        mask[name + "_eva_share_mean"] = float(g["eva_share"].mean()) if "eva_share" in g and g["eva_share"].notna().any() else None
    cls_eff = {}
    for s in SEEDS:
        p = rd / "cnn" / f"probs_seed{s}.csv"
        if not p.exists():
            continue
        pr = pd.read_csv(p, dtype={"unit_id": str})
        pk = rd / "krad" / "probs_krad.csv"
        if pk.exists():
            kk = pd.read_csv(pk, dtype={"unit_id": str})
            pr = pd.concat([pr, kk[kk["seed"].astype(int) == s]], ignore_index=True)
        cat_of = m["category_units"].set_index("unit_id")["category"]
        img_unit = m["category_units"].set_index("unit_id")["dicom_id"]

        def pval(model, cond):
            q = pr[(pr["model"] == model) & (pr["cond"] == cond) & (pr["unit_kind"] == "category")].set_index("unit_id")
            return pd.Series([q.loc[u, CAT_COL[cat_of[u]]] if u in q.index else np.nan for u in cat_of.index], index=cat_of.index)

        def porig(model):
            q = pr[(pr["model"] == model) & (pr["cond"] == "orig")].set_index("unit_id")
            return pd.Series([q.loc[img_unit[u], CAT_COL[cat_of[u]]] for u in cat_of.index], index=cat_of.index)

        def lm(*ps):
            z = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(p, 1e-6, 1 - 1e-6))  # noqa: E731
            return 1 / (1 + np.exp(-sum(z(p_) for p_ in ps) / len(ps)))

        for name, conds in (("C2", {"OR": ("C2", "OR"), "OI": ("C2", "OI"), "OP": ("C2", "OP:C2")}),
                            ("C1", {"OR": ("C1", "OR"), "OI": ("C1", "OI"), "OP": ("C1", "OP:C1")})):
            o = porig(name)
            v = {k: o - pval(*mc) for k, mc in conds.items()}
            cls_eff[f"{name}_s{s}"] = pd.DataFrame({"RE": v["OR"] - v["OI"], "FF": v["OP"] - v["OI"]})
        o = lm(porig("C2"), porig("C1"))
        v = {k: o - lm(pval("C2", c), pval("C1", c)) for k, c in (("OR", "OR"), ("OI", "OI"), ("OP", "OP:K-ENS2"))}
        eff = pd.DataFrame({"RE": v["OR"] - v["OI"], "FF": v["OP"] - v["OI"]})
        if s == S0:
            vb = {k: o - lm(pval("C2", c), pval("C1", c)) for k, c in (("ORb", "ORb"), ("OIb", "OIb"))}
            eff["RE_blur"] = vb["ORb"] - vb["OIb"]
        cls_eff[f"K-ENS2_s{s}"] = eff
        if (pr["model"] == "K-RAD").any():
            ok = porig("K-RAD")
            v = {k: ok - pval("K-RAD", c) for k, c in (("OR", "OR"), ("OI", "OI"), ("OP", "OP:K-RAD"))}
            cls_eff[f"K-RAD_s{s}"] = pd.DataFrame({"RE": v["OR"] - v["OI"], "FF": v["OP"] - v["OI"]})
            o3 = lm(porig("C2"), porig("C1"), ok)
            v = {k: o3 - lm(pval("C2", c), pval("C1", c), pval("K-RAD", c))
                 for k, c in (("OR", "OR"), ("OI", "OI"), ("OP", "OP:K-ENS3"))}
            cls_eff[f"K-ENS3_s{s}"] = pd.DataFrame({"RE": v["OR"] - v["OI"], "FF": v["OP"] - v["OI"]})
    masking = {}
    for fam, keys in (("G-FUSE", ["G-FUSE"]), ("G1", [f"G1_s{s}" for s in SEEDS]), ("G-ENC", ["G-ENC"]),
                      ("K-RAD", [f"K-RAD_s{s}" for s in SEEDS]), ("K-ENS3", [f"K-ENS3_s{s}" for s in SEEDS]),
                      ("K-ENS2", [f"K-ENS2_s{s}" for s in SEEDS]), ("C2", [f"C2_s{s}" for s in SEEDS]),
                      ("C1", [f"C1_s{s}" for s in SEEDS])):
        src = {**{k: v for k, v in mask.items() if isinstance(v, pd.DataFrame)}, **cls_eff}
        keys = [k for k in keys if k in src]
        if not keys:
            continue
        e = {}
        for c in ("RE", "FF", "FFgap", "RE_e2e", "RE_blur", "dOR", "dOI", "dOP"):
            kc = [k for k in keys if c in src[k]]
            if not kc or (len(kc) != len(keys) and c != "RE_blur"):      # blur: seed 20261015 only (A-E4-1)
                continue
            v = pd.concat([src[k][c] for k in kc], axis=1).dropna().mean(axis=1)
            e[c] = summarize(v, subj_of)
            if len(kc) > 1:
                e[c]["by_seed"] = {k: float(src[k][c].mean()) for k in kc}
        if fam in ("G-FUSE",) and mask.get("G-FUSE_eva_share_mean") is not None:
            e["eva_path_share_mean"] = mask["G-FUSE_eva_share_mean"]
        masking[fam] = e
    S["masking"] = masking

    # ---- report correctness, GFR (descriptive)
    corr = {}
    chex = pd.read_csv(d4.CHEXPERT_CSV, dtype={"study_id": str, "subject_id": str}) if part != "valsyn" else None
    study = m["images"].set_index("dicom_id")["study_id"]
    for tag, name in [(f"G-FUSE_seed{S0}", "G-FUSE"), (f"G-ENC_seed{S0}", "G-ENC")] + [(f"G1_seed{s}", f"G1_s{s}") for s in SEEDS]:
        p = rd / "gen" / f"category_{tag}.csv"
        if not p.exists():
            continue
        c = pd.read_csv(p, dtype={"unit_id": str}).set_index("unit_id")
        e = {"category_recall": summarize(c["asserted"].astype(float), subj_of)}
        hits = col(f"{name}|T-own", "pg_hit")
        c["hit_own"] = hits.reindex(c.index)
        if {"retained_OR", "retained_OI"} <= set(c.columns):
            gfr = (c["asserted"] == 1) & (c["hit_own"] == 1) & (c["retained_OR"] == 0) & (c["retained_OI"] == 1)
            e["GFR_binary"] = summarize(gfr.astype(float), subj_of)
            e["finding_loss_OR"] = summarize(1 - c["retained_OR"].dropna(), subj_of)
            e["finding_loss_OI"] = summarize(1 - c["retained_OI"].dropna(), subj_of)
        if {"own_ll_OR", "own_ll_OI"} <= set(c.columns):
            gfrc = (c["asserted"] == 1) & (c["hit_own"] == 1) & (c["own_ll_OI"] > c["own_ll_OR"])
            e["GFR_continuous"] = summarize(gfrc.astype(float), subj_of)
        lab = rd / "gen" / f"c0_chexbert_{tag}.csv"
        if chex is not None and lab.exists():
            L = pd.read_csv(lab, dtype={"dicom_id": str}).set_index("dicom_id")
            ref = chex.drop_duplicates("study_id").set_index("study_id")
            names = [c_ for c_ in LABELS if c_ in L.columns]
            ids = [d for d in L.index if study[d] in ref.index]
            Y = (ref.loc[[study[d] for d in ids], names].fillna(0).to_numpy() == 1).astype(int)
            P = (L.loc[ids, names].to_numpy() == 1).astype(int)
            tp, fp, fn = (Y & P).sum(), ((1 - Y) & P).sum(), (Y & (1 - P)).sum()
            e["chexbert_micro_f1_14_vs_official"] = float(2 * tp / max(2 * tp + fp + fn, 1))
            e["n_images_scored"] = len(ids)
        for sc, colname in (("radgraph", "radgraph_f1_partial"), ("green", "green")):
            f = rd / "scoring" / f"{sc}_{tag}.csv"
            if f.exists():
                e[f"{sc}_mean"] = float(pd.to_numeric(pd.read_csv(f)[colname], errors="coerce").mean())
        corr[name] = e
    S["report_correctness"] = corr
    S["contrasts"] = contrasts

    if frozen:
        S["families"], S["gate"] = families_and_gate(S, part)
        S["freeze_commit"] = fz["code"]["git_commit"]

    # ---- sanity checks (design 10) from the worker records
    checks: Dict[str, object] = {}
    for p in sorted((rd).glob("*/record_*.json")):
        r = json.loads(p.read_text())
        checks[p.parent.name + "/" + p.stem] = {k: r.get(k) for k in ("repeat_bit_identical", "repeat_abs_diff_max",
                                                                     "randomization", "peak_vram_mib", "runtime_s",
                                                                     "timings")
                                                if r.get(k) is not None}
    reg = pd.read_csv(rd / "regions.csv", dtype=str)
    checks["oi_levels"] = {k: reg[reg["unit_kind"] == k]["oi_level"].value_counts().sort_index().to_dict()
                           for k in ("phrase", "category")}
    checks["geometry_failures"] = int((m["images"]["geometry_ok"].astype(int) == 0).sum())
    S["checks"] = checks

    # ---- MDD inputs (design 9.5): dev patient-cluster bootstrap SE scaled to pool-confirm subjects
    n_dev = int(m["images"]["subject_id"].nunique())
    mdd = {}
    for k, v in contrasts.items():
        if v.get("se") is not None and v.get("n"):
            mdd[k] = {**m4.mdd_scaled(v["se"], v["n_subjects"], N_CONFIRM_SUBJECTS), "dev_point": v["point"]}
    for fam, e in masking.items():
        for c in ("RE", "FF"):
            if c in e and e[c].get("se") is not None:
                mdd[f"{c} {fam}"] = {**m4.mdd_scaled(e[c]["se"], e[c]["n_subjects"], N_CONFIRM_SUBJECTS),
                                     "dev_point": e[c]["point"]}
    for k, v in S.get("border_robust", {}).get("contrasts", {}).items():
        if k.startswith("dPG") and v.get("se") is not None and v.get("n"):
            mdd[f"B:{k}"] = {**m4.mdd_scaled(v["se"], v["n_subjects"], N_CONFIRM_SUBJECTS), "dev_point": v["point"]}
    S["mdd"] = {"n_subjects_dev": n_dev, "n_subjects_confirm": N_CONFIRM_SUBJECTS, "method":
                "SE of the dev patient-cluster bootstrap (B = 2000) x sqrt(dev subjects / 604); MDD = (z0.975 + z0.80) x SE",
                "contrasts": mdd}
    S["counts"] = {"images": int(len(m["images"])), "subjects": n_dev, "phrase_units": int(len(m["phrase_units"])),
                   "category_units": int(len(m["category_units"]))}
    (out_dir / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    return S


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True, choices=("valsyn", "dev", "confirm", "test"))
    p.add_argument("--md", action="store_true", help="print aggregate markdown tables of an existing summary")
    a = p.parse_args(argv)
    if a.md:
        print(render_md(json.loads((d4.RUNS / a.part / "analysis" / "summary.json").read_text())))
        return 0
    S = analyze(a.part, frozen=a.part in ("confirm", "test"))
    print(json.dumps({"thresholds": {k: v["t"] for k, v in S["thresholds"].items()},
                      "dPG": {k: round(v.get("point", float("nan")), 3) for k, v in S["contrasts"].items()
                              if k.startswith("dPG")}}, default=float))
    return 0



def render_md(S: dict) -> str:
    """Aggregate markdown tables of a summary (for POOL_DEV_FINDINGS.md)."""
    def f(e, k="point", d=3):
        v = e.get(k) if isinstance(e, dict) else None
        return "—" if v is None or (isinstance(v, float) and v != v) else f"{v:.{d}f}"

    def ci(e):
        return f"{f(e)} [{f(e, 'ci_low')}, {f(e, 'ci_high')}]" if isinstance(e, dict) and e.get("n") else "—"

    L = ["| Model / target | n units | PG | Recall@0.25 | Recall@0.50 | mIoU | CNR | energy-in-box |",
         "|---|---:|---|---|---|---|---|---|"]
    for k, e in S["localization"].items():
        L.append(f"| {k.replace('|', ' / ')} | {e['pg_hit'].get('n', 0)} | {ci(e['pg_hit'])} | {ci(e['recall@0.25'])} | {ci(e['recall@0.50'])} | "
                 f"{ci(e['iou'])} | {f(e['cnr'])} | {f(e['energy'])} |")
    L += ["", "| Contrast | point [95% CI] | n units | n subjects | MDD on confirm |", "|---|---|---:|---:|---:|"]
    for k, e in S["contrasts"].items():
        md = S["mdd"]["contrasts"].get(k, {}).get("mdd")
        L.append(f"| {k.replace('|', ' / ')} | {ci(e)} | {e.get('n', 0)} | {e.get('n_subjects', 0)} | {'—' if md is None else f'{md:.3f}'} |")
    L += ["", "| Masking (Δ = original − masked) | RE [95% CI] | FF [95% CI] | RE blur | RE end-to-end | MDD RE / FF |",
          "|---|---|---|---|---|---|"]
    for k, e in S["masking"].items():
        mr = S["mdd"]["contrasts"].get(f"RE {k}", {}).get("mdd")
        mf = S["mdd"]["contrasts"].get(f"FF {k}", {}).get("mdd")
        L.append(f"| {k} | {ci(e.get('RE', {}))} | {ci(e.get('FF', {}))} | {ci(e.get('RE_blur', {}))} | "
                 f"{ci(e.get('RE_e2e', {}))} | {'—' if mr is None else f'{mr:.3f}'} / {'—' if mf is None else f'{mf:.3f}'} |")
    L += ["", "| Generator | MS-CXR category recall (C0) | CheXbert micro-F1-14 vs official | RadGraph F1 | GFR (binary) | GFR (continuous) |",
          "|---|---|---|---|---|---|"]
    for k, e in S["report_correctness"].items():
        L.append(f"| {k} | {ci(e.get('category_recall', {}))} | {f(e, 'chexbert_micro_f1_14_vs_official')} | "
                 f"{f(e, 'radgraph_mean')} | {ci(e.get('GFR_binary', {}))} | {ci(e.get('GFR_continuous', {}))} |")
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
