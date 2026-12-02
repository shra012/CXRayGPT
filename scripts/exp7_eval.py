#!/usr/bin/env python3
"""Experiment 7 single-use evaluations (DESIGN.md sections 6-8; frozen plan), CPU except RadGraph.

``radgraph``   (xrb-radgraph venv /home/shravan/venvs/xrb-radgraph/bin/python, GPU via scripts/gpu_lock.sh) RadGraph F1 of each generated report vs the
               dataset's reference text (IU only). Logged under the evaluation plan number (10/10, D-E7-7).
``external``   external evaluation of one dataset (plan 10/10): report label F1 (IU: CheXbert micro-F1-14 vs
               the CheXbert labels of the IU reference text; VinDr / CheXpert valid: generated-report CheXbert
               labels vs radiologist labels over the dataset's label set), classifier macro-AUROC on the frozen
               AUROC labels, calibration (descriptive), paired study-level bootstrap and the frozen families
               (P-E7, X-sec on IU; X-rep, X-cls on VinDr; CheXpert valid descriptive).
``robustness`` T17: one evaluation of the audit_test robustness outputs (families R and R-ext), clean = Phase 7.

``--preflight`` runs ``external`` / ``radgraph`` on the 16-study MIMIC val preflight run (val references, no
guard) to check the code path. Outputs are aggregates only (no ids, no text); row-level RadGraph scores go to
the git-ignored run directory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import CHEXBERT_COLUMNS, LABEL_COLUMNS, LABELS, PRIMARY_IDX, PROB_COLUMNS  # noqa: E402
from xraybench import metrics as M  # noqa: E402
from xraybench.report_metrics import binarize_chexbert, chexbert_f1_fn  # noqa: E402
from xraybench.stats import PatientBootstrap, holm, paired_p_value, percentile_ci  # noqa: E402

E7 = REPO / "experiments/experiment7"
EXT = E7 / "runs/external"
RES = E7 / "results"
B, SEED = 2000, 20261015
REPORT_SYS = ("G-ENC", "G1", "LLaVA-Rad", "Lstar")
CLS_SYS = ("K-ENS3", "C2", "C1", "K-RAD", "C4-lab")
CONTAMINATED = {"iu": ["LLaVA-Rad"], "chexpert_valid": ["G-ENC", "K-ENS3", "K-RAD", "LLaVA-Rad"], "vindr_test": []}
S2 = REPO / "experiments/experiment2/runs"
REF_TEST = S2 / "scoring/test/chexbert/ref_target_original_test.csv"
REF_VAL = S2 / "scoring/chexbert/ref_target_original_val.csv"


# ------------------------------------------------------------------ helpers
def summ(point, reps) -> dict:
    lo, hi = percentile_ci(reps)
    return {"point": float(point), "ci_low": lo, "ci_high": hi, "se_boot": float(np.nanstd(reps, ddof=1)),
            "n_dropped": int(np.isnan(reps).sum())}


def delta(pa, pb, ra, rb) -> dict:
    """b - a."""
    s = summ(pb - pa, rb - ra)
    s["p_value"] = paired_p_value(rb - ra)
    return s


def run_boot(fns: Dict[str, callable], subjects) -> (Dict[str, Dict[str, float]], Dict[str, Dict[str, np.ndarray]]):
    boot = PatientBootstrap(np.asarray(subjects), n_boot=B, seed=SEED)
    n = boot.n_studies
    points = {k: {m: float(np.asarray(v).reshape(-1)[0]) for m, v in f(np.ones((1, n))).items()} for k, f in fns.items()}
    reps: Dict[str, Dict[str, np.ndarray]] = {k: {} for k in fns}
    for rows in boot.chunks():
        W = boot.weights(rows)
        for k, f in fns.items():
            for m, v in f(W).items():
                reps[k].setdefault(m, np.full(B, np.nan))[rows] = v
    return points, reps


def macro_auroc_fn(Y, P_seeds, cols):
    def fn(W=None):
        vals = [np.nanmean(np.stack([M.auroc(Y[:, j], P[:, j], W) for j in cols], 0), 0) for P in P_seeds.values()]
        return {"macro_auroc": np.mean(vals, 0)}
    return fn


def label_f1_fn(Rb, Gb, cols):
    names = [LABELS[j] for j in cols]
    f = chexbert_f1_fn(Rb[:, cols], Gb[:, cols], label_names=names, subset5=())
    tag = "14" if len(cols) == 14 else str(len(cols))

    def fn(W=None):
        r = f(W)
        return {"micro_f1": r[f"chexbert_micro_f1_{tag}"], "macro_f1": r[f"chexbert_macro_f1_{tag}"],
                "micro_precision": r[f"chexbert_micro_precision_{tag}"], "micro_recall": r[f"chexbert_micro_recall_{tag}"],
                **{f"f1/{n}": r[f"chexbert_f1/{n}"] for n in names}}
    return fn


def gen_codes(run: Path, name: str, ids: List[str]) -> np.ndarray:
    g = pd.read_csv(run / "generations" / f"{name}.csv", dtype={"study_id": str}, keep_default_na=False)
    lab = pd.read_csv(run / "chexbert" / f"{name}.csv", dtype={"study_id": str})
    if len(lab) != len(g) or (lab["study_id"].to_numpy() != g["study_id"].to_numpy()).any():
        raise SystemExit(f"{name}: CheXbert rows do not match generation rows")
    lab = lab.drop_duplicates("study_id").set_index("study_id")
    if set(ids) - set(lab.index):
        raise SystemExit(f"{name}: studies missing")
    empty = float((g["generated_report"].str.strip() == "").mean())
    return binarize_chexbert(lab.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero").astype(float), empty


def cls_probs(run: Path, name: str, ids: List[str]) -> Dict[int, np.ndarray]:
    files = [run / "classifiers" / "K-ENS3_seeds3.csv"] if name == "K-ENS3" else \
        sorted((run / "classifiers").glob(f"{name}_seed*.csv"))
    files = [f for f in files if f.suffix == ".csv"]
    d = pd.concat([pd.read_csv(f, dtype={"study_id": str, "key": str}) for f in files])
    if "key" in d.columns:
        d = d[~d["key"].str.startswith("orig|")]
    out = {}
    for s, g in d.groupby("seed"):
        g = g.drop_duplicates("study_id").set_index("study_id")
        if set(ids) - set(g.index):
            raise SystemExit(f"{name}: studies missing")
        out[int(s)] = g.loc[ids, list(PROB_COLUMNS)].to_numpy(float)
    return out


def calibration(Y, P_seeds, cols) -> dict:
    ece, bri, citl = [], [], []
    for P in P_seeds.values():
        ece.append(float(np.nanmean(M.ece(Y[:, cols], P[:, cols])[0])))
        bri.append(float(np.nanmean(M.brier(Y[:, cols], P[:, cols])[0])))
        citl.append(float(np.nanmean(Y[:, cols].mean(0) - P[:, cols].mean(0))))
    return {"ece15_macro": float(np.mean(ece)), "brier_macro": float(np.mean(bri)),
            "calibration_in_the_large_macro": float(np.mean(citl))}


# ------------------------------------------------------------------ guard
def ext_guard(ds: str, analysis_what: str, model_id: str, n: int):
    from xraybench import exp7_external as X

    X.guard_external_access(ds, manifest_path=EXT / ds / "manifest.csv", analysis="evaluation", model_id=model_id,
                            reason=f"Exp7 planned external access 10/10 ({ds}): {analysis_what}", kind="access",
                            n_items=n)


# ------------------------------------------------------------------ radgraph
def cmd_radgraph(args) -> int:
    from xraybench import radgraph_scorer as RGS

    if args.preflight:
        run = E7 / "runs/preflight/mimic_val"
        ref = pd.read_csv(run / "reference_text.csv", dtype={"study_id": str}, keep_default_na=False)
    else:
        if args.dataset != "iu":
            raise SystemExit("RadGraph is planned for IU only")
        run = EXT / "iu/run"
        ref = pd.read_csv(EXT / "iu/reference_text.csv", dtype={"study_id": str}, keep_default_na=False)
        ext_guard("iu", "RadGraph F1 scoring of G-ENC, G1, LLaVA-Rad, L* vs IU reference text", "RadGraph",
                  len(ref))
    ref = ref.set_index("study_id")["generated_report"]
    ann = RGS.RadGraphAnnotator(RGS.PRIMARY_MODEL, device=args.device,
                                cache_path=REPO / "data/cache/exp7/radgraph_annotations.json.gz")  # own cache, not Exp 2
    (run / "radgraph").mkdir(exist_ok=True)
    rec = {}
    for name in REPORT_SYS:
        g = pd.read_csv(run / "generations" / f"{name}.csv", dtype={"study_id": str}, keep_default_na=False)
        t0 = time.time()
        sc = RGS.score_pairs(g["generated_report"].astype(str).tolist(), ref.loc[g["study_id"]].astype(str).tolist(), ann)
        pd.DataFrame({"study_id": g["study_id"], **sc}).to_csv(run / "radgraph" / f"{name}.csv", index=False)
        rec[name] = {"rows": len(g), "seconds": round(time.time() - t0, 1)}
    print(json.dumps(rec))
    return 0


# ------------------------------------------------------------------ external
def cmd_external(args) -> int:
    ds = "mimic_val" if args.preflight else args.dataset
    if args.preflight:
        run = E7 / "runs/preflight/mimic_val"
        ids = pd.read_csv(run / "realised.csv", dtype=str)["study_id"].tolist()
        rc = pd.read_csv(REF_VAL, dtype={"study_id": str}).drop_duplicates("study_id").set_index("study_id")
        Rb = binarize_chexbert(rc.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero").astype(float)
        Rmask = np.ones_like(Rb, dtype=bool)
        lab_set = {"macro_labels": list(LABELS), "primary_auroc_labels": [LABELS[j] for j in PRIMARY_IDX]}
        has_text = True
    else:
        run = EXT / ds / "run"
        ids = pd.read_csv(EXT / ds / "manifest.csv", dtype={"study_id": str})["study_id"].tolist()
        ext_guard(ds, "evaluation of all systems, one invocation", "all", len(ids))
        has_text = ds == "iu"
        if has_text:
            rc = pd.read_csv(EXT / "iu/chexbert_reference.csv", dtype={"study_id": str}).drop_duplicates("study_id")
            rc = rc.set_index("study_id")
            Rb = binarize_chexbert(rc.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero").astype(float)
            Rmask = np.ones_like(Rb, dtype=bool)
            lab_set = json.loads((E7 / "build/iu_labels.json").read_text())["label_set"]
        else:
            lb = pd.read_csv(EXT / ds / "labels.csv", dtype={"study_id": str}).set_index("study_id").loc[ids, list(LABELS)]
            Rmask = lb.notna().to_numpy()
            Rb = (lb.fillna(0).to_numpy() == 1).astype(float)
            bj = "vindr_labels.json" if ds == "vindr_test" else "chexpert_valid_build.json"
            lab_set = json.loads((E7 / "build" / bj).read_text())["label_set"]
    t0 = time.time()
    f1_cols = list(range(14)) if has_text else [LABELS.index(n) for n in lab_set["macro_labels"]]
    auc_cols = [LABELS.index(n) for n in lab_set.get("primary_auroc_labels", lab_set["macro_labels"])]
    if not Rmask[:, f1_cols].all() or not Rmask[:, auc_cols].all():
        raise SystemExit("missing reference labels inside the evaluated label set")
    Y = Rb.astype(int)
    out = {"dataset": ds, "n_studies": len(ids), "bootstrap": "study level (no patient ids), B=2000, seed 20261015",
           "report_metric": "CheXbert micro-F1-14 vs reference CheXbert" if has_text else
           f"label micro-F1 over {len(f1_cols)} labels, generated-report CheXbert (U-Zero) vs radiologist labels",
           "f1_labels": [LABELS[j] for j in f1_cols], "auroc_labels": [LABELS[j] for j in auc_cols],
           "contaminated": CONTAMINATED.get(ds, []), "reports": {}, "classifiers": {}, "families": {},
           "descriptive_deltas": {}, "calibration": {}, "report_assertion_minus_prevalence": {}}
    fns, empties, G = {}, {}, {}
    for s in REPORT_SYS:
        if (run / "chexbert" / f"{s}.csv").exists():
            G[s], empties[s] = gen_codes(run, s, ids)
            fns[s] = label_f1_fn(Rb, G[s], f1_cols)
    P = {}
    for c in CLS_SYS:
        try:
            P[c] = cls_probs(run, c, ids)
        except (ValueError, SystemExit, FileNotFoundError):
            continue
        fns[c] = macro_auroc_fn(Y, P[c], auc_cols)
    rg = {}
    if has_text and (run / "radgraph").exists():
        for s in REPORT_SYS:
            f = run / "radgraph" / f"{s}.csv"
            if f.exists():
                d = pd.read_csv(f, dtype={"study_id": str}).drop_duplicates("study_id").set_index("study_id")
                rg[s] = d.loc[ids, "radgraph_f1_partial"].to_numpy(float)
                fns[f"rg:{s}"] = (lambda x: (lambda W=None: {"radgraph_f1_partial":
                                  (M.as_weights(W, len(x)) @ x) / M.as_weights(W, len(x)).sum(1)}))(rg[s])
    points, reps = run_boot(fns, ids)
    for s in G:
        out["reports"][s] = {k: summ(points[s][k], reps[s][k]) for k in points[s]}
        out["reports"][s]["empty_output_rate"] = empties[s]
        if f"rg:{s}" in points:
            out["reports"][s]["radgraph_f1_partial"] = summ(points[f"rg:{s}"]["radgraph_f1_partial"],
                                                            reps[f"rg:{s}"]["radgraph_f1_partial"])
        out["report_assertion_minus_prevalence"][s] = {LABELS[j]: float(G[s][:, j].mean() - Rb[:, j].mean())
                                                       for j in f1_cols}
    for c in P:
        out["classifiers"][c] = {"macro_auroc": summ(points[c]["macro_auroc"], reps[c]["macro_auroc"]),
                                 "seeds": sorted(P[c])}
        out["calibration"][c] = calibration(Y, P[c], auc_cols)

    def d(a, b, key):
        return delta(points[a][key], points[b][key], reps[a][key], reps[b][key])

    fam = out["families"]
    if ds in ("iu", "mimic_val"):
        if {"G-ENC", "G1"} <= set(G):
            fam["P-E7"] = {"G-ENC - G1 micro_f1_14": d("G1", "G-ENC", "micro_f1")}
            fam["P-E7"]["success"] = bool(fam["P-E7"]["G-ENC - G1 micro_f1_14"]["ci_low"] > 0)
        if {"rg:G-ENC", "rg:G1"} <= set(points):
            fam["X-sec"] = {"G-ENC - G1 radgraph_f1_partial": d("rg:G1", "rg:G-ENC", "radgraph_f1_partial")}
    if ds in ("vindr_test", "mimic_val"):
        xr = {}
        if {"G-ENC", "LLaVA-Rad"} <= set(G):
            xr["G-ENC - LLaVA-Rad label_micro_f1"] = d("LLaVA-Rad", "G-ENC", "micro_f1")
        if {"G-ENC", "G1"} <= set(G):
            xr["G-ENC - G1 label_micro_f1"] = d("G1", "G-ENC", "micro_f1")
        fam["X-rep"] = {**xr, "holm": holm({k: v["p_value"] for k, v in xr.items()}, alpha=0.05)}
        if {"K-ENS3", "C2"} <= set(P):
            fam["X-cls"] = {"K-ENS3 - C2 macro_auroc": d("C2", "K-ENS3", "macro_auroc")}
    for a, b in (("LLaVA-Rad", "G-ENC"), ("G1", "G-ENC"), ("Lstar", "G-ENC"), ("Lstar", "G1")):
        if {a, b} <= set(G):
            out["descriptive_deltas"][f"{b} - {a} micro_f1"] = d(a, b, "micro_f1")
    for a, b in (("C2", "K-ENS3"), ("C1", "K-ENS3"), ("K-RAD", "K-ENS3")):
        if {a, b} <= set(P):
            out["descriptive_deltas"][f"{b} - {a} macro_auroc"] = d(a, b, "macro_auroc")
    out["seconds"] = round(time.time() - t0, 1)
    from xraybench.exp7_external import safe_aggregate

    RES.mkdir(parents=True, exist_ok=True)
    dest = (E7 / "runs/preflight/eval_mimic_val.json") if args.preflight else RES / f"external_{ds}.json"
    dest.write_text(json.dumps(safe_aggregate(out), indent=1) + "\n")
    print(json.dumps({"dataset": ds, "reports": {s: round(v["micro_f1"]["point"], 4) for s, v in out["reports"].items()},
                      "classifiers": {c: round(v["macro_auroc"]["point"], 4) for c, v in out["classifiers"].items()},
                      "families": {f: {k: [round(v["point"], 4), round(v["ci_low"], 4), round(v["ci_high"], 4),
                                           round(v["p_value"], 4)] for k, v in x.items() if isinstance(v, dict) and "point" in v}
                                   for f, x in fam.items()}}))
    return 0


# ------------------------------------------------------------------ robustness (T17)
def cmd_robustness(args) -> int:
    S2B = REPO / "experiments/experiment2b/runs/test"
    if args.preflight:      # R-val outputs: clean = their own C0 rows; LLaVA-Rad slot = G1; levels = val levels 3-5
        run = E7 / "runs/robustness/val"
        pf = E7 / "runs/preflight/robustness"
        pf.mkdir(parents=True, exist_ok=True)
        clean_files = {}
        for name in ("G-ENC", "G1"):
            g = pd.read_csv(run / "generations" / f"{name}.csv", dtype={"study_id": str}, keep_default_na=False)
            lab = pd.read_csv(run / "chexbert" / f"{name}.csv", dtype={"study_id": str})
            lab[(g["condition"] == "C0").to_numpy()].to_csv(pf / f"clean_{name}.csv", index=False)
            clean_files[name] = pf / f"clean_{name}.csv"
        clean_files["LLaVA-Rad"] = clean_files["G1"]
        studies = pd.read_csv(run / "studies.csv", dtype=str)["study_id"].tolist()
        rext = sorted(studies)[:100]
        rc = pd.read_csv(REF_VAL, dtype={"study_id": str}).drop_duplicates("study_id").set_index("study_id")
        realised_csv, level_key, llava_name = run / "rval.realised.csv", "val_level", "G1"
        clean_cls = {}
    else:
        run = E7 / "runs/robustness/test"
        if not args.test_run or not (args.reason or "").startswith("Exp7 planned access T17/17:"):
            raise SystemExit("T17 needs --test-run --reason 'Exp7 planned access T17/17: ...'")
        from xraybench.evaluate import guard_split_access

        guard_split_access("test", True, args.reason, experiment="experiment7", analysis="robustness_evaluation",
                           model_id="exp7:robustness", seeds=(SEED,))
        studies = pd.read_csv(run / "studies.csv", dtype=str)["study_id"].tolist()
        rext = sorted(set(pd.read_csv(run / "rext.realised.csv", dtype=str)["study_id"]))
        rc = pd.read_csv(REF_TEST, dtype={"study_id": str}).drop_duplicates("study_id").set_index("study_id")
        clean_files = {"G-ENC": S2B / "scoring/chexbert/G-ENC_seed20261015_test_ckpt100.csv",
                       "G1": S2 / "scoring/test/chexbert/G1_seed20261015_test_ckpt50.csv",
                       "LLaVA-Rad": S2 / "scoring/test/chexbert/EXT_test.csv"}
        realised_csv, level_key, llava_name = run / "rtest.realised.csv", "level", "LLaVA-Rad"
        clean_cls = {"K-ENS3": S2B / "classifier/K-ENS3_test_seeds3.csv",
                     "C2": S2 / "scoring/test/merged/C2_test_seeds3.csv",
                     "C1": S2 / "scoring/test/merged/C1_test_seeds3.csv"}
    # preflight: val sweep levels v2/v3/v4 are the frozen SSIM 0.95/0.85/0.70 = test L1/L2/L3
    vm = {"v2": "L1", "v3": "L2", "v4": "L3"} if args.preflight else {}

    def VMAP(c):
        f, _, lv = c.partition("|")
        return f"{f}|{vm.get(lv, lv)}"
    t0 = time.time()
    man = pd.read_csv(REPO / "experiments/experiment1/locked_cohort/manifest.csv", dtype={"study_id": str, "subject_id": str})
    man = man.set_index("study_id")
    fams = [f"R{i}" for i in range(1, 7)]
    out = {"population": {"audit_test_studies": len(studies), "rext_studies": len(rext)}, "clean": "Phase 7 outputs",
           "mode": "end-to-end", "reports": {}, "classifiers": {}, "families": {}}

    def codes_frame(path):
        c = pd.read_csv(path, dtype={"study_id": str}).drop_duplicates("study_id").set_index("study_id")
        return c

    def cond_codes(name):
        name = llava_name if name == "LLaVA-Rad" else name
        g = pd.read_csv(run / "generations" / f"{name}.csv", dtype={"study_id": str}, keep_default_na=False)
        lab = pd.read_csv(run / "chexbert" / f"{name}.csv", dtype={"study_id": str})
        if len(lab) != len(g):
            raise SystemExit(f"{name}: CheXbert rows differ from generation rows")
        lab["condition"] = g["condition"].to_numpy()
        lab["empty"] = (g["generated_report"].str.strip() == "").to_numpy()
        lab = lab[lab["condition"] != "C0"]
        lab["condition"] = lab["condition"].map(lambda c: VMAP(c))
        return lab

    def report_fns(name, pop):
        lab = cond_codes(name)
        Rb = binarize_chexbert(rc.loc[pop, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero").astype(float)
        c0 = codes_frame(clean_files[name]).loc[pop, list(CHEXBERT_COLUMNS)].to_numpy()
        fns = {"C0": chexbert_f1_fn(Rb, binarize_chexbert(c0, "u_zero").astype(float))}
        extra = {}
        for cond, g in lab.groupby("condition"):
            g = g.drop_duplicates("study_id").set_index("study_id")
            if not set(pop) <= set(g.index):
                continue
            Gc = binarize_chexbert(g.loc[pop, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero").astype(float)
            fns[cond] = chexbert_f1_fn(Rb, Gc)
            extra[cond] = {"empty_output_rate": float(g.loc[pop, "empty"].mean()),
                           "any_label_flip_rate_vs_clean": float((np.abs(Gc - binarize_chexbert(c0, "u_zero")).sum(1) > 0).mean())}
        return fns, extra

    key = "chexbert_micro_f1_14"
    subj = man.loc[studies, "subject_id"].to_numpy()
    allf = {}
    extras = {}
    for name in ("G-ENC", "G1"):
        fns, extras[name] = report_fns(name, studies)
        for c, f in fns.items():
            allf[f"{name}|{c}"] = (lambda f: (lambda W=None: {key: f(W)[key]}))(f)
    points, reps = run_boot(allf, studies)
    rep = out["reports"]
    for name in ("G-ENC", "G1"):
        rep[name] = {}
        for k in points:
            if k.startswith(name + "|"):
                c = k.split("|", 1)[1]
                rep[name][c] = summ(points[k][key], reps[k][key])
                if c != "C0":
                    rep[name][c]["delta_from_clean"] = delta(points[f"{name}|C0"][key], points[k][key],
                                                             reps[f"{name}|C0"][key], reps[k][key])
                    rep[name][c].update(extras[name].get(c, {}))
    # family R: level 3, (G-ENC delta) - (G1 delta)
    R = {}
    for f in fams:
        c = f"{f}|L3"
        if f"G-ENC|{c}" in points and f"G1|{c}" in points:
            pa = points[f"G-ENC|{c}"][key] - points["G-ENC|C0"][key]
            pb = points[f"G1|{c}"][key] - points["G1|C0"][key]
            ra = reps[f"G-ENC|{c}"][key] - reps["G-ENC|C0"][key]
            rb = reps[f"G1|{c}"][key] - reps["G1|C0"][key]
            R[f"{f} L3: dG-ENC - dG1"] = delta(pb, pa, rb, ra)
    out["families"]["R"] = {**R, "holm": holm({k: v["p_value"] for k, v in R.items()}, alpha=0.05)}
    # family R-ext on the reduced subset
    if (run / f"generations/{llava_name}.csv").exists():
        allx = {}
        for name in ("G-ENC", "LLaVA-Rad"):
            fns, ex = report_fns(name, rext)
            extras[f"{name}@rext"] = ex
            for c, f in fns.items():
                allx[f"{name}|{c}"] = (lambda f: (lambda W=None: {key: f(W)[key]}))(f)
        px, rx = run_boot(allx, rext)
        RX, lr = {}, {}
        for k in px:
            if k.startswith("LLaVA-Rad|"):
                lr[k.split("|", 1)[1]] = summ(px[k][key], rx[k][key])
        out["reports"]["LLaVA-Rad@rext"] = lr
        out["reports"]["G-ENC@rext"] = {k.split("|", 1)[1]: summ(px[k][key], rx[k][key]) for k in px if k.startswith("G-ENC|")}
        for f in ("R1", "R2", "R4"):
            for L in (2, 3):
                c = f"{f}|L{L}"
                if f"G-ENC|{c}" in px and f"LLaVA-Rad|{c}" in px:
                    pa = px[f"G-ENC|{c}"][key] - px["G-ENC|C0"][key]
                    pb = px[f"LLaVA-Rad|{c}"][key] - px["LLaVA-Rad|C0"][key]
                    ra = rx[f"G-ENC|{c}"][key] - rx["G-ENC|C0"][key]
                    rb = rx[f"LLaVA-Rad|{c}"][key] - rx["LLaVA-Rad|C0"][key]
                    RX[f"{f} L{L}: dG-ENC - dLLaVA-Rad"] = delta(pb, pa, rb, ra)
        out["families"]["R-ext"] = {**RX, "holm": holm({k: v["p_value"] for k, v in RX.items()}, alpha=0.05)}
    # classifiers (descriptive): macro-AUROC-9 per condition, clean = Phase 7 test predictions
    Y = man.loc[studies, list(LABEL_COLUMNS)].to_numpy().astype(int)
    real = pd.read_csv(realised_csv, dtype=str, keep_default_na=False)
    real["cond"] = [VMAP(f"{json.loads(p)['family']}|{json.loads(p)[level_key]}") for p in real["params_json"]]
    cf = {}
    for model in ("K-ENS3", "C2", "C1", "K-RAD", "C4-lab"):
        files = [run / "classifiers/K-ENS3_seeds3.csv"] if model == "K-ENS3" else sorted((run / "classifiers").glob(f"{model}_seed*.csv"))
        files = [f for f in files if f.suffix == ".csv"]
        if not files:
            continue
        d = pd.concat([pd.read_csv(f, dtype={"study_id": str, "key": str}) for f in files])
        conds = {"C0r": [f"orig|{s}" for s in studies]}
        for cond, g in real.groupby("cond"):
            conds[cond] = g.set_index("study_id").loc[studies, "key"].tolist()
        for cond, keys in conds.items():
            Pd = {int(s): gs.drop_duplicates("key").set_index("key").reindex(keys)[list(PROB_COLUMNS)].to_numpy(float)
                  for s, gs in d.groupby("seed")}
            if any(np.isnan(p).all() for p in Pd.values()):
                continue
            cf[f"{model}|{cond}"] = macro_auroc_fn(Y, Pd, list(PRIMARY_IDX))
        if model in clean_cls:
            cc = pd.read_csv(clean_cls[model], dtype={"study_id": str})
            Pc = {int(s): g.drop_duplicates("study_id").set_index("study_id").loc[studies, list(PROB_COLUMNS)].to_numpy(float)
                  for s, g in cc.groupby("seed")}
            cf[f"{model}|C0"] = macro_auroc_fn(Y, Pc, list(PRIMARY_IDX))
    pc, rcl = run_boot(cf, studies)
    for k in pc:
        m, c = k.split("|", 1)
        e = out["classifiers"].setdefault(m, {})
        e[c] = summ(pc[k]["macro_auroc"], rcl[k]["macro_auroc"])
    for m, e in out["classifiers"].items():
        base = f"{m}|C0" if f"{m}|C0" in pc else f"{m}|C0r"
        for c in e:
            if f"{m}|{c}" != base and c not in ("C0", "C0r"):
                e[c]["delta_from_clean"] = delta(pc[base]["macro_auroc"], pc[f"{m}|{c}"]["macro_auroc"],
                                                 rcl[base]["macro_auroc"], rcl[f"{m}|{c}"]["macro_auroc"])
        e["clean_reference"] = base.split("|")[1]
    # retained performance (mean over levels of metric / clean), reports
    for name in ("G-ENC", "G1"):
        out["reports"][name]["retained"] = {f: float(np.mean([rep[name][f"{f}|L{L}"]["point"] for L in (1, 2, 3)
                                                              if f"{f}|L{L}" in rep[name]]) / rep[name]["C0"]["point"])
                                            for f in fams}
    out["seconds"] = round(time.time() - t0, 1)
    from xraybench.exp7_external import safe_aggregate

    RES.mkdir(parents=True, exist_ok=True)
    (E7 / "runs/preflight/robustness/robustness_val.json" if args.preflight else RES / "robustness_test.json").write_text(json.dumps(safe_aggregate(out), indent=1) + "\n")
    print(json.dumps({f: {k: [round(v["point"], 4), round(v["p_value"], 4)] for k, v in x.items() if k != "holm"}
                      for f, x in out["families"].items()}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("radgraph")
    r.add_argument("--dataset", choices=("iu",), default="iu")
    r.add_argument("--preflight", action="store_true")
    r.add_argument("--device", default="cuda")
    e = sub.add_parser("external")
    e.add_argument("--dataset", choices=("iu", "chexpert_valid", "vindr_test"))
    e.add_argument("--preflight", action="store_true")
    t = sub.add_parser("robustness")
    t.add_argument("--test-run", action="store_true")
    t.add_argument("--reason", default=None)
    t.add_argument("--preflight", action="store_true")
    a = p.parse_args(argv)
    if a.cmd in ("radgraph", "external") and not a.preflight and not a.dataset:
        raise SystemExit("--dataset or --preflight")
    return {"radgraph": cmd_radgraph, "external": cmd_external, "robustness": cmd_robustness}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
