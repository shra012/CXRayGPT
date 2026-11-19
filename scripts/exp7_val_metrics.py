#!/usr/bin/env python3
"""Experiment 7 val-only summaries (CPU). Aggregates only; nothing here touches test or scores external data.

``preflight --run <dir>``     external-pipeline preflight on MIMIC val (kind=file rows): rows, empty-output
                              rate, VRAM, and agreement with the stored Exp 2 / 2b val outputs of the same
                              studies (classifier max |dp|, label agreement, exact text match rate).
``format-check --run <dir>``  external 20-image format check: shapes / rows / non-empty / VRAM only (no
                              metric, no label), written to JSON; then ``--delete`` removes outputs + cache.
``rval --run <dir>``          R-val robustness sweep on audit_val (descriptive): per system x family x level
                              CheXbert micro-F1-14 (U-Zero, vs target_original), K-ENS3 / C2 / C1 / K-RAD
                              macro-AUROC-9 (3-seed mean), deltas from clean (C0 rows on the same studies),
                              label flip rates vs clean, mean SSIM where known.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import CHEXBERT_COLUMNS, PRIMARY_IDX, PROB_COLUMNS  # noqa: E402
from xraybench import metrics as M  # noqa: E402
from xraybench.exp7_external import safe_aggregate  # noqa: E402
from xraybench.report_metrics import binarize_chexbert, chexbert_f1_fn  # noqa: E402

E7 = REPO / "experiments" / "experiment7"
OUT = E7 / "build"
E2P = REPO / "experiments/experiment2/predictions"
REF_VAL = REPO / "experiments/experiment2/runs/scoring/chexbert/ref_target_original_val.csv"
STORED_GEN = {"G-ENC": REPO / "experiments/experiment2b/runs/step2/generations/G-ENC_seed20261015_valsel_ckpt100.csv",
              "G1": REPO / "experiments/experiment2/runs/generations/G1_seed20261015_valfull_ckpt50.csv",
              "Lstar": REPO / "experiments/experiment2b/runs/step2/generations/G3-C2lab_seed20261015_valsel_ckpt50.csv"}
STORED_CLS = {"C2": E2P / "C2_val_seeds3.csv", "C1": E2P / "C1_val_seeds3.csv", "C4-lab": E2P / "C4-lab_val_seeds3.csv",
              "K-RAD": REPO / "experiments/experiment2b/runs/classifier/K-RAD_val_seeds3.csv"}


def _rec(path: Path):
    p = Path(str(path)[:-4] + ".json") if str(path).endswith(".csv") else None
    for c in (p, Path(str(path) + ".json")):
        if c is not None and c.exists():
            return json.loads(c.read_text())
    return {}


def _vram(rec):
    v = rec.get("peak_vram") or rec.get("peak_vram_mib")
    return v.get("max_allocated_mib", v) if isinstance(v, dict) else v


def gen_summary(f: Path):
    d = pd.read_csv(f, keep_default_na=False)
    rec = _rec(f)
    return {"rows": int(len(d)), "empty_output_rate": float((d["generated_report"].astype(str).str.strip() == "").mean()),
            "mean_new_tokens": float(pd.to_numeric(d["n_new_tokens"]).mean()),
            "seconds_per_row": rec.get("seconds_per_study"), "peak_vram": _vram(rec)}


def cmd_preflight(args) -> int:
    run = args.run
    out = {"what": "external-pipeline preflight on 16 MIMIC val studies (kind=file rows = stored JPEG read as an "
                   "external file; no orig rows)", "generations": {}, "classifiers": {}}
    for f in sorted((run / "generations").glob("*.csv")):
        s = gen_summary(f)
        sys_ = f.stem
        if sys_ in STORED_GEN:
            mine = pd.read_csv(f, dtype={"study_id": str}, keep_default_na=False).set_index("study_id")
            ref = pd.read_csv(STORED_GEN[sys_], dtype={"study_id": str}, keep_default_na=False)
            ref = ref[ref["seed"].astype(str) == "20261015"] if "seed" in ref else ref
            ref = ref.drop_duplicates("study_id").set_index("study_id")
            common = [i for i in mine.index if i in ref.index]
            s["stored_val_rows_compared"] = len(common)
            s["exact_text_match_rate_vs_stored_val"] = (float(np.mean([mine.loc[i, "generated_report"] ==
                                                                       ref.loc[i, "generated_report"] for i in common]))
                                                        if common else None)
        out["generations"][sys_] = s
    for f in sorted((run / "classifiers").glob("*_seed*.csv")):
        model, seed = f.stem.rsplit("_seed", 1)
        if model not in STORED_CLS:
            continue
        d = pd.read_csv(f, dtype={"study_id": str})
        st = pd.read_csv(STORED_CLS[model], dtype={"study_id": str})
        st = st[st["seed"].astype(str) == seed].drop_duplicates("study_id").set_index("study_id")
        P = d[list(PROB_COLUMNS)].to_numpy(float)
        Q = st.loc[d["study_id"], list(PROB_COLUMNS)].to_numpy(float)
        rec = {"rows": int(len(d)), "max_abs_prob_diff_vs_stored_val": float(np.abs(P - Q).max()),
               "mean_abs_prob_diff": float(np.abs(P - Q).mean())}
        if model == "C2" and seed == "20261015":
            lab = pd.read_csv(REPO / "experiments/experiment2b/runs/c2lab_labels_seed20261015/val_labels.csv",
                              dtype={"study_id": str}).drop_duplicates("study_id").set_index("study_id")
            pc = [c for c in d.columns if c.startswith("pred_")]
            rec["c2lab_label_agreement"] = float((d[pc].to_numpy() == lab.loc[d["study_id"], pc].to_numpy()).mean())
        if model == "C4-lab":
            pc = [c for c in d.columns if c.startswith("pred_")]
            ld = REPO / "experiments/experiment2/runs/c4lab_labels_seed20261015"
            lf = next(iter(sorted(ld.glob("val*.csv"))), None)
            if lf is not None:
                lab = pd.read_csv(lf, dtype={"study_id": str}).drop_duplicates("study_id").set_index("study_id")
                rec["c4lab_label_agreement"] = float((d[pc].to_numpy() == lab.loc[d["study_id"], pc].to_numpy()).mean())
        out["classifiers"][f"{model}_seed{seed}"] = rec
    for c in ("eva", "raddino"):
        meta = REPO / "data/cache/exp7" / args.cache_tag / c / "meta.json"
        if meta.exists():
            m = json.loads(meta.read_text())
            out[f"cache_{c}"] = {"rows": m.get("rows"), "complete": m.get("complete"),
                                 "bit_identity_check": (m.get("bit_identity_check") or {}).get("bit_identical")}
    (OUT / "preflight_mimic_val.json").write_text(json.dumps(safe_aggregate(out), indent=1, default=str) + "\n")
    print(json.dumps(out, default=str)[:3000])
    return 0


def cmd_format_check(args) -> int:
    run = args.run
    out = {"what": f"external format check ({args.dataset}): no metric, no label; outputs deleted after this summary",
           "generations": {}, "classifiers": {}, "caches": {}}
    for f in sorted((run / "generations").glob("*.csv")):
        out["generations"][f.stem] = gen_summary(f)
    for f in sorted((run / "classifiers").glob("*.csv")):
        d = pd.read_csv(f)
        P = d[list(PROB_COLUMNS)].to_numpy(float)
        out["classifiers"][f.stem] = {"rows": int(len(d)), "probs_finite_in_0_1": bool(np.isfinite(P).all() and
                                                                                       (P >= 0).all() and (P <= 1).all()),
                                      "has_pred_columns": any(c.startswith("pred_") for c in d.columns)}
    cache = REPO / "data/cache/exp7" / args.cache_tag
    for c in ("eva", "raddino"):
        meta = cache / c / "meta.json"
        if meta.exists():
            m = json.loads(meta.read_text())
            out["caches"][c] = {"rows": m.get("rows"), "complete": m.get("complete"), "shapes": m.get("shapes")}
    (OUT / f"format_check_{args.dataset}.json").write_text(json.dumps(safe_aggregate(out), indent=1, default=str) + "\n")
    print(json.dumps(out, default=str)[:3000])
    if args.delete:
        shutil.rmtree(run)
        shutil.rmtree(cache, ignore_errors=True)
        print("[format-check] outputs and cache deleted")
    return 0


def _codes(path, keys, key_col):
    d = pd.read_csv(path, dtype={"study_id": str, key_col: str})
    return binarize_chexbert(d.set_index(key_col).loc[keys, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero")


def cmd_rval(args) -> int:
    run = args.run
    real = pd.read_csv(args.realised, dtype=str, keep_default_na=False)
    real["family"] = [json.loads(p)["family"] for p in real["params_json"]]
    real["vlevel"] = [json.loads(p)["val_level"] for p in real["params_json"]]
    lv = json.loads((OUT / "robustness_levels.json").read_text())["val_sweep_levels"]
    ref = pd.read_csv(REF_VAL, dtype={"study_id": str}).drop_duplicates("study_id").set_index("study_id")
    man = pd.read_csv(REPO / "experiments/experiment1/locked_cohort/manifest.csv",
                      usecols=["study_id", *[c.replace("prob_", "label_") for c in PROB_COLUMNS]], dtype={"study_id": str})
    man = man.set_index("study_id")
    studies = sorted(set(real["study_id"]))
    out = {"what": "R-val robustness sweep, audit_val (500 studies), descriptive; end-to-end labels", "levels": lv,
           "reports": {}, "classifiers": {}}
    key = "chexbert_micro_f1_14"
    for sys_ in ("G-ENC", "G1"):
        g = pd.read_csv(run / "generations" / f"{sys_}.csv", dtype={"study_id": str}, keep_default_na=False)
        lab = pd.read_csv(run / "chexbert" / f"{sys_}.csv", dtype={"study_id": str})
        if len(lab) != len(g):
            raise SystemExit(f"{sys_}: label rows differ from generation rows")
        lab["row_key"], lab["condition"] = g["row_key"].to_numpy(), g["condition"].to_numpy()
        C = binarize_chexbert(lab[list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero")
        res = {}
        c0 = lab["condition"] == "C0"
        sid0 = lab.loc[c0, "study_id"].to_numpy()
        R0 = binarize_chexbert(ref.loc[sid0, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero")
        f_clean = float(chexbert_f1_fn(R0, C[c0.to_numpy()])()[key][0])
        clean_by = dict(zip(sid0, C[c0.to_numpy()]))
        res["C0"] = {"n": int(c0.sum()), key: f_clean}
        for cond, gidx in lab.groupby("condition").groups.items():
            if cond == "C0":
                continue
            idx = np.asarray(list(gidx))
            sids = lab.loc[idx, "study_id"].to_numpy()
            R = binarize_chexbert(ref.loc[sids, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero")
            f = float(chexbert_f1_fn(R, C[idx])()[key][0])
            flips = float(np.mean([np.abs(C[i] - clean_by[s]).sum() > 0 for i, s in zip(idx, sids)]))
            res[cond] = {"n": int(len(idx)), key: f, "delta_from_clean": f - f_clean, "any_label_flip_rate": flips,
                         "empty_output_rate": float((g.loc[idx, "generated_report"].str.strip() == "").mean())}
        out["reports"][sys_] = res
    Y = (man.loc[studies].fillna(0).to_numpy() == 1).astype(int)
    for model in ("K-ENS3", "C2", "C1", "K-RAD"):
        files = ([run / "classifiers" / "K-ENS3_seeds3.csv"] if model == "K-ENS3" else
                 sorted((run / "classifiers").glob(f"{model}_seed*.csv")))
        d = pd.concat([pd.read_csv(f, dtype={"study_id": str, "key": str}) for f in files])
        res = {}
        conds = {"C0": [f"orig|{s}" for s in studies]}
        for (fam, vl), gg in real.groupby(["family", "vlevel"]):
            m = gg.set_index("study_id").loc[studies, "key"].tolist()
            conds[f"{fam}|{vl}"] = m
        for cond, keys in conds.items():
            vals = []
            for s, gs in d.groupby("seed"):
                P = gs.drop_duplicates("key").set_index("key").loc[keys, list(PROB_COLUMNS)].to_numpy(float)
                vals.append(float(np.nanmean([M.auroc(Y[:, j], P[:, j])[0] for j in PRIMARY_IDX])))
            res[cond] = {"macro_auroc_9": float(np.mean(vals))}
        for cond in res:
            res[cond]["delta_from_clean"] = res[cond]["macro_auroc_9"] - res["C0"]["macro_auroc_9"]
        out["classifiers"][model] = res
    (OUT / "rval_results.json").write_text(json.dumps(safe_aggregate(out), indent=1) + "\n")
    print(json.dumps({s: {c: round(v[key], 3) for c, v in r.items()} for s, r in out["reports"].items()})[:3000])
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("preflight", "format-check", "rval"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--cache-tag", default="")
    p.add_argument("--dataset", default="iu")
    p.add_argument("--realised", type=Path, default=None)
    p.add_argument("--delete", action="store_true")
    args = p.parse_args(argv)
    return {"preflight": cmd_preflight, "format-check": cmd_format_check, "rval": cmd_rval}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
