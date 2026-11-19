#!/usr/bin/env python3
"""Experiment 7 minimum detectable differences from VAL only (DESIGN.md section 8), CPU.

Inputs (existing val outputs; official-validate stratum only, to avoid RAD-DINO carve-out optimism):
G-ENC val CheXbert labels (Exp 2b valsel + offrem = the 1,583 official-validate studies), G1 seed
20261015 full-val labels (Exp 2), reference CheXbert of ``target_original`` (val), K-ENS3 and C2 val
predictions (3 seeds), the Exp 7 subgroup table (val rows).

* External paired MDD (80% power, two-sided alpha 0.05): MDD = (z_.975 + z_.80) x SD, with SD the
  bootstrap SD of the paired difference on val scaled by sqrt(n_val / n_ext). IU / VinDr: study-level
  bootstrap (no patient IDs); CheXpert test: patient = study. G-ENC - LLaVA-Rad uses the G-ENC - G1 SD
  as a proxy (LLaVA-Rad has no val generations beyond a 16-study preflight).
* Interaction MDD per subgroup factor: per-level bootstrap SD on val (patient cluster), each scaled by
  sqrt(n_val_level / n_test_level), combined as sqrt(sd_a^2 + sd_b^2) (levels resampled independently;
  a planning approximation). Endpoints: G-ENC micro-F1-14, K-ENS3 macro-AUROC-9 (labels with >= 5
  positives in both val levels), and G-ENC - G1 micro-F1 as the S-gap proxy.

Output: ``experiments/experiment7/mdd.json`` (aggregates). No test or external data are read
(test level sizes come from the aggregate ``build/subgroups.json``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import CHEXBERT_COLUMNS, LABELS, PRIMARY_IDX, PROB_COLUMNS  # noqa: E402
from xraybench import metrics as M  # noqa: E402
from xraybench.report_metrics import binarize_chexbert, chexbert_f1_fn  # noqa: E402
from xraybench.stats import PatientBootstrap  # noqa: E402

E7 = REPO / "experiments" / "experiment7"
SC2B = REPO / "experiments/experiment2b/runs/step2/scoring/chexbert"
SC2 = REPO / "experiments/experiment2/runs/scoring/chexbert"
Z = 1.959964 + 0.841621
B = 2000
SEED = 20261015
EXT_N = {"iu": None, "chexpert_valid": 200, "vindr_test": 3000}
FACTORS = {"S1_view": ("PA", "AP"), "S2_setting_in_AP": ("portable", "non_portable"), "S3_lateral": ("yes", "no"),
           "S4_normal": ("normal", "abnormal"), "S5_mscxr_subject": ("yes", "no"),
           "S6_target_source": ("fallback", "sectioned"), "S7_sex": ("F", "M"), "S8_age_band": (">=75", "<60")}


def codes(path, ids):
    d = pd.read_csv(path, dtype={"study_id": str}).drop_duplicates("study_id").set_index("study_id")
    return binarize_chexbert(d.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero")


def probs(path, ids):
    d = pd.read_csv(path, dtype={"study_id": str})
    return {int(s): g.set_index("study_id").loc[ids, list(PROB_COLUMNS)].to_numpy(float) for s, g in d.groupby("seed")}


def macro_auroc(Y, P_seeds, W, cols):
    vals = []
    for P in P_seeds.values():
        vals.append(np.nanmean(np.stack([M.auroc(Y[:, j], P[:, j], W) for j in cols], 0), 0))
    return np.mean(vals, 0)


def main() -> int:
    tab = pd.read_csv(E7 / "runs/subgroups/assignment.csv", dtype={"study_id": str, "subject_id": str})
    val = tab[(tab["split"] == "val") & (tab["V1_val_source"] == "official")].reset_index(drop=True)
    ids = val["study_id"].tolist()
    genc = pd.concat([pd.read_csv(SC2B / f"G-ENC_seed20261015_{p}_ckpt100.csv", dtype={"study_id": str})
                      for p in ("valsel", "offrem")])
    genc = genc[genc["study_id"].isin(ids)]
    tmp = E7 / "runs/mdd_genc_val_official.csv"
    genc.to_csv(tmp, index=False)
    R = codes(SC2 / "ref_target_original_val.csv", ids)
    G = codes(tmp, ids)
    G1 = codes(SC2 / "G1_seed20261015_valfull_ckpt50.csv", ids)
    lab = pd.read_csv(REPO / "experiments/experiment1/locked_cohort/manifest.csv",
                      usecols=["study_id", *[c.replace("prob_", "label_") for c in PROB_COLUMNS]], dtype={"study_id": str})
    Y = lab.set_index("study_id").loc[ids].fillna(0).to_numpy().astype(int)
    Y = (Y == 1).astype(int)
    K = probs(REPO / "experiments/experiment2b/runs/classifier/K-ENS3_val_seeds3.csv", ids)
    C2 = probs(REPO / "experiments/experiment2/predictions/C2_val_seeds3.csv", ids)
    fg, f1 = chexbert_f1_fn(R, G), chexbert_f1_fn(R, G1)
    key = "chexbert_micro_f1_14"

    def boots(subj):
        return PatientBootstrap(np.asarray(subj), n_boot=B, seed=SEED)

    out = {"basis": "val official-validate stratum", "n_val": len(ids), "n_val_patients": int(val["subject_id"].nunique()),
           "power": 0.8, "alpha": 0.05, "z_sum": Z, "n_boot": B, "seed": SEED}
    # ---- external
    W_study = boots(ids).weights(np.arange(B))
    d_rep = fg(W_study)[key] - f1(W_study)[key]
    a_rep = macro_auroc(Y, K, W_study, PRIMARY_IDX) - macro_auroc(Y, C2, W_study, PRIMARY_IDX)
    pt = {"genc": float(fg()[key][0]), "g1": float(f1()[key][0]), "kens3_auroc9": float(macro_auroc(Y, K, None, PRIMARY_IDX)[0]),
          "c2_auroc9": float(macro_auroc(Y, C2, None, PRIMARY_IDX)[0])}
    iu_n = json.loads((E7 / "build/iu_build.json").read_text())["counts"]["included"]
    ext = {}
    for ds, n in {**EXT_N, "iu": iu_n}.items():
        s = np.sqrt(len(ids) / n)
        ext[ds] = {"n": n, "mdd_genc_minus_g1_micro_f1_14": Z * float(np.std(d_rep, ddof=1)) * s,
                   "mdd_genc_minus_llavarad_micro_f1_14_proxy": Z * float(np.std(d_rep, ddof=1)) * s,
                   "mdd_kens3_minus_c2_macro_auroc_9": None if ds == "iu" else Z * float(np.std(a_rep, ddof=1)) * s}
    out["val_points"] = pt
    out["val_sd"] = {"genc_minus_g1_micro_f1_14": float(np.std(d_rep, ddof=1)),
                     "kens3_minus_c2_macro_auroc_9": float(np.std(a_rep, ddof=1)),
                     "corr_per_study_tp_genc_g1": None}
    out["external"] = ext
    out["external_note"] = ("planning values: val variance scaled by n; label prevalence and the domain shift change the "
                            "real variance. CheXpert/VinDr endpoint = label F1 vs radiologists, approximated here by the "
                            "CheXbert-reference F1 variance.")
    # ---- interactions
    sizes = json.loads((E7 / "build/subgroups.json").read_text())["sizes"]["test"]
    inter = {}
    for fac, (a, b) in FACTORS.items():
        rec = {"levels": [a, b]}
        for ep in ("genc_micro_f1_14", "gap_genc_minus_g1_micro_f1_14", "kens3_macro_auroc_9"):
            if ep == "kens3_macro_auroc_9" and fac == "S4_normal":
                rec[ep] = None
                continue
            sds, cols = [], None
            if ep == "kens3_macro_auroc_9":
                ma, mb = (val[fac] == a).to_numpy(), (val[fac] == b).to_numpy()
                cols = [j for j in PRIMARY_IDX if Y[ma, j].sum() >= 5 and Y[mb, j].sum() >= 5]
            for lv in (a, b):
                m = (val[fac] == lv).to_numpy()
                n_val_l, n_test_l = int(m.sum()), int((sizes.get(fac, {}).get(lv) or {}).get("studies", 0))
                if n_val_l == 0 or n_test_l == 0:
                    sds = None
                    break
                W = boots(val.loc[m, "subject_id"]).weights(np.arange(B))
                if ep == "genc_micro_f1_14":
                    r = chexbert_f1_fn(R[m], G[m])(W)[key]
                elif ep.startswith("gap"):
                    r = chexbert_f1_fn(R[m], G[m])(W)[key] - chexbert_f1_fn(R[m], G1[m])(W)[key]
                else:
                    r = macro_auroc(Y[m], {s: P[m] for s, P in K.items()}, W, cols)
                sds.append((float(np.nanstd(r, ddof=1)), n_val_l, n_test_l))
            if sds is None:
                rec[ep] = None
                continue
            sd_test = float(np.sqrt(sum((sd * np.sqrt(nv / nt)) ** 2 for sd, nv, nt in sds)))
            rec[ep] = {"mdd": Z * sd_test, "sd_test_scaled": sd_test,
                       "val_levels_n": [nv for _, nv, _ in sds], "test_levels_n": [nt for _, _, nt in sds],
                       **({"auroc_labels": [LABELS[j] for j in cols]} if cols is not None else {})}
        inter[fac] = rec
    out["interaction"] = inter
    out["interaction_note"] = ("S7/S8 conditional on MIMIC-IV (D2: available). S8 tested contrast >=75 vs <60. Results "
                               "below these MDDs read 'not detectable', never 'consistent'.")
    tmp.unlink()
    from xraybench.exp7_external import safe_aggregate

    (E7 / "mdd.json").write_text(json.dumps(safe_aggregate(out), indent=1) + "\n")
    print(json.dumps({"external": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                                   for k, v in ext.items()},
                      "interaction_genc": {f: (round(r["genc_micro_f1_14"]["mdd"], 4) if r["genc_micro_f1_14"] else None)
                                           for f, r in inter.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
