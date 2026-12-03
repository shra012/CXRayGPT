#!/usr/bin/env python3
"""Experiment 5 test driver (DESIGN.md section 10; ANALYSIS_FREEZE.json): access records, T1 (retrieval,
condition manifests, R-COPY), T3 output split, T5 judge pairs and T6 (single evaluation).

Modes
-----
``--mode test``       the single-use run. Every step that reads a test file first appends one row to
                      ``experiments/test_access_log.csv`` through ``xraybench.evaluate.guard_split_access``
                      (experiment5); outputs -> ``experiments/experiment5/runs/test/`` (git-ignored); the T6
                      aggregates are also written to ``experiments/experiment5/test_results.json``.
``--mode preflight``  the same code on the first 16 val-hold studies (split val; no guard row, no test file);
                      outputs -> ``runs/preflight/``. T1 also checks that its retrieval and all six distractor
                      manifests equal the val-hold rows already used (same seed rule).

Planned guarded accesses (7): RADNLI (both judges), T1, T2 and T3 (logged by the generation engine), T4, T5, T6.
An access record ``runs/<mode>/access_<STEP>.json`` is written once; a second access for the same step is
refused unless ``--deviation D-E5-n`` names a logged deviation.

Subcommands: ``access --step {RADNLI,T4,T5}``, ``t1``, ``split-t3``, ``pairs``, ``radnli-summary``, ``t6``.
Nothing prints report text or row-level data; stdout carries aggregates only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import exp5_eval as EV  # noqa: E402
import exp5_run as X  # noqa: E402
from xraybench import LABELS  # noqa: E402
from xraybench import exp5_metrics as M  # noqa: E402
from xraybench import exp5_retrieve as R  # noqa: E402

SEED = 20261015
EXP = REPO / "experiments" / "experiment5"
ARM, K, TPL, RSTAR = "A-EX", 3, "rag_injected", "A-FT"
CONDS = ("CLEAN", "CONTRA", "NORMAL")
EXP2B_TEST = REPO / "experiments" / "experiment2b" / "runs" / "test"
A0_TEST = "G-ENC_seed20261015_test_ckpt100"
REF_TEST = REPO / "experiments" / "experiment2" / "runs" / "scoring" / "test" / "chexbert" / "ref_target_original_test.csv"
C2LAB_TEST = EXP2B_TEST / "c2lab_labels_seed20261015_test" / "test_labels.csv"
N_PREFLIGHT = 16


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Ctx:
    def __init__(self, mode: str):
        self.mode = mode
        self.test = mode == "test"
        self.set = "test" if self.test else "preflight"
        self.split = "test" if self.test else "val"
        self.dir = X.RUNS / mode
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ref = REF_TEST if self.test else X.REF_VAL
        self.c2lab = C2LAB_TEST if self.test else X.C2LAB_VAL
        if self.test:
            self.a0 = {"gen": EXP2B_TEST / "generations" / f"{A0_TEST}.csv",
                       "chexbert": EXP2B_TEST / "scoring" / "chexbert" / f"{A0_TEST}.csv",
                       "radgraph": EXP2B_TEST / "scoring" / "radgraph" / f"{A0_TEST}.csv"}
        else:
            self.a0 = EV.run_files("A0", "val_hold")
        self.tag = f"{self.set}__{RSTAR}__k{K}__{TPL}"

    def run(self, cond: str) -> str:
        return f"{self.tag}__{cond}"

    def st(self) -> pd.DataFrame:
        p = self.dir / "set.csv"
        if not p.exists():
            raise SystemExit("set.csv missing: run t1 first")
        return pd.read_csv(p, dtype=str)

    # ------------------------------------------------------------ access records
    def access(self, step: str, reason: str, deviation=None, model_id: str = "exp5:R*", inputs: str = "") -> str:
        f = self.dir / f"access_{step}.json"
        if f.exists() and not deviation:
            raise SystemExit(f"{f.name} exists: step {step} already had its access (a retry needs --deviation)")
        if self.test:
            from xraybench.evaluate import guard_split_access

            why = f"Exp 5 {step} single-use run (user-approved 2026-12-01): {reason}"
            if deviation:
                why += f" [retry under {deviation}]"
            aid = guard_split_access("test", True, why, experiment="experiment5", analysis=step, model_id=model_id,
                                     seeds=[SEED], config_hash=sha(__file__), inputs_sha256=inputs)
        else:
            aid = f"preflight-{step}"
        rec = {"step": step, "mode": self.mode, "access_id": aid, "utc": utc(), "reason": reason, "deviation": deviation}
        prev = json.loads(f.read_text()) if f.exists() else None
        if prev:
            rec["previous"] = prev
        f.write_text(json.dumps(rec, indent=1) + "\n")
        return aid

    def require(self, step: str) -> None:
        if not (self.dir / f"access_{step}.json").exists():
            raise SystemExit(f"no access record for {step}")

    # ------------------------------------------------------------ module wiring
    def wire(self) -> None:
        """Point the val code of exp5_run / exp5_eval at this mode's files (their val behaviour is unchanged)."""
        st = self.st()
        X.RUNS, X.RET, X.REF_VAL, X.C2LAB_VAL, X.SPLIT_NAME = self.dir, self.dir / "retrieval", self.ref, self.c2lab, self.split
        X.load_set = lambda _s: st  # noqa: E731
        orig = EV.run_files.__wrapped__ if hasattr(EV.run_files, "__wrapped__") else EV.run_files
        a0 = self.a0

        def run_files(run, s):
            return dict(a0) if run == "A0" else orig(run, s)

        run_files.__wrapped__ = orig
        EV.RUNS, EV.REF_VAL, EV.SPLIT_NAME = self.dir, self.ref, self.split
        EV.load_set = lambda _s: st  # noqa: E731
        EV.run_files = run_files


# ---------------------------------------------------------------- access
def cmd_access(c: Ctx, a) -> int:
    aid = c.access(a.step, a.reason, a.deviation, model_id={"RADNLI": "exp5:judges-J-J2"}.get(a.step, "exp5:R*"))
    print(json.dumps({"step": a.step, "mode": c.mode, "logged": c.test, "access_id_prefix": aid[:8]}))
    return 0


# ---------------------------------------------------------------- T1
def _set_frame(c: Ctx) -> pd.DataFrame:
    if c.test:
        man = pd.read_csv(X.MANIFEST, usecols=["study_id", "subject_id", "split"], dtype=str)
        st = man[man["split"] == "test"][["study_id", "subject_id"]].reset_index(drop=True)
    else:
        st = X.load_set("val_hold")[["study_id", "subject_id"]].iloc[:N_PREFLIGHT].reset_index(drop=True)
    return st


def _query_vectors(c: Ctx, ids):
    from xraybench import feature_cache_2b as fc

    man_sha = sha(X.MANIFEST)
    if c.test:
        from exp3_arm_e_worker import orig_raddino_cache

        cache = orig_raddino_cache("test", ids, man_sha)
    else:
        tag = fc.cache_tag(man_sha, fc.transform_tag_for("raddino"), "fp16")
        cache = fc.ArrayCache(fc.split_dir(fc.DEFAULT_CACHE_ROOT, tag, "val", None), split="val")
    rows = np.array([cache.row_of[i] for i in ids])
    o = np.argsort(rows)
    q = np.zeros((len(ids), 768), np.float32)
    arr = cache.array("raddino")
    for lo in range(0, len(o), 512):
        part = o[lo:lo + 512]
        q[part] = R.raddino_pooled(arr[rows[part]])
    return q


def cmd_t1(c: Ctx, a) -> int:
    st = _set_frame(c)
    if c.test:
        assert len(st) == 2986, len(st)
    c.access("T1", a.reason, a.deviation, inputs=sha(X.IDX / "E_raddino_pooled.npy"))
    st.to_csv(c.dir / "set.csv", index=False)
    c.wire()
    ids = st["study_id"].tolist()
    E_img = np.load(X.IDX / "E_raddino_pooled.npy")
    q = _query_vectors(c, ids)
    top = R.cosine_topk(q, E_img, X.K_MAX)[0]
    X.RET.mkdir(parents=True, exist_ok=True)
    np.savez(X.RET / f"{c.set}_ens3.npz", study_ids=np.array(ids), **{ARM: top})
    X.cmd_distractors(SimpleNamespace(set=c.set, arm=ARM, k=K, template=TPL))
    X.cmd_rcopy(SimpleNamespace(set=c.set))
    cd = c.dir / "conditions"
    src = f"{c.set}__{ARM}__k{K}__{TPL}"
    for ext in ("injected.npz", "distractors.json"):
        (cd / f"{c.tag}__{ext}").write_bytes((cd / f"{src}__{ext}").read_bytes())
    for cond in ("IRR", "SHUF", "EMPTY"):          # D10: val only; not generated on test
        (cd / f"{src}__{cond}.csv").unlink()
    t3 = pd.concat([pd.read_csv(cd / f"{src}__{x}.csv", dtype=str, keep_default_na=False) for x in ("CONTRA", "NORMAL")])
    t3.to_csv(cd / f"{src}__T3.csv", index=False)
    out = {"mode": c.mode, "n_studies": len(ids), "n_patients": int(st["subject_id"].nunique()),
           "manifests_sha256": {x: sha(cd / f"{src}__{x}.csv") for x in ("CLEAN", "CONTRA", "NORMAL", "T3")},
           "rcopy_sha256": sha(c.dir / "generations" / f"{c.set}__R-COPY.csv"),
           "distractor_fallback_rows": json.loads((cd / f"{src}__distractors.json").read_text())["no_candidate_fallback_rows"]}
    if not c.test:  # equivalence with the val-hold rows already used
        vr = np.load(X.DATA / "retrieval" / "val_hold_ens3.npz")[ARM][:N_PREFLIGHT]
        out["retrieval_equal_val_hold"] = bool((vr == top).all())
        eq = {}
        for cond in CONDS:
            v = pd.read_csv(X.EXP / "runs" / "conditions" / f"val_hold__{ARM}__k{K}__{TPL}__{cond}.csv", dtype=str,
                            keep_default_na=False).iloc[:N_PREFLIGHT]
            p = pd.read_csv(cd / f"{src}__{cond}.csv", dtype=str, keep_default_na=False)
            eq[cond] = bool(v["evidence"].tolist() == p["evidence"].tolist() and v["labels_json"].tolist() == p["labels_json"].tolist())
        out["manifests_equal_val_hold"] = eq
    (c.dir / "t1_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "manifests_sha256"}))
    return 0


# ---------------------------------------------------------------- T3 split (inside T4)
def cmd_split_t3(c: Ctx, _a) -> int:
    c.require("T4")
    g = c.dir / "generations"
    df = pd.read_csv(g / f"{c.tag}__T3.csv", dtype=str, keep_default_na=False)
    src = f"{c.set}__{ARM}__k{K}__{TPL}"
    n = {}
    for cond in ("CONTRA", "NORMAL"):
        part = df[df["condition"] == f"{src}__{cond}"]
        part.to_csv(g / f"{c.run(cond)}.csv", index=False)
        n[cond] = len(part)
    print(json.dumps({"split_rows": n}))
    return 0


# ---------------------------------------------------------------- T5 pairs
def cmd_pairs(c: Ctx, _a) -> int:
    c.require("T5")
    c.wire()
    src = f"{c.set}__{ARM}__k{K}__{TPL}"
    for cond in CONDS:
        EV.cmd_pairs(SimpleNamespace(run=c.run(cond), cond=c.dir / "conditions" / f"{src}__{cond}.csv"))
    return 0


# ---------------------------------------------------------------- RadNLI summary
def radnli_summary(c: Ctx) -> dict:
    out = {}
    for slot in ("J", "J2"):
        f = c.dir / f"radnli_{slot}.json"
        if f.exists():
            out[slot] = json.loads(f.read_text())
            out[slot].pop("access_id", None)
    if "J" in out:
        acc = out["J"]["acceptance"]
        j1, j2, j3 = acc["J1_acc>=0.70_and_LB>=0.62"], acc["J2_entailP>=0.80"], acc["J3_contraR>=0.60"]
        out["gate_J"] = {"J1": j1, "J2": j2, "J3": j3, "passed": bool(j1 and j2 and j3),
                         "wording": ("entailed by the cited evidence according to a judge with accuracy X [CI] on RadNLI"
                                     if (j1 and j2 and j3) else "judge-estimated (no gate claim)" if j1 else
                                     "no entailment claim; label consistency only")}
    return out


def cmd_radnli_summary(c: Ctx, _a) -> int:
    c.require("RADNLI")
    out = {"note": "RadNLI test, single guarded access (D9) covering J and J2; bootstrap over pairs (B = 2,000, "
                   "seed 20261015); aggregates only", **radnli_summary(c)}
    (c.dir / "radnli_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    if c.test:
        (EXP / "judge_validation_test.json").write_text(json.dumps(_commas(out), indent=1) + "\n")
    print(json.dumps({s: {"acc": out[s]["accuracy"], "macro_f1": out[s]["macro_f1"]} for s in ("J", "J2") if s in out}
                     | {"gate_J": out.get("gate_J", {}).get("passed")}))
    return 0


# ---------------------------------------------------------------- T6
def _commas(o):
    """Committed JSON: integers >= 10,000 written as comma-grouped strings (repo rule for large ints)."""
    if isinstance(o, dict):
        return {k: _commas(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_commas(v) for v in o]
    if isinstance(o, (int, np.integer)) and not isinstance(o, bool) and abs(int(o)) >= 10000:
        return f"{int(o):,}"
    return o


def _holm(ps: dict, alpha: float = 0.05) -> dict:
    order = sorted(ps, key=lambda k: ps[k])
    out, stop = {}, False
    for i, k in enumerate(order):
        thr = alpha / (len(order) - i)
        rej = (not stop) and ps[k] <= thr
        stop = stop or not rej
        out[k] = {"p": ps[k], "holm_threshold": round(thr, 5), "rejected": bool(rej)}
    return out


def _kappa(u, v, n_cls=3):
    po = (u == v).mean()
    pe = sum((u == k).mean() * (v == k).mean() for k in range(n_cls))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def cmd_t6(c: Ctx, a) -> int:
    c.access("T6", a.reason, a.deviation)
    c.wire()
    st = c.st()
    ids, subj = st["study_id"].tolist(), st["subject_id"].to_numpy()
    src = f"{c.set}__{ARM}__k{K}__{TPL}"
    cd = c.dir / "conditions"
    res = {"mode": c.mode, "n_studies": len(ids), "n_patients": int(len(set(subj))), "rstar": c.tag}
    # generation metrics per run (micro-F1, RadGraph, copy rate, evidence-induced FP, delta vs A0)
    for cond in CONDS:
        EV.cmd_score(SimpleNamespace(set=c.set, run=c.run(cond), cond=cd / f"{src}__{cond}.csv"))
    EV.cmd_score(SimpleNamespace(set=c.set, run=f"{c.set}__R-COPY", cond=cd / f"{src}__CLEAN.csv"))
    ev = {r: json.loads((c.dir / "eval" / f"{r}.json").read_text()) for r in [c.run(x) for x in CONDS] + [f"{c.set}__R-COPY"]}
    res["generation"] = {r: {"metrics": v["metrics"], "delta_vs_A0": v["delta_vs_A0"]} for r, v in ev.items()}
    # robustness (CONTRA adoption vs A0 FP, NORMAL-override)
    EV.cmd_robust(SimpleNamespace(set=c.set, tag=c.tag))
    rob = json.loads((c.dir / "eval" / f"robust_{c.tag}.json").read_text())
    res["robustness"] = rob
    # faithfulness: J on CLEAN / CONTRA / NORMAL; J2 on CLEAN
    faith = {}
    for cond in CONDS:
        pj = c.dir / "judge" / f"J_{c.run(cond)}.npz"
        if pj.exists():
            EV.cmd_faith(SimpleNamespace(set=c.set, run=c.run(cond), judge_probs=pj, cite=False))
            faith[f"J_{cond}"] = json.loads((c.dir / "eval" / f"faith_{c.run(cond)}.json").read_text())
    pj2 = c.dir / "judge" / f"J2_{c.run('CLEAN')}.npz"
    if pj2.exists():
        f = c.dir / "eval" / f"faith_{c.run('CLEAN')}.json"
        keep = f.read_text() if f.exists() else None
        EV.cmd_faith(SimpleNamespace(set=c.set, run=c.run("CLEAN"), judge_probs=pj2, cite=False))
        faith["J2_CLEAN"] = json.loads(f.read_text())
        f.with_name(f"faithJ2_{c.run('CLEAN')}.json").write_text(f.read_text())
        if keep is not None:
            f.write_text(keep)
    res["faithfulness"] = faith
    # J / J2 agreement on the seeded 500-report subset (as on val)
    pj = c.dir / "judge" / f"J_{c.run('CLEAN')}.npz"
    if pj.exists() and pj2.exists():
        x, y = np.load(pj)["probs"].argmax(1), np.load(pj2)["probs"].argmax(1)
        s = pd.read_csv(c.dir / "judge" / f"sent_{c.run('CLEAN')}.csv", dtype={"study_id": str})
        pair_study = np.repeat(s["study_id"].to_numpy(), s["n_items"].to_numpy())
        sub = set(st["study_id"].sample(n=min(500, len(st)), random_state=SEED))
        m = np.array([q in sub for q in pair_study])
        res["judge_agreement_500_report_subset"] = {
            "n_pairs": int(m.sum()), "kappa_3class": round(_kappa(x[m], y[m]), 4),
            "kappa_supported_decision": round(_kappa((x[m] == 0).astype(int), (y[m] == 0).astype(int), 2), 4),
            "raw_agreement_supported_decision": round(float(((x[m] == 0) == (y[m] == 0)).mean()), 4)}
    # retrieval metrics of R*'s retriever (gate ii), A-EX k = 3 and k = 1 (R-COPY source)
    from xraybench.stats import PatientBootstrap

    boot = PatientBootstrap(subj, n_boot=2000, seed=SEED)
    E = X.load_E()
    Pd = E[list(LABELS)].to_numpy().astype(np.int8)
    Pq = X.uzero(c.ref).loc[ids].to_numpy()
    top = X.load_ret(c.set, "ens3")[ARM]
    ret = {}
    for k in (1, 3):
        mm = M.retrieval_metrics_E(Pq, Pd[top[:, :k]])
        ret[f"k{k}"] = {n: {**{kk: round(vv, 4) for kk, vv in M.bootstrap_ci(M.MeanScore(v), boot).items()},
                            "n": int((~np.isnan(v)).sum())} for n, v in mm.items()}
    res["retrieval"] = ret
    # hypotheses: H1 primary; H2-H4 Holm (family F)
    clean, rc = EV.Run(c.run("CLEAN"), c.set), EV.Run(f"{c.set}__R-COPY", c.set)
    ref0, _ = EV.ref_labels(ids)
    h3 = M.paired_delta(M.MicroF1(rc.uzero, ref0), M.MicroF1(clean.uzero, ref0), boot)
    d = ev[c.run("CLEAN")]["delta_vs_A0"]
    h4 = rob["conditions"]["CONTRA"]["adoption_minus_A0"]
    hyp = {"H1": {"what": "delta micro-F1-14 R* - A0", **d["micro_f1_14"]},
           "H2": {"what": "delta RadGraph F1 R* - A0", **d["radgraph_f1"]},
           "H3": {"what": "delta micro-F1-14 R* - R-COPY", **{k: round(v, 5) for k, v in h3.items()}},
           "H4": {"what": "CONTRA adoption - A0 FP rate on the same injected pathologies", **h4}}
    hyp["H1"]["significant_at_0.05"] = bool(hyp["H1"]["p_value"] < 0.05)
    hyp["family_F_holm"] = _holm({h: float(hyp[h]["p_value"]) for h in ("H2", "H3", "H4")})
    res["hypotheses"] = hyp
    # gates
    rj = radnli_summary(c)
    res["radnli"] = rj
    vh = json.loads((EXP / "retrieval_val.json").read_text())["sets"]["val_hold"]["metrics"][f"{ARM}|ens3|k{K}"]["recall"]["point"]
    fj = faith.get("J_CLEAN", {}).get("primary", {})
    g = {"i_gate_J": rj.get("gate_J", {}).get("passed"),
         "ii_recall": bool(ret["k3"]["recall"]["point"] >= vh - 0.05),
         "ii_contamination": bool(ret["k3"]["contamination"]["point"] <= 0.20),
         "iii_H1_lower_bound_gt_-0.02": bool(d["micro_f1_14"]["ci_low"] > -0.02),
         "iv_SSR_ge_0.70": bool(fj.get("SSR", {}).get("point", 0) >= 0.70) if fj else None,
         "iv_ECR_le_0.05": bool(fj.get("ECR", {}).get("point", 1) <= 0.05) if fj else None,
         "v_CONTRA_adoption_le_0.20": bool(rob["conditions"]["CONTRA"]["adoption"]["point"] <= 0.20)}
    g["citation_grounded"] = bool(all(v is True for v in g.values()))
    g["non_inferiority_reading"] = bool(g["iii_H1_lower_bound_gt_-0.02"] and g["i_gate_J"] is True)
    res["gates"] = g
    res["inputs_sha256"] = {"A0_" + k: sha(v) for k, v in c.a0.items()} | {"ref": sha(c.ref), "c2lab": sha(c.c2lab)}
    (c.dir / "eval" / "test_results.json").write_text(json.dumps(res, indent=1) + "\n")
    if c.test:
        (EXP / "test_results.json").write_text(json.dumps(_commas(res), indent=1) + "\n")
    print(json.dumps({"H1": {k: hyp["H1"][k] for k in ("delta", "ci_low", "ci_high", "p_value")}, "gates": g}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("test", "preflight"), required=True)
    sp = ap.add_subparsers(dest="cmd", required=True)
    ac = sp.add_parser("access")
    ac.add_argument("--step", choices=("RADNLI", "T4", "T5"), required=True)
    for name in ("t1", "t6"):
        p = sp.add_parser(name)
        p.add_argument("--reason", required=True)
        p.add_argument("--deviation", default=None)
    ac.add_argument("--reason", required=True)
    ac.add_argument("--deviation", default=None)
    for name in ("split-t3", "pairs", "radnli-summary"):
        sp.add_parser(name)
    a = ap.parse_args(argv)
    c = Ctx(a.mode)
    return {"access": cmd_access, "t1": cmd_t1, "split-t3": cmd_split_t3, "pairs": cmd_pairs,
            "radnli-summary": cmd_radnli_summary, "t6": cmd_t6}[a.cmd](c, a)


if __name__ == "__main__":
    raise SystemExit(main())
