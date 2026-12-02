#!/usr/bin/env python3
"""Experiment 6 runner: build row manifests, run the val GPU queue, assemble signals, fit and evaluate.

``experiments/experiment6/DESIGN_DRAFT.md`` (decisions D1-D13 accepted 2026-11-18). Subcommands:

``build``     [base, CPU] development set D (the 3,730 val studies with Exp 2b G-ENC greedy outputs:
              valsel 2,500 + offrem 1,230), D-fit / D-cal patient split (seed 20261015), row manifests
              for C0 rescoring, U5 sampling (K = 5), U6a NONE prompt + C0r floor (200 D studies), U6b TTA.
``queue``     [GPU] the val jobs in order, each through ``scripts/gpu_lock.sh`` (one GPU job machine-wide),
              skip-if-done, nvidia-smi log per job, GPU wall time appended to ``logs/gpu_hours.jsonl``.
``assemble``  [base, CPU] per-study signal table (git-ignored) + label-level arrays.
``analyze``   [base, CPU] D-fit selection / fit, D-cal calibration / thresholds / metrics / bootstrap / MDD;
              writes ``experiments/experiment6/val_results.json`` (aggregates only) and the frozen-object
              candidates under ``runs/val/frozen/``.
``status``    job table (done / pending) without running anything.

**Val only.** Nothing here reads the test split; the test runs (T1-T9) are a separate, guarded step after
the analysis freeze. Row-level files stay under ``experiments/experiment6/runs/`` (git-ignored);
stdout carries counts and aggregates only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import LABELS, PROB_COLUMNS, CHEXBERT_COLUMNS  # noqa: E402
from xraybench import exp6_metrics as M  # noqa: E402
from xraybench import exp6_signals as S  # noqa: E402

PY = {"base": os.environ.get("XRB_BASE_PYTHON", "/home/shravan/anaconda3/bin/python3"),
      "xrb-llm": os.environ.get("XRB_LLM_PYTHON", "/home/shravan/anaconda3/envs/xrb-llm/bin/python"),
      "xraygpt": os.environ.get("XRAYGPT_PYTHON", "/home/shravan/anaconda3/envs/xraygpt/bin/python")}
E6 = REPO / "experiments" / "experiment6"
RUN = E6 / "runs" / "val"
LOGS = E6 / "logs"
GPU_LOCK = REPO / "scripts" / "gpu_lock.sh"
E2B = REPO / "experiments" / "experiment2b"
E2 = REPO / "experiments" / "experiment2"
GENC_RUN = E2B / "runs" / "step2" / "G-ENC_seed20261015"
CKPT = "ckpt100"
CKPT_SHA = "f2d8dc05ff3b4c629ed08742fd8f76597abb6476bbb400d38dbf63082f6086ce"
SEED = 20261015
K_SAMPLES = 5
TEMPERATURE, TOP_P = 0.7, 0.95
N_C0R = 200
GEN_NAMES = {"valsel": "G-ENC_seed20261015_valsel_ckpt100", "offrem": "G-ENC_seed20261015_offrem_ckpt100"}
GEN_DIR = E2B / "runs" / "step2" / "generations"
GEN_LAB_DIR = E2B / "runs" / "step2" / "scoring" / "chexbert"
REF_LABELS = E2 / "runs" / "scoring" / "chexbert" / "ref_target_original_val.csv"
REF_LABELS_SENS = E2 / "runs" / "scoring" / "chexbert" / "ref_report_target_val.csv"
C2LAB_VAL = E2B / "runs" / "c2lab_labels_seed20261015" / "val_labels.csv"
KENS3_VAL = E2B / "runs" / "classifier" / "K-ENS3_val_seeds3.csv"
MEMBERS_VAL = {"C2": E2 / "predictions" / "C2_val_seeds3.csv", "C1": E2 / "predictions" / "C1_val_seeds3.csv",
               "K-RAD": E2B / "runs" / "classifier" / "K-RAD_val_seeds3.csv"}
C2_PARAMS = E2 / "predictions" / "C2_params_val.json"
MANIFEST = REPO / "experiments" / "experiment1" / "locked_cohort" / "manifest.csv"
TRAIN_CACHE = (REPO / "data" / "cache" / "exp2b_visual" / "exp2bvis_ed6a787cd3bd_raddino518_pool12cls_fp16"
               / "train__generator_train_40pct")
VAL_CACHE = REPO / "data" / "cache" / "exp2b_visual" / "exp2bvis_ed6a787cd3bd_raddino518_pool12cls_fp16" / "val"
EVAL = "scripts/evaluate_predictions.py"
TEST_RUN = E6 / "runs" / "test"
# D11: G1 seed 20261015 (Exp 2), selected ckpt50, C4-lab labels; descriptive comparison only
G1_RUN = E2 / "runs" / "G1_seed20261015_20261017T091343Z"
G1_LABELS = E2 / "runs" / "c4lab_labels_seed20261015"
G1_GEN_VAL = E2 / "runs" / "generations" / "G1_seed20261015_valfull_ckpt50.csv"
G1_GEN_LAB_VAL = E2 / "runs" / "scoring" / "chexbert" / "G1_seed20261015_valfull_ckpt50.csv"
G1_PROBS_VAL = {"C4-lab": E2 / "predictions" / "C4-lab_val_seeds3.csv", "G1-cls": E2 / "predictions" / "G1-cls_val_seeds3.csv"}
FREEZE = E6 / "ANALYSIS_FREEZE.json"
FREEZE_DRAFT = E6 / "ANALYSIS_FREEZE_DRAFT.json"
REXVAL_RESULTS = E6 / "rexval_results.json"
E3 = REPO / "experiments" / "experiment3"
# D11 on test (T8 rescoring + the T9 descriptive read): the Exp 2 / Exp 3 G1-side test artefacts (seed 20261015)
G1_TEST = {"gen": E2 / "runs" / "generations_test" / "G1_seed20261015_test_ckpt50.csv",
           "gen_labels": E2 / "runs" / "scoring" / "test" / "chexbert" / "G1_seed20261015_test_ckpt50.csv",
           "labels_dir": E2 / "runs" / "c4lab_labels_seed20261015_test",
           "c4lab": E3 / "runs" / "classifiers" / "test" / "C4-lab_seed20261015.csv",
           "g1cls": E2 / "runs" / "test_predictions" / "G1-cls_seed20261015_test.csv"}
PATHS = {
    "val": {"run": RUN, "gens": [GEN_DIR / f"{n}.csv" for n in GEN_NAMES.values()],
            "gen_labels": [GEN_LAB_DIR / f"{n}.csv" for n in GEN_NAMES.values()], "ref": REF_LABELS,
            "c2lab": C2LAB_VAL, "kens3": KENS3_VAL, "members": MEMBERS_VAL, "kens3_seed_filter": True},
    "test": {"run": TEST_RUN, "gens": [E2B / "runs" / "test" / "generations" / "G-ENC_seed20261015_test_ckpt100.csv"],
             "gen_labels": [E2B / "runs" / "test" / "scoring" / "chexbert" / "G-ENC_seed20261015_test_ckpt100.csv"],
             "ref": E2 / "runs" / "scoring" / "test" / "chexbert" / "ref_target_original_test.csv",
             "c2lab": E2B / "runs" / "test" / "c2lab_labels_seed20261015_test" / "test_labels.csv",
             "kens3": E2B / "runs" / "test" / "classifier" / "K-ENS3_test_seeds3.csv",
             "members": {"C2": E2 / "runs" / "test_predictions" / "C2_seed20261015_test.csv",
                         "C1": E2 / "runs" / "test_predictions" / "C1_seed20261015_test.csv",
                         "K-RAD": E2B / "runs" / "test" / "classifier" / "K-RAD_seed20261015_test.csv"},
             "green_subset": E2 / "subsets" / "green_test_subset.csv",
             "s1": REPO / "data" / "mimic-cxr-jpg-meta" / "mimic-cxr-2.1.0-test-set-labeled.csv"},
}
# Planned test accesses (design 11; D10/D11 defaults). T8 (G1 signals) is listed in the design; see VAL_FINDINGS.
TEST_PLAN = [
    ("T1", "prep", "test row manifests (manifest ids + C2-lab test prompts) and U8 OOD on the test RAD-DINO cache"),
    ("T2", "rescore", "U4 teacher-forced rescoring + G-ENC-cls of the Exp 2b G-ENC test outputs"),
    ("T3", "sample", "U5 sampling K = 5 on test"),
    ("T4", "none", "U6a NONE-prompt generation on test"),
    ("T5", "tta", "U6b RAD-DINO re-encode of augmented test images + generation (one access, two processes)"),
    ("T6", "chexbert", "CheXbert labels of the T3-T5 outputs"),
    ("T7", "green", "GREEN on the test B2 subset (1,011)"),
    ("T8", "g1", "G1 signals on test (descriptive, D11)"),
    ("T9", "evaluate", "single evaluation: frozen R, calibration, thresholds; all metrics, families, gate"),
]
CONDITION_COLUMNS = ["row_key", "condition", "study_id", "subject_id", "split", "model", "seed", "template",
                     "labels_json", "image_source"]


def rel(p) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            v = float(o)
            return None if math.isnan(v) else round(v, 6)
        if isinstance(o, np.ndarray):
            return [conv(x) for x in o.tolist()]
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None if math.isnan(o) else ("inf" if o > 0 else "-inf")
        if isinstance(o, float):
            return round(o, 6)                   # committed JSON: no long digit runs (pre-push ID hook)
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(x) for x in o]
        return o

    path.write_text(json.dumps(conv(obj), indent=1))


# ------------------------------------------------------------------ build
def read_ids(path: Path, cols=("study_id",)) -> pd.DataFrame:
    return pd.read_csv(path, usecols=list(cols), dtype={c: str for c in cols})


def test_population() -> pd.DataFrame:
    man = pd.read_csv(MANIFEST, usecols=["study_id", "subject_id", "split", "split_source", "view_position"], dtype=str)
    t = man[man["split"] == "test"].sort_values("study_id").reset_index(drop=True)
    t["source"] = "test"
    t["dfit"] = 0
    return t[["study_id", "subject_id", "source", "split_source", "view_position", "dfit"]]


def d_population() -> pd.DataFrame:
    parts = []
    for src, name in GEN_NAMES.items():
        g = pd.read_csv(GEN_DIR / f"{name}.csv", usecols=["study_id", "subject_id"], dtype=str)
        g["source"] = src
        parts.append(g)
    d = pd.concat(parts, ignore_index=True)
    if d["study_id"].duplicated().any():
        raise SystemExit("valsel and offrem overlap")
    man = pd.read_csv(MANIFEST, usecols=["study_id", "subject_id", "split", "split_source", "view_position"], dtype=str)
    man = man.set_index("study_id")
    if (man.loc[d["study_id"], "split"] != "val").any():
        raise SystemExit("D contains non-val studies")
    if (man.loc[d["study_id"], "subject_id"].values != d["subject_id"].values).any():
        raise SystemExit("subject ids differ from the manifest")
    d["split_source"] = man.loc[d["study_id"], "split_source"].values
    d["view_position"] = man.loc[d["study_id"], "view_position"].values
    d["dfit"] = S.patient_split(d["subject_id"], SEED).astype(int)
    return d


def c2lab_lists(ids, path: Path = C2LAB_VAL) -> Dict[str, List[str]]:
    lab = pd.read_csv(path, dtype={"study_id": str}).set_index("study_id")
    cols = [f"pred_{c[5:]}" for c in PROB_COLUMNS]
    out = {}
    for s in ids:
        row = lab.loc[s, cols].to_numpy().astype(int)
        out[s] = [LABELS[j] for j in range(14) if row[j] == 1]
    return out


def rows_frame(keys, conds, sids, subs, labels, sources, split: str = "val") -> pd.DataFrame:
    return pd.DataFrame({"row_key": keys, "condition": conds, "study_id": sids, "subject_id": subs, "split": split,
                         "model": "G-ENC", "seed": str(SEED), "template": "label_injected",
                         "labels_json": [json.dumps(x) for x in labels], "image_source": sources})[CONDITION_COLUMNS]


def build_rows(split: str, d: pd.DataFrame, run: Path) -> Dict[str, object]:
    """Row manifests of one split (val: D; test: the full test split) under ``run``."""
    P = PATHS[split]
    run.mkdir(parents=True, exist_ok=True)
    d.to_csv(run / "studies_D.csv", index=False)
    sids, subs = d["study_id"].tolist(), d["subject_id"].tolist()
    labs = c2lab_lists(sids, P["c2lab"])
    own = [labs[s] for s in sids]
    orig = [f"orig:{s}" for s in sids]
    rf = lambda *a: rows_frame(*a, split=split)  # noqa: E731
    rf([f"C0|{s}" for s in sids], ["C0"] * len(d), sids, subs, own, orig).to_csv(run / "rows_C0.csv", index=False)
    k_keys, k_s, k_sub, k_lab, k_src = [], [], [], [], []
    for s, sub in zip(sids, subs):
        for k in range(K_SAMPLES):
            k_keys.append(f"U5|{s}|s{k}")
            k_s.append(s)
            k_sub.append(sub)
            k_lab.append(labs[s])
            k_src.append(f"orig:{s}")
    rf(k_keys, ["U5"] * len(k_keys), k_s, k_sub, k_lab, k_src).to_csv(run / "rows_U5.csv", index=False)
    if split == "val":                              # C0r noise floor on val only
        rng = np.random.default_rng(SEED + 6)
        c0r = sorted(rng.choice(len(sids), size=N_C0R, replace=False).tolist())
    else:
        c0r = []
    keys = [f"NONE|{s}" for s in sids] + [f"C0r|{sids[i]}" for i in c0r]
    rf(keys, ["NONE"] * len(sids) + ["C0r"] * len(c0r), sids + [sids[i] for i in c0r],
       subs + [subs[i] for i in c0r], [[] for _ in sids] + [labs[sids[i]] for i in c0r],
       orig + [orig[i] for i in c0r]).to_csv(run / "rows_U6a.csv", index=False)
    rf([f"TTA|{s}" for s in sids], ["TTA"] * len(sids), sids, subs, own,
       [f"pert:tta|{s}" for s in sids]).to_csv(run / "rows_U6b.csv", index=False)
    g = pd.concat([pd.read_csv(p, dtype={"study_id": str, "subject_id": str}, keep_default_na=False) for p in P["gens"]],
                  ignore_index=True)
    g = g.set_index("study_id").loc[sids].reset_index()
    g.to_csv(run / "greedy_D.csv", index=False)
    if split == "val":
        g[d["dfit"].values == 0].to_csv(run / "greedy_Dcal.csv", index=False)
    else:
        sub_ids = set(pd.read_csv(P["green_subset"], dtype=str)["study_id"])
        g[g["study_id"].isin(sub_ids)].to_csv(run / "greedy_green.csv", index=False)
    return {"n_D": len(d), "n_patients": int(d["subject_id"].nunique()), "rows_U5": len(k_keys), "rows_U6a": len(keys)}


def cmd_build(args) -> int:
    d = d_population()
    summary = build_rows("val", d, RUN)
    summary.update({"n_Dfit": int(d["dfit"].sum()), "n_Dcal": int((d["dfit"] == 0).sum()),
                    "patients_Dfit": int(d.loc[d["dfit"] == 1, "subject_id"].nunique()),
                    "patients_Dcal": int(d.loc[d["dfit"] == 0, "subject_id"].nunique()),
                    "by_source": d["source"].value_counts().to_dict(),
                    "official_validate_in_D": int((d["split_source"] != "train_carveout").sum())})
    write_json(RUN / "build_summary.json", summary)
    print(json.dumps(summary))
    return 0


# ------------------------------------------------------------------ queue
def jobs(limit: Optional[int] = None) -> List[Dict[str, object]]:
    gen = [PY["xrb-llm"], "scripts/exp6_generate.py"]
    common = ["--run-dir", rel(GENC_RUN), "--checkpoint", CKPT, "--expect-checkpoint-sha256", CKPT_SHA,
              "--out-dir", rel(RUN / "gen"), "--chunk", "500"]
    lim = ["--limit", str(limit)] if limit else []
    sfx = f"_smoke{limit}" if limit else ""
    tta = RUN / "tta_cache"
    J = [
        {"id": "tta_cache", "gpu": True, "argv": [PY["xrb-llm"], "scripts/exp6_tta_cache.py", "--studies",
                                                    rel(RUN / "studies_D.csv"), "--out", rel(tta)],
         "done": tta / "meta.json"},
        {"id": f"rescore_C0{sfx}", "gpu": True, "argv": gen + ["rescore", "--rows", rel(RUN / "rows_C0.csv"), "--texts",
                                                              rel(RUN / "greedy_D.csv"), "--name", f"rescore_C0{sfx}",
                                                              "--batch-size", "12"]
         + common + lim, "done": RUN / "gen" / f"rescore_C0{sfx}.json"},
        {"id": f"gen_U6a{sfx}", "gpu": True, "argv": gen + ["generate", "--rows", rel(RUN / "rows_U6a.csv"), "--name",
                                                           f"gen_U6a{sfx}"] + common + lim,
         "done": RUN / "gen" / f"gen_U6a{sfx}.json"},
        {"id": f"gen_U6b{sfx}", "gpu": True, "argv": gen + ["generate", "--rows", rel(RUN / "rows_U6b.csv"), "--name",
                                                           f"gen_U6b{sfx}", "--perturbed-cache", rel(tta)] + common + lim,
         "done": RUN / "gen" / f"gen_U6b{sfx}.json"},
        {"id": f"gen_U5{sfx}", "gpu": True, "argv": gen + ["generate", "--sample", "--temperature", str(TEMPERATURE),
                                                          "--top-p", str(TOP_P), "--sample-seed", str(SEED), "--rows",
                                                          rel(RUN / "rows_U5.csv"), "--name", f"gen_U5{sfx}"] + common + lim,
         "done": RUN / "gen" / f"gen_U5{sfx}.json"},
    ]
    if not limit:
        for n in ("U6a", "U6b", "U5"):
            out = RUN / "chexbert" / f"gen_{n}.csv"
            J.append({"id": f"chexbert_{n}", "gpu": True, "argv": [PY["xraygpt"], EVAL, "chexbert-label", "--predictions",
                                                                    rel(RUN / "gen" / f"gen_{n}.csv"), "--out", rel(out),
                                                                    "--cache", rel(RUN / "chexbert" / "chexbert_cache.npz"),
                                                                    "--device", "cuda"],
                      "done": Path(str(out) + ".json")})
        out = RUN / "g1" / "g1_rescore.csv"
        J.append({"id": "g1_rescore", "gpu": True, "argv": [PY["xrb-llm"], "scripts/exp6_g1_rescore.py", "--run-dir",
                                                             rel(G1_RUN), "--checkpoint", "ckpt50", "--labels-dir",
                                                             rel(G1_LABELS), "--texts", rel(G1_GEN_VAL), "--studies",
                                                             rel(RUN / "studies_D.csv"), "--out", rel(out)],
                  "done": Path(str(out) + ".json")})
        out = RUN / "green" / "green_Dcal.csv"
        J.append({"id": "green_Dcal", "gpu": True, "argv": [PY["xrb-llm"], EVAL, "green-score", "--predictions",
                                                             rel(RUN / "greedy_Dcal.csv"), "--split", "val",
                                                             "--reference-column", "target_original", "--out", rel(out),
                                                             "--cache", rel(RUN / "green" / "green_cache.json.gz"),
                                                             "--vram-cap-mib", "12288"],
                  "done": Path(str(out) + ".json")})
    return J


def run_gpu_job(job: Dict[str, object]) -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{job['id']}.log"
    hours = LOGS / "gpu_hours.jsonl"
    wrapper = ('s=$(date -u +%s); "$@"; rc=$?; e=$(date -u +%s); '
               f'echo "{{\\"job\\": \\"{job["id"]}\\", \\"start\\": $s, \\"end\\": $e, \\"rc\\": $rc}}" >> {hours}; exit $rc')
    argv = ["bash", str(GPU_LOCK), "bash", "-c", wrapper, "_", *job["argv"]]
    mon = open(LOGS / f"{job['id']}.nvsmi.log", "a")
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,temperature.gpu,utilization.gpu",
                            "--format=csv", "-l", "60"], stdout=mon, stderr=subprocess.DEVNULL)
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if PY["xraygpt"] not in job["argv"]:         # D-E6-3 / D-E6-4: torch 1.12 (xraygpt env) rejects the option
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    try:
        with open(log, "a") as f:
            f.write(f"\n=== {utc()} {job['id']}\n")
            f.flush()
            rc = subprocess.call(argv, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env)
    finally:
        smi.terminate()
        mon.close()
    return rc


def cmd_queue(args) -> int:
    todo = jobs(args.limit)
    if args.only:
        todo = [j for j in todo if j["id"] in set(args.only)]
    for j in todo:
        if Path(j["done"]).exists():
            print(f"[skip] {j['id']} (done)", flush=True)
            continue
        print(f"[run ] {j['id']} {utc()}", flush=True)
        rc = run_gpu_job(j)
        print(f"[{'ok' if rc == 0 else 'FAIL'}] {j['id']} rc={rc} {utc()}", flush=True)
        if rc != 0:
            return rc
    return 0


def cmd_status(args) -> int:
    for j in jobs(args.limit):
        print(f"{'done   ' if Path(j['done']).exists() else 'pending'} {j['id']}")
    hours = LOGS / "gpu_hours.jsonl"
    if hours.exists():
        tot = sum((r["end"] - r["start"]) for r in map(json.loads, hours.read_text().splitlines()) if r)
        print(f"GPU wall hours logged: {tot / 3600:.2f}")
    return 0


# ------------------------------------------------------------------ assemble
def _probs(path: Path, ids, seed: int = SEED) -> np.ndarray:
    df = pd.read_csv(path, dtype={"study_id": str})
    if "seed" in df.columns:
        df = df[df["seed"] == seed]
    df = df.set_index("study_id")
    return df.loc[list(ids), list(PROB_COLUMNS)].to_numpy(dtype=np.float64)


def load_train_cls(max_rows: Optional[int] = None) -> np.ndarray:
    from xraybench import feature_cache_2b as fc

    c = fc.ArrayCache(TRAIN_CACHE, split="train")
    arr = c.array("raddino")
    n = len(c.study_ids) if max_rows is None else min(max_rows, len(c.study_ids))
    out = np.empty((n, arr.shape[2]), dtype=np.float32)
    for lo in range(0, n, 4096):
        out[lo:lo + 4096] = np.asarray(arr[lo:min(n, lo + 4096), 0, :], dtype=np.float32)
    return out


def load_cls(split: str, ids) -> np.ndarray:
    """RAD-DINO CLS tokens of the split's Exp 2b cache (test: the guarded caller has logged the access)."""
    if split == "val":
        from xraybench import feature_cache_2b as fc

        c = fc.ArrayCache(VAL_CACHE, split="val")
    else:
        import importlib.util

        spec = importlib.util.spec_from_file_location("_e6_w", REPO / "scripts" / "exp3_arm_e_worker.py")
        W = importlib.util.module_from_spec(spec)
        sys.modules["_e6_w"] = W
        spec.loader.exec_module(W)
        from xraybench.data import load_manifest

        _, msha = load_manifest(MANIFEST)
        c = W.orig_raddino_cache("test", list(ids), msha)
    rows = c.rows_for(list(ids))
    arr = c.array("raddino")
    order = np.argsort(rows)
    out = np.asarray(arr[rows[order], 0, :], dtype=np.float32)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return out[inv]


def _lab_bin(path: Path, rows: pd.DataFrame) -> np.ndarray:
    lab = pd.read_csv(path, dtype={"study_id": str})
    if list(lab["study_id"]) != list(rows["study_id"]):
        raise SystemExit(f"{path.name}: label rows do not align with the row manifest")
    return S.binarize_codes(lab[list(CHEXBERT_COLUMNS)].to_numpy())


def assemble(split: str, run: Path, frozen: Path) -> Dict[str, object]:
    """Per-study signal table ``run/signals_D.csv`` and label-level arrays of one split. On val the
    K-ENS3 thresholds and the OOD fit are fitted (IC-E6-3, IC-E6-9) and written to ``frozen``; on test they
    are read from ``frozen``."""
    from xraybench.metrics import CalibrationMap

    P = PATHS[split]
    d = pd.read_csv(run / "studies_D.csv", dtype={"study_id": str, "subject_id": str})
    ids = d["study_id"].tolist()
    N = len(ids)
    pos = {s: i for i, s in enumerate(ids)}
    ref = pd.read_csv(P["ref"], dtype={"study_id": str}).set_index("study_id")
    ref_codes = ref.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy()
    gl = pd.concat([pd.read_csv(f, dtype={"study_id": str}) for f in P["gen_labels"]]).set_index("study_id")
    gen_codes = gl.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy()
    gen_bin, ref_bin = S.binarize_codes(gen_codes), S.binarize_codes(ref_codes)
    out = S.outcomes(gen_bin, ref_bin)
    out_u1 = S.outcomes(((gen_codes == 1) | (gen_codes == 3)).astype(np.int8),
                        ((ref_codes == 1) | (ref_codes == 3)).astype(np.int8))
    sig: Dict[str, np.ndarray] = {}
    P_k = _probs(P["kens3"], ids)
    members = {m: _probs(f, ids) for m, f in P["members"].items()}
    c2p = json.loads(C2_PARAMS.read_text())
    P_c2 = CalibrationMap.from_dict(c2p["seeds"][str(SEED)]["calibration"]).apply(members["C2"])
    frozen.mkdir(parents=True, exist_ok=True)
    thr_path = frozen / "kens3_thresholds.json"
    if split == "val":
        man = pd.read_csv(MANIFEST, usecols=["study_id", "subject_id", "split"], dtype=str)
        val = man[man["split"] == "val"]
        dcal_pat = set(d.loc[d["dfit"] == 0, "subject_id"])
        thr_ids = val.loc[~val["subject_id"].isin(dcal_pat), "study_id"].tolist()
        thr_k = S.f1max_thresholds(S.binarize_codes(ref.loc[thr_ids, list(CHEXBERT_COLUMNS)].to_numpy()),
                                   _probs(P["kens3"], thr_ids))
        write_json(thr_path, {"labels": list(LABELS), "thresholds": thr_k.tolist(), "n_fit_studies": len(thr_ids),
                              "fit_on": "val studies of patients outside D-cal",
                              "rule": "per-label F1-max (xraybench.metrics.f1_optimal_threshold), U-Zero reference, "
                                      "positive iff p >= t; K-ENS3 seed 20261015"})
    else:
        thr_k = np.asarray(json.loads(thr_path.read_text())["thresholds"], dtype=np.float64)
    k_bin = (P_k >= thr_k[None, :]).astype(np.int8)
    prompt = pd.read_csv(P["c2lab"], dtype={"study_id": str}).set_index("study_id")
    prompt_bin = prompt.loc[ids, [f"pred_{c[5:]}" for c in PROB_COLUMNS]].to_numpy().astype(np.int8)
    resc = pd.read_csv(run / "gen" / "rescore_C0.csv", dtype={"study_id": str}).set_index("study_id").loc[ids]
    P_g = resc[[c.replace("prob_", "gcls_prob_") for c in PROB_COLUMNS]].to_numpy(dtype=np.float64)
    sig["U1_kens3"], sig["U1_c2"], sig["U1_gcls"] = S.u1_entropy(P_k), S.u1_entropy(P_c2), S.u1_entropy(P_g)
    sig["U2_margin"], sig["U2_near"] = S.u2_margin(P_k, thr_k)
    sig["U3a"] = S.disagreement(gen_bin, k_bin)
    sig["U3b"] = S.disagreement(gen_bin, prompt_bin)
    sig["U3c"] = S.u3c_spread([members["C2"], members["C1"], members["K-RAD"]])
    for k, c in (("U4_nll_mean", "tok_nll_mean"), ("U4_nll_max", "tok_nll_max"), ("U4_ent_mean", "tok_ent_mean"),
                 ("U4_nll_find", "tok_nll_mean_find")):
        sig[k] = resc[c].to_numpy(float)
    rows_u5 = pd.read_csv(run / "rows_U5.csv", dtype={"study_id": str})
    b5 = _lab_bin(run / "chexbert" / "gen_U5.csv", rows_u5)
    k_idx = rows_u5["row_key"].str.rsplit("|s", n=1).str[1].astype(int).to_numpy()
    sb = np.zeros((K_SAMPLES, N, 14), dtype=np.int8)
    for r, (s_, k) in enumerate(zip(rows_u5["study_id"], k_idx)):
        sb[k, pos[s_]] = b5[r]
    u5 = S.u5_self_consistency(sb, gen_bin)
    sig["U5_vote_ent"], sig["U5_disagree"] = u5["U5_vote_ent"], u5["U5_disagree"]
    rows6 = pd.read_csv(run / "rows_U6a.csv", dtype={"study_id": str})
    b6 = _lab_bin(run / "chexbert" / "gen_U6a.csv", rows6)
    none_m = (rows6["condition"] == "NONE").to_numpy()
    none_bin = np.zeros((N, 14), np.int8)
    none_bin[[pos[x] for x in rows6.loc[none_m, "study_id"]]] = b6[none_m]
    sig["U6a_flips"] = S.disagreement(gen_bin, none_bin)
    c0r_m = (rows6["condition"] == "C0r").to_numpy()
    c0r_flips = S.disagreement(gen_bin[[pos[x] for x in rows6.loc[c0r_m, "study_id"]]], b6[c0r_m]) if c0r_m.any() else None
    rows6b = pd.read_csv(run / "rows_U6b.csv", dtype={"study_id": str})
    tta_bin = np.zeros((N, 14), np.int8)
    tta_bin[[pos[x] for x in rows6b["study_id"]]] = _lab_bin(run / "chexbert" / "gen_U6b.csv", rows6b)
    sig["U6b_flips"] = S.disagreement(gen_bin, tta_bin)
    g = pd.read_csv(run / "greedy_D.csv", dtype={"study_id": str}, keep_default_na=False).set_index("study_id").loc[ids]
    texts = g["generated_report"].tolist()
    sig.update(S.style_signals(texts, g["n_new_tokens"].tolist(), g["stop_reason"].tolist()))
    sys.path.insert(0, str(REPO / "CXRayGPT"))
    import core  # noqa: E402  (legacy module, imported unchanged)

    sig.update(S.h0_scores(texts, P_g, core))
    ood_path = frozen / "u8_ood_fit.npz"
    if split == "val" and not ood_path.exists():
        fit = S.mahalanobis_fit(load_train_cls())
        np.savez(ood_path, mean=fit["mean"], precision=fit["precision"], shrinkage=fit["shrinkage"])
    f = np.load(ood_path)
    sig["U8_ood"] = S.mahalanobis(load_cls(split, ids), {"mean": f["mean"], "precision": f["precision"]})
    tab = d.copy()
    for k in ("E1", "E1_count", "FA_count", "OM_count", "E_rare", "ref_normal"):
        tab[k] = out[k]
    tab["E1_uones"], tab["E1_count_uones"] = out_u1["E1"], out_u1["E1_count"]
    for k, v in sig.items():
        tab[k] = v
    gp = run / "green" / ("green_Dcal.csv" if split == "val" else "green_test.csv")
    if gp.exists():
        gr = pd.read_csv(gp, dtype={"study_id": str}).set_index("study_id")
        tab["E_GREEN"] = tab["study_id"].map(gr["green_sig_total"])
    # false-reassurance inputs (design 10): per label generated / prompt / reference / NONE / TTA status
    lang = np.array([any(S.language_flags(t, r).values()) for t, r in zip(texts, g["stop_reason"])], dtype=np.int8)
    tab["language_flag"] = lang
    tab.to_csv(run / "signals_D.csv", index=False)
    np.savez_compressed(run / "label_level_D.npz", err=out["err"], fa=out["fa"], om=out["om"], P_k=P_k, thr_k=thr_k,
                        gen_bin=gen_bin, ref_bin=ref_bin, k_bin=k_bin, prompt_bin=prompt_bin, none_bin=none_bin,
                        tta_bin=tta_bin, vote_ent=u5["vote_ent_label"])
    summ = {"split": split, "n": N, "E1_rate": float(out["E1"].mean()), "E1_count_mean": float(out["E1_count"].mean()),
            "E_rare_rate": float(out["E_rare"].mean()), "E1_uones_rate": float(out_u1["E1"].mean()),
            "c0r": None if c0r_flips is None else {"n": int(len(c0r_flips)), "mean_flips": float(c0r_flips.mean()),
                                                   "share_any_flip": float((c0r_flips > 0).mean())},
            "U6a_mean_flips": float(sig["U6a_flips"].mean()), "U6b_mean_flips": float(sig["U6b_flips"].mean()),
            "U5_mean_disagree": float(sig["U5_disagree"].mean()),
            "share_any_flip": {"U6a": float((sig["U6a_flips"] > 0).mean()), "U6b": float((sig["U6b_flips"] > 0).mean()),
                               "U5_any_sample": float((sig["U5_disagree"] > 0).mean())},
            "missing_signal_values": {k: int(np.isnan(v).sum()) for k, v in sig.items()}}
    write_json(run / "assemble_summary.json", summ)
    return summ


def cmd_assemble(args) -> int:
    summ = assemble("val", RUN, RUN / "frozen")
    print(json.dumps({k: summ[k] for k in ("n", "E1_rate", "c0r", "U6a_mean_flips", "U6b_mean_flips")}))
    return 0


# ------------------------------------------------------------------ analyze
def _fill(sig: Dict[str, np.ndarray], fit_mask: np.ndarray) -> Dict[str, object]:
    """NaN signal values (U4 finding NLL when a report has no finding sentence) -> D-fit median (frozen)."""
    med = {}
    for k, v in sig.items():
        if np.isnan(v).any():
            m = float(np.nanmedian(v[fit_mask]))
            sig[k] = np.where(np.isnan(v), m, v)
            med[k] = m
    return med


def analyze(tab: pd.DataFrame, lab: Optional[Dict[str, np.ndarray]] = None, *, n_boot: int = 2000,
            n_opt: int = 200, test_structure: Optional[pd.Series] = None) -> Dict[str, object]:
    """All D-fit / D-cal analyses on the assembled table (pure; the CLI writes the result)."""
    fit = tab["dfit"].to_numpy() == 1
    cal = ~fit
    y = tab["E1"].to_numpy(int)
    sig_names = [c for c in S.MODEL_POOL + ("U4_nll_find", "H0") if c in tab.columns]
    sig = {k: tab[k].to_numpy(float) for k in sig_names}
    fill = _fill(sig, fit)
    res: Dict[str, object] = {"created_utc": utc(), "n": {"D": int(len(tab)), "D_fit": int(fit.sum()), "D_cal": int(cal.sum()),
                                                          "patients_fit": int(tab.loc[fit, "subject_id"].nunique()),
                                                          "patients_cal": int(tab.loc[cal, "subject_id"].nunique())},
                              "prevalence": {"D_fit": float(y[fit].mean()), "D_cal": float(y[cal].mean())},
                              "nan_fill_dfit_median": fill}
    sfit = {k: v[fit] for k, v in sig.items()}
    scal = {k: v[cal] for k, v in sig.items()}
    sub_fit = tab.loc[fit, "subject_id"].to_numpy()
    sub_cal = tab.loc[cal, "subject_id"].to_numpy()
    yf, yc = y[fit], y[cal]
    # single signals (F3, descriptive; D-fit AUROC for B-best, D-cal AUROC reported)
    res["single_signals"] = {k: {"auroc_fit": M.auroc(yf, sfit[k]), "auroc_cal": M.auroc(yc, scal[k]),
                                 "aurc_cal": M.aurc(yc, scal[k])} for k in sig_names}
    bb = S.best_single(sfit, yf)
    res["B_best"] = bb
    model = S.forward_select(sfit, yf, sub_fit)
    res["R"] = model.to_dict()
    # calibration on D-cal
    z_r = model.decision(scal)
    platt_r = M.Platt.fit(z_r, yc)
    platt_b = M.Platt.fit(scal[bb["name"]], yc)
    platt_h = M.Platt.fit(scal["H0"], yc)
    iso_r = M.Isotonic.fit(z_r, yc)
    risk = {"R": platt_r(z_r), "B_best": platt_b(scal[bb["name"]]), "H0": platt_h(scal["H0"])}
    res["calibration_maps"] = {"R": platt_r.to_dict(), "B_best": platt_b.to_dict(), "H0": platt_h.to_dict(),
                               "R_isotonic_n_knots": int(len(iso_r.x))}
    count = tab.loc[cal, "E1_count"].to_numpy(float)
    res["dcal_metrics"] = {k: M.report_metrics(yc, v, count=count) for k, v in risk.items()}
    res["dcal_metrics"]["R_isotonic"] = M.report_metrics(yc, iso_r(z_r), count=count)
    res["dcal_metrics"]["R_fit_insample"] = M.report_metrics(yf, platt_r(model.decision(sfit)))
    # honest calibration estimate: 2-fold patient cross-fitted Platt within D-cal
    folds = S.patient_folds(sub_cal, 2, SEED)
    cf = np.zeros(len(yc))
    for f_ in (0, 1):
        m_ = M.Platt.fit(z_r[folds != f_], yc[folds != f_])
        cf[folds == f_] = m_(z_r[folds == f_])
    res["dcal_metrics"]["R_crossfit_platt"] = {"ece": M.ece_equal_mass(yc, cf), "brier": M.brier(yc, cf),
                                               **M.calibration_intercept_slope(yc, cf)}
    res["risk_coverage_dcal"] = {k: M.risk_coverage_table(yc, v) for k, v in risk.items()}
    res["reliability_dcal"] = {k: M.reliability_bins(yc, v) for k, v in risk.items()}
    # thresholds (7)
    th = S.band_thresholds(risk["R"], yc)
    res["thresholds"] = th
    res["bands_dcal"] = S.band_summary(S.apply_bands(risk["R"], th), yc)
    # paired bootstrap on D-cal (R, maps fixed)
    rs = M.ClusterResampler(sub_cal, n_boot=n_boot, seed=SEED)

    def fn(idx):
        o = {}
        for k, v in risk.items():
            o[f"aurc_{k}"] = M.aurc(yc[idx], v[idx])
            o[f"auroc_{k}"] = M.auroc(yc[idx], v[idx])
        o["d_aurc_R_B"] = o["aurc_R"] - o["aurc_B_best"]
        o["d_aurc_R_H0"] = o["aurc_R"] - o["aurc_H0"]
        o["d_auroc_R_B"] = o["auroc_R"] - o["auroc_B_best"]
        o["d_auroc_R_H0"] = o["auroc_R"] - o["auroc_H0"]
        o["ece_R"] = M.ece_equal_mass(yc[idx], risk["R"][idx])
        o["slope_R"] = M.calibration_intercept_slope(yc[idx], risk["R"][idx])["slope"]
        o["drop80_R"] = float(yc[idx].mean()) - M.risk_at_coverage(yc[idx], risk["R"][idx], 0.8)
        o["mono_R"] = M.monotonicity_share(yc[idx], risk["R"][idx])
        return o

    pt = fn(np.arange(len(yc)))
    reps = M.bootstrap_metrics(fn, rs)
    res["bootstrap_dcal"] = {"design": rs.describe(), **{k: M.summarise_reps(pt[k], reps[k]) for k in pt}}
    from xraybench.stats import holm

    res["families_dcal"] = {
        "F1": holm({"R-B_best": res["bootstrap_dcal"]["d_aurc_R_B"]["p_value"],
                    "R-H0": res["bootstrap_dcal"]["d_aurc_R_H0"]["p_value"]}),
        "F2": holm({"R-B_best": res["bootstrap_dcal"]["d_auroc_R_B"]["p_value"],
                    "R-H0": res["bootstrap_dcal"]["d_auroc_R_H0"]["p_value"]})}
    # gate preview on D-cal (development only; the gate is decided on test)
    b = res["bootstrap_dcal"]
    res["gate_preview_dcal"] = {
        "G6-a": bool(b["d_aurc_R_B"]["ci_high"] < 0 and b["d_auroc_R_B"]["ci_low"] > 0),
        "G6-b": bool(res["dcal_metrics"]["R_crossfit_platt"]["ece"] <= 0.05 and b["slope_R"]["ci_low"] <= 1 <= b["slope_R"]["ci_high"]),
        "G6-c": bool(b["drop80_R"]["ci_low"] > 0 and pt["mono_R"] >= 0.9),
        "note": "development preview; G6-b uses the cross-fitted D-cal ECE; G6-V needs ReXVal"}
    # MDD (9.2)
    if test_structure is not None:
        en_cal = M.effective_n(yc, sub_cal)
        sizes = test_structure.value_counts().to_numpy(float)
        m_star_t = float((sizes ** 2).sum() / sizes.sum())
        icc = max(en_cal["icc"], 0.0)
        deff_t = 1 + (m_star_t - 1) * icc
        n_eff_t = len(test_structure) / deff_t
        res["mdd"] = {"dcal_effective_n": en_cal, "test_n": int(len(test_structure)),
                      "test_patients": int(test_structure.nunique()), "test_m_star": m_star_t, "test_deff_from_dcal_icc": deff_t,
                      "test_effective_n": n_eff_t}
        for k in ("d_aurc_R_B", "d_aurc_R_H0", "d_auroc_R_B", "d_auroc_R_H0"):
            se = b[k]["se_boot"]
            mdd = M.mdd_scaled(se, en_cal["n_eff"], n_eff_t)
            res["mdd"][k] = {"dcal_effect": b[k]["point"], "dcal_se": se, "test_mdd": mdd,
                             "underpowered": bool(abs(b[k]["point"]) < mdd)}
    # optimism (9.1): refit R (fixed features, C) and its Platt map in bootstrap replicates of D
    z_all_feats = {k: v for k, v in sig.items()}
    rs_all = M.ClusterResampler(tab["subject_id"].to_numpy(), n_boot=n_opt, seed=SEED + 9)
    opt = []
    y_all = y
    for i in range(n_opt):
        idx = rs_all.indices(i)
        bs_sig = {k: v[idx] for k, v in z_all_feats.items()}
        try:
            mb = S.fit_fixed(bs_sig, y_all[idx], model.features, model.C)
        except ValueError:
            continue
        a_boot = M.auroc(y_all[idx], mb.decision(bs_sig))
        a_orig = M.auroc(y_all, mb.decision(z_all_feats))
        opt.append(a_boot - a_orig)
    res["optimism_auroc"] = {"n_boot": len(opt), "mean": float(np.mean(opt)) if opt else None,
                             "note": "fixed features and C (selection not repeated); apparent minus original-sample AUROC"}
    # subgroups (descriptive, D-cal)
    sub = {}
    tc = tab.loc[cal]
    groups = {"view_AP": tc["view_position"].eq("AP").to_numpy(), "view_PA": tc["view_position"].eq("PA").to_numpy(),
              "ref_normal": tc["ref_normal"].eq(1).to_numpy(), "ref_abnormal": tc["ref_normal"].eq(0).to_numpy(),
              "official_validate": tc["split_source"].ne("train_carveout").to_numpy(),
              "carveout": tc["split_source"].eq("train_carveout").to_numpy()}
    for name, m in groups.items():
        if m.sum() >= 30 and 0 < yc[m].sum() < m.sum():
            sub[name] = {"n": int(m.sum()), "e1_rate": float(yc[m].mean()), "mean_risk": float(risk["R"][m].mean()),
                         "ece": M.ece_equal_mass(yc[m], risk["R"][m], n_bins=min(15, max(2, int(m.sum() // 30)))),
                         "auroc": M.auroc(yc[m], risk["R"][m])}
        else:
            sub[name] = {"n": int(m.sum())}
    res["subgroups_dcal"] = sub
    # sensitivities
    sens = {}
    if "E1_uones" in tab.columns:
        yu = tab.loc[cal, "E1_uones"].to_numpy(int)
        sens["U_ones_outcome"] = {"prevalence": float(yu.mean()), "auroc_R": M.auroc(yu, risk["R"]),
                                  "aurc_R": M.aurc(yu, risk["R"]), "aurc_B_best": M.aurc(yu, risk["B_best"])}
    if "E_GREEN" in tab.columns and tab.loc[cal, "E_GREEN"].notna().all():
        gcount = tab.loc[cal, "E_GREEN"].to_numpy(float)
        sens["E_GREEN"] = {"mean": float(gcount.mean()), "share_ge1": float((gcount >= 1).mean()),
                           **{f"aurc_{k}": M.aurc(gcount, v) for k, v in risk.items()},
                           "aurc_oracle": M.aurc_oracle(gcount), "aurc_random": float(gcount.mean()),
                           "kendall_tau_b_vs_E1_count": M.kendall_tau_b(gcount, count)}
    ov = groups["official_validate"]
    sens["official_validate_only"] = {k: {"n": int(ov.sum()), "auroc": M.auroc(yc[ov], v[ov]), "aurc": M.aurc(yc[ov], v[ov])}
                                      for k, v in risk.items()}
    res["sensitivity_dcal"] = sens
    # label-level model (5.3, F4)
    if lab is not None:
        X = S.label_rows(lab["P_k"], lab["thr_k"], lab["gen_bin"], lab["k_bin"], lab["prompt_bin"], lab["vote_ent"])
        E = lab["err"].astype(int)
        N = E.shape[0]
        rows_fit = np.repeat(fit, 12)
        yl = E.reshape(-1)
        sc = S.Standardizer.fit(X[rows_fit][:, :5])

        def design(Xr):
            return np.hstack([sc(Xr[:, :5]), Xr[:, 5:]])

        folds_l = np.repeat(S.patient_folds(tab["subject_id"].to_numpy(), S.N_FOLDS, SEED), 12)
        cvs = {C: M.auroc(yl[rows_fit], _oof(design(X[rows_fit]), yl[rows_fit], folds_l[rows_fit], C)) for C in S.C_GRID}
        C_l = max(S.C_GRID, key=lambda c: (cvs[c], -S.C_GRID.index(c)))
        from sklearn.linear_model import LogisticRegression

        ml = LogisticRegression(C=C_l, max_iter=5000).fit(design(X[rows_fit]), yl[rows_fit])
        zl = ml.decision_function(design(X[~rows_fit]))
        pl = M.Platt.fit(zl, yl[~rows_fit])
        pr = pl(zl).reshape(-1, 12)
        err_cal = E[cal]
        marg = -S.margins(lab["P_k"][cal], lab["thr_k"])
        mdl = S.macro_label_auroc(err_cal, pr)
        base = S.macro_label_auroc(err_cal, marg)
        lres = {"C": C_l, "cv_auroc_fit": cvs, "macro_auroc_model": mdl, "macro_auroc_margin": base,
                "pooled": M.report_metrics(err_cal.reshape(-1), pr.reshape(-1)),
                "coef": ml.coef_[0].tolist(), "intercept": float(ml.intercept_[0]), "scaler_mean": sc.mean.tolist(),
                "scaler_sd": sc.sd.tolist(), "platt": pl.to_dict(), "features": list(S.LABEL_FEATURES) + list(S.RISK_LABELS)}
        rs_l = M.ClusterResampler(sub_cal, n_boot=n_boot, seed=SEED)

        def fn_l(idx):
            a = S.macro_label_auroc(err_cal[idx], pr[idx])["macro"]
            b_ = S.macro_label_auroc(err_cal[idx], marg[idx])["macro"]
            return {"d_macro": a - b_}

        reps_l = M.bootstrap_metrics(fn_l, rs_l)
        lres["d_macro_auroc_model_minus_margin"] = M.summarise_reps(mdl["macro"] - base["macro"], reps_l["d_macro"])
        res["label_level"] = lres
    res["_model_objects"] = {"R": model, "platt_R": platt_r, "platt_B": platt_b, "platt_H0": platt_h, "iso_R": iso_r}
    return res


def _oof(X, y, folds, C):
    from sklearn.linear_model import LogisticRegression

    oof = np.zeros(len(y))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        oof[te] = LogisticRegression(C=C, max_iter=5000).fit(X[tr], y[tr]).decision_function(X[te])
    return oof


def _c4lab_probs_orig(path: Path, ids) -> tuple:
    """Exp 3 classifier file (original-image rows ``orig|<study>``): probabilities of the covered ``ids``."""
    df = pd.read_csv(path, dtype={"study_id": str, "key": str})
    if "key" in df.columns:
        df = df[df["key"].str.startswith("orig|")]
    if "seed" in df.columns:
        df = df[df["seed"].astype(int) == SEED]
    df = df.drop_duplicates("study_id").set_index("study_id")
    cov = np.array([s_ in df.index for s_ in ids])
    return df.loc[[s_ for s_, c in zip(ids, cov) if c], list(PROB_COLUMNS)].to_numpy(np.float64), cov


def g1_descriptive(d: pd.DataFrame, frozen: Path, split: str = "val", run: Optional[Path] = None,
                   n_boot: int = 0) -> Optional[Dict[str, object]]:
    """D11: G1 (Exp 2, seed 20261015, ckpt50) signals U1, U3a, U3b, U4, U7 and H0 on the same studies; single
    signal AUROC / AURC for G1's own E1 (no fitting, no family, no gate). ``split="test"`` is read only inside
    the logged T9 access, after T8 wrote the G1 test rescoring."""
    from xraybench.metrics import CalibrationMap

    run = run or (RUN if split == "val" else TEST_RUN)
    resc_p = run / "g1" / "g1_rescore.csv"
    if not resc_p.exists():
        return None
    ids = d["study_id"].tolist()
    if split == "val":
        src = {"ref": REF_LABELS, "gen_labels": G1_GEN_LAB_VAL, "gen": G1_GEN_VAL, "kens3": KENS3_VAL,
               "prompt": G1_LABELS / "val_labels.csv", "g1cls": G1_PROBS_VAL["G1-cls"]}
    else:
        src = {"ref": PATHS["test"]["ref"], "gen_labels": G1_TEST["gen_labels"], "gen": G1_TEST["gen"],
               "kens3": PATHS["test"]["kens3"], "prompt": G1_TEST["labels_dir"] / "test_labels.csv",
               "g1cls": G1_TEST["g1cls"]}
    ref = pd.read_csv(src["ref"], dtype={"study_id": str}).set_index("study_id")
    gl = pd.read_csv(src["gen_labels"], dtype={"study_id": str})
    gl = gl[gl["seed"] == SEED].set_index("study_id") if "seed" in gl.columns else gl.set_index("study_id")
    gen_bin = S.binarize_codes(gl.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy())
    y = S.outcomes(gen_bin, S.binarize_codes(ref.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy()))["E1"]
    sig, masks = {}, {}
    par = json.loads((E2 / "predictions" / "C4-lab_params_val.json").read_text())
    cmap = CalibrationMap.from_dict(par["seeds"][str(SEED)]["calibration"])
    if split == "val":
        c4, cov = _probs(G1_PROBS_VAL["C4-lab"], ids), np.ones(len(ids), bool)
    else:
        c4, cov = _c4lab_probs_orig(G1_TEST["c4lab"], ids)
    u1c4 = np.full(len(ids), np.nan)
    if cov.any():
        u1c4[cov] = S.u1_entropy(cmap.apply(c4))
    sig["U1_c4lab"], masks["U1_c4lab"] = u1c4, cov
    sig["U1_g1cls"] = S.u1_entropy(_probs(src["g1cls"], ids))
    g1c = _probs(src["g1cls"], ids)
    thr_k = np.asarray(json.loads((frozen / "kens3_thresholds.json").read_text())["thresholds"])
    sig["U3a_vs_kens3"] = S.disagreement(gen_bin, (_probs(src["kens3"], ids) >= thr_k[None, :]).astype(np.int8))
    pr = pd.read_csv(src["prompt"], dtype={"study_id": str}).set_index("study_id")
    sig["U3b"] = S.disagreement(gen_bin, pr.loc[ids, [f"pred_{c[5:]}" for c in PROB_COLUMNS]].to_numpy().astype(np.int8))
    r = pd.read_csv(resc_p, dtype={"study_id": str}).set_index("study_id").loc[ids]
    sig["U4_nll_mean"], sig["U4_nll_max"], sig["U4_ent_mean"] = (r[c].to_numpy(float) for c in
                                                                  ("tok_nll_mean", "tok_nll_max", "tok_ent_mean"))
    g = pd.read_csv(src["gen"], dtype={"study_id": str}, keep_default_na=False)
    g = (g[g["seed"] == SEED] if "seed" in g.columns else g).set_index("study_id").loc[ids]
    sig.update(S.style_signals(g["generated_report"].tolist(), g["n_new_tokens"].tolist(), g["stop_reason"].tolist()))
    sys.path.insert(0, str(REPO / "CXRayGPT"))
    import core  # noqa: E402

    sig["H0"] = S.h0_scores(g["generated_report"].tolist(), g1c, core)["H0"]
    note = ("descriptive (D11); U3a uses K-ENS3 thresholds (G1 has no separate best classifier); U1 C4-lab "
            "through its val temperature map")
    if split == "val":
        cal = d["dfit"].to_numpy() == 0
        return {"n": len(ids), "E1_rate": float(y.mean()), "E1_rate_dcal": float(y[cal].mean()),
                "signals": {k: {"auroc_D": M.auroc(y, v), "auroc_Dcal": M.auroc(y[cal], v[cal]),
                                "aurc_Dcal": M.aurc(y[cal], v[cal])} for k, v in sig.items()},
                "aurc_random_dcal": float(y[cal].mean()), "aurc_oracle_dcal": M.aurc_oracle(y[cal]), "note": note}
    out = {"n": len(ids), "patients": int(d["subject_id"].nunique()), "E1_rate": float(y.mean()), "signals": {},
           "aurc_random": float(y.mean()), "aurc_oracle": M.aurc_oracle(y),
           "note": note + "; test: C4-lab probabilities from the Exp 3 test classifier file (original-image rows), "
                          "U1_c4lab on the covered studies only"}
    sub = d["subject_id"].to_numpy()
    for k, v in sig.items():
        m = masks.get(k, np.ones(len(ids), bool)) & ~np.isnan(v)
        e = {"n": int(m.sum()), "auroc": M.auroc(y[m], v[m]), "aurc": M.aurc(y[m], v[m])}
        if n_boot and m.sum() > 10:
            rs = M.ClusterResampler(sub[m], n_boot=n_boot, seed=SEED)
            ym, vm = y[m], v[m]
            reps = M.bootstrap_metrics(lambda idx: {"a": M.auroc(ym[idx], vm[idx])}, rs)
            e["auroc_ci"] = M.summarise_reps(e["auroc"], reps["a"])
        out["signals"][k] = e
    return out


def cmd_analyze(args) -> int:
    tab = pd.read_csv(RUN / "signals_D.csv", dtype={"study_id": str, "subject_id": str})
    lab = dict(np.load(RUN / "label_level_D.npz"))
    # test cluster structure for the MDD: study -> patient mapping of the locked manifest (metadata only)
    man = pd.read_csv(MANIFEST, usecols=["study_id", "subject_id", "split"], dtype=str)
    test_struct = man.loc[man["split"] == "test", "subject_id"].reset_index(drop=True)
    res = analyze(tab, lab, n_boot=args.n_boot, n_opt=args.n_opt, test_structure=test_struct)
    objs = res.pop("_model_objects")
    frozen = RUN / "frozen"
    write_json(frozen / "risk_model.json", {"R": objs["R"].to_dict(), "platt_R": objs["platt_R"].to_dict(),
                                            "platt_B_best": objs["platt_B"].to_dict(), "B_best": res["B_best"]["name"],
                                            "platt_H0": objs["platt_H0"].to_dict(), "isotonic_R": objs["iso_R"].to_dict(),
                                            "thresholds": res["thresholds"], "nan_fill": res["nan_fill_dfit_median"],
                                            "label_level": {k: res.get("label_level", {}).get(k) for k in
                                                            ("C", "coef", "intercept", "scaler_mean", "scaler_sd",
                                                             "platt", "features")}})
    res["g1_descriptive"] = g1_descriptive(pd.read_csv(RUN / "studies_D.csv", dtype={"study_id": str, "subject_id": str}), frozen)
    res["inputs_sha256"] = {rel(p): _sha(p) for p in (RUN / "signals_D.csv", RUN / "label_level_D.npz",
                                                     frozen / "risk_model.json", frozen / "kens3_thresholds.json",
                                                     frozen / "u8_ood_fit.npz")}
    write_json(E6 / "val_results.json", res)
    print(json.dumps({"B_best": res["B_best"]["name"], "R_features": res["R"]["features"],
                      "auroc_R": res["dcal_metrics"]["R"]["auroc"], "aurc_R": res["dcal_metrics"]["R"]["aurc"],
                      "aurc_B": res["dcal_metrics"]["B_best"]["aurc"], "aurc_H0": res["dcal_metrics"]["H0"]["aurc"]}))
    return 0


def _sha(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ frozen evaluation (T9; val preflight)
def evaluate_frozen(tab: pd.DataFrame, lab: Dict[str, np.ndarray], frozen: Dict[str, object], *, n_boot: int = 2000,
                    s1_codes: Optional[np.ndarray] = None, rexval: Optional[Dict[str, object]] = None,
                    primary: str = "E1") -> Dict[str, object]:
    """Apply the frozen R, maps and thresholds to an assembled table (no fitting). Used once on test (T9) and
    on D-cal as the preflight (must reproduce the D-cal numbers of ``val_results.json``)."""
    from xraybench.stats import holm

    y = tab["E1"].to_numpy(int)
    sub = tab["subject_id"].to_numpy()
    sig = {k: tab[k].to_numpy(float) for k in tab.columns if k.startswith(("U", "H0"))}
    for k, m in (frozen.get("nan_fill") or {}).items():
        if k in sig:
            sig[k] = np.where(np.isnan(sig[k]), m, sig[k])
    R = S.RiskModel.from_dict(frozen["R"])
    pr = M.Platt(frozen["platt_R"]["a"], frozen["platt_R"]["b"])
    pb = M.Platt(frozen["platt_B_best"]["a"], frozen["platt_B_best"]["b"])
    ph = M.Platt(frozen["platt_H0"]["a"], frozen["platt_H0"]["b"])
    risk = {"R": pr(R.decision(sig)), "B_best": pb(sig[frozen["B_best"]]), "H0": ph(sig["H0"])}
    count = tab["E1_count"].to_numpy(float)
    res: Dict[str, object] = {"n": int(len(tab)), "patients": int(len(np.unique(sub))), "prevalence": float(y.mean()),
                              "metrics": {k: M.report_metrics(y, v, count=count) for k, v in risk.items()},
                              "risk_coverage": {k: M.risk_coverage_table(y, v) for k, v in risk.items()},
                              "reliability": {k: M.reliability_bins(y, v) for k, v in risk.items()}}
    iso = frozen.get("isotonic_R")
    if iso:
        res["metrics"]["R_isotonic"] = M.report_metrics(y, M.Isotonic(iso["x"], iso["y"])(R.decision(sig)), count=count)
    rs = M.ClusterResampler(sub, n_boot=n_boot, seed=SEED)
    singles = [k for k in S.MODEL_POOL + ("U4_nll_find", "H0") if k in sig]

    def fn(idx):
        o = {}
        for k, v in risk.items():
            o[f"aurc_{k}"] = M.aurc(y[idx], v[idx])
            o[f"auroc_{k}"] = M.auroc(y[idx], v[idx])
        o["d_aurc_R_B"] = o["aurc_R"] - o["aurc_B_best"]
        o["d_aurc_R_H0"] = o["aurc_R"] - o["aurc_H0"]
        o["d_auroc_R_B"] = o["auroc_R"] - o["auroc_B_best"]
        o["d_auroc_R_H0"] = o["auroc_R"] - o["auroc_H0"]
        o["ece_R"] = M.ece_equal_mass(y[idx], risk["R"][idx])
        o["slope_R"] = M.calibration_intercept_slope(y[idx], risk["R"][idx])["slope"]
        o["drop80_R"] = float(y[idx].mean()) - M.risk_at_coverage(y[idx], risk["R"][idx], 0.8)
        o["mono_R"] = M.monotonicity_share(y[idx], risk["R"][idx])
        for k in singles:
            o[f"auroc05_{k}"] = M.auroc(y[idx], sig[k][idx]) - 0.5
        return o

    pt = fn(np.arange(len(y)))
    reps = M.bootstrap_metrics(fn, rs)
    b = {k: M.summarise_reps(pt[k], reps[k]) for k in pt}
    res["bootstrap"] = {"design": rs.describe(), **b}
    res["families"] = {"F1": holm({"R-B_best": b["d_aurc_R_B"]["p_value"], "R-H0": b["d_aurc_R_H0"]["p_value"]}),
                       "F2": holm({"R-B_best": b["d_auroc_R_B"]["p_value"], "R-H0": b["d_auroc_R_H0"]["p_value"]}),
                       "F3": holm({k: b[f"auroc05_{k}"]["p_value"] for k in singles})}
    # bands with the frozen thresholds
    band = S.apply_bands(risk["R"], frozen["thresholds"])
    res["bands"] = S.band_summary(band, y)
    auto_err = (band == 0) & (y == 1)
    res["false_reassurance_auto_band"] = S.false_reassurance(
        lab["err"][auto_err], lab["gen_bin"][auto_err], lab["prompt_bin"][auto_err], lab["ref_bin"][auto_err],
        lab["none_bin"][auto_err], lab["tta_bin"][auto_err], tab["language_flag"].to_numpy()[auto_err])
    res["false_reassurance_all_errors"] = S.false_reassurance(
        lab["err"], lab["gen_bin"], lab["prompt_bin"], lab["ref_bin"], lab["none_bin"], lab["tta_bin"],
        tab["language_flag"].to_numpy())
    # label level (F4)
    ll = frozen.get("label_level") or {}
    if ll.get("coef") is not None:
        X = S.label_rows(lab["P_k"], lab["thr_k"], lab["gen_bin"], lab["k_bin"], lab["prompt_bin"], lab["vote_ent"])
        Xd = np.hstack([(X[:, :5] - np.asarray(ll["scaler_mean"])) / np.asarray(ll["scaler_sd"]), X[:, 5:]])
        z = Xd @ np.asarray(ll["coef"]) + ll["intercept"]
        prl = M.Platt(ll["platt"]["a"], ll["platt"]["b"])(z).reshape(-1, 12)
        marg = -S.margins(lab["P_k"], lab["thr_k"])
        err = lab["err"].astype(int)
        mdl, base = S.macro_label_auroc(err, prl), S.macro_label_auroc(err, marg)

        def fnl(idx):
            return {"d": S.macro_label_auroc(err[idx], prl[idx])["macro"] - S.macro_label_auroc(err[idx], marg[idx])["macro"]}

        rl = M.bootstrap_metrics(fnl, rs)
        res["label_level"] = {"macro_auroc_model": mdl, "macro_auroc_margin": base,
                              "F4": M.summarise_reps(mdl["macro"] - base["macro"], rl["d"]),
                              "pooled": M.report_metrics(err.reshape(-1), prl.reshape(-1))}
    # gate (design 8)
    G = {"G6-V": None if rexval is None else bool(rexval["decision"]["gate_G6V"]),
         "G6-a": bool(res["families"]["F1"]["R-B_best"]["reject"] and b["d_aurc_R_B"]["point"] < 0
                      and b["d_auroc_R_B"]["ci_low"] > 0),
         "G6-b": bool(res["metrics"]["R"]["ece"] <= 0.05 and b["slope_R"]["ci_low"] <= 1 <= b["slope_R"]["ci_high"]),
         "G6-c": bool(b["drop80_R"]["ci_low"] > 0 and pt["mono_R"] >= 0.9)}
    G["validated_risk_model"] = bool(G["G6-V"] and G["G6-a"] and G["G6-b"] and G["G6-c"])
    res["gate"] = G
    res["primary_outcome"] = primary
    if primary == "E-GREEN":
        # design 3.2 fallback (V1 failed, V4 passed): E-GREEN count is the primary loss (count-AURC, never
        # dichotomised), GREEN on the full test split; same frozen risks, same bootstrap and Holm structure
        if "E_GREEN" not in tab.columns or tab["E_GREEN"].isna().any():
            raise SystemExit("E-GREEN primary needs GREEN on every test study (D3 alternative scope)")
        gl = tab["E_GREEN"].to_numpy(float)

        def fng(idx):
            o = {f"aurc_{k}": M.aurc(gl[idx], v[idx]) for k, v in risk.items()}
            o["d_aurc_R_B"] = o["aurc_R"] - o["aurc_B_best"]
            o["d_aurc_R_H0"] = o["aurc_R"] - o["aurc_H0"]
            return o

        ptg, repg = fng(np.arange(len(gl))), M.bootstrap_metrics(fng, rs)
        bg = {k: M.summarise_reps(ptg[k], repg[k]) for k in ptg}
        res["primary_E_GREEN"] = {"n": int(len(gl)), "mean": float(gl.mean()), "share_ge1": float((gl >= 1).mean()),
                                  "aurc_oracle": M.aurc_oracle(gl), "aurc_random": float(gl.mean()), "bootstrap": bg,
                                  "F1_E_GREEN": holm({"R-B_best": bg["d_aurc_R_B"]["p_value"],
                                                      "R-H0": bg["d_aurc_R_H0"]["p_value"]})}
    # secondary outcomes
    if "E_GREEN" in tab.columns and tab["E_GREEN"].notna().any():
        m = tab["E_GREEN"].notna().to_numpy()
        gc = tab.loc[m, "E_GREEN"].to_numpy(float)
        res["E_GREEN"] = {"n": int(m.sum()), **{f"aurc_{k}": M.aurc(gc, v[m]) for k, v in risk.items()},
                          "aurc_oracle": M.aurc_oracle(gc), "aurc_random": float(gc.mean())}
    if s1_codes is not None:
        m = ~np.isnan(s1_codes).any(1)
        o = S.outcomes(lab["gen_bin"][m], s1_codes[m].astype(np.int8))
        res["S1_reference"] = {"n": int(m.sum()), "prevalence": float(o["E1"].mean()),
                               **{f"auroc_{k}": M.auroc(o["E1"], v[m]) for k, v in risk.items()},
                               **{f"aurc_{k}": M.aurc(o["E1"], v[m]) for k, v in risk.items()}}
    return res


def _require_test(args, step: str) -> str:
    """Freeze present, step planned, --test-run and --reason given; logs one access (experiment6, analysis=step)."""
    if not FREEZE.exists():
        raise SystemExit("no ANALYSIS_FREEZE.json: test steps are refused before the analysis freeze")
    if step not in {t for t, _, _ in TEST_PLAN}:
        raise SystemExit(f"{step} is not a planned test access")
    if not args.test_run or not (args.reason or "").strip():
        raise SystemExit("test steps need --test-run and --reason")
    from xraybench.evaluate import guard_split_access

    return guard_split_access("test", True, args.reason, experiment="experiment6", analysis=step, model_id="G-ENC",
                              seeds=[SEED], config_hash=_sha(Path(__file__)), inputs_sha256=_sha(FREEZE))


def cmd_test(args) -> int:
    """Guarded test steps (CPU parts; T2-T5 GPU steps call scripts/exp6_generate.py / exp6_tta_cache.py with
    --split test --test-run, through scripts/gpu_lock.sh). Refused before ANALYSIS_FREEZE.json exists."""
    step = args.step
    if step in ("T2", "T3", "T4", "T5"):
        return _test_gpu(args)
    if step == "T8":
        return _test_g1(args)
    access = _require_test(args, step)
    TEST_RUN.mkdir(parents=True, exist_ok=True)
    frozen_dir = RUN / "frozen"
    if step == "T1":
        summ = build_rows("test", test_population(), TEST_RUN)
        write_json(TEST_RUN / "T1_summary.json", {**summ, "test_access_id": access})
    elif step == "T6":
        for n in ("U5", "U6a", "U6b"):
            out = TEST_RUN / "chexbert" / f"gen_{n}.csv"
            rc = run_gpu_job({"id": f"test_chexbert_{n}", "argv": [PY["xraygpt"], EVAL, "chexbert-label", "--predictions",
                                                                   rel(TEST_RUN / "gen" / f"gen_{n}.csv"), "--out", rel(out),
                                                                   "--cache", rel(TEST_RUN / "chexbert" / "cache.npz"),
                                                                   "--device", "cuda"]})
            if rc:
                return rc
    elif step == "T7":
        out = TEST_RUN / "green" / "green_test.csv"
        full = "full test" in str(json.loads(FREEZE.read_text())["primary_outcome"].get("green_scope", ""))
        preds = TEST_RUN / ("greedy_D.csv" if full else "greedy_green.csv")      # design 3.2 / D3
        return run_gpu_job({"id": "test_green", "argv": [PY["xrb-llm"], EVAL, "green-score", "--predictions",
                                                          rel(preds), "--split", "test",
                                                          "--reference-column", "target_original", "--out", rel(out),
                                                          "--cache", rel(TEST_RUN / "green" / "cache.json.gz"),
                                                          "--vram-cap-mib", "12288"]})
    elif step == "T9":
        fz = json.loads(FREEZE.read_text())
        bad = [k for k, v in fz["files_sha256"].items() if "/runs/val/frozen/" in k and _sha(REPO / k) != v]
        if bad:
            raise SystemExit(f"frozen objects changed since the freeze: {bad}")
        assemble("test", TEST_RUN, frozen_dir)
        tab = pd.read_csv(TEST_RUN / "signals_D.csv", dtype={"study_id": str, "subject_id": str})
        lab = dict(np.load(TEST_RUN / "label_level_D.npz"))
        frozen = json.loads((frozen_dir / "risk_model.json").read_text())
        res = evaluate_frozen(tab, lab, frozen, s1_codes=s1_codes(tab["study_id"].tolist()),
                              rexval=json.loads(REXVAL_RESULTS.read_text()),
                              primary=fz["primary_outcome"]["name"])
        res["wording"] = fz["primary_outcome"]["wording"]
        res["g1_descriptive"] = g1_descriptive(pd.read_csv(TEST_RUN / "studies_D.csv", dtype=str), frozen_dir,
                                               split="test", n_boot=2000)
        res["test_access_id"] = access
        write_json(E6 / "test_results.json", res)
    else:
        raise SystemExit(f"{step}: run by its own guarded script (see TEST_PLAN)")
    return 0


def s1_codes(ids) -> np.ndarray:
    """S1 radiologist labels (protocol 4.1 rules: Airspace Opacity -> Lung Opacity, -1/blank -> 0, the
    contradictory rows excluded) on the test studies; NaN rows = not in the file."""
    rad = pd.read_csv(PATHS["test"]["s1"]).rename(columns={"Airspace Opacity": "Lung Opacity"})
    rad["study_id"] = rad["study_id"].astype(str)
    path_cols = [n for n in LABELS if n not in ("No Finding", "Support Devices") and n in rad.columns]
    contra = (rad.get("No Finding", 0) == 1) & (rad[path_cols] == 1).any(axis=1)
    rad = rad[~contra].set_index("study_id")
    out = np.full((len(ids), 14), np.nan)
    for i, s_ in enumerate(ids):
        if s_ in rad.index:
            out[i] = [float(rad.at[s_, n] == 1) if n in rad.columns else 0.0 for n in LABELS]
    return out


def _test_gpu(args) -> int:
    access = _require_test(args, args.step) if args.step != "T5" else None
    gen = [PY["xrb-llm"], "scripts/exp6_generate.py"]
    common = ["--run-dir", rel(GENC_RUN), "--checkpoint", CKPT, "--expect-checkpoint-sha256", CKPT_SHA, "--split", "test",
              "--out-dir", rel(TEST_RUN / "gen"), "--chunk", "500"]
    tta = TEST_RUN / "tta_cache"
    if args.step == "T5":
        # first process logs the access (TTA cache); the generation continues it
        if not FREEZE.exists() or not args.test_run or not (args.reason or "").strip():
            raise SystemExit("T5 needs the freeze, --test-run and --reason")
        rc = run_gpu_job({"id": "test_tta_cache", "argv": [PY["xrb-llm"], "scripts/exp6_tta_cache.py", "--studies",
                                                            rel(TEST_RUN / "studies_D.csv"), "--split", "test", "--test-run",
                                                            "--reason", args.reason, "--out", rel(tta)]})
        if rc:
            return rc
        access = json.loads((tta / "meta.json").read_text())["test_access_id"]
        argv = gen + ["generate", "--rows", rel(TEST_RUN / "rows_U6b.csv"), "--name", "gen_U6b", "--perturbed-cache", rel(tta),
                      "--test-run", "--reason", args.reason, "--continue-access", access] + common
        return run_gpu_job({"id": "test_gen_U6b", "argv": argv})
    # T2-T4: the scripts log their own access; _require_test above already logged one -> pass it on
    spec = {"T2": ["rescore", "--rows", rel(TEST_RUN / "rows_C0.csv"), "--texts", rel(TEST_RUN / "greedy_D.csv"),
                   "--name", "rescore_C0", "--batch-size", "12"],
            "T3": ["generate", "--sample", "--temperature", str(TEMPERATURE), "--top-p", str(TOP_P), "--sample-seed",
                   str(SEED), "--rows", rel(TEST_RUN / "rows_U5.csv"), "--name", "gen_U5"],
            "T4": ["generate", "--rows", rel(TEST_RUN / "rows_U6a.csv"), "--name", "gen_U6a"]}[args.step]
    argv = gen + spec + ["--test-run", "--reason", args.reason, "--continue-access", access] + common
    return run_gpu_job({"id": f"test_{args.step}", "argv": argv})


def _test_g1(args) -> int:
    """T8 (D11, descriptive): U4 rescoring of the Exp 2 G1 test outputs; ``scripts/exp6_g1_rescore.py`` logs the
    access itself (experiment6, analysis T8). The G1 signal metrics are read inside T9."""
    if not FREEZE.exists() or not args.test_run or not (args.reason or "").strip():
        raise SystemExit("T8 needs the freeze, --test-run and --reason")
    if not (TEST_RUN / "studies_D.csv").exists():
        raise SystemExit("T8 needs the T1 study list")
    out = TEST_RUN / "g1" / "g1_rescore.csv"
    return run_gpu_job({"id": "test_g1_rescore", "argv": [PY["xrb-llm"], "scripts/exp6_g1_rescore.py", "--run-dir",
                                                           rel(G1_RUN), "--checkpoint", "ckpt50", "--labels-dir",
                                                           rel(G1_TEST["labels_dir"]), "--texts", rel(G1_TEST["gen"]),
                                                           "--studies", rel(TEST_RUN / "studies_D.csv"), "--split", "test",
                                                           "--test-run", "--reason", args.reason, "--out", rel(out)]})


def _fmt_tau(t: Dict[str, object]) -> str:
    return f"{t['tau_b']:.3f} [{t['ci_low']:.3f}, {t['ci_high']:.3f}]"


def rexval_markdown(rx: Dict[str, object], decision: Dict[str, object]) -> str:
    """REXVAL_RESULTS.md (design 13.3): aggregates only."""
    ov = rx.get("overlap_with_locked_cohort", {})
    L = ["# Experiment 6: ReXVal metric validation (gate V)", "",
         f"One guarded access (D10), test_access_id `{rx.get('test_access_id')}`. Local scorers only (CheXbert, GREEN, "
         "RadGraph); nothing tuned on ReXVal. Aggregates only.", "",
         f"Pairs: {rx['n_pairs']:,} ({rx['n_studies']:,} studies x 4 candidates); 95% CIs: cluster bootstrap over studies, "
         f"B = {rx['rule']['n_boot']:,}.", "",
         "| Check | Kendall tau_b [95% CI] | Rule | Result |", "|---|---|---|---|",
         f"| V1: E1-count vs radiologist mean significant errors | {_fmt_tau(rx['V1'])} | >= {rx['rule']['tau_min']} and CI > 0 "
         f"| {'pass' if rx['V1']['pass'] else 'fail'} |",
         f"| V2: FA count vs false finding | {_fmt_tau(rx['V2']['fa_vs_false_finding'])} | reported | |",
         f"| V2: OM count vs omitted finding | {_fmt_tau(rx['V2']['om_vs_omitted_finding'])} | reported | |"]
    if rx.get("V4"):
        L.append(f"| V4: GREEN significant count | {_fmt_tau(rx['V4'])} | >= {rx['rule']['tau_min']} and CI > 0 "
                 f"| {'pass' if rx['V4']['pass'] else 'fail'} |")
    for k, v in (rx.get("anchors_negated") or {}).items():
        L.append(f"| anchor: {k} (negated) | {_fmt_tau(v)} | no rule | |")
    L += ["", f"V3: AUROC of E1-count for 'radiologist mean above the ReXVal median' = "
              f"{rx['V3']['auroc_e1count_above_median']:.3f} ({rx['V3']['n_above']:,} pairs above).", "",
          f"Descriptive: radiologist mean significant errors {rx['descriptive']['rad_sig_mean']:.2f} per pair; "
          f"E1-count mean {rx['descriptive']['e1_count_mean']:.2f}; share E1 >= 1 {rx['descriptive']['share_e1_ge1']:.3f}.", "",
          "Overlap with the locked cohort (aggregate counts of ReXVal studies): " +
          ", ".join(f"{k} {int(v):,}" for k, v in ov.items()) + ".", "",
          "## Decision (design 3.2 fallback, fixed in advance)", "",
          f"- Primary outcome: **{decision['name']}**", f"- Wording: {decision['wording']}",
          f"- GREEN scope: {decision['green_scope']}", f"- G6-V: {'pass' if decision['gate_G6V'] else 'fail'}", ""]
    return "\n".join(L)


def build_freeze(draft: Dict[str, object], rx: Dict[str, object], approval: Dict[str, object],
                 git_head: str) -> Dict[str, object]:
    """ANALYSIS_FREEZE.json from the draft + the ReXVal outcome (design 3.2) + the recorded user approval."""
    if not rx.get("test_access_id"):
        raise SystemExit("rexval_results.json has no logged access id")
    dec = rx["decision"]
    fz = json.loads(json.dumps(draft))
    fz["status"] = ("FROZEN. Primary outcome fixed by the ReXVal gate (design 3.2 fallback); user approval recorded "
                    "below. Test steps T1-T9 run once each through the xraybench guard.")
    fz["frozen_utc"] = utc()
    fz["git_head_at_freeze"] = git_head
    fz["approval"] = approval
    fz["primary_outcome"] = {"name": dec["primary_outcome"], "wording": dec["wording"], "gate_G6V": bool(dec["gate_G6V"]),
                             "green_scope": dec["green_scope"], "rule": "design 3.2 fallback, fixed in advance (D9)"}
    fz["rexval"] = {"test_access_id": rx["test_access_id"], "n_pairs": rx["n_pairs"], "n_studies": rx["n_studies"],
                    "V1": rx["V1"], "V2": rx["V2"], "V3": rx["V3"], "V4": rx.get("V4"),
                    "anchors_negated": rx.get("anchors_negated"), "overlap": rx.get("overlap_with_locked_cohort"),
                    "results_file": "experiments/experiment6/rexval_results.json"}
    full = "full test" in dec["green_scope"]
    for a in fz["planned_test_accesses"]:
        if a["id"] == "ReXVal":
            a["done"] = rx["test_access_id"]
        if a["id"] == "T7" and full:
            a["what"] = "GREEN on the full test split (2,986; D3 alternative, E-GREEN primary by design 3.2)"
    if full:
        fz["gpu_hours"]["test_planned"] = ("about 16 from val rates (T7 GREEN on full test about 8.6); projected Exp 6 "
                                           "total above the 30 h ceiling: the fallback is fixed in advance, overrun logged")
    fz["files_sha256"] = {k: (_sha(REPO / k) if (REPO / k).exists() else None)
                          for k in list(draft["files_sha256"]) + ["experiments/experiment6/rexval_results.json"]}
    fz["code_sha256"] = {k: _sha(REPO / k) for k in draft["code_sha256"]}
    return fz


def cmd_freeze(args) -> int:
    """Write ANALYSIS_FREEZE.json (+ REXVAL_RESULTS.md) once, after the ReXVal gate. CPU, no data access."""
    if FREEZE.exists():
        raise SystemExit("ANALYSIS_FREEZE.json exists: the freeze is written once")
    rx = json.loads(REXVAL_RESULTS.read_text())
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    approval = {"date": args.approved_on, "by": "user", "record": args.approval}
    fz = build_freeze(json.loads(FREEZE_DRAFT.read_text()), rx, approval, head)
    (E6 / "REXVAL_RESULTS.md").write_text(rexval_markdown(rx, fz["primary_outcome"]))
    write_json(FREEZE, fz)
    print(json.dumps({"primary_outcome": fz["primary_outcome"]["name"], "gate_G6V": fz["primary_outcome"]["gate_G6V"],
                      "green_scope": fz["primary_outcome"]["green_scope"]}))
    return 0


def cmd_preflight(args) -> int:
    """Val preflight of T9: the frozen evaluation on D-cal must reproduce val_results.json (no test access)."""
    tab = pd.read_csv(RUN / "signals_D.csv", dtype={"study_id": str, "subject_id": str})
    lab = dict(np.load(RUN / "label_level_D.npz"))
    cal = tab["dfit"].to_numpy() == 0
    frozen = json.loads((RUN / "frozen" / "risk_model.json").read_text())
    res = evaluate_frozen(tab[cal].reset_index(drop=True), {k: (v[cal] if v.ndim and len(v) == len(tab) else v)
                                                             for k, v in lab.items()}, frozen, n_boot=args.n_boot)
    val = json.loads((E6 / "val_results.json").read_text())
    checks = {}
    for k in ("R", "B_best", "H0"):
        for m in ("auroc", "aurc", "ece", "slope", "risk_at_80"):
            a, b = res["metrics"][k][m], val["dcal_metrics"][k][m]
            checks[f"{k}.{m}"] = bool(abs(a - b) <= 1e-6)    # val_results.json stores 6 decimals (write_json)
    ok = all(checks.values())
    write_json(RUN / "preflight_T9.json", {"ok": ok, "checks": checks, "bands": res["bands"], "gate_dcal": res["gate"],
                                           "false_reassurance_auto_band": res["false_reassurance_auto_band"]})
    print(json.dumps({"preflight_T9_ok": ok, "n_checks": len(checks)}))
    return 0 if ok else 1


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    q = sub.add_parser("queue")
    q.add_argument("--only", nargs="*", default=None)
    q.add_argument("--limit", type=int, default=None, help="smoke rows per GPU job")
    st = sub.add_parser("status")
    st.add_argument("--limit", type=int, default=None)
    sub.add_parser("assemble")
    t = sub.add_parser("test", help="guarded test step (refused before ANALYSIS_FREEZE.json)")
    t.add_argument("step", choices=[x for x, _, _ in TEST_PLAN])
    t.add_argument("--test-run", action="store_true")
    t.add_argument("--reason", default=None)
    fr = sub.add_parser("freeze", help="write ANALYSIS_FREEZE.json once, after the ReXVal gate")
    fr.add_argument("--approved-on", required=True)
    fr.add_argument("--approval", required=True, help="the user approval record (who, what, scope)")
    pf = sub.add_parser("preflight")
    pf.add_argument("--n-boot", type=int, default=200)
    a = sub.add_parser("analyze")
    a.add_argument("--n-boot", type=int, default=2000)
    a.add_argument("--n-opt", type=int, default=200)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return {"build": cmd_build, "queue": cmd_queue, "status": cmd_status, "assemble": cmd_assemble,
            "analyze": cmd_analyze, "test": cmd_test, "preflight": cmd_preflight,
            "freeze": cmd_freeze}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
