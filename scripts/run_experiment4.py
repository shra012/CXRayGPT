#!/usr/bin/env python3
"""Experiment 4 (anatomical grounding on MS-CXR): manifests, job queue, analysis and freeze.

Design: ``experiments/experiment4/DESIGN.md`` (decisions D1-D12 of 2026-11-18: all defaults).

Subcommands
-----------
``manifest``         MS-CXR manifest (pool dev / confirm by subject, test part) -> git-ignored CSVs under
                     ``experiments/experiment4/runs/manifest/``; aggregates + SHA-256 to
                     ``results/experiment4/manifest_summary.json``; creates the empty pool access ledger.
``valsyn-manifest``  ``--n`` val images with MS-CXR-shaped synthetic boxes (pipeline / rate check, design 7.1).
``plan --part P``    the job list of a part (the 18 planned accesses for dev / confirm).
``run --part P``     run the queue: one job at a time, idempotent (skip when outputs exist), no automatic
                     retry, stop at the first failure; every GPU job is launched through
                     ``scripts/gpu_lock.sh`` (shared machine-wide lock). Pool parts need ``--reason``;
                     confirm needs ``--confirm-run`` and the analysis freeze; test is refused here.
``analyze --part P`` CPU analysis (``scripts/exp4_analysis.py``).
``freeze``           ANALYSIS_FREEZE.json / .md and results/experiment4/mdd.json from the dev analysis.

Nothing prints report text, phrase text or row-level values.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from exp2_pipeline import Job  # noqa: E402  (queue job record reused)

from xraybench import exp4_design as d4  # noqa: E402

PY = {"xrb-llm": "/home/shravan/anaconda3/envs/xrb-llm/bin/python",
      "xrb-radgraph": "/home/shravan/venvs/xrb-radgraph/bin/python",
      "base": "/home/shravan/anaconda3/bin/python3"}
LOCK = "scripts/gpu_lock.sh"
WORKER = "scripts/exp4_worker.py"
LOGS = d4.E4 / "logs"


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO))


# ------------------------------------------------------------------ manifests
def cmd_manifest(args) -> int:
    import pandas as pd

    ms = pd.read_csv(d4.MSCXR_CSV)
    hold = pd.read_csv(d4.HOLDOUT_CSV, dtype=str)["subject_id"]
    man = pd.read_csv(d4.LOCKED_MANIFEST, usecols=["dicom_id", "split"], dtype=str)
    led = pd.read_csv(d4.LEDGER_CSV, usecols=["relative_image_path", "width_original", "height_original",
                                              "width_stored", "height_stored"])
    m = d4.build_manifest(ms, hold, man.loc[man["split"] == "test", "dicom_id"], led)
    d4.MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    files = {}
    for k, df in m.items():
        p = d4.MANIFEST_DIR / f"{k}.csv"
        df.to_csv(p, index=False)
        files[k] = d4.sha256_file(p)
    summ = d4.manifest_summary(m)
    summ.update({"files_sha256": files, "seed": d4.SEED, "dev_fraction": d4.DEV_FRACTION,
                 "rule": "pool subjects -> dev by seeded hash rank inside strata of the subject's rarest pool category "
                         "(fewest pool (image, category) pairs), largest-remainder quotas summing to round(0.2 x 755)",
                 "inputs_sha256": {"ms_cxr_csv": d4.sha256_file(d4.MSCXR_CSV), "holdout_csv": d4.sha256_file(d4.HOLDOUT_CSV),
                                   "download_ledger": d4.sha256_file(d4.LEDGER_CSV)},
                 "note": "row-level files are local (git-ignored); counts are aggregates"})
    d4.RESULTS.mkdir(parents=True, exist_ok=True)
    (d4.RESULTS / "manifest_summary.json").write_text(json.dumps(summ, indent=1))
    d4.ensure_pool_log()
    print(json.dumps(summ["counts"]))
    return 0


def cmd_valsyn_manifest(args) -> int:
    import pandas as pd

    from xraybench import perturbations as pt

    f = pd.read_csv(d4.LOCKED_MANIFEST, usecols=["subject_id", "study_id", "dicom_id", "split", "relative_image_path",
                                                 "ledger_width_stored", "ledger_height_stored", "view_position"],
                    dtype={"subject_id": str, "study_id": str, "dicom_id": str})
    f = f[(f["split"] == "val") & f["view_position"].isin(["AP", "PA"])]
    f = f.assign(rank=[d4.hash_rank(d4.SEED, "exp4_valsyn", s) for s in f["study_id"]])
    f = f.sort_values("rank").drop_duplicates("subject_id").head(args.n)
    imgs, ph, ca = [], [], []
    cats = list(d4.CATEGORIES)
    for r in f.itertuples(index=False):
        W, H = int(r.ledger_width_stored), int(r.ledger_height_stored)
        boxes, other = pt.mscxr_like_boxes((H, W), seed=d4.SEED, key=r.study_id)
        c1 = cats[int(d4.hash_rank(d4.SEED, "valsyn_cat", r.study_id) * len(cats))]
        units = [(c1, boxes)]
        if other:
            c2 = cats[(cats.index(c1) + 3) % len(cats)]
            units.append((c2, other))
        allb = [b for _, bs in units for b in bs]
        imgs.append({"dicom_id": r.dicom_id, "subject_id": r.subject_id, "study_id": r.study_id,
                     "path": r.relative_image_path, "image_width": W, "image_height": H, "orig_w": W, "orig_h": H,
                     "stored_w": W, "stored_h": H, "n_boxes": len(allb), "geometry_ok": 1, "part": "valsyn",
                     "all_boxes_json": json.dumps(allb)})
        for c, bs in units:
            base = {"dicom_id": r.dicom_id, "category": c, "boxes_json": json.dumps(bs), "part": "valsyn",
                    "subject_id": r.subject_id, "study_id": r.study_id}
            ph.append({**base, "phrase": f"there is {c.lower()}", "unit_id": d4.phrase_id(r.dicom_id, c, "valsyn")})
            ca.append({**base, "unit_id": d4.phrase_id(r.dicom_id, c, "valsyn_cat")})
    out = d4.RUNS / "valsyn" / "manifest"
    out.mkdir(parents=True, exist_ok=True)
    for k, rows in (("images", imgs), ("phrase_units", ph), ("category_units", ca)):
        pd.DataFrame(rows).to_csv(out / f"{k}.csv", index=False)
    print(json.dumps({"valsyn_images": len(imgs), "phrase_units": len(ph), "category_units": len(ca)}))
    return 0


# ------------------------------------------------------------------ jobs
def jobs_for(part: str, args) -> List[Job]:
    pd_ = d4.RUNS / part
    acc = []
    if part in d4.STAGES or part == "test":
        acc = ["--reason", args.reason or "<reason>"]
        if part == "confirm":
            acc.append("--confirm-run")
        if part == "test":
            acc.append("--test-run")
    rnd = ["--randomization"] if part in ("dev", "valsyn") else []
    W = [WORKER]
    jobs = [Job("realise", "cpu", "xrb-llm", W + ["realise", "--part", part] + acc, [pd_ / "regions.csv.json"],
                "OR / OI regions (access 1)")]
    for s in d4.SEEDS:
        jobs.append(Job(f"c4lab_s{s}", "gpu", "xrb-llm", W + ["qcls", "--part", part, "--model", "C4-lab", "--seed", str(s)]
                        + acc + rnd, [pd_ / "qcls" / f"record_C4-lab_seed{s}.json"], f"C4-lab seed {s}"))
    for s in d4.SEEDS:
        jobs.append(Job(f"cnn_s{s}", "gpu", "xrb-llm", W + ["cnn", "--part", part, "--seed", str(s)] + acc + rnd,
                        [pd_ / "cnn" / f"record_seed{s}.json"], f"C2 + C1 seed {s} (two accesses)"))
    for s in d4.SEEDS:
        jobs.append(Job(f"g1cls_s{s}", "gpu", "xrb-llm", W + ["qcls", "--part", part, "--model", "G1-cls", "--seed", str(s)]
                        + acc + rnd, [pd_ / "qcls" / f"record_G1-cls_seed{s}.json"], f"G1-cls seed {s}"))
    gb = ["--gen-batch", str(args.gen_batch)]
    jobs.append(Job("gfuse", "gpu", "xrb-llm", W + ["gen", "--part", part, "--model", "G-FUSE"] + gb + acc + rnd,
                    [pd_ / "gen" / f"record_G-FUSE_seed{d4.SEED}.json"], "G-FUSE"))
    for s in d4.SEEDS:
        jobs.append(Job(f"g1_s{s}", "gpu", "xrb-llm", W + ["gen", "--part", part, "--model", "G1", "--seed", str(s)]
                        + gb + acc + (rnd if s == d4.SEED else []),
                        [pd_ / "gen" / f"record_G1_seed{s}.json"], f"G1 seed {s}"))
    if part in ("test", "valsyn"):
        jobs.append(Job("genc", "gpu", "xrb-llm", W + ["gen", "--part", part, "--model", "G-ENC"] + gb + acc
                        + (rnd if part == "valsyn" else []),
                        [pd_ / "gen" / f"record_G-ENC_seed{d4.SEED}.json"], "G-ENC (test part only; RAD-DINO)"))
        jobs.append(Job("krad", "gpu", "xrb-llm", W + ["krad", "--part", part] + acc + (rnd if part == "valsyn" else []),
                        [pd_ / "krad" / "record_krad.json"], "RAD-DINO + K-RAD x 3, K-ENS3 (two accesses)"))
    jobs.append(Job("radgraph", "gpu", "xrb-radgraph", W + ["radgraph", "--part", part] + acc,
                    [pd_ / "scoring" / "radgraph_record.json"], "RadGraph of C0 (scoring access)"))
    if not args.no_green:
        jobs.append(Job("green", "gpu", "xrb-llm", W + ["green", "--part", part] + acc,
                        [pd_ / "scoring" / "green_record.json"], "GREEN of C0, G-FUSE (R3, A-E4-3; same access)"))
    return jobs


def cmd_plan(args) -> int:
    for j in jobs_for(args.part, args):
        print(f"{j.id:12s} {j.resource:3s} {'done' if j.done() else 'todo'}  {j.desc}")
    if args.part in d4.STAGES:
        print(f"planned pool accesses per stage: {len(d4.planned_pool_accesses(args.part))}")
    return 0


def cmd_run(args) -> int:
    if args.part == "test":
        if not (args.test_run and args.reason and (d4.E4 / "ANALYSIS_FREEZE.json").exists()
                and (d4.E4 / "FREEZE_ADDENDUM.json").exists()):
            raise SystemExit("the test part needs --test-run --reason, the analysis freeze and its addendum")
    if args.part in d4.STAGES and not args.reason:
        raise SystemExit("pool parts need --reason")
    if args.part == "confirm" and not (args.confirm_run and (d4.E4 / "ANALYSIS_FREEZE.json").exists()):
        raise SystemExit("confirm needs --confirm-run and the analysis freeze")
    LOGS.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    for j in jobs_for(args.part, args):
        if only and j.id not in only:
            continue
        if j.done():
            print(f"[skip] {j.id}", flush=True)
            continue
        cmd = [PY[j.env], *j.argv]
        if j.resource == "gpu":
            cmd = [LOCK, *cmd]
        env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                   CUDA_VISIBLE_DEVICES="0" if j.resource == "gpu" else "")
        if j.resource == "gpu" and j.env == "xrb-llm":
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        log = LOGS / f"{args.part}_{j.id}.log"
        print(f"[run ] {j.id}: {j.desc}", flush=True)
        if args.dry_run:
            print("       " + shlex.join(cmd))
            continue
        t0 = time.time()
        with open(log, "a") as fh:
            fh.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S')} {shlex.join(cmd)}\n")
            fh.flush()
            rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"[{'ok  ' if rc == 0 else 'FAIL'}] {j.id} rc={rc} {time.time() - t0:.0f}s (log {rel(log)})", flush=True)
        if rc != 0:
            return rc      # no automatic retry (design 12.3)
    return 0


def cmd_roundtrip(args) -> int:
    """Design 7.1 / 10: synthetic blob on 50 val images, every preprocessing inverse (aggregate JSON)."""
    import numpy as np
    import pandas as pd

    from xraybench import exp4_saliency as sal
    from xraybench import perturbations as pt
    from xraybench.data import letterbox_resize

    f = pd.read_csv(d4.LOCKED_MANIFEST, usecols=["study_id", "split", "relative_image_path", "view_position"],
                    dtype={"study_id": str})
    f = f[(f["split"] == "val") & f["view_position"].isin(["AP", "PA"])]
    f = f.assign(r=[d4.hash_rank(d4.SEED, "exp4_roundtrip", s) for s in f["study_id"]]).sort_values("r").head(args.n)
    errs = {"squash_16": [], "letterbox_7": [], "resize_crop_37": []}
    for i, r in enumerate(f.itertuples(index=False)):
        img = pt.load_stored_gray(d4.IMAGE_ROOT / r.relative_image_path)
        H, W = img.shape
        rng = np.random.default_rng([d4.SEED, i])
        cx, cy = rng.uniform(0.25, 0.75) * W, rng.uniform(0.25, 0.75) * H
        # geometry check: the blob is drawn on a black canvas of the real image's size (the real pixels would
        # shift the blob's apparent centre by their own intensity, which is not what is tested here)
        # soft (Gaussian) blob, sigma 3% of the short side: a hard disc wider than a 37-grid cell gives a
        # plateau of tied cells whose first index is off-centre (tie artefact, not a mapping error)
        yy, xx = np.mgrid[0:H, 0:W]
        sg = 0.03 * min(W, H)
        blob = np.rint(255 * np.exp(-((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) / (2 * sg * sg))).astype(np.uint8)
        img = np.zeros_like(blob)
        diff = lambda a, b: np.abs(a.astype(np.float32) - b.astype(np.float32))  # noqa: E731
        x = diff(pt.p6_tensor(blob).numpy()[0], pt.p6_tensor(img).numpy()[0])
        errs["squash_16"].append(sal.round_trip_error_cells(sal.pool_to_grid(x, 16), "squash", (W, H), (cx, cy), 16))
        x = diff(letterbox_resize(blob, 224), letterbox_resize(img, 224))
        errs["letterbox_7"].append(sal.round_trip_error_cells(sal.pool_to_grid(x, 7), "letterbox", (W, H), (cx, cy), 7))
        s = 518 / min(W, H)
        import cv2

        def rc(a):
            b = cv2.resize(a, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_CUBIC)
            y0, x0 = (b.shape[0] - 518) // 2, (b.shape[1] - 518) // 2
            return b[y0:y0 + 518, x0:x0 + 518]
        x = diff(rc(blob), rc(img))
        errs["resize_crop_37"].append(sal.round_trip_error_cells(sal.pool_to_grid(x, 37), "resize_crop", (W, H), (cx, cy), 37))
    out = {"n_images": len(f), "criterion": "peak within 1 grid cell", "split": "val",
           **{k: {"max_cells": float(max(v)), "median_cells": float(np.median(v)), "pass": bool(max(v) <= 1.0)}
              for k, v in errs.items()}}
    d4.RESULTS.mkdir(parents=True, exist_ok=True)
    (d4.RESULTS / "roundtrip_check_val.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return 0 if all(v["pass"] for k, v in out.items() if isinstance(v, dict)) else 1


def cmd_analyze(args) -> int:
    import exp4_analysis

    return exp4_analysis.main(["--part", args.part])


def _weights() -> Dict[str, dict]:
    E2 = REPO / "experiments" / "experiment2"
    fz = json.loads((E2 / "ANALYSIS_FREEZE.json").read_text())
    out: Dict[str, dict] = {}

    def add(name, path):
        path = Path(path)
        path = path if path.is_absolute() else REPO / path
        out[name] = {"path": rel(path), "sha256": d4.sha256_file(path)}

    for s in d4.SEEDS:
        g = fz["selected_checkpoints"]["generators"]["G1"][str(s)]
        add(f"G1_s{s}", g["checkpoint_path"])
        c = fz["selected_checkpoints"]["classifiers"]["G1-cls"][str(s)]
        add(f"G1-cls_s{s}", c["checkpoint_path"])
        add(f"C4-lab_s{s}", E2 / "runs" / f"c4lab_seed{s}_full" / "best.pt")
        add(f"C4-lab_s{s}_params", E2 / "runs" / f"c4lab_seed{s}_full" / "params.json")
        add(f"C2_s{s}", E2 / "runs" / f"c2_convnext_tiny_224_seed{s}" / "best.pt")
        add(f"C1_s{s}", E2 / "runs" / f"c1_densenet121_224_seed{s}" / "best.pt")
    add("C2_s20261015_params (C2-lab)", E2 / "runs" / "c2_convnext_tiny_224_seed20261015" / "params_val.json")
    add("G-FUSE", REPO / "experiments/experiment2b/runs/step2/G-FUSE_seed20261015/ckpt100.pt")
    add("C2-comp", REPO / "experiments/experiment2b/runs/step2/c2comp_seed20261015/final.pt")
    return out


def cmd_freeze(args) -> int:
    from xraybench.evaluate import git_state, utc_now

    summ = json.loads((d4.RUNS / "dev" / "analysis" / "summary.json").read_text())
    design = d4.E4 / "DESIGN.md"
    if not design.exists():
        raise SystemExit("DESIGN.md (promoted draft) must exist before the freeze")
    g = git_state()
    # other agents' uncommitted files can make the tree dirty; the Exp 4 code is pinned by code_sha256 below
    mine = subprocess.run(["git", "status", "--porcelain", "--", "xraybench/exp4_design.py", "xraybench/exp4_saliency.py",
                           "xraybench/exp4_metrics.py", "scripts/exp4_worker.py", "scripts/exp4_analysis.py",
                           "scripts/run_experiment4.py"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    if mine:
        raise SystemExit("commit the Experiment 4 code first")
    mdd = {"experiment": "experiment4", "source": "pool-dev (runs/dev/analysis/summary.json)", **summ["mdd"],
           "a_priori_design_9_5": {"dPG pool-confirm": 0.067, "dPG test part": 0.15, "per category": 0.14}}
    d4.RESULTS.mkdir(parents=True, exist_ok=True)
    (d4.RESULTS / "mdd.json").write_text(json.dumps(mdd, indent=1))
    ms = json.loads((d4.RESULTS / "manifest_summary.json").read_text())
    files = {k: d4.sha256_file(d4.E4 / f) for k, f in (("DESIGN.md", "DESIGN.md"), ("AMENDMENTS.md", "AMENDMENTS.md"),
                                                        ("DEVIATIONS.md", "DEVIATIONS.md"),
                                                        ("POOL_DEV_FINDINGS.md", "POOL_DEV_FINDINGS.md"))}
    code = {f: d4.sha256_file(REPO / f) for f in ("xraybench/exp4_design.py", "xraybench/exp4_saliency.py",
                                                   "xraybench/exp4_metrics.py", "scripts/exp4_worker.py",
                                                   "scripts/exp4_analysis.py", "scripts/run_experiment4.py",
                                                   "xraybench/perturbations.py")}
    fz = {"gate": "G-FREEZE-4", "experiment": "experiment4", "created_utc": utc_now(), "code": g, "code_sha256": code,
          "documents_sha256": files, "manifest": {"files_sha256": ms["files_sha256"], "counts": ms["counts"],
                                                  "parts": {p: {k: v for k, v in e.items() if k != "category_units_by_category"}
                                                            for p, e in ms["parts"].items()}},
          "dev_settings": {"thresholds": {k: v["t"] for k, v in summ["thresholds"].items()},
                           "threshold_grid": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                           "prior_maps": {"path": "experiments/experiment4/runs/dev/analysis/prior_maps.npz",
                                          "sha256": summ["prior_maps_sha256"], "n_units": summ["prior_n_units"],
                                          "grid": 64}},
          "weights": _weights(),
          "primary_endpoint": {"name": "dPG G-FUSE (T-phrase, gradient x activation) - category prior",
                               "set": "pool-confirm phrase units (767; 604 subjects)", "H1": "dPG > 0",
                               "test": "patient-cluster bootstrap B = 2000, seed 20261015, one-sided direction, 95% CI",
                               "mdd": summ["mdd"]["contrasts"].get("dPG G-FUSE|T-phrase", {}).get("mdd")},
          "gate": {"L-a": "dPG > 0, CI excludes 0, point >= 0.05", "L-b": "Recall@0.25 above prior, CI excludes 0",
                   "L-c": "RE > 0, CI excludes 0", "L-d": "FF > 0, CI excludes 0", "L-e": "descriptive",
                   "seed_rule": "3-seed models: CI excludes 0 and all seed estimates share its sign"},
          "holm_families": {"primary": ["dPG G-FUSE"],
                            "L": ["dPG K-ENS2", "dPG C2", "dPG C1", "dPG G1", "dPG G1-cls", "dRecall@0.25 G-FUSE",
                                  "dRecall@0.25 K-ENS2"],
                            "M": ["RE G-FUSE", "FF G-FUSE", "RE K-ENS2", "FF K-ENS2", "RE G1", "FF G1"],
                            "C": ["PG G-FUSE - G1", "PG G-FUSE - C2", "PG K-ENS2 - G1-cls"],
                            "T": ["dPG G-FUSE", "RE G-FUSE", "dPG K-ENS2", "RE K-ENS2", "dPG G-ENC", "RE G-ENC",
                                  "dPG K-ENS3", "RE K-ENS3"]},
          "planned_accesses": {"pool_confirm": d4.planned_pool_accesses("confirm"),
                               "pool_confirm_count": len(d4.planned_pool_accesses("confirm")),
                               "test_part_count": 21,
                               "test_part_note": "design 12.2: the 18 of 12.1 on the 164 test images + G-ENC (1) + "
                                                 "RAD-DINO cache and K-RAD for K-ENS3 (2); worker paths for G-ENC / "
                                                 "K-RAD to be added and tested on valsyn before that run"},
          "pool_dev_accesses_logged": d4.count_pool_accesses("dev"),
          "pool_confirm_accesses_logged": d4.count_pool_accesses("confirm"),
          "test_accesses_logged_experiment4": __import__("xraybench.evaluate", fromlist=["x"]).count_test_accesses(
              experiment="experiment4"),
          "mdd": "results/experiment4/mdd.json"}
    (d4.E4 / "ANALYSIS_FREEZE.json").write_text(json.dumps(fz, indent=1, default=float))
    print(json.dumps({"freeze": "experiments/experiment4/ANALYSIS_FREEZE.json", "commit": g["git_commit"],
                      "primary_mdd": fz["primary_endpoint"]["mdd"]}, default=float))
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest")
    v = sub.add_parser("valsyn-manifest")
    v.add_argument("--n", type=int, default=30)
    for name in ("plan", "run"):
        q = sub.add_parser(name)
        q.add_argument("--part", required=True, choices=("valsyn", "dev", "confirm", "test"))
        q.add_argument("--reason", default=None)
        q.add_argument("--confirm-run", action="store_true")
        q.add_argument("--test-run", action="store_true")
        q.add_argument("--gen-batch", type=int, default=20)
        q.add_argument("--no-green", action="store_true")
        q.add_argument("--only", default=None, help="comma-separated job ids")
        q.add_argument("--dry-run", action="store_true")
    sub.add_parser("freeze")
    rt = sub.add_parser("roundtrip")
    rt.add_argument("--n", type=int, default=50)
    a = sub.add_parser("analyze")
    a.add_argument("--part", required=True, choices=("valsyn", "dev"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return {"manifest": cmd_manifest, "valsyn-manifest": cmd_valsyn_manifest, "plan": cmd_plan, "run": cmd_run,
            "analyze": cmd_analyze, "freeze": cmd_freeze, "roundtrip": cmd_roundtrip}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
