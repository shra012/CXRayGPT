#!/usr/bin/env python3
"""Experiment 7 GPU/CPU worker: the Experiment 3 / arm-E engines, unchanged, with two new image kinds.

The Exp 3 workers rebuild every perturbed image through ``exp3_worker.perturbed_image``. This wrapper
loads those modules (read-only; their files are not edited) and extends that one function with:

* ``kind=corrupt``: the study's stored MIMIC image (each consumer's own decoder: PIL for the P6 /
  RAD-DINO paths, OpenCV for C1 / C2) -> ``xraybench.exp7_corruptions.corrupt`` with the row's
  ``{"family", "param", "level"}`` (robustness, DESIGN.md section 5);
* ``kind=file``: an image file named in ``params_json["path"]`` (external stored JPEG, or a MIMIC stored
  image for the external-pipeline preflight on val).

and ``realise_all`` passes both kinds through unchanged. Guard: every test access the wrapped engines
make goes through ``xraybench.evaluate.guard_split_access`` re-labelled ``experiment=experiment7`` with
model id prefix ``exp7:``; external rows (``--external <dataset>``) are first checked by
``xraybench.exp7_external.guard_external_access`` (frozen manifest, or a <= 20-image format check), and
their pseudo-manifest rows (study ids from the external manifest, split label ``val`` inside the engines)
are added to the frames the engines read.

Subcommands
-----------
``exp3 <exp3_worker args>``           cache-perturbed (EVA/Q-Former), classify C4-lab / C1
``armE <exp3_arm_e_worker args>``     cache-raddino, classify C2 / K-RAD, ensemble K-ENS3
``gen-genc <exp3_arm_e_generate args>``   G-ENC generation from a condition manifest
``gen-g1 <generate_reports args>``    G1 / L* generation from a condition manifest
``conditions``                        G-ENC / G1 / L* condition manifests from end-to-end labels (CPU)
``realised-files``                    a kind=file realised CSV for an external manifest or MIMIC val ids (CPU)
``llava``                             LLaVA-Rad findings on kind=file rows (batch 1, its own preprocessing)

Nothing prints report text or row-level data.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

EXPERIMENT = "experiment7"
PREFIX = "exp7:"
_EXT = {"dataset": None, "manifest": None, "frame": None}


def load_script(name: str, key: str = None):
    key = key or f"_exp3E_{name}"           # the arm-E scripts' own module keys (shared, patched once)
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ patches
def _ext_frame() -> pd.DataFrame:
    if _EXT["frame"] is None:
        m = pd.read_csv(_EXT["manifest"], dtype={"study_id": str})
        _EXT["frame"] = pd.DataFrame({"study_id": m["study_id"], "subject_id": m["study_id"], "split": "val",
                                      "relative_image_path": [str(REPO / p) for p in m["image_path"]],
                                      "ledger_width_stored": m["width_stored"], "ledger_height_stored": m["height_stored"]})
    return _EXT["frame"]


def install_patches():
    from xraybench import evaluate as ev
    from xraybench import exp7_corruptions as C
    from xraybench import perturbations as pt
    import xraybench.data as xd

    W3 = load_script("exp3_worker")
    if getattr(W3, "_exp7_patched", False):
        return W3
    orig_pi, orig_ra, orig_mp = W3.perturbed_image, W3.realise_all, W3._manifest_paths

    def perturbed_image(row, image_root, paths, decode=None):
        kind = row["kind"]
        if kind in ("corrupt", "file"):
            p = json.loads(row["params_json"])
            loader = decode or pt.load_stored_gray
            if kind == "file":
                return loader(REPO / p["path"])
            img = loader(Path(image_root) / paths.loc[row["study_id"], "relative_image_path"])
            return C.corrupt(img, p["family"], float(p["param"]), study_id=row["study_id"], level=p["level"])
        return orig_pi(row, image_root, paths, decode=decode)

    def realise_all(pert, paths, image_root):
        mine = pert["kind"].isin(["corrupt", "file"])
        out = orig_ra(pert[~mine], paths, image_root) if (~mine).any() else pd.DataFrame()
        keep = pert.loc[mine, ["key", "kind", "study_id", "subject_id", "params_json"]].assign(ok=1)
        return pd.concat([out, keep], ignore_index=True)

    def manifest_paths(manifest, split, expected_sha):
        df = orig_mp(manifest, split, expected_sha)
        if _EXT["dataset"]:
            e = _ext_frame().set_index("study_id")
            if set(e.index) & set(df.index):
                raise SystemExit("external ids collide with MIMIC study ids")
            df = pd.concat([df, e[[c for c in df.columns if c in e.columns]]])
        return df

    W3.perturbed_image, W3.realise_all, W3._manifest_paths = perturbed_image, realise_all, manifest_paths
    W3._exp7_patched = True

    orig_lm = xd.load_manifest

    def load_manifest(*a, **k):
        frame, sha = orig_lm(*a, **k)
        if _EXT["dataset"]:
            e = _ext_frame()
            add = pd.DataFrame({c: e[c] if c in e.columns else np.nan for c in frame.columns})
            add["study_id"] = add["study_id"].astype(frame["study_id"].dtype)
            frame = pd.concat([frame, add], ignore_index=True)
        return frame, sha

    xd.load_manifest = load_manifest
    orig_guard = ev.guard_split_access

    def guard_split_access(split, test_run=False, reason=None, **kw):
        kw["experiment"] = EXPERIMENT
        kw["model_id"] = PREFIX + str(kw.get("model_id", "")).replace("armE:", "")
        return orig_guard(split, test_run, reason, **kw)

    ev.guard_split_access = guard_split_access
    return W3


def _external_guard(args, analysis: str, model_id: str, n_items: int):
    if not args.external:
        return
    from xraybench import exp7_external as X

    _EXT["dataset"], _EXT["manifest"] = args.external, args.external_manifest
    X.guard_external_access(args.external, manifest_path=args.external_manifest, analysis=analysis,
                            model_id=model_id, reason=args.external_reason, kind=args.external_kind, n_items=n_items,
                            **({"log_path": Path(os.environ["XRB_EXT_ACCESS_LOG"])} if os.environ.get("XRB_EXT_ACCESS_LOG")
                               else {}))    # A-2b-SEEDS runs log to their own file (Exp 7 G-ACCESS stays verifiable)


def _passthrough(args, rest: List[str], name: str, analysis: str):
    # engines with subcommands take --test-run / --reason after the subcommand: move them to the end
    if "--test-run" in rest:
        i = rest.index("--reason") if "--reason" in rest else None
        tail = ["--test-run"] + (["--reason", rest[i + 1]] if i is not None else [])
        rest = [a for j, a in enumerate(rest) if a != "--test-run" and (i is None or j not in (i, i + 1))] + tail
    if args.external and args.external_kind == "format_check" and "--test-run" in rest:
        raise SystemExit("format checks are val-only")
    n = 0
    if args.external:
        for flag in ("--realised", "--conditions", "--perturbations"):
            if flag in rest:
                n = len(pd.read_csv(rest[rest.index(flag) + 1]))
    _external_guard(args, args.external_analysis or analysis, name, n)
    install_patches()
    if args.cmd == "exp3":
        return load_script("exp3_worker").main(rest)
    if args.cmd == "armE":
        return load_script("exp3_arm_e_worker").main(rest)
    if args.cmd == "gen-genc":
        mod = load_script("exp3_arm_e_generate", "_exp7_exp3_arm_e_generate")
        import xraybench.data as xd

        mod.load_manifest = xd.load_manifest        # imported by name at module load
        return mod.main(rest)
    if args.cmd == "gen-g1":
        mod = load_script("generate_reports", "_exp7_generate_reports")
        import xraybench.data as xd

        mod.load_manifest = xd.load_manifest
        return mod.main(rest)
    raise SystemExit(args.cmd)


# ------------------------------------------------------------------ CPU: realised files, conditions
def cmd_realised_files(args) -> int:
    if args.external_manifest_in:
        m = pd.read_csv(args.external_manifest_in, dtype={"study_id": str})
        m = m.iloc[: args.n] if args.n else m
        rows = [{"key": f"file|{args.dataset}|{s}", "kind": "file", "study_id": s, "subject_id": s, "ok": "1",
                 "params_json": json.dumps({"path": p})} for s, p in zip(m["study_id"], m["image_path"])]
    else:          # MIMIC val ids as files (external-pipeline preflight)
        ids = pd.read_csv(args.mimic_val_ids, dtype=str)
        man = pd.read_csv(REPO / "experiments/experiment1/locked_cohort/manifest.csv",
                          usecols=["study_id", "subject_id", "split", "relative_image_path"], dtype=str)
        man = man[man["split"] == "val"].set_index("study_id")
        sel = ids["study_id"].tolist()[: args.n]
        rows = [{"key": f"file|mimic_val|{s}", "kind": "file", "study_id": s, "subject_id": man.loc[s, "subject_id"],
                 "ok": "1", "params_json": json.dumps({"path": str(Path("data/mimic-cxr-jpg/2.1.0") /
                                                               man.loc[s, "relative_image_path"])})} for s in sel]
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    out[["study_id"]].iloc[:0].to_csv(args.out.with_name("no_orig_studies.csv"), index=False)
    print(json.dumps({"rows": len(out)}))
    return 0


def cmd_conditions(args) -> int:
    """One condition row per realised key (image source pert:<key>, labels = end-to-end labels on that
    image), plus ``C0`` rows on the original image (end-to-end labels of the ``orig|`` rows)."""
    from xraybench.exp3_design import labels_from_pred_frame

    real = pd.read_csv(args.realised, dtype=str, keep_default_na=False)
    lab = labels_from_pred_frame(pd.read_csv(args.labels, dtype={"key": str, "study_id": str}), key_col="key")
    rows = []
    if args.with_c0:
        for sid in sorted(set(real["study_id"])):
            sub = real.loc[real["study_id"] == sid, "subject_id"].iloc[0]
            rows.append({"row_key": f"C0|{sid}", "condition": "C0", "study_id": sid, "subject_id": sub,
                         "labels_json": json.dumps(lab[f"orig|{sid}"]), "image_source": f"orig:{sid}"})
    for r in real.itertuples(index=False):
        p = json.loads(r.params_json)
        cond = f"{p['family']}|{p.get('val_level', p.get('level'))}" if r.kind == "corrupt" else r.kind
        rows.append({"row_key": r.key, "condition": cond, "study_id": r.study_id, "subject_id": r.subject_id,
                     "labels_json": json.dumps(lab[r.key]), "image_source": f"pert:{r.key}"})
    df = pd.DataFrame(rows)
    df.insert(4, "split", args.split)
    df.insert(5, "model", args.model)
    df.insert(6, "seed", str(args.seed))
    df.insert(7, "template", "label_injected")
    if args.model == "G-ENC":
        df["arm"], df["arm_model"] = "E", "G-ENC"
    if args.model == "G3":       # L*: labels only, no image path (G3's own template)
        df["image_source"] = "none"
        df["template"] = "label_only"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(json.dumps({"rows": len(df), "conditions": int(df["condition"].nunique())}))
    return 0


# ------------------------------------------------------------------ LLaVA-Rad
def cmd_llava(args) -> int:
    """LLaVA-Rad on kind=file rows (external / val preflight) or kind=corrupt rows (robustness R-ext:
    the corrupted image is written once as a lossless PNG under data/cache/exp7/llava_png and passed by
    path, so LLaVA-Rad keeps its own preprocessing). Test rows need --split test --test-run --reason."""
    import time

    import torch

    real = pd.read_csv(args.realised, dtype=str, keep_default_na=False)
    kinds = set(real["kind"])
    if not kinds <= {"file", "corrupt"} or len(kinds) != 1:
        raise SystemExit("llava: rows must be all kind=file or all kind=corrupt")
    if args.split != "test" and (args.test_run or args.reason):
        raise SystemExit("--test-run / --reason are for --split test only")
    if args.split == "test" and (not args.test_run or not (args.reason or "").strip()):
        raise SystemExit("--split test needs --test-run and --reason")
    if args.split == "test" and (kinds != {"corrupt"} or args.external):
        raise SystemExit("test LLaVA-Rad rows must be MIMIC kind=corrupt")
    paths = None
    if kinds == {"corrupt"}:
        man = pd.read_csv(REPO / "experiments/experiment1/locked_cohort/manifest.csv",
                          usecols=["study_id", "split", "relative_image_path"], dtype=str).set_index("study_id")
        bad = set(real["study_id"]) - set(man.index[man["split"] == args.split])
        if bad:
            raise SystemExit(f"{len(bad)} corrupt rows are not in split {args.split}")
    _external_guard(args, "generation", "LLaVA-Rad", len(real))
    if args.split == "test":
        from xraybench.evaluate import guard_split_access

        guard_split_access("test", args.test_run, args.reason, experiment=EXPERIMENT, analysis="generation",
                           model_id=PREFIX + "LLaVA-Rad", seeds=(0,))
    if kinds == {"corrupt"}:
        import cv2

        from xraybench import exp7_corruptions as C
        from xraybench import perturbations as pt

        png = REPO / "data/cache/exp7/llava_png" / args.split
        png.mkdir(parents=True, exist_ok=True)
        root = REPO / "data/mimic-cxr-jpg/2.1.0"
        paths = []
        for r in real.itertuples(index=False):
            q = png / (r.key.replace("|", "_") + ".png")
            if not q.exists():
                p = json.loads(r.params_json)
                img = pt.load_stored_gray(root / man.loc[r.study_id, "relative_image_path"])
                cv2.imwrite(str(q), C.corrupt(img, p["family"], float(p["param"]), study_id=r.study_id,
                                              level=p["level"]))
            paths.append(q)
    else:
        paths = [REPO / json.loads(p)["path"] for p in real["params_json"]]
    from xraybench.external_models import LlavaRadAdapter

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    ad = LlavaRadAdapter()
    t1 = time.time()
    res = []
    for q in paths:
        res += ad.generate([q])
    gen_s = time.time() - t1
    cond = [f"{json.loads(p)['family']}|{json.loads(p)['level']}" if k == "corrupt" else k
            for k, p in zip(real["kind"], real["params_json"])]
    df = pd.DataFrame({"study_id": real["study_id"], "model_id": "LLaVA-Rad", "seed": 0, "row_key": real["key"],
                       "condition": cond, "generated_report": [r["text"] for r in res],
                       "n_new_tokens": [r["n_new_tokens"] for r in res], "stop_reason": [r["stop_reason"] for r in res]})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    rec = {"rows": len(df), "empty_output_rate": float((df["generated_report"].str.strip() == "").mean()),
           "mean_new_tokens": float(df["n_new_tokens"].mean()), "load_seconds": round(t1 - t0, 1),
           "seconds_per_study": gen_s / max(len(df), 1), "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
           "split": args.split, "settings": ad.record()}
    Path(str(args.out) + ".json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: rec[k] for k in ("rows", "empty_output_rate", "seconds_per_study", "peak_vram_mib")}))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("exp3", "armE", "gen-genc", "gen-g1", "conditions", "realised-files", "llava"))
    p.add_argument("--external", choices=("iu", "chexpert_valid", "vindr_test"), default=None)
    p.add_argument("--external-manifest", type=Path, default=None)
    p.add_argument("--external-kind", choices=("access", "format_check"), default="format_check")
    p.add_argument("--external-reason", default=None)
    p.add_argument("--external-analysis", default=None)
    if argv and argv[0] in ("exp3", "armE", "gen-genc", "gen-g1"):
        cmd = argv[0]
        ours, rest = [], []
        it = iter(argv[1:])
        for a in it:
            if a in ("--external", "--external-manifest", "--external-kind", "--external-reason", "--external-analysis"):
                ours += [a, next(it)]
            else:
                rest.append(a)
        args = p.parse_args([cmd, *ours])
        return _passthrough(args, rest, {"exp3": "exp3_worker", "armE": "arm-E worker", "gen-genc": "G-ENC",
                                         "gen-g1": "G1"}[cmd], "pipeline")
    p.add_argument("--realised", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--model", choices=("G-ENC", "G1", "G3"))
    p.add_argument("--seed", type=int, default=20261015)
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--test-run", action="store_true")
    p.add_argument("--reason", default=None)
    p.add_argument("--with-c0", action="store_true")
    p.add_argument("--dataset", default=None)
    p.add_argument("--external-manifest-in", type=Path, default=None)
    p.add_argument("--mimic-val-ids", type=Path, default=None)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    return {"conditions": cmd_conditions, "realised-files": cmd_realised_files, "llava": cmd_llava}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
