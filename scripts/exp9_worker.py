#!/usr/bin/env python3
"""Experiment 9 worker: report generation for one model / one condition manifest, and CheXbert labelling.

Called by ``scripts/run_experiment9.py`` (GPU jobs only through ``scripts/gpu_lock.sh``). Prints aggregates
only, never report text or row-level values; row-level outputs go to git-ignored run directories.

``generate`` (env of the model: ``xrb-vlm`` CHX1 / MGEM / MAI2, ``xrb-vlm2`` UNRG, ``xrb-llm`` LRAD)
    One model (``xraybench.exp9_models``), one manifest (``xraybench.exp9_design``). For each row the stored
    frontal JPEG of ``image_study_id`` is decoded as the Exp 3 P6 path does (PIL, mode L); a ``pert`` row
    rebuilds the identical Exp 3 realised edit (``perturbations.apply_spec`` with the realised parameters)
    on that array; the ``uint8`` image is passed as a PIL image to the model's own processor. Greedy decoding.
    Resumable at row level: rows are appended per batch and rows whose ``row_key`` is already in the CSV are
    skipped. When every manifest row is present the CSV is rewritten in manifest order and the JSON run
    record (``<name>.json``, ``finished_utc``) is written: model revision, prompt-template SHA-256s,
    decoding, timings, peak VRAM, empty-output and truncation rates.

``label`` (env ``xraygpt``)
    CheXbert codes of one or more generation CSVs through the existing scorer
    (``xraybench.evaluate`` ``chexbert-label``, as Exp 3 / 7), with ``row_key`` / ``condition`` added and a
    JSON record. On test, one guard row per invocation.

Test split: refused unless ``--test-run`` and ``--reason 'Exp9 planned access <n>/16 ...'`` are given and
``experiments/experiment9/ANALYSIS_FREEZE.md`` is tracked by git; then ``guard_split_access`` logs the access
under ``experiment9``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DEFAULT_IMAGE_ROOT = REPO / "data" / "mimic-cxr-jpg" / "2.1.0"
GEN_COLUMNS = ["row_key", "study_id", "split", "model_id", "seed", "condition", "generated_report", "n_new_tokens",
               "stop_reason", "empty", "seconds"]


def utc() -> str:
    import datetime as _dt

    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    import subprocess

    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def guard(args, analysis: str, model_id: str, inputs_sha: str = "") -> Optional[str]:
    """Experiment 9 test guard: refusal rules of exp9_design, then the shared access log."""
    if args.split != "test":
        if getattr(args, "test_run", False):
            raise SystemExit("--test-run is only for --split test")
        return None
    from xraybench import exp9_design as D
    from xraybench.evaluate import guard_split_access

    D.refuse_test(args.test_run, args.reason)
    return guard_split_access("test", args.test_run, args.reason, experiment=D.EXPERIMENT, analysis=analysis,
                              model_id=model_id, seeds=(D.SEED,), inputs_sha256=inputs_sha)


# ------------------------------------------------------------------ images
def manifest_paths(split: str):
    import pandas as pd

    from xraybench import LOCKED_MANIFEST
    from xraybench.data import verify_manifest

    verify_manifest(LOCKED_MANIFEST)
    cols = ["study_id", "split", "relative_image_path"]
    df = pd.read_csv(LOCKED_MANIFEST, usecols=cols, dtype={"study_id": str})
    return df[df["split"] == split].set_index("study_id")


def load_realised(paths: List[Path]):
    import pandas as pd

    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths]
    r = pd.concat(frames, ignore_index=True).drop_duplicates("key")
    return r.set_index("key")


def row_image(row, image_root: Path, paths, realised, cache: Dict[str, object]):
    """PIL mode-L image for one manifest row (orig / donor / Exp 3 realised perturbation)."""
    from PIL import Image

    from xraybench import perturbations as pt

    def stored(sid):
        if sid not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[sid] = pt.load_stored_gray(image_root / paths.loc[sid, "relative_image_path"])
        return cache[sid]

    src = row["image_source"]
    if src in ("orig", "donor"):
        arr = stored(str(row["image_study_id"]))
    elif src == "pert":
        key = str(row["pert_key"])
        rr = realised.loc[key]
        if str(rr["ok"]) not in ("1", "True", "true"):
            raise SystemExit("a manifest row references a perturbation that did not realise")
        spec = pt.ImageSpec(key, rr["kind"], rr["study_id"], json.loads(rr["params_json"]))
        base = stored(str(row["image_study_id"])) if rr["kind"] == "occlusion" else None
        if base is not None and any(r[2] > base.shape[1] or r[3] > base.shape[0] for r in spec.params["rects"]):
            raise SystemExit("realised occlusion rectangles fall outside the decoded image")
        arr = pt.apply_spec(spec, base)
    else:
        raise SystemExit(f"unknown image_source {src!r}")
    return Image.fromarray(arr, mode="L")


# ------------------------------------------------------------------ generate
def _done_keys(path: Path) -> set:
    if not path.exists() or not path.stat().st_size:
        return set()
    import pandas as pd

    return set(pd.read_csv(path, dtype=str, usecols=["row_key"], keep_default_na=False)["row_key"])


def _rates(gen) -> Dict[str, object]:
    import numpy as np

    n = len(gen)
    if not n:
        return {"rows": 0}
    words = gen["generated_report"].fillna("").astype(str).str.split().str.len()
    sec = gen["seconds"].astype(float)
    trunc = (gen["stop_reason"].astype(str) == "max_new_tokens")
    ntok = gen["n_new_tokens"].astype(float)
    per = {}
    for c, g in gen.groupby("condition"):
        per[c] = {"rows": int(len(g)), "empty_rate": float(g["empty"].astype(int).mean()),
                  "truncation_rate": float((g["stop_reason"].astype(str) == "max_new_tokens").mean())}
    return {"rows": int(n), "empty_rate": float(gen["empty"].astype(int).mean()), "truncation_rate": float(trunc.mean()),
            "mean_words": float(words.mean()), "mean_new_tokens": float(np.nanmean(ntok)) if ntok.notna().any() else None,
            "s_per_report": float(sec.mean()), "per_condition": per}


def cmd_generate(args) -> int:
    import pandas as pd

    from xraybench import exp9_design as D

    man = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
    man_sha = sha256_file(args.manifest)
    if args.manifest_sha256 and man_sha != args.manifest_sha256:
        raise SystemExit("manifest sha256 differs from the pinned value")
    if args.model not in D.MODELS or (man["model"] != args.model).any():
        raise SystemExit("manifest model column does not match --model")
    if (man["split"] != args.split).any():
        raise SystemExit("manifest split column does not match --split")
    access = guard(args, "generation", D.ACCESS_PREFIX + args.model, man_sha)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpath, rpath = out_dir / f"{args.name}.csv", out_dir / f"{args.name}.json"
    done = _done_keys(gpath)
    todo = man[~man["row_key"].isin(done)].reset_index(drop=True)
    print(json.dumps({"model": args.model, "manifest_rows": len(man), "already_done": len(done), "todo": len(todo)}),
          flush=True)

    t_start = time.time()
    load_s, peak, settings, n_new = 0.0, {}, {}, 0
    if len(todo):
        import torch

        from xraybench import exp9_models as M

        name = D.ADAPTER[args.model]
        mnt = args.max_new_tokens or M.DEFAULT_MAX_NEW_TOKENS[name]
        bs = args.batch_size or D.BATCH[args.model]
        paths = manifest_paths(args.split)
        realised = load_realised([Path(p) for p in args.realised]) if args.realised else None
        if realised is None and (todo["image_source"] == "pert").any():
            raise SystemExit("pert rows need --realised")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        h = M.load_model(name, dtype=D.DTYPE[args.model], quant=D.QUANT[args.model])
        load_s = h.load_seconds
        settings = h.record()
        cache: Dict[str, object] = {}
        new_file = not gpath.exists() or not gpath.stat().st_size
        with open(gpath, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=GEN_COLUMNS)
            if new_file:
                w.writeheader()
            for b0 in range(0, len(todo), bs):
                chunk = todo.iloc[b0:b0 + bs]
                imgs = [row_image(r, args.image_root, paths, realised, cache) for _, r in chunk.iterrows()]
                inds = [r["indication"] or None for _, r in chunk.iterrows()]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.time()
                res = M.generate_batch(h, imgs, inds, max_new_tokens=mnt, return_meta=True)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt = (time.time() - t0) / len(chunk)
                for (_, r), o in zip(chunk.iterrows(), res):
                    text = str(o.get("text", "") or "")
                    stop = o.get("stop_reason")
                    if stop is None and o.get("n_new_tokens") is not None:
                        stop = "max_new_tokens" if int(o["n_new_tokens"]) >= mnt else "eos"
                    w.writerow({"row_key": r["row_key"], "study_id": r["study_id"], "split": args.split,
                                "model_id": args.model, "seed": D.SEED, "condition": r["condition"],
                                "generated_report": text, "n_new_tokens": o.get("n_new_tokens", ""),
                                "stop_reason": stop or "", "empty": int(not text.strip()), "seconds": round(dt, 4)})
                    n_new += 1
                fh.flush()
                if (b0 // bs) % 10 == 0:
                    print(json.dumps({"done": len(done) + n_new, "of": len(man)}), flush=True)
        if torch.cuda.is_available():
            peak = {"allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                    "reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20)}
        settings.update({"max_new_tokens": mnt, "batch_size": bs})
    gen = pd.read_csv(gpath, dtype={"row_key": str, "study_id": str}, keep_default_na=False)
    gen = gen.drop_duplicates("row_key", keep="first")
    complete = set(gen["row_key"]) >= set(man["row_key"])
    rec_prev = json.loads(rpath.read_text()) if rpath.exists() else {}
    rec = {"experiment": D.EXPERIMENT, "model": args.model, "split": args.split, "name": args.name,
           "manifest": str(args.manifest), "manifest_sha256": man_sha, "manifest_rows": int(len(man)),
           "conditions": man["condition"].value_counts().to_dict(),
           "indication_templates_sha256": D.TEMPLATES_SHA256,
           "test_access_id": access, "invocations": rec_prev.get("invocations", []) +
           [{"started_utc": utc(), "rows_generated": n_new, "load_seconds": round(load_s, 1),
             "wall_seconds": round(time.time() - t_start, 1), "peak_vram": peak, "commit": git_commit(),
             "settings": settings or None}]}
    last = next((i["settings"] for i in reversed(rec["invocations"]) if i.get("settings")), {}) or {}
    if last:
        rec.update({"hf_revision": last.get("revision"), "hf_repo": last.get("hf_repo"),
                    "prompt_template_sha256": hashlib.sha256(json.dumps(last.get("templates"), sort_keys=True)
                                                             .encode()).hexdigest(),
                    "decoding": {"greedy": True, "do_sample": False, "num_beams": 1,
                                 "max_new_tokens": last.get("max_new_tokens"), "batch_size": last.get("batch_size"),
                                 "dtype": last.get("dtype"), "quant": last.get("quant")}})
    rec["peak_vram"] = {k: max((i.get("peak_vram") or {}).get(k, 0) or 0 for i in rec["invocations"])
                        for k in ("allocated_mib", "reserved_mib")}
    rec["rates"] = _rates(gen[gen["row_key"].isin(set(man["row_key"]))])
    if complete:
        order = {k: i for i, k in enumerate(man["row_key"])}
        gen = gen[gen["row_key"].isin(order)].sort_values("row_key", key=lambda s: s.map(order))
        gen.to_csv(gpath, index=False)
        rec["generations_sha256"] = sha256_file(gpath)
        rec["finished_utc"] = utc()
    else:
        rec.pop("finished_utc", None)
    rpath.write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({"out": str(gpath.name), "complete": complete, **{k: rec["rates"].get(k) for k in
                      ("rows", "empty_rate", "truncation_rate", "s_per_report")}, "peak_vram": rec["peak_vram"]}))
    return 0 if complete else 1


# ------------------------------------------------------------------ label
def cmd_label(args) -> int:
    import pandas as pd

    from xraybench import CHEXBERT_COLUMNS
    from xraybench import exp9_design as D
    from xraybench import evaluate as EV

    gens = [Path(g) for g in args.generations]
    shas = {g.name: sha256_file(g) for g in gens}
    access = guard(args, "evaluate", D.ACCESS_PREFIX + (args.model or "chexbert"),
                   hashlib.sha256(json.dumps(shas, sort_keys=True).encode()).hexdigest())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    t0 = time.time()
    for g in gens:
        out = out_dir / g.name
        rc = EV.main(["chexbert-label", "--predictions", str(g), "--out", str(out), "--cache",
                      str(out_dir / "chexbert_cache.npz"), "--device", args.device])
        if rc != 0:
            raise SystemExit(f"chexbert-label failed on {g.name}")
        src = pd.read_csv(g, dtype={"row_key": str, "study_id": str}, usecols=["row_key", "study_id", "condition"],
                          keep_default_na=False)
        lab = pd.read_csv(out, dtype={"study_id": str})
        if len(lab) != len(src) or list(lab["study_id"]) != list(src["study_id"]):
            raise SystemExit(f"{g.name}: labels are not row-aligned with the generations")
        lab.insert(0, "condition", src["condition"].to_numpy())
        lab.insert(0, "row_key", src["row_key"].to_numpy())
        lab.to_csv(out, index=False)
        codes = lab[list(CHEXBERT_COLUMNS)].to_numpy(int)
        files[g.name] = {"rows": int(len(lab)), "labels_sha256": sha256_file(out), "generations_sha256": shas[g.name],
                         "parse_rate": float((codes != 0).any(axis=1).mean()) if len(lab) else None}
    rec = {"experiment": D.EXPERIMENT, "split": args.split, "model": args.model, "files": files,
           "test_access_id": access, "runtime_seconds": round(time.time() - t0, 1), "commit": git_commit(),
           "finished_utc": utc()}
    Path(args.record).parent.mkdir(parents=True, exist_ok=True)
    Path(args.record).write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: {"rows": v["rows"], "parse_rate": v["parse_rate"]} for k, v in files.items()}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model", required=True)
    g.add_argument("--manifest", required=True, type=Path)
    g.add_argument("--manifest-sha256", default=None)
    g.add_argument("--split", required=True, choices=("val", "test"))
    g.add_argument("--realised", action="append", default=[], help="Exp 3 realised perturbation CSV (repeatable)")
    g.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    g.add_argument("--out-dir", required=True)
    g.add_argument("--name", required=True)
    g.add_argument("--batch-size", type=int, default=None)
    g.add_argument("--max-new-tokens", type=int, default=None)
    g.add_argument("--test-run", action="store_true")
    g.add_argument("--reason", default=None)
    lb = sub.add_parser("label")
    lb.add_argument("--generations", nargs="+", required=True)
    lb.add_argument("--out-dir", required=True)
    lb.add_argument("--record", required=True)
    lb.add_argument("--split", required=True, choices=("val", "test"))
    lb.add_argument("--model", default=None)
    lb.add_argument("--device", default="cuda")
    lb.add_argument("--test-run", action="store_true")
    lb.add_argument("--reason", default=None)
    args = ap.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return {"generate": cmd_generate, "label": cmd_label}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
