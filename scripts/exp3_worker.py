#!/usr/bin/env python3
"""Experiment 3 worker jobs that need torch / the image stack (called by scripts/run_experiment3.py).

Subcommands (env in brackets; every output is local and git-ignored unless stated):

``pixel-stats`` [xrb-llm, CPU]
    Mean and SD of every pixel of the stored val images, decoded as the P6 path decodes them
    (PIL). One aggregate JSON (two numbers + counts); they parameterise B and N (DESIGN_DRAFT 3).
    Val only.
``cache-perturbed`` [xrb-llm, GPU]
    Realise the image perturbations of a perturbation manifest (``xraybench.perturbations``:
    blank, noise, MS-CXR / synthetic occlusion with the matched irrelevant region), run them
    through the exact P6 transform and the frozen EVA ViT-g / Q-Former, and write a Q-Former
    feature cache whose row keys are the perturbation keys (``xraybench.visual_features`` format,
    resumable). The realised geometry (irrelevant-region offset, fill value, intensities) goes to
    ``realised.csv`` next to the cache, so every classifier applies the identical edit. Test needs
    ``--test-run --reason`` (one logged access, experiment3).
``classify`` [xrb-llm, GPU or CPU]
    Classifier sensitivity: probabilities of C4-lab, G1-cls (cached heads on Q-Former features)
    or C1 (DenseNet-121 on its own letterboxed decode) for the original image and every
    perturbation of the listed studies. C4-lab also writes its binarised labels (own val
    calibration + F1-max thresholds) for the end-to-end conditions. Test: one logged access per
    (model, seed).
``radgraph-exp3`` [xrb-radgraph]
    RadGraph F1 (partial; SCORERS.md) per condition row in the RadGraph scope (C0r, S, PS, SW) and
    for the original (C0) outputs: against the recipient's ``report_target``, the donor's
    ``report_target`` and the study's C0 output. Scores only, no text.
``evaluate-fallback`` [base or xrb-llm, CPU]
    Amendment A-E3-1: exclusion rate per irrelevant-region fallback level and size class on val
    images with synthetic boxes only (aggregate JSON).
``render-check`` [xrb-llm, CPU]
    Local PNG overlays (relevant and irrelevant regions) of synthetic-box val images for the
    author's visual check (DESIGN_DRAFT 12). Val only; files stay under the git-ignored run dir.

No report text or row-level data is printed; stdout carries counts and timings only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from xraybench import LABELS, PROB_COLUMNS  # noqa: E402
from xraybench import perturbations as pt  # noqa: E402

DEFAULT_IMAGE_ROOT = REPO_ROOT / "data" / "mimic-cxr-jpg" / "2.1.0"
DEFAULT_MANIFEST = REPO_ROOT / "experiments" / "experiment1" / "locked_cohort" / "manifest.csv"
PERT_COLUMNS = ["key", "kind", "study_id", "subject_id", "params_json"]


def _guard(args, analysis: str, model_id: str, seeds=(), inputs: str = "") -> Optional[str]:
    if args.split != "test":
        if getattr(args, "test_run", False):
            raise SystemExit("--test-run is only for --split test")
        return None
    from xraybench.evaluate import guard_split_access

    return guard_split_access("test", args.test_run, args.reason, experiment="experiment3", analysis=analysis,
                              model_id=model_id, seeds=seeds, inputs_sha256=inputs)


def _manifest_paths(manifest: Path, split: str, expected_sha: Optional[str]) -> pd.DataFrame:
    from xraybench.data import verify_manifest

    verify_manifest(manifest, expected_sha)
    cols = ["study_id", "subject_id", "split", "relative_image_path", "ledger_width_stored", "ledger_height_stored"]
    df = pd.read_csv(manifest, usecols=cols, dtype={"study_id": str, "subject_id": str})
    df = df[df["split"] == split]
    return df.set_index("study_id")


def read_perturbations(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in PERT_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"perturbation manifest lacks {missing}")
    if df["key"].duplicated().any():
        raise SystemExit("duplicate perturbation keys")
    return df


# ------------------------------------------------------------------ pixel statistics
def _pixel_sums(paths: Sequence[str]):
    s = ss = n = 0.0
    for p in paths:
        a = pt.load_stored_gray(p).astype(np.float64)
        s += a.sum()
        ss += (a * a).sum()
        n += a.size
    return s, ss, n


def cmd_pixel_stats(args) -> int:
    if args.split != "val":
        raise SystemExit("pixel statistics are computed on val only (DESIGN_DRAFT 3)")
    rows = _manifest_paths(args.manifest, "val", args.manifest_sha256)
    paths = [str(args.image_root / r) for r in rows["relative_image_path"]]
    if args.limit:
        paths = paths[: args.limit]
    t0 = time.time()
    chunks = [paths[i:i + 256] for i in range(0, len(paths), 256)]
    import multiprocessing as mp

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        parts = list(ex.map(_pixel_sums, chunks))
    s, ss, n = (sum(p[i] for p in parts) for i in range(3))
    mean = s / n
    sd = float(np.sqrt(max(ss / n - mean * mean, 0.0)))
    from xraybench.evaluate import git_state, utc_now

    out = {"split": "val", "n_images": len(paths), "n_pixels": int(n), "mean": float(mean), "sd": sd,
           "decode": "PIL (P6 image path), stored 1024-px JPEG, all pixels pooled", "limit": args.limit,
           "code": git_state(), "finished_utc": utc_now(), "runtime_seconds": round(time.time() - t0, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_images", "mean", "sd", "runtime_seconds")}))
    return 0


# ------------------------------------------------------------------ realisation
def realise(row: pd.Series, image: Optional[np.ndarray], shape) -> Dict[str, object]:
    """Concrete parameters of one perturbation (OI matching happens here, on the P6 decode)."""
    p = json.loads(row["params_json"])
    kind = row["kind"]
    if kind == "blank":
        return {"ok": True, "params": {"value": float(p["value"]), "shape": list(p.get("shape") or [1024, 1024])}}
    if kind == "noise":
        return {"ok": True, "params": {"mean": float(p["mean"]), "sd": float(p["sd"]), "seed": int(p["seed"]),
                                       "shape": list(shape)}}
    if kind != "occlusion":
        raise SystemExit(f"unknown perturbation kind {kind!r}")
    rel = [tuple(int(v) for v in r) for r in p["relevant_rects"]]
    fill_value = float(image.mean())
    info: Dict[str, object] = {"relevant_mean": pt.region_mean(image, rel), "fill_value": fill_value}
    if p["region"] == "OR":
        rects = rel
    else:
        excl = [tuple(int(v) for v in r) for r in p["exclusion_rects"]]
        m = pt.match_irrelevant_chain(image, rel, excl, seed=int(p["seed"]), key=p["match_key"])   # A-E3-1
        info.update({"irrelevant_mean": m.irrelevant_mean, "abs_intensity_diff": m.abs_intensity_diff,
                     "n_valid": m.n_valid, "dx": m.dx, "dy": m.dy, "reason": m.reason, "level": m.level,
                     "area_ratio": m.area_ratio, "matched": int(m.matched)})
        if not m.ok:
            return {"ok": False, "params": {}, **info}
        rects = m.rects
    return {"ok": True, "params": {"rects": [list(r) for r in rects], "fill": p["fill"], "fill_value": fill_value},
            **info}


def realise_all(pert: pd.DataFrame, paths: pd.DataFrame, image_root: Path) -> pd.DataFrame:
    out = []
    cache: Dict[str, np.ndarray] = {}
    for _, row in pert.iterrows():
        sid = row["study_id"]
        image = None
        shape = None
        if row["kind"] == "occlusion":
            if sid not in cache:
                cache.clear()
                cache[sid] = pt.load_stored_gray(image_root / paths.loc[sid, "relative_image_path"])
            image = cache[sid]
            shape = image.shape
        elif row["kind"] == "noise":
            shape = (int(paths.loc[sid, "ledger_height_stored"]), int(paths.loc[sid, "ledger_width_stored"]))
        r = realise(row, image, shape)
        out.append({"key": row["key"], "kind": row["kind"], "study_id": sid, "subject_id": row["subject_id"],
                    "ok": int(r["ok"]), "params_json": json.dumps(r["params"]),
                    **{k: r.get(k) for k in ("relevant_mean", "irrelevant_mean", "abs_intensity_diff", "fill_value",
                                             "n_valid", "dx", "dy", "reason", "level", "area_ratio",
                                             "matched")}})
    return pd.DataFrame(out)


def perturbed_image(row: pd.Series, image_root: Path, paths: pd.DataFrame, decode=None) -> np.ndarray:
    spec = pt.ImageSpec(row["key"], row["kind"], row["study_id"], json.loads(row["params_json"]))
    stored = None
    if row["kind"] == "occlusion":
        # the rects were realised on the P6 (PIL) decode; another decoder of the same stored JPEG (C1: OpenCV)
        # has the same size, so the identical rectangles and fill value are applied
        loader = decode or pt.load_stored_gray
        stored = loader(image_root / paths.loc[row["study_id"], "relative_image_path"])
        if any(r[2] > stored.shape[1] or r[3] > stored.shape[0] for r in spec.params["rects"]):
            raise SystemExit("realised occlusion rectangles fall outside the decoded image")
    return pt.apply_spec(spec, stored)


# ------------------------------------------------------------------ cache-perturbed
def cmd_cache_perturbed(args) -> int:
    import torch
    from torch.utils.data import DataLoader, Dataset

    from xraybench import visual_backbone as vb
    from xraybench import visual_features as vf
    from xraybench.data import sha256_file
    from xraybench.evaluate import git_state, utc_now

    pert = read_perturbations(args.perturbations)
    access = _guard(args, "feature_cache", "exp3_perturbed_features", inputs=sha256_file(args.perturbations))
    paths = _manifest_paths(args.manifest, args.split, args.manifest_sha256)
    t0 = time.time()
    real = realise_all(pert, paths, args.image_root)
    args.out.mkdir(parents=True, exist_ok=True)
    real.to_csv(args.out.parent / f"{args.out.name}.realised.csv", index=False)
    ok = real[real["ok"] == 1].reset_index(drop=True)
    config = {"split": args.split, "subset": f"exp3_{args.perturbations.stem}", "transform": args.transform,
              "precision": args.precision, "image_size": vb.IMAGE_SIZE, "eva_vit_g_sha256": vb.EVA_VIT_G_SHA256,
              "blip2_qformer_sha256": vb.BLIP2_QFORMER_SHA256, "format_version": vf.CACHE_FORMAT_VERSION,
              "perturbations_sha256": sha256_file(args.perturbations), "keys": "perturbation keys (Experiment 3)"}
    writer = vf.FeatureCacheWriter(args.out, ok["key"].tolist(), ok["subject_id"].tolist(), kinds=("qformer",),
                                   config=config)
    pending = writer.pending_rows()
    print(f"[exp3-cache] {args.split}: {len(pert)} perturbations, {len(ok)} realised, {len(real) - len(ok)} "
          f"not realisable, {len(pending)} pending", flush=True)

    class Rows(Dataset):
        def __len__(self):
            return len(pending)

        def __getitem__(self, i):
            r = int(pending[i])
            img = perturbed_image(ok.iloc[r], args.image_root, paths)
            return r, pt.p6_tensor(img, args.transform)

    encoder = None
    if len(pending):
        encoder = (args.encoder_factory() if getattr(args, "encoder_factory", None) else
                   vb.VisualBackbone.build(precision=args.precision, device=args.device,
                                           verify_sha=not args.no_verify_weights))
        loader = DataLoader(Rows(), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        for rows, images in loader:
            q = encoder.encode(images, want_vit=False)["qformer"].float().cpu().numpy()
            writer.write(rows.numpy(), {"qformer": q})
            writer.commit(rows.numpy())
    meta = writer.finalize({"finished_utc": utc_now(), "code": git_state(), "test_access_id": access,
                            "realised": {"n": int(len(real)), "ok": int(len(ok)),
                                         "not_realisable": int(len(real) - len(ok))},
                            "runtime_seconds": round(time.time() - t0, 1),
                            "torch": torch.__version__, "device": args.device})
    print(json.dumps({"rows": meta["rows"], "not_realisable": int(len(real) - len(ok)),
                      "runtime_seconds": round(time.time() - t0, 1)}))
    return 0


# ------------------------------------------------------------------ classify
def _load_cached_head(model: str, run_dir: Path, checkpoint: Optional[str]):
    import torch

    from xraybench import cached_classifiers as cc

    m = cc.build_model("C4")              # same architecture as C4-lab / the G1 head (proj + head)
    if model == "C4-lab":
        state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)["trainable_state"]
        m.load_state_dict(state, strict=False)
        info = {"checkpoint": str(run_dir / "best.pt")}
    else:  # G1-cls: proj + head of the generator checkpoint selected for classification (A13)
        rec = json.loads((run_dir / "run_record.json").read_text())
        ck = {c["tag"]: c for c in rec["checkpoints"]}[checkpoint]
        path = REPO_ROOT / ck["path"] if not Path(ck["path"]).is_absolute() else Path(ck["path"])
        payload = torch.load(path, map_location="cpu", weights_only=True)
        m.llama_proj.load_state_dict(payload["trainable_state"]["proj"])
        m.classifier.load_state_dict(payload["trainable_state"]["head"])
        info = {"checkpoint": str(path), "checkpoint_sha256": ck["sha256"], "tag": checkpoint}
    m.eval()
    return m, info


def cmd_classify(args) -> int:
    import torch

    from xraybench import visual_features as vf
    from xraybench.data import load_manifest, sha256_file
    from xraybench.evaluate import git_state, utc_now

    pert = pd.read_csv(args.realised, dtype=str, keep_default_na=False)
    pert = pert[pert["ok"] == "1"]
    studies = sorted(set(pd.read_csv(args.studies, dtype=str)["study_id"]))
    access = _guard(args, "inference", args.model, seeds=[args.seed], inputs=sha256_file(args.realised))
    frame, msha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    allow_test = args.split == "test"
    keys: List[str] = [f"orig|{s}" for s in studies] + pert["key"].tolist()
    t0 = time.time()
    if args.model in ("C4-lab", "G1-cls"):
        m, info = _load_cached_head(args.model, args.run_dir, args.checkpoint)
        m.to(args.device)
        orig = vf.locate_cache(args.split, "qformer", studies, manifest_sha=msha, transform=args.transform,
                               precision=args.feature_precision, cache_root=args.cache_root, subset_names=(None,),
                               allow_test=allow_test)
        caches = []
        for d in args.perturbed_cache:
            meta = json.loads((Path(d) / "meta.json").read_text())
            caches.append(vf.FeatureCache(d, split=meta["config"]["split"], allow_test=meta["config"]["split"] == "test"))

        def feats(batch_keys):
            out = []
            for k in batch_keys:
                if k.startswith("orig|"):
                    out.append(orig.get([k[5:]])[0])
                else:
                    c = next((c for c in caches if k in c.row_of), None)
                    if c is None:
                        raise SystemExit(f"perturbed feature {k!r} not found")
                    out.append(c.get([k])[0])
            return torch.from_numpy(np.stack(out).astype(np.float32))

        P = []
        with torch.no_grad():
            for i in range(0, len(keys), 512):
                x = feats(keys[i:i + 512]).to(args.device)
                P.append(torch.sigmoid(m(x).float()).cpu().numpy())
        P = np.concatenate(P) if P else np.zeros((0, 14))
    elif args.model == "C1":
        from xraybench import models_cnn
        from xraybench.data import decode_grayscale, letterbox_resize, to_normalized_tensor

        paths = _manifest_paths(args.manifest, args.split, args.manifest_sha256)
        net = models_cnn.build_model("densenet121", pretrained=False)
        state = torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=True)["model"]
        net.load_state_dict(state)
        net.to(args.device).eval()
        info = {"checkpoint": str(args.run_dir / "best.pt")}
        rows = {r["key"]: r for _, r in pert.iterrows()}

        def image_for(k):
            if k.startswith("orig|"):
                img = decode_grayscale(args.image_root / paths.loc[k[5:], "relative_image_path"])
            else:
                img = perturbed_image(rows[k], args.image_root, paths, decode=decode_grayscale)
            return to_normalized_tensor(letterbox_resize(img, 224))

        amp = torch.float16 if args.device.startswith("cuda") else None
        P = []
        with torch.no_grad():
            for i in range(0, len(keys), 64):
                x = torch.stack([image_for(k) for k in keys[i:i + 64]]).to(args.device)
                with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                    P.append(torch.sigmoid(net(x).float()).cpu().numpy())
        P = np.concatenate(P) if P else np.zeros((0, 14))
    else:
        raise SystemExit(f"unknown model {args.model}")
    sid_of = {k: (k[5:] if k.startswith("orig|") else pert.set_index("key").loc[k, "study_id"]) for k in keys}
    out = pd.DataFrame({"key": keys, "study_id": [sid_of[k] for k in keys], "model_id": args.model, "seed": args.seed})
    for j, c in enumerate(PROB_COLUMNS):
        out[c] = P[:, j]
    if args.model == "C4-lab":
        from xraybench.cached_classifiers import PRED_COLUMNS, binarize_with_params

        params = json.loads((args.run_dir / "params.json").read_text())
        B = binarize_with_params(P, params, args.seed)
        for j, c in enumerate(PRED_COLUMNS):
            out[c] = B[:, j]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    rec = {"model": args.model, "seed": args.seed, "split": args.split, "rows": int(len(out)), "info": info,
           "out_sha256": sha256_file(args.out), "realised_sha256": sha256_file(args.realised),
           "test_access_id": access, "device": args.device, "code": git_state(), "finished_utc": utc_now(),
           "runtime_seconds": round(time.time() - t0, 1)}
    Path(str(args.out) + ".json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("model", "seed", "rows", "runtime_seconds")}))
    return 0


# ------------------------------------------------------------------ radgraph
RADGRAPH_CONDITIONS = ("C0r", "S", "PS", "SW")


def cmd_radgraph_exp3(args) -> int:
    from xraybench import radgraph_scorer as RGS
    from xraybench.data import sha256_file
    from xraybench.evaluate import git_state, utc_now
    from xraybench.generator_data import load_report_targets

    gen = pd.read_csv(args.generations, dtype={"study_id": str, "row_key": str}, keep_default_na=False)
    cond = pd.read_csv(args.conditions, dtype=str, keep_default_na=False).set_index("row_key")
    c0 = pd.read_csv(args.c0, dtype={"study_id": str}, keep_default_na=False).set_index("study_id")
    gen = gen[gen["condition"].isin(RADGRAPH_CONDITIONS)]
    hyps, refs, keys, kinds = [], [], [], []
    donors_needed = set(cond["donor_study_id"].replace("", np.nan).dropna())
    targets = load_report_targets(args.manifest, sorted(set(cond["study_id"]) | donors_needed),
                                  expected_sha256=args.manifest_sha256)
    for r in gen.itertuples(index=False):
        donor = cond.loc[r.row_key, "donor_study_id"]
        pairs = [("ref", targets[r.study_id])]
        if donor:
            pairs.append(("donor_ref", targets[donor]))
        if r.study_id in c0.index:
            pairs.append(("c0", str(c0.loc[r.study_id, "generated_report"])))
        for kind, ref in pairs:
            hyps.append(str(r.generated_report))
            refs.append(ref)
            keys.append(r.row_key)
            kinds.append(kind)
    # C0 outputs against the recipient and against each donor used by S / SW (DTI at C0)
    for sid in sorted(set(cond["study_id"]) & set(c0.index)):
        h = str(c0.loc[sid, "generated_report"])
        hyps.append(h)
        refs.append(targets[sid])
        keys.append(f"C0|{sid}")
        kinds.append("ref")
        for code in ("S", "SW"):
            k = f"{code}|{sid}"
            if k in cond.index and cond.loc[k, "donor_study_id"]:
                hyps.append(h)
                refs.append(targets[cond.loc[k, "donor_study_id"]])
                keys.append(f"C0|{sid}")
                kinds.append(f"donor_ref_{code}")
    t0 = time.time()
    if getattr(args, "annotator", None) is not None:
        ann = args.annotator
    else:
        ann = RGS.RadGraphAnnotator(args.model_type, device=args.device,
                                    cache_path=RGS.DEFAULT_CACHE_DIR / f"radgraph_{args.model_type}_annotations.json.gz")
    scores = RGS.score_pairs(hyps, refs, ann, progress_every=5000)
    out = pd.DataFrame({"row_key": keys, "pair": kinds, **{k: v for k, v in scores.items()}})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    rec = {"rows": int(len(out)), "out_sha256": sha256_file(args.out), "generations_sha256": sha256_file(args.generations),
           "conditions": sorted(RADGRAPH_CONDITIONS), "code": git_state(), "finished_utc": utc_now(),
           "runtime_seconds": round(time.time() - t0, 1)}
    Path(str(args.out) + ".json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({"rows": rec["rows"], "runtime_seconds": rec["runtime_seconds"]}))
    return 0


# ------------------------------------------------------------------ render check
def cmd_render_check(args) -> int:
    from PIL import Image, ImageDraw

    if args.split != "val":
        raise SystemExit("render-check is for the synthetic-box val images only")
    real = pd.read_csv(args.realised, dtype=str, keep_default_na=False)
    real = real[(real["ok"] == "1") & (real["kind"] == "occlusion")]
    paths = _manifest_paths(args.manifest, "val", args.manifest_sha256)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for sid, g in real.groupby("study_id"):
        if done >= args.n:
            break
        img = Image.fromarray(pt.load_stored_gray(args.image_root / paths.loc[sid, "relative_image_path"])).convert("RGB")
        draw = ImageDraw.Draw(img)
        for _, r in g.iterrows():
            colour = (255, 0, 0) if r["key"].split("|")[3] == "OR" else (0, 200, 255)
            for x0, y0, x1, y1 in json.loads(r["params_json"])["rects"]:
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=colour, width=3)
        img.save(args.out_dir / f"check_{done:03d}.png")
        done += 1
    print(json.dumps({"rendered": done, "out_dir": str(args.out_dir)}))
    return 0


# ------------------------------------------------------------------ A-E3-1 evaluation (val synthetic boxes only)
SIZE_CLASSES = (("small", 0.0, 0.05), ("medium", 0.05, 0.135), ("large", 0.135, 1.01))


def size_class(frac: float) -> str:
    return next(n for n, lo, hi in SIZE_CLASSES if lo <= frac < hi)


def _summarise_levels(rows: List[Dict[str, object]]) -> Dict[str, object]:
    df = pd.DataFrame(rows)
    out: Dict[str, object] = {"n_pairs": int(len(df))}
    if not len(df):
        return out
    out["by_level"] = {lv: int((df["level"] == lv).sum()) for lv in pt.FALLBACK_LEVELS}
    out["exclusion_rate"] = float((df["level"] == "4").mean())
    inc0 = df[df["level"] != "4"]
    out["included"] = int(len(inc0))
    out["intensity_matched"] = int((inc0["diff"] <= pt.INTENSITY_TOL).sum())
    out["intensity_matched_rate_of_included"] = float((inc0["diff"] <= pt.INTENSITY_TOL).mean()) if len(inc0) else None
    out["tolerance_grey_levels"] = pt.INTENSITY_TOL
    out["by_size_class"] = {}
    for name, _, _ in SIZE_CLASSES:
        g = df[df["size_class"] == name]
        gi = g[g["level"] != "4"]
        out["by_size_class"][name] = {"n": int(len(g)), **{lv: int((g["level"] == lv).sum()) for lv in pt.FALLBACK_LEVELS},
                                      "exclusion_rate": float((g["level"] == "4").mean()) if len(g) else None,
                                      "intensity_matched": int((gi["diff"] <= pt.INTENSITY_TOL).sum())}
    inc = df[df["level"] != "4"]
    out["abs_intensity_diff_median_by_level"] = {lv: float(inc.loc[inc["level"] == lv, "diff"].median())
                                                 for lv in pt.FALLBACK_LEVELS[:3] if (inc["level"] == lv).any()}
    c = inc[inc["level"] == "3"]
    out["level3_area_ratio_range"] = [float(c["area_ratio"].min()), float(c["area_ratio"].max())] if len(c) else None
    out["drafted_rule_window200_excluded"] = int((~df["drafted_ok"]).sum())
    return out


def cmd_evaluate_fallback(args) -> int:
    """Exclusion rate per fallback level and size class on VAL images with synthetic boxes only:
    (1) the 50 synthetic pipeline boxes of the val base conditions, (2) ``--n-mscxr-like`` boxes drawn
    from the MS-CXR size aggregates (``perturbations.mscxr_like_boxes``) on audit_val images.
    Aggregates only; no MS-CXR pixels, no test data, no model output."""
    from xraybench.evaluate import git_state, utc_now

    if args.split != "val":
        raise SystemExit("evaluate-fallback is val-only")
    paths = _manifest_paths(args.manifest, "val", args.manifest_sha256)
    seed = 20261015
    t0 = time.time()
    res: Dict[str, object] = {"amendment": "A-E3-1", "split": "val", "seed": seed,
                              "size_classes": {n: [lo, hi] for n, lo, hi in SIZE_CLASSES}}

    def evaluate(image, rel, excl, key):
        m = pt.match_irrelevant_chain(image, rel, excl, seed=seed, key=key)
        drafted = pt.match_irrelevant(image, rel, excl, seed=seed, key=key)
        frac = float(pt.rects_mask(rel, image.shape).sum()) / image.size
        return {"level": m.level, "diff": m.abs_intensity_diff, "area_ratio": m.area_ratio,
                "size_class": size_class(frac), "drafted_ok": bool(drafted.ok)}

    rows = []
    pert = read_perturbations(args.perturbations)
    occ = pert[(pert["kind"] == "occlusion") & pert["key"].str.contains(r"\|OI\|")]
    for _, r in occ.iterrows():
        p = json.loads(r["params_json"])
        img = pt.load_stored_gray(args.image_root / paths.loc[r["study_id"], "relative_image_path"])
        rows.append(evaluate(img, [tuple(x) for x in p["relevant_rects"]], [tuple(x) for x in p["exclusion_rects"]],
                             p["match_key"]))
    res["pipeline_synthetic_boxes"] = _summarise_levels(rows)
    audit = pd.read_csv(args.audit, dtype=str)
    rows = []
    for sid in sorted(audit["study_id"], key=lambda s: pt.rng_for(seed, "fallback_eval", s).random())[:args.n_mscxr_like]:
        img = pt.load_stored_gray(args.image_root / paths.loc[sid, "relative_image_path"])
        wh = (img.shape[1], img.shape[0])
        cat, other = pt.mscxr_like_boxes(img.shape, seed=seed, key=sid)
        rows.append(evaluate(img, pt.relevant_rects(cat, wh, wh, img.shape),
                             pt.dilated_rects(cat + other, wh, wh, img.shape), f"{sid}|mscxr_like"))
    res["mscxr_like_boxes"] = _summarise_levels(rows)
    res.update({"code": git_state(), "finished_utc": utc_now(), "runtime_seconds": round(time.time() - t0, 1)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: res[k].get(kk) for kk in ("n_pairs", "by_level", "exclusion_rate")}
                      for k in ("pipeline_synthetic_boxes", "mscxr_like_boxes")}))
    return 0


# ------------------------------------------------------------------ CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q, split_choices=("val", "test")):
        q.add_argument("--split", required=True, choices=split_choices)
        q.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        q.add_argument("--manifest-sha256", default=None, help="tests only")
        q.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
        q.add_argument("--test-run", action="store_true")
        q.add_argument("--reason", default=None)

    a = sub.add_parser("pixel-stats")
    common(a, ("val",))
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--limit", type=int, default=None, help="tests only")
    c = sub.add_parser("cache-perturbed")
    common(c)
    c.add_argument("--perturbations", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True, help="cache directory")
    c.add_argument("--transform", default="blip2_eval_224")
    c.add_argument("--precision", default="fp16", choices=("fp16", "fp32"))
    c.add_argument("--device", default="cuda")
    c.add_argument("--batch-size", type=int, default=32)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--no-verify-weights", action="store_true")
    k = sub.add_parser("classify")
    common(k)
    k.add_argument("--model", required=True, choices=("C4-lab", "G1-cls", "C1"))
    k.add_argument("--seed", type=int, required=True)
    k.add_argument("--run-dir", type=Path, required=True)
    k.add_argument("--checkpoint", default=None, help="G1-cls: the classification-selected tag (A13)")
    k.add_argument("--realised", type=Path, required=True)
    k.add_argument("--studies", type=Path, required=True, help="CSV with study_id (original-image rows)")
    k.add_argument("--perturbed-cache", type=Path, action="append", default=[])
    k.add_argument("--cache-root", type=Path, default=None)
    k.add_argument("--transform", default="blip2_eval_224")
    k.add_argument("--feature-precision", default="fp16")
    k.add_argument("--device", default="cuda")
    k.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("radgraph-exp3")
    common(r)
    r.add_argument("--generations", type=Path, required=True)
    r.add_argument("--conditions", type=Path, required=True)
    r.add_argument("--c0", type=Path, required=True, help="Experiment 2 original-condition generations (same model, seed)")
    r.add_argument("--model-type", default="radgraph")
    r.add_argument("--device", default="cuda")
    r.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("evaluate-fallback")
    common(f, ("val",))
    f.add_argument("--perturbations", type=Path, required=True, help="val base perturbations.csv (synthetic boxes)")
    f.add_argument("--audit", type=Path, required=True, help="audit_val.csv (images for the MS-CXR-like boxes)")
    f.add_argument("--n-mscxr-like", type=int, default=500)
    f.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("render-check")
    common(v, ("val",))
    v.add_argument("--realised", type=Path, required=True)
    v.add_argument("--n", type=int, default=20)
    v.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return {"pixel-stats": cmd_pixel_stats, "cache-perturbed": cmd_cache_perturbed, "classify": cmd_classify,
            "radgraph-exp3": cmd_radgraph_exp3, "render-check": cmd_render_check,
            "evaluate-fallback": cmd_evaluate_fallback}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
