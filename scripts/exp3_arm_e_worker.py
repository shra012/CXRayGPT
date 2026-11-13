#!/usr/bin/env python3
"""Experiment 3 arm E (amendment A-E3-2) worker jobs that need torch (called by scripts/run_experiment3_arm_e.py).

Subcommands (env xrb-llm; every output is local and git-ignored):

``cache-raddino`` [GPU]
    Rebuild every realised perturbation of the **G1 arm's** ``realised.csv`` (blank, noise, OR/OI
    occlusion with the A-E3-1 irrelevant region, mean or blur fill) on the stored image, run it through
    RAD-DINO's own preprocessing (``exp3_arm_e.raddino_array_tensor``: shortest edge 518 bicubic, centre
    crop 518, mean/std 0.5307/0.2583) and the frozen RAD-DINO, and write a 145 x 768 token cache in the
    ``xraybench.feature_cache_2b`` format whose row keys are the perturbation keys (resumable). Before any
    row is written, the array path is checked bit for bit against the Exp 2b cache path
    (``encoders_2b.build_raddino_transform``) on ``--check-n`` real stored images of the split (the P6
    check of the G1 arm); a mismatch stops the job. Test: one logged access (experiment3, ``armE:``).
``classify`` [GPU or CPU]
    ``--model C2``: ConvNeXt-T C2 seed s on the original and every perturbed image (own OpenCV decode,
    the same realised edit, P2 letterbox 224, ImageNet normalisation, its run's precision and
    channels_last). Seed 20261015 also writes the C2-lab binarisation (frozen ``params_val.json``:
    temperature + val F1-max thresholds) = the end-to-end labels. Val records agreement of the
    original-image rows with the stored C2 val predictions and C2-lab val labels (aggregates).
    ``--model K-RAD``: the frozen K-RAD head of seed s on the original RAD-DINO tokens (Exp 2b cache)
    and on the arm-E perturbed token cache(s). Test: one logged access per (model, seed).
``ensemble`` [CPU]
    K-ENS3 per seed: logit mean of C2, C1 (the G1 arm's ``classify`` output on the same realised inputs)
    and K-RAD, on the keys common to all members. Test: one logged access.

Nothing here prints report text or row-level data; stdout carries counts and timings only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from xraybench import PROB_COLUMNS  # noqa: E402
from xraybench import exp3_arm_e as E  # noqa: E402
from xraybench import run_records as rr  # noqa: E402

DEFAULT_IMAGE_ROOT = REPO_ROOT / "data" / "mimic-cxr-jpg" / "2.1.0"
DEFAULT_MANIFEST = REPO_ROOT / "experiments" / "experiment1" / "locked_cohort" / "manifest.csv"
TEST_CACHE_ROOT_2B = REPO_ROOT / "data" / "cache" / "exp2b_visual_test"
EXPERIMENT = "experiment3"
C2_VAL_PREDICTIONS = REPO_ROOT / "experiments" / "experiment2" / "predictions" / "C2_val_seeds3.csv"


def load_script(name: str):
    key = f"_exp3E_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod           # dataclasses look the module up in sys.modules
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ guard
def guard(args, *, analysis: str, model_id: str, seeds: Sequence[int] = (), inputs_sha256: str = "") -> Optional[str]:
    """The single logged test access of this invocation (None on val). Arm-E accesses are logged under
    experiment3 with model ids prefixed ``armE:`` (the same guard as the G1 arm)."""
    if args.split != "test":
        if getattr(args, "test_run", False) or getattr(args, "reason", None):
            raise SystemExit("--test-run / --reason are for --split test only")
        return None
    from xraybench.evaluate import TEST_ACCESS_LOG, guard_split_access

    return guard_split_access("test", args.test_run, args.reason, experiment=EXPERIMENT, analysis=analysis,
                              model_id=E.ACCESS_PREFIX + model_id, seeds=list(seeds),
                              config_hash=rr.sha256_file(Path(__file__)), inputs_sha256=inputs_sha256,
                              log_path=getattr(args, "test_access_log", None) or TEST_ACCESS_LOG)


def refuse_malformed_test(args) -> None:
    """Refuse a malformed test request before anything is loaded (nothing is logged)."""
    if args.split != "test" and (args.test_run or args.reason):
        raise SystemExit("--test-run / --reason are for --split test only")
    if args.split == "test" and (not args.test_run or not (args.reason or "").strip()):
        raise SystemExit("--split test needs --test-run and --reason")


def read_realised(path: Path) -> pd.DataFrame:
    real = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in ("key", "kind", "study_id", "subject_id", "ok", "params_json"):
        if c not in real.columns:
            raise SystemExit(f"{Path(path).name}: lacks column {c!r} (not an exp3 realised.csv)")
    if real["key"].duplicated().any():
        raise SystemExit("duplicate perturbation keys in the realised file")
    return real[real["ok"] == "1"].reset_index(drop=True)


def _test_writer_class():
    """``ArrayCacheWriter`` without the Exp 2b step-2 test refusal (the guard call precedes it)."""
    from xraybench import feature_cache_2b as fc

    class TestArrayCacheWriter(fc.ArrayCacheWriter):
        def __init__(self, directory, study_ids, subject_ids, *, shapes, config):
            if config.get("split") != "test":
                raise fc.FeatureCacheError("TestArrayCacheWriter is for the test split only")
            super().__init__(directory, study_ids, subject_ids, shapes=shapes, config=dict(config, split="__test__"))
            self.meta["config"]["split"] = "test"
            (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))

    return TestArrayCacheWriter


def open_key_cache(directory, *, allow_test: bool):
    """A complete arm-E perturbed RAD-DINO cache (row keys = perturbation keys)."""
    from xraybench import feature_cache_2b as fc

    meta = json.loads((Path(directory) / "meta.json").read_text())
    split = meta.get("config", {}).get("split")
    if split == "test" and not allow_test:
        raise SystemExit("a test perturbed cache needs --split test --test-run")
    c = fc.ArrayCache(directory, split=split, allow_test=split == "test",
                      expected_config={"source": "raddino", "precision": "fp16",
                                       "transform_tag": fc.transform_tag_for("raddino")})
    if c.shape("raddino") != fc.source_shape("raddino"):
        raise SystemExit(f"{directory}: token shape {c.shape('raddino')}")
    return c


def orig_raddino_cache(split: str, ids: Sequence[str], manifest_sha: str, cache_root=None):
    """The Exp 2b RAD-DINO token cache of the split's original images (val: step-2 root; test: test root)."""
    from xraybench import feature_cache_2b as fc

    if split == "test":
        root = Path(cache_root) if cache_root else TEST_CACHE_ROOT_2B
        tag = fc.cache_tag(manifest_sha, fc.transform_tag_for("raddino"), "fp16")
        c = fc.ArrayCache(fc.split_dir(root, tag, "test", None), split="test", allow_test=True,
                          expected_config={"source": "raddino", "manifest_sha256": manifest_sha, "precision": "fp16"})
        missing = sum(1 for s in ids if str(s) not in c.row_of)
        if missing:
            raise SystemExit(f"test RAD-DINO cache lacks {missing} needed studies")
        return c
    return fc.locate(split, "raddino", ids, manifest_sha=manifest_sha, precision="fp16", cache_root=cache_root,
                     subset_names=(None,))


# ------------------------------------------------------------------ cache-raddino
def cmd_cache_raddino(args) -> int:
    import torch
    from torch.utils.data import DataLoader, Dataset

    from xraybench import encoders_2b as enc
    from xraybench import feature_cache_2b as fc
    from xraybench.data import load_manifest

    refuse_malformed_test(args)
    W3 = load_script("exp3_worker")
    CF = load_script("exp2b_cache_features")
    real = read_realised(args.realised)
    real_sha = rr.sha256_file(args.realised)
    if args.limit is not None:
        if args.split == "test":
            raise SystemExit("--limit is for val pipeline checks only")
        real = real.iloc[: args.limit].reset_index(drop=True)
    _, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    raddino_dir = args.raddino_dir or enc.RADDINO_DIR
    config = {"split": args.split, "subset": "exp3_armE_perturbed", "source": "raddino",
              "transform_tag": fc.transform_tag_for("raddino"), "precision": "fp16",
              "compute_precision": args.compute_precision, "manifest_sha256": manifest_sha,
              "format_version": fc.CACHE_FORMAT_VERSION, "what": fc.SOURCES["raddino"]["what"],
              "keys": "Experiment 3 perturbation keys (arm E, A-E3-2)", "realised_sha256": real_sha,
              "weights_sha256": enc.RADDINO_SHA256["model.safetensors"], "revision": enc.RADDINO_REVISION,
              "processor": enc.raddino_processor_record(raddino_dir), "pool_grid": enc.POOL_GRID,
              "image_path": "stored JPEG -> realised perturbation (uint8) -> exp3_arm_e.raddino_array_tensor"}
    # a finished cache (e.g. only the record write failed) is never rebuilt and never re-logs an access
    done_meta = Path(args.out) / "meta.json"
    if done_meta.exists():
        meta = json.loads(done_meta.read_text())
        if meta.get("complete") and (meta.get("config") or {}).get("realised_sha256") == real_sha:
            rec = {"finished_utc": meta["finished_utc"], "complete": True, "dir": rr.repo_rel(args.out),
                   "rows": meta["rows"], "test_access_id": meta.get("test_access_id"),
                   "bit_identity_check": meta.get("bit_identity_check"),
                   "peak_vram": (meta.get("last_run_stats") or {}).get("peak_vram"), "realised_sha256": real_sha,
                   "sha256": meta["sha256"], "record_from_existing_meta": True}
            if args.record:
                rr.write_record(Path(args.record), rec)
            print(json.dumps({"rows": meta["rows"], "record_from_existing_meta": True}))
            return 0
    # weights loaded and hash-verified before the access is logged
    encoder = (args.encoder_factory() if getattr(args, "encoder_factory", None) else
               enc.RadDinoEncoder.build(raddino_dir, precision=args.compute_precision, device=args.device,
                                        verify_sha=not args.no_verify_weights))
    access = guard(args, analysis="feature_cache", model_id="RAD-DINO", inputs_sha256=real_sha)
    paths = W3._manifest_paths(args.manifest, args.split, args.manifest_sha256)
    t0 = time.time()
    # bit identity of the array path vs the Exp 2b cache path on real stored images of this split
    check_ids = [s for s in sorted(set(real["study_id"])) if s][: args.check_n]
    bit = E.check_raddino_bit_identity([args.image_root / paths.loc[s, "relative_image_path"] for s in check_ids],
                                       raddino_dir)
    if not bit["ok"]:
        raise SystemExit(f"RAD-DINO array path is not bit-identical to the Exp 2b cache path: {bit}")
    W = _test_writer_class() if args.split == "test" else fc.ArrayCacheWriter
    writer = W(args.out, real["key"].tolist(), real["subject_id"].tolist(), shapes={"raddino": fc.source_shape("raddino")},
               config=config)
    pending = writer.pending_rows()
    print(f"[armE-cache] {args.split}: {len(real)} realised perturbations, {len(pending)} pending; bit check "
          f"{bit['bit_identical']}/{bit['n']}", flush=True)

    class Rows(Dataset):
        def __init__(self):
            self.proc = None

        def __len__(self):
            return len(pending)

        def __getitem__(self, i):
            if self.proc is None:
                self.proc = E.raddino_processor(raddino_dir)
            r = int(pending[i])
            img = W3.perturbed_image(real.iloc[r], args.image_root, paths)
            return r, E.raddino_array_tensor(img, self.proc)

    stats = {"pending_at_start": int(len(pending)), "written": 0}
    if len(pending):
        loader = DataLoader(Rows(), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        if torch.cuda.is_available() and args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        stats = CF.build_cache(writer, loader, encoder, "raddino", c2comp=False)
        if torch.cuda.is_available() and args.device.startswith("cuda"):
            stats["peak_vram"] = rr.peak_vram()
    meta = writer.finalize({"finished_utc": rr.utc_stamp(), "test_access_id": access, "last_run_stats": stats,
                            "bit_identity_check": bit, "kinds_realised": real["kind"].value_counts().to_dict(),
                            "code": {f: rr.sha256_file(REPO_ROOT / f) for f in (
                                "scripts/exp3_arm_e_worker.py", "scripts/exp3_worker.py", "xraybench/exp3_arm_e.py",
                                "xraybench/perturbations.py", "xraybench/encoders_2b.py", "xraybench/feature_cache_2b.py")},
                            "encoder": getattr(encoder, "info", None), "device": args.device,
                            "batch_size": args.batch_size, "torch": torch.__version__,
                            "runtime_seconds": round(time.time() - t0, 1)})
    rec = {"finished_utc": meta["finished_utc"], "complete": True, "dir": rr.repo_rel(args.out), "rows": meta["rows"],
           "test_access_id": access, "bit_identity_check": bit, "peak_vram": stats.get("peak_vram"),
           "realised_sha256": real_sha, "sha256": meta["sha256"]}
    if args.record:
        rr.write_record(Path(args.record), rec)
    print(json.dumps({"rows": meta["rows"], "bit_identical": bit["bit_identical"],
                      "runtime_seconds": round(time.time() - t0, 1)}))
    return 0


# ------------------------------------------------------------------ classify
def _c2_model(run_dir: Path, device: str, expect_sha: Optional[str] = None):
    import torch

    from xraybench.models_cnn import build_model

    rec = json.loads((run_dir / "run_record.json").read_text())
    ck = rec["checkpoint"]
    path = REPO_ROOT / ck["path"] if not Path(ck["path"]).is_absolute() else Path(ck["path"])
    sha = rr.sha256_file(path)
    if sha != ck["sha256"] or (expect_sha and sha != expect_sha):
        raise SystemExit(f"{run_dir.name}: checkpoint sha256 differs from its run record / the frozen value")
    arch = rec["model_id"].rsplit("_", 1)[0]
    if arch != "convnext_tiny":
        raise SystemExit(f"{run_dir.name} is not a ConvNeXt-T C2 run")
    model = build_model(arch, pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"], strict=True)
    model = model.to(device)
    cl = bool(rec.get("channels_last", True))
    if cl:
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    return model, rec, {"checkpoint": rr.repo_rel(path), "checkpoint_sha256": sha, "precision": rec.get("precision"),
                        "channels_last": cl, "image_size": int(rec.get("image_size", 224))}


def _krad_model(run_dir: Path, expect_sha: Optional[str] = None):
    import torch

    CA = load_script("exp2b_classifier_arm")
    rec = json.loads((run_dir / "run_record.json").read_text())
    if rec.get("arm") != "K-RAD" or not rec.get("finished_utc"):
        raise SystemExit(f"{run_dir} is not a finished K-RAD run")
    head = run_dir / "head.pt"
    sha = rr.sha256_file(head)
    if sha != (rec.get("head") or {}).get("sha256") or (expect_sha and sha != expect_sha):
        raise SystemExit("head.pt differs from its run record / the frozen sha256")
    model = CA.TokenMeanClassifier(CA.HEAD_ARMS["K-RAD"], seed=int(rec["seed"]), hidden=int(rec["recipe"]["hidden"]),
                                   dropout=float(rec["recipe"]["dropout"]))
    model.load_state_dict(torch.load(head, map_location="cpu", weights_only=True)["state"])
    model.eval()
    return model, rec, {"head": rr.repo_rel(head), "head_sha256": sha}


def cmd_classify(args) -> int:
    from xraybench.data import load_manifest

    refuse_malformed_test(args)
    W3 = load_script("exp3_worker")
    real = read_realised(args.realised)
    if args.limit is not None:
        if args.split == "test":
            raise SystemExit("--limit is for val pipeline checks only")
        real = real.iloc[: args.limit].reset_index(drop=True)
    studies = sorted(set(pd.read_csv(args.studies, dtype=str)["study_id"]))
    if args.limit is not None:
        studies = studies[: args.limit]
    keys: List[str] = [f"orig|{s}" for s in studies] + real["key"].tolist()
    t0 = time.time()
    if args.model == "C2":
        run_dir = args.run_dir or E.C2_RUN[args.seed]
        model, rec, info = _c2_model(run_dir, args.device, args.expect_checkpoint_sha256)
        if int(rec["seed"]) != args.seed:
            raise SystemExit(f"C2 run seed {rec['seed']} != --seed {args.seed}")
        params = None
        if args.seed == E.SEED:
            ppath = run_dir / "params_val.json"
            psha = rr.sha256_file(ppath)
            if not psha.startswith(E.C2_PARAMS_SHA_PREFIX) and not args.allow_unfrozen_params:
                raise SystemExit("params_val.json differs from the frozen C2 parameters (A-E3-2: f32da3b3...)")
            params = json.loads(ppath.read_text())
            info["params_sha256"] = psha
        access = guard(args, analysis="inference", model_id="C2", seeds=[args.seed],
                       inputs_sha256=rr.sha256_file(args.realised))
        P = _predict_c2(args, W3, model, info, real, keys)
    elif args.model == "K-RAD":
        run_dir = args.run_dir or E.KRAD_RUN[args.seed]
        model, rec, info = _krad_model(run_dir, args.expect_checkpoint_sha256)
        if int(rec["seed"]) != args.seed:
            raise SystemExit(f"K-RAD run seed {rec['seed']} != --seed {args.seed}")
        params = None
        access = guard(args, analysis="inference", model_id="K-RAD", seeds=[args.seed],
                       inputs_sha256=rr.sha256_file(args.realised))
        _, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
        P = _predict_krad(args, model, keys, manifest_sha, info)
    else:
        raise SystemExit(f"unknown model {args.model}")
    sid = dict(zip(real["key"], real["study_id"]))
    out = pd.DataFrame({"key": keys, "study_id": [k[5:] if k.startswith("orig|") else sid[k] for k in keys],
                        "model_id": args.model, "seed": args.seed})
    for j, c in enumerate(PROB_COLUMNS):
        out[c] = P[:, j]
    checks: Dict[str, object] = {}
    if params is not None:
        from xraybench.cached_classifiers import PRED_COLUMNS, binarize_with_params

        B = binarize_with_params(P, params, args.seed)
        for j, c in enumerate(PRED_COLUMNS):
            out[c] = B[:, j]
    if args.split == "val" and args.model == "C2":
        checks = _c2_val_checks(out, args.seed, studies, params is not None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    rec_out = {"arm": "E", "model": args.model, "seed": args.seed, "split": args.split, "rows": int(len(out)),
               "info": info, "out_sha256": rr.sha256_file(args.out), "realised_sha256": rr.sha256_file(args.realised),
               "end_to_end_labels": params is not None, "val_checks": checks, "test_access_id": access,
               "device": args.device, "worker_sha256": rr.sha256_file(Path(__file__)), "finished_utc": rr.utc_stamp(),
               "runtime_seconds": round(time.time() - t0, 1), "peak_vram": rr.peak_vram()}
    Path(str(args.out) + ".json").write_text(json.dumps(rec_out, indent=1, default=str))
    print(json.dumps({k: rec_out[k] for k in ("model", "seed", "rows", "runtime_seconds")}))
    return 0


def _predict_c2(args, W3, model, info, real: pd.DataFrame, keys: Sequence[str]) -> np.ndarray:
    import torch

    from xraybench.data import decode_grayscale, letterbox_resize, normalize_batch

    paths = W3._manifest_paths(args.manifest, args.split, args.manifest_sha256)
    rows = {r["key"]: r for _, r in real.iterrows()}
    size = info["image_size"]

    def image_for(k):
        if k.startswith("orig|"):
            img = decode_grayscale(args.image_root / paths.loc[k[5:], "relative_image_path"])
        else:   # the identical realised edit, on C2's own (OpenCV) decode of the same stored JPEG
            img = W3.perturbed_image(rows[k], args.image_root, paths, decode=decode_grayscale)
        return torch.from_numpy(letterbox_resize(img, size))[None]

    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(info["precision"]) if args.device.startswith("cuda") else None
    P = []
    with torch.no_grad():
        for i in range(0, len(keys), args.batch_size):
            x = normalize_batch(torch.stack([image_for(k) for k in keys[i:i + args.batch_size]]).to(args.device))
            if info["channels_last"]:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                P.append(torch.sigmoid(model(x).float()).cpu().numpy())
    return np.concatenate(P).astype(np.float64) if P else np.zeros((0, 14))


def _predict_krad(args, model, keys: Sequence[str], manifest_sha: str, info: Dict[str, object]) -> np.ndarray:
    import torch

    orig_ids = [k[5:] for k in keys if k.startswith("orig|")]
    orig = orig_raddino_cache(args.split, orig_ids, manifest_sha, args.cache_root_2b) if orig_ids else None
    pert = [open_key_cache(d, allow_test=args.split == "test") for d in args.perturbed_cache]
    info["features"] = {"orig": orig.describe() if orig else None, "perturbed": [c.describe() for c in pert]}

    def feats(batch):
        out = []
        for k in batch:
            if k.startswith("orig|"):
                out.append(orig.get([k[5:]], "raddino")[0])
            else:
                c = next((c for c in pert if k in c.row_of), None)
                if c is None:
                    raise SystemExit("a perturbed key is in none of the --perturbed-cache directories")
                out.append(c.get([k], "raddino")[0])
        return torch.from_numpy(np.stack(out).astype(np.float32))

    device = torch.device(args.device)
    model.to(device)
    P = []
    with torch.no_grad():
        for i in range(0, len(keys), args.batch_size):
            P.append(torch.sigmoid(model({"raddino": feats(keys[i:i + args.batch_size]).to(device)}).float()).cpu().numpy())
    return np.concatenate(P).astype(np.float64) if P else np.zeros((0, 14))


def _c2_val_checks(out: pd.DataFrame, seed: int, studies: Sequence[str], with_labels: bool) -> Dict[str, object]:
    """Original-image rows vs the stored C2 val predictions (and the C2-lab val labels): aggregates only."""
    res: Dict[str, object] = {}
    o = out[out["key"].str.startswith("orig|")].set_index("study_id")
    if C2_VAL_PREDICTIONS.exists():
        ref = pd.read_csv(C2_VAL_PREDICTIONS, dtype={"study_id": str})
        ref = ref[ref["seed"].astype(int) == seed].set_index("study_id")
        common = [s for s in o.index if s in ref.index]
        if common:
            d = np.abs(o.loc[common, list(PROB_COLUMNS)].to_numpy(float) - ref.loc[common, list(PROB_COLUMNS)].to_numpy(float))
            res["vs_stored_val_predictions"] = {"n": len(common), "max_abs_dp": float(d.max()), "mean_abs_dp": float(d.mean())}
    lab_file = E.C2LAB_DIR["val"] / "val_labels.csv"
    if with_labels and lab_file.exists():
        from xraybench.cached_classifiers import PRED_COLUMNS

        lab = pd.read_csv(lab_file, dtype={"study_id": str}).set_index("study_id")
        common = [s for s in o.index if s in lab.index]
        if common:
            a = o.loc[common, list(PRED_COLUMNS)].to_numpy(int)
            b = lab.loc[common, list(PRED_COLUMNS)].to_numpy(int)
            res["vs_c2lab_val_labels"] = {"n": len(common), "identical_label_vectors": float((a == b).all(1).mean()),
                                          "label_agreement": float((a == b).mean())}
    return res


# ------------------------------------------------------------------ ensemble
def cmd_ensemble(args) -> int:
    refuse_malformed_test(args)
    files: Dict[str, List[Path]] = {}
    for item in args.member:
        name, _, p = item.partition("=")
        files[name] = [Path(x) for x in p.split(",") if x]
    if sorted(files) != sorted(E.K_ENS3_MEMBERS):
        raise SystemExit(f"K-ENS3 members are fixed to {E.K_ENS3_MEMBERS}; got {sorted(files)}")
    shas = {m: [rr.sha256_file(p) for p in ps] for m, ps in files.items()}
    access = guard(args, analysis="inference", model_id="K-ENS3", inputs_sha256=rr.sha256_file(Path(__file__)))
    frames = {m: pd.concat([pd.read_csv(p, dtype={"key": str, "study_id": str}) for p in ps], ignore_index=True)
              for m, ps in files.items()}
    seeds = {m: sorted(int(s) for s in f["seed"].unique()) for m, f in frames.items()}
    if len({tuple(v) for v in seeds.values()}) != 1:
        raise SystemExit(f"members have different seeds: {seeds}")
    parts = []
    for s in seeds[E.K_ENS3_MEMBERS[0]]:
        per = {m: f[f["seed"].astype(int) == s].drop_duplicates("key").set_index("key") for m, f in frames.items()}
        keys = sorted(set.intersection(*[set(p.index) for p in per.values()]))
        P = E.logit_mean([per[m].loc[keys, list(PROB_COLUMNS)].to_numpy(float) for m in E.K_ENS3_MEMBERS])
        part = pd.DataFrame({"key": keys, "study_id": per[E.K_ENS3_MEMBERS[0]].loc[keys, "study_id"].to_numpy(),
                             "model_id": "K-ENS3", "seed": s})
        part[list(PROB_COLUMNS)] = P
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, float_format="%.6g")
    rec = {"arm": "E", "model": "K-ENS3", "members": list(E.K_ENS3_MEMBERS), "split": args.split, "seeds": seeds,
           "rows": int(len(out)), "member_files": {m: [{"path": rr.repo_rel(p), "sha256": h} for p, h in zip(files[m], shas[m])]
                                                   for m in files},
           "rule": "per seed s: sigmoid(mean_m logit(clip(p_m,s, 1e-6, 1-1e-6))) on the keys common to all members",
           "test_access_id": access, "out_sha256": rr.sha256_file(args.out), "finished_utc": rr.utc_stamp()}
    Path(str(args.out) + ".json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({"model": "K-ENS3", "rows": rec["rows"]}))
    return 0


# ------------------------------------------------------------------ CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--split", required=True, choices=("val", "test"))
        q.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        q.add_argument("--manifest-sha256", default=None, help="tests only")
        q.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
        q.add_argument("--test-run", action="store_true")
        q.add_argument("--reason", default=None)
        q.add_argument("--test-access-log", type=Path, default=None, help="tests only")

    c = sub.add_parser("cache-raddino")
    common(c)
    c.add_argument("--realised", type=Path, required=True, help="the G1 arm's <pert cache>.realised.csv")
    c.add_argument("--out", type=Path, required=True, help="cache directory")
    c.add_argument("--record", type=Path, default=None)
    c.add_argument("--raddino-dir", type=Path, default=None)
    c.add_argument("--compute-precision", default="fp16", choices=("fp16", "bf16", "fp32"))
    c.add_argument("--device", default="cuda")
    c.add_argument("--batch-size", type=int, default=32)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--check-n", type=int, default=8, help="real stored images for the bit-identity check")
    c.add_argument("--limit", type=int, default=None, help="val pipeline checks only")
    c.add_argument("--no-verify-weights", action="store_true", help="tests only")
    k = sub.add_parser("classify")
    common(k)
    k.add_argument("--model", required=True, choices=("C2", "K-RAD"))
    k.add_argument("--seed", type=int, required=True, choices=E.CLS_SEEDS)
    k.add_argument("--run-dir", type=Path, default=None, help="default: the frozen C2 / K-RAD run of the seed")
    k.add_argument("--expect-checkpoint-sha256", default=None)
    k.add_argument("--allow-unfrozen-params", action="store_true", help="tests only (synthetic C2 parameters)")
    k.add_argument("--realised", type=Path, required=True)
    k.add_argument("--studies", type=Path, required=True, help="CSV with study_id (original-image rows)")
    k.add_argument("--perturbed-cache", type=Path, action="append", default=[], help="K-RAD: arm-E RAD-DINO caches")
    k.add_argument("--cache-root-2b", type=Path, default=None, help="K-RAD: root of the original RAD-DINO cache")
    k.add_argument("--device", default="cuda")
    k.add_argument("--batch-size", type=int, default=64)
    k.add_argument("--limit", type=int, default=None, help="val pipeline checks only")
    k.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("ensemble")
    e.add_argument("--split", required=True, choices=("val", "test"))
    e.add_argument("--test-run", action="store_true")
    e.add_argument("--reason", default=None)
    e.add_argument("--test-access-log", type=Path, default=None, help="tests only")
    e.add_argument("--member", action="append", required=True, help="NAME=path[,path...] (C2, C1, K-RAD)")
    e.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return {"cache-raddino": cmd_cache_raddino, "classify": cmd_classify, "ensemble": cmd_ensemble}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
