#!/usr/bin/env python3
"""Experiment 6 U6b: RAD-DINO token cache of mildly augmented images (test-time augmentation, DESIGN_DRAFT 4).

Per study, one seeded augmentation of the stored image (``xraybench.exp6_tta``): isotropic scale about
the centre by s ~ U[0.95, 1.05] (bicubic; uncovered border filled with the image mean) and brightness
x b ~ U[0.9, 1.1] (clipped to uint8), seeds ``rng_for(20261015, "exp6_tta", study_id)``. The edited
uint8 image goes through RAD-DINO's own preprocessing (``exp3_arm_e.raddino_array_tensor``, bit-identical
to the Exp 2b cache path on unedited images; re-checked here before caching) and the frozen RAD-DINO
encoder (CLS + 12 x 12 pool, 145 x 768, fp16). Row keys ``tta|<study_id>``; the realised parameters go
to ``<out>.realised.csv``.

Test needs ``--split test --test-run --reason`` (one logged access, experiment6), logged after the
encoder weights are verified. Output is git-ignored; stdout carries counts only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from xraybench import exp6_tta as T  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench.data import DEFAULT_IMAGE_ROOT, DEFAULT_MANIFEST  # noqa: E402


def load_script(name: str):
    key = f"_exp6_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--studies", type=Path, required=True, help="CSV with study_id, subject_id")
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--test-run", action="store_true")
    p.add_argument("--reason", default=None)
    p.add_argument("--test-access-log", type=Path, default=None, help="tests only")
    p.add_argument("--out", type=Path, required=True, help="cache directory")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--manifest-sha256", default=None, help="tests only")
    p.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    p.add_argument("--raddino-dir", type=Path, default=None)
    p.add_argument("--compute-precision", default="fp16", choices=("fp16", "fp32"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check-n", type=int, default=8)
    p.add_argument("--no-verify-weights", action="store_true", help="tests only")
    p.add_argument("--seed", type=int, default=T.SEED)
    p.add_argument("--limit", type=int, default=None, help="val pipeline checks only")
    return p.parse_args(argv)


def main(argv=None) -> int:
    import torch
    from torch.utils.data import DataLoader, Dataset

    from xraybench import encoders_2b as enc
    from xraybench import exp3_arm_e as E
    from xraybench import feature_cache_2b as fc
    from xraybench.data import load_manifest

    args = parse_args(argv)
    W = load_script("exp3_arm_e_worker")
    W.refuse_malformed_test(args)
    if args.split == "test" and args.limit is not None:
        raise SystemExit("--limit is for val pipeline checks only")
    W3 = load_script("exp3_worker")
    CF = load_script("exp2b_cache_features")
    studies = pd.read_csv(args.studies, dtype=str)
    if args.limit is not None:
        studies = studies.iloc[: args.limit]
    _, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    real = T.realise(studies["study_id"].tolist(), seed=args.seed)
    real["subject_id"] = studies["subject_id"].tolist()
    args.out.mkdir(parents=True, exist_ok=True)
    real_path = args.out.parent / f"{args.out.name}.realised.csv"
    real.to_csv(real_path, index=False)
    real_sha = rr.sha256_file(real_path)
    raddino_dir = args.raddino_dir or enc.RADDINO_DIR
    config = {"split": args.split, "subset": "exp6_tta", "source": "raddino", "transform_tag": fc.transform_tag_for("raddino"),
              "precision": "fp16", "compute_precision": args.compute_precision, "manifest_sha256": manifest_sha,
              "format_version": fc.CACHE_FORMAT_VERSION, "what": fc.SOURCES["raddino"]["what"],
              "keys": "tta|<study_id> (Experiment 6 U6b)", "realised_sha256": real_sha, "tta": T.describe(args.seed),
              "weights_sha256": enc.RADDINO_SHA256["model.safetensors"], "revision": enc.RADDINO_REVISION,
              "processor": enc.raddino_processor_record(raddino_dir), "pool_grid": enc.POOL_GRID}
    meta_path = args.out / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("complete") and (meta.get("config") or {}).get("realised_sha256") == real_sha:
            print(json.dumps({"rows": meta["rows"], "already_complete": True}))
            return 0
    encoder = enc.RadDinoEncoder.build(raddino_dir, precision=args.compute_precision, device=args.device,
                                       verify_sha=not args.no_verify_weights)
    access = None
    if args.split == "test":
        from xraybench.evaluate import TEST_ACCESS_LOG, guard_split_access

        access = guard_split_access("test", args.test_run, args.reason, experiment="experiment6", analysis="feature_cache",
                                    model_id="RAD-DINO-TTA", config_hash=rr.sha256_file(Path(__file__)),
                                    inputs_sha256=real_sha, log_path=args.test_access_log or TEST_ACCESS_LOG)
    paths = W3._manifest_paths(args.manifest, args.split, args.manifest_sha256)
    t0 = time.time()
    check = [args.image_root / paths.loc[s, "relative_image_path"] for s in real["study_id"].tolist()[: args.check_n]]
    bit = E.check_raddino_bit_identity(check, raddino_dir)
    if not bit["ok"]:
        raise SystemExit(f"RAD-DINO array path is not bit-identical to the Exp 2b cache path: {bit}")
    Wr = W._test_writer_class() if args.split == "test" else fc.ArrayCacheWriter
    writer = Wr(args.out, real["key"].tolist(), real["subject_id"].tolist(), shapes={"raddino": fc.source_shape("raddino")},
                config=config)
    pending = writer.pending_rows()
    print(f"[exp6-tta] {args.split}: {len(real)} studies, {len(pending)} pending; bit check {bit['bit_identical']}/{bit['n']}",
          flush=True)

    class Rows(Dataset):
        def __init__(self):
            self.proc = None

        def __len__(self):
            return len(pending)

        def __getitem__(self, i):
            from xraybench import perturbations as pt

            if self.proc is None:
                self.proc = E.raddino_processor(raddino_dir)
            r = int(pending[i])
            row = real.iloc[r]
            img = pt.load_stored_gray(args.image_root / paths.loc[row["study_id"], "relative_image_path"])
            return r, E.raddino_array_tensor(T.apply(img, json.loads(row["params_json"])), self.proc)

    stats = {"pending_at_start": int(len(pending)), "written": 0}
    if len(pending):
        loader = DataLoader(Rows(), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        if torch.cuda.is_available() and args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        stats = CF.build_cache(writer, loader, encoder, "raddino", c2comp=False)
        if torch.cuda.is_available() and args.device.startswith("cuda"):
            stats["peak_vram"] = rr.peak_vram()
    meta = writer.finalize({"finished_utc": rr.utc_stamp(), "test_access_id": access, "last_run_stats": stats,
                            "bit_identity_check": bit, "code": {f: rr.sha256_file(REPO_ROOT / f) for f in (
                                "scripts/exp6_tta_cache.py", "xraybench/exp6_tta.py", "xraybench/exp3_arm_e.py",
                                "xraybench/encoders_2b.py", "xraybench/feature_cache_2b.py")},
                            "encoder": getattr(encoder, "info", None), "device": args.device,
                            "runtime_seconds": round(time.time() - t0, 1)})
    print(json.dumps({"rows": meta["rows"], "bit_identical": bit["bit_identical"],
                      "runtime_seconds": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
