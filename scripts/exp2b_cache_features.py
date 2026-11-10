#!/usr/bin/env python3
"""Experiment 2b step 2: cache frozen encoder tokens (RAD-DINO, BiomedCLIP-CXR, C2-comp) for train/val.

STEP2_DESIGN_DRAFT section 4. One forward per image, stored as fp16 memmaps under
``data/cache/exp2b_visual`` (git-ignored; layout of ``xraybench.feature_cache_2b``), resumable:
rerun the same command after an interruption.

| ``--encoder``    | tokens   | preprocessing (encoder-native)                                   |
|------------------|----------|------------------------------------------------------------------|
| ``raddino``      | 145x768  | RAD-DINO ``BitImageProcessor`` (shortest edge 518 bicubic, crop 518, mean/std 0.5307/0.2583); ``last_hidden_state`` -> CLS + 12x12 adaptive avg pool |
| ``biomedclipcxr``| 145x768  | open_clip 518 eval (shorter side 518 bicubic, crop, CLIP mean/std); layer -2 -> CLS + 12x12 pool |
| ``c2comp``       | 49x768   | P2 eval (letterbox 224, ImageNet mean/std); ConvNeXt-T stage-4 map of the C2-comp checkpoint (``--c2comp-run``) |

**Train and val only.** ``--split`` has no ``test`` choice: step 2 makes no test access. The
design caches the generator-train set (``--study-list .../generator_train_40pct.csv``) and full
val.

Examples (env xrb-llm; GPU; one GPU job at a time)::

  python scripts/exp2b_cache_features.py --encoder raddino --split val
  python scripts/exp2b_cache_features.py --encoder raddino --split train \\
      --study-list experiments/experiment2/subsets/generator_train_40pct.csv
  python scripts/exp2b_cache_features.py --encoder c2comp --c2comp-run experiments/experiment2b/runs/step2/c2comp_seed20261015 \\
      --split val
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from xraybench import encoders_2b as enc  # noqa: E402
from xraybench import feature_cache_2b as fc  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench.data import (DEFAULT_IMAGE_ROOT, DEFAULT_MANIFEST, check_split_access,  # noqa: E402
                            load_manifest, load_study_list, restrict_to_studies, sha256_file)

SUBSET_CHECKSUMS = REPO_ROOT / "experiments" / "experiment2" / "subsets" / "checksums.sha256"
ENCODERS = ("raddino", "biomedclipcxr", "c2comp")


class PathImages(Dataset):
    """(row, image tensor) for pending rows; the encoder's deterministic transform, built per worker."""

    def __init__(self, paths: Sequence[str], rows: Sequence[int], image_root, encoder: str, raddino_dir):
        self.paths, self.rows = list(paths), list(rows)
        self.image_root = Path(image_root)
        self.encoder, self.raddino_dir = encoder, raddino_dir
        self._tf = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        if self._tf is None:
            self._tf = (enc.build_raddino_transform(self.raddino_dir) if self.encoder == "raddino"
                        else enc.build_openclip518_transform())
        r = self.rows[i]
        return r, self._tf(self.image_root / self.paths[r])


def code_hashes() -> Dict[str, str]:
    files = [Path(__file__), REPO_ROOT / "xraybench" / "encoders_2b.py", REPO_ROOT / "xraybench" / "feature_cache_2b.py",
             REPO_ROOT / "xraybench" / "data.py"]
    return {str(f.relative_to(REPO_ROOT)): sha256_file(f) for f in files}


def build_encoder(args, c2):
    if args.encoder == "raddino":
        return enc.RadDinoEncoder.build(args.raddino_dir, precision=args.compute_precision, device=args.device,
                                        verify_sha=not args.no_verify_weights)
    if args.encoder == "biomedclipcxr":
        return enc.BiomedClipCxrEncoder.build(args.bclip_checkpoint, precision=args.compute_precision, device=args.device,
                                              verify_sha=not args.no_verify_weights)
    return enc.ConvNeXtStage4Encoder.build(c2["path"], expected_sha256=c2["sha256"], precision=args.compute_precision,
                                           device=args.device)


def make_loader(args, rows_frame, pending, split: str, manifest_sha: str):
    if args.encoder == "c2comp":
        from xraybench.data import LockedCohortDataset

        ds = LockedCohortDataset(split, image_size=224, normalize=False, manifest_path=args.manifest,
                                 image_root=args.image_root, expected_sha256=args.manifest_sha256,
                                 subset_study_ids=rows_frame["study_id"].astype(str).tolist())
        if [str(s) for s in ds.study_ids] != rows_frame["study_id"].astype(str).tolist():
            raise SystemExit("dataset order differs from the cache index")
        return DataLoader(Subset(ds, list(map(int, pending))), batch_size=args.batch_size, shuffle=False,
                          num_workers=args.workers, pin_memory=torch.cuda.is_available())
    ds = PathImages(rows_frame["relative_image_path"].tolist(), pending, args.image_root, args.encoder, args.raddino_dir)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                      pin_memory=torch.cuda.is_available())


def build_cache(writer: fc.ArrayCacheWriter, loader, encoder, source: str, *, c2comp: bool,
                max_batches: Optional[int] = None, log_every: int = 50) -> Dict[str, object]:
    pending_n = len(writer.pending_rows())
    stats = {"pending_at_start": int(pending_n), "written": 0, "seconds": 0.0}
    if pending_n == 0:
        return stats
    t0 = time.time()
    sums = np.zeros(2)
    max_abs = 0.0
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        if c2comp:
            from xraybench.data import normalize_batch

            rows = batch["index"].numpy()
            images = normalize_batch(batch["image"].to(next(encoder.parameters()).device))
        else:
            rows, images = batch
            rows = rows.numpy()
        feats = encoder.encode(images)[source].float().cpu().numpy()
        writer.write(rows, {source: feats})
        writer.commit(rows)
        stats["written"] += len(rows)
        sums += (float(feats.mean()) * len(rows), float((feats ** 2).mean()) * len(rows))
        max_abs = max(max_abs, float(np.abs(feats).max()))
        if b % log_every == 0:
            el = time.time() - t0
            print(f"  batch {b}: {stats['written']}/{pending_n} images, {stats['written'] / max(el, 1e-9):.1f} img/s",
                  flush=True)
    stats["seconds"] = time.time() - t0
    stats["images_per_second"] = stats["written"] / max(stats["seconds"], 1e-9)
    if stats["written"]:
        mean = sums[0] / stats["written"]
        stats["feature_stats_this_run"] = {"mean": mean, "rms": float(np.sqrt(sums[1] / stats["written"])),
                                           "max_abs": max_abs}
    return stats


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", required=True, choices=ENCODERS)
    p.add_argument("--split", action="append", required=True, choices=("train", "val"))
    p.add_argument("--study-list", type=Path, default=None)
    p.add_argument("--study-list-checksums", type=Path, default=SUBSET_CHECKSUMS)
    p.add_argument("--c2comp-run", type=Path, default=None, help="--encoder c2comp: finished C2-comp run directory")
    p.add_argument("--raddino-dir", type=Path, default=enc.RADDINO_DIR)
    p.add_argument("--bclip-checkpoint", type=Path, default=enc.BCLIPCXR_CKPT)
    p.add_argument("--compute-precision", default=None, choices=("fp16", "bf16", "fp32"),
                   help="autocast dtype on CUDA (default fp16 for the ViTs, fp32 for C2-comp); storage is always fp16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache-root", type=Path, default=None, help=f"default {fc.DEFAULT_CACHE_ROOT}")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--manifest-sha256", default=None, help="tests only")
    p.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    p.add_argument("--no-verify-weights", action="store_true")
    p.add_argument("--max-batches", type=int, default=None, help="debug: stop early (cache stays incomplete)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available (use --device cpu for tests)")
    if args.compute_precision is None:
        args.compute_precision = "fp32" if args.encoder == "c2comp" else "fp16"
    c2 = None
    if args.encoder == "c2comp":
        if args.c2comp_run is None:
            raise SystemExit("--encoder c2comp needs --c2comp-run")
        rec = json.loads((args.c2comp_run / "run_record.json").read_text())
        if not rec.get("finished_utc") or rec.get("variant") != "C2-comp":
            raise SystemExit(f"{args.c2comp_run} is not a finished C2-comp run")
        ck = Path(rec["checkpoint"]["path"])
        c2 = {"run_id": rec["run_id"], "path": str(ck if ck.is_absolute() else REPO_ROOT / ck),
              "sha256": rec["checkpoint"]["sha256"]}
    elif args.c2comp_run is not None:
        raise SystemExit("--c2comp-run applies to --encoder c2comp only")
    subset = None
    if args.study_list is not None:
        ids, sha = load_study_list(args.study_list, checksums_path=args.study_list_checksums)
        subset = {"name": args.study_list.stem, "path": rr.repo_rel(args.study_list), "sha256": sha, "study_ids": ids}
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    source = args.encoder
    tag = fc.cache_tag(manifest_sha, fc.transform_tag_for(source, c2["sha256"] if c2 else None), "fp16")
    root = args.cache_root or fc.DEFAULT_CACHE_ROOT
    encoder = None
    for split in args.split:
        check_split_access(split, allow_test=False)
        rows = frame[frame["split"] == split].reset_index(drop=True)
        if subset is not None:
            rows = restrict_to_studies(rows, subset["study_ids"]).reset_index(drop=True)
        directory = fc.split_dir(root, tag, split, subset["name"] if subset else None)
        config = {"split": split, "subset": subset["name"] if subset else None,
                  "subset_sha256": subset["sha256"] if subset else None, "source": source,
                  "transform_tag": fc.transform_tag_for(source, c2["sha256"] if c2 else None), "precision": "fp16",
                  "compute_precision": args.compute_precision, "manifest_sha256": manifest_sha,
                  "format_version": fc.CACHE_FORMAT_VERSION, "what": fc.SOURCES[source]["what"]}
        if source == "raddino":
            config.update({"weights_sha256": enc.RADDINO_SHA256["model.safetensors"], "revision": enc.RADDINO_REVISION,
                           "processor": enc.raddino_processor_record(args.raddino_dir), "pool_grid": enc.POOL_GRID})
        elif source == "biomedclipcxr":
            config.update({"weights_sha256": enc.BCLIPCXR_SHA256, "select_layer": enc.BCLIPCXR_SELECT_LAYER,
                           "pool_grid": enc.POOL_GRID})
        else:
            config.update({"checkpoint_sha256": c2["sha256"], "c2comp_run_id": c2["run_id"], "image_size": 224})
        writer = fc.ArrayCacheWriter(directory, rows["study_id"].astype(str).tolist(),
                                     rows["subject_id"].astype(str).tolist(),
                                     shapes={source: fc.source_shape(source)}, config=config)
        pending = writer.pending_rows()
        print(f"[cache] {source} {split}{'/' + subset['name'] if subset else ''}: {len(rows)} studies, "
              f"{len(pending)} pending -> {directory}", flush=True)
        if len(pending) and encoder is None:
            encoder = build_encoder(args, c2)
        if torch.cuda.is_available() and args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        stats = {"pending_at_start": 0, "written": 0}
        if len(pending):
            loader = make_loader(args, rows, pending, split, manifest_sha)
            stats = build_cache(writer, loader, encoder, source, c2comp=source == "c2comp",
                                max_batches=args.max_batches)
        if args.device.startswith("cuda") and torch.cuda.is_available():
            stats["peak_vram"] = rr.peak_vram()
        if len(writer.pending_rows()):
            print(f"[cache] {split}: incomplete ({len(writer.pending_rows())} rows left); rerun to resume", flush=True)
            continue
        meta = writer.finalize({"finished_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                                "code": code_hashes() | rr.git_info([]), "last_run_stats": stats,
                                "encoder": encoder.info if encoder is not None else None, "device": args.device,
                                "batch_size": args.batch_size, "torch": torch.__version__})
        print(f"[cache] {split}: complete; {json.dumps({k: v[:12] for k, v in meta['sha256'].items()})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
