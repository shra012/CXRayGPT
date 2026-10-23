#!/usr/bin/env python3
"""Cache frozen EVA ViT-g / BLIP-2 Q-Former features once per image (Experiment 2, Phase 2).

DESIGN.md section 2: ViT and Q-Former are frozen in every variant except C5, so their outputs
are computed once for train and val (the test cache only in Phase 7, section 9.2). Q-Former
outputs (32 x 768) are always cached; ``--kinds qformer vit`` also stores the
``ln_vision`` ViT tokens (257 x 1408, for C5; about 0.72 MB per image).

* Transform: deterministic upstream ``blip2_image_eval`` at 224 px (``--transform``; see
  ``xraybench.visual_backbone``). No augmentation, so a cached feature is a pure function of
  the stored image.
* Precision: ``fp16`` (upstream ``vit_precision: fp16``, fp16 autocast on CUDA) or ``fp32``.
* Storage: fp16 memmaps + ``index.csv`` (study order = locked-manifest order) + sha256 manifest
  under ``data/cache/`` (git-ignored). Resumable: rerun the same command after an interruption.
* Test split: refused unless ``--test-run --reason "..."``; the access is logged through
  ``xraybench.evaluate.guard_split_access`` and the cache goes to the separate test root.

Examples (env xrb-llm; run only when the GPU is free)::

  python scripts/cache_visual_features.py --split train --split val --kinds qformer
  python scripts/cache_visual_features.py --split train \\
      --study-list experiments/experiment2/subsets/generator_train_40pct.csv --kinds vit
  python scripts/cache_visual_features.py --split val --kinds vit

Directory per (split, subset, kinds): ``train``/``val`` hold Q-Former outputs; ViT-token builds
go to ``train__generator_train_40pct__vit`` and ``val__vit`` (they never overwrite each other).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from xraybench import visual_backbone as vb  # noqa: E402
from xraybench import visual_features as vf  # noqa: E402
from xraybench.data import (DEFAULT_IMAGE_ROOT, DEFAULT_MANIFEST, check_split_access,  # noqa: E402
                            load_manifest, load_study_list, restrict_to_studies, sha256_file)

SUBSET_CHECKSUMS = REPO_ROOT / "experiments" / "experiment2" / "subsets" / "checksums.sha256"


class ImageRows(Dataset):
    """(row, image tensor) for the pending cache rows; deterministic transform only."""

    def __init__(self, paths: Sequence[str], rows: Sequence[int], image_root, transform: str):
        self.paths, self.rows = list(paths), list(rows)
        self.image_root = Path(image_root)
        self.transform_name = transform
        self._tf = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        if self._tf is None:  # built lazily per worker
            self._tf = vb.build_image_transform(self.transform_name)
        r = self.rows[i]
        return r, self._tf(self.image_root / self.paths[r])


def build_cache(writer: vf.FeatureCacheWriter, paths: Sequence[str], image_root, *, encoder, transform: str,
                batch_size: int = 32, workers: int = 4, max_batches: Optional[int] = None,
                log_every: int = 50) -> Dict[str, object]:
    """Encode every pending row with ``encoder.encode(images, want_vit)`` and commit it."""
    pending = writer.pending_rows()
    stats = {"pending_at_start": int(len(pending)), "written": 0, "seconds": 0.0}
    if len(pending) == 0:
        return stats
    ds = ImageRows(paths, pending, image_root, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                        persistent_workers=False, pin_memory=torch.cuda.is_available())
    want_vit = "vit" in writer.kinds
    t0 = time.time()
    for b, (rows, images) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        out = encoder.encode(images, want_vit=want_vit)
        feats = {k: out[k].float().cpu().numpy() for k in writer.kinds}
        rows = rows.numpy()
        writer.write(rows, feats)
        writer.commit(rows)
        stats["written"] += len(rows)
        if b % log_every == 0:
            el = time.time() - t0
            print(f"  batch {b}: {stats['written']}/{len(pending)} images, {stats['written'] / max(el, 1e-9):.1f} img/s",
                  flush=True)
    stats["seconds"] = time.time() - t0
    stats["images_per_second"] = stats["written"] / max(stats["seconds"], 1e-9)
    return stats


def code_hashes() -> Dict[str, str]:
    files = [Path(__file__), REPO_ROOT / "xraybench" / "visual_backbone.py", REPO_ROOT / "xraybench" / "visual_features.py",
             REPO_ROOT / "xraybench" / "third_party" / "xraygpt" / "eva_vit.py",
             REPO_ROOT / "xraybench" / "third_party" / "xraygpt" / "qformer.py"]
    return {str(f.relative_to(REPO_ROOT)): sha256_file(f) for f in files}


def git_state() -> Dict[str, object]:
    from xraybench.evaluate import git_state as gs

    return gs()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", action="append", required=True, choices=("train", "val", "test"))
    p.add_argument("--study-list", type=Path, default=None,
                   help="frozen subset CSV (sha256 from subsets/checksums.sha256); restricts the rows")
    p.add_argument("--study-list-checksums", type=Path, default=SUBSET_CHECKSUMS)
    p.add_argument("--kinds", nargs="+", default=["qformer"], choices=sorted(vf.KINDS))
    p.add_argument("--transform", default=vb.DEFAULT_TRANSFORM, choices=vb.TRANSFORMS)
    p.add_argument("--precision", default="fp16", choices=("fp16", "fp32"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache-root", type=Path, default=None,
                   help=f"default {vf.DEFAULT_CACHE_ROOT} (train/val) or {vf.DEFAULT_TEST_CACHE_ROOT} (test)")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--manifest-sha256", default=None, help="tests only: expected manifest sha256 (default: the frozen hash)")
    p.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    p.add_argument("--eva-weights", type=Path, default=vb.EVA_VIT_G_PATH)
    p.add_argument("--qformer-weights", type=Path, default=vb.BLIP2_QFORMER_PATH)
    p.add_argument("--no-verify-weights", action="store_true", help="skip the sha256 check of the weights")
    p.add_argument("--max-batches", type=int, default=None, help="debug: stop early (cache stays incomplete)")
    p.add_argument("--test-run", action="store_true", help="Phase 7 only: allow split=test (logged)")
    p.add_argument("--reason", default=None, help="purpose of the test access (required with --test-run)")
    p.add_argument("--test-access-log", type=Path, default=None, help="tests only (default: the xraybench log)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available (use --device cpu --precision fp32 for CPU)")
    if args.device == "cpu" and args.precision == "fp16":
        raise SystemExit("fp16 ViT on CPU is not supported; use --precision fp32 (upstream vit_to_cpu)")
    encoder = None
    if "test" in args.split:
        from xraybench.evaluate import TEST_ACCESS_LOG, guard_split_access

        if not args.test_run or not (args.reason or "").strip():
            guard_split_access("test", args.test_run, args.reason)       # raises; nothing is logged
        # Phase 7: weights loaded and sha256-verified first, so a load failure cannot cost an access;
        # then the access is logged before any test row is read (DESIGN.md 9.2).
        encoder = vb.VisualBackbone.build(eva_path=args.eva_weights, qformer_path=args.qformer_weights,
                                          precision=args.precision, device=args.device,
                                          verify_sha=not args.no_verify_weights)
        guard_split_access("test", args.test_run, args.reason, model_id="exp2_visual_features",
                           experiment="experiment2", analysis="feature_cache",
                           log_path=args.test_access_log or TEST_ACCESS_LOG)
    subset = None
    if args.study_list is not None:
        ids, sha = load_study_list(args.study_list, checksums_path=args.study_list_checksums)
        subset = {"name": args.study_list.stem, "path": str(args.study_list.resolve().relative_to(REPO_ROOT))
                  if args.study_list.resolve().is_relative_to(REPO_ROOT) else str(args.study_list),
                  "sha256": sha, "study_ids": ids}
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    for split in args.split:
        check_split_access(split, allow_test=(split == "test" and args.test_run))
        rows = frame[frame["split"] == split].reset_index(drop=True)
        if subset is not None:
            rows = restrict_to_studies(rows, subset["study_ids"]).reset_index(drop=True)
        root = args.cache_root or (vf.DEFAULT_TEST_CACHE_ROOT if split == "test" else vf.DEFAULT_CACHE_ROOT)
        tag = vf.cache_tag(manifest_sha, args.transform, args.precision)
        directory = vf.split_dir(root, tag, split, subset["name"] if subset else None, with_vit="vit" in args.kinds)
        config = {"split": split, "subset": subset["name"] if subset else None,
                  "subset_sha256": subset["sha256"] if subset else None, "transform": args.transform,
                  "precision": args.precision, "manifest_sha256": manifest_sha, "image_size": vb.IMAGE_SIZE,
                  "eva_vit_g_sha256": vb.EVA_VIT_G_SHA256, "blip2_qformer_sha256": vb.BLIP2_QFORMER_SHA256,
                  "format_version": vf.CACHE_FORMAT_VERSION}
        writer = vf.FeatureCacheWriter(directory, rows["study_id"].tolist(), rows["subject_id"].tolist(),
                                       kinds=args.kinds, config=config)
        n_pending = len(writer.pending_rows())
        print(f"[cache] {split}{'/' + subset['name'] if subset else ''}: {len(rows)} studies, {n_pending} pending, "
              f"kinds={args.kinds} -> {directory}", flush=True)
        if n_pending and encoder is None:
            encoder = vb.VisualBackbone.build(eva_path=args.eva_weights, qformer_path=args.qformer_weights,
                                              precision=args.precision, device=args.device,
                                              verify_sha=not args.no_verify_weights)
        if torch.cuda.is_available() and args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        stats = build_cache(writer, rows["relative_image_path"].tolist(), args.image_root, encoder=encoder,
                            transform=args.transform, batch_size=args.batch_size, workers=args.workers,
                            max_batches=args.max_batches)
        if args.device.startswith("cuda") and torch.cuda.is_available():
            stats["peak_vram_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        if len(writer.pending_rows()):
            print(f"[cache] {split}: incomplete ({len(writer.pending_rows())} rows left); rerun to resume", flush=True)
            continue
        meta = writer.finalize({"finished_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                                "code": code_hashes() | git_state(), "last_run_stats": stats,
                                "backbone": encoder.info if encoder is not None else None,
                                "device": args.device, "batch_size": args.batch_size,
                                "torch": torch.__version__})
        print(f"[cache] {split}: complete; {json.dumps({k: meta['sha256'][k][:12] for k in meta['sha256']})}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
