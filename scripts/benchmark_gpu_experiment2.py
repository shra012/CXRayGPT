#!/usr/bin/env python3
"""Experiment 2 hardware benchmark: data loading, CNN train/infer throughput, VRAM.

(a) Dataloader throughput (img/s) of the locked-cohort train pipeline (JPEG decode,
    letterbox, resize, light affine, uint8 collation) at several image sizes and worker
    counts, on disjoint seeded random samples of train images (so reads are not served
    from the previous configuration's page cache). Optionally the uint8 memmap cache.
(b) DenseNet-121 / ConvNeXt-Tiny train-step and inference throughput and peak VRAM with
    AMP (fp16 + GradScaler, bf16) on synthetic GPU-resident uint8 batches (pure compute;
    isolates the GPU from the loader).
(c) Projected epoch time on the 87,765 train studies (+ one val pass over 11,218 studies)
    as max(loader time, GPU time) at the best measured worker count.

No LLM is loaded; free VRAM headroom (total - peak reserved) is reported per config.
Only train images are read; no test data is touched. Output: JSON (no MIMIC data).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from xraybench.data import (  # noqa: E402
    AugmentConfig,
    LockedCohortDataset,
    load_manifest,
    normalize_batch,
    worker_init_fn,
)
from xraybench.models_cnn import build_model  # noqa: E402

N_TRAIN = 87_765
N_VAL = 11_218


def bench_loader(frame, size, workers, n_images, offset, batch_size, cache_dir=None) -> dict:
    ds = LockedCohortDataset(
        "train", image_size=size, train=True, augment=AugmentConfig(), augment_seed=0,
        normalize=False, frame=frame, expected_sha256=frame.attrs.get("sha"), cache_dir=cache_dir,
    )
    rng = np.random.default_rng(1234)
    order = rng.permutation(len(ds))
    idx = order[offset : offset + n_images].tolist()
    loader = DataLoader(
        Subset(ds, idx), batch_size=batch_size, num_workers=workers, pin_memory=True,
        prefetch_factor=4 if workers else None, worker_init_fn=worker_init_fn, shuffle=False,
    )
    warm_batches = max(2, workers // 2)
    t_start, count = None, 0
    for i, batch in enumerate(loader):
        if i == warm_batches:
            t_start = time.time()
        elif i > warm_batches:
            count += batch["image"].shape[0]
    elapsed = time.time() - t_start
    return {"size": size, "workers": workers, "images_timed": count, "seconds": elapsed,
            "img_per_s": count / elapsed, "cache": ds.uses_cache}


def bench_gpu(model_name, size, batch_size, precision, steps, warmup, channels_last=True) -> dict:
    device = torch.device("cuda")
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    out = {"model": model_name, "size": size, "batch_size": batch_size, "precision": precision}
    try:
        model = build_model(model_name).to(device)
        if channels_last:
            model = model.to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
        crit = nn.BCEWithLogitsLoss()
        g = torch.Generator(device=device).manual_seed(0)
        xb = torch.randint(0, 256, (batch_size, 1, size, size), dtype=torch.uint8, device=device, generator=g)
        yb = (torch.rand(batch_size, 14, device=device, generator=g) > 0.8).float()

        def step():
            x = normalize_batch(xb)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=amp_dtype):
                logits = model(x)
            loss = crit(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        model.train()
        for _ in range(warmup):
            step()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
        dt = time.time() - t
        out["train_img_per_s"] = steps * batch_size / dt
        out["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        out["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        # inference at 2x batch
        model.eval()
        xi = torch.cat([xb, xb])
        with torch.no_grad():
            for _ in range(3):
                with torch.autocast("cuda", dtype=amp_dtype):
                    model(normalize_batch(xi).contiguous(memory_format=torch.channels_last))
            torch.cuda.synchronize()
            t = time.time()
            n_inf = max(5, steps // 2)
            for _ in range(n_inf):
                with torch.autocast("cuda", dtype=amp_dtype):
                    model(normalize_batch(xi).contiguous(memory_format=torch.channels_last))
            torch.cuda.synchronize()
        out["infer_img_per_s"] = n_inf * xi.shape[0] / (time.time() - t)
        out["peak_reserved_incl_infer_mib"] = torch.cuda.max_memory_reserved() / 2**20
        free, total = torch.cuda.mem_get_info()
        out["total_mib"] = total / 2**20
        out["headroom_mib"] = total / 2**20 - out["peak_reserved_incl_infer_mib"]
        out["status"] = "ok"
    except torch.cuda.OutOfMemoryError:
        out["status"] = "oom"
    return out


def bench_e2e(frame, model_name, size, batch_size, precision, workers, steps, warmup, offset, cache_dir=None) -> dict:
    """Real pipeline: JPEG loader (augmented train transform) + AMP train step on the GPU."""
    device = torch.device("cuda")
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    ds = LockedCohortDataset(
        "train", image_size=size, train=True, augment=AugmentConfig(), augment_seed=0,
        normalize=False, frame=frame, expected_sha256=frame.attrs.get("sha"), cache_dir=cache_dir,
    )
    order = np.random.default_rng(99).permutation(len(ds))
    n = (steps + warmup) * batch_size
    loader = DataLoader(
        Subset(ds, order[offset : offset + n].tolist()), batch_size=batch_size, num_workers=workers,
        pin_memory=True, prefetch_factor=4, worker_init_fn=worker_init_fn, drop_last=True,
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_model(model_name).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    crit = nn.BCEWithLogitsLoss()
    model.train()
    t0, timed, wait = None, 0, 0.0
    tw = time.time()
    for i, batch in enumerate(loader):
        if i == warmup:
            torch.cuda.synchronize()
            t0, wait = time.time(), 0.0
        wait += time.time() - tw
        x = normalize_batch(batch["image"].to(device, non_blocking=True)).contiguous(memory_format=torch.channels_last)
        y = batch["labels"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype):
            loss = crit(model(x).float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if i >= warmup:
            timed += y.shape[0]
        tw = time.time()
    torch.cuda.synchronize()
    dt = time.time() - t0
    return {"model": model_name, "size": size, "batch_size": batch_size, "precision": precision,
            "workers": workers, "images_timed": timed, "train_img_per_s": timed / dt,
            "data_wait_frac": wait / dt, "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "cache": ds.uses_cache}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[224, 512])
    p.add_argument("--workers", type=int, nargs="+", default=[4, 8, 12, 16])
    p.add_argument("--loader-images", type=int, default=2560)
    p.add_argument("--loader-batch", type=int, default=64)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--models", nargs="+", default=["densenet121", "convnext_tiny"])
    p.add_argument("--precisions", nargs="+", default=["fp16", "bf16"])
    p.add_argument("--batch-sizes", default="224:64,128;512:16,32", help="size:bs,bs;size:bs")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--skip-loader", action="store_true")
    p.add_argument("--skip-gpu", action="store_true")
    p.add_argument("--e2e", nargs="*", default=[], help="model:size:bs:precision end-to-end configs")
    p.add_argument("--e2e-workers", type=int, nargs="+", default=[8, 12, 16])
    p.add_argument("--e2e-steps", type=int, default=120)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / "experiment2" / "benchmark_results.json")
    args = p.parse_args(argv)

    results: dict = {"loader": [], "gpu": [], "projection": []}
    if args.out.exists():
        results.update(json.loads(args.out.read_text()))
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        results["hardware"] = {"gpu": prop.name, "vram_mib": prop.total_memory // 2**20,
                               "cpu_count": os.cpu_count(), "torch": torch.__version__, "cuda": torch.version.cuda}

    if not args.skip_loader:
        frame, sha = load_manifest()
        frame = frame[frame["split"] == "train"].reset_index(drop=True)
        frame.attrs["sha"] = sha
        results["loader"] = []
        offset = 0
        for size in args.sizes:
            for w in args.workers:
                r = bench_loader(frame, size, w, args.loader_images, offset, args.loader_batch, args.cache_dir)
                offset += args.loader_images
                results["loader"].append(r)
                print(f"[loader] size {size} workers {w} cache {r['cache']}: {r['img_per_s']:.0f} img/s", flush=True)
        args.out.write_text(json.dumps(results, indent=2))

    if not args.skip_gpu:
        bs_map = {int(k): [int(b) for b in v.split(",")] for k, v in (x.split(":") for x in args.batch_sizes.split(";"))}
        results["gpu"] = []
        for model in args.models:
            for size in args.sizes:
                for prec in args.precisions:
                    for bs in bs_map.get(size, [32]):
                        r = bench_gpu(model, size, bs, prec, args.steps, args.warmup)
                        gc.collect()
                        torch.cuda.empty_cache()
                        results["gpu"].append(r)
                        msg = (f"train {r['train_img_per_s']:.0f} img/s, infer {r['infer_img_per_s']:.0f} img/s, "
                               f"peak reserved {r['peak_reserved_incl_infer_mib']:.0f} MiB") if r["status"] == "ok" else "OOM"
                        print(f"[gpu] {model} {size} {prec} bs{bs}: {msg}", flush=True)
                        args.out.write_text(json.dumps(results, indent=2))

    if args.e2e:
        frame, sha = load_manifest()
        frame = frame[frame["split"] == "train"].reset_index(drop=True)
        frame.attrs["sha"] = sha
        results["e2e"] = []
        offset = 0
        for spec in args.e2e:
            model, size, bs, prec = spec.split(":")
            for w in args.e2e_workers:
                steps = args.e2e_steps if int(size) <= 320 else max(30, args.e2e_steps // 4)
                r = bench_e2e(frame, model, int(size), int(bs), prec, w, steps, 10, offset, args.cache_dir)
                offset += (steps + 10) * int(bs)
                gc.collect()
                torch.cuda.empty_cache()
                r["projected_train_epoch_min"] = N_TRAIN / r["train_img_per_s"] / 60
                results["e2e"].append(r)
                print(f"[e2e] {spec} workers {w}: {r['train_img_per_s']:.0f} img/s, data wait "
                      f"{100 * r['data_wait_frac']:.0f}%, epoch {r['projected_train_epoch_min']:.1f} min", flush=True)
                args.out.write_text(json.dumps(results, indent=2))

    # projection
    results["projection"] = []
    for g in results.get("gpu", []):
        if g.get("status") != "ok":
            continue
        loaders = [x for x in results.get("loader", []) if x["size"] == g["size"]]
        best_loader = max((x["img_per_s"] for x in loaders), default=float("inf"))
        train_rate = min(g["train_img_per_s"], best_loader)
        infer_rate = min(g["infer_img_per_s"], best_loader)
        results["projection"].append({
            "model": g["model"], "size": g["size"], "precision": g["precision"], "batch_size": g["batch_size"],
            "bound": "loader" if best_loader < g["train_img_per_s"] else "gpu",
            "train_epoch_min": N_TRAIN / train_rate / 60, "val_pass_min": N_VAL / infer_rate / 60,
            "epoch_plus_val_min": (N_TRAIN / train_rate + N_VAL / infer_rate) / 60,
        })
    args.out.write_text(json.dumps(results, indent=2))
    for r in results["projection"]:
        print(f"[proj] {r['model']} {r['size']} {r['precision']} bs{r['batch_size']}: "
              f"{r['epoch_plus_val_min']:.1f} min/epoch incl. val ({r['bound']}-bound)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
