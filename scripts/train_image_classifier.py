#!/usr/bin/env python3
"""Train an ImageNet-pretrained CNN (DenseNet-121 / ConvNeXt-Tiny) on the locked cohort.

Protocol (experiments/experiment1/EVALUATION_PROTOCOL.md, FROZEN):
  * trains on split='train' only; tunes / selects checkpoints / early-stops on split='val'
    only, using the primary endpoint (macro-AUROC over the 9 primary labels);
  * never constructs a test dataset and has no option to do so;
  * writes per-study val predictions of the selected epoch in the harness format
    (study_id, subject_id, split, model_id, seed, prob_<label> x 14) and a run record
    (commit, dirty flag, manifest/protocol SHA-256, seeds, hardware, precision, batch and
    image size, preprocessing, optimiser, per-epoch history, checkpoint SHA-256).

Outputs go to experiments/experiment2/runs/<run_id>/ (git-ignored: MIMIC-derived).

Example:
  python scripts/train_image_classifier.py --model densenet121 --image-size 224 \
      --epochs 1 --train-fraction 0.1 --seed 20261015
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from sklearn.metrics import roc_auc_score  # noqa: E402

from xraybench import PROTOCOL_PATH, PROTOCOL_SHA256  # noqa: E402
from xraybench.data import (  # noqa: E402
    LABELS,
    PRIMARY_LABELS,
    PROB_COLUMNS,
    AugmentConfig,
    EpochSampler,
    LockedCohortDataset,
    StudyListError,
    load_study_list,
    loader_generator,
    normalize_batch,
    seed_everything,
    sha256_file,
    worker_init_fn,
)
from xraybench.models_cnn import build_model, count_parameters, weights_record  # noqa: E402

DEFAULT_RUNS_DIR = REPO_ROOT / "experiments" / "experiment2" / "runs"
DEFAULT_SUBSET_CHECKSUMS = REPO_ROOT / "experiments" / "experiment2" / "subsets" / "checksums.sha256"
DEFAULTS = {  # per-architecture optimiser defaults (AdamW)
    "densenet121": {"lr": 1e-4, "weight_decay": 1e-5},
    "convnext_tiny": {"lr": 1e-4, "weight_decay": 0.05},
}
PRECISIONS = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(DEFAULTS), required=True)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=None, help="default: 2 x batch size")
    p.add_argument("--epochs", type=int, default=10, help="maximum epochs")
    p.add_argument("--patience", type=int, default=3, help="early stopping on val macro-AUROC-9")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--warmup-frac", type=float, default=0.05, help="linear warm-up fraction of all steps")
    p.add_argument("--precision", choices=sorted(PRECISIONS), default="fp16")
    p.add_argument("--seed", type=int, default=20261015)
    p.add_argument("--train-fraction", type=float, default=1.0, help="patient-level train subsample (smoke)")
    p.add_argument("--subset-seed", type=int, default=20261015)
    p.add_argument("--train-study-list", type=Path, default=None,
                   help="restrict TRAIN rows to the study_ids of this frozen subset CSV (e.g. "
                        "experiments/experiment2/subsets/generator_train_40pct.csv); its SHA-256 must match "
                        "--study-list-checksums and every listed study must be in locked train")
    p.add_argument("--study-list-checksums", type=Path, default=DEFAULT_SUBSET_CHECKSUMS,
                   help="sha256sum-style file that lists the study-list CSV by basename")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--cache-dir", type=Path, default=None, help="use the uint8 memmap cache if present")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--deterministic", action="store_true", help="cudnn deterministic (slower)")
    p.add_argument("--max-train-steps", type=int, default=None, help="debug: cap steps per epoch")
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p.add_argument("--run-id", default=None)
    p.add_argument("--save-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--purpose", default="training", help="free text stored in the run record")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- helpers


def git_info() -> dict:
    def run(*cmd):
        return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()

    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                            capture_output=True, text=True).stdout  # unstripped: "XY path" per line
    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "dirty": bool(status.strip()),
        "dirty_paths": [line[3:] for line in status.splitlines() if line.strip()],
        "script_sha256": sha256_file(__file__),
    }


def hardware_info() -> dict:
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        info.update(gpu=prop.name, gpu_vram_mib=prop.total_memory // 2**20)
        try:
            info["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True,
            ).stdout.strip()
        except OSError:
            info["driver"] = None
    return info


def macro_auroc(y: np.ndarray, p: np.ndarray) -> dict:
    per = {}
    for j, name in enumerate(LABELS):
        yj = y[:, j]
        per[name] = float(roc_auc_score(yj, p[:, j])) if 0 < yj.sum() < len(yj) else float("nan")
    prim = [per[n] for n in PRIMARY_LABELS]
    allv = [v for v in per.values() if not math.isnan(v)]
    return {
        "macro_auroc_9": float(np.mean(prim)) if not any(math.isnan(v) for v in prim) else float("nan"),
        "macro_auroc_14": float(np.mean(allv)) if allv else float("nan"),
        "per_label_auroc": per,
    }


def load_train_study_list(args) -> dict | None:
    """Verify (SHA-256 vs the checksums file) and read ``--train-study-list``; None if unset."""
    if args.train_study_list is None:
        return None
    if args.train_fraction < 1:
        raise SystemExit("--train-study-list and --train-fraction < 1 are mutually exclusive")
    path = Path(args.train_study_list).resolve()
    try:
        ids, sha = load_study_list(path, checksums_path=args.study_list_checksums)
    except (StudyListError, OSError) as exc:
        raise SystemExit(f"--train-study-list refused: {exc}") from exc
    return {"path": _repo_rel(path), "sha256": sha, "study_ids": ids,
            "checksums_file": _repo_rel(Path(args.study_list_checksums).resolve())}


def _repo_rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def subset_record(args, study_list: dict | None, train_ds) -> dict:
    """Run-record entry describing which train rows were used."""
    if study_list is not None:
        if len(train_ds) != len(study_list["study_ids"]):
            raise SystemExit("study list and train dataset sizes disagree")
        return {"type": "study_list", "path": study_list["path"], "sha256": study_list["sha256"],
                "checksums_file": study_list["checksums_file"], "n_studies": len(train_ds),
                "n_patients": len(set(train_ds.subject_ids)), "unit": "study_id"}
    return {"type": "patient_fraction" if args.train_fraction < 1 else "full_locked_train",
            "train_fraction": args.train_fraction, "subset_seed": args.subset_seed, "unit": "patient"}


def lr_lambda_factory(total_steps: int, warmup_steps: int):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return fn


def make_loader(ds, *, batch_size, shuffle, seed, workers, drop_last):
    sampler = EpochSampler(len(ds), shuffle=shuffle, seed=seed)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        worker_init_fn=worker_init_fn,
        generator=loader_generator(seed),
    )
    return loader, sampler


@torch.no_grad()
def predict(model, loader, device, amp_dtype, channels_last) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    model.eval()
    probs, labels, idx = [], [], []
    loss_sum, n = 0.0, 0
    crit = nn.BCEWithLogitsLoss(reduction="sum")
    for batch in loader:
        x = normalize_batch(batch["image"].to(device, non_blocking=True))
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        y = batch["labels"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        logits = logits.float()
        loss_sum += crit(logits, y).item()
        n += y.numel()
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(batch["labels"].numpy())
        idx.append(batch["index"].numpy())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(idx), loss_sum / max(1, n)


def write_predictions(path: Path, ds: LockedCohortDataset, idx, probs, model_id: str, seed: int) -> None:
    import pandas as pd

    order = np.argsort(idx)
    idx, probs = idx[order], probs[order]
    frame = pd.DataFrame(
        {
            "study_id": [ds.study_ids[i] for i in idx],
            "subject_id": [ds.subject_ids[i] for i in idx],
            "split": ds.split,
            "model_id": model_id,
            "seed": seed,
        }
    )
    for j, col in enumerate(PROB_COLUMNS):
        frame[col] = probs[:, j].astype(np.float64)
    frame.to_csv(path, index=False, float_format="%.6g")


# ----------------------------------------------------------------------------- main


def main(argv=None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    device = torch.device("cuda")
    lr = args.lr if args.lr is not None else DEFAULTS[args.model]["lr"]
    wd = args.weight_decay if args.weight_decay is not None else DEFAULTS[args.model]["weight_decay"]
    eval_bs = args.eval_batch_size or 2 * args.batch_size
    amp_dtype = PRECISIONS[args.precision]
    model_id = f"{args.model}_{args.image_size}"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = args.run_id or f"{model_id}_seed{args.seed}_{stamp}"
    run_dir = args.runs_dir / run_id
    if run_dir.exists():
        raise SystemExit(f"run directory already exists: {run_dir}")
    study_list = load_train_study_list(args)  # checksum verified before any data is read

    if sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise SystemExit("EVALUATION_PROTOCOL.md does not match its frozen SHA-256")

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = not args.deterministic
    torch.backends.cudnn.deterministic = args.deterministic
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    augment = None if args.no_augment else AugmentConfig()
    try:
        train_ds = LockedCohortDataset(
            "train", image_size=args.image_size, train=not args.no_augment, augment=augment,
            augment_seed=args.seed, normalize=False, cache_dir=args.cache_dir,
            subset_fraction=args.train_fraction if args.train_fraction < 1 else None,
            subset_seed=args.subset_seed,
            subset_study_ids=study_list["study_ids"] if study_list else None,
        )
    except StudyListError as exc:  # a listed study is not in locked train
        raise SystemExit(f"--train-study-list refused: {exc}") from exc
    val_ds = LockedCohortDataset(
        "val", image_size=args.image_size, normalize=False, return_ids=False, cache_dir=args.cache_dir
    )
    assert train_ds.split == "train" and val_ds.split == "val"  # no test access in this script
    subset_info = subset_record(args, study_list, train_ds)
    run_dir.mkdir(parents=True, exist_ok=False)
    train_loader, train_sampler = make_loader(
        train_ds, batch_size=args.batch_size, shuffle=True, seed=args.seed, workers=args.workers, drop_last=True
    )
    val_loader, _ = make_loader(
        val_ds, batch_size=eval_bs, shuffle=False, seed=args.seed, workers=args.workers, drop_last=False
    )

    model = build_model(args.model).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps_per_epoch = len(train_loader) if args.max_train_steps is None else min(len(train_loader), args.max_train_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup = int(args.warmup_frac * total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_factory(total_steps, warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype is torch.float16)
    criterion = nn.BCEWithLogitsLoss()

    record = {
        "run_id": run_id,
        "purpose": args.purpose,
        "created_utc": stamp,
        "experiment": "experiment2",
        "model_id": model_id,
        "model": weights_record(args.model) | {"parameters": count_parameters(model)},
        "code": git_info(),
        "manifest_sha256": train_ds.manifest_sha256,
        "protocol_sha256": PROTOCOL_SHA256,
        "seed": args.seed,
        "dataloader_seed": args.seed,
        "augment_seed": args.seed,
        "subset": subset_info,
        "hardware": hardware_info(),
        "precision": args.precision,
        "channels_last": args.channels_last,
        "cudnn_benchmark": not args.deterministic,
        "batch_size": args.batch_size,
        "eval_batch_size": eval_bs,
        "image_size": args.image_size,
        "workers": args.workers,
        "data": {"train": train_ds.describe(), "val": val_ds.describe()},
        "optimizer": {"name": "AdamW", "lr": lr, "weight_decay": wd, "betas": [0.9, 0.999]},
        "schedule": {"type": "linear_warmup_cosine", "warmup_steps": warmup, "total_steps": total_steps},
        "loss": "BCEWithLogits (mean, no pos_weight)",
        "selection": {"split": "val", "metric": "macro_auroc_9", "labels": list(PRIMARY_LABELS),
                      "patience": args.patience, "max_epochs": args.epochs},
        "test_inference": False,
        "history": [],
    }
    (run_dir / "run_record.json").write_text(json.dumps(record, indent=2))
    print(f"[run] {run_id}: train {len(train_ds)} studies, val {len(val_ds)} studies, "
          f"{steps_per_epoch} steps/epoch, cache={train_ds.uses_cache}", flush=True)

    best, best_epoch, bad_epochs = -1.0, None, 0
    ckpt_path = run_dir / "best.pt"
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        t0, seen, loss_sum, data_wait = time.time(), 0, 0.0, 0.0
        tw = time.time()
        for step, batch in enumerate(train_loader):
            if args.max_train_steps is not None and step >= args.max_train_steps:
                break
            data_wait += time.time() - tw
            x = normalize_batch(batch["image"].to(device, non_blocking=True))
            if args.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            y = batch["labels"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x)
            loss = criterion(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * y.shape[0]
            seen += y.shape[0]
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)
            tw = time.time()
        torch.cuda.synchronize()
        train_time = time.time() - t0
        tv = time.time()
        probs, labels, idx, val_loss = predict(model, val_loader, device, amp_dtype, args.channels_last)
        val_time = time.time() - tv
        metrics = macro_auroc(labels, probs)
        entry = {
            "epoch": epoch,
            "train_loss": loss_sum / max(1, seen),
            "train_images": seen,
            "train_seconds": train_time,
            "train_img_per_s": seen / train_time,
            "train_data_wait_seconds": data_wait,
            "val_loss": val_loss,
            "val_seconds": val_time,
            "val_img_per_s": len(val_ds) / val_time,
            "lr_end": scheduler.get_last_lr()[0],
            **metrics,
        }
        record["history"].append(entry)
        print(f"[epoch {epoch}] train_loss {entry['train_loss']:.4f} val_loss {val_loss:.4f} "
              f"val macro-AUROC-9 {metrics['macro_auroc_9']:.4f} (14: {metrics['macro_auroc_14']:.4f}) "
              f"train {seen / train_time:.0f} img/s, val {entry['val_img_per_s']:.0f} img/s", flush=True)
        if metrics["macro_auroc_9"] > best:
            best, best_epoch, bad_epochs = metrics["macro_auroc_9"], epoch, 0
            write_predictions(run_dir / "val_predictions.csv", val_ds, idx, probs, model_id, args.seed)
            if args.save_checkpoint:
                torch.save({"model": model.state_dict(), "model_id": model_id, "epoch": epoch,
                            "run_id": run_id, "labels": list(LABELS)}, ckpt_path)
        else:
            bad_epochs += 1
        record["peak_vram_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        record["peak_vram_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        (run_dir / "run_record.json").write_text(json.dumps(record, indent=2))
        if bad_epochs >= args.patience:
            print(f"[early stop] no val improvement for {args.patience} epochs", flush=True)
            break

    record["best"] = {"epoch": best_epoch, "val_macro_auroc_9": best}
    record["val_predictions"] = {
        "path": str((run_dir / "val_predictions.csv").relative_to(REPO_ROOT)),
        "sha256": sha256_file(run_dir / "val_predictions.csv"),
        "columns": ["study_id", "subject_id", "split", "model_id", "seed", *PROB_COLUMNS],
    }
    if args.save_checkpoint and ckpt_path.exists():
        record["checkpoint"] = {"path": str(ckpt_path.relative_to(REPO_ROOT)), "sha256": sha256_file(ckpt_path)}
    record["finished_utc"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (run_dir / "run_record.json").write_text(json.dumps(record, indent=2))
    with open(args.runs_dir / "runs.jsonl", "a") as fh:
        fh.write(json.dumps({k: v for k, v in record.items() if k != "history"} | {"epochs_run": len(record["history"])}) + "\n")
    print(f"[done] best epoch {best_epoch}, val macro-AUROC-9 {best:.4f}; record {run_dir / 'run_record.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
