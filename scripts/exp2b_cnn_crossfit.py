#!/usr/bin/env python3
"""Experiment 2b step 1: ConvNeXt-T (C2) cross-fitted injected labels ("C2-lab").

Pre-registration: ``experiments/experiment2b/DESIGN.md`` sections 2 and 6. VAL ONLY: no
subcommand reads the test split (every dataset here is ``train`` or ``val``; the
``xraybench`` split guard stays on).

Subcommands
-----------
``train-fold``        one fold model: C2 settings (P2) on locked train MINUS every study of the
                      fold-k generator patients (``cached_classifiers.crossfit_partitions``), a
                      fixed number of epochs (4; no early stopping, no val selection) under the
                      10-epoch P2 cosine horizon; then full-val predictions -> P1 params (fold
                      binarisation, as the C4-lab folds), fold-k generator predictions and
                      ``fold_labels.csv``.
``assemble-labels``   the 5 fold runs + the existing full C2 run (frozen Exp 2 val predictions and
                      ``params_val.json``) -> a label set in the C4-lab format (crossfit_train +
                      val + params + ``label_manifest.json``) that ``train_generator.py`` /
                      ``generate_reports.py`` read unchanged (their leakage guards apply).
``label-quality``     D1: binary OOF / val label quality vs the manifest U-Zero labels, OOF AUROC
                      from the fold probabilities, agreement between label sources (aggregates).
``copy-diagnostics``  D2: CheXbert labels of generated reports vs the labels injected in their
                      prompts (aggregates).

Outputs are git-ignored run directories; JSON summaries hold aggregates only. Nothing here
prints report text or row-level data.

Example (base env, GPU)::

  python scripts/exp2b_cnn_crossfit.py train-fold --fold 1 --seed 20261015 \\
      --runs-dir experiments/experiment2b/runs --run-id c2lab_seed20261015_fold1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from xraybench import LABEL_COLUMNS, LABELS, PRIMARY_LABELS, PROTOCOL_PATH, PROTOCOL_SHA256  # noqa: E402
from xraybench import cached_classifiers as cc  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench.data import DEFAULT_IMAGE_ROOT, DEFAULT_MANIFEST, PROB_COLUMNS, load_manifest, load_study_list  # noqa: E402

SUBSETS = REPO_ROOT / "experiments" / "experiment2" / "subsets"
GENERATOR_CSV = SUBSETS / "generator_train_40pct.csv"
VAL_SUBSET = SUBSETS / "val_selection_subset.csv"
CHECKSUMS = SUBSETS / "checksums.sha256"
E2B_RUNS = REPO_ROOT / "experiments" / "experiment2b" / "runs"
VARIANT = "C2-lab"
FIXED_EPOCHS = 4          # DESIGN.md 2.1: median C2 best epoch index 3 (0-based) -> 4 completed epochs
SCHEDULE_EPOCHS = 10      # P2 maximum epochs = cosine horizon of C2
C2_MODEL = "convnext_tiny"
MODULE_FILES = [Path(__file__), REPO_ROOT / "scripts" / "train_image_classifier.py",
                REPO_ROOT / "xraybench" / "cached_classifiers.py", REPO_ROOT / "xraybench" / "data.py",
                REPO_ROOT / "xraybench" / "models_cnn.py", REPO_ROOT / "xraybench" / "run_records.py"]


class LabelSetError(RuntimeError):
    pass


# ------------------------------------------------------------------ data
def load_generator_subset(path: Path = GENERATOR_CSV, checksums: Path = CHECKSUMS):
    """study_id, subject_id, cv_fold of the frozen generator set (sha256-verified first)."""
    _, sha = load_study_list(path, checksums_path=checksums)
    df = pd.read_csv(path, usecols=["study_id", "subject_id", "cv_fold"],
                     dtype={"study_id": "string", "subject_id": "string"})
    return df, sha


def manifest_labels(frame: pd.DataFrame, study_ids: Sequence[str]) -> np.ndarray:
    """U-Zero manifest labels (LABELS order) of the given studies."""
    f = frame.assign(study_id=frame["study_id"].astype(str)).set_index("study_id")
    return f.loc[[str(s) for s in study_ids], list(LABEL_COLUMNS)].to_numpy(dtype=np.int8)


# ------------------------------------------------------------------ train-fold
def run_train_fold(args) -> Path:
    import torch
    from torch import nn

    import train_image_classifier as tic
    from xraybench.data import AugmentConfig, LockedCohortDataset, normalize_batch, seed_everything
    from xraybench.models_cnn import build_model, count_parameters, weights_record

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    if rr.sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise SystemExit("EVALUATION_PROTOCOL.md does not match its frozen SHA-256")
    if args.fixed_epochs < 1 or args.fixed_epochs > args.schedule_epochs:
        raise SystemExit("--fixed-epochs must be in [1, --schedule-epochs]")
    k, seed = int(args.fold), int(args.seed)
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    locked_train = frame[frame["split"] == "train"]
    gen_df, gen_sha = load_generator_subset(args.generator_csv, args.checksums)
    parts = cc.crossfit_partitions(locked_train, gen_df)
    train_ids, predict_ids = parts[k]["train_study_ids"], parts[k]["predict_study_ids"]
    model_id = f"{VARIANT}-fold{k}"
    run_id = args.run_id or f"c2lab_seed{seed}_fold{k}_{rr.utc_stamp()}"
    run_dir = Path(args.runs_dir) / run_id
    if run_dir.exists():
        raise SystemExit(f"run directory already exists: {run_dir}")

    seed_everything(seed)
    cuda = args.device.startswith("cuda")
    if cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ds_kw = dict(image_size=args.image_size, normalize=False, manifest_path=args.manifest,
                 image_root=args.image_root, expected_sha256=args.manifest_sha256, cache_dir=args.cache_dir)
    train_ds = LockedCohortDataset("train", train=True, augment=AugmentConfig(), augment_seed=seed,
                                   subset_study_ids=train_ids, **ds_kw)
    val_ds = LockedCohortDataset("val", **ds_kw)
    pred_ds = LockedCohortDataset("train", subset_study_ids=predict_ids, **ds_kw)
    assert train_ds.split == "train" and val_ds.split == "val" and pred_ds.split == "train"
    fold_patients = set(gen_df.loc[gen_df["cv_fold"].astype(int) == k, "subject_id"].astype(str))
    if set(map(str, train_ds.subject_ids)) & fold_patients:
        raise SystemExit(f"fold {k}: a fold patient is in the training set")       # belt and braces
    if set(map(str, pred_ds.subject_ids)) - fold_patients:
        raise SystemExit(f"fold {k}: a prediction study is outside fold {k}")

    workers = args.workers
    train_loader, train_sampler = tic.make_loader(train_ds, batch_size=args.batch_size, shuffle=True, seed=seed,
                                                  workers=workers, drop_last=True)
    eval_bs = args.eval_batch_size or 2 * args.batch_size
    val_loader, _ = tic.make_loader(val_ds, batch_size=eval_bs, shuffle=False, seed=seed, workers=workers,
                                    drop_last=False)
    pred_loader, _ = tic.make_loader(pred_ds, batch_size=eval_bs, shuffle=False, seed=seed, workers=workers,
                                     drop_last=False)
    device = torch.device(args.device)
    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    channels_last = cuda
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    lr = tic.DEFAULTS[args.model]["lr"]
    wd = tic.DEFAULTS[args.model]["weight_decay"]
    amp_dtype = tic.PRECISIONS[args.precision] if cuda else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps_per_epoch = len(train_loader) if args.max_train_steps is None else min(len(train_loader), args.max_train_steps)
    total_steps = steps_per_epoch * args.schedule_epochs
    warmup = int(args.warmup_frac * total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, tic.lr_lambda_factory(total_steps, warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and amp_dtype is torch.float16)
    criterion = nn.BCEWithLogitsLoss()

    run_dir.mkdir(parents=True)
    record = {
        "run_id": run_id, "purpose": args.purpose, "created_utc": rr.utc_stamp(), "experiment": "experiment2b",
        "step": "step1", "model_id": model_id, "variant": VARIANT, "fold": k, "seed": seed,
        "dataloader_seed": seed, "augment_seed": seed,
        "model": weights_record(args.model) | {"parameters": count_parameters(model), "pretrained": not args.no_pretrained},
        "code": rr.git_info(MODULE_FILES), "manifest_sha256": manifest_sha, "protocol_sha256": PROTOCOL_SHA256,
        "subset": {"type": "locked_train_minus_fold", "fold": k, "generator_csv": rr.repo_rel(args.generator_csv),
                   "generator_csv_sha256": gen_sha, "n_excluded_patients": parts[k]["n_excluded_patients"],
                   "n_train_studies": len(train_ds), "n_train_patients": len(set(train_ds.subject_ids)),
                   "n_predict_studies": len(pred_ds), "disjoint_patients_checked": True},
        "hardware": rr.hardware_info(), "device": args.device, "precision": args.precision,
        "channels_last": channels_last, "batch_size": args.batch_size, "eval_batch_size": eval_bs,
        "image_size": args.image_size, "workers": workers,
        "data": {"train": train_ds.describe(), "val": val_ds.describe(), "predict": pred_ds.describe()},
        "optimizer": {"name": "AdamW", "lr": lr, "weight_decay": wd, "betas": [0.9, 0.999]},
        "schedule": {"type": "linear_warmup_cosine", "horizon_epochs": args.schedule_epochs, "warmup_steps": warmup,
                     "total_steps": total_steps, "steps_per_epoch": steps_per_epoch},
        "loss": "BCEWithLogits (mean, no pos_weight)",
        "selection": {"rule": "fixed epoch count; no early stopping; no val-based selection",
                      "fixed_epochs": args.fixed_epochs,
                      "basis": "median C2 best epoch index 3 (Phase 1 seeds 3, 2, 3; 0-based) = 4 epochs"},
        "calibration": "temperature (P1), fit on full val of this fold model; thresholds F1-max on calibrated val",
        "test_inference": False, "history": [],
    }
    rr.write_record(run_dir / "run_record.json", record)
    print(f"[run] {run_id}: fold {k}, train {len(train_ds)} studies, predict {len(pred_ds)}, val {len(val_ds)}; "
          f"{steps_per_epoch} steps/epoch x {args.fixed_epochs} epochs (horizon {args.schedule_epochs})", flush=True)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(args.fixed_epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        t0, seen, loss_sum = time.time(), 0, 0.0
        for step, batch in enumerate(train_loader):
            if args.max_train_steps is not None and step >= args.max_train_steps:
                break
            x = normalize_batch(batch["image"].to(device, non_blocking=True))
            if channels_last:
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
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)
        if cuda:
            torch.cuda.synchronize()
        dt = time.time() - t0
        record["history"].append({"epoch": epoch, "train_loss": loss_sum / max(1, seen), "train_images": seen,
                                  "train_seconds": dt, "train_img_per_s": seen / max(dt, 1e-9),
                                  "lr_end": scheduler.get_last_lr()[0]})
        rr.write_record(run_dir / "run_record.json", record)
        print(f"[epoch {epoch}] train_loss {record['history'][-1]['train_loss']:.4f} {seen / max(dt, 1e-9):.0f} img/s",
              flush=True)

    # ---- the fixed-epoch model: val predictions -> P1 params; fold-k predictions -> labels
    def predict_sorted(loader, ds):
        probs, labels, idx, _ = tic.predict(model, loader, device, amp_dtype, channels_last)
        order = np.argsort(idx)
        return probs[order], labels[order], idx[order]

    tv = time.time()
    P_val, Y_val, idx_val = predict_sorted(val_loader, val_ds)
    if not np.array_equal(idx_val, np.arange(len(val_ds))):
        raise SystemExit("val predictions do not cover the val split exactly once")
    tic.write_predictions(run_dir / "val_predictions.csv", val_ds, idx_val, P_val, model_id, seed)
    record["val_metrics_final_epoch"] = tic.macro_auroc(Y_val, P_val) | {"seconds": time.time() - tv,
                                                                          "note": "informational; not used for selection"}
    record["val_predictions"] = {"path": rr.repo_rel(run_dir / "val_predictions.csv"),
                                 "sha256": rr.sha256_file(run_dir / "val_predictions.csv")}
    params = cc.fit_label_params(Y_val, P_val, seed)
    (run_dir / "params.json").write_text(json.dumps(params, indent=1, default=str))
    record["params"] = {"path": rr.repo_rel(run_dir / "params.json"), "sha256": rr.sha256_file(run_dir / "params.json")}
    P_fold, _, idx_fold = predict_sorted(pred_loader, pred_ds)
    if not np.array_equal(idx_fold, np.arange(len(pred_ds))):
        raise SystemExit("fold predictions do not cover the fold exactly once")
    tic.write_predictions(run_dir / "fold_predictions.csv", pred_ds, idx_fold, P_fold, model_id, seed)
    fold_ids = [str(s) for s in pred_ds.study_ids]
    fold_lab = cc.label_frame(fold_ids, cc.binarize_with_params(P_fold, params, seed))
    fold_lab.to_csv(run_dir / "fold_labels.csv", index=False)
    record["fold_outputs"] = {"predictions_sha256": rr.sha256_file(run_dir / "fold_predictions.csv"),
                              "labels_sha256": rr.sha256_file(run_dir / "fold_labels.csv"), "n_studies": len(fold_ids),
                              "mean_positive_labels": float(fold_lab["n_positive"].mean())}
    ckpt = run_dir / "final.pt"
    torch.save({"model": model.state_dict(), "model_id": model_id, "variant": VARIANT, "fold": k, "seed": seed,
                "epochs": args.fixed_epochs, "labels": list(LABELS)}, ckpt)
    record["checkpoint"] = {"path": rr.repo_rel(ckpt), "sha256": rr.sha256_file(ckpt),
                            "contents": f"weights after {args.fixed_epochs} epochs (fixed; no selection)"}
    record["peak_vram"] = rr.peak_vram() if cuda else None
    record["finished_utc"] = rr.utc_stamp()
    rr.write_record(run_dir / "run_record.json", record)
    rr.append_runs_jsonl(args.runs_dir, record | {"epochs_run": len(record["history"])})
    print(f"[done] {model_id}: {args.fixed_epochs} epochs; full-val macro-AUROC-9 (informational) "
          f"{record['val_metrics_final_epoch']['macro_auroc_9']:.4f}; {run_dir}", flush=True)
    return run_dir


# ------------------------------------------------------------------ assemble-labels
def check_fold_run(run_dir: Path, k: int, seed: int, fixed_epochs: int = FIXED_EPOCHS) -> dict:
    rec = json.loads((Path(run_dir) / "run_record.json").read_text())
    if rec.get("variant") != VARIANT or rec.get("fold") != k or int(rec.get("seed", -1)) != seed:
        raise LabelSetError(f"{run_dir} is not {VARIANT} fold {k} seed {seed}")
    if not rec.get("finished_utc"):
        raise LabelSetError(f"{run_dir}: run did not finish")
    sub = rec.get("subset", {})
    if sub.get("type") != "locked_train_minus_fold" or sub.get("fold") != k or not sub.get("disjoint_patients_checked"):
        raise LabelSetError(f"{run_dir}: training set is not locked train minus fold {k}")
    if rec.get("selection", {}).get("fixed_epochs") != fixed_epochs or len(rec.get("history", [])) != fixed_epochs:
        raise LabelSetError(f"{run_dir}: not trained for the prespecified {fixed_epochs} epochs")
    if rr.sha256_file(Path(run_dir) / "fold_labels.csv") != rec["fold_outputs"]["labels_sha256"]:
        raise LabelSetError(f"{run_dir}: fold_labels.csv changed since training")
    if rr.sha256_file(Path(run_dir) / "params.json") != rec["params"]["sha256"]:
        raise LabelSetError(f"{run_dir}: params.json changed since training")
    return rec


def full_c2_val_labels(full_run: Path, seed: int, val_ids: Sequence[str]) -> tuple[pd.DataFrame, dict, dict]:
    """Binarised val labels of the existing full C2 run with its frozen P1 params (no inference)."""
    full_run = Path(full_run)
    rec = json.loads((full_run / "run_record.json").read_text())
    if rec.get("model_id") != f"{C2_MODEL}_224" or int(rec.get("seed", -1)) != seed:
        raise LabelSetError(f"{full_run} is not the full C2 (ConvNeXt-T 224) run of seed {seed}")
    if rec.get("subset", {}).get("type") != "full_locked_train" or not rec.get("finished_utc"):
        raise LabelSetError(f"{full_run}: not a finished full-locked-train run")
    vp_sha = rr.sha256_file(full_run / "val_predictions.csv")
    if vp_sha != rec["val_predictions"]["sha256"]:
        raise LabelSetError(f"{full_run}: val_predictions.csv changed since training")
    params = json.loads((full_run / "params_val.json").read_text())
    if params.get("val_predictions_sha256") != vp_sha:
        raise LabelSetError(f"{full_run}: params_val.json was not fit on these val predictions")
    if params.get("calibration_method") != "temperature" or params.get("fit_split") != "val":
        raise LabelSetError(f"{full_run}: params_val.json is not a P1 temperature fit on val")
    if str(seed) not in params.get("seeds", {}):
        raise LabelSetError(f"{full_run}: params_val.json has no entry for seed {seed}")
    vp = pd.read_csv(full_run / "val_predictions.csv", dtype={"study_id": "string"})
    if vp["study_id"].duplicated().any() or set(vp["study_id"].astype(str)) != set(map(str, val_ids)):
        raise LabelSetError(f"{full_run}: val predictions do not cover the val split exactly")
    P = vp.set_index("study_id").loc[[str(s) for s in val_ids], list(PROB_COLUMNS)].to_numpy(dtype=np.float64)
    lab = cc.label_frame(list(val_ids), cc.binarize_with_params(P, params, seed))
    return lab, rec, params


def assemble_labels(seed: int, fold_runs: Mapping[int, Path], full_run: Path, out_dir: Path, *,
                    manifest: Path = DEFAULT_MANIFEST, manifest_sha256: Optional[str] = None,
                    generator_csv: Path = GENERATOR_CSV, checksums: Path = CHECKSUMS,
                    fixed_epochs: int = FIXED_EPOCHS) -> Path:
    out_dir = Path(out_dir)
    if (out_dir / "label_manifest.json").exists():
        raise SystemExit(f"{out_dir} already holds a label set")
    gen_df, gen_sha = load_generator_subset(generator_csv, checksums)
    frame, manifest_sha = load_manifest(manifest, expected_sha256=manifest_sha256)
    val_ids = frame.loc[frame["split"] == "val", "study_id"].astype(str).tolist()
    fold_labels, sources = {}, {"label_model": "C2 ConvNeXt-T 224 (P2); folds: fixed epochs, DESIGN.md 2.1",
                                "generator_csv_sha256": gen_sha, "manifest_sha256": manifest_sha, "folds": {}}
    for k in range(1, cc.CROSSFIT_K + 1):
        if k not in fold_runs:
            raise SystemExit(f"missing fold-{k} run")
        rec = check_fold_run(fold_runs[k], k, seed, fixed_epochs)
        fold_labels[k] = pd.read_csv(Path(fold_runs[k]) / "fold_labels.csv", dtype={"study_id": "string"})
        sources["folds"][str(k)] = {"run_id": rec["run_id"], "run_dir": rr.repo_rel(fold_runs[k]),
                                   "checkpoint_sha256": rec["checkpoint"]["sha256"],
                                   "params_sha256": rec["params"]["sha256"], "excluded_fold": k,
                                   "n_train_studies": rec["subset"]["n_train_studies"],
                                   "epochs": len(rec["history"])}
    oof = cc.assemble_crossfit_labels(fold_labels, gen_df)
    val_lab, full_rec, _ = full_c2_val_labels(full_run, seed, val_ids)
    sources["full"] = {"run_id": full_rec["run_id"], "run_dir": rr.repo_rel(full_run),
                       "checkpoint_sha256": full_rec["checkpoint"]["sha256"],
                       "best_epoch": full_rec["best"]["epoch"],
                       "val_predictions_sha256": full_rec["val_predictions"]["sha256"],
                       "params_sha256": rr.sha256_file(Path(full_run) / "params_val.json")}
    tmp = out_dir.with_name(out_dir.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    oof.to_csv(tmp / "crossfit_train_labels.csv", index=False)
    val_lab.to_csv(tmp / "val_labels.csv", index=False)
    files = {"crossfit_train": tmp / "crossfit_train_labels.csv", "val": tmp / "val_labels.csv"}
    for k, d in fold_runs.items():
        shutil.copyfile(Path(d) / "params.json", tmp / f"params_fold{k}.json")
        files[f"params_fold{k}"] = tmp / f"params_fold{k}.json"
    shutil.copyfile(Path(full_run) / "params_val.json", tmp / "params_full.json")
    files["params_full"] = tmp / "params_full.json"
    checks = {"n_crossfit_rows": int(len(oof)), "every_row_out_of_fold": True,
              "folds_patient_disjoint_from_their_training_sets": True, "fold_epochs": fixed_epochs,
              "n_val_rows": int(len(val_lab)),
              "mean_positive_labels_train": float(oof["n_positive"].mean()),
              "mean_positive_labels_val": float(val_lab["n_positive"].mean())}
    cc.write_label_manifest(tmp, seed=seed, files=files, sources=sources, checks=checks)
    cc.verify_label_manifest(tmp)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    print(f"[labels] {VARIANT} seed {seed}: {len(oof)} out-of-fold training rows, {len(val_lab)} val rows; "
          f"mean positives train {checks['mean_positive_labels_train']:.3f} / val {checks['mean_positive_labels_val']:.3f}; "
          f"manifest sha256 {rr.sha256_file(out_dir / 'label_manifest.json')[:16]}...", flush=True)
    return out_dir


# ------------------------------------------------------------------ diagnostics (aggregates)
def _div(a, b):
    return float(a) / float(b) if b else float("nan")


def binary_quality(Y: np.ndarray, B: np.ndarray, names: Sequence[str] = LABELS) -> Dict[str, object]:
    """Binary labels B vs reference Y (both (n, 14) 0/1): F1/precision/recall, agreement."""
    Y, B = np.asarray(Y, dtype=np.int64), np.asarray(B, dtype=np.int64)
    if Y.shape != B.shape:
        raise ValueError("shape mismatch")
    tp, fp, fn = (Y & B).sum(0), ((1 - Y) & B).sum(0), (Y & (1 - B)).sum(0)
    per = {}
    for j, n in enumerate(names):
        per[n] = {"f1": _div(2 * tp[j], 2 * tp[j] + fp[j] + fn[j]), "precision": _div(tp[j], tp[j] + fp[j]),
                  "recall": _div(tp[j], tp[j] + fn[j]), "prevalence_ref": float(Y[:, j].mean()),
                  "rate_pred": float(B[:, j].mean())}
    idx9 = [list(names).index(n) for n in PRIMARY_LABELS if n in names]

    def micro(cols):
        t, f, m = tp[cols].sum(), fp[cols].sum(), fn[cols].sum()
        return _div(2 * t, 2 * t + f + m)

    f1s = [per[n]["f1"] for n in names]
    return {"n": int(len(Y)), "micro_f1_14": micro(list(range(len(names)))), "micro_f1_9": micro(idx9),
            "macro_f1_14": float(np.nanmean(f1s)), "macro_f1_9": float(np.nanmean([f1s[i] for i in idx9])),
            "micro_precision_14": _div(tp.sum(), tp.sum() + fp.sum()), "micro_recall_14": _div(tp.sum(), tp.sum() + fn.sum()),
            "mean_positives_pred": float(B.sum(1).mean()), "mean_positives_ref": float(Y.sum(1).mean()),
            "exact_match_rate": float((Y == B).all(1).mean()), "cell_agreement": float((Y == B).mean()),
            "per_label": per}


def auroc_summary(Y: np.ndarray, P: np.ndarray) -> Dict[str, object]:
    return {k: v for k, v in rr.macro_auroc(np.asarray(Y, dtype=np.float64), np.asarray(P, dtype=np.float64)).items()}


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def agreement(A: np.ndarray, B: np.ndarray, names: Sequence[str] = LABELS) -> Dict[str, object]:
    A, B = np.asarray(A), np.asarray(B)
    return {"n": int(len(A)), "cell_agreement": float((A == B).mean()), "exact_match_rate": float((A == B).all(1).mean()),
            "kappa_per_label": {n: cohen_kappa(A[:, j], B[:, j]) for j, n in enumerate(names)},
            "mean_kappa": float(np.nanmean([cohen_kappa(A[:, j], B[:, j]) for j in range(len(names))]))}


def _pred_matrix(df: pd.DataFrame, study_ids: Sequence[str]) -> np.ndarray:
    return df.assign(study_id=df["study_id"].astype(str)).set_index("study_id").loc[
        [str(s) for s in study_ids], list(cc.PRED_COLUMNS)].to_numpy(dtype=np.int8)


def oof_probabilities(labels_dir: Path, runs_root: Path, study_ids: Sequence[str]) -> Optional[np.ndarray]:
    """Pooled out-of-fold probabilities from the fold runs named in the label manifest."""
    man = json.loads((Path(labels_dir) / "label_manifest.json").read_text())
    frames = []
    for k, src in sorted(man["sources"]["folds"].items()):
        d = Path(runs_root) / src["run_id"]
        f = d / "fold_predictions.csv"
        if not f.exists():
            return None
        frames.append(pd.read_csv(f, dtype={"study_id": "string"}))
    allp = pd.concat(frames, ignore_index=True)
    allp["study_id"] = allp["study_id"].astype(str)
    if allp["study_id"].duplicated().any():
        raise LabelSetError("a study has more than one out-of-fold probability")
    return allp.set_index("study_id").loc[[str(s) for s in study_ids], list(PROB_COLUMNS)].to_numpy(dtype=np.float64)


def label_quality(sources: Mapping[str, tuple], manifest: Path = DEFAULT_MANIFEST,
                  manifest_sha256: Optional[str] = None) -> Dict[str, object]:
    """sources: name -> (labels_dir, runs_root or None). Aggregates only."""
    frame, manifest_sha = load_manifest(manifest, expected_sha256=manifest_sha256)
    out: Dict[str, object] = {"created_utc": rr.utc_stamp(), "manifest_sha256": manifest_sha,
                              "reference": "manifest U-Zero labels (label_* columns)", "sources": {}}
    mats: Dict[str, Dict[str, np.ndarray]] = {}
    ids: Dict[str, list] = {}
    for name, (ldir, runs_root) in sources.items():
        man = cc.verify_label_manifest(ldir)
        tr = pd.read_csv(Path(ldir) / "crossfit_train_labels.csv", dtype={"study_id": "string"})
        va = pd.read_csv(Path(ldir) / "val_labels.csv", dtype={"study_id": "string"})
        tr_ids = sorted(tr["study_id"].astype(str))
        va_ids = sorted(va["study_id"].astype(str))
        if ids and (ids["train"] != tr_ids or ids["val"] != va_ids):
            raise LabelSetError("label sources cover different studies")
        ids = {"train": tr_ids, "val": va_ids}
        B_tr, B_va = _pred_matrix(tr, tr_ids), _pred_matrix(va, va_ids)
        mats[name] = {"train": B_tr, "val": B_va}
        entry = {"labels_dir": rr.repo_rel(ldir), "label_manifest_sha256": rr.sha256_file(Path(ldir) / "label_manifest.json"),
                 "seed": man["seed"],
                 "oof_train_binary": binary_quality(manifest_labels(frame, tr_ids), B_tr),
                 "val_binary": binary_quality(manifest_labels(frame, va_ids), B_va)}
        if runs_root is not None:
            P = oof_probabilities(ldir, runs_root, tr_ids)
            if P is not None:
                entry["oof_train_auroc"] = auroc_summary(manifest_labels(frame, tr_ids), P)
        out["sources"][name] = entry
    names = list(sources)
    if len(names) == 2:
        a, b = names
        out["agreement"] = {"pair": [a, b], "oof_train": agreement(mats[a]["train"], mats[b]["train"]),
                            "val": agreement(mats[a]["val"], mats[b]["val"])}
    return out


def copy_diagnostics(gen_labels: Path, labels_dir: Path, study_list: Path = VAL_SUBSET,
                     checksums: Path = CHECKSUMS) -> Dict[str, object]:
    """D2: generated-report CheXbert U-Zero labels vs the injected (val) labels of the prompts."""
    from xraybench import CHEXBERT_COLUMNS
    from xraybench.report_metrics import binarize_chexbert

    ids, list_sha = load_study_list(study_list, checksums_path=checksums)
    ids = [str(s) for s in ids]
    g = pd.read_csv(gen_labels, dtype={"study_id": "string"})
    if g["study_id"].duplicated().any() or not set(ids) <= set(g["study_id"].astype(str)):
        raise LabelSetError("generated label file does not cover the study list exactly once")
    G = binarize_chexbert(g.assign(study_id=g["study_id"].astype(str)).set_index("study_id")
                          .loc[ids, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero").astype(np.int64)
    inj = cc.verify_label_manifest(labels_dir)
    v = pd.read_csv(Path(labels_dir) / "val_labels.csv", dtype={"study_id": "string"})
    I = _pred_matrix(v, ids).astype(np.int64)
    both = (G & I).sum(0)
    per = {n: {"injected_rate": float(I[:, j].mean()), "generated_rate": float(G[:, j].mean()),
               "copy_recall": _div(both[j], I[:, j].sum()), "copy_precision": _div(both[j], G[:, j].sum()),
               "agreement": float((G[:, j] == I[:, j]).mean())} for j, n in enumerate(LABELS)}
    models = sorted(set(g["model_id"].astype(str))) if "model_id" in g else []
    return {"gen_labels": rr.repo_rel(gen_labels), "gen_labels_sha256": rr.sha256_file(gen_labels),
            "model_ids": models, "labels_dir": rr.repo_rel(labels_dir),
            "label_manifest_sha256": rr.sha256_file(Path(labels_dir) / "label_manifest.json"), "label_seed": inj["seed"],
            "study_list": rr.repo_rel(study_list), "study_list_sha256": list_sha, "n": len(ids),
            "policy": "U-Zero (CheXbert positive -> 1)",
            "pooled": {"copy_recall": _div(both.sum(), I.sum()), "copy_precision": _div(both.sum(), G.sum()),
                       "cell_agreement": float((G == I).mean()), "exact_set_match_rate": float((G == I).all(1).mean()),
                       "mean_positives_injected": float(I.sum(1).mean()), "mean_positives_generated": float(G.sum(1).mean())},
            "per_label": per}


# ------------------------------------------------------------------ cli
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-fold")
    t.add_argument("--fold", type=int, required=True, choices=range(1, cc.CROSSFIT_K + 1))
    t.add_argument("--seed", type=int, default=20261015)
    t.add_argument("--model", default=C2_MODEL, choices=(C2_MODEL,))
    t.add_argument("--fixed-epochs", type=int, default=FIXED_EPOCHS)
    t.add_argument("--schedule-epochs", type=int, default=SCHEDULE_EPOCHS)
    t.add_argument("--warmup-frac", type=float, default=0.05)
    t.add_argument("--image-size", type=int, default=224)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--eval-batch-size", type=int, default=None)
    t.add_argument("--precision", default="bf16", choices=("fp32", "fp16", "bf16"))
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--cache-dir", type=Path, default=None)
    t.add_argument("--device", default="cuda")
    t.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    t.add_argument("--manifest-sha256", default=None, help="tests only: expected manifest sha256")
    t.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    t.add_argument("--generator-csv", type=Path, default=GENERATOR_CSV)
    t.add_argument("--checksums", type=Path, default=CHECKSUMS)
    t.add_argument("--no-pretrained", action="store_true", help="tests only: random init (no ImageNet download)")
    t.add_argument("--max-train-steps", type=int, default=None, help="debug/tests: cap steps per epoch")
    t.add_argument("--runs-dir", type=Path, default=E2B_RUNS)
    t.add_argument("--run-id", default=None)
    t.add_argument("--purpose", default="Exp 2b step 1: C2-lab fold model")
    a = sub.add_parser("assemble-labels")
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--fold-run", action="append", required=True, help="k=RUN_DIR (5 times)")
    a.add_argument("--full-run", type=Path, required=True, help="existing full C2 run dir (Exp 2)")
    a.add_argument("--labels-dir", type=Path, required=True)
    a.add_argument("--fixed-epochs", type=int, default=FIXED_EPOCHS)
    a.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    a.add_argument("--manifest-sha256", default=None)
    a.add_argument("--generator-csv", type=Path, default=GENERATOR_CSV)
    a.add_argument("--checksums", type=Path, default=CHECKSUMS)
    q = sub.add_parser("label-quality")
    q.add_argument("--source", action="append", required=True, help="name=LABELS_DIR[:RUNS_ROOT] (1 or 2 times)")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    q.add_argument("--manifest-sha256", default=None)
    c = sub.add_parser("copy-diagnostics")
    c.add_argument("--gen-labels", type=Path, required=True)
    c.add_argument("--labels-dir", type=Path, required=True)
    c.add_argument("--study-list", type=Path, default=VAL_SUBSET)
    c.add_argument("--checksums", type=Path, default=CHECKSUMS)
    c.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def _write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    obj = dict(obj) | {"finished_utc": rr.utc_stamp()}
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else str(x)))
    os.replace(tmp, path)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.cmd == "train-fold":
        run_train_fold(args)
    elif args.cmd == "assemble-labels":
        fold_runs = {}
        for item in args.fold_run:
            k, _, d = item.partition("=")
            fold_runs[int(k)] = Path(d)
        assemble_labels(args.seed, fold_runs, args.full_run, args.labels_dir, manifest=args.manifest,
                        manifest_sha256=args.manifest_sha256, generator_csv=args.generator_csv,
                        checksums=args.checksums, fixed_epochs=args.fixed_epochs)
    elif args.cmd == "label-quality":
        srcs = {}
        for item in args.source:
            name, _, rest = item.partition("=")
            ldir, _, root = rest.partition(":")
            srcs[name] = (Path(ldir), Path(root) if root else None)
        res = label_quality(srcs, args.manifest, args.manifest_sha256)
        _write_json(args.out, res)
        print(json.dumps({n: {"oof_micro_f1_14": round(s["oof_train_binary"]["micro_f1_14"], 4),
                              "val_micro_f1_14": round(s["val_binary"]["micro_f1_14"], 4),
                              "oof_macro_auroc_9": round(s.get("oof_train_auroc", {}).get("macro_auroc_9", float("nan")), 4)}
                          for n, s in res["sources"].items()}), flush=True)
    elif args.cmd == "copy-diagnostics":
        res = copy_diagnostics(args.gen_labels, args.labels_dir, args.study_list, args.checksums)
        _write_json(args.out, res)
        print(json.dumps({k: round(v, 4) for k, v in res["pooled"].items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
