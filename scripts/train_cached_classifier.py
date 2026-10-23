#!/usr/bin/env python3
"""Train the cached-feature classifiers C3 / C4 / C4-lab / C5 and build the C4-lab label files.

DESIGN.md section 2 (C3-C5, C4-lab), A14 (cross-fitted injected labels), P1 (temperature
scaling), section 8 (best epoch on full val), section 10 gate **G-LAB**. Inputs are the
feature caches written by ``scripts/cache_visual_features.py``; nothing here reads images.

Subcommands
-----------
``train``           one model. ``--variant C3|C4|C5`` train on the generator set
                    (``generator_train_40pct.csv``, sha256-verified); ``--variant C4-lab`` on
                    full locked train, or with ``--fold k`` on locked train minus fold-k patients
                    (then it also predicts and binarises the fold-k generator studies).
``crossfit``        for one seed: the 5 C4-lab fold models + the full C4-lab model, then
                    ``assemble-labels`` (gate G-LAB).
``assemble-labels`` combine finished fold/full runs into ``crossfit_train_labels.csv`` (35,106
                    out-of-fold rows) + ``val_labels.csv`` + ``label_manifest.json`` (sha256s).
``predict-labels``  Phase 7 only: binarised C4-lab test labels from the full model and its
                    frozen val params; requires ``--test-run --reason`` (logged guard).

Every run writes ``run_record.json`` (code commit/dirty paths/file hashes, manifest, protocol
and subset sha256, seeds, hardware, precision, batch, optimiser, schedule, history,
checkpoint sha256), full-val predictions in the harness format, and the val-fit
calibration/threshold params. No report text is involved. Outputs are under
``experiments/experiment2/runs/`` (git-ignored).

Examples (env xrb-llm or base)::

  python scripts/train_cached_classifier.py train --variant C4 --seed 20261015
  python scripts/train_cached_classifier.py crossfit --seed 20261015
  python scripts/train_cached_classifier.py train --variant C5 --seed 20261015 --precision bf16
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from xraybench import LABEL_COLUMNS, LABELS, PROTOCOL_PATH, PROTOCOL_SHA256  # noqa: E402
from xraybench import cached_classifiers as cc  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench import visual_backbone as vb  # noqa: E402
from xraybench import visual_features as vf  # noqa: E402
from xraybench.data import DEFAULT_MANIFEST, load_manifest, load_study_list  # noqa: E402

SUBSETS = REPO_ROOT / "experiments" / "experiment2" / "subsets"
GENERATOR_CSV = SUBSETS / "generator_train_40pct.csv"
CHECKSUMS = SUBSETS / "checksums.sha256"
MODULE_FILES = [Path(__file__), REPO_ROOT / "xraybench" / "cached_classifiers.py",
                REPO_ROOT / "xraybench" / "visual_features.py", REPO_ROOT / "xraybench" / "run_records.py",
                REPO_ROOT / "xraybench" / "visual_backbone.py"]


# ----------------------------------------------------------------- data
def load_generator_subset(path: Path = GENERATOR_CSV, checksums: Path = CHECKSUMS) -> tuple[pd.DataFrame, str]:
    """study_id, subject_id, cv_fold of the frozen generator set (sha256-verified first)."""
    _, sha = load_study_list(path, checksums_path=checksums)
    df = pd.read_csv(path, usecols=["study_id", "subject_id", "cv_fold"],
                     dtype={"study_id": "string", "subject_id": "string"})
    return df, sha


def find_cache(split: str, kind: str, needed_ids: List[str], **kw) -> vf.FeatureCache:
    try:
        return vf.locate_cache(split, kind, needed_ids, **kw)
    except vf.FeatureCacheError as exc:
        raise SystemExit(str(exc)) from None


def feature_source(cache: vf.FeatureCache, study_ids: List[str], kind: str, pooled: bool) -> cc.FeatureSource:
    rows = cache.rows_for(study_ids)
    if pooled:
        return cc.FeatureSource(cc.pooled_qformer_means(cache.array("qformer"), rows), pooled=True)
    return cc.FeatureSource(cache.array(kind), rows, pooled=False)


def labels_for(frame: pd.DataFrame, study_ids: List[str]) -> np.ndarray:
    lab = frame.set_index("study_id").loc[study_ids, list(LABEL_COLUMNS)]
    return lab.to_numpy(dtype=np.float32)


def subjects_for(frame: pd.DataFrame, study_ids: List[str]) -> List[str]:
    return frame.set_index("study_id").loc[study_ids, "subject_id"].astype(str).tolist()


def build_qformer_for_c5(qformer_path: Path, verify: bool):
    if verify:
        vb.verify_weights(qformer_path, vb.BLIP2_QFORMER_SHA256, "blip2_pretrained_flant5xxl.pth")
    q = vb.QFormerEncoder()
    info = q.load_blip2(qformer_path)
    return q, info


# ----------------------------------------------------------------- train
def run_train(args, *, variant: str, fold: Optional[int] = None) -> Path:
    v = cc.VARIANTS[variant]
    if fold is not None and variant != "C4-lab":
        raise SystemExit("--fold is only valid for C4-lab")
    if rr.sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise SystemExit("EVALUATION_PROTOCOL.md does not match its frozen SHA-256")
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    locked_train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]
    gen_df, gen_sha = load_generator_subset(args.generator_csv, args.checksums)
    predict_ids: List[str] = []
    if v.train_set == "generator":
        train_ids = gen_df["study_id"].tolist()
        subset = {"type": "study_list", "path": rr.repo_rel(args.generator_csv), "sha256": gen_sha}
    elif fold is None:
        train_ids = locked_train["study_id"].tolist()
        subset = {"type": "full_locked_train"}
    else:
        parts = cc.crossfit_partitions(locked_train, gen_df)
        train_ids, predict_ids = parts[fold]["train_study_ids"], parts[fold]["predict_study_ids"]
        subset = {"type": "locked_train_minus_fold", "fold": fold, "generator_csv_sha256": gen_sha,
                  "n_excluded_patients": parts[fold]["n_excluded_patients"], "n_predict_studies": len(predict_ids),
                  "disjoint_patients_checked": True}
    val_ids = val["study_id"].tolist()
    model_id = variant if fold is None else f"C4-lab-fold{fold}"
    run_id = args.run_id or f"{model_id}_seed{args.seed}_{rr.utc_stamp()}"
    run_dir = Path(args.runs_dir) / run_id
    if run_dir.exists():
        raise SystemExit(f"run directory already exists: {run_dir}")

    pooled = v.feature == "qformer"
    cache_kw = dict(manifest_sha=manifest_sha, transform=args.transform, precision=args.feature_precision,
                    cache_root=args.cache_root)
    train_cache = find_cache("train", v.feature, train_ids + predict_ids, **cache_kw)
    val_cache = find_cache("val", v.feature, val_ids, subset_names=(None,), **cache_kw)
    t0 = time.time()
    train_src = feature_source(train_cache, train_ids, v.feature, pooled)
    val_src = feature_source(val_cache, val_ids, v.feature, pooled)
    load_s = time.time() - t0

    proj_init = vb.load_llama_proj_init(args.proj_init, None if args.no_verify_weights else vb.MINIGPT4_PROJ_SHA256)
    qformer, qformer_info = (None, None)
    if v.feature == "vit":
        qformer, qformer_info = build_qformer_for_c5(args.qformer_weights, not args.no_verify_weights)
    model = cc.build_model(variant, proj_init=proj_init, qformer=qformer)
    assert cc.trainable_groups(model) == cc.TRAINABLE_MATRIX[variant]
    cfg = cc.TrainConfig(seed=args.seed, max_epochs=args.epochs or v.max_epochs, lr=v.lr, weight_decay=v.weight_decay,
                         warmup_frac=v.warmup_frac, patience=v.patience, batch_size=args.batch_size,
                         eval_batch_size=args.eval_batch_size, device=args.device, precision=args.precision,
                         max_steps_per_epoch=args.max_steps_per_epoch)
    run_dir.mkdir(parents=True)
    n_params = {g: int(sum(p.numel() for p in ps)) for g, ps in model.groups().items()}
    record = {
        "run_id": run_id, "purpose": args.purpose, "created_utc": rr.utc_stamp(), "experiment": "experiment2",
        "model_id": model_id, "variant": variant, "fold": fold, "seed": args.seed, "dataloader_seed": args.seed,
        "code": rr.git_info(MODULE_FILES), "manifest_sha256": manifest_sha, "protocol_sha256": PROTOCOL_SHA256,
        "subset": subset | {"n_train_studies": len(train_ids),
                            "n_train_patients": int(locked_train.set_index("study_id").loc[train_ids, "subject_id"].nunique())},
        "features": {"train": train_cache.describe(), "val": val_cache.describe(), "kind": v.feature,
                     "pooled_fast_path": pooled, "load_seconds": load_s},
        "model": {"architecture": "[Q-Former] -> llama_proj(768->4096) -> mean(32) -> LN -> Dropout(0.1) -> Linear(14)",
                  "trainable_groups": sorted(cc.trainable_groups(model)), "parameters": n_params,
                  "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                  "proj_init": {"path": rr.repo_rel(args.proj_init), "sha256": vb.MINIGPT4_PROJ_SHA256,
                                "digest_weight": vb.tensor_digest(proj_init["weight"])},
                  "qformer_init": qformer_info and {"path": str(args.qformer_weights),
                                                     "sha256": vb.BLIP2_QFORMER_SHA256, "load": qformer_info}},
        "hardware": rr.hardware_info(), "precision": args.precision, "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "optimizer": {"name": "AdamW", "lr": v.lr, "weight_decay": v.weight_decay, "betas": [0.9, 0.999]},
        "loss": "BCEWithLogits (mean, no pos_weight)",
        "selection": {"split": "val", "population": "full val", "metric": "macro_auroc_9",
                      "patience": v.patience, "max_epochs": cfg.max_epochs},
        "calibration": "temperature (P1), fit on full val; thresholds F1-max on calibrated val",
        "test_inference": False,
    }
    rr.write_record(run_dir / "run_record.json", record)
    print(f"[run] {run_id}: train {len(train_ids)} studies, val {len(val_ids)}, trainable "
          f"{record['model']['trainable_parameters']:,} params, device {args.device}", flush=True)
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    res = cc.train_classifier(model, train_src, labels_for(frame, train_ids), val_src, labels_for(frame, val_ids),
                              cfg, log=lambda m: print(m, flush=True))
    record.update(history=res["history"], best={"epoch": res["best_epoch"],
                                                  "val_macro_auroc_9": res["best_val_macro_auroc_9"]},
                  schedule={"type": "linear_warmup_cosine", "warmup_steps": res["warmup_steps"],
                            "total_steps": res["total_schedule_steps"], "steps_per_epoch": res["steps_per_epoch"]},
                  peak_vram=rr.peak_vram())
    val_subjects = subjects_for(frame, val_ids)
    sha_val = rr.write_prob_predictions(run_dir / "val_predictions.csv", val_ids, val_subjects, "val",
                                        res["val_probs"], model_id, args.seed)
    record["val_predictions"] = {"path": rr.repo_rel(run_dir / "val_predictions.csv"), "sha256": sha_val}
    params = cc.fit_label_params(labels_for(frame, val_ids), res["val_probs"], args.seed)
    (run_dir / "params.json").write_text(json.dumps(params, indent=1, default=str))
    record["params"] = {"path": rr.repo_rel(run_dir / "params.json"), "sha256": rr.sha256_file(run_dir / "params.json")}
    ckpt = run_dir / "best.pt"
    torch.save({"trainable_state": cc.state_dict_trainable(model), "variant": variant, "fold": fold,
                "model_id": model_id, "seed": args.seed, "best_epoch": res["best_epoch"], "labels": list(LABELS)}, ckpt)
    record["checkpoint"] = {"path": rr.repo_rel(ckpt), "sha256": rr.sha256_file(ckpt),
                            "contents": "trainable tensors only; frozen parts = documented inits"}
    if variant == "C4-lab":
        if fold is not None:
            src = feature_source(train_cache, predict_ids, v.feature, pooled)
            P = cc.predict_probs(model, src, cfg)
            sha_p = rr.write_prob_predictions(run_dir / "fold_predictions.csv", predict_ids,
                                              subjects_for(frame, predict_ids), "train", P, model_id, args.seed)
            fold_lab = cc.label_frame(predict_ids, cc.binarize_with_params(P, params, args.seed))
            fold_lab.to_csv(run_dir / "fold_labels.csv", index=False)
            record["fold_outputs"] = {"predictions_sha256": sha_p,
                                      "labels_sha256": rr.sha256_file(run_dir / "fold_labels.csv"),
                                      "n_studies": len(predict_ids),
                                      "mean_positive_labels": float(fold_lab["n_positive"].mean())}
        else:
            val_lab = cc.label_frame(val_ids, cc.binarize_with_params(res["val_probs"], params, args.seed))
            val_lab.to_csv(run_dir / "val_labels.csv", index=False)
            record["val_labels"] = {"sha256": rr.sha256_file(run_dir / "val_labels.csv"),
                                    "mean_positive_labels": float(val_lab["n_positive"].mean())}
    record["finished_utc"] = rr.utc_stamp()
    rr.write_record(run_dir / "run_record.json", record)
    rr.append_runs_jsonl(args.runs_dir, record | {"epochs_run": len(res["history"])})
    print(f"[done] {model_id}: best epoch {res['best_epoch']}, full-val macro-AUROC-9 "
          f"{res['best_val_macro_auroc_9']:.4f}; {run_dir}", flush=True)
    return run_dir


# ----------------------------------------------------------------- labels
def assemble_labels(seed: int, fold_runs: Dict[int, Path], full_run: Path, out_dir: Path,
                    generator_csv: Path = GENERATOR_CSV, checksums: Path = CHECKSUMS) -> Path:
    gen_df, gen_sha = load_generator_subset(generator_csv, checksums)
    fold_labels, sources = {}, {"generator_csv_sha256": gen_sha, "folds": {}}
    for k in range(1, cc.CROSSFIT_K + 1):
        if k not in fold_runs:
            raise SystemExit(f"missing fold-{k} run")
        rec = json.loads((fold_runs[k] / "run_record.json").read_text())
        if rec.get("variant") != "C4-lab" or rec.get("fold") != k or int(rec.get("seed")) != seed:
            raise SystemExit(f"{fold_runs[k]} is not C4-lab fold {k} seed {seed}")
        if rec["subset"].get("type") != "locked_train_minus_fold" or rec["subset"].get("fold") != k:
            raise SystemExit(f"{fold_runs[k]}: training set is not locked train minus fold {k}")
        if rr.sha256_file(fold_runs[k] / "fold_labels.csv") != rec["fold_outputs"]["labels_sha256"]:
            raise SystemExit(f"{fold_runs[k]}: fold_labels.csv changed since training")
        fold_labels[k] = pd.read_csv(fold_runs[k] / "fold_labels.csv", dtype={"study_id": "string"})
        sources["folds"][str(k)] = {"run_id": rec["run_id"], "checkpoint_sha256": rec["checkpoint"]["sha256"],
                                   "params_sha256": rec["params"]["sha256"], "excluded_fold": k,
                                   "n_train_studies": rec["subset"]["n_train_studies"]}
    oof = cc.assemble_crossfit_labels(fold_labels, gen_df)
    full_rec = json.loads((full_run / "run_record.json").read_text())
    if full_rec.get("variant") != "C4-lab" or full_rec.get("fold") is not None or int(full_rec["seed"]) != seed:
        raise SystemExit(f"{full_run} is not the full C4-lab model of seed {seed}")
    if rr.sha256_file(full_run / "val_labels.csv") != full_rec["val_labels"]["sha256"]:
        raise SystemExit(f"{full_run}: val_labels.csv changed since training")
    sources["full"] = {"run_id": full_rec["run_id"], "checkpoint_sha256": full_rec["checkpoint"]["sha256"],
                       "params_sha256": full_rec["params"]["sha256"], "run_dir": rr.repo_rel(full_run)}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    oof.to_csv(out_dir / "crossfit_train_labels.csv", index=False)
    shutil.copyfile(full_run / "val_labels.csv", out_dir / "val_labels.csv")
    files = {"crossfit_train": out_dir / "crossfit_train_labels.csv", "val": out_dir / "val_labels.csv"}
    for k, d in fold_runs.items():
        shutil.copyfile(d / "params.json", out_dir / f"params_fold{k}.json")
        files[f"params_fold{k}"] = out_dir / f"params_fold{k}.json"
    shutil.copyfile(full_run / "params.json", out_dir / "params_full.json")
    files["params_full"] = out_dir / "params_full.json"
    checks = {"n_crossfit_rows": int(len(oof)), "every_row_out_of_fold": True,
              "folds_patient_disjoint_from_their_training_sets": True,
              "mean_positive_labels_train": float(oof["n_positive"].mean()),
              "mean_positive_labels_val": float(pd.read_csv(out_dir / "val_labels.csv")["n_positive"].mean())}
    path = cc.write_label_manifest(out_dir, seed=seed, files=files, sources=sources, checks=checks)
    print(f"[G-LAB] seed {seed}: {len(oof)} out-of-fold training rows; manifest {path} "
          f"(sha256 {rr.sha256_file(path)[:16]}...)", flush=True)
    return out_dir


def run_predict_labels(args) -> None:
    """Phase 7: binarised C4-lab labels from the full model at its frozen val thresholds.

    ``--split test`` (one logged access, ``analysis=inference``): the checkpoint and params are
    loaded and checked first, then the guard logs the access, then the test feature cache is read.
    The frozen label set (``--labels-dir``, hashed in ANALYSIS_FREEZE.json) is never modified: the
    test labels and their own ``label_manifest.json`` go to ``--out-dir`` (a new directory), which
    ``generate_reports.py --labels-dir`` reads for the test split.
    ``--split val`` (preflight, no access): re-predicts full val and compares with the frozen
    ``val_labels.csv`` of the run (aggregates only); exit 4 on any disagreement."""
    from xraybench.evaluate import TEST_ACCESS_LOG, guard_split_access

    rec = json.loads((args.run / "run_record.json").read_text())
    if rec.get("variant") != "C4-lab" or rec.get("fold") is not None:
        raise SystemExit("predict-labels needs the full C4-lab run")
    seed = int(rec["seed"])
    if args.seed is not None and seed != args.seed:
        raise SystemExit(f"run seed {seed} != --seed {args.seed}")
    man_path = Path(args.labels_dir) / "label_manifest.json"
    if args.expect_manifest_sha256 and rr.sha256_file(man_path) != args.expect_manifest_sha256:
        raise SystemExit("frozen label manifest sha256 differs from the expected (ANALYSIS_FREEZE) value")
    man = json.loads(man_path.read_text())
    if int(man["seed"]) != seed or man.get("sources", {}).get("full", {}).get("run_id") not in (None, rec["run_id"]):
        raise SystemExit("label manifest does not belong to this C4-lab run")
    ckpt = args.run / "best.pt"
    if rr.sha256_file(ckpt) != rec["checkpoint"]["sha256"]:
        raise SystemExit("C4-lab checkpoint sha256 changed since training")
    params = json.loads((args.run / "params.json").read_text())
    if rr.sha256_file(args.run / "params.json") != rec["params"]["sha256"]:
        raise SystemExit("C4-lab params.json changed since training")
    model = cc.build_model("C4-lab")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)["trainable_state"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(k.startswith(("llama_proj.", "classifier.")) for k in missing):
        raise SystemExit("C4-lab checkpoint does not match the model (missing or unknown tensors)")
    model.to(args.device)
    model.eval()
    cfg = cc.TrainConfig(seed=seed, max_epochs=1, device=args.device, precision=rec.get("precision", "fp32"),
                         eval_batch_size=int(rec.get("eval_batch_size") or 512))
    access_id = None
    if args.split == "test":
        if args.out_dir is None:
            raise SystemExit("--split test needs --out-dir (a new directory; the frozen label set is read-only)")
        if Path(args.out_dir).resolve() == Path(args.labels_dir).resolve():
            raise SystemExit("--out-dir must differ from the frozen --labels-dir")
        if (Path(args.out_dir) / "label_manifest.json").exists():
            raise SystemExit(f"{args.out_dir} already holds a test label manifest")
        access_id = guard_split_access("test", args.test_run, args.reason, model_id="C4-lab", experiment="experiment2",
                                       analysis="inference", seeds=[seed], inputs_sha256=rec["checkpoint"]["sha256"],
                                       log_path=args.test_access_log or TEST_ACCESS_LOG)
    elif args.test_run or args.reason:
        raise SystemExit("--test-run/--reason are for --split test only")
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    ids = frame.loc[frame["split"] == args.split, "study_id"].tolist()
    cache = find_cache(args.split, "qformer", ids, manifest_sha=manifest_sha, transform=args.transform,
                       precision=args.feature_precision, cache_root=args.cache_root, subset_names=(None,),
                       allow_test=args.split == "test" and args.test_run)
    P = cc.predict_probs(model, feature_source(cache, ids, "qformer", True), cfg)
    out = cc.label_frame(ids, cc.binarize_with_params(P, params, seed))
    if args.split == "val":
        ref = pd.read_csv(args.run / "val_labels.csv", dtype={"study_id": "string"}).set_index("study_id")
        got = out.set_index("study_id")
        same_ids = set(ref.index.astype(str)) == set(got.index.astype(str))
        agree = float((got.loc[ref.index, list(cc.PRED_COLUMNS)].to_numpy() ==
                       ref[list(cc.PRED_COLUMNS)].to_numpy()).mean()) if same_ids else 0.0
        vp = pd.read_csv(args.run / "val_predictions.csv", dtype={"study_id": "string"}).set_index("study_id")
        max_abs = float(np.abs(vp.loc[ids, [c for c in vp.columns if c.startswith("prob_")]].to_numpy(float) - P).max())
        res = {"seed": seed, "split": "val", "n": len(ids), "same_study_set": same_ids, "label_cell_agreement": agree,
               "max_abs_prob_diff": max_abs, "pass": bool(same_ids and agree == 1.0 and max_abs <= 0.02),
               "finished_utc": rr.utc_stamp()}
        if args.out_dir is not None:
            Path(args.out_dir).mkdir(parents=True, exist_ok=True)
            (Path(args.out_dir) / "preflight_val.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res), flush=True)
        if not res["pass"]:
            raise SystemExit(4)
        return
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    out.to_csv(od / "test_labels.csv", index=False)
    test_man = {"gate": "Phase 7 C4-lab test labels", "seed": seed, "label_order": man.get("label_order"),
                "pred_columns": man.get("pred_columns"), "binarisation": man.get("binarisation"),
                "files": {"test": {"path": "test_labels.csv", "sha256": rr.sha256_file(od / "test_labels.csv"),
                                   "source_run": rec["run_id"], "created_utc": rr.utc_stamp()}},
                "derived_from": {"labels_dir": rr.repo_rel(args.labels_dir),
                                 "label_manifest_sha256": rr.sha256_file(man_path),
                                 "checkpoint_sha256": rec["checkpoint"]["sha256"],
                                 "params_sha256": rec["params"]["sha256"]},
                "test_access_id": access_id, "n_studies": len(ids),
                "mean_positive_labels": float(out["n_positive"].mean()), "finished_utc": rr.utc_stamp()}
    (od / "label_manifest.json").write_text(json.dumps(test_man, indent=2))
    print(f"[labels] test labels written ({len(out)} studies)", flush=True)


# ----------------------------------------------------------------- cli
def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--seed", type=int, default=20261015)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--manifest-sha256", default=None, help="tests only: expected manifest sha256 (default: the frozen hash)")
    p.add_argument("--generator-csv", type=Path, default=GENERATOR_CSV)
    p.add_argument("--checksums", type=Path, default=CHECKSUMS)
    p.add_argument("--cache-root", type=Path, default=None)
    p.add_argument("--transform", default=vb.DEFAULT_TRANSFORM, choices=vb.TRANSFORMS)
    p.add_argument("--feature-precision", default="fp16", choices=("fp16", "fp32"),
                   help="precision the feature cache was built with")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", default="fp32", choices=("fp32", "bf16"), help="training compute (C5: bf16 on GPU)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=None, help="override the variant's maximum epochs (debug)")
    p.add_argument("--max-steps-per-epoch", type=int, default=None, help="debug only")
    p.add_argument("--proj-init", type=Path, default=vb.MINIGPT4_PROJ_PATH)
    p.add_argument("--qformer-weights", type=Path, default=vb.BLIP2_QFORMER_PATH)
    p.add_argument("--no-verify-weights", action="store_true")
    p.add_argument("--runs-dir", type=Path, default=rr.RUNS_DIR)
    p.add_argument("--run-id", default=None)
    p.add_argument("--purpose", default="training")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--variant", required=True, choices=sorted(cc.VARIANTS))
    t.add_argument("--fold", type=int, default=None, choices=range(1, cc.CROSSFIT_K + 1))
    add_common(t)
    c = sub.add_parser("crossfit", help="5 C4-lab fold models + full model + label assembly for one seed")
    add_common(c)
    c.add_argument("--labels-dir", type=Path, default=None, help="default runs/c4lab_labels_seed<seed>")
    a = sub.add_parser("assemble-labels")
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--fold-run", action="append", required=True, help="k=RUN_DIR (5 times)")
    a.add_argument("--full-run", type=Path, required=True)
    a.add_argument("--labels-dir", type=Path, required=True)
    a.add_argument("--generator-csv", type=Path, default=GENERATOR_CSV)
    a.add_argument("--checksums", type=Path, default=CHECKSUMS)
    pl = sub.add_parser("predict-labels", help="Phase 7: C4-lab test labels (logged test access); val = preflight")
    pl.add_argument("--run", type=Path, required=True, help="full C4-lab run dir")
    pl.add_argument("--labels-dir", type=Path, required=True, help="frozen label set of the seed (read only)")
    pl.add_argument("--out-dir", type=Path, default=None, help="test: new directory for test_labels.csv + manifest")
    pl.add_argument("--expect-manifest-sha256", default=None, help="frozen label_manifest.json sha256 (freeze)")
    pl.add_argument("--seed", type=int, default=None, help="expected seed of the run")
    pl.add_argument("--split", default="test", choices=("test", "val"))
    pl.add_argument("--test-run", action="store_true")
    pl.add_argument("--reason", default=None)
    pl.add_argument("--test-access-log", type=Path, default=None, help="tests only")
    pl.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    pl.add_argument("--manifest-sha256", default=None, help="tests only: expected manifest sha256 (default: the frozen hash)")
    pl.add_argument("--cache-root", type=Path, default=None)
    pl.add_argument("--transform", default=vb.DEFAULT_TRANSFORM, choices=vb.TRANSFORMS)
    pl.add_argument("--feature-precision", default="fp16", choices=("fp16", "fp32"))
    pl.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if getattr(args, "device", "cpu").startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    if args.cmd == "train":
        run_train(args, variant=args.variant, fold=args.fold)
    elif args.cmd == "crossfit":
        base_id = args.run_id
        fold_runs = {}
        for k in range(1, cc.CROSSFIT_K + 1):
            args.run_id = f"{base_id}_fold{k}" if base_id else None
            fold_runs[k] = run_train(args, variant="C4-lab", fold=k)
        args.run_id = f"{base_id}_full" if base_id else None
        full = run_train(args, variant="C4-lab", fold=None)
        out = args.labels_dir or (Path(args.runs_dir) / f"c4lab_labels_seed{args.seed}")
        assemble_labels(args.seed, fold_runs, full, out, args.generator_csv, args.checksums)
    elif args.cmd == "assemble-labels":
        fold_runs = {}
        for item in args.fold_run:
            k, _, d = item.partition("=")
            fold_runs[int(k)] = Path(d)
        assemble_labels(args.seed, fold_runs, args.full_run, args.labels_dir, args.generator_csv, args.checksums)
    elif args.cmd == "predict-labels":
        run_predict_labels(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
