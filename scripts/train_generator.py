#!/usr/bin/env python3
"""Train one report generator variant (G0b, G1, G2, G3, G4) for 1 epoch on the generator set.

Recipe (DESIGN.md section 2, P3; identical for every variant):
* data: ``generator_train_40pct.csv`` (35,106 studies, sha256-verified), cached Q-Former
  features, ``report_target`` text (in memory only), U-Zero labels for BCE;
* injected labels (G1, G4, G3): the **out-of-fold** C4-lab labels of the same seed
  (``--labels-dir`` with ``label_manifest.json``; gate G-LAB, leakage-checked per study);
* AdamW lr 1e-4, weight decay 0.01, 3% linear warm-up then cosine to 0, gradient clip 1.0,
  effective batch 16 (``--micro-batch`` x accumulation), 1 epoch, bf16 autocast, gradient
  checkpointing, Vicuna_Radiology 4-bit NF4 (+ LoRA r16/a32/0.05 on 7 module types);
* checkpoints at 50% and 100% of the optimizer steps (section 8); variants with a classifier
  head also write full-val classifier predictions per checkpoint (G1-cls / G4-cls selection).

Logs: ``train_log.jsonl`` (one line per optimizer step: losses, lr, grad norm, sequence and
target token counts, seconds) and a ``run_record.json`` like ``train_image_classifier.py``
with the measured sustained trained-token rate *r* (non-padding sequence tokens per second,
including image and prompt tokens) for G-SMOKE. No report text is ever printed or logged.

``--smoke`` (G-SMOKE only): allows ``--max-minutes`` / ``--max-optimizer-steps``, a
non-standard effective batch, and ``--smoke-label-source manifest_uzero`` (prompt labels from
the U-Zero reference labels, because C4-lab labels exist only after Phase 3). Smoke runs are
marked as such in the record and are pipeline checks only.

Example (env xrb-llm; GPU)::

  python scripts/train_generator.py --variant G1 --seed 20261015 \\
      --labels-dir experiments/experiment2/runs/c4lab_labels_seed20261015 --micro-batch 4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from xraybench import LABELS, PROTOCOL_PATH, PROTOCOL_SHA256  # noqa: E402
from xraybench import generator as gm  # noqa: E402
from xraybench import generator_data as gd  # noqa: E402
from xraybench import generator_prompts as gp  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench import visual_backbone as vb  # noqa: E402
from xraybench import visual_features as vf  # noqa: E402
from xraybench.cached_classifiers import PRED_COLUMNS, verify_label_manifest  # noqa: E402
from xraybench.data import DEFAULT_MANIFEST, load_manifest, load_study_list  # noqa: E402

SUBSETS = REPO_ROOT / "experiments" / "experiment2" / "subsets"
GENERATOR_CSV = SUBSETS / "generator_train_40pct.csv"
CHECKSUMS = SUBSETS / "checksums.sha256"
MODULE_FILES = [Path(__file__)] + [REPO_ROOT / "xraybench" / f for f in (
    "generator.py", "generator_prompts.py", "generator_data.py", "visual_features.py", "cached_classifiers.py",
    "run_records.py", "visual_backbone.py")]
PRECISIONS = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, choices=sorted(gp.VARIANTS))
    p.add_argument("--seed", type=int, default=20261015)
    p.add_argument("--labels-dir", type=Path, default=None, help="C4-lab label set of this seed (G1/G3/G4)")
    p.add_argument("--llm-path", type=Path, default=vb.VICUNA_RADIOLOGY_PATH)
    p.add_argument("--proj-init", default=str(vb.MINIGPT4_PROJ_PATH),
                   help="MiniGPT-4 llama_proj checkpoint; 'random' only for CPU tests")
    p.add_argument("--no-verify-weights", action="store_true")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--manifest-sha256", default=None, help="tests only: expected manifest sha256 (default: the frozen hash)")
    p.add_argument("--generator-csv", type=Path, default=GENERATOR_CSV)
    p.add_argument("--checksums", type=Path, default=CHECKSUMS)
    p.add_argument("--cache-root", type=Path, default=None)
    p.add_argument("--transform", default=vb.DEFAULT_TRANSFORM, choices=vb.TRANSFORMS)
    p.add_argument("--feature-precision", default="fp16", choices=("fp16", "fp32"))
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--effective-batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--precision", default="bf16", choices=sorted(PRECISIONS))
    p.add_argument("--checkpoint-fracs", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--no-4bit", action="store_true", help="CPU tests only: unquantised LLM")
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--val-cls-batch", type=int, default=512)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--smoke", action="store_true", help="G-SMOKE pipeline run (see docstring)")
    p.add_argument("--smoke-label-source", default=None, choices=("manifest_uzero",))
    p.add_argument("--max-optimizer-steps", type=int, default=None, help="--smoke only")
    p.add_argument("--max-minutes", type=float, default=None, help="--smoke only")
    p.add_argument("--runs-dir", type=Path, default=rr.RUNS_DIR)
    p.add_argument("--run-id", default=None)
    p.add_argument("--purpose", default="training")
    return p.parse_args(argv)


def validate_args(args, variant: gp.GeneratorVariant) -> None:
    if not args.smoke:
        if args.max_optimizer_steps or args.max_minutes or args.smoke_label_source:
            raise SystemExit("--max-optimizer-steps / --max-minutes / --smoke-label-source need --smoke")
        if args.effective_batch != 16:
            raise SystemExit("the prespecified effective batch is 16 (P3)")
        if sorted(args.checkpoint_fracs) != [0.5, 1.0]:
            raise SystemExit("the prespecified checkpoints are 50% and 100% of the steps (section 8)")
    if args.effective_batch % args.micro_batch:
        raise SystemExit("--effective-batch must be a multiple of --micro-batch")
    if variant.needs_labels_train and args.labels_dir is None and args.smoke_label_source is None:
        raise SystemExit(f"{variant.name} needs --labels-dir (cross-fitted C4-lab labels, gate G-LAB)")
    if not variant.needs_labels_train and args.labels_dir is not None:
        raise SystemExit(f"{variant.name} is trained label-free; do not pass --labels-dir")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")


def smoke_labels(frame: pd.DataFrame, gen_df: pd.DataFrame) -> gp.InjectedLabels:
    """G-SMOKE only: prompt labels = U-Zero reference labels (pipeline/throughput check)."""
    lab = frame.set_index("study_id").loc[gen_df["study_id"].tolist()]
    df = pd.DataFrame({"study_id": gen_df["study_id"].astype(str).tolist(),
                       "cv_fold": gen_df["cv_fold"].astype(int).tolist(),
                       "source_fold_model": gen_df["cv_fold"].astype(int).tolist()})
    for c, lc in zip(PRED_COLUMNS, [f"label_{n.lower().replace(' ', '_')}" for n in LABELS]):
        df[c] = lab[lc].to_numpy().astype(int)
    return gp.InjectedLabels.from_frame(df, "crossfit_train", seed=-1, source="SMOKE:manifest_uzero")


def build_model(args, variant: gp.GeneratorVariant):
    tok = gm.load_tokenizer(args.llm_path)
    quant = not args.no_4bit
    llm = gm.load_vicuna(args.llm_path, quantize_4bit=quant, compute_dtype=PRECISIONS[args.precision] or torch.float32,
                         device_map={"": 0} if (quant and args.device.startswith("cuda")) else None,
                         for_training=True, gradient_checkpointing=not args.no_gradient_checkpointing,
                         torch_dtype=None if quant else torch.float32)
    if not quant:
        llm = llm.to(args.device)
    if variant.lora:
        llm = gm.attach_lora(llm)
    proj_init, proj_info = None, {"source": "none (no image path)"}
    if variant.use_image:
        if args.proj_init == "random":
            proj_info = {"source": "random (tests only)"}
        else:
            proj_init = vb.load_llama_proj_init(args.proj_init, None if args.no_verify_weights else vb.MINIGPT4_PROJ_SHA256)
            proj_info = {"source": rr.repo_rel(args.proj_init), "sha256": vb.MINIGPT4_PROJ_SHA256,
                         "digest_weight": vb.tensor_digest(proj_init["weight"])}
    model = gm.XRayGenerator(llm, tok, variant, proj_init=proj_init)
    if model.llama_proj is not None:
        model.llama_proj.to(args.device)
    if model.classifier is not None:
        model.classifier.to(args.device)
    got, want = model.trainable_groups(), gp.TRAINABLE_MATRIX[variant.name]
    if got != want:
        raise SystemExit(f"trainable modules {sorted(got)} != DESIGN matrix {sorted(want)} for {variant.name}")
    return model, tok, proj_info


def llm_record(path: Path) -> Dict[str, object]:
    files = {}
    for name in ("config.json", "generation_config.json", "tokenizer.model", "tokenizer_config.json",
                 "special_tokens_map.json", "pytorch_model.bin.index.json"):
        f = Path(path) / name
        if f.exists():
            files[name] = rr.sha256_file(f)
    shards = {f.name: f.stat().st_size for f in sorted(Path(path).glob("pytorch_model-*.bin"))}
    return {"path": rr.repo_rel(path), "file_sha256": files, "shard_bytes": shards,
            "shard_sha256_reference": "EXTERNAL_MODELS.md section 2.3 (identical to the XRayGPT release)"}


@torch.no_grad()
def val_classifier_predictions(model, val_cache: vf.FeatureCache, val_ids: List[str], device: str, amp, bs: int):
    model.eval()
    out = []
    for s in range(0, len(val_ids), bs):
        q = torch.from_numpy(np.asarray(val_cache.get(val_ids[s:s + bs]), dtype=np.float32)).to(device)
        with torch.autocast(torch.device(device).type, dtype=amp, enabled=amp is not None):
            logits = model.classify(q)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    model.train()
    return np.concatenate(out).astype(np.float64)


def main(argv=None) -> int:
    args = parse_args(argv)
    variant = gp.VARIANTS[args.variant]
    validate_args(args, variant)
    if rr.sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise SystemExit("EVALUATION_PROTOCOL.md does not match its frozen SHA-256")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % 2**32)
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    _, gen_sha = load_study_list(args.generator_csv, checksums_path=args.checksums)
    gen_df = gd.read_generator_csv(args.generator_csv)
    train_ids = gen_df["study_id"].astype(str).tolist()
    if not frame.set_index("study_id").loc[train_ids, "split"].eq("train").all():
        raise SystemExit("generator studies must all be locked-train studies")

    labels, label_info = None, None
    if variant.needs_labels_train:
        if args.smoke_label_source == "manifest_uzero":
            labels = smoke_labels(frame, gen_df)
            label_info = {"source": "SMOKE manifest_uzero (pipeline check only, not a valid G1 run)"}
        else:
            man = verify_label_manifest(args.labels_dir)
            labels = gp.InjectedLabels.from_labels_dir(args.labels_dir, "crossfit_train", seed=args.seed)
            label_info = {"labels_dir": rr.repo_rel(args.labels_dir), "crossfit_sha256": labels.sha256,
                          "manifest_sha256": rr.sha256_file(Path(args.labels_dir) / "label_manifest.json"),
                          "seed": man["seed"]}
    gp.check_training_labels(labels, gen_df, variant)          # leakage guard (A14)
    prompts = gp.PromptBuilder(variant, "train", labels=labels)

    cache_kw = dict(manifest_sha=manifest_sha, transform=args.transform, precision=args.feature_precision,
                    cache_root=args.cache_root)
    train_cache = vf.locate_cache("train", "qformer", train_ids, **cache_kw) if variant.use_image else None
    val_ids = frame.loc[frame["split"] == "val", "study_id"].astype(str).tolist()
    val_cache = (vf.locate_cache("val", "qformer", val_ids, subset_names=(None,), **cache_kw)
                 if variant.head else None)
    targets = gd.load_report_targets(args.manifest, train_ids, expected_sha256=args.manifest_sha256)
    data = gd.GeneratorStudySet(train_ids, gd.subjects_for(frame, train_ids), gd.labels_for(frame, train_ids),
                                prompts, train_cache, targets)

    model, tok, proj_info = build_model(args, variant)
    amp = PRECISIONS[args.precision] if args.device.startswith("cuda") else None
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    n = len(data)
    total_steps = math.ceil(n / args.effective_batch)
    warmup = int(args.warmup_frac * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, rr.lr_lambda_factory(total_steps, warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp is torch.float16))
    ckpt_steps = {max(1, math.ceil(f * total_steps)): f for f in args.checkpoint_fracs}
    accum = args.effective_batch // args.micro_batch

    run_id = args.run_id or f"{variant.name}_seed{args.seed}_{rr.utc_stamp()}{'_smoke' if args.smoke else ''}"
    run_dir = Path(args.runs_dir) / run_id
    if run_dir.exists():
        raise SystemExit(f"run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    counts = model.parameter_counts()
    record = {
        "run_id": run_id, "purpose": args.purpose, "smoke": bool(args.smoke), "created_utc": rr.utc_stamp(),
        "experiment": "experiment2", "model_id": variant.name, "variant": vars(variant) | {"trainable": sorted(variant.trainable)},
        "seed": args.seed, "dataloader_seed": args.seed, "code": rr.git_info(MODULE_FILES),
        "manifest_sha256": manifest_sha, "protocol_sha256": PROTOCOL_SHA256,
        "subset": {"type": "study_list", "path": rr.repo_rel(args.generator_csv), "sha256": gen_sha,
                   "n_studies": n, "n_patients": int(gen_df["subject_id"].nunique())},
        "features": {"train": train_cache.describe() if train_cache else None,
                     "val": val_cache.describe() if val_cache else None},
        "prompts": prompts.describe() | {"all_template_sha256": gp.template_hashes()},
        "injected_labels": label_info,
        "target": {"column": gd.TARGET_COLUMN, "max_txt_len": model.max_txt_len, "end_sym": gm.END_SYM,
                   "end_ids": model.end_ids},
        "model": {"llm": llm_record(args.llm_path), "quantization": None if args.no_4bit else
                  {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "double_quant": True,
                   "compute_dtype": args.precision},
                  "gradient_checkpointing": not args.no_gradient_checkpointing,
                  "lora": {"r": gm.LORA_R, "alpha": gm.LORA_ALPHA, "dropout": gm.LORA_DROPOUT,
                           "targets": list(gm.LORA_TARGETS)} if variant.lora else None,
                  "proj_init": proj_info, "parameter_counts": counts,
                  "trainable_groups": sorted(model.trainable_groups()),
                  "trainable_parameters": int(sum(p.numel() for p in params)),
                  "losses": list(variant.losses), "cls_loss_weight": model.cls_loss_weight},
        "hardware": rr.hardware_info(), "precision": args.precision, "device": args.device,
        "micro_batch": args.micro_batch, "grad_accumulation": accum, "effective_batch": args.effective_batch,
        "optimizer": {"name": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay, "betas": [0.9, 0.999],
                      "grad_clip": args.grad_clip},
        "schedule": {"type": "linear_warmup_cosine_to_0", "warmup_steps": warmup, "total_steps": total_steps,
                     "epochs": 1, "checkpoint_steps": {str(k): v for k, v in ckpt_steps.items()}},
        "test_inference": False, "checkpoints": [],
    }
    rr.write_record(run_dir / "run_record.json", record)
    print(f"[run] {run_id}: {n} studies, {total_steps} optimizer steps (micro {args.micro_batch} x accum {accum}), "
          f"trainable {record['model']['trainable_parameters']:,} params {sorted(model.trainable_groups())}", flush=True)

    order = gd.epoch_order(n, args.seed)
    log_f = open(run_dir / "train_log.jsonl", "a")
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    model.train()
    t_start = time.time()
    train_seconds, tot_seq, tot_tgt, tot_samples = 0.0, 0, 0, 0
    window = {"seq": 0, "tgt": 0, "samples": 0, "seconds": 0.0, "loss": []}
    losses_all: List[float] = []
    step, stop_reason = 0, "epoch_complete"
    for step in range(1, total_steps + 1):
        t0 = time.time()
        group = order[(step - 1) * args.effective_batch: step * args.effective_batch]
        opt.zero_grad(set_to_none=True)
        acc = {"loss": 0.0, "lm": 0.0, "bce": 0.0, "seq": 0, "tgt": 0}
        for m in range(0, len(group), args.micro_batch):
            idx = group[m:m + args.micro_batch]
            batch = data.batch(idx)
            with torch.autocast(torch.device(args.device).type, dtype=amp, enabled=amp is not None):
                out = model(batch)
            w = len(idx) / len(group)
            scaler.scale(out["loss"] * w).backward()
            acc["loss"] += float(out["loss"]) * w
            acc["lm"] += float(out["lm"]) * w if out["lm"] is not None else 0.0
            acc["bce"] += float(out["bce"]) * w if out["bce"] is not None else 0.0
            acc["seq"] += out["stats"].get("n_seq_tokens", 0)
            acc["tgt"] += out["stats"].get("n_target_tokens", 0)
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
        scaler.step(opt)
        scaler.update()
        sched.step()
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.time() - t0
        if not math.isfinite(acc["loss"]):
            stop_reason = "non_finite_loss"
        train_seconds += dt
        tot_seq += acc["seq"]
        tot_tgt += acc["tgt"]
        tot_samples += len(group)
        losses_all.append(acc["loss"])
        for k, v in (("seq", acc["seq"]), ("tgt", acc["tgt"]), ("samples", len(group)), ("seconds", dt)):
            window[k] += v
        window["loss"].append(acc["loss"])
        entry = {"step": step, "loss": acc["loss"], "lm": acc["lm"] if "lm" in variant.losses else None,
                 "bce": acc["bce"] if "bce" in variant.losses else None, "lr": sched.get_last_lr()[0],
                 "grad_norm": gnorm, "seq_tokens": acc["seq"], "target_tokens": acc["tgt"], "samples": len(group),
                 "seconds": dt, "elapsed": time.time() - t_start}
        log_f.write(json.dumps(entry) + "\n")
        log_f.flush()
        if step % args.log_every == 0 or step == 1:
            vram = rr.peak_vram()
            print(f"  step {step}/{total_steps} loss {np.mean(window['loss']):.4f} lr {entry['lr']:.2e} "
                  f"r {window['seq'] / max(window['seconds'], 1e-9):.0f} tok/s (target "
                  f"{window['tgt'] / max(window['seconds'], 1e-9):.0f}) "
                  f"{window['samples'] / max(window['seconds'], 1e-9):.2f} samples/s"
                  + (f" peak {vram['reserved_mib']:.0f} MiB" if vram else ""), flush=True)
            window = {"seq": 0, "tgt": 0, "samples": 0, "seconds": 0.0, "loss": []}
        smoke_stop = args.smoke and ((args.max_optimizer_steps and step >= args.max_optimizer_steps) or
                                     (args.max_minutes and (time.time() - t_start) / 60 >= args.max_minutes))
        if stop_reason == "non_finite_loss":
            break
        if step in ckpt_steps or smoke_stop:
            tag = f"ckpt{int(round(100 * ckpt_steps[step]))}" if step in ckpt_steps else f"smoke_step{step}"
            path = run_dir / f"{tag}.pt"
            torch.save(gm.checkpoint_payload(model, step=step, total_steps=total_steps, tag=tag,
                                             extra={"seed": args.seed, "run_id": run_id, "smoke": bool(args.smoke)}),
                       path)
            ck = {"tag": tag, "step": step, "fraction": step / total_steps, "path": rr.repo_rel(path),
                  "sha256": rr.sha256_file(path)}
            if variant.head and val_cache is not None:
                P = val_classifier_predictions(model, val_cache, val_ids, args.device, amp, args.val_cls_batch)
                pred = run_dir / f"val_cls_predictions_{tag}.csv"
                ck["val_cls_predictions"] = {"path": rr.repo_rel(pred), "sha256": rr.write_prob_predictions(
                    pred, val_ids, gd.subjects_for(frame, val_ids), "val", P, f"{variant.name}-cls", args.seed)}
                ck["val_macro_auroc_9"] = rr.macro_auroc(gd.labels_for(frame, val_ids), P)["macro_auroc_9"]
                print(f"  [{tag}] full-val classifier macro-AUROC-9 {ck['val_macro_auroc_9']:.4f}", flush=True)
            record["checkpoints"].append(ck)
            rr.write_record(run_dir / "run_record.json", record)
        if smoke_stop:
            stop_reason = "smoke_limit"
            break
    log_f.close()
    k = max(1, len(losses_all) // 10)
    record["throughput"] = {
        "optimizer_steps_run": step, "samples": tot_samples, "train_seconds": train_seconds,
        "wall_seconds": time.time() - t_start,
        "trained_tokens_per_s_r": tot_seq / max(train_seconds, 1e-9),
        "target_tokens_per_s": tot_tgt / max(train_seconds, 1e-9),
        "samples_per_s": tot_samples / max(train_seconds, 1e-9),
        "mean_seq_tokens_per_sample": tot_seq / max(tot_samples, 1),
        "definition_r": "non-padding LLM input tokens (BOS + prompt + 32 image + target) per second of optimizer-step time",
    }
    record["loss_trend"] = {"first_decile_mean": float(np.mean(losses_all[:k])) if losses_all else None,
                            "last_decile_mean": float(np.mean(losses_all[-k:])) if losses_all else None,
                            "all_finite": bool(np.isfinite(losses_all).all()) if losses_all else False,
                            "slope_per_1k_steps": float(np.polyfit(np.arange(len(losses_all)), losses_all, 1)[0] * 1000)
                            if len(losses_all) > 2 else None}
    record["peak_vram"] = rr.peak_vram()
    record["stop_reason"] = stop_reason
    record["finished_utc"] = rr.utc_stamp()
    rr.write_record(run_dir / "run_record.json", record)
    rr.append_runs_jsonl(args.runs_dir, record)
    print(f"[done] {run_id}: {stop_reason}; r = {record['throughput']['trained_tokens_per_s_r']:.0f} tok/s; "
          f"loss {record['loss_trend']['first_decile_mean']} -> {record['loss_trend']['last_decile_mean']}", flush=True)
    return 0 if stop_reason != "non_finite_loss" else 2


if __name__ == "__main__":
    raise SystemExit(main())
