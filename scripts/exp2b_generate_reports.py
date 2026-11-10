#!/usr/bin/env python3
"""Experiment 2b step 2: generate val reports with a G-ENC / G-FUSE checkpoint (P3/P7/P8 decoding).

STEP2_DESIGN_DRAFT section 5 (inference unchanged from G1): greedy, 160 new tokens, stop at
``###`` / EOS, non-quantised modules cast to bf16 (P7), batch 40 (32 under the step-1
out-of-memory rule), prompt-length bucketing with the arm's token count (145 / 81), the P8
continuous decoding loop (``xraybench.fast_greedy``), and the step-1 allocator cap of 12,288 MiB.
Injected val labels come from the label set of the checkpoint's seed (``--labels-dir``, the
``val`` file, hash-checked; the same set the training run used).

**Val only.** Step 2 makes no test access (design section 0): ``--split`` accepts ``val`` only and
every feature cache refuses test.

Populations: the 2,500-study val selection subset by default (A13); ``--study-list`` for another
frozen val list (e.g. ``experiments/experiment2b/subsets/val_official_validate_remaining.csv``
with ``--checksums experiments/experiment2b/subsets/checksums.sha256``); ``--full-split`` for full
val.

``--swap-images-seed S`` (descriptive swapped-image control, design 6): every study is decoded
with the visual features of another study of the same population (seeded derangement); prompts
and labels stay the study's own.

Output (git-ignored): ``<out-dir>/<name>.csv`` in the xraybench generation format (identical
columns to ``generate_reports.py``) and ``<name>.json`` with aggregates only. Text is never printed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from xraybench import generator as gm  # noqa: E402
from xraybench import generator_2b as g2  # noqa: E402
from xraybench import generator_data as gd  # noqa: E402
from xraybench import generator_prompts as gp  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench import visual_backbone as vb  # noqa: E402
from xraybench.data import DEFAULT_MANIFEST, check_split_access, load_manifest  # noqa: E402

import exp2b_train_generator as t2  # noqa: E402
import generate_reports as G  # noqa: E402  (Exp 2 population/format helpers, used read-only)

DEFAULT_OUT = t2.STEP2_RUNS / "generations"
GEN_COLUMNS = G.GEN_COLUMNS
GEN_VRAM_CAP_MIB = 12288
MODULE_FILES = [Path(__file__)] + [REPO_ROOT / "xraybench" / f for f in (
    "generator_2b.py", "feature_cache_2b.py", "generator.py", "generator_prompts.py", "generator_data.py",
    "visual_features.py", "fast_greedy.py")]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", required=True, help="ckpt50 | ckpt100")
    p.add_argument("--labels-dir", type=Path, default=None)
    p.add_argument("--c2comp-run", type=Path, default=None, help="default: the run recorded by the training run")
    p.add_argument("--split", default="val", choices=("val",))
    p.add_argument("--study-list", type=Path, default=None, help=f"default {G.VAL_SUBSET.name}")
    p.add_argument("--checksums", type=Path, default=G.CHECKSUMS)
    p.add_argument("--full-split", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--swap-images-seed", type=int, default=None, help="swapped-image control (descriptive)")
    p.add_argument("--batch-size", type=int, default=40)
    p.add_argument("--llm-path", type=Path, default=vb.VICUNA_RADIOLOGY_PATH)
    p.add_argument("--no-4bit", action="store_true", help="CPU tests only")
    p.add_argument("--precision", default="bf16", choices=("bf16", "fp16"))
    p.add_argument("--nonquant-dtype", default="bf16", choices=("fp32", "bf16"))
    p.add_argument("--vram-cap-mib", type=int, default=GEN_VRAM_CAP_MIB)
    p.add_argument("--length-bucketing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--decode-loop", default="continuous", choices=("hf", "pruned", "continuous"))
    p.add_argument("--refill-min", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--manifest-sha256", default=None, help="tests only")
    p.add_argument("--cache-root", type=Path, default=None)
    p.add_argument("--cache-root-2b", type=Path, default=None)
    p.add_argument("--transform", default=vb.DEFAULT_TRANSFORM, choices=vb.TRANSFORMS)
    p.add_argument("--feature-precision", default="fp16", choices=("fp16", "fp32"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=None, help="--smoke only")
    p.add_argument("--smoke-label-source", default=None, choices=("manifest_uzero",))
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--name", default=None)
    return p.parse_args(argv)


def precheck_run(args) -> dict:
    rec = json.loads((args.run_dir / "run_record.json").read_text())
    if rec.get("experiment") != "experiment2b" or rec.get("step") != "step2":
        raise SystemExit(f"{args.run_dir} is not an Exp 2b step-2 run (use generate_reports.py for Exp 2 runs)")
    if rec.get("stage") != "main":
        raise SystemExit("stage-1 (align) runs are not generated")
    return rec


def load_trained(args):
    rec = precheck_run(args)
    ckpts = {c["tag"]: c for c in rec.get("checkpoints", [])}
    if args.checkpoint not in ckpts:
        raise SystemExit(f"checkpoint {args.checkpoint!r} not in {sorted(ckpts)}")
    ck = ckpts[args.checkpoint]
    path = REPO_ROOT / ck["path"] if not Path(ck["path"]).is_absolute() else Path(ck["path"])
    if rr.sha256_file(path) != ck["sha256"]:
        raise SystemExit(f"checkpoint sha256 changed: {path}")
    payload = gm.load_checkpoint(path)
    if payload.get("smoke") and not args.smoke:
        raise SystemExit("this is a smoke checkpoint; pass --smoke (pipeline checks only)")
    variant = g2.get_variant_2b(payload["variant"], payload.get("enc_source") or "raddino")
    tok = gm.load_tokenizer(args.llm_path)
    quant = not args.no_4bit
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    llm = gm.load_vicuna(args.llm_path, quantize_4bit=quant, compute_dtype=dtype, for_training=False,
                         device_map={"": 0} if (quant and args.device.startswith("cuda")) else None,
                         torch_dtype=torch.float32)
    if not quant:
        llm = llm.to(args.device)
    if variant.lora:
        llm = gm.attach_lora(llm)
    model = g2.MultiSourceGenerator(llm, tok, variant, init_seed=int(payload["seed"]))
    model.load_trainable_state_dict(payload["trainable_state"])
    model.to_device_(args.device)
    cast = gm.cast_nonquantized_(model, torch.bfloat16) if args.nonquant_dtype == "bf16" else None
    model.eval()
    info = {"run_id": rec["run_id"], "checkpoint": args.checkpoint, "checkpoint_sha256": ck["sha256"],
            "step": payload["step"], "total_steps": payload["total_steps"], "variant": variant.name,
            "enc_source": payload.get("enc_source"), "n_image_tokens": variant.n_image_tokens,
            "smoke": bool(payload.get("smoke")), "nonquant_dtype": args.nonquant_dtype, "nonquant_cast": cast}
    return model, variant, int(payload["seed"]), info, rec


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    if args.max_new_tokens is not None and not args.smoke:
        raise SystemExit("decoding is fixed a priori (P3); --max-new-tokens needs --smoke")
    if args.smoke_label_source and not args.smoke:
        raise SystemExit("--smoke-label-source needs --smoke")
    if args.refill_min is not None and args.decode_loop != "continuous":
        raise SystemExit("--refill-min applies to --decode-loop continuous only")
    check_split_access(args.split, allow_test=False)          # val only (no test in step 2)
    precheck_run(args)
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    pop = G.population(args, frame)
    ids = pop["ids"]
    subjects = gd.subjects_for(frame, ids)
    record: Dict[str, object] = {"created_utc": rr.utc_stamp(), "experiment": "experiment2b", "step": "step2",
                                 "split": args.split, "population": pop["info"], "manifest_sha256": manifest_sha,
                                 "code": rr.git_info(MODULE_FILES), "hardware": rr.hardware_info(),
                                 "test_access_id": None, "smoke": bool(args.smoke)}
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        if args.vram_cap_mib:
            dev = torch.device(args.device)
            dev = dev if dev.index is not None else torch.device("cuda", torch.cuda.current_device())
            total_mib = torch.cuda.get_device_properties(dev).total_memory / 2**20
            torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_cap_mib / total_mib), dev)
            record["vram_cap_mib"] = args.vram_cap_mib
    t_load = time.time()
    model, variant, seed, ck_info, train_rec = load_trained(args)
    record["model"] = {"model_id": variant.name, **ck_info}
    record["load_seconds"] = time.time() - t_load

    labels = None
    if variant.needs_labels_infer:
        if args.smoke_label_source == "manifest_uzero":
            labels = G.smoke_val_labels(frame, ids)
            record["injected_labels"] = {"source": "SMOKE manifest_uzero (pipeline check only)"}
        elif args.labels_dir is None:
            raise SystemExit(f"{variant.name} injects labels: pass --labels-dir (seed {seed})")
        else:
            labels = gp.InjectedLabels.from_labels_dir(args.labels_dir, "val", seed=seed)
            tr = train_rec.get("injected_labels") or {}
            if tr.get("labels_dir") and tr["labels_dir"] != rr.repo_rel(args.labels_dir):
                raise SystemExit(f"--labels-dir differs from the training run's label set ({tr['labels_dir']})")
            record["injected_labels"] = {"labels_dir": rr.repo_rel(args.labels_dir), "sha256": labels.sha256}
    prompts = gp.PromptBuilder(variant, "infer", labels=labels)
    record["prompts"] = prompts.describe()

    c2 = None
    if "c2comp" in variant.sources:
        c2 = t2.c2comp_checkpoint(args.c2comp_run) if args.c2comp_run else train_rec.get("c2comp")
        if not c2 or c2["sha256"] != (train_rec.get("c2comp") or {}).get("sha256"):
            raise SystemExit("C2-comp checkpoint differs from the one the generator was trained with")
    feature_ids = list(ids)
    if args.swap_images_seed is not None:
        perm = g2.derangement(len(ids), args.swap_images_seed)
        feature_ids = [ids[j] for j in perm]
        record["swap_images"] = {"seed": args.swap_images_seed, "method": "seeded derangement over the population",
                                 "fixed_points": 0}
    caches = t2.open_caches(args, variant, args.split, sorted(set(feature_ids)), manifest_sha,
                            c2["sha256"] if c2 else None)
    record["features"] = {s: c.describe() for s, c in caches.items()}
    data = g2.MultiSourceStudySet(ids, subjects, np.zeros((len(ids), 14), np.float32), prompts, caches,
                                  feature_ids=feature_ids)
    bs = args.batch_size
    max_new = args.max_new_tokens or variant.max_new_tokens
    lengths = (gm.prompt_lengths(model.tokenizer, [prompts.build(s) for s in ids], n_image_tokens=variant.n_image_tokens)
               if args.length_bucketing else [0] * len(ids))
    batches = gm.length_buckets(lengths, bs, bucketing=args.length_bucketing)
    record["decoding"] = {"greedy": True, "max_new_tokens": max_new, "stop": ["###", "eos"], "repetition_penalty": 1.0,
                          "batch_size": bs, "padding": "left", "postprocess": variant.postprocess,
                          "length_bucketing": bool(args.length_bucketing), "nonquant_dtype": args.nonquant_dtype,
                          "decode_loop": args.decode_loop, "n_image_tokens": variant.n_image_tokens}
    if args.length_bucketing:
        record["decoding"]["prompt_length"] = {"min": int(min(lengths)), "max": int(max(lengths)),
                                               "mean": float(np.mean(lengths))}
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.precision] if args.device.startswith("cuda") else None
    autocast = lambda: torch.autocast(torch.device(args.device).type, dtype=amp, enabled=amp is not None)  # noqa: E731
    slots: List[object] = [None] * len(ids)
    t0 = time.time()
    if args.decode_loop == "hf":
        for idx in batches:
            b = data.batch(np.asarray(idx))
            with autocast():
                out = model.generate(b.prompts, b.qformer, max_new_tokens=max_new)
            for i, r in zip(idx, out):
                slots[i] = r
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
    else:
        from xraybench import fast_greedy as fg

        order = [i for idx in batches for i in idx]
        progress = {"done": 0, "tok": 0}

        def fetch(rows):
            b = data.batch(np.asarray(rows))
            return b.prompts, b.qformer

        def on_admit():
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

        def on_finish(_key, r):
            progress["done"] += 1
            progress["tok"] += r["n_new_tokens"]
            if progress["done"] % (10 * bs) == 0:
                print(f"  {progress['done']}/{len(ids)} generated, {progress['tok'] / (time.time() - t0):.0f} new tok/s",
                      flush=True)

        with autocast():
            res, stats = fg.FastGreedyDecoder(model).generate(
                order, fetch, batch_size=bs, max_new_tokens=max_new, refill=args.decode_loop == "continuous",
                refill_min=args.refill_min, on_admit=on_admit, on_finish=on_finish)
        for i, r in res.items():
            slots[i] = r
        record["decoding"]["decode_stats"] = stats.as_dict()
        if args.decode_loop == "continuous":
            record["decoding"]["refill_min"] = args.refill_min or max(1, bs // 8)
    gen_s = time.time() - t0
    if any(r is None for r in slots):
        raise RuntimeError("a study was not generated")
    tag = "_swap" if args.swap_images_seed is not None else ""
    name = args.name or "_".join(str(x) for x in (variant.name, f"seed{seed}", args.split,
                                                  pop["info"].get("name", "full"), args.checkpoint)) + tag
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"{name}.csv"
    model_id = variant.name + tag
    df = pd.DataFrame({"study_id": ids, "subject_id": subjects, "split": args.split, "model_id": model_id, "seed": seed,
                       "generated_report": [r["text"] for r in slots],
                       "n_new_tokens": [r["n_new_tokens"] for r in slots],
                       "stop_reason": [r["stop_reason"] for r in slots]})[GEN_COLUMNS]
    df.to_csv(out_csv, index=False)
    n_new = df["n_new_tokens"].to_numpy(dtype=float)
    record.update({
        "output": {"path": rr.repo_rel(out_csv), "sha256": rr.sha256_file(out_csv), "columns": GEN_COLUMNS},
        "aggregates": {"n": len(df), "empty_output_rate": float((df["generated_report"].str.strip() == "").mean()),
                       "mean_new_tokens": float(n_new.mean()) if len(n_new) else None,
                       "median_new_tokens": float(np.median(n_new)) if len(n_new) else None,
                       "stop_reason_counts": df["stop_reason"].value_counts().to_dict()},
        "generation_seconds": gen_s, "new_tokens_per_s_g": float(n_new.sum() / max(gen_s, 1e-9)),
        "seconds_per_study": gen_s / max(len(df), 1), "peak_vram": rr.peak_vram(), "finished_utc": rr.utc_stamp()})
    rr.write_record(args.out_dir / f"{name}.json", record)
    print(f"[done] {model_id} seed {seed} {args.split}: {len(df)} reports, empty rate "
          f"{record['aggregates']['empty_output_rate']:.3f}, g = {record['new_tokens_per_s_g']:.0f} new tok/s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
