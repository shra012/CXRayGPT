#!/usr/bin/env python3
"""Generate reports for val (or, in Phase 7 only, test) with a trained generator or an external model.

Sources
-------
``--source trained``  a ``train_generator.py`` checkpoint (``--run-dir`` + ``--checkpoint ckpt50|ckpt100``).
                      ``--inference-variant`` selects the inference-only rows that reuse a
                      checkpoint: ``G2+inj`` (G2 checkpoint, injected prompt; legacy zero-shot
                      injection) and ``G5`` (G1 checkpoint, injected prompt + evidence block from
                      the legacy retriever; ``--rag-top-k {3,5} --rag-chunking {sentence600,char400}``).
``--source g0a``      released XRayGPT (P5): released ``llama_proj`` + Vicuna_Radiology fp16.
``--source ext``      LLaVA-Rad (P5): own preprocessing from the JPEGs, batch 1, fp16.

Decoding is fixed (P3 / P5): greedy; 160 new tokens for trained generators, 300 for G0a, 256 for
EXT; stop at ``###`` (or ``</s>``/EOS). ``--decode-loop`` picks the implementation of that greedy
loop: ``hf`` (default; ``transformers.generate``, every batch runs until its longest row stops),
``pruned`` (``xraybench.fast_greedy``: finished rows are dropped from the batch and KV cache after
every step) or ``continuous`` (pruned + freed slots refilled from the queue of pending studies).
The non-HF loops are for trained generators and G0a, not EXT; they become a default only via a
protocol record after ``scripts/check_pruned_decoding.py`` passes. Injected labels come from the
C4-lab label set of the checkpoint's seed (``--labels-dir``; the ``val`` file, or ``test`` in Phase 7), hash-checked.

Populations: by default the val selection subset (``val_selection_subset.csv``, 2,500 studies,
sha256-verified, A13); ``--full-split`` for full val (G1 and G0b selected checkpoints only,
section 8). External models: at most 500 val-subset studies (A15; ``--limit``).

Test (Phase 7 only): ``--split test --test-run --reason "..."`` passes through
``xraybench.evaluate.guard_split_access`` (one logged access per invocation) and reads the
separate test feature cache.

Experiment 3 (``--conditions``, trained generators only): one invocation covers every condition
row of a frozen condition manifest for one (model, seed) (``scripts/run_experiment3.py
build-final``). Each row names its template (the model's own, or ``label_only`` /
``label_free`` for G1's LO / IO conditions), its ``{labels}`` list, and its image source:
``orig:<study_id>`` (the split's Experiment 2 feature cache; donors for S / SW),
``pert:<key>`` (an Experiment 3 perturbed-feature cache, ``--perturbed-cache``) or ``none``.
Rows with and without image tokens are decoded in separate passes (G1's LO rows run with the
image path switched off). The decoding rule is P3/P7/P8, unchanged. Test rows need
``--test-run --reason`` and log one access under ``experiment3``. Output: the usual columns plus
``row_key, condition`` (one row per manifest row, manifest order). Without ``--conditions``
nothing below changes.

Output (git-ignored, local only): ``<out-dir>/<name>.csv`` in the xraybench generation
prediction format (``study_id, subject_id, split, model_id, seed, generated_report`` +
``n_new_tokens, stop_reason``) and ``<name>.json`` with aggregates only (counts, empty-output
rate, token statistics, generation rate *g* in new tokens/s, peak VRAM, hashes). Text is never
printed.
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

from xraybench import generator as gm  # noqa: E402
from xraybench import generator_data as gd  # noqa: E402
from xraybench import generator_prompts as gp  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench import visual_backbone as vb  # noqa: E402
from xraybench import visual_features as vf  # noqa: E402
from xraybench.data import DEFAULT_IMAGE_ROOT, DEFAULT_MANIFEST, check_split_access, load_manifest, load_study_list  # noqa: E402

SUBSETS = REPO_ROOT / "experiments" / "experiment2" / "subsets"
VAL_SUBSET = SUBSETS / "val_selection_subset.csv"
CHECKSUMS = SUBSETS / "checksums.sha256"
DEFAULT_OUT = rr.RUNS_DIR / "generations"
EXTERNAL_VAL_LIMIT = 500
GEN_COLUMNS = ["study_id", "subject_id", "split", "model_id", "seed", "generated_report", "n_new_tokens", "stop_reason"]
MODULE_FILES = [Path(__file__)] + [REPO_ROOT / "xraybench" / f for f in (
    "generator.py", "generator_prompts.py", "generator_data.py", "external_models.py", "rag_hook.py",
    "visual_features.py", "fast_greedy.py")]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, choices=("trained", "g0a", "ext"))
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--checkpoint", default=None, help="checkpoint tag, e.g. ckpt50 / ckpt100")
    p.add_argument("--inference-variant", default=None, choices=("G2+inj", "G5"))
    p.add_argument("--labels-dir", type=Path, default=None)
    p.add_argument("--rag-top-k", type=int, default=None)
    p.add_argument("--rag-chunking", default=None)
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--study-list", type=Path, default=None, help=f"default for val: {VAL_SUBSET.name}")
    p.add_argument("--full-split", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="first N studies of the list (pipeline checks)")
    p.add_argument("--test-run", action="store_true")
    p.add_argument("--reason", default=None)
    p.add_argument("--test-access-log", type=Path, default=None, help="tests only (default: the xraybench log)")
    p.add_argument("--batch-size", type=int, default=None,
                   help="default 40 (trained; P7 + addendum 2026-10-17: 48 exceeded the VRAM limit), 1 (g0a/ext)")
    p.add_argument("--llm-path", type=Path, default=vb.VICUNA_RADIOLOGY_PATH)
    p.add_argument("--no-4bit", action="store_true", help="CPU tests only")
    p.add_argument("--precision", default="bf16", choices=("bf16", "fp16"), help="4-bit compute dtype (trained)")
    p.add_argument("--nonquant-dtype", default="bf16", choices=("fp32", "bf16"),
                   help="trained generators: dtype of the non-quantised modules (proj, head, LoRA, norms, "
                        "embeddings, lm_head) at inference. bf16 = P7 (equivalence check passed, "
                        "P7_EQUIVALENCE.md); fp32 = as trained (P6(6))")
    p.add_argument("--vram-cap-mib", type=int, default=14336,
                   help="CUDA: cap the torch caching allocator (set_per_process_memory_fraction) so fragmentation "
                        "frees cached blocks, or fails loudly, instead of spilling into WSL shared memory. "
                        "Default 14,336 = the 14,848 MiB nvidia-smi limit (P6(8)) minus ~0.5 GB CUDA context; 0 = off")
    p.add_argument("--length-bucketing", action=argparse.BooleanOptionalAction, default=True,
                   help="P7 (trained generators): batch studies sorted by prompt length (output order unchanged)")
    p.add_argument("--decode-loop", default=None, choices=("hf", "pruned", "continuous"),
                   help="greedy loop implementation (same decoding rule): hf = transformers.generate (P3/P7 as "
                        "run so far); pruned = drop finished rows each step (xraybench.fast_greedy); continuous = "
                        "pruned + refill freed slots from the pending queue. Not for --source ext. Default (P8): "
                        "continuous for --source trained, hf otherwise")
    p.add_argument("--refill-min", type=int, default=None,
                   help="continuous only: refill when at least this many slots are free (default batch // 8)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--manifest-sha256", default=None, help="tests only: expected manifest sha256 (default: the frozen hash)")
    p.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    p.add_argument("--checksums", type=Path, default=CHECKSUMS)
    p.add_argument("--cache-root", type=Path, default=None)
    p.add_argument("--transform", default=vb.DEFAULT_TRANSFORM, choices=vb.TRANSFORMS)
    p.add_argument("--feature-precision", default="fp16", choices=("fp16", "fp32"))
    p.add_argument("--smoke", action="store_true", help="allow smoke checkpoints (G-SMOKE)")
    p.add_argument("--max-new-tokens", type=int, default=None, help="--smoke only")
    p.add_argument("--smoke-label-source", default=None, choices=("manifest_uzero",),
                   help="--smoke only: prompt labels = U-Zero reference labels (C4-lab labels do not exist yet)")
    p.add_argument("--conditions", type=Path, default=None,
                   help="Experiment 3: condition manifest CSV for one (model, seed) (run_experiment3.py build-final)")
    p.add_argument("--conditions-sha256", default=None, help="expected SHA-256 of --conditions (orchestrator)")
    p.add_argument("--perturbed-cache", type=Path, action="append", default=[],
                   help="Experiment 3: perturbed-feature cache directory (repeatable) for pert:<key> image sources")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--name", default=None)
    return p.parse_args(argv)


def population(args, frame: pd.DataFrame) -> Dict[str, object]:
    split_rows = frame[frame["split"] == args.split]
    if args.full_split:
        ids, info = split_rows["study_id"].astype(str).tolist(), {"type": "full_split"}
    else:
        path = args.study_list or (VAL_SUBSET if args.split == "val" else None)
        if path is None:
            ids, info = split_rows["study_id"].astype(str).tolist(), {"type": "full_split"}
        else:
            ids, sha = load_study_list(path, checksums_path=args.checksums)
            known = set(split_rows["study_id"].astype(str))
            if not set(ids) <= known:
                raise SystemExit(f"{path.name}: studies outside split {args.split}")
            info = {"type": "study_list", "name": Path(path).stem, "sha256": sha}
    if args.limit is not None:
        ids = ids[: args.limit]
        info["limit"] = args.limit
    info["n_studies"] = len(ids)
    return {"ids": ids, "info": info}


def smoke_val_labels(frame: pd.DataFrame, ids: List[str]) -> gp.InjectedLabels:
    from xraybench import LABEL_COLUMNS

    lab = frame.set_index("study_id").loc[ids, list(LABEL_COLUMNS)].to_numpy().astype(int)
    df = pd.DataFrame({"study_id": ids})
    for j, c in enumerate(gp.PRED_COLUMNS):
        df[c] = lab[:, j]
    return gp.InjectedLabels.from_frame(df, "val", seed=-1, source="SMOKE:manifest_uzero")


def load_trained(args, *, split: str):
    if args.run_dir is None or args.checkpoint is None:
        raise SystemExit("--source trained needs --run-dir and --checkpoint")
    rec = json.loads((args.run_dir / "run_record.json").read_text())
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
    base = gp.VARIANTS[payload["variant"]]
    infer = base
    if args.inference_variant:
        infer = gp.INFERENCE_VARIANTS[args.inference_variant]
        if infer.base != base.name:
            raise SystemExit(f"{infer.name} reuses a {infer.base} checkpoint, not {base.name}")
    tok = gm.load_tokenizer(args.llm_path)
    quant = not args.no_4bit
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    # Non-quantised weights in fp32, as after prepare_model_for_kbit_training in training.
    llm = gm.load_vicuna(args.llm_path, quantize_4bit=quant, compute_dtype=dtype, for_training=False,
                         device_map={"": 0} if (quant and args.device.startswith("cuda")) else None,
                         torch_dtype=torch.float32)
    if not quant:
        llm = llm.to(args.device)
    if base.lora:
        llm = gm.attach_lora(llm)
    model = gm.XRayGenerator(llm, tok, base)
    model.load_trainable_state_dict(payload["trainable_state"])
    for mod in (model.llama_proj, model.classifier):
        if mod is not None:
            mod.to(args.device)
    cast = None
    if args.nonquant_dtype != "fp32":
        cast = gm.cast_nonquantized_(model, {"bf16": torch.bfloat16}[args.nonquant_dtype])
    model.eval()
    seed = int(payload["seed"])
    info = {"run_id": rec["run_id"], "checkpoint": args.checkpoint, "checkpoint_sha256": ck["sha256"],
            "step": payload["step"], "total_steps": payload["total_steps"], "base_variant": base.name,
            "smoke": bool(payload.get("smoke")), "nonquant_dtype": args.nonquant_dtype, "nonquant_cast": cast}
    return model, infer, seed, info


# ------------------------------------------------------------------ Experiment 3 conditions
CONDITION_COLUMNS = ["row_key", "condition", "study_id", "subject_id", "split", "model", "seed", "template",
                     "labels_json", "image_source"]
EXP3_EXTRA_TEMPLATES = {"G1": ("label_only", "label_free")}     # LO / IO conditions (DESIGN_DRAFT 3)


def read_conditions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in CONDITION_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"condition manifest lacks columns {missing}")
    if df["row_key"].duplicated().any():
        raise SystemExit("condition manifest has duplicate row_key values")
    return df


class _ConditionData:
    """Prompt parts and Q-Former features for condition rows (by row index)."""

    def __init__(self, cond: pd.DataFrame, orig_cache, pert_caches):
        self.prompts = []
        cache_texts: Dict[str, str] = {}
        for t, lab in zip(cond["template"], cond["labels_json"]):
            if t not in cache_texts:
                cache_texts[t] = gp.load_template(t)[0]
            labels = None if lab in ("", "null") else json.loads(lab)
            self.prompts.append(gp.render(cache_texts[t], t, labels=labels))
        self.sources = cond["image_source"].tolist()
        self.orig, self.pert = orig_cache, pert_caches

    def qformer(self, rows: List[int]):
        out = []
        for i in rows:
            kind, _, key = self.sources[i].partition(":")
            if kind == "orig":
                out.append(np.asarray(self.orig.get([key])[0], dtype=np.float32))
            elif kind == "pert":
                cache = next((c for c in self.pert if key in c.row_of), None)
                if cache is None:
                    raise SystemExit(f"perturbed feature {key!r} is in none of the --perturbed-cache directories")
                out.append(np.asarray(cache.get([key])[0], dtype=np.float32))
            else:
                raise RuntimeError("image rows must have an orig: or pert: source")
        return torch.from_numpy(np.stack(out))


def precheck_conditions(args) -> None:
    """Cheap consistency checks of a condition manifest (no model, no features, no test data)."""
    cond = read_conditions(args.conditions)
    if set(cond["split"]) != {args.split}:
        raise SystemExit(f"condition manifest rows must all be split={args.split!r}")
    if args.run_dir is None or args.checkpoint is None:
        raise SystemExit("--source trained needs --run-dir and --checkpoint")
    rec = json.loads((args.run_dir / "run_record.json").read_text())
    model_id, seed = rec.get("model_id"), rec.get("seed")
    if model_id is not None and set(cond["model"]) != {str(model_id)}:
        raise SystemExit(f"condition manifest is for {sorted(set(cond['model']))}, the run is {model_id}")
    if seed is not None and set(cond["seed"]) != {str(seed)}:
        raise SystemExit(f"condition manifest seeds {sorted(set(cond['seed']))} differ from the run seed {seed}")


def run_conditions(args, frame: pd.DataFrame, manifest_sha: str, access_id, allow_test: bool) -> int:
    """Experiment 3: generate every row of a condition manifest with one trained checkpoint."""
    import dataclasses

    cond = read_conditions(args.conditions)
    if args.limit is not None:
        cond = cond.iloc[: args.limit].reset_index(drop=True)
    model, variant, seed, ck_info = load_trained(args, split=args.split)
    if set(cond["model"]) != {variant.name} or set(cond["seed"]) != {str(seed)}:
        raise SystemExit(f"condition manifest is for {sorted(set(cond['model']))} seeds {sorted(set(cond['seed']))}, "
                         f"checkpoint is {variant.name} seed {seed}")
    if set(cond["split"]) != {args.split}:
        raise SystemExit(f"condition manifest rows must all be split={args.split!r}")
    known = set(frame.loc[frame["split"] == args.split, "study_id"].astype(str))
    if not set(cond["study_id"]) <= known:
        raise SystemExit("condition manifest has studies outside the split")
    allowed = {variant.infer_template, *EXP3_EXTRA_TEMPLATES.get(variant.name, ())}
    bad = sorted(set(cond["template"]) - allowed)
    if bad:
        raise SystemExit(f"templates {bad} are not allowed for {variant.name}")
    has_img = cond["image_source"] != "none"
    dropped = 0
    if not variant.use_image:
        # G3 has no image path; only its sanity condition G3-ID attaches an image, which is dropped
        stray = has_img & (cond["condition"] != "G3-ID")
        if stray.any():
            raise SystemExit(f"{variant.name} has no image path; {int(stray.sum())} rows name an image source")
        dropped = int(has_img.sum())
        has_img = pd.Series(False, index=cond.index)
    orig_ids = sorted({s.partition(":")[2] for s in cond.loc[has_img, "image_source"] if s.startswith("orig:")})
    record: Dict[str, object] = {"created_utc": rr.utc_stamp(), "experiment": "experiment3", "split": args.split,
                                 "manifest_sha256": manifest_sha, "code": rr.git_info(MODULE_FILES),
                                 "hardware": rr.hardware_info(), "test_access_id": access_id, "smoke": bool(args.smoke),
                                 "conditions": {"path": rr.repo_rel(args.conditions),
                                                "sha256": rr.sha256_file(args.conditions), "rows": int(len(cond)),
                                                "image_rows": int(has_img.sum()), "dropped_image_sources": dropped,
                                                "per_condition": cond["condition"].value_counts().to_dict()}}
    record["model"] = {"model_id": variant.name, **ck_info}
    if torch.cuda.is_available() and args.device.startswith("cuda") and args.vram_cap_mib:
        torch.cuda.reset_peak_memory_stats()
        dev = torch.device(args.device)
        dev = dev if dev.index is not None else torch.device("cuda", torch.cuda.current_device())
        total_mib = torch.cuda.get_device_properties(dev).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_cap_mib / total_mib), dev)
        record["vram_cap_mib"] = args.vram_cap_mib
    orig_cache = None
    if orig_ids:
        orig_cache = vf.locate_cache(args.split, "qformer", orig_ids, manifest_sha=manifest_sha, transform=args.transform,
                                     precision=args.feature_precision, cache_root=args.cache_root,
                                     subset_names=(None,), allow_test=allow_test)
        record["features"] = orig_cache.describe()
    pert = []
    for d in args.perturbed_cache:
        meta = json.loads((Path(d) / "meta.json").read_text())
        csplit = meta.get("config", {}).get("split")
        if csplit == "test" and not allow_test:
            raise SystemExit("a test perturbed-feature cache needs --split test --test-run")
        c = vf.FeatureCache(d, split=csplit, allow_test=csplit == "test")
        for k in ("transform", "precision"):
            want = args.transform if k == "transform" else args.feature_precision
            if c.meta["config"].get(k) != want:
                raise SystemExit(f"perturbed cache {d}: {k} {c.meta['config'].get(k)!r} != {want!r}")
        pert.append(c)
    record["perturbed_features"] = [c.describe() for c in pert]
    data = _ConditionData(cond, orig_cache, pert)
    bs = args.batch_size or 40
    max_new = args.max_new_tokens or variant.max_new_tokens
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.precision] if args.device.startswith("cuda") else None
    autocast = lambda: torch.autocast(torch.device(args.device).type, dtype=amp,  # noqa: E731
                                      enabled=amp is not None)
    slots: List[object] = [None] * len(cond)
    passes = []
    t0 = time.time()
    base_variant = model.variant
    for with_image in (True, False):
        idx_all = [i for i in range(len(cond)) if bool(has_img.iat[i]) == with_image]
        if not idx_all:
            continue
        if not with_image and base_variant.use_image:      # G1 LO: switch the image path off for this pass
            model.variant = dataclasses.replace(base_variant, use_image=False)
        try:
            n_img = 32 if with_image else 0
            if args.length_bucketing:
                lengths = gm.prompt_lengths(model.tokenizer, [data.prompts[i] for i in idx_all], n_image_tokens=n_img)
            else:
                lengths = [0] * len(idx_all)
            batches = [[idx_all[j] for j in b] for b in gm.length_buckets(lengths, bs, bucketing=args.length_bucketing)]

            def fetch(rows, _img=with_image):
                return [data.prompts[i] for i in rows], (data.qformer(rows) if _img else None)

            if args.decode_loop == "hf":
                for idx in batches:
                    prompts, q = fetch(idx)
                    with autocast():
                        out = model.generate(prompts, q, max_new_tokens=max_new)
                    for i, r in zip(idx, out):
                        slots[i] = r
                    if args.device.startswith("cuda"):
                        torch.cuda.empty_cache()
                stats = None
            else:
                from xraybench import fast_greedy as fg

                order = [i for idx in batches for i in idx]

                def on_admit():
                    if args.device.startswith("cuda"):
                        torch.cuda.empty_cache()

                with autocast():
                    res, st = fg.FastGreedyDecoder(model).generate(
                        order, fetch, batch_size=bs, max_new_tokens=max_new, refill=args.decode_loop == "continuous",
                        refill_min=args.refill_min, on_admit=on_admit)
                for i, r in res.items():
                    slots[i] = r
                stats = st.as_dict()
            passes.append({"image_tokens": with_image, "rows": len(idx_all), "decode_stats": stats})
            print(f"  pass image={with_image}: {len(idx_all)} rows done", flush=True)
        finally:
            model.variant = base_variant
    gen_s = time.time() - t0
    if any(r is None for r in slots):
        raise RuntimeError("a condition row was not generated")
    record["decoding"] = {"greedy": True, "max_new_tokens": max_new, "stop": ["###", "eos"], "repetition_penalty": 1.0,
                          "batch_size": bs, "padding": "left", "postprocess": variant.postprocess,
                          "length_bucketing": bool(args.length_bucketing), "nonquant_dtype": args.nonquant_dtype,
                          "decode_loop": args.decode_loop, "passes": passes,
                          "refill_min": (args.refill_min or max(1, bs // 8)) if args.decode_loop == "continuous" else None}
    name = args.name or f"{variant.name}_seed{seed}_{args.split}_exp3"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"{name}.csv"
    df = pd.DataFrame({"study_id": cond["study_id"], "subject_id": cond["subject_id"], "split": args.split,
                       "model_id": variant.name, "seed": seed,
                       "generated_report": [r["text"] for r in slots],
                       "n_new_tokens": [r["n_new_tokens"] for r in slots],
                       "stop_reason": [r["stop_reason"] for r in slots],
                       "row_key": cond["row_key"], "condition": cond["condition"]})
    df.to_csv(out_csv, index=False)
    n_new = df["n_new_tokens"].to_numpy(dtype=float)
    per_cond = {c: {"n": int(len(g)), "empty_output_rate": float((g["generated_report"].str.strip() == "").mean()),
                    "mean_new_tokens": float(g["n_new_tokens"].mean())} for c, g in df.groupby("condition")}
    record.update({"output": {"path": rr.repo_rel(out_csv), "sha256": rr.sha256_file(out_csv),
                              "columns": list(df.columns)},
                   "aggregates": {"n": len(df), "per_condition": per_cond,
                                  "empty_output_rate": float((df["generated_report"].str.strip() == "").mean()),
                                  "mean_new_tokens": float(n_new.mean()) if len(n_new) else None,
                                  "stop_reason_counts": df["stop_reason"].value_counts().to_dict()},
                   "generation_seconds": gen_s, "new_tokens_per_s_g": float(n_new.sum() / max(gen_s, 1e-9)),
                   "seconds_per_study": gen_s / max(len(df), 1), "peak_vram": rr.peak_vram(),
                   "finished_utc": rr.utc_stamp()})
    rr.write_record(args.out_dir / f"{name}.json", record)
    print(f"[done] {variant.name} seed {seed} {args.split}: {len(df)} condition rows; record "
          f"{args.out_dir / (name + '.json')}", flush=True)
    return 0


def _log_test_access(args, model_id: str, seed, inputs_sha256: str = ""):
    """Experiment 2 test generation: one logged access, after the model is loaded and verified and
    before any test feature, label or image is read (DESIGN 9.3). None on val."""
    if args.split != "test":
        return None
    from xraybench.evaluate import TEST_ACCESS_LOG, guard_split_access

    return guard_split_access("test", args.test_run, args.reason, experiment="experiment2", analysis="generation",
                              model_id=model_id, seeds=[seed] if seed is not None else [],
                              config_hash=rr.sha256_file(Path(__file__)), inputs_sha256=inputs_sha256,
                              log_path=args.test_access_log or TEST_ACCESS_LOG)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    if args.max_new_tokens is not None and not args.smoke:
        raise SystemExit("decoding is fixed a priori (P3/P5); --max-new-tokens needs --smoke")
    if args.smoke_label_source and (not args.smoke or args.split != "val"):
        raise SystemExit("--smoke-label-source is for --smoke val pipeline checks only")
    if args.decode_loop is None:  # P8 default
        args.decode_loop = "continuous" if args.source == "trained" else "hf"
    if args.source == "ext" and args.decode_loop != "hf":
        raise SystemExit("EXT (LLaVA-Rad) runs its own HF generate at batch 1; --decode-loop must be hf")
    if args.refill_min is not None and args.decode_loop != "continuous":
        raise SystemExit("--refill-min applies to --decode-loop continuous only")
    if args.conditions is not None:
        if args.source != "trained" or args.inference_variant or args.full_split or args.study_list or args.smoke_label_source:
            raise SystemExit("--conditions is for --source trained only, without --inference-variant, --full-split, "
                             "--study-list or --smoke-label-source")
        if args.conditions_sha256 and rr.sha256_file(args.conditions) != args.conditions_sha256:
            raise SystemExit("condition manifest sha256 differs from --conditions-sha256")
        precheck_conditions(args)          # before any test access is logged
    access_id = None
    if args.split == "test" and args.conditions is not None:
        from xraybench.evaluate import guard_split_access

        access_id = guard_split_access("test", args.test_run, args.reason, experiment="experiment3",
                                       analysis="generation", model_id=args.inference_variant or args.source,
                                       config_hash=rr.sha256_file(Path(__file__)),
                                       inputs_sha256=rr.sha256_file(args.conditions))
    elif args.split == "test" and (not args.test_run or not (args.reason or "").strip()):
        from xraybench.evaluate import guard_split_access

        guard_split_access("test", args.test_run, args.reason)    # raises TestAccessError; nothing is logged
    allow_test = args.split == "test" and args.test_run
    check_split_access(args.split, allow_test)
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    if args.conditions is not None:
        return run_conditions(args, frame, manifest_sha, access_id, allow_test)
    pop = population(args, frame)
    ids = pop["ids"]
    if args.source in ("g0a", "ext") and args.split == "val":
        if pop["info"].get("name") != VAL_SUBSET.stem or len(ids) > EXTERNAL_VAL_LIMIT:
            raise SystemExit(f"A15: external models get at most {EXTERNAL_VAL_LIMIT} val-selection-subset studies "
                             "(pipeline check); use --limit")
    subjects = gd.subjects_for(frame, ids)

    record: Dict[str, object] = {"created_utc": rr.utc_stamp(), "experiment": "experiment2", "split": args.split,
                                 "population": pop["info"], "manifest_sha256": manifest_sha,
                                 "code": rr.git_info(MODULE_FILES), "hardware": rr.hardware_info(),
                                 "test_access_id": access_id, "smoke": bool(args.smoke)}
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        if args.vram_cap_mib:
            dev = torch.device(args.device)
            dev = dev if dev.index is not None else torch.device("cuda", torch.cuda.current_device())
            total_mib = torch.cuda.get_device_properties(dev).total_memory / 2**20
            torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_cap_mib / total_mib), dev)
            record["vram_cap_mib"] = args.vram_cap_mib
    results: List[Dict[str, object]] = []
    t_load = time.time()
    if args.source == "ext":
        from xraybench.external_models import LlavaRadAdapter

        adapter = LlavaRadAdapter(device=args.device)
        model_id, seed, bs = "EXT", 0, 1
        record["model"] = {"model_id": model_id, **adapter.record()}
        record["load_seconds"] = time.time() - t_load
        access_id = record["test_access_id"] = _log_test_access(args, model_id, None)
        paths = frame.set_index("study_id").loc[ids, "relative_image_path"].tolist()
        t0 = time.time()
        for s in range(0, len(ids)):
            results += adapter.generate([args.image_root / paths[s]])
        gen_s = time.time() - t0
    else:
        if args.source == "g0a":
            from xraybench.external_models import build_g0a

            model, g0a_info = build_g0a(args.llm_path)
            variant, seed, model_id = gp.INFERENCE_VARIANTS["G0a"], 0, "G0a"
            record["model"] = {"model_id": model_id, **g0a_info}
            bs = args.batch_size or 1
        else:
            model, variant, seed, ck_info = load_trained(args, split=args.split)
            model_id = variant.name
            record["model"] = {"model_id": model_id, **ck_info}
            bs = args.batch_size or 40
        record["load_seconds"] = time.time() - t_load
        access_id = record["test_access_id"] = _log_test_access(args, model_id, seed if args.source == "trained" else None,
                                                                record["model"].get("checkpoint_sha256", ""))
        labels = None
        if variant.needs_labels_infer:
            if args.smoke_label_source == "manifest_uzero":
                labels = smoke_val_labels(frame, ids)
                record["injected_labels"] = {"source": "SMOKE manifest_uzero (pipeline check only)"}
            elif args.labels_dir is None:
                raise SystemExit(f"{variant.name} injects labels: pass --labels-dir (C4-lab, seed {seed})")
            else:
                labels = gp.InjectedLabels.from_labels_dir(args.labels_dir, args.split, seed=seed)
                record["injected_labels"] = {"labels_dir": rr.repo_rel(args.labels_dir), "sha256": labels.sha256}
        evidence_fn = None
        if variant.rag:
            from xraybench.rag_hook import EvidenceRetriever, RagConfig

            if args.rag_top_k is None or args.rag_chunking is None:
                raise SystemExit("G5 needs --rag-top-k and --rag-chunking (grid of DESIGN section 2)")
            evidence_fn = EvidenceRetriever(RagConfig(args.rag_top_k, args.rag_chunking))
            record["rag"] = evidence_fn.record
            model_id = f"G5_{evidence_fn.cfg.name}"
            record["model"]["model_id"] = model_id
        prompts = gp.PromptBuilder(variant, "infer", labels=labels, evidence_fn=evidence_fn)
        record["prompts"] = prompts.describe()
        cache = None
        if variant.use_image:
            cache = vf.locate_cache(args.split, "qformer", ids, manifest_sha=manifest_sha, transform=args.transform,
                                    precision=args.feature_precision, cache_root=args.cache_root,
                                    subset_names=(None,), allow_test=allow_test)
            record["features"] = cache.describe()
        data = gd.GeneratorStudySet(ids, subjects, np.zeros((len(ids), 14), np.float32), prompts, cache, None)
        max_new = args.max_new_tokens or variant.max_new_tokens
        bucketing = bool(args.length_bucketing and args.source == "trained")
        if bucketing:
            lengths = gm.prompt_lengths(model.tokenizer, [prompts.build(s) for s in ids],
                                        n_image_tokens=32 if variant.use_image else 0)
        else:
            lengths = [0] * len(ids)
        batches = gm.length_buckets(lengths, bs, bucketing=bucketing)
        record["decoding"] = {"greedy": True, "max_new_tokens": max_new, "stop": ["###", "eos"],
                              "repetition_penalty": 1.0, "batch_size": bs, "padding": "left",
                              "postprocess": variant.postprocess, "length_bucketing": bucketing,
                              "nonquant_dtype": args.nonquant_dtype if args.source == "trained" else None,
                              "decode_loop": args.decode_loop}
        if bucketing:
            record["decoding"]["prompt_length"] = {"min": int(min(lengths)), "max": int(max(lengths)),
                                                   "mean": float(np.mean(lengths))}
        amp = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.precision] if args.device.startswith("cuda") else None
        slots: List[object] = [None] * len(ids)
        done = 0
        autocast = lambda: torch.autocast(torch.device(args.device).type, dtype=amp,  # noqa: E731
                                          enabled=amp is not None and args.source == "trained")
        t0 = time.time()
        if args.decode_loop == "hf":
            for k, idx in enumerate(batches):
                b = data.batch(np.asarray(idx))
                with autocast():
                    out = model.generate(b.prompts, b.qformer, max_new_tokens=max_new)
                for i, r in zip(idx, out):
                    slots[i] = r
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()      # KV caches differ per batch: release fragments between batches
                done += len(idx)
                if k % 10 == 0:
                    n_tok = sum(r["n_new_tokens"] for r in slots if r is not None)
                    print(f"  {done}/{len(ids)} generated, {n_tok / (time.time() - t0):.0f} new tok/s", flush=True)
        else:
            from xraybench import fast_greedy as fg

            order = [i for idx in batches for i in idx]      # bucketed order; consecutive groups = the HF batches
            progress = {"done": 0, "tok": 0}

            def fetch(rows):
                b = data.batch(np.asarray(rows))
                return b.prompts, b.qformer

            def on_admit():
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()      # as between HF batches: release KV fragments at each admission

            def on_finish(_key, r):
                progress["done"] += 1
                progress["tok"] += r["n_new_tokens"]
                if progress["done"] % (10 * bs) == 0:
                    print(f"  {progress['done']}/{len(ids)} generated, "
                          f"{progress['tok'] / (time.time() - t0):.0f} new tok/s", flush=True)

            with autocast():
                res, stats = fg.FastGreedyDecoder(model).generate(
                    order, fetch, batch_size=bs, max_new_tokens=max_new, refill=args.decode_loop == "continuous",
                    refill_min=args.refill_min, on_admit=on_admit, on_finish=on_finish)
            for i, r in res.items():
                slots[i] = r
            hf_row_steps = sum(len(idx) * max(res[i]["n_new_tokens"] for i in idx) for idx in batches)
            record["decoding"]["decode_stats"] = {**stats.as_dict(), "hf_row_steps_same_outputs": int(hf_row_steps)}
            if args.decode_loop == "continuous":
                record["decoding"]["refill_min"] = args.refill_min or max(1, bs // 8)
        gen_s = time.time() - t0
        if any(r is None for r in slots):
            raise RuntimeError("length bucketing lost a study")
        results = slots
    name = args.name or "_".join(str(x) for x in (model_id, f"seed{seed}", args.split,
                                                  pop["info"].get("name", "full"),
                                                  record["model"].get("checkpoint") or args.source))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"{name}.csv"
    df = pd.DataFrame({"study_id": ids, "subject_id": subjects, "split": args.split, "model_id": model_id, "seed": seed,
                       "generated_report": [r["text"] for r in results],
                       "n_new_tokens": [r["n_new_tokens"] for r in results],
                       "stop_reason": [r["stop_reason"] for r in results]})[GEN_COLUMNS]
    df.to_csv(out_csv, index=False)
    n_new = np.array([r["n_new_tokens"] for r in results], dtype=float)
    record.update({
        "output": {"path": rr.repo_rel(out_csv), "sha256": rr.sha256_file(out_csv), "columns": GEN_COLUMNS},
        "aggregates": {"n": len(df), "empty_output_rate": float((df["generated_report"].str.strip() == "").mean()),
                       "mean_new_tokens": float(n_new.mean()) if len(n_new) else None,
                       "median_new_tokens": float(np.median(n_new)) if len(n_new) else None,
                       "stop_reason_counts": df["stop_reason"].value_counts().to_dict()},
        "generation_seconds": gen_s, "new_tokens_per_s_g": float(n_new.sum() / max(gen_s, 1e-9)),
        "seconds_per_study": gen_s / max(len(df), 1), "peak_vram": rr.peak_vram(), "finished_utc": rr.utc_stamp(),
    })
    rr.write_record(args.out_dir / f"{name}.json", record)
    print(f"[done] {model_id} seed {seed} {args.split}: {len(df)} reports, empty rate "
          f"{record['aggregates']['empty_output_rate']:.3f}, g = {record['new_tokens_per_s_g']:.0f} new tok/s; "
          f"record {args.out_dir / (name + '.json')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
