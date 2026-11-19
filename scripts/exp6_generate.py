#!/usr/bin/env python3
"""Experiment 6 G-ENC jobs on the frozen Exp 2b engine: greedy / sampled generation and teacher-forced rescoring.

``experiments/experiment6/DESIGN_DRAFT.md`` section 4 (U4, U5, U6a, U6b, G-ENC-cls, C0r floor). The model
is loaded by ``exp2b_generate_reports.load_trained`` (read only: frozen checkpoint, sha256 against the run
record, 4-bit Vicuna, LoRA, mlp2x_gelu projector, P7 bf16 cast). Nothing here changes G-ENC, its prompt,
decoding cap or labels; the stored Exp 2b generations are read, never rewritten.

Input: a *row manifest* (``scripts/exp6_run.py build``) with the columns of
``exp3_arm_e_generate.CONDITION_COLUMNS`` (``row_key, condition, study_id, subject_id, split, model, seed,
template, labels_json, image_source``); ``image_source`` is ``orig:<study_id>`` (the split's Exp 2b
RAD-DINO cache) or ``pert:<key>`` (an Exp 6 TTA cache, ``--perturbed-cache``).

Modes
-----
``generate``  greedy (default) or ``--sample`` (temperature 0.7, top-p 0.95, per-row seeded generator
              ``(--sample-seed, row_key)``, ``xraybench.fast_greedy.SamplingConfig``); P8 continuous loop,
              160 new tokens, prompt-length bucketing, generation batch 24 (frozen G-ENC value).
``rescore``   one teacher-forced forward per row with the stored report of ``--texts`` (by ``row_key``):
              token NLL / entropy statistics (``xraybench.exp6_lm``) and the G-ENC-cls probabilities
              (``generator_2b.classify``: projector + head, no LLM).

Rows are processed in chunks (``--chunk``) written as ``<name>.partNNNN.csv``; a restarted job skips
finished chunks (resume after a crash), and the final CSV is their concatenation. Test rows need
``--split test --test-run --reason``: the checkpoint is verified first, then one access is logged
(``experiment6``), then test features are read. Output is git-ignored; stdout carries counts only.
"""
from __future__ import annotations

import argparse
import importlib.util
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
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from xraybench import PROB_COLUMNS  # noqa: E402
from xraybench import exp6_lm as LM  # noqa: E402
from xraybench import generator as gm  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench import visual_backbone as vb  # noqa: E402
from xraybench.data import DEFAULT_MANIFEST, check_split_access, load_manifest  # noqa: E402

GEN_BATCH = 24                  # frozen G-ENC generation batch (TEST_FREEZE.json)
RESCORE_BATCH = 16
VRAM_CAP_MIB = 12288
MODULE_FILES = [Path(__file__), REPO_ROOT / "scripts" / "exp2b_generate_reports.py",
                REPO_ROOT / "scripts" / "exp3_arm_e_generate.py"] + [
    REPO_ROOT / "xraybench" / f for f in ("exp6_lm.py", "fast_greedy.py", "generator_2b.py", "generator.py",
                                          "generator_prompts.py", "feature_cache_2b.py")]
GCLS_COLUMNS = [c.replace("prob_", "gcls_prob_") for c in PROB_COLUMNS]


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
    p.add_argument("mode", choices=("generate", "rescore"))
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", default="ckpt100")
    p.add_argument("--expect-checkpoint-sha256", default=None)
    p.add_argument("--rows", type=Path, required=True, help="row manifest (CONDITION_COLUMNS)")
    p.add_argument("--texts", type=Path, default=None, help="rescore: generation CSV with row_key|study_id + generated_report")
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--test-run", action="store_true")
    p.add_argument("--reason", default=None)
    p.add_argument("--test-access-log", type=Path, default=None, help="tests only")
    p.add_argument("--analysis", default=None, help="access-log analysis name (test)")
    p.add_argument("--continue-access", default=None,
                   help="test: access id logged by the first process of the same planned access (T5: TTA cache); "
                        "verified in the log, no new row is written")
    p.add_argument("--perturbed-cache", type=Path, action="append", default=[])
    p.add_argument("--cache-root-2b", type=Path, default=None)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--sample-seed", type=int, default=20261015)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--chunk", type=int, default=2000)
    p.add_argument("--vram-cap-mib", type=int, default=VRAM_CAP_MIB)
    p.add_argument("--llm-path", type=Path, default=vb.VICUNA_RADIOLOGY_PATH)
    p.add_argument("--no-4bit", action="store_true", help="CPU tests only")
    p.add_argument("--precision", default="bf16", choices=("bf16", "fp16"))
    p.add_argument("--nonquant-dtype", default="bf16", choices=("fp32", "bf16"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--manifest-sha256", default=None, help="tests only")
    p.add_argument("--limit", type=int, default=None, help="val pipeline checks only")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=None, help="--smoke only")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--name", required=True)
    return p.parse_args(argv)


def _texts_for(args, cond: pd.DataFrame) -> List[str]:
    t = pd.read_csv(args.texts, dtype={"study_id": str, "row_key": str}, keep_default_na=False)
    key = "row_key" if "row_key" in t.columns and set(cond["row_key"]) <= set(t["row_key"]) else "study_id"
    if t[key].duplicated().any():
        raise SystemExit(f"--texts has duplicate {key} values")
    m = t.set_index(key)["generated_report"]
    ids = cond[key]
    if not set(ids) <= set(m.index):
        raise SystemExit("--texts lacks rows of the manifest")
    return [str(x) for x in m.loc[ids].tolist()]


def verify_continued_access(access_id: str, log_path=None) -> str:
    """The access id must be an experiment6 row of the test-access log (no new row is written)."""
    import csv

    from xraybench.evaluate import TEST_ACCESS_LOG

    path = Path(log_path or TEST_ACCESS_LOG)
    rows = list(csv.DictReader(open(path, newline=""))) if path.exists() else []
    if not any(r.get("access_id") == access_id and r.get("experiment") == "experiment6" for r in rows):
        raise SystemExit("--continue-access: id not found among the experiment6 rows of the test-access log")
    return access_id


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    if args.max_new_tokens is not None and not args.smoke:
        raise SystemExit("decoding is fixed a priori (P3); --max-new-tokens needs --smoke")
    if args.split == "test" and (args.smoke or args.limit is not None):
        raise SystemExit("no smoke / --limit settings on test")
    if args.split != "test" and (args.test_run or args.reason or args.continue_access):
        raise SystemExit("--test-run / --reason are for --split test only")
    if args.split == "test" and (not args.test_run or not (args.reason or "").strip()):
        raise SystemExit("--split test needs --test-run and --reason")
    if args.mode == "rescore" and (args.texts is None or args.sample):
        raise SystemExit("rescore needs --texts and takes no --sample")
    AE = load_script("exp3_arm_e_generate")
    cond = AE.read_conditions(args.rows)
    ins = AE.verify_inputs(args, cond)                       # checkpoint sha256 before any test access
    access = None
    if args.split == "test" and args.continue_access:
        access = verify_continued_access(args.continue_access, args.test_access_log)
    elif args.split == "test":
        from xraybench.evaluate import TEST_ACCESS_LOG, guard_split_access

        access = guard_split_access("test", args.test_run, args.reason, experiment="experiment6",
                                    analysis=args.analysis or args.mode, model_id="G-ENC", seeds=[ins["run_seed"]],
                                    config_hash=rr.sha256_file(Path(__file__)), inputs_sha256=rr.sha256_file(args.rows),
                                    log_path=args.test_access_log or TEST_ACCESS_LOG)
    allow_test = args.split == "test"
    check_split_access(args.split, allow_test)
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    if args.limit is not None:
        cond = cond.iloc[: args.limit].reset_index(drop=True)
    known = set(frame.loc[frame["split"] == args.split, "study_id"].astype(str))
    if not set(cond["study_id"]) <= known:
        raise SystemExit("row manifest has studies outside the split")
    if (cond["image_source"] == "none").any() or (cond["template"] != "label_injected").any():
        raise SystemExit("Experiment 6 rows always use the label_injected template with an image")
    texts = _texts_for(args, cond) if args.mode == "rescore" else None
    record: Dict[str, object] = {"created_utc": rr.utc_stamp(), "experiment": "experiment6", "mode": args.mode,
                                 "split": args.split, "manifest_sha256": manifest_sha, "code": rr.git_info(MODULE_FILES),
                                 "hardware": rr.hardware_info(), "test_access_id": access, "smoke": bool(args.smoke),
                                 "rows": {"path": rr.repo_rel(args.rows), "sha256": rr.sha256_file(args.rows),
                                          "n": int(len(cond)), "per_condition": cond["condition"].value_counts().to_dict()}}
    if args.texts is not None:
        record["texts"] = {"path": rr.repo_rel(args.texts), "sha256": rr.sha256_file(args.texts)}
    if torch.cuda.is_available() and args.device.startswith("cuda") and args.vram_cap_mib:
        torch.cuda.reset_peak_memory_stats()
        dev = torch.device(args.device)
        dev = dev if dev.index is not None else torch.device("cuda", torch.cuda.current_device())
        total_mib = torch.cuda.get_device_properties(dev).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_cap_mib / total_mib), dev)
        record["vram_cap_mib"] = args.vram_cap_mib
    GR = load_script("exp2b_generate_reports")
    t_load = time.time()
    model, variant, seed, ck_info, _ = GR.load_trained(args)
    record["load_seconds"] = time.time() - t_load
    if variant.name != "G-ENC" or variant.sources != ("raddino",):
        raise SystemExit(f"{variant.name} is not G-ENC")
    record["model"] = {"model_id": variant.name, **ck_info, **ins}
    W = load_script("exp3_arm_e_worker")
    orig_ids = sorted({s.partition(":")[2] for s in cond["image_source"] if s.startswith("orig:")})
    orig = W.orig_raddino_cache(args.split, orig_ids, manifest_sha, args.cache_root_2b) if orig_ids else None
    pert = [W.open_key_cache(d, allow_test=allow_test) for d in args.perturbed_cache]
    record["features"] = {"orig": orig.describe() if orig else None, "perturbed": [c.describe() for c in pert]}
    data = AE.ConditionRows(cond, orig, pert)
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.precision] if args.device.startswith("cuda") else None
    autocast = lambda: torch.autocast(torch.device(args.device).type, dtype=amp, enabled=amp is not None)  # noqa: E731
    max_new = args.max_new_tokens or variant.max_new_tokens
    from xraybench import fast_greedy as fg

    sampling = fg.SamplingConfig(args.temperature, args.top_p, args.sample_seed) if args.sample else None
    bs = args.batch_size or (GEN_BATCH if args.mode == "generate" else RESCORE_BATCH)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = max(1, math.ceil(len(cond) / args.chunk))
    t0 = time.time()
    stats_all = []
    for c in range(n_chunks):
        part = args.out_dir / f"{args.name}.part{c:04d}.csv"
        lo, hi = c * args.chunk, min(len(cond), (c + 1) * args.chunk)
        if part.exists() and len(pd.read_csv(part, usecols=["row_key"])) == hi - lo:
            continue
        idx_all = list(range(lo, hi))
        if args.mode == "generate":
            lengths = gm.prompt_lengths(model.tokenizer, [data.prompts[i] for i in idx_all],
                                        n_image_tokens=variant.n_image_tokens)
            order = [idx_all[j] for b in gm.length_buckets(lengths, bs, bucketing=True) for j in b]
            keys = [cond["row_key"].iat[i] for i in order]
            pos = {k: i for k, i in zip(keys, order)}

            def fetch(rkeys):
                rows = [pos[k] for k in rkeys]
                return [data.prompts[i] for i in rows], data.visual(rows)

            def on_admit():
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()

            with autocast():
                res, st = fg.FastGreedyDecoder(model, sampling=sampling).generate(
                    keys, fetch, batch_size=bs, max_new_tokens=max_new, refill=True, on_admit=on_admit)
            stats_all.append(st.as_dict())
            sub = cond.iloc[lo:hi]
            out = pd.DataFrame({"study_id": sub["study_id"].values, "subject_id": sub["subject_id"].values,
                                "split": args.split, "model_id": variant.name, "seed": seed,
                                "generated_report": [res[k]["text"] for k in sub["row_key"]],
                                "n_new_tokens": [res[k]["n_new_tokens"] for k in sub["row_key"]],
                                "stop_reason": [res[k]["stop_reason"] for k in sub["row_key"]],
                                "row_key": sub["row_key"].values, "condition": sub["condition"].values})
        else:
            recs, probs = [], []
            for b0 in range(lo, hi, bs):
                rows = list(range(b0, min(hi, b0 + bs)))
                vis = data.visual(rows)
                with torch.no_grad(), autocast():
                    recs += LM.rescore_batch(model, [data.prompts[i] for i in rows], vis, [texts[i] for i in rows])
                    probs.append(torch.sigmoid(model.classify(vis).float()).cpu().numpy())
            sub = cond.iloc[lo:hi]
            out = pd.DataFrame({"row_key": sub["row_key"].values, "study_id": sub["study_id"].values,
                                "condition": sub["condition"].values})
            for k in LM.STAT_COLUMNS:
                out[k] = [r[k] for r in recs]
            P = np.concatenate(probs)
            for j, col in enumerate(GCLS_COLUMNS):
                out[col] = P[:, j]
        out.to_csv(part, index=False)
        print(f"  chunk {c + 1}/{n_chunks} done ({hi} rows, {time.time() - t0:.0f} s)", flush=True)
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    run_s = time.time() - t0
    parts = [args.out_dir / f"{args.name}.part{c:04d}.csv" for c in range(n_chunks)]
    df = pd.concat([pd.read_csv(p, dtype={"study_id": str, "subject_id": str, "row_key": str}, keep_default_na=False)
                    for p in parts], ignore_index=True)
    if list(df["row_key"]) != list(cond["row_key"]):
        raise RuntimeError("chunk outputs do not reproduce the manifest row order")
    out_csv = args.out_dir / f"{args.name}.csv"
    df.to_csv(out_csv, index=False)
    for p in parts:
        p.unlink()
    agg: Dict[str, object] = {"n": int(len(df))}
    if args.mode == "generate":
        agg.update({"empty_output_rate": float((df["generated_report"].astype(str).str.strip() == "").mean()),
                    "mean_new_tokens": float(df["n_new_tokens"].mean()),
                    "stop_reason_counts": df["stop_reason"].value_counts().to_dict(),
                    "per_condition_n": df["condition"].value_counts().to_dict()})
        record["decoding"] = {"greedy": sampling is None, "sampling": None if sampling is None else
                              {"temperature": sampling.temperature, "top_p": sampling.top_p, "seed": sampling.seed,
                               "rng": "per-row numpy generator seeded by sha256(seed|row_key); inverse CDF"},
                              "max_new_tokens": max_new, "stop": ["###", "eos"], "batch_size": bs,
                              "decode_loop": "continuous", "length_bucketing": True, "nonquant_dtype": args.nonquant_dtype,
                              "decode_stats_chunks": stats_all}
    else:
        agg.update({"mean_tok_nll": float(df["tok_nll_mean"].mean()), "mean_tok_n": float(df["tok_n"].mean()),
                    "finding_nll_defined": float(df["tok_nll_mean_find"].notna().mean())})
        record["rescore"] = {"batch_size": bs, "layout": "build_sequences(targets) right-padded, bf16 autocast",
                             "columns": list(LM.STAT_COLUMNS) + GCLS_COLUMNS}
    record.update({"output": {"path": rr.repo_rel(out_csv), "sha256": rr.sha256_file(out_csv)}, "aggregates": agg,
                   "run_seconds": run_s, "seconds_per_row": run_s / max(len(df), 1), "peak_vram": rr.peak_vram(),
                   "finished_utc": rr.utc_stamp()})
    rr.write_record(args.out_dir / f"{args.name}.json", record)
    print(f"[done] exp6 {args.mode} {args.split}: {len(df)} rows, {run_s / max(len(df), 1):.3f} s/row", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
