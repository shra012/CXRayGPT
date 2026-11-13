#!/usr/bin/env python3
"""Experiment 3 arm E (A-E3-2): generate every condition row of a G-ENC condition manifest (Exp 2b engine).

One invocation per (G-ENC, seed 20261015) covers every row of the frozen arm-E condition manifest
(``scripts/run_experiment3_arm_e.py build-final``), as ``generate_reports.py --conditions`` does for the
G1 arm. The model is loaded by ``exp2b_generate_reports.load_trained`` (used read-only: the frozen
checkpoint, its sha256 against the run record, 4-bit Vicuna, LoRA, the mlp2x_gelu projector, P7 bf16
cast of the non-quantised modules). Each row names:

* its template: ``label_injected`` (own), ``label_only`` (LO: the image path is switched off for that
  pass, as for G1) or ``label_free`` (IO);
* its ``{labels}`` list (C2-lab, or an edited / withheld / end-to-end list);
* its image source: ``orig:<study_id>`` (the split's Exp 2b RAD-DINO cache: val step-2 root, test
  root), ``pert:<key>`` (an arm-E perturbed RAD-DINO cache, ``--perturbed-cache``) or ``none``.

Decoding is the frozen Exp 2b setting: greedy, 160 new tokens, stop at ``###`` / EOS, bf16, the P8
continuous loop, prompt-length bucketing with 145 image tokens, generation batch 24, allocator cap
12,288 MiB. Test rows need ``--test-run --reason``; the checkpoint is verified first, then one access is
logged (experiment3, ``armE:G-ENC``), and only then is any test feature read. Output (git-ignored): the
``generate_reports.py --conditions`` columns (``study_id, subject_id, split, model_id, seed,
generated_report, n_new_tokens, stop_reason, row_key, condition``) and an aggregates-only JSON record.
No text is printed.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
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

from xraybench import exp3_arm_e as E  # noqa: E402
from xraybench import generator as gm  # noqa: E402
from xraybench import generator_prompts as gp  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench import visual_backbone as vb  # noqa: E402
from xraybench.data import DEFAULT_MANIFEST, check_split_access, load_manifest  # noqa: E402

CONDITION_COLUMNS = ["row_key", "condition", "study_id", "subject_id", "split", "model", "seed", "template",
                     "labels_json", "image_source"]
ALLOWED_TEMPLATES = ("label_injected", "label_only", "label_free")      # own, LO, IO
MODULE_FILES = [Path(__file__), REPO_ROOT / "scripts" / "exp2b_generate_reports.py"] + [
    REPO_ROOT / "xraybench" / f for f in ("exp3_arm_e.py", "generator_2b.py", "feature_cache_2b.py", "generator.py",
                                          "generator_prompts.py", "fast_greedy.py")]


def load_script(name: str):
    key = f"_exp3E_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--expect-checkpoint-sha256", default=None)
    p.add_argument("--conditions", type=Path, required=True)
    p.add_argument("--conditions-sha256", default=None)
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--test-run", action="store_true")
    p.add_argument("--reason", default=None)
    p.add_argument("--test-access-log", type=Path, default=None, help="tests only")
    p.add_argument("--perturbed-cache", type=Path, action="append", default=[])
    p.add_argument("--cache-root-2b", type=Path, default=None, help="root of the split's original RAD-DINO cache")
    p.add_argument("--batch-size", type=int, default=E.GEN_BATCH[E.GENC])
    p.add_argument("--vram-cap-mib", type=int, default=E.GEN_VRAM_CAP_MIB)
    p.add_argument("--llm-path", type=Path, default=vb.VICUNA_RADIOLOGY_PATH)
    p.add_argument("--no-4bit", action="store_true", help="CPU tests only")
    p.add_argument("--precision", default="bf16", choices=("bf16", "fp16"))
    p.add_argument("--nonquant-dtype", default="bf16", choices=("fp32", "bf16"))
    p.add_argument("--length-bucketing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--decode-loop", default="continuous", choices=("hf", "continuous"))
    p.add_argument("--refill-min", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--manifest-sha256", default=None, help="tests only")
    p.add_argument("--limit", type=int, default=None, help="val pipeline checks only")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=None, help="--smoke only")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--name", default=None)
    return p.parse_args(argv)


def read_conditions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in CONDITION_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"condition manifest lacks columns {missing}")
    if df["row_key"].duplicated().any():
        raise SystemExit("condition manifest has duplicate row_key values")
    return df


def verify_inputs(args, cond: pd.DataFrame) -> Dict[str, object]:
    """Everything that can be checked without the model, features or any test row."""
    if set(cond["split"]) != {args.split}:
        raise SystemExit(f"condition manifest rows must all be split={args.split!r}")
    if set(cond["model"]) != {E.ENGINE_MODEL[E.GENC]}:
        raise SystemExit(f"condition manifest is for {sorted(set(cond['model']))}, not G-ENC")
    if "arm" in cond.columns and set(cond["arm"]) != {E.ARM}:
        raise SystemExit("not an arm-E condition manifest")
    bad = sorted(set(cond["template"]) - set(ALLOWED_TEMPLATES))
    if bad:
        raise SystemExit(f"templates {bad} are not allowed for G-ENC")
    rec = json.loads((args.run_dir / "run_record.json").read_text())
    if rec.get("experiment") != "experiment2b" or rec.get("model_id") != "G-ENC" or rec.get("stage") != "main":
        raise SystemExit(f"{args.run_dir} is not the Exp 2b G-ENC main run")
    if set(cond["seed"]) != {str(rec.get("seed"))}:
        raise SystemExit(f"condition manifest seeds {sorted(set(cond['seed']))} differ from the run seed {rec.get('seed')}")
    cks = {c["tag"]: c for c in rec.get("checkpoints", [])}
    if args.checkpoint not in cks:
        raise SystemExit(f"checkpoint {args.checkpoint!r} not in {sorted(cks)}")
    path = REPO_ROOT / cks[args.checkpoint]["path"] if not Path(cks[args.checkpoint]["path"]).is_absolute() \
        else Path(cks[args.checkpoint]["path"])
    sha = rr.sha256_file(path)
    if sha != cks[args.checkpoint]["sha256"]:
        raise SystemExit("checkpoint file differs from its run record")
    if args.expect_checkpoint_sha256 and sha != args.expect_checkpoint_sha256:
        raise SystemExit("checkpoint differs from the frozen sha256 (TEST_FREEZE.json)")
    return {"checkpoint_sha256": sha, "run_seed": int(rec["seed"])}


class ConditionRows:
    """Prompt parts and RAD-DINO tokens of condition rows (by row index)."""

    def __init__(self, cond: pd.DataFrame, orig_cache, pert_caches):
        texts: Dict[str, str] = {}
        self.prompts = []
        for t, lab in zip(cond["template"], cond["labels_json"]):
            if t not in texts:
                texts[t] = gp.load_template(t)[0]
            labels = None if lab in ("", "null") else json.loads(lab)
            self.prompts.append(gp.render(texts[t], t, labels=labels))
        self.sources = cond["image_source"].tolist()
        self.orig, self.pert = orig_cache, pert_caches

    def visual(self, rows: List[int]) -> Dict[str, torch.Tensor]:
        out = []
        for i in rows:
            kind, _, key = self.sources[i].partition(":")
            if kind == "orig":
                out.append(np.asarray(self.orig.get([key], "raddino")[0], dtype=np.float32))
            elif kind == "pert":
                c = next((c for c in self.pert if key in c.row_of), None)
                if c is None:
                    raise SystemExit("a perturbed key is in none of the --perturbed-cache directories")
                out.append(np.asarray(c.get([key], "raddino")[0], dtype=np.float32))
            else:
                raise RuntimeError("image rows must have an orig: or pert: source")
        return {"raddino": torch.from_numpy(np.stack(out))}


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    if args.max_new_tokens is not None and not args.smoke:
        raise SystemExit("decoding is fixed a priori (P3); --max-new-tokens needs --smoke")
    if args.split == "test" and (args.smoke or args.limit is not None):
        raise SystemExit("no smoke / --limit settings on test")
    if args.split != "test" and (args.test_run or args.reason):
        raise SystemExit("--test-run / --reason are for --split test only")
    if args.split == "test" and (not args.test_run or not (args.reason or "").strip()):
        raise SystemExit("--split test needs --test-run and --reason")
    if args.conditions_sha256 and rr.sha256_file(args.conditions) != args.conditions_sha256:
        raise SystemExit("condition manifest sha256 differs from --conditions-sha256")
    cond = read_conditions(args.conditions)
    ins = verify_inputs(args, cond)
    access = None
    if args.split == "test":
        from xraybench.evaluate import TEST_ACCESS_LOG, guard_split_access

        access = guard_split_access("test", args.test_run, args.reason, experiment="experiment3", analysis="generation",
                                    model_id=E.ACCESS_PREFIX + E.GENC, seeds=[ins["run_seed"]],
                                    config_hash=rr.sha256_file(Path(__file__)),
                                    inputs_sha256=rr.sha256_file(args.conditions),
                                    log_path=args.test_access_log or TEST_ACCESS_LOG)
    allow_test = args.split == "test"
    check_split_access(args.split, allow_test)
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    if args.limit is not None:
        cond = cond.iloc[: args.limit].reset_index(drop=True)
    known = set(frame.loc[frame["split"] == args.split, "study_id"].astype(str))
    if not set(cond["study_id"]) <= known:
        raise SystemExit("condition manifest has studies outside the split")
    has_img = cond["image_source"] != "none"
    if ((cond["template"] == "label_only") & has_img).any() or ((cond["template"] != "label_only") & ~has_img).any():
        raise SystemExit("image source and template disagree (label_only rows have no image, all others have one)")
    record: Dict[str, object] = {"created_utc": rr.utc_stamp(), "experiment": "experiment3", "arm": E.ARM,
                                 "amendment": E.AMENDMENT, "split": args.split, "manifest_sha256": manifest_sha,
                                 "code": rr.git_info(MODULE_FILES), "hardware": rr.hardware_info(),
                                 "test_access_id": access, "smoke": bool(args.smoke),
                                 "conditions": {"path": rr.repo_rel(args.conditions),
                                                "sha256": rr.sha256_file(args.conditions), "rows": int(len(cond)),
                                                "image_rows": int(has_img.sum()),
                                                "per_condition": cond["condition"].value_counts().to_dict()}}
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
    if variant.name != E.GENC or variant.sources != ("raddino",):
        raise SystemExit(f"{variant.name} is not G-ENC (RAD-DINO tokens only)")
    if set(cond["seed"]) != {str(seed)}:
        raise SystemExit("condition manifest seed differs from the checkpoint seed")
    record["model"] = {"model_id": variant.name, **ck_info, **ins}
    W = load_script("exp3_arm_e_worker")
    orig_ids = sorted({s.partition(":")[2] for s in cond.loc[has_img, "image_source"] if s.startswith("orig:")})
    orig = W.orig_raddino_cache(args.split, orig_ids, manifest_sha, args.cache_root_2b) if orig_ids else None
    pert = [W.open_key_cache(d, allow_test=allow_test) for d in args.perturbed_cache]
    record["features"] = {"orig": orig.describe() if orig else None, "perturbed": [c.describe() for c in pert]}
    data = ConditionRows(cond, orig, pert)
    bs = args.batch_size
    max_new = args.max_new_tokens or variant.max_new_tokens
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.precision] if args.device.startswith("cuda") else None
    autocast = lambda: torch.autocast(torch.device(args.device).type, dtype=amp, enabled=amp is not None)  # noqa: E731
    slots: List[object] = [None] * len(cond)
    passes = []
    base_variant = model.variant
    t0 = time.time()
    for with_image in (True, False):
        idx_all = [i for i in range(len(cond)) if bool(has_img.iat[i]) == with_image]
        if not idx_all:
            continue
        if not with_image:                              # LO: image path off for this pass (as G1 LO)
            model.variant = dataclasses.replace(base_variant, use_image=False)
        try:
            n_img = variant.n_image_tokens if with_image else 0
            lengths = (gm.prompt_lengths(model.tokenizer, [data.prompts[i] for i in idx_all], n_image_tokens=n_img)
                       if args.length_bucketing else [0] * len(idx_all))
            batches = [[idx_all[j] for j in b] for b in gm.length_buckets(lengths, bs, bucketing=args.length_bucketing)]

            def fetch(rows, _img=with_image):
                return [data.prompts[i] for i in rows], (data.visual(rows) if _img else None)

            if args.decode_loop == "hf":
                for idx in batches:
                    prompts, v = fetch(idx)
                    with autocast():
                        out = model.generate(prompts, v, max_new_tokens=max_new)
                    for i, r in zip(idx, out):
                        slots[i] = r
                stats = None
            else:
                from xraybench import fast_greedy as fg

                order = [i for b in batches for i in b]

                def on_admit():
                    if args.device.startswith("cuda"):
                        torch.cuda.empty_cache()

                with autocast():
                    res, st = fg.FastGreedyDecoder(model).generate(order, fetch, batch_size=bs, max_new_tokens=max_new,
                                                                   refill=True, refill_min=args.refill_min,
                                                                   on_admit=on_admit)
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
                          "decode_loop": args.decode_loop, "n_image_tokens": variant.n_image_tokens, "passes": passes,
                          "refill_min": (args.refill_min or max(1, bs // 8)) if args.decode_loop == "continuous" else None}
    name = args.name or f"{E.FILE_TAG[E.GENC]}_seed{seed}_{args.split}_exp3E"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"{name}.csv"
    df = pd.DataFrame({"study_id": cond["study_id"], "subject_id": cond["subject_id"], "split": args.split,
                       "model_id": variant.name, "seed": seed, "generated_report": [r["text"] for r in slots],
                       "n_new_tokens": [r["n_new_tokens"] for r in slots], "stop_reason": [r["stop_reason"] for r in slots],
                       "row_key": cond["row_key"], "condition": cond["condition"]})
    df.to_csv(out_csv, index=False)
    n_new = df["n_new_tokens"].to_numpy(dtype=float)
    per_cond = {c: {"n": int(len(g)), "empty_output_rate": float((g["generated_report"].str.strip() == "").mean()),
                    "mean_new_tokens": float(g["n_new_tokens"].mean())} for c, g in df.groupby("condition")}
    record.update({"output": {"path": rr.repo_rel(out_csv), "sha256": rr.sha256_file(out_csv), "columns": list(df.columns)},
                   "aggregates": {"n": len(df), "per_condition": per_cond,
                                  "empty_output_rate": float((df["generated_report"].str.strip() == "").mean()),
                                  "mean_new_tokens": float(n_new.mean()) if len(n_new) else None,
                                  "stop_reason_counts": df["stop_reason"].value_counts().to_dict()},
                   "generation_seconds": gen_s, "new_tokens_per_s_g": float(n_new.sum() / max(gen_s, 1e-9)),
                   "seconds_per_study": gen_s / max(len(df), 1), "peak_vram": rr.peak_vram(),
                   "finished_utc": rr.utc_stamp()})
    rr.write_record(args.out_dir / f"{name}.json", record)
    print(f"[done] G-ENC seed {seed} {args.split}: {len(df)} condition rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
