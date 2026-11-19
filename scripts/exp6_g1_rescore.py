#!/usr/bin/env python3
"""Experiment 6 D11 (descriptive): U4 teacher-forced rescoring of the Exp 2 G1 outputs (seed 20261015).

G1 (Q-Former + Vicuna QLoRA, C4-lab injected labels, the selected ckpt50) is loaded by the unchanged Exp 2
loader ``generate_reports.load_trained``; prompts are the C4-lab label set the outputs were generated with;
image tokens come from the Exp 2 Q-Former cache. The stored G1 reports (``--texts``) are rescored with
``xraybench.exp6_lm.rescore_batch`` exactly as for G-ENC. Output (git-ignored): per-study token statistics.
Test needs ``--split test --test-run --reason`` (one logged access, experiment6, planned T8).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from xraybench import exp6_lm as LM  # noqa: E402
from xraybench import generator_prompts as gp  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench import visual_backbone as vb  # noqa: E402
from xraybench import visual_features as vf  # noqa: E402
from xraybench.data import DEFAULT_MANIFEST, check_split_access, load_manifest  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", default="ckpt50")
    p.add_argument("--labels-dir", type=Path, required=True)
    p.add_argument("--texts", type=Path, required=True, help="G1 generation CSV (study_id, generated_report)")
    p.add_argument("--studies", type=Path, required=True, help="CSV with study_id")
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--test-run", action="store_true")
    p.add_argument("--reason", default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--vram-cap-mib", type=int, default=12288)
    p.add_argument("--llm-path", type=Path, default=vb.VICUNA_RADIOLOGY_PATH)
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--precision", default="bf16", choices=("bf16", "fp16"))
    p.add_argument("--nonquant-dtype", default="bf16", choices=("fp32", "bf16"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--cache-root", type=Path, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    import generate_reports as G

    args = parse_args(argv)
    args.inference_variant = None
    if args.split == "test" and (not args.test_run or not (args.reason or "").strip() or args.limit):
        raise SystemExit("--split test needs --test-run --reason and no --limit")
    if args.split != "test" and (args.test_run or args.reason):
        raise SystemExit("--test-run / --reason are for --split test only")
    model, variant, seed, info = G.load_trained(args, split=args.split)
    access = None
    if args.split == "test":
        from xraybench.evaluate import guard_split_access

        access = guard_split_access("test", True, args.reason, experiment="experiment6", analysis="T8", model_id="G1",
                                    seeds=[seed], config_hash=rr.sha256_file(Path(__file__)))
    check_split_access(args.split, args.split == "test")
    _, msha = load_manifest(args.manifest)
    ids = pd.read_csv(args.studies, dtype=str)["study_id"].tolist()
    if args.limit:
        ids = ids[: args.limit]
    texts = pd.read_csv(args.texts, dtype={"study_id": str}, keep_default_na=False).set_index("study_id")
    labels = gp.InjectedLabels.from_labels_dir(args.labels_dir, args.split, seed=seed)
    prompts = gp.PromptBuilder(variant, "infer", labels=labels)
    cache = vf.locate_cache(args.split, "qformer", ids, manifest_sha=msha, transform="blip2_eval_224", precision="fp16",
                            cache_root=args.cache_root, allow_test=args.split == "test")
    if args.device.startswith("cuda") and args.vram_cap_mib:
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_cap_mib / total), 0)
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.precision] if args.device.startswith("cuda") else None
    recs = []
    t0 = time.time()
    for lo in range(0, len(ids), args.batch_size):
        b = ids[lo:lo + args.batch_size]
        q = torch.from_numpy(np.asarray(cache.get(b), dtype=np.float32))
        with torch.no_grad(), torch.autocast(torch.device(args.device).type, dtype=amp, enabled=amp is not None):
            recs += LM.rescore_batch(model, [prompts.build(s) for s in b], q,
                                     [str(texts.at[s, "generated_report"]) for s in b])
    out = pd.DataFrame({"study_id": ids, **{k: [r[k] for r in recs] for k in LM.STAT_COLUMNS}})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    rec = {"model": info, "split": args.split, "rows": len(out), "test_access_id": access,
           "seconds": round(time.time() - t0, 1), "peak_vram": rr.peak_vram(), "mean_tok_nll": float(out["tok_nll_mean"].mean())}
    Path(str(args.out) + ".json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({"rows": len(out), "seconds": rec["seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
