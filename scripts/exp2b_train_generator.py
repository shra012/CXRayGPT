#!/usr/bin/env python3
"""Experiment 2b step 2: train G-ENC / G-FUSE generators (and their stage-1 projector alignment).

STEP2_DESIGN_DRAFT sections 1 and 5 (user decisions 2026-11-10: both arms, 145 tokens, stage-1
alignment, the Exp 2 40% generator set). VAL ONLY: this script reads train (and, for the
classifier-head checkpoints, full val) features; it has no test path.

Variants (``xraybench.generator_2b``):

* ``G-ENC-align`` / ``G-FUSE-align`` (stage 1): only the new ``mlp2x_gelu`` projector trains, LM
  loss only, label-free G0b prompt (``label_free``), no LoRA, no head; lr 1e-3, 3% warm-up then
  cosine, effective batch 16, on the first 25% of the seeded epoch order (8,777 of 35,106
  studies); one checkpoint at the end (``ckpt100``). G-FUSE keeps ``llama_proj`` frozen at the
  MiniGPT-4 init.
* ``G-ENC`` / ``G-FUSE`` (main): the G1 recipe (P3/P6/P7: AdamW 1e-4, wd 0.01, 3% warm-up, cosine,
  clip 1.0, effective batch 16, 1 epoch, bf16, gradient checkpointing, 4-bit NF4 Vicuna_Radiology,
  LoRA r16/a32/0.05, 2 BCE + LM, target 160 tokens + ``###``, checkpoints at 50% / 100%) with
  injected **cross-fitted** labels (``--labels-dir``; the step-1 outcome fixes C2-lab or C4-lab),
  the new projector initialised from the stage-1 run (``--init-from-align``), and the arm's
  token count (145 / 81) in the sequence.

Features: RAD-DINO / BiomedCLIP-CXR / C2-comp caches from ``scripts/exp2b_cache_features.py``
(``data/cache/exp2b_visual``) and the Exp 2 EVA/Q-Former cache (G-FUSE). Logs and the run record
follow ``train_generator.py`` (no report text is ever printed or logged).

``--smoke``: pipeline checks only (step caps, non-standard batch / lr / fractions, U-Zero prompt
labels), marked in the record.

Example (env xrb-llm; GPU; after the caches)::

  python scripts/exp2b_train_generator.py --variant G-ENC-align --seed 20261015 --micro-batch 8
  python scripts/exp2b_train_generator.py --variant G-ENC --seed 20261015 --micro-batch 4 \\
      --labels-dir experiments/experiment2b/runs/c2lab_labels_seed20261015 \\
      --init-from-align experiments/experiment2b/runs/step2/G-ENC-align_seed20261015
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from xraybench import PROTOCOL_PATH, PROTOCOL_SHA256  # noqa: E402
from xraybench import feature_cache_2b as fc  # noqa: E402
from xraybench import generator as gm  # noqa: E402
from xraybench import generator_2b as g2  # noqa: E402
from xraybench import generator_data as gd  # noqa: E402
from xraybench import generator_prompts as gp  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench import visual_backbone as vb  # noqa: E402
from xraybench import visual_features as vf  # noqa: E402
from xraybench.cached_classifiers import verify_label_manifest  # noqa: E402
from xraybench.data import DEFAULT_MANIFEST, load_manifest, load_study_list  # noqa: E402

import train_generator as tg  # noqa: E402  (Exp 2 helpers, used read-only)

SUBSETS = REPO_ROOT / "experiments" / "experiment2" / "subsets"
GENERATOR_CSV = SUBSETS / "generator_train_40pct.csv"
CHECKSUMS = SUBSETS / "checksums.sha256"
STEP2_RUNS = REPO_ROOT / "experiments" / "experiment2b" / "runs" / "step2"
MODULE_FILES = [Path(__file__)] + [REPO_ROOT / "xraybench" / f for f in (
    "generator_2b.py", "feature_cache_2b.py", "generator.py", "generator_prompts.py", "generator_data.py",
    "visual_features.py", "cached_classifiers.py", "run_records.py", "visual_backbone.py")]
PRECISIONS = tg.PRECISIONS
RESUME_EVERY = 100          # optimizer steps (~20-30 min of a main run); a restart loses at most this much
RESUME_FILE = "resume_state.pt"


def resume_fingerprint(args, variant, total_steps: int, used_digest: str, label_info, align_info, c2) -> str:
    """Hash of everything a resumed run must share with the interrupted one."""
    key = {"variant": variant.name, "enc_source": args.enc_source, "seed": args.seed, "lr": args.lr,
           "weight_decay": args.weight_decay, "warmup_frac": args.warmup_frac, "grad_clip": args.grad_clip,
           "epoch_fraction": args.epoch_fraction, "checkpoint_fracs": sorted(args.checkpoint_fracs),
           "micro_batch": args.micro_batch, "effective_batch": args.effective_batch, "precision": args.precision,
           "total_steps": total_steps, "used_ids": used_digest, "smoke": bool(args.smoke),
           "labels": (label_info or {}).get("crossfit_sha256") or (label_info or {}).get("source"),
           "align": (align_info or {}).get("sha256"), "c2comp": (c2 or {}).get("sha256")}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def save_resume_state(path: Path, *, step: int, model, opt, sched, scaler, fingerprint: str, accum: Dict) -> None:
    """Atomic (tmp + replace) resume state: trainable tensors, optimizer / scheduler / scaler state, RNG."""
    np_state = np.random.get_state()
    state = {"step": int(step), "fingerprint": fingerprint, "trainable_state": model.trainable_state_dict(),
             "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
             "rng": {"torch": torch.get_rng_state(),
                     "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                     "numpy": {"name": np_state[0], "keys": torch.from_numpy(np_state[1].astype(np.int64)),
                               "pos": int(np_state[2]), "has_gauss": int(np_state[3]),
                               "cached_gaussian": float(np_state[4])}},
             "accum": accum, "saved_utc": rr.utc_stamp()}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_resume_state(path: Path, *, model, opt, sched, scaler, fingerprint: str) -> Dict:
    state = torch.load(path, map_location="cpu", weights_only=False)    # our own file (written above)
    if state.get("fingerprint") != fingerprint:
        raise SystemExit(f"{path}: resume fingerprint differs (other arguments, labels, stage-1 run or data)")
    model.load_trainable_state_dict(state["trainable_state"])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["rng"]["torch"])
    if torch.cuda.is_available() and state["rng"]["cuda"]:
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    n = state["rng"]["numpy"]
    np.random.set_state((n["name"], n["keys"].numpy().astype(np.uint32), n["pos"], n["has_gauss"], n["cached_gaussian"]))
    return state


def truncate_train_log(path: Path, last_step: int) -> int:
    """Drop log lines of steps after ``last_step`` (they are re-run); returns the number dropped."""
    if not path.exists():
        return 0
    keep, dropped = [], 0
    for line in path.read_text().splitlines():
        try:
            s = int(json.loads(line)["step"])
        except (ValueError, KeyError, TypeError):
            dropped += 1
            continue
        if s <= last_step:
            keep.append(line)
        else:
            dropped += 1
    path.write_text("".join(x + "\n" for x in keep))
    return dropped


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, choices=sorted(g2.VARIANTS_2B))
    p.add_argument("--enc-source", default="raddino", choices=sorted(g2.ENC_SOURCES),
                   help="G-ENC encoder (design 3: biomedclipcxr only if it wins the P-gate)")
    p.add_argument("--seed", type=int, default=20261015)
    p.add_argument("--labels-dir", type=Path, default=None, help="cross-fitted label set of this seed (main variants)")
    p.add_argument("--init-from-align", type=Path, default=None,
                   help="main variants: stage-1 run directory whose ckpt100 projector initialises the new projector")
    p.add_argument("--no-align-init", action="store_true", help="--smoke only: main run without stage 1")
    p.add_argument("--c2comp-run", type=Path, default=None, help="G-FUSE*: C2-comp run dir (its checkpoint sha names the cache)")
    p.add_argument("--llm-path", type=Path, default=vb.VICUNA_RADIOLOGY_PATH)
    p.add_argument("--proj-init", default=str(vb.MINIGPT4_PROJ_PATH),
                   help="G-FUSE*: MiniGPT-4 llama_proj checkpoint; 'random' only for CPU tests")
    p.add_argument("--no-verify-weights", action="store_true")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--manifest-sha256", default=None, help="tests only")
    p.add_argument("--generator-csv", type=Path, default=GENERATOR_CSV)
    p.add_argument("--checksums", type=Path, default=CHECKSUMS)
    p.add_argument("--cache-root", type=Path, default=None, help="Exp 2 EVA cache root (G-FUSE)")
    p.add_argument("--cache-root-2b", type=Path, default=None, help=f"step-2 caches (default {fc.DEFAULT_CACHE_ROOT})")
    p.add_argument("--transform", default=vb.DEFAULT_TRANSFORM, choices=vb.TRANSFORMS)
    p.add_argument("--feature-precision", default="fp16", choices=("fp16", "fp32"))
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--effective-batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=None, help="default: 1e-3 (align) / 1e-4 (main)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--epoch-fraction", type=float, default=None, help="default: 0.25 (align) / 1.0 (main)")
    p.add_argument("--precision", default="bf16", choices=sorted(PRECISIONS))
    p.add_argument("--checkpoint-fracs", type=float, nargs="+", default=None,
                   help="default: 1.0 (align) / 0.5 1.0 (main)")
    p.add_argument("--no-4bit", action="store_true", help="CPU tests only: unquantised LLM")
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--val-cls-batch", type=int, default=256)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-label-source", default=None, choices=("manifest_uzero",))
    p.add_argument("--max-optimizer-steps", type=int, default=None, help="--smoke only")
    p.add_argument("--max-minutes", type=float, default=None, help="--smoke only")
    p.add_argument("--runs-dir", type=Path, default=STEP2_RUNS)
    p.add_argument("--run-id", default=None)
    p.add_argument("--purpose", default="Exp 2b step 2")
    p.add_argument("--vram-cap-mib", type=int, default=None,
                   help="torch allocator cap (memory setting only): an oversize micro-batch fails with OOM instead "
                        "of spilling into WSL shared memory")
    p.add_argument("--resume", action="store_true",
                   help="if --run-id exists unfinished with resume_state.pt, continue from its last saved step")
    p.add_argument("--resume-every", type=int, default=RESUME_EVERY,
                   help="optimizer steps between resume-state saves (0 = never); state only, no new checkpoint tag")
    p.add_argument("--debug-abort-after-step", type=int, default=None,
                   help="--smoke tests only: exit(3) right after this optimizer step (simulated crash)")
    return p.parse_args(argv)


def recipe_defaults(args, variant: g2.GeneratorVariant2b) -> Dict[str, object]:
    base = g2.ALIGN_RECIPE if variant.stage == "align" else g2.MAIN_RECIPE
    if args.lr is None:
        args.lr = base["lr"]
    if args.epoch_fraction is None:
        args.epoch_fraction = base["epoch_fraction"]
    if args.checkpoint_fracs is None:
        args.checkpoint_fracs = list(base["checkpoint_fracs"])
    return base


def validate_args(args, variant: g2.GeneratorVariant2b) -> None:
    base = recipe_defaults(args, variant)
    if not args.smoke:
        if (args.max_optimizer_steps or args.max_minutes or args.smoke_label_source or args.no_align_init
                or args.debug_abort_after_step is not None):
            raise SystemExit("--max-optimizer-steps / --max-minutes / --smoke-label-source / --no-align-init / "
                             "--debug-abort-after-step need --smoke")
        if args.effective_batch != 16:
            raise SystemExit("the prespecified effective batch is 16 (P3)")
        if (args.lr, args.epoch_fraction, sorted(args.checkpoint_fracs), args.warmup_frac) != (
                base["lr"], base["epoch_fraction"], sorted(base["checkpoint_fracs"]), base["warmup_frac"]):
            raise SystemExit(f"{variant.name}: lr / epoch fraction / checkpoints / warm-up are fixed by design 5 "
                             f"({base}); use --smoke for anything else")
    if args.resume_every < 0:
        raise SystemExit("--resume-every must be >= 0")
    if args.effective_batch % args.micro_batch:
        raise SystemExit("--effective-batch must be a multiple of --micro-batch")
    if not 0 < args.epoch_fraction <= 1:
        raise SystemExit("--epoch-fraction must be in (0, 1]")
    if variant.needs_labels_train and args.labels_dir is None and args.smoke_label_source is None:
        raise SystemExit(f"{variant.name} needs --labels-dir (cross-fitted labels)")
    if not variant.needs_labels_train and (args.labels_dir is not None or args.smoke_label_source):
        raise SystemExit(f"{variant.name} is trained label-free; do not pass labels")
    if variant.stage == "main" and args.init_from_align is None and not args.no_align_init:
        raise SystemExit(f"{variant.name}: pass --init-from-align (stage-1 run; design 5.3)")
    if variant.stage == "align" and (args.init_from_align is not None or args.no_align_init):
        raise SystemExit("stage-1 runs start from the seeded random projector")
    if "c2comp" in variant.sources and args.c2comp_run is None:
        raise SystemExit(f"{variant.name} needs --c2comp-run (C2-comp checkpoint)")
    if args.enc_source != "raddino" and not any(b.group == "proj_enc" for b in variant.blocks):
        raise SystemExit("--enc-source applies to G-ENC variants only")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")


def c2comp_checkpoint(run_dir: Path) -> Dict[str, str]:
    rec = json.loads((Path(run_dir) / "run_record.json").read_text())
    if not rec.get("finished_utc"):
        raise SystemExit(f"C2-comp run {run_dir} is not finished")
    ck = rec["checkpoint"]
    return {"run_id": rec["run_id"], "path": ck["path"], "sha256": ck["sha256"]}


def open_caches(args, variant: g2.GeneratorVariant2b, split: str, ids: List[str], manifest_sha: str,
                c2comp_sha: str = None) -> Dict[str, object]:
    caches = {}
    for src in variant.sources:
        if src == "qformer":
            names = (None, "generator_train_40pct") if split == "train" else (None,)
            caches[src] = vf.locate_cache(split, "qformer", ids, manifest_sha=manifest_sha, transform=args.transform,
                                          precision=args.feature_precision, cache_root=args.cache_root,
                                          subset_names=names)
        else:
            caches[src] = fc.locate(split, src, ids, manifest_sha=manifest_sha, precision=args.feature_precision,
                                    cache_root=args.cache_root_2b, checkpoint_sha256=c2comp_sha)
    return caches


def load_align_projector(run_dir: Path, variant: g2.GeneratorVariant2b, seed: int, *, smoke: bool):
    """The new projector of the stage-1 run (its ckpt100), with provenance checks."""
    rec = json.loads((Path(run_dir) / "run_record.json").read_text())
    if rec.get("model_id") != f"{variant.name}-align" or rec.get("stage") != "align":
        raise SystemExit(f"{run_dir} is not a {variant.name}-align run")
    if int(rec.get("seed")) != int(seed):
        raise SystemExit(f"stage-1 run seed {rec.get('seed')} != {seed}")
    if not rec.get("finished_utc") or rec.get("stop_reason") not in ("epoch_complete", "smoke_limit"):
        raise SystemExit(f"stage-1 run {run_dir} did not finish")
    if rec.get("smoke") and not smoke:
        raise SystemExit("a smoke stage-1 run can only initialise a smoke main run")
    ck = {c["tag"]: c for c in rec["checkpoints"]}.get("ckpt100") or rec["checkpoints"][-1]
    path = REPO_ROOT / ck["path"] if not Path(ck["path"]).is_absolute() else Path(ck["path"])
    if rr.sha256_file(path) != ck["sha256"]:
        raise SystemExit(f"stage-1 checkpoint sha256 changed: {path}")
    payload = gm.load_checkpoint(path)
    groups = list(g2.VARIANTS_2B[f"{variant.name}-align"].train_groups)
    enc = rec.get("enc_source")
    return {g: payload["trainable_state"][g] for g in groups}, {
        "run_id": rec["run_id"], "checkpoint": ck["tag"], "sha256": ck["sha256"], "groups": groups,
        "enc_source": enc, "smoke": bool(rec.get("smoke"))}


def build_model(args, variant: g2.GeneratorVariant2b):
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
    proj_init, proj_info = None, {"eva": None}
    if any(b.init == "minigpt4" for b in variant.blocks):
        if args.proj_init == "random":
            proj_info["eva"] = {"source": "random (tests only)"}
        else:
            proj_init = vb.load_llama_proj_init(args.proj_init, None if args.no_verify_weights else vb.MINIGPT4_PROJ_SHA256)
            proj_info["eva"] = {"source": rr.repo_rel(args.proj_init), "sha256": vb.MINIGPT4_PROJ_SHA256,
                                "digest_weight": vb.tensor_digest(proj_init["weight"])}
    model = g2.MultiSourceGenerator(llm, tok, variant, proj_init=proj_init, init_seed=args.seed)
    for b in variant.blocks:
        if b.init == "random":
            proj_info[b.name] = {"source": f"default PyTorch init, seed {args.seed} + {g2.PROJ_INIT_SEED_OFFSET}",
                                 "digest_first_weight": vb.tensor_digest(next(model.projectors[b.name].parameters()))}
    model.to_device_(args.device)
    got, want = model.trainable_groups(), g2.TRAINABLE_MATRIX_2B[variant.name]
    if got != want:
        raise SystemExit(f"trainable modules {sorted(got)} != design matrix {sorted(want)} for {variant.name}")
    return model, tok, proj_info


@torch.no_grad()
def val_classifier_predictions(model, data: g2.MultiSourceStudySet, device: str, amp, bs: int) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(data), bs):
        vis = data.visual(np.arange(s, min(s + bs, len(data))))
        with torch.autocast(torch.device(device).type, dtype=amp, enabled=amp is not None):
            logits = model.classify(vis)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    model.train()
    return np.concatenate(out).astype(np.float64)


def main(argv=None) -> int:
    args = parse_args(argv)
    variant = g2.get_variant_2b(args.variant, args.enc_source)
    validate_args(args, variant)
    if rr.sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise SystemExit("EVALUATION_PROTOCOL.md does not match its frozen SHA-256")
    if args.vram_cap_mib and args.device.startswith("cuda"):
        dev = torch.device(args.device)
        dev = dev if dev.index is not None else torch.device("cuda", torch.cuda.current_device())
        total_mib = torch.cuda.get_device_properties(dev).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_cap_mib / total_mib), dev)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % 2**32)
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    _, gen_sha = load_study_list(args.generator_csv, checksums_path=args.checksums)
    gen_df = gd.read_generator_csv(args.generator_csv)
    all_train_ids = gen_df["study_id"].astype(str).tolist()
    if not frame.set_index("study_id").loc[all_train_ids, "split"].eq("train").all():
        raise SystemExit("generator studies must all be locked-train studies")

    labels, label_info = None, None
    if variant.needs_labels_train:
        if args.smoke_label_source == "manifest_uzero":
            labels = tg.smoke_labels(frame, gen_df)
            label_info = {"source": "SMOKE manifest_uzero (pipeline check only)"}
        else:
            man = verify_label_manifest(args.labels_dir)
            labels = gp.InjectedLabels.from_labels_dir(args.labels_dir, "crossfit_train", seed=args.seed)
            label_info = {"labels_dir": rr.repo_rel(args.labels_dir), "crossfit_sha256": labels.sha256,
                          "manifest_sha256": rr.sha256_file(Path(args.labels_dir) / "label_manifest.json"),
                          "seed": man["seed"], "sources": man.get("sources")}
    gp.check_training_labels(labels, gen_df, variant)          # leakage guard (A14), whole generator set
    prompts = gp.PromptBuilder(variant, "train", labels=labels)

    # training positions: the whole seeded epoch order (main) or its first fraction (stage 1)
    n_all = len(all_train_ids)
    order = (gd.epoch_order(n_all, args.seed) if args.epoch_fraction >= 1
             else g2.align_subset(n_all, args.seed, args.epoch_fraction))
    c2 = c2comp_checkpoint(args.c2comp_run) if "c2comp" in variant.sources else None
    train_caches = open_caches(args, variant, "train", all_train_ids, manifest_sha, c2["sha256"] if c2 else None)
    val_ids = frame.loc[frame["split"] == "val", "study_id"].astype(str).tolist()
    val_data = None
    if variant.head:
        val_caches = open_caches(args, variant, "val", val_ids, manifest_sha, c2["sha256"] if c2 else None)
        # classifier-head predictions read features only (no prompt is built for val here)
        val_data = g2.MultiSourceStudySet(val_ids, gd.subjects_for(frame, val_ids), np.zeros((len(val_ids), 14), np.float32),
                                          prompts, val_caches)
    used_ids = [all_train_ids[i] for i in order]
    targets = gd.load_report_targets(args.manifest, used_ids, expected_sha256=args.manifest_sha256)
    data = g2.MultiSourceStudySet(all_train_ids, gd.subjects_for(frame, all_train_ids), gd.labels_for(frame, all_train_ids),
                                  prompts, train_caches, targets=targets)     # targets of the used positions only

    model, tok, proj_info = build_model(args, variant)
    align_info = None
    if variant.stage == "main" and args.init_from_align is not None:
        tensors, align_info = load_align_projector(args.init_from_align, variant, args.seed, smoke=args.smoke)
        want_enc = args.enc_source if any(b.group == "proj_enc" for b in variant.blocks) else None
        if align_info["enc_source"] != want_enc:
            raise SystemExit(f"stage-1 encoder {align_info['enc_source']} != {want_enc}")
        for g, t in tensors.items():
            model.load_projector(g, t)
        model.to_device_(args.device)
        proj_info["init_from_align"] = align_info
    amp = PRECISIONS[args.precision] if args.device.startswith("cuda") else None
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    n = len(order)
    total_steps = math.ceil(n / args.effective_batch)
    warmup = int(args.warmup_frac * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, rr.lr_lambda_factory(total_steps, warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp is torch.float16))
    ckpt_steps = {max(1, math.ceil(f * total_steps)): f for f in args.checkpoint_fracs}
    accum = args.effective_batch // args.micro_batch

    run_id = args.run_id or f"{variant.name}_seed{args.seed}_{rr.utc_stamp()}{'_smoke' if args.smoke else ''}"
    run_dir = Path(args.runs_dir) / run_id
    resume_path = run_dir / RESUME_FILE
    fingerprint = resume_fingerprint(args, variant, total_steps, vf.study_ids_digest(used_ids), label_info, align_info, c2)
    resuming = False
    if run_dir.exists():
        if not (args.resume and resume_path.exists()):
            raise SystemExit(f"run directory already exists: {run_dir}"
                             + ("" if args.resume else " (pass --resume to continue from its resume_state.pt)"))
        old = json.loads((run_dir / "run_record.json").read_text())
        if old.get("finished_utc"):
            raise SystemExit(f"{run_dir} is already finished")
        resuming = True
    else:
        run_dir.mkdir(parents=True)
    counts = model.parameter_counts()
    vrec = {k: v for k, v in vars(variant).items() if k != "blocks"} | {
        "trainable": sorted(variant.trainable), "blocks": [vars(b) for b in variant.blocks],
        "n_image_tokens": variant.n_image_tokens}
    record = {
        "run_id": run_id, "purpose": args.purpose, "smoke": bool(args.smoke), "created_utc": rr.utc_stamp(),
        "experiment": "experiment2b", "step": "step2", "model_id": variant.name, "stage": variant.stage,
        "enc_source": args.enc_source if any(b.group == "proj_enc" for b in variant.blocks) else None,
        "variant": vrec, "seed": args.seed, "dataloader_seed": args.seed, "code": rr.git_info(MODULE_FILES),
        "manifest_sha256": manifest_sha, "protocol_sha256": PROTOCOL_SHA256,
        "subset": {"type": "study_list", "path": rr.repo_rel(args.generator_csv), "sha256": gen_sha,
                   "n_studies_list": n_all, "n_patients_list": int(gen_df["subject_id"].nunique()),
                   "epoch_fraction": args.epoch_fraction, "n_studies_used": n,
                   "used_study_ids_sha256": vf.study_ids_digest(used_ids),
                   "order": "generator_data.epoch_order(n, seed)" + ("" if args.epoch_fraction >= 1 else
                                                                      f"[:ceil({args.epoch_fraction} n)]")},
        "features": {"train": {s: c.describe() for s, c in train_caches.items()},
                     "val": {s: c.describe() for s, c in val_data.caches.items()} if val_data else None},
        "c2comp": c2,
        "prompts": prompts.describe() | {"all_template_sha256": gp.template_hashes()},
        "injected_labels": label_info,
        "target": {"column": gd.TARGET_COLUMN, "max_txt_len": model.max_txt_len, "end_sym": gm.END_SYM,
                   "end_ids": model.end_ids},
        "model": {"llm": tg.llm_record(args.llm_path), "quantization": None if args.no_4bit else
                  {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "double_quant": True,
                   "compute_dtype": args.precision},
                  "gradient_checkpointing": not args.no_gradient_checkpointing,
                  "lora": {"r": gm.LORA_R, "alpha": gm.LORA_ALPHA, "dropout": gm.LORA_DROPOUT,
                           "targets": list(gm.LORA_TARGETS)} if variant.lora else None,
                  "projectors": proj_info, "parameter_counts": counts,
                  "trainable_groups": sorted(model.trainable_groups()),
                  "trainable_parameters": int(sum(p.numel() for p in params)),
                  "losses": list(variant.losses), "cls_loss_weight": model.cls_loss_weight},
        "hardware": rr.hardware_info(), "precision": args.precision, "device": args.device,
        "vram_cap_mib": args.vram_cap_mib,
        "micro_batch": args.micro_batch, "grad_accumulation": accum, "effective_batch": args.effective_batch,
        "optimizer": {"name": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay, "betas": [0.9, 0.999],
                      "grad_clip": args.grad_clip},
        "schedule": {"type": "linear_warmup_cosine_to_0", "warmup_steps": warmup, "total_steps": total_steps,
                     "epochs": args.epoch_fraction, "checkpoint_steps": {str(k): v for k, v in ckpt_steps.items()}},
        "test_inference": False, "checkpoints": [],
        "resume_policy": {"every_optimizer_steps": args.resume_every, "file": RESUME_FILE,
                          "content": "trainable tensors + AdamW/scheduler/scaler state + RNG (deleted when finished)"},
    }
    start_step = 0
    accum_state = {"train_seconds": 0.0, "tot_seq": 0, "tot_tgt": 0, "tot_samples": 0, "losses_all": []}
    if resuming:
        st = load_resume_state(resume_path, model=model, opt=opt, sched=sched, scaler=scaler, fingerprint=fingerprint)
        start_step = int(st["step"])
        accum_state = st["accum"]
        old_ck = [c for c in old.get("checkpoints", []) if int(c["step"]) <= start_step]
        dropped = truncate_train_log(run_dir / "train_log.jsonl", start_step)
        record = old | {"checkpoints": old_ck}
        record.setdefault("resumes", []).append({
            "from_step": start_step, "resume_state_saved_utc": st.get("saved_utc"), "resumed_utc": rr.utc_stamp(),
            "log_lines_dropped": dropped, "code": rr.git_info(MODULE_FILES), "hardware": rr.hardware_info(),
            "note": "trainable tensors, AdamW / scheduler / scaler state and RNG restored; data order is a function "
                    "of the step index, so steps after from_step are re-run on the same studies"})
        print(f"[resume] {run_id}: from optimizer step {start_step}/{total_steps}", flush=True)
    rr.write_record(run_dir / "run_record.json", record)
    print(f"[run] {run_id}: {n} studies ({args.epoch_fraction:g} epoch), {total_steps} optimizer steps (micro "
          f"{args.micro_batch} x accum {accum}), {variant.n_image_tokens} image tokens, trainable "
          f"{record['model']['trainable_parameters']:,} params {sorted(model.trainable_groups())}", flush=True)

    log_f = open(run_dir / "train_log.jsonl", "a")
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    model.train()
    t_start = time.time()
    train_seconds, tot_seq, tot_tgt, tot_samples = (accum_state["train_seconds"], accum_state["tot_seq"],
                                                    accum_state["tot_tgt"], accum_state["tot_samples"])
    window = {"seq": 0, "tgt": 0, "samples": 0, "seconds": 0.0, "loss": []}
    losses_all: List[float] = list(accum_state["losses_all"])
    step, stop_reason = start_step, "epoch_complete"
    for step in range(start_step + 1, total_steps + 1):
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
                  f"r {window['seq'] / max(window['seconds'], 1e-9):.0f} tok/s "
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
                                             extra={"seed": args.seed, "run_id": run_id, "smoke": bool(args.smoke),
                                                    "stage": variant.stage, "enc_source": record["enc_source"],
                                                    "experiment": "experiment2b"}), path)
            ck = {"tag": tag, "step": step, "fraction": step / total_steps, "path": rr.repo_rel(path),
                  "sha256": rr.sha256_file(path)}
            if variant.head and val_data is not None:
                P = val_classifier_predictions(model, val_data, args.device, amp, args.val_cls_batch)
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
        if args.resume_every and step % args.resume_every == 0 and step < total_steps:
            save_resume_state(resume_path, step=step, model=model, opt=opt, sched=sched, scaler=scaler,
                              fingerprint=fingerprint,
                              accum={"train_seconds": train_seconds, "tot_seq": tot_seq, "tot_tgt": tot_tgt,
                                     "tot_samples": tot_samples, "losses_all": list(losses_all)})
        if args.debug_abort_after_step is not None and step >= args.debug_abort_after_step:
            log_f.close()
            print(f"[debug] simulated crash after step {step}", flush=True)
            return 3
    log_f.close()
    k = max(1, len(losses_all) // 10)
    record["throughput"] = {
        "optimizer_steps_run": step, "samples": tot_samples, "train_seconds": train_seconds,
        "wall_seconds": time.time() - t_start,
        "trained_tokens_per_s_r": tot_seq / max(train_seconds, 1e-9),
        "target_tokens_per_s": tot_tgt / max(train_seconds, 1e-9),
        "samples_per_s": tot_samples / max(train_seconds, 1e-9),
        "mean_seq_tokens_per_sample": tot_seq / max(tot_samples, 1),
        "definition_r": f"non-padding LLM input tokens (BOS + prompt + {variant.n_image_tokens} image + target) per second",
    }
    record["loss_trend"] = {"first_decile_mean": float(np.mean(losses_all[:k])) if losses_all else None,
                            "last_decile_mean": float(np.mean(losses_all[-k:])) if losses_all else None,
                            "all_finite": bool(np.isfinite(losses_all).all()) if losses_all else False}
    record["peak_vram"] = rr.peak_vram()
    record["stop_reason"] = stop_reason
    record["finished_utc"] = rr.utc_stamp()
    rr.write_record(run_dir / "run_record.json", record)
    if resume_path.exists():
        resume_path.unlink()          # ~0.5-0.8 GB; not needed once the run is finished
    rr.append_runs_jsonl(args.runs_dir, record)
    print(f"[done] {run_id}: {stop_reason}; r = {record['throughput']['trained_tokens_per_s_r']:.0f} tok/s; "
          f"loss {record['loss_trend']['first_decile_mean']} -> {record['loss_trend']['last_decile_mean']}", flush=True)
    return 0 if stop_reason != "non_finite_loss" else 2


if __name__ == "__main__":
    raise SystemExit(main())
