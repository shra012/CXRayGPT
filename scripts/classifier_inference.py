#!/usr/bin/env python3
"""Experiment 2 Phase 7: classifier probabilities at a frozen checkpoint (test once, or val preflight).

One invocation = one model x seed. Kinds (DESIGN.md section 2; ANALYSIS_FREEZE.json):

``cnn``     C1 / C1-40 / C2: a ``train_image_classifier.py`` run (``best.pt`` = best full-val epoch).
            Letterbox 224 px (P2), the run's precision, ``channels_last`` and eval batch; the same
            ``predict`` / ``write_predictions`` code that wrote the val predictions. Env: base (torch 2.5).
``cached``  C3 / C4 / C5: a ``train_cached_classifier.py`` run (``best.pt``, trainable tensors only;
            frozen parts = the documented inits: MiniGPT-4 ``llama_proj`` for C3, BLIP-2 Q-Former for
            C5). Pooled Q-Former fast path for C3/C4, ViT tokens for C5; the run's precision and eval
            batch (``cached_classifiers.predict_probs``). Env: xrb-llm.
``gcls``    G1-cls / G4-cls: a ``train_generator.py`` run and checkpoint tag (A13: the cls-selected
            checkpoint). Only ``llama_proj`` + classifier head are needed (no LLM); fp32 weights under
            bf16 autocast at batch 512, exactly as ``train_generator.val_classifier_predictions``. Env: xrb-llm.

Splits:

* ``--split test --test-run --reason "..."``: the checkpoint is loaded and verified first, then
  ``xraybench.evaluate.guard_split_access`` logs one access (``analysis=cls_inference``) and only then
  is any test row read (test feature cache / test images). Refused without ``--test-run --reason``.
* ``--split val --compare-to <val predictions csv>``: Phase 7 preflight. Re-predicts full val with the
  same code path and compares with the predictions written at training time (aggregates only:
  max/mean absolute difference, macro-AUROC-9 of both). Exit 4 if the difference exceeds the tolerance.

Output: ``--out`` CSV in the harness format (``study_id, subject_id, split, model_id, seed, prob_*``;
``model_id`` = ``--model-id``) and ``<out>.json`` (checkpoint sha256, access id, counts, peak VRAM,
``finished_utc`` written last). No report text is involved; nothing row-level is printed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

KINDS = ("cnn", "cached", "gcls")
ROW_KIND = {"C1": "cnn", "C1-40": "cnn", "C2": "cnn", "C3": "cached", "C4": "cached", "C5": "cached",
            "G1-cls": "gcls", "G4-cls": "gcls"}
DEFAULT_TOLERANCE = {"max_abs": 0.02, "auroc9": 1e-3}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def repo_rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", required=True, choices=KINDS)
    p.add_argument("--model-id", required=True, choices=sorted(ROW_KIND), help="Experiment 2 row name (harness model_id)")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", default=None, help="gcls only: checkpoint tag (ckpt50 / ckpt100)")
    p.add_argument("--expect-checkpoint-sha256", default=None, help="refuse unless the checkpoint has this sha256")
    p.add_argument("--expect-seed", type=int, default=None)
    p.add_argument("--split", required=True, choices=("val", "test"))
    p.add_argument("--test-run", action="store_true")
    p.add_argument("--reason", default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare-to", type=Path, default=None, help="val only: predictions written at training time")
    p.add_argument("--tol-max-abs", type=float, default=DEFAULT_TOLERANCE["max_abs"])
    p.add_argument("--tol-auroc9", type=float, default=DEFAULT_TOLERANCE["auroc9"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--manifest-sha256", default=None, help="tests only: expected manifest sha256")
    p.add_argument("--image-root", type=Path, default=None)
    p.add_argument("--cache-root", type=Path, default=None)
    p.add_argument("--proj-init", type=Path, default=None)
    p.add_argument("--qformer-weights", type=Path, default=None)
    p.add_argument("--no-verify-weights", action="store_true")
    p.add_argument("--test-access-log", type=Path, default=None, help="tests only")
    return p.parse_args(argv)


# ----------------------------------------------------------------- loading (no data access)
def load_run(args) -> Dict[str, object]:
    """Run record + checkpoint path/sha256, checked against the expectation; no data is read."""
    if ROW_KIND[args.model_id] != args.kind:
        raise SystemExit(f"{args.model_id} is a {ROW_KIND[args.model_id]!r} row, not {args.kind!r}")
    rec_path = args.run_dir / "run_record.json"
    if not rec_path.exists():
        raise SystemExit(f"no run_record.json in {args.run_dir}")
    rec = json.loads(rec_path.read_text())
    if not rec.get("finished_utc"):
        raise SystemExit(f"{args.run_dir}: run did not finish")
    if args.kind == "gcls":
        if not args.checkpoint:
            raise SystemExit("--kind gcls needs --checkpoint")
        cks = {c["tag"]: c for c in rec.get("checkpoints", [])}
        if args.checkpoint not in cks:
            raise SystemExit(f"checkpoint {args.checkpoint!r} not in {sorted(cks)}")
        ck = cks[args.checkpoint]
    else:
        if args.checkpoint:
            raise SystemExit("--checkpoint is for --kind gcls only (C rows use best.pt)")
        ck = rec.get("checkpoint") or {}
    path = Path(ck.get("path", ""))
    path = path if path.is_absolute() else REPO_ROOT / path
    if not path.exists():
        raise SystemExit(f"checkpoint missing: {path}")
    sha = sha256_file(path)
    if ck.get("sha256") and sha != ck["sha256"]:
        raise SystemExit(f"checkpoint sha256 differs from the run record: {path}")
    if args.expect_checkpoint_sha256 and sha != args.expect_checkpoint_sha256:
        raise SystemExit(f"checkpoint sha256 differs from the frozen value: {path}")
    seed = int(rec["seed"])
    if args.expect_seed is not None and seed != args.expect_seed:
        raise SystemExit(f"run seed {seed} != expected {args.expect_seed}")
    return {"record": rec, "checkpoint_path": path, "checkpoint_sha256": sha, "seed": seed}


def build_cnn(args, run):
    import torch

    from xraybench.models_cnn import build_model

    rec = run["record"]
    arch = rec["model_id"].rsplit("_", 1)[0]          # densenet121_224 -> densenet121
    model = build_model(arch, pretrained=False)
    state = torch.load(run["checkpoint_path"], map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    model = model.to(args.device)
    if rec.get("channels_last", True):
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    return model


def build_cached(args, run):
    import torch

    from xraybench import cached_classifiers as cc
    from xraybench import visual_backbone as vb

    rec = run["record"]
    variant = rec["variant"]
    if variant != args.model_id:
        raise SystemExit(f"run is {variant}, not {args.model_id}")
    if rec.get("fold") is not None:
        raise SystemExit("a fold model is not an endpoint row")
    v = cc.VARIANTS[variant]
    proj_init = None
    if "proj" not in v.trainable:     # C3: the projection stays at its MiniGPT-4 initialisation
        proj_path = args.proj_init or vb.MINIGPT4_PROJ_PATH
        proj_init = vb.load_llama_proj_init(proj_path, None if args.no_verify_weights else vb.MINIGPT4_PROJ_SHA256)
    qformer = None
    if v.feature == "vit":            # C5: BLIP-2 Q-Former init, then the trained Q-Former tensors
        qpath = args.qformer_weights or vb.BLIP2_QFORMER_PATH
        if not args.no_verify_weights:
            vb.verify_weights(qpath, vb.BLIP2_QFORMER_SHA256, "blip2_pretrained_flant5xxl.pth")
        qformer = vb.QFormerEncoder()
        qformer.load_blip2(qpath)
    model = cc.build_model(variant, proj_init=proj_init, qformer=qformer)
    state = torch.load(run["checkpoint_path"], map_location="cpu", weights_only=True)["trainable_state"]
    check_trainable_state(model, state, cc.trainable_groups(model))
    model.load_state_dict(state, strict=False)
    model.to(args.device)
    model.eval()
    return model


def check_trainable_state(model, state: Dict[str, object], groups) -> None:
    """The checkpoint holds exactly the trainable tensors: every trainable key present, no stranger."""
    prefixes = {"proj": "llama_proj.", "head": "classifier.", "qformer": "qformer."}
    want = {k for k in model.state_dict() if any(k.startswith(prefixes[g]) for g in groups)}
    got = set(state)
    if got - set(model.state_dict()):
        raise SystemExit(f"checkpoint has {len(got - set(model.state_dict()))} unknown tensors")
    if want - got:
        raise SystemExit(f"checkpoint lacks {len(want - got)} trainable tensors")


class GClsHead:
    """``llama_proj`` + classifier head of a generator checkpoint (G1-cls / G4-cls), no LLM."""

    def __init__(self, state: Dict[str, Dict[str, object]], device: str):
        import torch
        from torch import nn

        from xraybench.cached_classifiers import ClassifierHead

        if "proj" not in state or "head" not in state:
            raise SystemExit("generator checkpoint has no projection/classifier head")
        w = state["proj"]["weight"]
        self.proj = nn.Linear(w.shape[1], w.shape[0])
        self.proj.load_state_dict(state["proj"])
        self.head = ClassifierHead(w.shape[0])
        self.head.load_state_dict(state["head"])
        self.proj.to(device).float().eval()
        self.head.to(device).float().eval()
        self.device = device
        self.torch = torch

    def predict(self, qformer: np.ndarray, amp) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            q = torch.from_numpy(np.asarray(qformer, dtype=np.float32)).to(self.device)
            with torch.autocast(torch.device(self.device).type, dtype=amp, enabled=amp is not None):
                img = self.proj(q.to(self.proj.weight.dtype))
                logits = self.head(img.mean(dim=1))
            return torch.sigmoid(logits.float()).cpu().numpy()


def build_gcls(args, run):
    import torch

    payload = torch.load(run["checkpoint_path"], map_location="cpu", weights_only=True)
    want = args.model_id.split("-")[0]
    if payload.get("variant") != want:
        raise SystemExit(f"checkpoint variant {payload.get('variant')!r} != {want!r}")
    if int(payload.get("seed", run["seed"])) != run["seed"]:
        raise SystemExit("checkpoint seed differs from the run seed")
    return GClsHead(payload["trainable_state"], args.device)


# ----------------------------------------------------------------- inference (data access)
def frame_and_sha(args):
    from xraybench.data import DEFAULT_MANIFEST, load_manifest

    return load_manifest(args.manifest or DEFAULT_MANIFEST, expected_sha256=args.manifest_sha256)


def predict_cnn(args, run, model, allow_test: bool):
    import torch

    from train_image_classifier import PRECISIONS, make_loader, predict
    from xraybench.data import DEFAULT_IMAGE_ROOT, DEFAULT_MANIFEST, LockedCohortDataset

    rec = run["record"]
    torch.backends.cudnn.benchmark = bool(rec.get("cudnn_benchmark", True))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ds = LockedCohortDataset(args.split, image_size=int(rec["image_size"]), normalize=False, return_ids=False,
                             allow_test=allow_test, manifest_path=args.manifest or DEFAULT_MANIFEST,
                             image_root=args.image_root or DEFAULT_IMAGE_ROOT,
                             expected_sha256=args.manifest_sha256)
    loader, _ = make_loader(ds, batch_size=int(rec.get("eval_batch_size") or 128), shuffle=False, seed=run["seed"],
                            workers=args.workers, drop_last=False)
    amp = PRECISIONS[rec["precision"]] if args.device.startswith("cuda") else None
    probs, _, idx, _ = predict(model, loader, args.device, amp, bool(rec.get("channels_last", True)))
    return ds, probs, idx


def write_cnn(args, ds, probs, idx, seed) -> None:
    from train_image_classifier import write_predictions

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_predictions(args.out, ds, idx, probs, args.model_id, seed)


def predict_features(args, run, model, allow_test: bool):
    """C3/C4/C5 (``cached``) and G-cls (``gcls``): the split's feature cache."""
    from xraybench import cached_classifiers as cc
    from xraybench import visual_backbone as vb
    from xraybench import visual_features as vf

    frame, manifest_sha = frame_and_sha(args)
    rows = frame[frame["split"] == args.split]
    ids: List[str] = rows["study_id"].astype(str).tolist()
    subjects: List[str] = rows["subject_id"].astype(str).tolist()
    if args.kind == "cached":
        rec = run["record"]
        v = cc.VARIANTS[rec["variant"]]
        cache = vf.locate_cache(args.split, v.feature, ids, manifest_sha=manifest_sha, transform=vb.DEFAULT_TRANSFORM,
                                precision="fp16", cache_root=args.cache_root, subset_names=(None,),
                                allow_test=allow_test)
        crow = cache.rows_for(ids)
        pooled = v.feature == "qformer"
        src = (cc.FeatureSource(cc.pooled_qformer_means(cache.array("qformer"), crow), pooled=True) if pooled
               else cc.FeatureSource(cache.array(v.feature), crow, pooled=False))
        cfg = cc.TrainConfig(seed=run["seed"], max_epochs=1, eval_batch_size=int(rec.get("eval_batch_size") or 512),
                             device=args.device, precision=rec.get("precision", "fp32"))
        P = cc.predict_probs(model, src, cfg)
    else:
        import torch

        cache = vf.locate_cache(args.split, "qformer", ids, manifest_sha=manifest_sha, transform=vb.DEFAULT_TRANSFORM,
                                precision="fp16", cache_root=args.cache_root, subset_names=(None,),
                                allow_test=allow_test)
        prec = run["record"].get("precision", "bf16")
        amp = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[prec] if args.device.startswith("cuda") else None
        bs = int(run["record"].get("val_cls_batch") or 512)
        P = np.concatenate([model.predict(cache.get(ids[s:s + bs]), amp) for s in range(0, len(ids), bs)]
                           ).astype(np.float64)
    return ids, subjects, P, cache.describe()


def write_features(args, ids, subjects, P, seed) -> None:
    from xraybench import run_records as rr

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rr.write_prob_predictions(args.out, ids, subjects, args.split, P, args.model_id, seed)


def compare_val(args, out_csv: Path, ref_csv: Path) -> Dict[str, object]:
    """Aggregate agreement of the re-predicted val probabilities with the training-time file."""
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    from xraybench import LABEL_COLUMNS, LABELS, PRIMARY_LABELS, PROB_COLUMNS

    new = pd.read_csv(out_csv, dtype={"study_id": str}).set_index("study_id")
    ref = pd.read_csv(ref_csv, dtype={"study_id": str})
    if "seed" in ref.columns:
        ref = ref[ref["seed"].astype(int) == int(new["seed"].iloc[0])]
    ref = ref.set_index("study_id")
    if set(new.index) != set(ref.index):
        return {"pass": False, "problem": "study sets differ", "n_new": len(new), "n_ref": len(ref)}
    ref = ref.loc[new.index]
    a, b = new[list(PROB_COLUMNS)].to_numpy(float), ref[list(PROB_COLUMNS)].to_numpy(float)
    diff = np.abs(a - b)
    frame, _ = frame_and_sha(args)
    y = frame.assign(study_id=frame["study_id"].astype(str)).set_index("study_id").loc[list(new.index),
                                                                                         list(LABEL_COLUMNS)]
    Y = y.to_numpy(int)
    idx9 = [LABELS.index(n) for n in PRIMARY_LABELS]

    def auroc9(P):
        return float(np.mean([roc_auc_score(Y[:, j], P[:, j]) for j in idx9]))

    a9, b9 = auroc9(a), auroc9(b)
    out = {"n": int(len(new)), "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
           "macro_auroc_9_new": a9, "macro_auroc_9_ref": b9, "abs_diff_macro_auroc_9": abs(a9 - b9),
           "tolerance": {"max_abs": args.tol_max_abs, "auroc9": args.tol_auroc9}}
    out["pass"] = bool(out["max_abs_diff"] <= args.tol_max_abs and out["abs_diff_macro_auroc_9"] <= args.tol_auroc9)
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.split == "val" and (args.test_run or args.reason):
        raise SystemExit("--test-run/--reason are for --split test only")
    if args.split == "test" and args.compare_to:
        raise SystemExit("--compare-to is a val preflight option")
    run = load_run(args)                                   # 1. checkpoint located and verified (no data)
    if args.device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available")
        torch.cuda.reset_peak_memory_stats()
    model = {"cnn": build_cnn, "cached": build_cached, "gcls": build_gcls}[args.kind](args, run)   # 2. weights loaded
    access_id = None
    if args.split == "test":                              # 3. logged access, before any test row is read
        from xraybench.evaluate import TEST_ACCESS_LOG, guard_split_access

        access_id = guard_split_access("test", args.test_run, args.reason, model_id=args.model_id,
                                       experiment="experiment2", analysis="cls_inference", seeds=[run["seed"]],
                                       config_hash=sha256_file(Path(__file__)),
                                       inputs_sha256=run["checkpoint_sha256"],
                                       log_path=args.test_access_log or TEST_ACCESS_LOG)
    allow_test = args.split == "test" and args.test_run
    t0 = time.time()
    if args.kind == "cnn":
        ds, probs, idx = predict_cnn(args, run, model, allow_test)
        write_cnn(args, ds, probs, idx, run["seed"])
        n, features = len(ds), {"images": ds.describe() if hasattr(ds, "describe") else None}
    else:
        ids, subjects, P, desc = predict_features(args, run, model, allow_test)
        write_features(args, ids, subjects, P, run["seed"])
        n, features = len(ids), desc
    seconds = time.time() - t0
    peak = None
    if args.device.startswith("cuda"):
        import torch

        peak = {"allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
    rec = {"experiment": "experiment2", "model_id": args.model_id, "kind": args.kind, "seed": run["seed"],
           "split": args.split, "run_dir": repo_rel(args.run_dir), "checkpoint_tag": args.checkpoint,
           "checkpoint": {"path": repo_rel(run["checkpoint_path"]), "sha256": run["checkpoint_sha256"]},
           "n_studies": int(n), "features": features, "seconds": round(seconds, 2), "peak_vram": peak,
           "output": {"path": repo_rel(args.out), "sha256": sha256_file(args.out)}, "test_access_id": access_id,
           "code_sha256": sha256_file(Path(__file__)), "created_utc": utc()}
    rc = 0
    if args.compare_to:
        rec["compare_val"] = compare_val(args, args.out, args.compare_to)
        rc = 0 if rec["compare_val"]["pass"] else 4
    rec["finished_utc"] = utc()
    Path(str(args.out) + ".json").write_text(json.dumps(rec, indent=1, default=str))
    summary = {"model_id": args.model_id, "seed": run["seed"], "split": args.split, "n": int(n),
               "seconds": round(seconds, 1)}
    if args.compare_to:
        summary.update({k: rec["compare_val"].get(k) for k in ("pass", "max_abs_diff", "abs_diff_macro_auroc_9")})
    print(json.dumps(summary), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
