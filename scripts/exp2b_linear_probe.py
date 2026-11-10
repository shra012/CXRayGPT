#!/usr/bin/env python3
"""Experiment 2b step 2: encoder linear-probe screen (P-gate, STEP2_DESIGN_DRAFT section 3). CPU.

Same head and data for every encoder; runs on cached features only (no image is read):

* probe input: EVA = mean of its 32 Q-Former tokens (768); RAD-DINO / BiomedCLIP-CXR =
  [CLS (+) mean of the 144 pooled tokens] (1536) (``xraybench.encoders_2b.probe_vector``);
* head: LayerNorm -> Linear(-> 14), BCE (mean) on the U-Zero labels, AdamW lr 1e-3, wd 1e-4,
  batch 256, **10 epochs, last epoch kept** (no early stopping, no val-based selection),
  seed 20261015 (init and the per-epoch order);
* training data: the 35,106 generator-train studies (``generator_train_40pct.csv``), the same for
  all encoders;
* endpoint: macro-AUROC-9 on the **official-validate stratum** of val (``split_source ==
  'official'``; 1,583 studies, encoder-unseen); full val and the carve-out stratum are descriptive.

Subcommands: ``probe`` (one encoder -> ``<out>.json`` aggregates + git-ignored per-study val
probabilities) and ``gate`` (the section-3 rule over the probe JSONs -> E*, G-ENC go/no-go).
Val only; no test path.

Example (any env with torch + sklearn; CPU)::

  CUDA_VISIBLE_DEVICES= python scripts/exp2b_linear_probe.py probe --encoder eva
  CUDA_VISIBLE_DEVICES= python scripts/exp2b_linear_probe.py probe --encoder raddino
  python scripts/exp2b_linear_probe.py gate --probe eva=.../probe_eva.json --probe raddino=.../probe_raddino.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from xraybench import LABEL_COLUMNS  # noqa: E402
from xraybench import encoders_2b as enc  # noqa: E402
from xraybench import feature_cache_2b as fc  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench import visual_backbone as vb  # noqa: E402
from xraybench import visual_features as vf  # noqa: E402
from xraybench.data import DEFAULT_MANIFEST, load_manifest, load_study_list  # noqa: E402

E2_SUBSETS = REPO_ROOT / "experiments" / "experiment2" / "subsets"
GENERATOR_CSV = E2_SUBSETS / "generator_train_40pct.csv"
CHECKSUMS = E2_SUBSETS / "checksums.sha256"
OUT_DIR = REPO_ROOT / "experiments" / "experiment2b" / "runs" / "step2" / "probes"
ENCODER_SOURCE = {"eva": "qformer", "raddino": "raddino", "biomedclipcxr": "biomedclipcxr", "c2comp": "c2comp"}
RECIPE = {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 256, "epochs": 10, "head": "LayerNorm -> Linear(d, 14)",
          "loss": "BCE (mean, no pos_weight)", "kept": "last epoch"}
GATE_DELTA = 0.02            # design 3 rule 2
TIE_MARGIN = 0.005           # design 3 rule 1


class ProbeHead(nn.Sequential):
    def __init__(self, d: int, n: int = 14):
        super().__init__(nn.LayerNorm(d), nn.Linear(d, n))


def probe_matrix(cache, source: str, ids: List[str], chunk: int = 512) -> np.ndarray:
    """(N, d) probe vectors, read in row order chunks (memmap-friendly)."""
    rows = cache.rows_for(ids)
    order = np.argsort(rows)
    out = None
    arr = cache.array(source)
    for s in range(0, len(order), chunk):
        sel = order[s:s + chunk]
        x = torch.from_numpy(np.asarray(arr[rows[sel]], dtype=np.float32))
        v = enc.probe_vector(x, source).numpy()
        if out is None:
            out = np.empty((len(ids), v.shape[1]), dtype=np.float32)
        out[sel] = v
    return out


def train_probe(X: np.ndarray, Y: np.ndarray, seed: int, recipe=RECIPE) -> ProbeHead:
    g = torch.Generator().manual_seed(int(seed))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        head = ProbeHead(X.shape[1], Y.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y.astype(np.float32))
    crit = nn.BCEWithLogitsLoss()
    head.train()
    for _ in range(recipe["epochs"]):
        perm = torch.randperm(len(Xt), generator=g)
        for s in range(0, len(perm), recipe["batch_size"]):
            idx = perm[s:s + recipe["batch_size"]]
            loss = crit(head(Xt[idx]), Yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    head.eval()
    return head


@torch.no_grad()
def predict(head: ProbeHead, X: np.ndarray) -> np.ndarray:
    return torch.sigmoid(head(torch.from_numpy(X))).numpy().astype(np.float64)


def open_cache(args, source: str, split: str, ids: List[str], manifest_sha: str):
    if source == "qformer":
        names = (None, "generator_train_40pct") if split == "train" else (None,)
        return vf.locate_cache(split, "qformer", ids, manifest_sha=manifest_sha, transform=args.transform,
                               precision="fp16", cache_root=args.cache_root, subset_names=names)
    return fc.locate(split, source, ids, manifest_sha=manifest_sha, precision="fp16", cache_root=args.cache_root_2b,
                     checkpoint_sha256=args.c2comp_sha256)


def cmd_probe(args) -> int:
    torch.set_num_threads(args.threads)
    source = ENCODER_SOURCE[args.encoder]
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    train_ids, gen_sha = load_study_list(args.generator_csv, checksums_path=args.checksums)
    f = frame.astype({"study_id": str}).set_index("study_id")
    if not f.loc[train_ids, "split"].eq("train").all():
        raise SystemExit("generator studies must be locked-train studies")
    val = frame[frame["split"] == "val"].astype({"study_id": str})
    val_ids = val["study_id"].tolist()
    strata = fc.val_strata(args.manifest, args.manifest_sha256)
    official = np.array([strata[s] == "official" for s in val_ids])
    t0 = time.time()
    tr_cache = open_cache(args, source, "train", train_ids, manifest_sha)
    va_cache = open_cache(args, source, "val", val_ids, manifest_sha)
    Xtr, Xva = probe_matrix(tr_cache, source, train_ids), probe_matrix(va_cache, source, val_ids)
    Ytr = f.loc[train_ids, list(LABEL_COLUMNS)].to_numpy(dtype=np.float32)
    Yva = f.loc[val_ids, list(LABEL_COLUMNS)].to_numpy(dtype=np.float32)
    t_read = time.time() - t0
    head = train_probe(Xtr, Ytr, args.seed)
    P = predict(head, Xva)
    res = {s: rr.macro_auroc(Yva[m], P[m]) for s, m in (("official_validate", official), ("full_val", np.ones_like(official)),
                                                        ("train_carveout", ~official))}
    out = Path(args.out) if args.out else OUT_DIR / f"probe_{args.encoder}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    pred_path = out.with_suffix(".val_probs.csv")
    pred_sha = rr.write_prob_predictions(pred_path, val_ids, val["subject_id"].astype(str).tolist(), "val", P,
                                         f"probe-{args.encoder}", args.seed)
    summary = {
        "created_utc": rr.utc_stamp(), "experiment": "experiment2b", "step": "step2", "analysis": "P-gate linear probe",
        "encoder": args.encoder, "source": source, "seed": args.seed, "probe_dim": int(Xtr.shape[1]),
        "recipe": RECIPE, "train": {"list": rr.repo_rel(args.generator_csv), "sha256": gen_sha, "n": len(train_ids)},
        "val": {"n": len(val_ids), "n_official_validate": int(official.sum()), "n_train_carveout": int((~official).sum())},
        "features": {"train": tr_cache.describe(), "val": va_cache.describe()},
        "endpoint": "macro_auroc_9 on official_validate",
        "macro_auroc_9": {k: v["macro_auroc_9"] for k, v in res.items()},
        "macro_auroc_14": {k: v["macro_auroc_14"] for k, v in res.items()},
        "per_label_auroc_official_validate": res["official_validate"]["per_label_auroc"],
        "val_probs": {"path": rr.repo_rel(pred_path), "sha256": pred_sha},
        "seconds": {"read_features": t_read, "total": time.time() - t0},
        "code": rr.git_info([Path(__file__), REPO_ROOT / "xraybench" / "encoders_2b.py"]),
        "test_split_read": False,
    }
    out.write_text(json.dumps(summary, indent=1, default=float))
    print(f"[probe] {args.encoder}: macro-AUROC-9 official-validate {summary['macro_auroc_9']['official_validate']:.4f} "
          f"(full val {summary['macro_auroc_9']['full_val']:.4f}); {out}", flush=True)
    return 0


def gate(probes: Dict[str, float]) -> Dict[str, object]:
    """Design 3: E* = argmax over the CXR encoders (RAD-DINO on ties < 0.005); G-ENC only if
    probe(E*) - probe(EVA) >= +0.02."""
    if "eva" not in probes or "raddino" not in probes:
        raise ValueError("the gate needs the eva and raddino probes")
    e_star = "raddino"
    if "biomedclipcxr" in probes and probes["biomedclipcxr"] - probes["raddino"] >= TIE_MARGIN:
        e_star = "biomedclipcxr"
    delta = probes[e_star] - probes["eva"]
    return {"e_star": e_star, "delta_vs_eva": delta, "g_enc_go": bool(delta >= GATE_DELTA),
            "rule": f"E* = argmax(RAD-DINO, BiomedCLIP-CXR), RAD-DINO unless BiomedCLIP-CXR leads by >= {TIE_MARGIN}; "
                    f"G-ENC runs only if probe(E*) - probe(EVA) >= {GATE_DELTA} (official-validate macro-AUROC-9)",
            "probes_official_validate": probes}


def cmd_gate(args) -> int:
    vals = {}
    for item in args.probe:
        name, _, path = item.partition("=")
        rec = json.loads(Path(path).read_text())
        if rec.get("encoder") != name:
            raise SystemExit(f"{path} is the {rec.get('encoder')} probe, not {name}")
        vals[name] = float(rec["macro_auroc_9"]["official_validate"])
    res = gate(vals)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("probe")
    q.add_argument("--encoder", required=True, choices=sorted(ENCODER_SOURCE))
    q.add_argument("--seed", type=int, default=20261015)
    q.add_argument("--c2comp-sha256", default=None, help="--encoder c2comp (descriptive only)")
    q.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    q.add_argument("--manifest-sha256", default=None)
    q.add_argument("--generator-csv", type=Path, default=GENERATOR_CSV)
    q.add_argument("--checksums", type=Path, default=CHECKSUMS)
    q.add_argument("--cache-root", type=Path, default=None)
    q.add_argument("--cache-root-2b", type=Path, default=None)
    q.add_argument("--transform", default=vb.DEFAULT_TRANSFORM, choices=vb.TRANSFORMS)
    q.add_argument("--threads", type=int, default=8)
    q.add_argument("--out", type=Path, default=None)
    g = sub.add_parser("gate")
    g.add_argument("--probe", action="append", required=True, help="encoder=probe.json")
    g.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return {"probe": cmd_probe, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
