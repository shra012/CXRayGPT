#!/usr/bin/env python3
"""Experiment 2b classifier arm (STEP2_DESIGN.md section C, pre-registered 2026-11-11; drafted in
CLASSIFIER_DESIGN_DRAFT.md; VAL ONLY). CPU by default; K-RAD runs on the GPU in the step-2 queue.

Arms (design section 2):

* ``K-RAD``  cls-only G-ENC classifier path on cached RAD-DINO tokens (145 x 768):
  mlp2x_gelu projector (768 -> 4096 -> GELU -> 4096) per token -> mean -> LN -> Dropout 0.1 ->
  Linear(4096 -> 14); BCE only (no LLM, no LM loss); generator-train (40%) studies.
* ``K-FUSE`` (optional, descriptive) cls-only G-FUSE path: EVA Q-Former 32 tokens -> llama_proj
  (MiniGPT-4 init) and C2-comp 49 tokens -> mlp2x_gelu; mean of the 81 projected tokens -> head.
* ``K-ENS2`` / ``K-ENS3`` fixed equal-weight, seed-matched logit-mean ensembles of
  {C2, C1} / {C2, C1, K-RAD} val predictions (nothing fitted).

Subcommands:

* ``train``    one head arm, one seed -> run dir with ``run_record.json``, ``head.pt`` and the
               harness-format val probabilities ``val_probs.csv`` (git-ignored; no val metric is
               computed or used here: fixed recipe, last epoch kept);
* ``pool``     the per-seed val files of one arm -> ``<arm>_val_seeds3.csv``;
* ``ensemble`` the members of K-ENS2 / K-ENS3 -> ``<name>_val_seeds3.csv``;
* ``select``   paired patient-cluster bootstrap against C2 / C1 / G1-cls on the official-validate
               stratum (primary) and full val, then the section-4 rule -> ``classifier_results.json``
               (aggregates only).

Val only: there is no ``test`` choice anywhere, and every prediction file must hold only
``split == 'val'`` rows. Example::

  CUDA_VISIBLE_DEVICES= python scripts/exp2b_classifier_arm.py ensemble --name K-ENS2
  CUDA_VISIBLE_DEVICES= python scripts/exp2b_classifier_arm.py train --arm K-RAD --seed 20261015
  python scripts/exp2b_classifier_arm.py pool --arm K-RAD
  python scripts/exp2b_classifier_arm.py ensemble --name K-ENS3
  python scripts/exp2b_classifier_arm.py select
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from xraybench import LABEL_COLUMNS, LABELS, LOCKED_MANIFEST_SHA256, PRIMARY_LABELS, PROB_COLUMNS  # noqa: E402
from xraybench import feature_cache_2b as fc  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench import visual_backbone as vb  # noqa: E402
from xraybench import visual_features as vf  # noqa: E402
from xraybench.cached_classifiers import ClassifierHead  # noqa: E402
from xraybench.data import DEFAULT_MANIFEST, load_manifest, load_study_list  # noqa: E402

E2_SUBSETS = REPO_ROOT / "experiments" / "experiment2" / "subsets"
E2_PRED = REPO_ROOT / "experiments" / "experiment2" / "predictions"
GENERATOR_CSV = E2_SUBSETS / "generator_train_40pct.csv"
CHECKSUMS = E2_SUBSETS / "checksums.sha256"
OUT_DIR = REPO_ROOT / "experiments" / "experiment2b" / "runs" / "classifier"
DESIGN_DOC = "experiments/experiment2b/STEP2_DESIGN.md (section C)"

SEEDS = (20261015, 20261016, 20261017)
HIDDEN = 4096
PROJ_INIT_SEED_OFFSET = 1009            # as xraybench.generator_2b (projector RNG independent of anything else)
RECIPE = {"lr": 1e-4, "weight_decay": 1e-4, "warmup_frac": 0.05, "epochs": 10, "batch_size": 64, "dropout": 0.1,
          "hidden": HIDDEN, "loss": "BCEWithLogits (mean, no pos_weight)", "kept": "last epoch (no val selection)",
          "precision": "fp32", "labels": "U-Zero manifest labels (label_*)"}


@dataclass(frozen=True)
class Block:
    name: str        # 'enc' | 'eva' | 'cnn'  (module names as in xraybench.generator_2b)
    source: str      # cache kind
    n_tokens: int
    in_dim: int
    projector: str   # 'linear' | 'mlp2x_gelu'
    init: str        # 'random' | 'minigpt4'


HEAD_ARMS: Dict[str, Tuple[Block, ...]] = {
    "K-RAD": (Block("enc", "raddino", 145, 768, "mlp2x_gelu", "random"),),
    "K-FUSE": (Block("eva", "qformer", 32, 768, "linear", "minigpt4"),
               Block("cnn", "c2comp", 49, 768, "mlp2x_gelu", "random")),
}
ENSEMBLES: Dict[str, Tuple[str, ...]] = {"K-ENS2": ("C2", "C1"), "K-ENS3": ("C2", "C1", "K-RAD")}
SHORTLIST = ("K-RAD", "K-ENS2", "K-ENS3")          # selection candidates, in tie-break order (fewest models first)
N_MODELS_AT_INFERENCE = {"K-RAD": 1, "K-ENS2": 2, "K-ENS3": 3}
USES_RADDINO = frozenset({"K-RAD", "K-ENS3"})     # optimism flag (design 3.3)
COMPARATORS = ("C2", "C1", "G1-cls")
DEFAULT_PRED = {"C1": E2_PRED / "C1_val_seeds3.csv", "C2": E2_PRED / "C2_val_seeds3.csv",
                "G1-cls": E2_PRED / "G1-cls_val_seeds3.csv", "K-RAD": OUT_DIR / "K-RAD_val_seeds3.csv",
                "K-FUSE": OUT_DIR / "K-FUSE_val_seeds3.csv", "K-ENS2": OUT_DIR / "K-ENS2_val_seeds3.csv",
                "K-ENS3": OUT_DIR / "K-ENS3_val_seeds3.csv"}
# design section 4
CI_LEVEL = 1 - 0.05 / len(SHORTLIST)
NI_MARGIN = 0.010
TIE_MARGIN = 0.003
OPTIMISM_MARGIN = 0.02
LOGIT_CLIP = 1e-6


# ====================================================================== model
class TokenMeanClassifier(nn.Module):
    """Classifier path of G-ENC / G-FUSE without the LLM: every block's tokens through its
    projector, mean over *all* projected tokens, then G1's head (LN -> Dropout -> Linear).

    ``forward`` uses the exact affine shortcut: for ``linear`` blocks proj(mean x); for
    ``mlp2x_gelu`` blocks L2(mean GELU(L1 x)). ``forward_tokens`` is the literal path (tests)."""

    def __init__(self, blocks: Sequence[Block], *, seed: int, hidden: int = HIDDEN, dropout: float = 0.1,
                 n_labels: int = 14, proj_init: Optional[Mapping[str, torch.Tensor]] = None):
        super().__init__()
        self.blocks = tuple(blocks)
        self.projectors = nn.ModuleDict()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) + PROJ_INIT_SEED_OFFSET)
            for b in self.blocks:
                if b.projector == "linear":
                    self.projectors[b.name] = nn.Linear(b.in_dim, hidden)
                elif b.projector == "mlp2x_gelu":
                    self.projectors[b.name] = nn.Sequential(nn.Linear(b.in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
                else:
                    raise ValueError(f"unknown projector {b.projector!r}")
            torch.manual_seed(int(seed))
            self.classifier = ClassifierHead(hidden, n_labels, dropout)
        for b in self.blocks:
            if b.init == "minigpt4":
                if proj_init is None:
                    raise ValueError(f"block {b.name} needs the MiniGPT-4 llama_proj init")
                with torch.no_grad():
                    self.projectors[b.name].weight.copy_(proj_init["weight"])
                    self.projectors[b.name].bias.copy_(proj_init["bias"])
        self.n_total = sum(b.n_tokens for b in self.blocks)

    def _check(self, visual: Mapping[str, torch.Tensor]):
        for b in self.blocks:
            x = visual[b.source]
            if tuple(x.shape[1:]) != (b.n_tokens, b.in_dim):
                raise ValueError(f"{b.source}: expected (B, {b.n_tokens}, {b.in_dim}), got {tuple(x.shape)}")

    def pooled(self, visual: Mapping[str, torch.Tensor]) -> torch.Tensor:
        self._check(visual)
        total = None
        for b in self.blocks:
            x, p = visual[b.source].float(), self.projectors[b.name]
            if b.projector == "linear":
                s = p(x.mean(dim=1))
            else:
                s = p[2](F.gelu(p[0](x)).mean(dim=1))
            s = s * (b.n_tokens / self.n_total)
            total = s if total is None else total + s
        return total

    def forward(self, visual: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.classifier(self.pooled(visual))

    def forward_tokens(self, visual: Mapping[str, torch.Tensor]) -> torch.Tensor:
        self._check(visual)
        toks = torch.cat([self.projectors[b.name](visual[b.source].float()) for b in self.blocks], dim=1)
        return self.classifier(toks.mean(dim=1))


# ====================================================================== features
class MultiCache:
    """Row-aligned batches of several token caches (memmap reads in ascending row order)."""

    def __init__(self, caches: Mapping[str, object], study_ids: Sequence[str]):
        self.caches = dict(caches)
        self.study_ids = [str(s) for s in study_ids]
        self.rows = {k: c.rows_for(self.study_ids) for k, c in self.caches.items()}
        self.arrays = {k: c.array(k) for k, c in self.caches.items()}

    def __len__(self) -> int:
        return len(self.study_ids)

    def batch(self, idx: np.ndarray) -> Dict[str, torch.Tensor]:
        out = {}
        for k, arr in self.arrays.items():
            r = self.rows[k][np.asarray(idx)]
            order = np.argsort(r, kind="stable")
            x = np.asarray(arr[r[order]], dtype=np.float32)
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            out[k] = torch.from_numpy(x[inv])
        return out


def open_caches(args, blocks: Sequence[Block], split: str, ids: List[str], manifest_sha: str) -> MultiCache:
    if split not in ("train", "val"):
        raise SystemExit("classifier arm: train/val only")
    caches = {}
    for b in blocks:
        if b.source == "qformer":
            names = (None, "generator_train_40pct") if split == "train" else (None,)
            caches[b.source] = vf.locate_cache(split, "qformer", ids, manifest_sha=manifest_sha, transform=args.transform,
                                               precision="fp16", cache_root=args.cache_root, subset_names=names)
        else:
            if b.source == "c2comp" and not args.c2comp_sha256:
                raise SystemExit("K-FUSE needs --c2comp-sha256 (the C2-comp checkpoint of the step-2 cache)")
            caches[b.source] = fc.locate(split, b.source, ids, manifest_sha=manifest_sha, precision="fp16",
                                         cache_root=args.cache_root_2b, checkpoint_sha256=args.c2comp_sha256)
    return MultiCache(caches, ids)


@torch.no_grad()
def predict(model: TokenMeanClassifier, data: MultiCache, device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(data), batch_size):
        v = {k: x.to(device) for k, x in data.batch(np.arange(s, min(len(data), s + batch_size))).items()}
        out.append(torch.sigmoid(model(v).float()).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train_head(model: TokenMeanClassifier, data: MultiCache, Y: np.ndarray, seed: int, device, recipe=RECIPE,
               max_steps: Optional[int] = None, log=print) -> List[Dict[str, float]]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    steps_per_epoch = math.ceil(len(data) / recipe["batch_size"])
    if max_steps is not None:
        steps_per_epoch = min(steps_per_epoch, max_steps)
    total = steps_per_epoch * recipe["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, rr.lr_lambda_factory(total, int(recipe["warmup_frac"] * total)))
    crit = nn.BCEWithLogitsLoss()
    Yt = torch.from_numpy(np.asarray(Y, dtype=np.float32))
    gen = torch.Generator().manual_seed(int(seed))
    history = []
    for epoch in range(recipe["epochs"]):
        model.train()
        order = torch.randperm(len(data), generator=gen).numpy()
        t0, loss_sum, seen = time.time(), 0.0, 0
        for step in range(steps_per_epoch):
            idx = order[step * recipe["batch_size"]:(step + 1) * recipe["batch_size"]]
            if len(idx) == 0:
                break
            v = {k: x.to(device) for k, x in data.batch(idx).items()}
            loss = crit(model(v).float(), Yt[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss) * len(idx)
            seen += len(idx)
        history.append({"epoch": epoch, "train_loss": loss_sum / max(1, seen), "train_studies": seen,
                        "seconds": time.time() - t0, "lr_end": sched.get_last_lr()[0]})
        log(f"  [epoch {epoch}] train_loss {history[-1]['train_loss']:.4f} ({history[-1]['seconds']:.0f} s)")
    return history


def cmd_train(args) -> int:
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not args.allow_gpu:
        raise SystemExit("GPU use needs --allow-gpu (one GPU job at a time; check the queue first)")
    blocks = HEAD_ARMS[args.arm]
    if not args.smoke and args.epochs is not None:
        raise SystemExit("the recipe is fixed (10 epochs); --epochs is for --smoke only")
    recipe = dict(RECIPE, epochs=args.epochs if args.epochs is not None else RECIPE["epochs"])
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    train_ids, gen_sha = load_study_list(args.generator_csv, checksums_path=args.checksums)
    f = frame.astype({"study_id": str, "subject_id": str}).set_index("study_id")
    if not f.loc[train_ids, "split"].eq("train").all():
        raise SystemExit("generator studies must be locked-train studies")
    val = frame[frame["split"] == "val"].astype({"study_id": str, "subject_id": str})
    val_ids = val["study_id"].tolist()
    if set(train_ids) & set(val_ids):
        raise SystemExit("train / val overlap")
    run_dir = Path(args.runs_dir) / f"{args.arm}_seed{args.seed}"
    if (run_dir / "run_record.json").exists() and json.loads((run_dir / "run_record.json").read_text()).get("finished_utc"):
        print(f"[skip] {run_dir} is complete")
        return 0
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = open_caches(args, blocks, "train", train_ids, manifest_sha)
    va = open_caches(args, blocks, "val", val_ids, manifest_sha)
    Ytr = f.loc[train_ids, list(LABEL_COLUMNS)].to_numpy(dtype=np.float32)
    proj_init = None
    if any(b.init == "minigpt4" for b in blocks):
        proj_init = vb.load_llama_proj_init(args.proj_init, None if args.no_verify_weights else vb.MINIGPT4_PROJ_SHA256)
    model = TokenMeanClassifier(blocks, seed=args.seed, hidden=args.hidden, dropout=recipe["dropout"], proj_init=proj_init)
    device = torch.device(args.device)
    record = {
        "created_utc": rr.utc_stamp(), "experiment": "experiment2b", "analysis": "classifier arm (val only, pre-registered in STEP2_DESIGN.md)",
        "design": DESIGN_DOC, "arm": args.arm, "seed": args.seed, "smoke": bool(args.smoke),
        "blocks": [b.__dict__ for b in blocks], "recipe": recipe | {"hidden": args.hidden},
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "train": {"list": rr.repo_rel(args.generator_csv), "sha256": gen_sha, "n": len(train_ids)},
        "val": {"n": len(val_ids)}, "features": {"train": {k: c.describe() for k, c in tr.caches.items()},
                                                   "val": {k: c.describe() for k, c in va.caches.items()}},
        "device": args.device, "threads": args.threads,
        "code": rr.git_info([Path(__file__)]), "test_split_read": False,
    }
    rr.write_record(run_dir / "run_record.json", record)
    print(f"[train] {args.arm} seed {args.seed}: {len(train_ids)} train studies, {record['parameters']:,} params", flush=True)
    record["history"] = train_head(model, tr, Ytr, args.seed, device, recipe, max_steps=args.max_steps)
    P = predict(model, va, device)
    pred_sha = rr.write_prob_predictions(run_dir / "val_probs.csv", val_ids, val["subject_id"].tolist(), "val", P,
                                         args.arm, args.seed)
    torch.save({"arm": args.arm, "seed": args.seed, "state": {k: v.cpu() for k, v in model.state_dict().items()}},
               run_dir / "head.pt")
    record.update({"val_probs": {"path": rr.repo_rel(run_dir / "val_probs.csv"), "sha256": pred_sha},
                   "head": {"path": rr.repo_rel(run_dir / "head.pt"), "sha256": rr.sha256_file(run_dir / "head.pt")},
                   "seconds": time.time() - t0, "finished_utc": rr.utc_stamp(),
                   "note": "no val metric computed at training time; evaluation and selection only in `select`"})
    rr.write_record(run_dir / "run_record.json", record)
    print(f"[done] {args.arm} seed {args.seed}: {run_dir}", flush=True)
    return 0


# ====================================================================== prediction files
def read_val_predictions(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"study_id": str, "subject_id": str})
    missing = [c for c in ("study_id", "subject_id", "split", "model_id", "seed", *PROB_COLUMNS) if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing[:4]}")
    if set(df["split"].astype(str)) != {"val"}:
        raise SystemExit(f"{path}: only split == 'val' predictions are accepted")
    if df.duplicated(["seed", "study_id"]).any():
        raise SystemExit(f"{path}: duplicate (seed, study_id) rows")
    return df


def per_seed(df: pd.DataFrame, study_ids: Sequence[str]) -> Dict[int, np.ndarray]:
    out = {}
    for seed, g in df.groupby("seed", sort=True):
        g = g.set_index("study_id")
        miss = [s for s in study_ids if s not in g.index]
        if miss:
            raise SystemExit(f"seed {seed}: {len(miss)} studies missing")
        out[int(seed)] = g.loc[list(study_ids), list(PROB_COLUMNS)].to_numpy(dtype=np.float64)
    return out


def logit_mean(prob_list: Sequence[np.ndarray]) -> np.ndarray:
    z = [np.log(np.clip(p, LOGIT_CLIP, 1 - LOGIT_CLIP)) - np.log1p(-np.clip(p, LOGIT_CLIP, 1 - LOGIT_CLIP)) for p in prob_list]
    return 1.0 / (1.0 + np.exp(-np.mean(z, axis=0)))


def write_seed_file(path: Path, study_ids, subject_ids, per_seed_probs: Mapping[int, np.ndarray], model_id: str) -> str:
    frames = []
    for seed, P in sorted(per_seed_probs.items()):
        tmp = Path(str(path) + f".seed{seed}.tmp")
        rr.write_prob_predictions(tmp, study_ids, subject_ids, "val", P, model_id, seed)
        frames.append(pd.read_csv(tmp, dtype={"study_id": str, "subject_id": str}))
        tmp.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False, float_format="%.6g")
    return rr.sha256_file(path)


def cmd_pool(args) -> int:
    run_dirs = args.run_dir or [Path(args.runs_dir) / f"{args.arm}_seed{s}" for s in SEEDS]
    frames = []
    for d in run_dirs:
        rec = json.loads((Path(d) / "run_record.json").read_text())
        if rec.get("arm") != args.arm or not rec.get("finished_utc"):
            raise SystemExit(f"{d}: not a finished {args.arm} run")
        if rec.get("smoke") and not args.allow_smoke:
            raise SystemExit(f"{d}: smoke run")
        p = Path(d) / "val_probs.csv"
        if rr.sha256_file(p) != rec["val_probs"]["sha256"]:
            raise SystemExit(f"{p}: sha256 differs from its run record")
        frames.append(read_val_predictions(p))
    df = pd.concat(frames, ignore_index=True)
    seeds = sorted(df["seed"].unique().tolist())
    if len(seeds) != len(run_dirs):
        raise SystemExit("duplicate seeds among the runs")
    sets = {frozenset(g["study_id"]) for _, g in df.groupby("seed")}
    if len(sets) != 1:
        raise SystemExit("the seeds cover different study sets")
    out = Path(args.out) if args.out else Path(args.runs_dir) / f"{args.arm}_val_seeds{len(seeds)}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.6g")
    print(f"[pool] {args.arm}: seeds {seeds} -> {out}")
    return 0


def cmd_ensemble(args) -> int:
    members = ENSEMBLES[args.name]
    paths = {m: DEFAULT_PRED[m] for m in members}
    for item in args.member or []:
        name, _, p = item.partition("=")
        if name not in members:
            raise SystemExit(f"{args.name} members are fixed to {members}; got {name!r}")
        paths[name] = Path(p)
    dfs = {m: read_val_predictions(paths[m]) for m in members}
    ids = sorted(dfs[members[0]]["study_id"].unique().tolist())
    seed_sets = {m: sorted(int(s) for s in d["seed"].unique()) for m, d in dfs.items()}
    if len({tuple(v) for v in seed_sets.values()}) != 1:
        raise SystemExit(f"members have different seeds: {seed_sets}")
    for m, d in dfs.items():
        if set(d["study_id"]) != set(ids):
            raise SystemExit(f"{m}: different study set")
    subj = dfs[members[0]].drop_duplicates("study_id").set_index("study_id").loc[ids, "subject_id"].tolist()
    mats = {m: per_seed(d, ids) for m, d in dfs.items()}
    ens = {s: logit_mean([mats[m][s] for m in members]) for s in seed_sets[members[0]]}
    out = Path(args.out) if args.out else Path(args.runs_dir) / f"{args.name}_val_seeds{len(ens)}.csv"
    sha = write_seed_file(out, ids, subj, ens, args.name)
    side = {"created_utc": rr.utc_stamp(), "ensemble": args.name, "members": members,
            "member_files": {m: {"path": rr.repo_rel(paths[m]), "sha256": rr.sha256_file(paths[m])} for m in members},
            "rule": "per seed s: sigmoid(mean_m logit(clip(p_m,s, 1e-6, 1-1e-6))); equal weights, nothing fitted",
            "seeds": seed_sets[members[0]], "out": {"path": rr.repo_rel(out), "sha256": sha}, "test_split_read": False}
    out.with_suffix(".json").write_text(json.dumps(side, indent=1))
    print(f"[ensemble] {args.name} = {members}: {out}")
    return 0


# ====================================================================== select
def auroc9_fn(Y: np.ndarray, P: np.ndarray):
    from xraybench import metrics as M

    prim = [LABELS.index(n) for n in PRIMARY_LABELS]
    return M.classification_metric_fn(Y[:, prim], P[:, prim], label_names=PRIMARY_LABELS,
                                      primary_labels=PRIMARY_LABELS, with_calibration_metrics=False)


def model_fn(Y, seeds: Mapping[int, np.ndarray], rows: np.ndarray):
    from xraybench import stats as S

    fns = [auroc9_fn(Y[rows], P[rows]) for _, P in sorted(seeds.items())]
    base = S.seed_average_fn(fns)
    return lambda W=None: {"macro_auroc_9": base(W)["macro_auroc_9"]}


def decide(primary: Mapping[str, Mapping[str, Mapping[str, float]]], full_val: Mapping[str, Mapping[str, Mapping[str, float]]],
           carveout: Optional[Mapping[str, Mapping[str, Mapping[str, float]]]] = None) -> Dict[str, object]:
    """Design section 4. ``primary[arm]`` = {'point': x, 'vs_C2': {...}, 'vs_G1-cls': {...}, ...} where each
    'vs_*' holds the delta summary (point, ci_low, ci_high) of arm - comparator."""
    rank = {"EXCEEDS": 2, "MATCHES": 1, "BELOW": 0}
    per = {}
    for arm in SHORTLIST:
        if arm not in primary:
            continue
        r = primary[arm]
        lo = r["vs_C2"]["ci_low"]
        status = "EXCEEDS" if lo > 0 else ("MATCHES" if lo > -NI_MARGIN else "BELOW")
        flags = []
        if arm in full_val and np.sign(full_val[arm]["vs_C2"]["point"]) != np.sign(r["vs_C2"]["point"]):
            flags.append("full-val delta vs C2 has the other sign")
        if carveout and arm in carveout and arm in USES_RADDINO:
            if carveout[arm]["vs_C2"]["point"] - r["vs_C2"]["point"] > OPTIMISM_MARGIN:
                flags.append("optimism: carve-out delta vs C2 exceeds official-validate by > 0.02")
        per[arm] = {"eligible": bool(r["vs_G1-cls"]["ci_low"] > 0), "status_vs_C2": status, "point": r["point"],
                    "flags": flags}
    eligible = [a for a in SHORTLIST if a in per and per[a]["eligible"]]
    missing = [a for a in SHORTLIST if a not in primary]
    if not eligible:
        return {"k_star": None, "decision": "NO-GO: keep G1-cls", "arms": per, "missing_arms": missing,
                "final": not missing}
    best_status = max(rank[per[a]["status_vs_C2"]] for a in eligible)
    top = [a for a in eligible if rank[per[a]["status_vs_C2"]] == best_status]
    best = max(per[a]["point"] for a in top)
    near = [a for a in top if best - per[a]["point"] <= TIE_MARGIN]
    k_star = min(near, key=lambda a: (N_MODELS_AT_INFERENCE[a], SHORTLIST.index(a)))
    return {"k_star": k_star, "status_vs_C2": per[k_star]["status_vs_C2"], "decision": f"K* = {k_star}",
            "arms": per, "missing_arms": missing, "final": not missing,
            "rule": f"eligible: CI_low(K - G1-cls) > 0; EXCEEDS: CI_low(K - C2) > 0; MATCHES: > -{NI_MARGIN}; "
                    f"best status, then highest point, ties within {TIE_MARGIN} -> fewer models; CI {CI_LEVEL:.4f}"}


def cmd_select(args) -> int:
    from xraybench import evaluate as E
    from xraybench import stats as S

    frame, info = E.load_manifest(args.manifest, expected_sha256=args.manifest_sha256 or LOCKED_MANIFEST_SHA256)
    pop, _ = E.select_population(frame, "val")
    Y = E.reference_labels(pop, "u_zero")
    ids = pop["study_id"].astype(str).tolist()
    subj = pop["subject_id"].astype(str).to_numpy()
    official = (pop["split_source"].astype(str) == "official").to_numpy()
    paths = {m: DEFAULT_PRED[m] for m in COMPARATORS}
    arms = {}
    for item in args.arm or []:
        name, _, p = item.partition("=")
        if name not in SHORTLIST and name != "K-FUSE":
            raise SystemExit(f"unknown arm {name!r}")
        arms[name] = Path(p) if p else DEFAULT_PRED[name]
    if not arms:
        arms = {a: DEFAULT_PRED[a] for a in SHORTLIST if DEFAULT_PRED[a].exists()}
    for item in args.comparator or []:
        name, _, p = item.partition("=")
        if name not in COMPARATORS:
            raise SystemExit(f"unknown comparator {name!r}")
        paths[name] = Path(p)
    models = {**paths, **arms}
    seeds = {m: per_seed(read_val_predictions(p), ids) for m, p in models.items()}
    pops = {"official_validate": np.flatnonzero(official), "full_val": np.arange(len(ids)),
            "train_carveout": np.flatnonzero(~official)}
    results: Dict[str, Dict[str, object]] = {}
    for pname, rows in pops.items():
        if len(rows) == 0:
            continue
        boot = S.PatientBootstrap(subj[rows], n_boot=args.n_boot, seed=args.boot_seed)
        fns = {m: model_fn(Y, seeds[m], rows) for m in models}
        res = {"n_studies": int(len(rows)), "n_patients": int(len(np.unique(subj[rows]))), "models": {}, "arms": {}}
        for m in models:
            res["models"][m] = S.bootstrap(fns[m], boot, level=CI_LEVEL)["macro_auroc_9"]
        for a in arms:
            entry = {"point": res["models"][a]["point"]}
            for c in COMPARATORS:
                d = S.paired_bootstrap(fns[c], fns[a], boot, level=CI_LEVEL)["macro_auroc_9"]["delta"]
                entry[f"vs_{c}"] = {k: d[k] for k in ("point", "ci_low", "ci_high", "p_value", "n_dropped")}
            res["arms"][a] = entry
        results[pname] = res
    dec = decide(results["official_validate"]["arms"], results["full_val"]["arms"],
                 results.get("train_carveout", {}).get("arms"))
    out = Path(args.out) if args.out else Path(args.runs_dir) / "classifier_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {"created_utc": rr.utc_stamp(), "experiment": "experiment2b", "analysis": "classifier arm selection",
               "status": "VAL ONLY, PRE-REGISTERED (STEP2_DESIGN.md section C)", "design": DESIGN_DOC, "endpoint": "macro_auroc_9 (uncalibrated, U-Zero)",
               "primary_population": "official_validate", "ci_level": CI_LEVEL, "n_boot": args.n_boot,
               "boot_seed": args.boot_seed, "manifest": info,
               "files": {m: {"path": rr.repo_rel(p), "sha256": rr.sha256_file(p)} for m, p in models.items()},
               "results": results, "decision": dec, "code": rr.git_info([Path(__file__)]), "test_split_read": False}
    out.write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({"decision": dec, "official_validate": {m: round(v["point"], 4) for m, v in
                                                            results["official_validate"]["models"].items()}}, indent=1, default=float))
    return 0


# ====================================================================== CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True, choices=sorted(HEAD_ARMS))
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--device", default="cpu")
    t.add_argument("--allow-gpu", action="store_true")
    t.add_argument("--threads", type=int, default=16)
    t.add_argument("--hidden", type=int, default=HIDDEN, help="4096 (fixed); smaller only for --smoke tests")
    t.add_argument("--smoke", action="store_true")
    t.add_argument("--epochs", type=int, default=None, help="--smoke only")
    t.add_argument("--max-steps", type=int, default=None, help="per epoch; --smoke only")
    t.add_argument("--c2comp-sha256", default=None)
    t.add_argument("--proj-init", type=Path, default=vb.MINIGPT4_PROJ_PATH)
    t.add_argument("--no-verify-weights", action="store_true")
    t.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    t.add_argument("--manifest-sha256", default=None)
    t.add_argument("--generator-csv", type=Path, default=GENERATOR_CSV)
    t.add_argument("--checksums", type=Path, default=CHECKSUMS)
    t.add_argument("--cache-root", type=Path, default=None)
    t.add_argument("--cache-root-2b", type=Path, default=None)
    t.add_argument("--transform", default=vb.DEFAULT_TRANSFORM, choices=vb.TRANSFORMS)
    t.add_argument("--runs-dir", type=Path, default=OUT_DIR)
    q = sub.add_parser("pool")
    q.add_argument("--arm", required=True, choices=sorted(HEAD_ARMS))
    q.add_argument("--run-dir", type=Path, action="append")
    q.add_argument("--allow-smoke", action="store_true")
    q.add_argument("--runs-dir", type=Path, default=OUT_DIR)
    q.add_argument("--out", type=Path, default=None)
    e = sub.add_parser("ensemble")
    e.add_argument("--name", required=True, choices=sorted(ENSEMBLES))
    e.add_argument("--member", action="append", help="NAME=path (override a member's default val file)")
    e.add_argument("--runs-dir", type=Path, default=OUT_DIR)
    e.add_argument("--out", type=Path, default=None)
    s = sub.add_parser("select")
    s.add_argument("--arm", action="append", help="NAME[=path]; default: every shortlisted arm file that exists")
    s.add_argument("--comparator", action="append", help="NAME=path (C2, C1, G1-cls)")
    s.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    s.add_argument("--manifest-sha256", default=None)
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--boot-seed", type=int, default=20261015)
    s.add_argument("--runs-dir", type=Path, default=OUT_DIR)
    s.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    if args.cmd == "train" and not args.smoke and (args.hidden != HIDDEN or args.max_steps is not None):
        p.error("--hidden / --max-steps are for --smoke only")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    return {"train": cmd_train, "pool": cmd_pool, "ensemble": cmd_ensemble, "select": cmd_select}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
