"""Pooled-Q-Former classifiers on cached features: C3, C4, C4-lab, C5 (DESIGN.md section 2).

Model (shared with the G-variants' classifier branch, ARCHITECTURE.md section 1.4)::

    Q-Former out (32 x 768) -> llama_proj Linear(768 -> 4096) -> mean over 32 tokens
        -> LayerNorm(4096) -> Dropout(0.1) -> Linear(4096 -> 14)        (14 logits, LABELS order)

| Variant | Input cache | Trainable (TRAINABLE_MATRIX) | Train data | Max epochs |
|---|---|---|---|---|
| C3 | Q-Former out | head (proj frozen at the MiniGPT-4 init) | generator train | 20 |
| C4 | Q-Former out | proj + head | generator train | 20 |
| C4-lab | Q-Former out | proj + head | full locked train (+5 fold models: train minus fold-k patients) | 20 |
| C5 | ln_vision ViT tokens | Q-Former + queries + proj + head | generator train | 10 |

Recipe (fixed): mean BCE without pos_weight, AdamW lr 1e-4 / wd 1e-4, 5% linear warm-up then
cosine over all steps of the maximum epoch budget (the CNN schedule), early stopping with
patience 3 on **full-val** macro-AUROC-9; the best epoch is kept.

Pooled fast path (C3, C4, C4-lab): ``mean_t(W q_t + b) = W mean_t(q_t) + b`` exactly, because
``llama_proj`` is affine. Those variants therefore train on the per-study mean of the 32
Q-Former tokens (768-d), which is mathematically the same model at 1/32 of the cost
(``test_exp2_cached_classifiers`` checks the equivalence numerically).

Cross-fitting for injected labels (A14; gate G-LAB):
- fold *k* model: locked train minus **all studies of fold-k patients** -> predicts the fold-k
  studies of the generator set (out-of-fold);
- full model: all of locked train -> predicts val (and test in Phase 7 only);
- every model's labels are binarised at **its own** val thresholds: per-label temperature
  scaling fit on full val (P1), then F1-max thresholds on the calibrated val scores
  (``xraybench.evaluate.fit_params``; ties -> lowest). No 0.5 default and no top-k fallback.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import LABELS
from .run_records import lr_lambda_factory, macro_auroc, sha256_file

QFORMER_DIM = 768
LLM_HIDDEN = 4096
N_LABELS = len(LABELS)
PRED_COLUMNS = tuple(f"pred_{n.lower().replace(' ', '_')}" for n in LABELS)
CROSSFIT_K = 5


@dataclass(frozen=True)
class CachedVariant:
    name: str
    feature: str                      # "qformer" (32x768) or "vit" (257x1408)
    trainable: tuple                  # subset of ("qformer", "proj", "head")
    max_epochs: int
    train_set: str                    # "generator" or "full"
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_frac: float = 0.05
    patience: int = 3


VARIANTS: Dict[str, CachedVariant] = {
    "C3": CachedVariant("C3", "qformer", ("head",), 20, "generator"),
    "C4": CachedVariant("C4", "qformer", ("proj", "head"), 20, "generator"),
    "C4-lab": CachedVariant("C4-lab", "qformer", ("proj", "head"), 20, "full"),
    "C5": CachedVariant("C5", "vit", ("qformer", "proj", "head"), 10, "generator"),
}
# DESIGN.md section 2 variant table, "Trainable modules" column (tests assert against this).
TRAINABLE_MATRIX = {name: frozenset(v.trainable) for name, v in VARIANTS.items()}


class ClassifierHead(nn.Sequential):
    def __init__(self, hidden: int = LLM_HIDDEN, n_labels: int = N_LABELS, dropout: float = 0.1):
        super().__init__(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, n_labels))


class PooledQFormerClassifier(nn.Module):
    """[optional Q-Former] -> llama_proj -> mean over tokens -> head."""

    def __init__(self, *, qformer: Optional[nn.Module] = None, qformer_dim: int = QFORMER_DIM,
                 hidden: int = LLM_HIDDEN, n_labels: int = N_LABELS, dropout: float = 0.1):
        super().__init__()
        self.qformer = qformer
        self.llama_proj = nn.Linear(qformer_dim, hidden)
        self.classifier = ClassifierHead(hidden, n_labels, dropout)

    def groups(self) -> Dict[str, List[nn.Parameter]]:
        g = {"proj": list(self.llama_proj.parameters()), "head": list(self.classifier.parameters())}
        if self.qformer is not None:
            g["qformer"] = list(self.qformer.parameters())
        return g

    def configure_trainable(self, trainable: Sequence[str]) -> None:
        for name, params in self.groups().items():
            for p in params:
                p.requires_grad_(name in trainable)
        unknown = set(trainable) - set(self.groups())
        if unknown:
            raise ValueError(f"variant needs modules this model lacks: {sorted(unknown)}")

    def train(self, mode: bool = True):
        super().train(mode)
        # A frozen module stays in eval mode (upstream ``disabled_train``): no dropout noise
        # from frozen parts. Only the head's own dropout is active when the head trains.
        for name, mod in (("qformer", self.qformer), ("proj", self.llama_proj), ("head", self.classifier)):
            if mod is not None and not any(p.requires_grad for p in mod.parameters()):
                mod.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (B, 32, 768) Q-Former tokens, or (B, 257, 1408) ViT tokens when a Q-Former is attached."""
        q = self.qformer(x) if self.qformer is not None else x
        tokens = self.llama_proj(q.to(self.llama_proj.weight.dtype))
        return self.classifier(tokens.mean(dim=1))

    def forward_pooled(self, q_mean: torch.Tensor) -> torch.Tensor:
        """``q_mean``: (B, 768) mean of the 32 Q-Former tokens (exact for an affine projection)."""
        if self.qformer is not None:
            raise RuntimeError("the pooled fast path is invalid when the Q-Former is trainable")
        return self.classifier(self.llama_proj(q_mean.to(self.llama_proj.weight.dtype)))


def build_model(variant: str, *, proj_init: Optional[Mapping[str, torch.Tensor]] = None,
                qformer: Optional[nn.Module] = None) -> PooledQFormerClassifier:
    v = VARIANTS[variant]
    if v.feature == "vit" and qformer is None:
        raise ValueError(f"{variant} needs a Q-Former module (BLIP-2 init)")
    model = PooledQFormerClassifier(qformer=qformer if v.feature == "vit" else None)
    if proj_init is not None:
        with torch.no_grad():
            model.llama_proj.weight.copy_(proj_init["weight"])
            model.llama_proj.bias.copy_(proj_init["bias"])
    model.configure_trainable(v.trainable)
    return model


def trainable_groups(model: PooledQFormerClassifier) -> frozenset:
    return frozenset(name for name, ps in model.groups().items() if any(p.requires_grad for p in ps))


# ------------------------------------------------------------------ features
class FeatureSource:
    """Rows of a feature array, served in batches as float32 tensors.

    ``pooled=True``: ``data`` is an (N, 768) float32 array of token means (fast path).
    ``pooled=False``: ``data`` is an (N_cache, T, D) fp16 memmap and ``rows`` selects rows."""

    def __init__(self, data: np.ndarray, rows: Optional[np.ndarray] = None, *, pooled: bool):
        self.data, self.pooled = data, pooled
        self.rows = np.arange(len(data)) if rows is None else np.asarray(rows, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.rows)

    def batch(self, idx: np.ndarray) -> torch.Tensor:
        r = self.rows[np.asarray(idx)]
        order = np.argsort(r)                      # memmap reads in ascending order
        x = np.asarray(self.data[r[order]], dtype=np.float32)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return torch.from_numpy(x[inv])


def pooled_qformer_means(array: np.ndarray, rows: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Per-study mean of the 32 Q-Former tokens, float32, in ``rows`` order."""
    rows = np.asarray(rows, dtype=np.int64)
    out = np.empty((len(rows), array.shape[-1]), dtype=np.float32)
    order = np.argsort(rows)
    for s in range(0, len(rows), chunk):
        sel = order[s:s + chunk]
        out[sel] = np.asarray(array[rows[sel]], dtype=np.float32).mean(axis=1)
    return out


# ------------------------------------------------------------------ training
@dataclass
class TrainConfig:
    seed: int
    max_epochs: int
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_frac: float = 0.05
    patience: int = 3
    batch_size: int = 64
    eval_batch_size: int = 512
    device: str = "cpu"
    precision: str = "fp32"          # fp32 | bf16 (autocast; C5 on GPU)
    max_steps_per_epoch: Optional[int] = None   # debug only

    def amp_dtype(self):
        return {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[self.precision]


def _forward(model, x, pooled: bool):
    return model.forward_pooled(x) if pooled else model(x)


@torch.no_grad()
def predict_probs(model: PooledQFormerClassifier, feats: FeatureSource, cfg: TrainConfig) -> np.ndarray:
    model.eval()
    device = torch.device(cfg.device)
    out = []
    amp = cfg.amp_dtype()
    for s in range(0, len(feats), cfg.eval_batch_size):
        x = feats.batch(np.arange(s, min(len(feats), s + cfg.eval_batch_size))).to(device)
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            logits = _forward(model, x, feats.pooled)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train_classifier(model: PooledQFormerClassifier, train: FeatureSource, train_y: np.ndarray,
                     val: FeatureSource, val_y: np.ndarray, cfg: TrainConfig,
                     log: Callable[[str], None] = print) -> Dict[str, object]:
    """Full-val early stopping on macro-AUROC-9; returns history, best epoch and best state."""
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed % 2**32)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train) / cfg.batch_size)
    if cfg.max_steps_per_epoch is not None:
        steps_per_epoch = min(steps_per_epoch, cfg.max_steps_per_epoch)
    total = steps_per_epoch * cfg.max_epochs
    warmup = int(cfg.warmup_frac * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total, warmup))
    crit = nn.BCEWithLogitsLoss()
    ty = torch.from_numpy(np.asarray(train_y, dtype=np.float32))
    amp = cfg.amp_dtype()
    gen = torch.Generator().manual_seed(int(cfg.seed))
    history, best, best_epoch, bad, best_state, best_probs = [], -math.inf, None, 0, None, None
    for epoch in range(cfg.max_epochs):
        model.train()
        order = torch.randperm(len(train), generator=gen).numpy()
        t0, loss_sum, seen = time.time(), 0.0, 0
        for step in range(steps_per_epoch):
            idx = order[step * cfg.batch_size:(step + 1) * cfg.batch_size]
            if len(idx) == 0:
                break
            x = train.batch(idx).to(device)
            y = ty[idx].to(device)
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                logits = _forward(model, x, train.pooled)
            loss = crit(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss) * len(idx)
            seen += len(idx)
        train_s = time.time() - t0
        probs = predict_probs(model, val, cfg)
        m = macro_auroc(val_y, probs)
        entry = {"epoch": epoch, "train_loss": loss_sum / max(1, seen), "train_studies": seen,
                 "train_seconds": train_s, "lr_end": sched.get_last_lr()[0],
                 "val_macro_auroc_9": m["macro_auroc_9"], "val_macro_auroc_14": m["macro_auroc_14"],
                 "val_per_label_auroc": m["per_label_auroc"]}
        history.append(entry)
        log(f"  [epoch {epoch}] train_loss {entry['train_loss']:.4f} val macro-AUROC-9 {m['macro_auroc_9']:.4f}")
        if m["macro_auroc_9"] > best:
            best, best_epoch, bad = m["macro_auroc_9"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_probs = probs
        else:
            bad += 1
            if bad >= cfg.patience:
                log(f"  [early stop] no full-val improvement for {cfg.patience} epochs")
                break
    if best_state is None:  # every epoch NaN (a primary label without val positives): keep the last
        best_epoch, best = len(history) - 1, float("nan")
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_probs = probs
    model.load_state_dict(best_state)
    return {"history": history, "best_epoch": best_epoch, "best_val_macro_auroc_9": best,
            "best_state": best_state, "val_probs": best_probs, "steps_per_epoch": steps_per_epoch,
            "total_schedule_steps": total, "warmup_steps": warmup}


# ------------------------------------------------------------------ cross-fitting
class CrossFitError(RuntimeError):
    pass


def crossfit_partitions(locked_train: pd.DataFrame, generator: pd.DataFrame, k: int = CROSSFIT_K
                        ) -> Dict[int, Dict[str, List[str]]]:
    """Fold-k training/prediction study sets (A14), with disjointness checks.

    ``locked_train``: study_id, subject_id of locked train. ``generator``: study_id, subject_id,
    cv_fold of ``generator_train_40pct.csv``. Training for fold k = locked train minus every
    study of a fold-k patient; prediction = generator studies of fold k."""
    lt = locked_train[["study_id", "subject_id"]].astype(str)
    gen = generator[["study_id", "subject_id", "cv_fold"]].copy()
    gen["study_id"], gen["subject_id"] = gen["study_id"].astype(str), gen["subject_id"].astype(str)
    gen["cv_fold"] = gen["cv_fold"].astype(int)
    if not gen["study_id"].isin(lt["study_id"]).all():
        raise CrossFitError("generator studies must all be in locked train")
    if sorted(gen["cv_fold"].unique()) != list(range(1, k + 1)):
        raise CrossFitError(f"cv_fold must take the values 1..{k}")
    folds_per_patient = gen.groupby("subject_id")["cv_fold"].nunique()
    if (folds_per_patient > 1).any():
        raise CrossFitError("a patient appears in more than one fold")
    out = {}
    for fold in range(1, k + 1):
        fold_patients = set(gen.loc[gen["cv_fold"] == fold, "subject_id"])
        train_ids = lt.loc[~lt["subject_id"].isin(fold_patients), "study_id"].tolist()
        predict_ids = gen.loc[gen["cv_fold"] == fold, "study_id"].tolist()
        train_patients = set(lt.loc[lt["study_id"].isin(train_ids), "subject_id"])
        if train_patients & fold_patients:
            raise CrossFitError(f"fold {fold}: training and prediction patients overlap")
        if set(train_ids) & set(predict_ids):
            raise CrossFitError(f"fold {fold}: training and prediction studies overlap")
        out[fold] = {"train_study_ids": train_ids, "predict_study_ids": predict_ids,
                     "n_excluded_patients": len(fold_patients)}
    covered = sorted(s for f in out.values() for s in f["predict_study_ids"])
    if covered != sorted(gen["study_id"]):
        raise CrossFitError("folds do not partition the generator set")
    return out


def binarize_with_params(P: np.ndarray, params: Mapping[str, object], seed: int) -> np.ndarray:
    """Apply the val-fit calibration map, then the F1-max thresholds chosen on calibrated val."""
    from .metrics import CalibrationMap

    entry = params["seeds"][str(seed)]
    cmap = CalibrationMap.from_dict(entry["calibration"])
    thr_block = entry["thresholds_calibrated"] if entry.get("thresholds_calibrated") else entry["thresholds_uncalibrated"]
    P_cal = cmap.apply(P)
    thr = np.array([thr_block["f1"][n]["threshold"] for n in LABELS], dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return (P_cal >= thr[None, :]).astype(np.int8)   # NaN threshold (no val positives) -> never positive


def fit_label_params(val_y: np.ndarray, val_probs: np.ndarray, seed: int, calibration: str = "temperature"):
    from .evaluate import fit_params

    return fit_params(np.asarray(val_y), {int(seed): np.asarray(val_probs, dtype=np.float64)}, calibration)


def label_frame(study_ids: Sequence[str], binary: np.ndarray, **extra_cols) -> pd.DataFrame:
    df = pd.DataFrame({"study_id": [str(s) for s in study_ids], **extra_cols})
    for j, c in enumerate(PRED_COLUMNS):
        df[c] = np.asarray(binary)[:, j].astype(np.int8)
    df["n_positive"] = np.asarray(binary).sum(axis=1).astype(int)
    return df


def assemble_crossfit_labels(fold_labels: Mapping[int, pd.DataFrame], generator: pd.DataFrame) -> pd.DataFrame:
    """Concatenate out-of-fold label frames; each generator study exactly once, from the model
    that did not train on its patient (``source_fold_model == cv_fold``)."""
    parts = []
    for fold, df in sorted(fold_labels.items()):
        d = df.copy()
        d["source_fold_model"] = int(fold)
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    gen = generator[["study_id", "subject_id", "cv_fold"]].astype({"study_id": str, "subject_id": str})
    out = gen.merge(out, on="study_id", how="left", validate="one_to_one")
    if out["source_fold_model"].isna().any():
        raise CrossFitError(f"{int(out['source_fold_model'].isna().sum())} generator studies lack an OOF label")
    out["source_fold_model"] = out["source_fold_model"].astype(int)
    if (out["source_fold_model"] != out["cv_fold"].astype(int)).any():
        raise CrossFitError("a study was labelled by a model that trained on its fold")
    return out[["study_id", "subject_id", "cv_fold", "source_fold_model", *PRED_COLUMNS, "n_positive"]]


def write_label_manifest(directory: Path, *, seed: int, files: Mapping[str, Path], sources: Mapping[str, object],
                         checks: Mapping[str, object]) -> Path:
    """G-LAB record: hashes of every label/params file and the source models (no row data)."""
    directory = Path(directory)
    rec = {"gate": "G-LAB", "seed": int(seed), "label_order": list(LABELS), "pred_columns": list(PRED_COLUMNS),
           "binarisation": "temperature scaling fit on full val (P1), then per-label F1-max threshold on "
                           "calibrated val scores (ties -> lowest); NaN threshold -> never positive",
           "files": {name: {"path": p.name, "sha256": sha256_file(p)} for name, p in files.items()},
           "sources": sources, "checks": checks}
    path = directory / "label_manifest.json"
    path.write_text(json.dumps(rec, indent=2, default=str))
    return path


def verify_label_manifest(directory: Path, required: Sequence[str] = ("crossfit_train", "val")) -> Dict[str, object]:
    """Recompute every listed hash (gate G-LAB); raises on any mismatch or missing file."""
    directory = Path(directory)
    rec = json.loads((directory / "label_manifest.json").read_text())
    for name in required:
        if name not in rec["files"]:
            raise CrossFitError(f"label manifest lacks {name!r}")
    for name, f in rec["files"].items():
        p = directory / f["path"]
        if not p.exists() or sha256_file(p) != f["sha256"]:
            raise CrossFitError(f"label file {f['path']} is missing or its sha256 changed")
    return rec


def state_dict_trainable(model: PooledQFormerClassifier) -> Dict[str, torch.Tensor]:
    keep = trainable_groups(model)
    prefixes = {"proj": "llama_proj.", "head": "classifier.", "qformer": "qformer."}
    return {k: v for k, v in model.state_dict().items() if any(k.startswith(prefixes[g]) for g in keep)}

