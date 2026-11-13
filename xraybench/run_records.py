"""Shared run-record helpers for the Experiment 2 trainers on cached features and generators.

Mirrors the record of ``scripts/train_image_classifier.py`` (protocol section 8): code commit,
dirty flag and dirty paths, script/module sha256, manifest and protocol sha256, seeds,
hardware, precision, batch sizes, optimiser/schedule, per-epoch or per-step history,
checkpoint sha256. Records contain aggregates and hashes only, never report text.
"""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

from . import PROB_COLUMNS, REPO_ROOT

RUNS_DIR = REPO_ROOT / "experiments" / "experiment2" / "runs"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path, chunk: int = 1 << 22) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def repo_rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def git_info(files: Iterable[Path] = ()) -> Dict[str, object]:
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    status = run("git", "status", "--porcelain", "--untracked-files=no")
    return {
        "commit": run("git", "rev-parse", "HEAD") or None,
        "dirty": bool(status),
        "dirty_paths": [line[3:] for line in status.splitlines()],
        "file_sha256": {repo_rel(f): sha256_file(f) for f in files if Path(f).exists()},
    }


def hardware_info() -> Dict[str, object]:
    import torch

    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    for mod in ("transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = None
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        info.update(gpu=prop.name, gpu_vram_mib=prop.total_memory // 2**20)
    return info


def lr_lambda_factory(total_steps: int, warmup_steps: int):
    """Linear warm-up then cosine decay to 0 (the CNN trainer's schedule)."""

    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return fn


def write_prob_predictions(path: Path, study_ids: Sequence[str], subject_ids: Sequence[str], split: str,
                           probs: np.ndarray, model_id: str, seed: int) -> str:
    """Harness classification prediction file (xraybench.evaluate format); returns its sha256."""
    import pandas as pd

    probs = np.asarray(probs, dtype=np.float64)
    if probs.shape != (len(study_ids), len(PROB_COLUMNS)):
        raise ValueError(f"probs shape {probs.shape} does not match {len(study_ids)} studies x 14")
    frame = pd.DataFrame({"study_id": list(study_ids), "subject_id": list(subject_ids), "split": split,
                          "model_id": model_id, "seed": int(seed)})
    for j, col in enumerate(PROB_COLUMNS):
        frame[col] = probs[:, j]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.6g")
    return sha256_file(path)


def write_record(path: Path, record: Dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, default=str))
    tmp.replace(path)


def append_runs_jsonl(runs_dir: Path, record: Dict[str, object], drop: Sequence[str] = ("history",)) -> None:
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    with open(runs_dir / "runs.jsonl", "a") as fh:
        fh.write(json.dumps({k: v for k, v in record.items() if k not in drop}, default=str) + "\n")


def macro_auroc(y: np.ndarray, p: np.ndarray) -> Dict[str, object]:
    """Full-val selection metric (macro-AUROC-9 over the protocol labels) + per-label AUROC."""
    from . import LABELS, PRIMARY_LABELS
    from . import metrics as M

    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    per = {}
    for j, name in enumerate(LABELS):
        yj = y[:, j]
        per[name] = float(M.auroc(yj, p[:, j])[0]) if 0 < yj.sum() < len(yj) else float("nan")
    prim = [per[n] for n in PRIMARY_LABELS]
    allv = [v for v in per.values() if not math.isnan(v)]
    return {"macro_auroc_9": float(np.mean(prim)) if not any(math.isnan(v) for v in prim) else float("nan"),
            "macro_auroc_14": float(np.mean(allv)) if allv else float("nan"), "per_label_auroc": per}


def peak_vram() -> Optional[Dict[str, float]]:
    import torch

    if not torch.cuda.is_available():
        return None
    return {"allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
