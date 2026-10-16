"""Generator datasets: frozen study lists + cached Q-Former features + labels + target text.

Report text (``report_target``, the training target of DESIGN.md section 1) is read from the
locked manifest **only** here, only for the studies requested, and is held in memory; it is
never printed, logged or written anywhere except the model's loss. Generated text is written
only by ``scripts/generate_reports.py`` to git-ignored local files.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from . import LABEL_COLUMNS
from .generator import GenBatch
from .generator_prompts import PromptBuilder
from .visual_features import FeatureCache

TARGET_COLUMN = "report_target"


def load_report_targets(manifest_path, study_ids: Sequence[str], *, column: str = TARGET_COLUMN,
                        expected_sha256: Optional[str] = None) -> Dict[str, str]:
    """{study_id: text} for the requested studies (manifest sha256 verified first)."""
    from .data import verify_manifest

    verify_manifest(manifest_path, expected_sha256)
    df = pd.read_csv(manifest_path, usecols=["study_id", column], dtype={"study_id": "string", column: "string"})
    df = df[df["study_id"].isin(pd.Index([str(s) for s in study_ids]))]
    if df["study_id"].duplicated().any():
        raise ValueError("duplicate study_id in manifest")
    out = dict(zip(df["study_id"].astype(str), df[column].fillna("").astype(str)))
    missing = [s for s in study_ids if str(s) not in out]
    if missing:
        raise ValueError(f"{len(missing)} studies have no {column}")
    empty = sum(1 for s in study_ids if not out[str(s)].strip())
    if empty:
        raise ValueError(f"{empty} studies have an empty {column}")
    return out


@dataclass
class GeneratorStudySet:
    """Ordered studies with everything a training/generation batch needs."""

    study_ids: List[str]
    subject_ids: List[str]
    labels14: np.ndarray                      # (N, 14) float32 U-Zero (for BCE)
    prompts: PromptBuilder
    features: Optional[FeatureCache]          # None for G3 (no image tokens)
    targets: Optional[Dict[str, str]] = None  # None at inference

    def __post_init__(self):
        self._rows = self.features.rows_for(self.study_ids) if self.features is not None else None

    def __len__(self) -> int:
        return len(self.study_ids)

    def batch(self, idx: Sequence[int]) -> GenBatch:
        idx = np.asarray(idx, dtype=np.int64)
        sids = [self.study_ids[i] for i in idx]
        q = None
        if self.features is not None:
            rows = self._rows[idx]
            order = np.argsort(rows)
            arr = np.asarray(self.features.array("qformer")[rows[order]], dtype=np.float32)
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            q = torch.from_numpy(arr[inv])
        return GenBatch(study_ids=sids, prompts=[self.prompts.build(s) for s in sids], qformer=q,
                        labels14=torch.from_numpy(self.labels14[idx]),
                        targets=[self.targets[s] for s in sids] if self.targets is not None else None)


def labels_for(frame: pd.DataFrame, study_ids: Sequence[str]) -> np.ndarray:
    return frame.set_index("study_id").loc[list(study_ids), list(LABEL_COLUMNS)].to_numpy(dtype=np.float32)


def subjects_for(frame: pd.DataFrame, study_ids: Sequence[str]) -> List[str]:
    return frame.set_index("study_id").loc[list(study_ids), "subject_id"].astype(str).tolist()


def epoch_order(n: int, seed: int) -> np.ndarray:
    """The single-epoch sample order (torch.randperm with a seeded generator)."""
    g = torch.Generator().manual_seed(int(seed))
    return torch.randperm(n, generator=g).numpy()


def read_generator_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["study_id", "subject_id", "cv_fold"],
                       dtype={"study_id": "string", "subject_id": "string"})
