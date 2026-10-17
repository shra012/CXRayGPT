"""xraybench: shared evaluation harness for Experiments 2+ (MIMIC-CXR, locked cohort).

Implements ``experiments/experiment1/EVALUATION_PROTOCOL.md`` (FROZEN 2026-10-16).
This package file holds only constants; it deliberately imports no submodule (in
particular not ``xraybench.data``, which needs the image stack), so
``import xraybench.metrics`` / ``xraybench.stats`` stay numpy/scipy-only and CPU-only.

Modules
-------
- ``xraybench.metrics``         classification metrics (vectorised, bootstrap-weight aware),
                                threshold rules, calibration maps.
- ``xraybench.stats``           patient-level cluster bootstrap, paired bootstrap, Holm,
                                seed aggregation, design effect, MDD helper.
- ``xraybench.report_metrics``  CheXbert F1 from precomputed label arrays; CheXbert labeler
                                wrapper (GPU, lazy import); RadGraph / GREEN interfaces.
- ``xraybench.evaluate``        prediction-file I/O, test-access guard, runs.jsonl record,
                                CLI (``scripts/evaluate_predictions.py``).

Prediction file format: see ``xraybench.evaluate`` module docstring.
"""
from __future__ import annotations

from pathlib import Path

__version__ = "0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[1]

# 14 outputs in CXRayGPT1/cohort.py::MIMIC_CXR_LABELS order (alphabetical; No Finding = 8).
LABELS = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
)


def label_key(name: str) -> str:
    """'Pleural Effusion' -> 'pleural_effusion' (manifest ``label_<key>`` / ``raw_label_<key>``)."""
    return name.lower().replace(" ", "_")


LABEL_KEYS = tuple(label_key(n) for n in LABELS)
PROB_COLUMNS = tuple(f"prob_{k}" for k in LABEL_KEYS)
LABEL_COLUMNS = tuple(f"label_{k}" for k in LABEL_KEYS)
RAW_LABEL_COLUMNS = tuple(f"raw_label_{k}" for k in LABEL_KEYS)
CHEXBERT_COLUMNS = tuple(f"chexbert_{k}" for k in LABEL_KEYS)

# Protocol 5.1: primary endpoint = macro-AUROC over these 9 labels (fixed, not re-derived).
PRIMARY_LABELS = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pneumonia",
    "Support Devices",
)
DESCRIPTIVE_LABELS = tuple(n for n in LABELS if n not in PRIMARY_LABELS)
PRIMARY_IDX = tuple(LABELS.index(n) for n in PRIMARY_LABELS)

# Protocol 5.2: CheXbert F1-5 labels.
CHEXBERT5_LABELS = ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion")
CHEXBERT5_IDX = tuple(LABELS.index(n) for n in CHEXBERT5_LABELS)

# Protocol 6.
BOOTSTRAP_SEED = 20261015
N_BOOTSTRAP = 2000
CI_LEVEL = 0.95
DROP_FLAG_FRACTION = 0.01          # > 1% dropped replicates is flagged
TRAINING_SEEDS = (20261015, 20261016, 20261017)
ECE_BINS = 15                      # equal-width over [0, 1]
ALPHA = 0.05
POWER = 0.80

# Protocol 1 (frozen artefacts).
EXPERIMENT1_DIR = REPO_ROOT / "experiments" / "experiment1"
LOCKED_MANIFEST = EXPERIMENT1_DIR / "locked_cohort" / "manifest.csv"
LOCKED_MANIFEST_SHA256 = "ed6a787cd3bd20c48b2b2a42800ed6b19ebfc4aa6cdd99ea244b8def9d95e733"
PROTOCOL_PATH = EXPERIMENT1_DIR / "EVALUATION_PROTOCOL.md"
PROTOCOL_SHA256 = "e5ee350c99c282a70831ad205fda80bbb033254ba46ae20d83423e5adca3742f"
CHEXBERT_WEIGHTS_SHA256 = "6550703c92d640e1e04d8105a7a185d76ece0f25fcbf033d292785bf22c0fde1"
TEST_ACCESS_LOG = REPO_ROOT / "experiments" / "test_access_log.csv"
RESULTS_DIR = REPO_ROOT / "results"

SPLITS = ("train", "val", "test")
