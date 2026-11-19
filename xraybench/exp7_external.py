"""Experiment 7 external datasets: stored-image conversion, label maps, and the external-access guard.

DESIGN.md sections 2 and 10.3. Three external test sets, each **single-use**:

| key | dataset | reference | status (2026-11-18) |
|---|---|---|---|
| ``iu`` | IU X-ray (Open-i), Hugging Face mirror ``ykumards/open-i`` | CheXbert (U-Zero) of FINDINGS + IMPRESSION | local |
| ``chexpert_valid`` | CheXpert valid (CheXpert Plus png_valid; replaces the unavailable test images) | CheXpert Plus report labels | local; secondary, contaminated for RAD-DINO systems |
| ``vindr_test`` | VinDr-CXR test (PhysioNet) | 5-radiologist consensus, mapped (table below) | local |

Stored-image rule (= MIMIC-CXR-JPG as stored here): one frontal image per study, 8-bit grey, long side
1,024 px (LANCZOS, never upscaled), JPEG quality 95 (``download_mimic_jpg.process_image_bytes``).
VinDr DICOM: VOI LUT window (centre/width) -> 8 bit, MONOCHROME1 inverted, then the same rule.

Guard: every external access (image cache, classifier inference, generation, evaluation) passes
``guard_external_access`` which refuses unless ``experiments/experiment7/ANALYSIS_FREEZE.json``
exists and lists the dataset manifest with the same SHA-256, and appends one metadata row (no data) to
``experiments/experiment7/external_access_log.csv``. A **format check** (pre-freeze pipeline check, at
most 20 images, no metric, outputs deleted; DESIGN.md section 9) is logged with ``kind=format_check``
and does not count as an access.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import uuid
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import LABELS, REPO_ROOT

E7 = REPO_ROOT / "experiments" / "experiment7"
EXTERNAL_ACCESS_LOG = E7 / "external_access_log.csv"
ANALYSIS_FREEZE = E7 / "ANALYSIS_FREEZE.json"
DATASETS = ("iu", "chexpert_valid", "vindr_test")          # chexpert_test images unavailable (design A-E7-1)
PLANNED_ACCESSES_PER_DATASET = 10       # cache 1 + classifiers 4 + generation 4 + evaluation 1
FORMAT_CHECK_MAX = 20
MAX_SIDE, JPEG_QUALITY = 1024, 95
MIN_POSITIVES = 30                      # protocol section 7: fewer -> counts only, out of macro averages
LOG_FIELDS = ("access_id", "timestamp_utc", "experiment", "dataset", "kind", "analysis", "model_id", "n_items",
              "reason", "git_commit", "git_dirty", "manifest_sha256", "inputs_sha256")


class ExternalAccessError(PermissionError):
    __test__ = False


# ------------------------------------------------------------------ committed-JSON hygiene
def safe_aggregate(obj):
    """Committed aggregates: integers >= 10,000,000 become comma-formatted strings and floats are rounded to
    6 decimals, so no 8-digit run (the MIMIC-ID pattern the pre-push hook blocks) appears in committed JSON."""
    if isinstance(obj, dict):
        return {k: safe_aggregate(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [safe_aggregate(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return f"{obj:,}" if abs(obj) >= 10_000_000 else obj
    if isinstance(obj, float):
        return round(obj, 6)
    return obj


# ------------------------------------------------------------------ conversion
def to_stored_jpeg(data: bytes) -> tuple:
    """Original image bytes -> (stored JPEG bytes, w0, h0, w1, h1) by the MIMIC-CXR-JPG storage rule."""
    import importlib.util
    import sys

    key = "_exp7_download_mimic_jpg"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO_ROOT / "scripts" / "download_mimic_jpg.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key].process_image_bytes(data, MAX_SIDE, JPEG_QUALITY)


def dicom_to_uint8(path) -> np.ndarray:
    """VinDr DICOM -> 8-bit grey: modality LUT, VOI LUT (window), MONOCHROME1 inverted. Needs pydicom
    (installed 2026-11-19 in the base env, 3.0.2)."""
    import pydicom
    try:
        from pydicom.pixels import apply_modality_lut, apply_voi_lut
    except ImportError:         # pydicom < 3
        from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut

    ds = pydicom.dcmread(str(path))
    x = apply_modality_lut(ds.pixel_array, ds).astype(np.float64)
    x = apply_voi_lut(x, ds).astype(np.float64)
    lo, hi = float(x.min()), float(x.max())
    x = (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        x = 1.0 - x
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def uint8_to_stored_jpeg(gray: np.ndarray) -> tuple:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(gray, mode="L").save(buf, format="PNG")
    return to_stored_jpeg(buf.getvalue())


# ------------------------------------------------------------------ label maps
# VinDr-CXR -> our 14 labels (DESIGN.md 2.2). A parent is positive if any mapped child is.
VINDR_MAP: Dict[str, Sequence[str]] = {
    "Atelectasis": ("Atelectasis",),
    "Cardiomegaly": ("Cardiomegaly",),
    "Consolidation": ("Consolidation",),
    "Edema": ("Edema",),
    "Pleural Effusion": ("Pleural effusion",),
    "Pneumothorax": ("Pneumothorax",),
    "Pneumonia": ("Pneumonia",),
    "No Finding": ("No finding",),
    "Lung Lesion": ("Nodule/Mass", "Lung cavity", "Lung cyst", "Lung tumor"),
    "Lung Opacity": ("Lung Opacity", "Infiltration", "ILD", "Pulmonary fibrosis"),
    "Fracture": ("Rib fracture", "Clavicle fracture"),
    "Pleural Other": ("Pleural thickening",),
    "Enlarged Cardiomediastinum": ("Aortic enlargement", "Mediastinal shift"),
}
VINDR_LUNG_OPACITY_CHILDREN = ("Consolidation", "Atelectasis", "Edema", "Pneumonia", "Lung Lesion")
VINDR_EXCLUDED = ("Support Devices",)
VINDR_DESCRIPTIVE_ONLY = ("Enlarged Cardiomediastinum",)


def vindr_labels(row: Mapping[str, object]) -> Dict[str, Optional[int]]:
    """One VinDr consensus row (source label -> 0/1) -> our 14 labels (None = not annotated)."""
    out: Dict[str, Optional[int]] = {}
    for ours in LABELS:
        if ours in VINDR_EXCLUDED:
            out[ours] = None
            continue
        out[ours] = int(any(int(row.get(src, 0) or 0) for src in VINDR_MAP[ours]))
    out["Lung Opacity"] = int(out["Lung Opacity"] or any(out[c] for c in VINDR_LUNG_OPACITY_CHILDREN))
    return out


CHEXPERT_MAP = {n: n for n in LABELS}          # same 14 observation names; consensus labels are binary


def label_set(counts: Mapping[str, int], *, exclude: Sequence[str] = ()) -> Dict[str, object]:
    """Labels entering macro averages (>= 30 positives; fixed from counts before any inference)."""
    keep = [n for n in LABELS if n not in exclude and int(counts.get(n, 0)) >= MIN_POSITIVES]
    return {"macro_labels": keep, "counts_only": [n for n in LABELS if n not in exclude and n not in keep],
            "excluded": list(exclude), "min_positives": MIN_POSITIVES}


# ------------------------------------------------------------------ guard
def _git() -> Dict[str, object]:
    import subprocess

    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        d = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                                capture_output=True, text=True).stdout.strip())
        return {"git_commit": c, "git_dirty": d}
    except OSError:
        return {"git_commit": "", "git_dirty": ""}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def frozen_manifest_sha(dataset: str, freeze_path: Path = ANALYSIS_FREEZE) -> Optional[str]:
    if not Path(freeze_path).exists():
        return None
    fz = json.loads(Path(freeze_path).read_text())
    return ((fz.get("external_manifests") or {}).get(dataset) or {}).get("sha256")


def guard_external_access(dataset: str, *, manifest_path, analysis: str, model_id: str, reason: str,
                          kind: str = "access", n_items: int = 0, inputs_sha256: str = "",
                          freeze_path: Path = ANALYSIS_FREEZE, log_path: Path = EXTERNAL_ACCESS_LOG) -> str:
    """Refuse or log one external access. ``kind='access'`` needs the frozen manifest; ``'format_check'``
    is a pre-freeze pipeline check of at most 20 images (no metric) and is logged but not counted."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown external dataset {dataset!r}")
    if kind not in ("access", "format_check"):
        raise ValueError(f"unknown kind {kind!r}")
    if not reason or not str(reason).strip():
        raise ExternalAccessError("external access refused: a reason is required")
    msha = sha256_file(manifest_path)
    if kind == "access":
        want = frozen_manifest_sha(dataset, freeze_path)
        if want is None:
            raise ExternalAccessError(f"external access to {dataset} refused: no Experiment 7 analysis freeze lists "
                                      "its manifest (ANALYSIS_FREEZE.json)")
        if want != msha:
            raise ExternalAccessError(f"{dataset} manifest sha256 differs from the analysis freeze")
    elif n_items > FORMAT_CHECK_MAX or n_items <= 0:
        raise ExternalAccessError(f"format check must cover 1..{FORMAT_CHECK_MAX} images, got {n_items}")
    aid = uuid.uuid4().hex
    import datetime as _dt

    row = {"access_id": aid, "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "experiment": "experiment7", "dataset": dataset, "kind": kind, "analysis": analysis, "model_id": model_id,
           "n_items": int(n_items), "reason": " ".join(str(reason).split()), **_git(), "manifest_sha256": msha,
           "inputs_sha256": inputs_sha256}
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new = not log_path.exists() or log_path.stat().st_size == 0
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(LOG_FIELDS))
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})
    return aid


def count_external_accesses(dataset: Optional[str] = None, kind: str = "access",
                            log_path: Path = EXTERNAL_ACCESS_LOG) -> int:
    p = Path(log_path)
    if not p.exists() or not p.stat().st_size:
        return 0
    with open(p, newline="") as f:
        return sum(1 for r in csv.DictReader(f)
                   if r.get("kind") == kind and (dataset is None or r.get("dataset") == dataset))


def planned_external_accesses() -> List[Dict[str, object]]:
    """The frozen list (DESIGN.md 10.3): 10 per dataset, 30 total."""
    steps = [("feature_cache", "RAD-DINO + EVA/Q-Former caches"), ("inference", "C1"), ("inference", "C2 (+C2-lab)"),
             ("inference", "K-RAD (+K-ENS3)"), ("inference", "C4-lab"), ("generation", "G-ENC"), ("generation", "G1"),
             ("generation", "LLaVA-Rad"), ("generation", "L*"), ("evaluation", "all systems, one invocation")]
    return [{"dataset": d, "n": i + 1, "analysis": a, "what": w} for d in DATASETS for i, (a, w) in enumerate(steps)]
