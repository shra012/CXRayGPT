"""Experiment 4 (anatomical grounding on MS-CXR): manifest, pool-dev/confirm split, access ledger.

Design: ``experiments/experiment4/DESIGN.md`` (= DESIGN_DRAFT.md, decisions D1-D12 of 2026-11-18,
all defaults). This module is pure pandas / numpy (no torch) so the split rules are testable anywhere.

Units
-----
* **phrase unit** = (image, MS-CXR phrase): the boxes of one ``label_text`` of one category on one
  image (T-phrase generator target, primary endpoint).
* **category unit** = (image, category): the union of all boxes of that category on the image
  (classifiers, T-own, GFR).

Parts
-----
* ``pool`` = MS-CXR images whose subject is in the Exp 1 holdout list (883 images, 755 subjects);
  split by subject into ``dev`` (20 %, seeded hash rank, stratified by the subject's rarest pool
  category; largest-remainder quotas summing to round(0.2 x 755) = 151) and ``confirm``.
* ``test`` = MS-CXR images of the locked test split (164 images, 96 patients), guard-only.

Row-level files (IDs, boxes, phrase text) are written only below ``experiments/experiment4/runs/``
(git-ignored). Only hashes and aggregate counts leave that folder.

Pool access ledger: ``experiments/exp4_holdout_access_log.csv`` (design 2.4): the columns of
``experiments/test_access_log.csv`` plus ``stage`` and ``subjects_sha256``. Every invocation that
reads pool pixels appends one row per (stage, model, seed) through :func:`log_pool_access`.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import uuid
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import REPO_ROOT

SEED = 20261015
DEV_FRACTION = 0.20
CATEGORIES = ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Lung Opacity", "Pleural Effusion",
              "Pneumonia", "Pneumothorax")
E4 = REPO_ROOT / "experiments" / "experiment4"
RUNS = E4 / "runs"
RESULTS = REPO_ROOT / "results" / "experiment4"
MSCXR_CSV = REPO_ROOT / "data" / "ms-cxr" / "MS_CXR_Local_Alignment_v1.1.0.csv"
HOLDOUT_CSV = REPO_ROOT / "experiments" / "experiment1" / "holdout_ms_cxr_subjects.csv"
LOCKED_MANIFEST = REPO_ROOT / "experiments" / "experiment1" / "locked_cohort" / "manifest.csv"
LEDGER_CSV = REPO_ROOT / "data" / "mimic-cxr-jpg" / "2.1.0" / "download_ledger.csv"
IMAGE_ROOT = REPO_ROOT / "data" / "mimic-cxr-jpg" / "2.1.0"
CHEXPERT_CSV = REPO_ROOT / "mimic-cxr-2.0.0-chexpert.csv" / "mimic-cxr-2.0.0-chexpert.csv"
TARGETS_CSV = REPO_ROOT / "experiments" / "experiment1" / "report_targets" / "targets_v1.csv.gz"
MANIFEST_DIR = RUNS / "manifest"
POOL_LOG = REPO_ROOT / "experiments" / "exp4_holdout_access_log.csv"
POOL_LOG_COLUMNS = ["access_id", "timestamp_utc", "experiment", "analysis", "model_id", "seeds", "split", "reason",
                    "git_commit", "git_dirty", "config_hash", "inputs_sha256", "stage", "subjects_sha256"]
STAGES = ("dev", "confirm")
EXPECTED = {"pool_images": 883, "pool_subjects": 755, "test_images": 164, "test_subjects": 96,
            "pool_phrase_units": 973,   # design 2.1 says 971 (image, phrase); 2 phrases carry two categories (D-E4-1)
            "pool_category_units": 945, "test_phrase_units": 189,
            "test_category_units": 188}

# design 12.1: planned pool accesses per stage (one logged row per (model, seed) inside an invocation)
SEEDS = (20261015, 20261016, 20261017)


def planned_pool_accesses(stage: str) -> List[Dict[str, object]]:
    """The 18 planned accesses of one pool stage (design 12.1), as (analysis, model_id, seed)."""
    if stage not in STAGES:
        raise ValueError(stage)
    out = [{"n": 1, "analysis": "realise_regions", "model_id": "regions", "seed": None}]
    for s in SEEDS:
        out.append({"analysis": "inference", "model_id": "C4-lab", "seed": s})
    for s in SEEDS:
        out.append({"analysis": "inference", "model_id": "C2", "seed": s})
        out.append({"analysis": "inference", "model_id": "C1", "seed": s})
    for s in SEEDS:
        out.append({"analysis": "inference", "model_id": "G1-cls", "seed": s})
    for s in SEEDS:
        out.append({"analysis": "inference", "model_id": "G1", "seed": s})
    out.append({"analysis": "inference", "model_id": "G-FUSE", "seed": SEED})
    out.append({"analysis": "scoring", "model_id": "scorers", "seed": None})
    for i, r in enumerate(out, 1):
        r["n"] = i
    return out


# ------------------------------------------------------------------ hashing helpers
def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def ids_sha256(ids: Iterable[str]) -> str:
    """SHA-256 of the sorted, newline-joined id list (order-free fingerprint of a set)."""
    return hashlib.sha256("\n".join(sorted(str(i) for i in ids)).encode()).hexdigest()


def hash_rank(seed: int, *keys) -> float:
    """Uniform [0, 1) rank from (seed, keys): independent of every other row."""
    h = hashlib.sha256("|".join([str(seed), *map(str, keys)]).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def phrase_id(dicom_id: str, category: str, text: str) -> str:
    """Stable local key of a phrase unit (the text enters only through its hash)."""
    return hashlib.sha1(f"{dicom_id}|{category}|{text}".encode()).hexdigest()[:16]


# ------------------------------------------------------------------ split
def largest_remainder(counts: Mapping[str, int], total: int) -> Dict[str, int]:
    keys = list(counts)
    raw = {k: counts[k] * total / max(sum(counts.values()), 1) for k in keys}
    base = {k: int(math.floor(raw[k])) for k in keys}
    rest = total - sum(base.values())
    order = sorted(keys, key=lambda k: (-(raw[k] - base[k]), k))
    for k in order[:rest]:
        base[k] += 1
    return base


def rarest_category(subject_cats: Mapping[str, Sequence[str]], pair_counts: Mapping[str, int]) -> Dict[str, str]:
    """Each subject's rarest category (fewest pool (image, category) pairs; ties -> name order)."""
    return {s: min(cats, key=lambda c: (pair_counts[c], c)) for s, cats in subject_cats.items()}


def assign_dev(subject_cats: Mapping[str, Sequence[str]], pair_counts: Mapping[str, int], *,
               fraction: float = DEV_FRACTION, seed: int = SEED) -> Dict[str, str]:
    """subject -> 'dev' | 'confirm' (design 2.2 D2a): stratum = rarest category, quota by largest
    remainder of ``fraction`` x stratum size summing to round(fraction x n_subjects), lowest
    ``hash_rank(seed, 'exp4_pool_dev', subject)`` inside each stratum goes to dev."""
    rare = rarest_category(subject_cats, pair_counts)
    strata: Dict[str, List[str]] = {}
    for s, c in rare.items():
        strata.setdefault(c, []).append(s)
    quota = largest_remainder({c: len(v) for c, v in strata.items()}, int(round(fraction * len(rare))))
    out = {}
    for c, subs in strata.items():
        ranked = sorted(subs, key=lambda s: (hash_rank(seed, "exp4_pool_dev", s), s))
        for i, s in enumerate(ranked):
            out[s] = "dev" if i < quota[c] else "confirm"
    return out


# ------------------------------------------------------------------ manifest
def parse_mscxr_path(path: str) -> Tuple[str, str, str]:
    """``files/pXX/p<subject>/s<study>/<dicom>.jpg`` -> (subject_id, study_id, dicom_id)."""
    parts = str(path).split("/")
    if len(parts) < 5 or not parts[2].startswith("p") or not parts[3].startswith("s"):
        raise ValueError("unexpected MS-CXR path layout")
    return parts[2][1:], parts[3][1:], parts[4].rsplit(".", 1)[0]


def build_manifest(mscxr: pd.DataFrame, holdout_subjects: Iterable[str], test_dicoms: Iterable[str],
                   ledger: pd.DataFrame, *, seed: int = SEED, check_expected: bool = True
                   ) -> Dict[str, pd.DataFrame]:
    """Images, phrase units and category units with their part (dev / confirm / test).

    ``ledger`` needs ``relative_image_path, width_original, height_original, width_stored, height_stored``.
    Box geometry is verified per image with :func:`xraybench.perturbations.check_box_geometry`."""
    from . import perturbations as pt

    ms = mscxr.copy()
    ids = ms["path"].map(parse_mscxr_path)
    ms["subject_id"] = [i[0] for i in ids]
    ms["study_id"] = [i[1] for i in ids]
    if (ms["dicom_id"].astype(str) != pd.Series([i[2] for i in ids], index=ms.index)).any():
        raise ValueError("MS-CXR dicom_id differs from its path")
    hold, test = set(map(str, holdout_subjects)), set(map(str, test_dicoms))
    # test-split images first (the holdout list also names the MS-CXR test patients); the pool is
    # every other MS-CXR image of a holdout subject (removed from train/val, in no cohort split)
    ms["part0"] = np.where(ms["dicom_id"].isin(test), "test", np.where(ms["subject_id"].isin(hold), "pool", "other"))
    if (ms["part0"] == "other").any():
        raise ValueError("an MS-CXR image is neither in the test split nor a holdout subject's")
    pool_subj = set(ms.loc[ms["part0"] == "pool", "subject_id"])
    if pool_subj & set(ms.loc[ms["part0"] == "test", "subject_id"]):
        raise ValueError("a pool subject also has test-split MS-CXR images")
    ms = ms[ms["part0"] != "other"].copy()
    led = ledger.set_index("relative_image_path")
    rel = ms["path"].astype(str)
    missing = set(rel) - set(led.index)
    if missing:
        raise ValueError(f"{len(missing)} MS-CXR images are not in the download ledger")
    for c, lc in (("orig_w", "width_original"), ("orig_h", "height_original"), ("stored_w", "width_stored"),
                  ("stored_h", "height_stored")):
        ms[c] = led.loc[rel, lc].to_numpy().astype(int)
    # images
    img = (ms.groupby("dicom_id", sort=True)
           .agg(subject_id=("subject_id", "first"), study_id=("study_id", "first"), path=("path", "first"),
                part0=("part0", "first"), image_width=("image_width", "first"), image_height=("image_height", "first"),
                orig_w=("orig_w", "first"), orig_h=("orig_h", "first"), stored_w=("stored_w", "first"),
                stored_h=("stored_h", "first"), n_boxes=("x", "size"))
           .reset_index())
    geometry_fail = []
    for r in img.itertuples(index=False):
        try:
            pt.check_box_geometry((r.image_width, r.image_height), (r.orig_w, r.orig_h), (r.stored_w, r.stored_h))
        except ValueError:
            geometry_fail.append(r.dicom_id)
    img["geometry_ok"] = (~img["dicom_id"].isin(geometry_fail)).astype(int)
    # pool split by subject
    pool = ms[ms["part0"] == "pool"]
    pair_counts = pool.drop_duplicates(["dicom_id", "category_name"])["category_name"].value_counts().to_dict()
    subj_cats = pool.groupby("subject_id")["category_name"].apply(lambda s: sorted(set(s))).to_dict()
    assign = assign_dev(subj_cats, pair_counts, seed=seed)
    img["part"] = [assign[s] if p == "pool" else "test" for s, p in zip(img["subject_id"], img["part0"])]
    part_of = img.set_index("dicom_id")["part"]
    # boxes as JSON lists of {x,y,w,h} in original pixels
    ms["box"] = [json.dumps({"x": float(a), "y": float(b), "w": float(c), "h": float(d)})
                 for a, b, c, d in zip(ms["x"], ms["y"], ms["w"], ms["h"])]
    ph = (ms.groupby(["dicom_id", "category_name", "label_text"], sort=True)["box"]
          .apply(lambda s: "[" + ",".join(s) + "]").reset_index())
    ph["unit_id"] = [phrase_id(d, c, t) for d, c, t in zip(ph["dicom_id"], ph["category_name"], ph["label_text"])]
    cat = (ms.groupby(["dicom_id", "category_name"], sort=True)["box"]
           .apply(lambda s: "[" + ",".join(s) + "]").reset_index())
    cat["unit_id"] = [hashlib.sha1(f"{d}|{c}".encode()).hexdigest()[:16] for d, c in zip(cat["dicom_id"], cat["category_name"])]
    allbox = ms.groupby("dicom_id")["box"].apply(lambda s: "[" + ",".join(s) + "]")
    for df in (ph, cat):
        df["part"] = part_of.loc[df["dicom_id"]].to_numpy()
        df["subject_id"] = img.set_index("dicom_id").loc[df["dicom_id"], "subject_id"].to_numpy()
        df["study_id"] = img.set_index("dicom_id").loc[df["dicom_id"], "study_id"].to_numpy()
        df.rename(columns={"category_name": "category", "box": "boxes_json"}, inplace=True)
    img["all_boxes_json"] = allbox.loc[img["dicom_id"]].to_numpy()
    img = img.drop(columns=["part0"])
    ph = ph.rename(columns={"label_text": "phrase"})
    if check_expected:
        got = summary_counts(img, ph, cat)
        for k, v in EXPECTED.items():
            if got[k] != v:
                raise ValueError(f"{k}: {got[k]} != expected {v} (design 2.1)")
    return {"images": img, "phrase_units": ph, "category_units": cat}


def summary_counts(img: pd.DataFrame, ph: pd.DataFrame, cat: pd.DataFrame) -> Dict[str, int]:
    pool = img["part"].isin(STAGES)
    return {"pool_images": int(pool.sum()), "pool_subjects": int(img.loc[pool, "subject_id"].nunique()),
            "test_images": int((img["part"] == "test").sum()),
            "test_subjects": int(img.loc[img["part"] == "test", "subject_id"].nunique()),
            "pool_phrase_units": int(ph["part"].isin(STAGES).sum()),
            "pool_category_units": int(cat["part"].isin(STAGES).sum()),
            "test_phrase_units": int((ph["part"] == "test").sum()),
            "test_category_units": int((cat["part"] == "test").sum())}


def manifest_summary(m: Mapping[str, pd.DataFrame]) -> Dict[str, object]:
    """Aggregate counts per part (no ids, no text)."""
    img, ph, cat = m["images"], m["phrase_units"], m["category_units"]
    out: Dict[str, object] = {"counts": summary_counts(img, ph, cat), "parts": {}}
    for p in ("dev", "confirm", "test"):
        i, a, c = img[img["part"] == p], ph[ph["part"] == p], cat[cat["part"] == p]
        out["parts"][p] = {"images": int(len(i)), "subjects": int(i["subject_id"].nunique()),
                           "phrase_units": int(len(a)), "category_units": int(len(c)),
                           "geometry_failures": int((i["geometry_ok"] == 0).sum()),
                           "category_units_by_category": {k: int(v) for k, v in c["category"].value_counts().sort_index().items()},
                           "subjects_sha256": ids_sha256(i["subject_id"].unique())}
    return out


def load_part(part: str, manifest_dir: Path = MANIFEST_DIR) -> Dict[str, pd.DataFrame]:
    """Rows of one part (dev | confirm | test) from the local manifest files."""
    dt = {"dicom_id": str, "subject_id": str, "study_id": str, "unit_id": str}
    out = {}
    for k in ("images", "phrase_units", "category_units"):
        df = pd.read_csv(manifest_dir / f"{k}.csv", dtype=dt, keep_default_na=False)
        out[k] = df[df["part"] == part].reset_index(drop=True)
    return out


# ------------------------------------------------------------------ pool access ledger
class PoolAccessError(PermissionError):
    pass


def ensure_pool_log(path: Path = POOL_LOG) -> None:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(POOL_LOG_COLUMNS)


def log_pool_access(stage: str, *, analysis: str, model_id: str, seeds: Sequence[int] = (), reason: str,
                    subjects_sha256: str, inputs_sha256: str = "", config_hash: str = "",
                    freeze_path: Optional[Path] = None, confirm_run: bool = False,
                    path: Path = POOL_LOG) -> str:
    """Append one pool access row and return its id. ``confirm`` needs ``confirm_run`` and the
    analysis freeze file (design 7.3: frozen before any confirm access)."""
    if stage not in STAGES:
        raise PoolAccessError(f"unknown pool stage {stage!r}")
    if not reason:
        raise PoolAccessError("a pool access needs a reason")
    if stage == "confirm":
        fz = freeze_path or (E4 / "ANALYSIS_FREEZE.json")
        if not confirm_run or not Path(fz).exists():
            raise PoolAccessError("pool-confirm access needs --confirm-run and experiments/experiment4/ANALYSIS_FREEZE.json")
    from .evaluate import git_state, utc_now

    ensure_pool_log(path)
    g = git_state()
    aid = uuid.uuid4().hex[:12]
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([aid, utc_now(), "experiment4", analysis, model_id, ";".join(map(str, seeds)), "pool",
                                reason, g["git_commit"], g["git_dirty"], config_hash, inputs_sha256, stage,
                                subjects_sha256])
    return aid


def count_pool_accesses(stage: Optional[str] = None, path: Path = POOL_LOG) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    with open(path, newline="") as f:
        return sum(1 for r in csv.DictReader(f) if stage is None or r.get("stage") == stage)
