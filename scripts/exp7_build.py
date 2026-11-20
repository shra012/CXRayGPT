#!/usr/bin/env python3
"""Experiment 7 CPU build steps (DESIGN.md section 15 step 3). No model output is read or produced.

Subcommands (env ``base`` unless noted; row-level outputs go to the git-ignored
``experiments/experiment7/runs/`` or ``data/``; committed JSONs hold aggregates only):

``iu-build``        IU X-ray (HF mirror ykumards/open-i): one frontal image per report, converted by the
                    MIMIC-CXR-JPG storage rule (grey, LANCZOS to 1,024 px long side, JPEG q95); manifest,
                    reference text file for CheXbert (FINDINGS + IMPRESSION, ``XXXX`` kept), MeSH file;
                    exclusions and pixel statistics vs MIMIC ``audit_val``.
``iu-labels``       CheXbert (U-Zero) label counts of the IU reference, label set (>= 30 positives),
                    MeSH sanity kappa. Needs the CheXbert label file (``evaluate_predictions.py chexbert-label``).
``contamination``   RAD-DINO ``training_images.csv`` vs the external sets; verbatim 12-gram overlap of the
                    local Vicuna_Radiology conversation samples with IU reports (rates only).
``subgroups``       MIMIC subgroup assignment table S1-S8 + V1 (git-ignored) for val and test from the
                    manifest, MIMIC-CXR metadata, MS-CXR holdout list and MIMIC-IV ``patients``; sizes per
                    level (studies / patients) and the MIMIC-IV join coverage. No model output, no metric.
``ssim-levels``     model-free level selection for R1-R5 on ``audit_val`` (bisection on mean SSIM).
``rval-manifest``   the R-val realised-perturbation file (kind ``corrupt``) for ``audit_val`` x 6 families x 5 levels.

Nothing prints report text or row-level data.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import LABELS  # noqa: E402

E7 = REPO / "experiments" / "experiment7"
RUNS = E7 / "runs"
OUT = E7 / "build"
MANIFEST = REPO / "experiments" / "experiment1" / "locked_cohort" / "manifest.csv"
IMAGE_ROOT = REPO / "data" / "mimic-cxr-jpg" / "2.1.0"
AUDIT_VAL = REPO / "experiments" / "experiment3" / "audit_sets" / "audit_val.csv"
IU_SRC = REPO / "data" / "external" / "iu-xray-hf"
IU_STORED = REPO / "data" / "external" / "iu-xray-stored"
IU_RUN = RUNS / "external" / "iu"
METADATA = REPO / "mimic-cxr-2.0.0-metadata.csv" / "mimic-cxr-2.0.0-metadata.csv"
MSCXR = REPO / "experiments" / "experiment1" / "holdout_ms_cxr_subjects.csv"
PATIENTS = REPO / "data" / "external" / "mimic-iv-3.1" / "hosp" / "patients.csv.gz"
RADDINO_LIST = REPO / "data" / "external" / "rad-dino-list" / "training_images.csv"
VICUNA_SAMPLES = [REPO / "Healthcare_Radiology_vicuna_conversational_sample.json",
                  REPO / "HealthCareMagic-100k_vicuna_conversational_sample.json"]
SUBGROUP_TABLE = RUNS / "subgroups" / "assignment.csv"
RVAL_REALISED = RUNS / "robustness" / "val" / "rval.realised.csv"


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    from xraybench.exp7_external import safe_aggregate

    path.write_text(json.dumps(safe_aggregate(obj), indent=1, default=str) + "\n")


def code_hashes(*files) -> Dict[str, str]:
    return {f: sha256_file(REPO / f) for f in files}


def _nonempty(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


# ------------------------------------------------------------------ IU build
def _convert_one(job):
    uid, data, out = job
    from xraybench.exp7_external import to_stored_jpeg

    stored, w0, h0, w1, h1 = to_stored_jpeg(data)
    Path(out).write_bytes(stored)
    from PIL import Image

    with Image.open(io.BytesIO(stored)) as im:
        a = np.asarray(im, dtype=np.float64)
    return uid, w0, h0, w1, h1, hashlib.sha256(stored).hexdigest(), float(a.mean()), float(a.std())


def _mimic_pixel_stats(n: int = 500) -> Dict[str, float]:
    from xraybench.perturbations import load_stored_gray

    ids = pd.read_csv(AUDIT_VAL, dtype={"study_id": str})["study_id"].tolist()[:n]
    man = pd.read_csv(MANIFEST, usecols=["study_id", "relative_image_path"], dtype={"study_id": str}).set_index("study_id")
    m, s = [], []
    for sid in ids:
        a = load_stored_gray(IMAGE_ROOT / man.loc[sid, "relative_image_path"]).astype(np.float64)
        m.append(a.mean())
        s.append(a.std())
    return {"n": len(ids), "mean_of_means": float(np.mean(m)), "mean_of_sds": float(np.mean(s)),
            "sd_of_means": float(np.std(m))}


def cmd_iu_build(args) -> int:
    import pyarrow.parquet as pq

    t0 = time.time()
    shards = sorted(glob.glob(str(IU_SRC / "data" / "*.parquet")))
    sums = (IU_SRC / "SHA256SUMS").read_text().split("\n") if (IU_SRC / "SHA256SUMS").exists() else []
    want = {ln.split()[-1].split("/")[-1]: ln.split()[0] for ln in sums if ln.strip()}
    shard_ok = {Path(s).name: (want.get(Path(s).name) == sha256_file(s)) for s in shards}
    if not all(shard_ok.values()):
        raise SystemExit(f"IU shard checksum mismatch: {sum(not v for v in shard_ok.values())} shard(s)")
    IU_STORED.mkdir(parents=True, exist_ok=True)
    IU_RUN.mkdir(parents=True, exist_ok=True)
    counts = {"reports": 0, "no_frontal": 0, "both_sections_empty": 0, "both_excl": 0, "included": 0,
              "findings_empty_included": 0, "impression_empty_included": 0, "duplicate_uid": 0}
    refs, mesh, seen, res = [], [], set(), []
    ex = ProcessPoolExecutor(args.workers)
    for s in shards:
        jobs = []
        t = pq.read_table(s, columns=["uid", "MeSH", "findings", "impression", "img_frontal"]).to_pandas()
        for r in t.itertuples(index=False):
            counts["reports"] += 1
            uid = str(int(r.uid))
            if uid in seen:
                counts["duplicate_uid"] += 1
                continue
            seen.add(uid)
            has_f = r.img_frontal is not None and len(r.img_frontal) > 0
            empty = not _nonempty(r.findings) and not _nonempty(r.impression)
            counts["no_frontal"] += int(not has_f)
            counts["both_sections_empty"] += int(empty)
            counts["both_excl"] += int(empty and not has_f)
            if not has_f or empty:
                continue
            counts["included"] += 1
            counts["findings_empty_included"] += int(not _nonempty(r.findings))
            counts["impression_empty_included"] += int(not _nonempty(r.impression))
            out = IU_STORED / f"iu_{uid}.jpg"
            jobs.append((uid, bytes(r.img_frontal), str(out)))
            # reference = FINDINGS + IMPRESSION, original text (D8), as target_original joins section bodies
            text = " ".join(x.strip() for x in (r.findings, r.impression) if _nonempty(x))
            refs.append({"study_id": uid, "generated_report": text})
            mesh.append({"study_id": uid, "mesh": r.MeSH if isinstance(r.MeSH, str) else ""})
        del t
        res += list(ex.map(_convert_one, jobs, chunksize=8))
        del jobs
    ex.shutdown()
    man = pd.DataFrame(res, columns=["study_id", "width_original", "height_original", "width_stored", "height_stored",
                                     "stored_sha256", "pixel_mean", "pixel_sd"])
    man.insert(1, "dataset", "iu")
    man.insert(2, "image_path", [str((IU_STORED / f"iu_{u}.jpg").relative_to(REPO)) for u in man["study_id"]])
    man["view"] = "frontal"
    man = man.sort_values("study_id", key=lambda c: c.astype(int)).reset_index(drop=True)
    man.to_csv(IU_RUN / "manifest.csv", index=False)
    pd.DataFrame(refs).to_csv(IU_RUN / "reference_text.csv", index=False)
    pd.DataFrame(mesh).to_csv(IU_RUN / "mesh.csv", index=False)
    mimic = _mimic_pixel_stats()
    summary = {
        "dataset": "IU X-ray (Open-i), Hugging Face mirror ykumards/open-i (official NLM link broken; D-E7-1)",
        "source_shards_sha256_ok": all(shard_ok.values()), "n_shards": len(shards), "counts": counts,
        "unit": "report (uid) = study; one frontal image (mirror column img_frontal)",
        "reference_text": "FINDINGS + ' ' + IMPRESSION (original, XXXX tokens kept; D8); studies with both empty excluded",
        "conversion": {"rule": "MIMIC-CXR-JPG storage: grey L, LANCZOS long side 1024 (no upscale), JPEG q95",
                       "code": code_hashes("scripts/download_mimic_jpg.py", "xraybench/exp7_external.py",
                                           "scripts/exp7_build.py"),
                       "source_format": "JPEG (mirror re-encoded; original NLM PNGs not used)",
                       "original_size_median_wh": [float(man["width_original"].median()), float(man["height_original"].median())],
                       "stored_long_side_values": sorted(set(np.maximum(man["width_stored"], man["height_stored"]).tolist()))},
        "pixel_stats": {"iu_stored": {"n": int(len(man)), "mean_of_means": float(man["pixel_mean"].mean()),
                                      "mean_of_sds": float(man["pixel_sd"].mean()), "sd_of_means": float(man["pixel_mean"].std())},
                        "mimic_audit_val_stored": mimic},
        "files_sha256": {"manifest.csv": sha256_file(IU_RUN / "manifest.csv"),
                         "reference_text.csv": sha256_file(IU_RUN / "reference_text.csv"),
                         "mesh.csv": sha256_file(IU_RUN / "mesh.csv")},
        "files_location": "experiments/experiment7/runs/external/iu/ (git-ignored); images data/external/iu-xray-stored/",
        "runtime_seconds": round(time.time() - t0, 1)}
    write_json(OUT / "iu_build.json", summary)
    print(json.dumps({"counts": counts, "pixel_iu": summary["pixel_stats"]["iu_stored"], "pixel_mimic": mimic}))
    return 0


# ------------------------------------------------------------------ VinDr-CXR test
VINDR = REPO / "data" / "external" / "vindr-cxr-1.0.0"
VINDR_STORED = REPO / "data" / "external" / "vindr-stored"
VINDR_RUN = RUNS / "external" / "vindr_test"


def cmd_vindr_labels(args) -> int:
    """Consensus image labels (test) -> our labels via the fixed map; counts and label set (no images read)."""
    from xraybench.exp7_external import VINDR_DESCRIPTIVE_ONLY, VINDR_EXCLUDED, label_set, vindr_labels

    src = VINDR / "annotations" / "image_labels_test.csv"
    d = pd.read_csv(src)
    if d["image_id"].duplicated().any():
        raise SystemExit("VinDr test labels: one consensus row per image expected")
    rows = [{"study_id": r["image_id"], **{n: v for n, v in vindr_labels(r).items()}} for r in d.to_dict("records")]
    lab = pd.DataFrame(rows)
    VINDR_RUN.mkdir(parents=True, exist_ok=True)
    lab.to_csv(VINDR_RUN / "labels.csv", index=False)
    counts = {n: (None if n in VINDR_EXCLUDED else int(lab[n].sum())) for n in LABELS}
    src_counts = {c: int(d[c].sum()) for c in d.columns if c != "image_id"}
    ls = label_set({k: v or 0 for k, v in counts.items()}, exclude=VINDR_EXCLUDED)
    ls["descriptive_only"] = list(VINDR_DESCRIPTIVE_ONLY)
    ls["primary_auroc_labels"] = [n for n in ls["macro_labels"] if n not in VINDR_DESCRIPTIVE_ONLY
                                  and LABELS.index(n) in __import__("xraybench").PRIMARY_IDX]
    out = {"dataset": "vindr_test", "n_images": int(len(lab)), "source": "annotations/image_labels_test.csv (consensus)",
           "source_sha256": sha256_file(src), "positives_mapped": counts, "positives_source": src_counts,
           "label_set": ls, "labels_file_sha256": sha256_file(VINDR_RUN / "labels.csv"),
           "code": code_hashes("xraybench/exp7_external.py", "scripts/exp7_build.py")}
    write_json(OUT / "vindr_labels.json", out)
    print(json.dumps({"n": out["n_images"], "counts": counts, "macro_labels": ls["macro_labels"]}))
    return 0


def _vindr_one(job):
    iid, src, out = job
    from xraybench.exp7_external import dicom_to_uint8, uint8_to_stored_jpeg

    g = dicom_to_uint8(src)
    stored, w0, h0, w1, h1 = uint8_to_stored_jpeg(g)
    Path(out).write_bytes(stored)
    a = np.asarray(g, dtype=np.float64)
    return iid, w0, h0, w1, h1, hashlib.sha256(stored).hexdigest(), float(a.mean()), float(a.std())


def cmd_vindr_build(args) -> int:
    """DICOM -> stored JPEG (VOI LUT, MONOCHROME1 inverted, MIMIC storage rule) + manifest. Needs pydicom and
    the complete, checksum-verified test download."""
    ids = pd.read_csv(VINDR_RUN / "labels.csv")["study_id"].tolist()
    VINDR_STORED.mkdir(parents=True, exist_ok=True)
    jobs = [(i, str(VINDR / "test" / f"{i}.dicom"), str(VINDR_STORED / f"vindr_{i}.jpg")) for i in ids]
    missing = [j for j in jobs if not Path(j[1]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} test DICOMs missing")
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(_vindr_one, jobs, chunksize=4))
    man = pd.DataFrame(res, columns=["study_id", "width_original", "height_original", "width_stored", "height_stored",
                                     "stored_sha256", "pixel_mean", "pixel_sd"])
    man.insert(1, "dataset", "vindr_test")
    man.insert(2, "image_path", [str((VINDR_STORED / f"vindr_{i}.jpg").relative_to(REPO)) for i in man["study_id"]])
    man.to_csv(VINDR_RUN / "manifest.csv", index=False)
    write_json(OUT / "vindr_build.json", {"n": int(len(man)), "manifest_sha256": sha256_file(VINDR_RUN / "manifest.csv"),
                                          "pixel_mean_of_means": float(man["pixel_mean"].mean()),
                                          "pixel_mean_of_sds": float(man["pixel_sd"].mean()),
                                          "code": code_hashes("xraybench/exp7_external.py", "scripts/exp7_build.py")})
    return 0


# ------------------------------------------------------------------ CheXpert test (pending download)
CHEXPERT = REPO / "data" / "external" / "chexpert-test"
CHEXPERT_RUN = RUNS / "external" / "chexpert_test"


def cmd_chexpert_labels(args) -> int:
    """Consensus labels only (groundtruth.csv, public labels repo): counts and label set, no images."""
    from xraybench.exp7_external import label_set

    gt = CHEXPERT / "groundtruth.csv"
    d = pd.read_csv(gt)
    if d["Study"].duplicated().any():
        raise SystemExit("one row per study expected")
    bad = {n: int((~d[n].isin([0, 1])).sum()) for n in LABELS}
    if any(bad.values()):
        raise SystemExit(f"non-binary labels: {bad}")
    counts = {n: int(d[n].sum()) for n in LABELS}
    ls = label_set(counts)
    ls["primary_auroc_labels"] = [n for n in ls["macro_labels"] if LABELS.index(n) in __import__("xraybench").PRIMARY_IDX]
    CHEXPERT_RUN.mkdir(parents=True, exist_ok=True)
    d.assign(study_id=d["Study"].str.extract(r"(patient\d+/study\d+)")[0].str.replace("/", "_"))[
        ["study_id", *LABELS]].to_csv(CHEXPERT_RUN / "labels.csv", index=False)
    write_json(OUT / "chexpert_test_labels.json", {"dataset": "chexpert_test", "n_studies": int(len(d)),
               "n_patients": int(d["Study"].str.extract(r"(patient\d+)")[0].nunique()),
               "source": "groundtruth.csv (rajpurkarlab/cheXpert-test-set-labels, radiologist consensus)",
               "source_sha256": sha256_file(gt), "positives": counts, "label_set": ls,
               "code": code_hashes("scripts/exp7_build.py")})
    print(json.dumps({"n": int(len(d)), "counts": counts, "macro": ls["macro_labels"], "auroc": ls["primary_auroc_labels"]}))
    return 0


def cmd_chexpert_build(args) -> int:
    """CheXpert test images (pending from the user, expected under data/external/chexpert-test/**/test/patient*/
    study*/view*_frontal.jpg): one frontal image per study (lowest file name; the test set has no AP/PA field
    used here), MIMIC storage rule, manifest. Labels: ``chexpert-labels``."""
    from xraybench.exp7_external import to_stored_jpeg

    lab = pd.read_csv(CHEXPERT_RUN / "labels.csv")
    out_dir = REPO / "data" / "external" / "chexpert-test-stored"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, missing = [], 0
    for sid in lab["study_id"]:
        pat, st = sid.split("_")
        imgs = sorted(CHEXPERT.glob(f"**/test/{pat}/{st}/*frontal*.jpg"))
        if not imgs:
            missing += 1
            continue
        stored, w0, h0, w1, h1 = to_stored_jpeg(imgs[0].read_bytes())
        (out_dir / f"{sid}.jpg").write_bytes(stored)
        rows.append({"study_id": sid, "dataset": "chexpert_test", "image_path": str((out_dir / f"{sid}.jpg").relative_to(REPO)),
                     "width_original": w0, "height_original": h0, "width_stored": w1, "height_stored": h1,
                     "stored_sha256": hashlib.sha256(stored).hexdigest(), "n_frontal_in_study": len(imgs)})
    if missing:
        raise SystemExit(f"CheXpert test images not available for {missing} of {len(lab)} studies")
    man = pd.DataFrame(rows)
    man.to_csv(CHEXPERT_RUN / "manifest.csv", index=False)
    write_json(OUT / "chexpert_test_build.json", {"n": int(len(man)), "manifest_sha256": sha256_file(CHEXPERT_RUN / "manifest.csv"),
                                                  "code": code_hashes("xraybench/exp7_external.py", "scripts/exp7_build.py")})
    return 0


# ------------------------------------------------------------------ CheXpert validation (amendment, secondary)
CXV = REPO / "data" / "external" / "chexpert-valid"
CXV_RUN = RUNS / "external" / "chexpert_valid"


def cmd_chexpert_valid_build(args) -> int:
    """CheXpert valid (CheXpert Plus png_valid, 234 images / 200 studies): one frontal image per study (lowest
    file name; no AP/PA field used), MIMIC storage rule; reference = CheXpert Plus report labels
    (``report_fixed.json``, U-Zero: 1.0 positive; 0, -1, blank -> 0). Counts and label set; no model output."""
    from xraybench.exp7_external import label_set, to_stored_jpeg

    pngs = sorted(CXV.glob("valid/patient*/study*/view*.png"))
    rel = {str(p.relative_to(CXV)): p for p in pngs}
    lab = {}
    for line in open(CXV / "labels" / "report_fixed.json"):
        r = json.loads(line)
        k = str(r["path_to_image"]).rsplit(".", 1)[0]
        if k + ".png" in rel:
            lab[k + ".png"] = r
    if len(lab) != len(rel):
        raise SystemExit(f"labels cover {len(lab)} of {len(rel)} valid images")
    studies: Dict[str, List[str]] = {}
    for k in rel:
        studies.setdefault("/".join(k.split("/")[1:3]), []).append(k)
    out_dir = REPO / "data" / "external" / "chexpert-valid-stored"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, labs, no_frontal, disagree = [], [], 0, 0
    for st, ks in sorted(studies.items()):
        fr = sorted(k for k in ks if "frontal" in k)
        if not fr:
            no_frontal += 1
            continue
        k = fr[0]
        sid = st.replace("/", "_")
        stored, w0, h0, w1, h1 = to_stored_jpeg(rel[k].read_bytes())
        (out_dir / f"{sid}.jpg").write_bytes(stored)
        rows.append({"study_id": sid, "dataset": "chexpert_valid", "image_path": str((out_dir / f"{sid}.jpg").relative_to(REPO)),
                     "width_original": w0, "height_original": h0, "width_stored": w1, "height_stored": h1,
                     "stored_sha256": hashlib.sha256(stored).hexdigest(), "n_frontal_in_study": len(fr)})
        y = {n: int(lab[k].get(n) == 1.0) for n in LABELS}
        disagree += int(any({n: int(lab[o].get(n) == 1.0) for n in LABELS} != y for o in ks))
        labs.append({"study_id": sid, **y})
    CXV_RUN.mkdir(parents=True, exist_ok=True)
    man, L = pd.DataFrame(rows), pd.DataFrame(labs)
    man.to_csv(CXV_RUN / "manifest.csv", index=False)
    L.to_csv(CXV_RUN / "labels.csv", index=False)
    counts = {n: int(L[n].sum()) for n in LABELS}
    ls = label_set(counts)
    ls["primary_auroc_labels"] = [n for n in ls["macro_labels"] if LABELS.index(n) in __import__("xraybench").PRIMARY_IDX]
    write_json(OUT / "chexpert_valid_build.json", {
        "dataset": "chexpert_valid (amendment: CheXpert test images unavailable; secondary, contaminated for RAD-DINO systems)",
        "images": len(rel), "studies": len(studies), "studies_without_frontal": no_frontal, "included": int(len(man)),
        "studies_with_label_disagreement_between_images": disagree,
        "reference": "CheXpert Plus report_fixed.json labels, U-Zero (1.0 positive)",
        "labels_sha256": sha256_file(CXV / "labels" / "report_fixed.json"), "positives_u_zero": counts, "label_set": ls,
        "manifest_sha256": sha256_file(CXV_RUN / "manifest.csv"), "labels_file_sha256": sha256_file(CXV_RUN / "labels.csv"),
        "code": code_hashes("xraybench/exp7_external.py", "scripts/exp7_build.py")})
    print(json.dumps({"included": int(len(man)), "no_frontal": no_frontal, "counts": counts, "label_set": ls}))
    return 0


# ------------------------------------------------------------------ IU labels
MESH_MAP = {"cardiomegaly": "Cardiomegaly", "pleural effusion": "Pleural Effusion", "pneumothorax": "Pneumothorax",
            "pulmonary atelectasis": "Atelectasis", "atelectasis": "Atelectasis", "pulmonary edema": "Edema",
            "edema": "Edema", "pneumonia": "Pneumonia", "consolidation": "Consolidation",
            "fractures, bone": "Fracture", "normal": "No Finding"}


def _mesh_labels(s: str) -> Dict[str, int]:
    out = {v: 0 for v in set(MESH_MAP.values())}
    for term in str(s).split(";"):
        head = term.split("/")[0].strip().lower()
        if head in MESH_MAP:
            out[MESH_MAP[head]] = 1
    return out


def _kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def cmd_iu_labels(args) -> int:
    from xraybench import CHEXBERT_COLUMNS
    from xraybench.exp7_external import label_set
    from xraybench.report_metrics import binarize_chexbert

    lab = pd.read_csv(args.labels, dtype={"study_id": str})
    man = pd.read_csv(IU_RUN / "manifest.csv", dtype={"study_id": str})
    if sorted(lab["study_id"]) != sorted(man["study_id"]):
        raise SystemExit("label file does not cover the IU manifest exactly")
    codes = lab[list(CHEXBERT_COLUMNS)].to_numpy()
    Y = binarize_chexbert(codes, "u_zero")
    Y1 = binarize_chexbert(codes, "u_ones")
    counts = {n: int(Y[:, j].sum()) for j, n in enumerate(LABELS)}
    counts_u1 = {n: int(Y1[:, j].sum()) for j, n in enumerate(LABELS)}
    mesh = pd.read_csv(IU_RUN / "mesh.csv", dtype={"study_id": str}, keep_default_na=False).set_index("study_id")
    M = pd.DataFrame([_mesh_labels(mesh.loc[s, "mesh"]) for s in lab["study_id"]])
    kap = {}
    for n in sorted(M.columns):
        j = LABELS.index(n)
        kap[n] = {"kappa": round(_kappa(Y[:, j], M[n].to_numpy()), 3), "mesh_pos": int(M[n].sum()),
                  "chexbert_pos": counts[n]}
    any_path = Y[:, [j for j, n in enumerate(LABELS) if n not in ("No Finding", "Support Devices")]].any(1)
    out = {"dataset": "iu", "n_studies": int(len(lab)), "policy": "u_zero (primary); u_ones counts descriptive",
           "label_file_sha256": sha256_file(args.labels), "positives_u_zero": counts, "positives_u_ones": counts_u1,
           "no_finding_and_no_pathology": int(((Y[:, LABELS.index("No Finding")] == 1) & ~any_path).sum()),
           "any_pathology": int(any_path.sum()), "label_set": label_set(counts),
           "mesh_sanity_kappa": {"note": "sanity check only (not an endpoint); unambiguous MeSH heads mapped",
                                 "map": MESH_MAP, "per_label": kap}}
    write_json(OUT / "iu_labels.json", out)
    print(json.dumps({"n": out["n_studies"], "macro_labels": out["label_set"]["macro_labels"], "counts": counts}))
    return 0


# ------------------------------------------------------------------ contamination
def _words(t: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(t).lower())


def _grams(ws: List[str], n: int = 12):
    return {hash(" ".join(ws[i:i + n])) for i in range(len(ws) - n + 1)}


def cmd_contamination(args) -> int:
    t0 = time.time()
    lst = pd.read_csv(RADDINO_LIST, usecols=["rel_image_path"])
    p = lst["rel_image_path"].astype(str)
    top = p.str.split("/").str[0].value_counts().to_dict()
    patterns = {"iu_openi_names (CXR<n>_..., IM-)": r"CXR\d+_|IM-\d{4}", "openi/indiana/iu text": r"(?i)openi|open-i|indiana|/iu[_/-]",
                "vindr names (32-hex .dicom)": r"(?i)vindr|[0-9a-f]{32}\.dicom", "chexpert test dir": r"(?i)chexpert[^/]*/test/"}
    hits = {k: int(p.str.contains(v, regex=True).sum()) for k, v in patterns.items()}
    chex = p[p.str.contains("(?i)chexpert")]
    pid = chex.str.extract(r"Chexpert/p(\d+)_")[0].dropna().astype(int)
    chex_split = {"patients_min": int(pid.min()), "patients_max": int(pid.max()), "distinct_patients": int(pid.nunique()),
                  "rows_in_test_patient_range_64741_65240": int(((pid >= 64741) & (pid <= 65240)).sum()),
                  "rows_in_valid_patient_range_64541_64740": int(((pid >= 64541) & (pid <= 64740)).sum())}
    # Vicuna_Radiology 12-gram overlap vs IU references (rates only)
    refs = pd.read_csv(IU_RUN / "reference_text.csv", keep_default_na=False)
    iu_grams = [_grams(_words(t)) for t in refs["generated_report"]]
    vic = {}
    for f in VICUNA_SAMPLES:
        g = set()
        data = json.loads(Path(f).read_text())
        for rec in data:
            for v in (rec.values() if isinstance(rec, dict) else [rec]):
                if isinstance(v, list):
                    for turn in v:
                        g |= _grams(_words(turn.get("value", "") if isinstance(turn, dict) else turn))
                elif isinstance(v, str):
                    g |= _grams(_words(v))
        hit = [bool(x & g) for x in iu_grams]
        eligible = sum(1 for x in iu_grams if x)
        vic[Path(f).name] = {"records": len(data), "distinct_12grams": len(g), "iu_reports_with_12gram": eligible,
                             "iu_reports_overlapping": int(sum(hit)),
                             "rate": round(sum(hit) / max(eligible, 1), 5)}
        del g
    rad = vic.get("Healthcare_Radiology_vicuna_conversational_sample.json", {})
    out = {"raddino_list": {"file": "microsoft/rad-dino@110cbc18 training_images.csv", "sha256": sha256_file(RADDINO_LIST),
                            "rows": int(len(p)), "top_level_dirs": top, "pattern_hits": hits,
                            "chexpert_split_dirs": chex_split,
                            "note": "IU mirror has no original file names; check = no Open-i/IU-like path and no "
                                    "Open-i source directory in the list"},
           "vicuna_12gram": {"method": "lower-case alphanumeric word 12-grams (as Exp 2 CONTAMINATION.md), any shared "
                                       "12-gram between an IU reference and the local conversation sample",
                             "samples": vic, "threshold": 0.01,
                             "radiology_rate_ge_threshold": bool(rad.get("rate", 0) >= 0.01)},
           "runtime_seconds": round(time.time() - t0, 1)}
    write_json(OUT / "contamination_checks.json", out)
    print(json.dumps({"top": top, "hits": hits, "chexpert_split": chex_split,
                      "vicuna": {k: v["rate"] for k, v in vic.items()}}))
    return 0


# ------------------------------------------------------------------ subgroups
AGE_BANDS = ((0, 60, "<60"), (60, 75, "60-74"), (75, 999, ">=75"))


def build_subgroup_table() -> pd.DataFrame:
    man = pd.read_csv(MANIFEST, usecols=["subject_id", "study_id", "dicom_id", "split", "split_source", "view_position",
                                         "study_has_lateral", "report_target_source", "label_no_finding",
                                         *[f"label_{k}" for k in _label_keys()]])
    man = man[man["split"].isin(["val", "test"])].copy()
    meta = pd.read_csv(METADATA, usecols=["dicom_id", "PerformedProcedureStepDescription", "StudyDate"])
    man = man.merge(meta, on="dicom_id", how="left", validate="one_to_one")
    vp = man["view_position"].astype(str).str.upper()
    man["S1_view"] = np.where(vp.eq("PA"), "PA", np.where(vp.str.startswith("AP"), "AP", "other"))
    desc = man["PerformedProcedureStepDescription"].fillna("").astype(str)
    placeholder = desc.str.strip().eq("") | desc.str.strip().str.lower().isin(["nan", "none", "unknown", "performed desc"])
    man["S2_setting_in_AP"] = np.where(man["S1_view"] != "AP", "", np.where(
        placeholder, "excluded_missing", np.where(desc.str.upper().str.contains("PORT"), "portable", "non_portable")))
    man["S3_lateral"] = np.where(man["study_has_lateral"].astype(str).str.lower().isin(["true", "1"]), "yes", "no")
    path_cols = [f"label_{k}" for k in _label_keys() if k not in ("no_finding", "support_devices")]
    anyp = man[path_cols].fillna(0).astype(int).eq(1).any(axis=1)
    nf = man["label_no_finding"].fillna(0).astype(int).eq(1)
    man["S4_normal"] = np.where(anyp, "abnormal", np.where(nf, "normal", "neither_excluded"))
    ms = set(pd.read_csv(MSCXR)["subject_id"].astype(int))
    man["S5_mscxr_subject"] = np.where(man["subject_id"].astype(int).isin(ms), "yes", "no")
    man["S6_target_source"] = np.where(~man["report_target_source"].astype(str).isin(["both", "findings", "impression"]), "fallback",
                                       "sectioned")
    pat = pd.read_csv(PATIENTS, usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    man = man.merge(pat, on="subject_id", how="left", validate="many_to_one")
    man["mimic_iv_joined"] = man["gender"].notna()
    man["S7_sex"] = man["gender"].fillna("missing")
    year = pd.to_numeric(man["StudyDate"].astype("Int64").astype(str).str[:4], errors="coerce")
    age = (man["anchor_age"] + (year - man["anchor_year"])).clip(upper=91)
    man["age_at_study"] = age
    band = pd.Series("missing", index=man.index)
    for lo, hi, name in AGE_BANDS:
        band[(age >= lo) & (age < hi)] = name
    man["S8_age_band"] = band
    man["V1_val_source"] = np.where(man["split"] == "val", man["split_source"].astype(str), "")
    cols = ["subject_id", "study_id", "split", "S1_view", "S2_setting_in_AP", "S3_lateral", "S4_normal",
            "S5_mscxr_subject", "S6_target_source", "S7_sex", "S8_age_band", "V1_val_source", "mimic_iv_joined"]
    return man[cols].sort_values(["split", "study_id"]).reset_index(drop=True)


def _label_keys():
    from xraybench import LABEL_KEYS

    return LABEL_KEYS


def subgroup_sizes(t: pd.DataFrame) -> Dict[str, object]:
    out = {}
    for split, g in t.groupby("split"):
        d = {}
        for c in [c for c in t.columns if c[:2] in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "V1")]:
            lv = {}
            for v, h in g.groupby(c):
                if v == "":
                    continue
                lv[str(v)] = {"studies": int(len(h)), "patients": int(h["subject_id"].nunique())}
            d[c] = lv
        out[split] = d
    return out


def cmd_subgroups(args) -> int:
    t = build_subgroup_table()
    SUBGROUP_TABLE.parent.mkdir(parents=True, exist_ok=True)
    t.drop(columns=[]).to_csv(SUBGROUP_TABLE, index=False)
    cov = {}
    for split, g in t.groupby("split"):
        cov[split] = {"studies": int(len(g)), "studies_joined": int(g["mimic_iv_joined"].sum()),
                      "patients": int(g["subject_id"].nunique()),
                      "patients_joined": int(g.loc[g["mimic_iv_joined"], "subject_id"].nunique()),
                      "age_missing_studies": int((g["S8_age_band"] == "missing").sum())}
    out = {"table": {"path": str(SUBGROUP_TABLE.relative_to(REPO)), "sha256": sha256_file(SUBGROUP_TABLE),
                     "rows": int(len(t)), "git_ignored": True},
           "sources": {"manifest_sha256": sha256_file(MANIFEST), "metadata_sha256": sha256_file(METADATA),
                       "mscxr_holdout_sha256": sha256_file(MSCXR), "mimic_iv_patients_sha256": sha256_file(PATIENTS),
                       "mimic_iv_version": "3.1"},
           "definitions": {"S1": "PA vs AP (AP AXIAL etc. pooled into AP)",
                           "S2": "within AP: PerformedProcedureStepDescription contains 'PORT' (portable) vs not; "
                                 "missing/placeholder description excluded",
                           "S3": "study_has_lateral", "S4": "any pathology label (not NF, not SD) = abnormal; "
                           "No Finding only = normal; neither excluded",
                           "S5": "subject in MS-CXR holdout list", "S6": "report_target_source not in {both, findings, impression} (fallback, last_paragraph)",
                           "S7": "MIMIC-IV patients.gender", "S8": "anchor_age + StudyDate year - anchor_year, capped 91; "
                           "bands <60, 60-74, >=75", "V1": "val split_source"},
           "sizes": subgroup_sizes(t), "mimic_iv_coverage": cov,
           "code": code_hashes("scripts/exp7_build.py")}
    write_json(OUT / "subgroups.json", out)
    print(json.dumps({"coverage": cov, "test_sizes": {k: {kk: vv["studies"] for kk, vv in v.items()}
                                                      for k, v in out["sizes"]["test"].items()}}))
    return 0


# ------------------------------------------------------------------ SSIM levels
_IMGS: List[np.ndarray] = []
_IDS: List[str] = []


def _init_pool(paths, ids):
    from xraybench.perturbations import load_stored_gray

    global _IMGS, _IDS
    _IMGS = [load_stored_gray(p) for p in paths]
    _IDS = list(ids)


def _chunk_ssim(job):
    from xraybench import exp7_corruptions as C

    lo, hi, family, param, level = job
    return [C.ssim(_IMGS[i], C.corrupt(_IMGS[i], family, param, study_id=_IDS[i], level=level)) for i in range(lo, hi)]


def audit_val_paths(limit=None):
    ids = pd.read_csv(AUDIT_VAL, dtype={"study_id": str})["study_id"].tolist()
    man = pd.read_csv(MANIFEST, usecols=["study_id", "relative_image_path", "split"], dtype={"study_id": str})
    man = man[man["split"] == "val"].set_index("study_id")
    ids = ids[:limit] if limit else ids
    return ids, [str(IMAGE_ROOT / man.loc[s, "relative_image_path"]) for s in ids]


def cmd_ssim_levels(args) -> int:
    from xraybench import exp7_corruptions as C

    t0 = time.time()
    ids, paths = audit_val_paths(args.limit)
    n = len(ids)
    w = args.workers
    bounds = [(i * n // w, (i + 1) * n // w) for i in range(w)]
    with ProcessPoolExecutor(w, initializer=_init_pool, initargs=(paths, ids)) as ex:
        def mean_ssim(family, param, level):
            vals = [v for part in ex.map(_chunk_ssim, [(lo, hi, family, param, level) for lo, hi in bounds]) for v in part]
            return float(np.mean(vals)), float(np.percentile(vals, 5)), float(np.percentile(vals, 95))

        test_levels, val_levels = {}, {}
        for fam in C.SSIM_FAMILIES:
            test_levels[fam] = []
            for k, target in enumerate(C.SSIM_TARGETS, start=1):
                r = C.bisect_level(lambda p, f=fam, lv=f"L{k}": mean_ssim(f, p, lv)[0], fam, target)
                m, p5, p95 = mean_ssim(fam, r["param"], f"L{k}")
                test_levels[fam].append({"level": k, "target_ssim": target, **r, "ssim_p5": p5, "ssim_p95": p95})
                print(f"[ssim] {fam} L{k}: param {r['param']:.4g} ssim {r['ssim']:.4f} reachable {r['reachable']}",
                      flush=True)
            val_levels[fam] = []
            for k, target in enumerate(C.VAL_SSIM_TARGETS, start=1):
                if target in C.SSIM_TARGETS:
                    src = test_levels[fam][C.SSIM_TARGETS.index(target)]
                    val_levels[fam].append({"level": f"v{k}", "target_ssim": target, "param": src["param"],
                                            "ssim": src["ssim"], "reachable": src["reachable"],
                                            "same_as_test_level": src["level"]})
                    continue
                r = C.bisect_level(lambda p, f=fam, lv=f"v{k}": mean_ssim(f, p, lv)[0], fam, target)
                val_levels[fam].append({"level": f"v{k}", "target_ssim": target, **r})
        rot_test = [{"level": k, "param": d, "ssim": mean_ssim("R6", d, f"L{k}")[0]}
                    for k, d in enumerate(C.ROTATION_LEVELS, start=1)]
        rot_val = [{"level": f"v{k}", "param": d,
                    **({"same_as_test_level": C.ROTATION_LEVELS.index(d) + 1} if d in C.ROTATION_LEVELS else
                       {"ssim": mean_ssim("R6", d, f"v{k}")[0]})} for k, d in enumerate(C.VAL_ROTATION_LEVELS, start=1)]
    test_levels["R6"], val_levels["R6"] = rot_test, rot_val
    out = {"selection": "model-free: mean SSIM to the original on audit_val (D7); bisection; no model output",
           "audit_val": {"n": n, "sha256": sha256_file(AUDIT_VAL)}, "ssim": "skimage structural_similarity, "
           "data_range 255, 7x7 window, on the stored image (PIL decode)",
           "families": C.FAMILY_NAMES, "param_units": {"R1": "sigma (grey levels)", "R2": "sigma (px)",
                                                     "R3": "JPEG quality", "R4": "long side (px)",
                                                     "R5": "|log gamma| (sign seeded)", "R6": "degrees (sign seeded)"},
           "test_levels": test_levels, "val_sweep_levels": val_levels,
           "seeding": "perturbations.rng_for(20261015, 'exp7', family, study_id, level)",
           "code": code_hashes("xraybench/exp7_corruptions.py", "scripts/exp7_build.py"),
           "runtime_seconds": round(time.time() - t0, 1)}
    write_json(OUT / ("robustness_levels.json" if not args.limit else "robustness_levels_smoke.json"), out)
    return 0


# ------------------------------------------------------------------ R-val manifest
def cmd_rval_manifest(args) -> int:
    lv = json.loads((OUT / "robustness_levels.json").read_text())["val_sweep_levels"]
    a = pd.read_csv(AUDIT_VAL, dtype=str)
    rows = []
    for fam, levels in lv.items():
        for L in levels:
            for sid, sub in zip(a["study_id"], a["subject_id"]):
                # seed level tag = the frozen test level tag where the val level coincides with it
                tag = f"L{L['same_as_test_level']}" if "same_as_test_level" in L else L["level"]
                rows.append({"key": f"corrupt|{fam}|{L['level']}|{sid}", "kind": "corrupt", "study_id": sid,
                             "subject_id": sub, "ok": "1",
                             "params_json": json.dumps({"family": fam, "param": float(L["param"]), "level": tag,
                                                        "val_level": L["level"]})})
    df = pd.DataFrame(rows)
    RVAL_REALISED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RVAL_REALISED, index=False)
    a[["study_id"]].to_csv(RVAL_REALISED.parent / "studies.csv", index=False)
    write_json(OUT / "rval_manifest.json", {"rows": len(df), "families": sorted(lv), "levels_per_family": 5,
                                            "studies": int(len(a)), "sha256": sha256_file(RVAL_REALISED),
                                            "path": str(RVAL_REALISED.relative_to(REPO)) + " (git-ignored)"})
    print(json.dumps({"rows": len(df)}))
    return 0


AUDIT_TEST = REPO / "experiments" / "experiment3" / "audit_sets" / "audit_test.csv"
RTEST_DIR = RUNS / "robustness" / "test"


def cmd_rtest_manifest(args) -> int:
    """Frozen robustness test conditions (DESIGN.md 5): audit_test x R1-R6 x the 3 frozen levels = 18 conditions,
    and the LLaVA-Rad reduced subset (R1, R2, R4 x levels 2, 3 on whole patients chosen by SHA-256 order of the
    subject id until >= 300 studies). Reads only the audit_test id list (no image, label or model output)."""
    lv = json.loads((OUT / "robustness_levels.json").read_text())["test_levels"]
    a = pd.read_csv(AUDIT_TEST, dtype=str)
    rows = []
    for fam, levels in lv.items():
        for L in levels:
            for sid, sub in zip(a["study_id"], a["subject_id"]):
                rows.append({"key": f"corrupt|{fam}|L{L['level']}|{sid}", "kind": "corrupt", "study_id": sid,
                             "subject_id": sub, "ok": "1",
                             "params_json": json.dumps({"family": fam, "param": float(L["param"]), "level": f"L{L['level']}",
                                                        "val_level": f"L{L['level']}"})})
    df = pd.DataFrame(rows)
    RTEST_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RTEST_DIR / "rtest.realised.csv", index=False)
    a[["study_id"]].to_csv(RTEST_DIR / "studies.csv", index=False)
    order = sorted(a["subject_id"].unique(), key=lambda s: hashlib.sha256(f"exp7-rext|{s}".encode()).hexdigest())
    chosen, n = [], 0
    per = a["subject_id"].value_counts()
    for s in order:
        if n >= 300:
            break
        chosen.append(s)
        n += int(per[s])
    sub = a[a["subject_id"].isin(chosen)]
    ext = df[df["study_id"].isin(set(sub["study_id"])) & df["params_json"].map(
        lambda p: json.loads(p)["family"] in ("R1", "R2", "R4") and json.loads(p)["level"] in ("L2", "L3"))]
    ext.to_csv(RTEST_DIR / "rext.realised.csv", index=False)
    write_json(OUT / "rtest_manifest.json", {
        "audit_test": {"sha256": sha256_file(AUDIT_TEST), "studies": int(len(a)), "patients": int(a["subject_id"].nunique())},
        "conditions": 18, "rows": int(len(df)), "sha256": sha256_file(RTEST_DIR / "rtest.realised.csv"),
        "rext": {"rule": "whole patients by sha256('exp7-rext|'+subject_id) order until >= 300 studies; R1,R2,R4 x L2,L3",
                 "patients": len(chosen), "studies": int(len(sub)), "rows": int(len(ext)),
                 "sha256": sha256_file(RTEST_DIR / "rext.realised.csv")},
        "paths": "experiments/experiment7/runs/robustness/test/ (git-ignored)"})
    print(json.dumps({"rows": len(df), "rext_studies": int(len(sub)), "rext_rows": int(len(ext))}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("iu-build")
    a.add_argument("--workers", type=int, default=8)
    b = sub.add_parser("iu-labels")
    b.add_argument("--labels", type=Path, default=IU_RUN / "chexbert_reference.csv")
    sub.add_parser("contamination")
    sub.add_parser("subgroups")
    s = sub.add_parser("ssim-levels")
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--limit", type=int, default=None, help="smoke only")
    sub.add_parser("rval-manifest")
    sub.add_parser("vindr-labels")
    sub.add_parser("chexpert-build")
    sub.add_parser("chexpert-labels")
    sub.add_parser("chexpert-valid-build")
    sub.add_parser("rtest-manifest")
    v = sub.add_parser("vindr-build")
    v.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    return {"iu-build": cmd_iu_build, "iu-labels": cmd_iu_labels, "contamination": cmd_contamination,
            "subgroups": cmd_subgroups, "ssim-levels": cmd_ssim_levels, "rval-manifest": cmd_rval_manifest,
            "vindr-labels": cmd_vindr_labels, "vindr-build": cmd_vindr_build,
            "chexpert-build": cmd_chexpert_build,
            "chexpert-labels": cmd_chexpert_labels,
            "chexpert-valid-build": cmd_chexpert_valid_build,
            "rtest-manifest": cmd_rtest_manifest}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
