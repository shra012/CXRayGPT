"""Shared synthetic fixtures for the Experiment 2 Phase 2-5 tests (no MIMIC data, CPU only).

* :func:`make_cohort` writes a synthetic locked-cohort manifest (random JPEGs, synthetic
  report text), a generator subset with 5 patient folds, a val selection subset and a
  ``checksums.sha256`` for them.
* :func:`make_feature_caches` writes random Q-Former / ViT feature caches in the real format.
* :func:`make_tiny_llm` saves a tiny random LLaMA (2 layers, hidden 64) with the real
  Vicuna_Radiology tokenizer files (only the tokenizer is read from the local model folder).
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
VICUNA_DIR = REPO / "Vicuna_Radiology_fp16"
TOKENIZER_FILES = ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json")
SYNTHETIC_REPORTS = (
    "The lungs are clear. No pleural effusion or pneumothorax.",
    "Mild cardiomegaly. Small left pleural effusion.",
    "Support devices in place. Bibasilar atelectasis.",
    "No acute cardiopulmonary process.",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def have_tokenizer() -> bool:
    return all((VICUNA_DIR / f).exists() for f in TOKENIZER_FILES)


def make_cohort(root: Path, n_train_patients: int = 12, n_gen_patients: int = 10, n_val_patients: int = 4,
                n_test_patients: int = 2, studies_per_patient: int = 2, seed: int = 0) -> Dict[str, object]:
    import cv2

    from xraybench import LABEL_COLUMNS

    rng = np.random.default_rng(seed)
    root = Path(root)
    image_root = root / "images"
    rows, k = [], 0
    for split, n_pat in (("train", n_train_patients), ("val", n_val_patients), ("test", n_test_patients)):
        for p in range(n_pat):
            subject = f"1{len(set(r['subject_id'] for r in rows)):07d}"
            for _ in range(studies_per_patient):
                study = f"5{k:07d}"
                rel = f"files/p10/p{subject}/s{study}/img{k}.jpg"
                path = image_root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                h, w = int(rng.integers(60, 90)), int(rng.integers(60, 90))
                cv2.imwrite(str(path), rng.integers(0, 256, size=(h, w), dtype=np.uint8))
                row = {"subject_id": subject, "study_id": study, "dicom_id": f"img{k}", "split": split,
                       "relative_image_path": rel, "view_position": "PA" if k % 2 else "AP",
                       "split_source": "official" if k % 3 else "carveout",
                       "report_target": SYNTHETIC_REPORTS[k % len(SYNTHETIC_REPORTS)]}
                for j, col in enumerate(LABEL_COLUMNS):
                    row[col] = int(rng.random() < 0.35) if j != 8 else int(k % 4 == 3)
                rows.append(row)
                k += 1
    frame = pd.DataFrame(rows)
    for split in ("train", "val", "test"):        # every label has a positive and a negative per split
        idx = frame.index[frame["split"] == split]
        for j, col in enumerate(LABEL_COLUMNS):
            frame.loc[idx[j % len(idx)], col] = 1
            frame.loc[idx[(j + 1) % len(idx)], col] = 0
    manifest = root / "manifest.csv"
    frame.to_csv(manifest, index=False)
    train = frame[frame["split"] == "train"]
    gen_patients = sorted(train["subject_id"].unique())[:n_gen_patients]
    gen = train[train["subject_id"].isin(gen_patients)][["study_id", "subject_id"]].copy()
    fold_of = {s: 1 + i % 5 for i, s in enumerate(gen_patients)}
    gen["patient_order_rank"] = gen["subject_id"].map({s: i for i, s in enumerate(gen_patients)})
    gen["cv_fold"] = gen["subject_id"].map(fold_of)
    subsets = root / "subsets"
    subsets.mkdir()
    gen.to_csv(subsets / "generator_train_40pct.csv", index=False)
    val = frame[frame["split"] == "val"]
    vsub = val[val["subject_id"].isin(sorted(val["subject_id"].unique())[:3])][["study_id", "subject_id", "split_source"]]
    vsub.to_csv(subsets / "val_selection_subset.csv", index=False)
    (subsets / "checksums.sha256").write_text(
        "".join(f"{sha256(subsets / n)}  {n}\n" for n in ("generator_train_40pct.csv", "val_selection_subset.csv")))
    return {"root": root, "manifest": manifest, "manifest_sha": sha256(manifest), "image_root": image_root,
            "frame": frame, "generator_csv": subsets / "generator_train_40pct.csv",
            "val_subset_csv": subsets / "val_selection_subset.csv", "checksums": subsets / "checksums.sha256"}


def make_feature_caches(cache_root: Path, frame: pd.DataFrame, manifest_sha: str, *, kinds=("qformer",),
                        splits=("train", "val"), transform: str = "blip2_eval_224", precision: str = "fp16",
                        seed: int = 0, subset_name: Optional[str] = None,
                        study_ids: Optional[Sequence[str]] = None) -> Dict[str, Path]:
    from xraybench import visual_features as vf

    rng = np.random.default_rng(seed)
    out = {}
    for split in splits:
        rows = frame[frame["split"] == split]
        if study_ids is not None:
            rows = rows[rows["study_id"].astype(str).isin(set(map(str, study_ids)))]
        d = vf.split_dir(cache_root, vf.cache_tag(manifest_sha, transform, precision), split, subset_name,
                         with_vit="vit" in kinds)
        cfg = {"split": split, "subset": subset_name, "transform": transform, "precision": precision,
               "manifest_sha256": manifest_sha}
        w = vf.FeatureCacheWriter(d, rows["study_id"].astype(str).tolist(), rows["subject_id"].astype(str).tolist(),
                                  kinds=kinds, config=cfg)
        n = len(rows)
        feats = {k: rng.standard_normal((n, *vf.KINDS[k])).astype(np.float16) for k in kinds}
        w.write(np.arange(n), feats)
        w.commit(np.arange(n))
        w.finalize()
        out[split] = d
    return out


def make_tiny_llm(root: Path, *, hidden: int = 64, layers: int = 2, seed: int = 0) -> Path:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=32000, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048,
                      bos_token_id=1, eos_token_id=2, pad_token_id=0, rms_norm_eps=1e-6)
    model = LlamaForCausalLM(cfg)
    out = Path(root) / "tiny_llama"
    model.save_pretrained(out, safe_serialization=True)
    for f in TOKENIZER_FILES:
        shutil.copyfile(VICUNA_DIR / f, out / f)
    return out


def write_label_set(directory: Path, frame: pd.DataFrame, generator: pd.DataFrame, seed: int,
                    val_ids: Optional[List[str]] = None, rng_seed: int = 1) -> Path:
    """A synthetic C4-lab label set in the real format (crossfit_train + val + manifest)."""
    from xraybench.cached_classifiers import PRED_COLUMNS, label_frame, write_label_manifest

    rng = np.random.default_rng(rng_seed)
    directory = Path(directory)
    directory.mkdir(parents=True)
    g = generator.astype({"study_id": str, "subject_id": str})
    b = (rng.random((len(g), len(PRED_COLUMNS))) < 0.3).astype(int)
    cf = label_frame(g["study_id"].tolist(), b)
    cf.insert(1, "subject_id", g["subject_id"].tolist())
    cf.insert(2, "cv_fold", g["cv_fold"].astype(int).tolist())
    cf.insert(3, "source_fold_model", g["cv_fold"].astype(int).tolist())
    cf.to_csv(directory / "crossfit_train_labels.csv", index=False)
    val_ids = val_ids if val_ids is not None else frame.loc[frame["split"] == "val", "study_id"].astype(str).tolist()
    vb_ = (rng.random((len(val_ids), len(PRED_COLUMNS))) < 0.3).astype(int)
    label_frame(val_ids, vb_).to_csv(directory / "val_labels.csv", index=False)
    write_label_manifest(directory, seed=seed, files={"crossfit_train": directory / "crossfit_train_labels.csv",
                                                      "val": directory / "val_labels.csv"},
                         sources={"synthetic": True}, checks={})
    return directory
