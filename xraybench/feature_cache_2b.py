"""Experiment 2b step 2: memory-mapped caches of frozen encoder tokens (RAD-DINO, C2-comp, BiomedCLIP-CXR).

Same on-disk layout and resume/commit rules as :mod:`xraybench.visual_features` (the Exp 2
EVA/Q-Former cache), but the token shape of each kind comes from :data:`SOURCES` (or the
cache's own ``meta.json``) instead of the fixed Exp 2 ``KINDS`` table, which is left untouched::

    <cache_root>/<tag>/<split>[__<subset>]/
        meta.json          configuration (encoder, weights sha256, preprocessing), shapes, ``complete``
        index.csv          row, study_id, subject_id  (row order = locked-manifest order)
        <kind>.f16         float16 memmap (N, n_tokens, dim)
        done.u8            uint8 memmap (N,)  per-row completion mask (resume)
        checksums.sha256   hashes of the arrays and index (written last)

``tag = exp2bvis_<manifest_sha[:12]>_<transform_tag>_<precision>``. Train/val live under
``data/cache/exp2b_visual`` (git-ignored). **Step 2 makes no test access** (STEP2_DESIGN_DRAFT
section 0): :class:`ArrayCache` refuses ``split='test'`` unless ``allow_test=True``, and no
step-2 script passes it. A test cache would need its own pre-registration and the logged
``xraybench`` guard path.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import REPO_ROOT
from .visual_features import FeatureCacheError, _rel, _sha256, check_split, study_ids_digest

DEFAULT_CACHE_ROOT = REPO_ROOT / "data" / "cache" / "exp2b_visual"
CACHE_FORMAT_VERSION = 1

# Token sources of step 2 (STEP2_DESIGN_DRAFT sections 1 and 4). ``qformer`` is the Exp 2 EVA
# cache (read through xraybench.visual_features, never written here).
SOURCES: Dict[str, Dict[str, object]] = {
    "qformer": {"shape": (32, 768), "transform_tag": None,
                "what": "Exp 2 EVA ViT-g -> BLIP-2 Q-Former, 32 query tokens (existing cache, read only)"},
    "raddino": {"shape": (145, 768), "transform_tag": "raddino518_pool12cls",
                "what": "RAD-DINO last_hidden_state at 518 px: CLS + adaptive-avg-pooled 12x12 of the 37x37 patch grid"},
    "biomedclipcxr": {"shape": (145, 768), "transform_tag": "bclipcxr518_l2pool12cls",
                      "what": "BiomedCLIP-CXR trunk layer -2 at 518 px: CLS + adaptive-avg-pooled 12x12 patches"},
    "c2comp": {"shape": (49, 768), "transform_tag": "c2comp224_s4",
               "what": "C2-comp ConvNeXt-T stage-4 map 7x7x768 (pre-head), P2 letterbox 224 px, row-major"},
}


def val_strata(manifest_path, expected_sha256: Optional[str] = None) -> Dict[str, str]:
    """{study_id: split_source} for the **val** rows ('official' = official-validate stratum,
    otherwise the 5% train carve-out). The manifest hash is verified first; only the ID / split /
    split_source columns are read (``xraybench.data.load_manifest`` does not expose split_source)."""
    from .data import verify_manifest

    verify_manifest(manifest_path, expected_sha256)
    df = pd.read_csv(manifest_path, usecols=["study_id", "split", "split_source"], dtype=str)
    val = df[df["split"] == "val"]
    if val["study_id"].duplicated().any():
        raise ValueError("duplicate val study_id in manifest")
    return dict(zip(val["study_id"], val["split_source"]))


def source_shape(source: str) -> Tuple[int, int]:
    if source not in SOURCES:
        raise ValueError(f"unknown token source {source!r}; choose from {sorted(SOURCES)}")
    return tuple(SOURCES[source]["shape"])  # type: ignore[return-value]


def cache_tag(manifest_sha: str, transform_tag: str, precision: str) -> str:
    return f"exp2bvis_{manifest_sha[:12]}_{transform_tag}_{precision}"


def transform_tag_for(source: str, checkpoint_sha256: Optional[str] = None) -> str:
    """Tag of a source; C2-comp tags carry the checkpoint hash prefix (one cache per model)."""
    base = SOURCES[source]["transform_tag"]
    if base is None:
        raise ValueError(f"{source} is not a step-2 cache source")
    if source == "c2comp":
        if not checkpoint_sha256:
            raise ValueError("c2comp caches are tied to one checkpoint: pass its sha256")
        return f"{base}_{checkpoint_sha256[:12]}"
    return str(base)


def split_dir(cache_root, tag: str, split: str, subset_name: Optional[str] = None) -> Path:
    name = split if not subset_name else f"{split}__{subset_name}"
    return Path(cache_root) / tag / name


class ArrayCacheWriter:
    """Create or resume a cache directory; rows are written by index, then marked done."""

    def __init__(self, directory, study_ids: Sequence[str], subject_ids: Sequence[str], *,
                 shapes: Mapping[str, Sequence[int]], config: Dict[str, object]):
        self.dir = Path(directory)
        self.shapes = {k: tuple(int(x) for x in v) for k, v in shapes.items()}
        if not self.shapes:
            raise ValueError("at least one kind is required")
        self.kinds = tuple(self.shapes)
        split = config.get("split")
        if split == "test":
            raise FeatureCacheError("step-2 caches are train/val only (no test access in step 2)")
        self.n = len(study_ids)
        self.study_ids = [str(s) for s in study_ids]
        digest = study_ids_digest(self.study_ids)
        meta_path = self.dir / "meta.json"
        fresh = not meta_path.exists()
        cfg_json = json.loads(json.dumps(config, default=str))
        if not fresh:
            meta = json.loads(meta_path.read_text())
            if meta.get("complete"):
                raise FeatureCacheError(f"{self.dir} is already complete; refusing to overwrite")
            expected = {"study_ids_sha256": digest, "kinds": list(self.kinds),
                        "shapes": {k: [self.n, *v] for k, v in self.shapes.items()}, "config": cfg_json}
            for key, want in expected.items():
                if json.loads(json.dumps(meta.get(key))) != json.loads(json.dumps(want)):
                    raise FeatureCacheError(f"cannot resume {self.dir}: {key} differs from the existing partial cache")
            self.meta = meta
        else:
            self.dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"row": np.arange(self.n), "study_id": self.study_ids,
                          "subject_id": [str(s) for s in subject_ids]}).to_csv(self.dir / "index.csv", index=False)
            self.meta = {"format_version": CACHE_FORMAT_VERSION, "rows": self.n, "kinds": list(self.kinds),
                         "shapes": {k: [self.n, *v] for k, v in self.shapes.items()}, "dtype": "float16",
                         "study_ids_sha256": digest, "config": cfg_json, "complete": False}
            meta_path.write_text(json.dumps(self.meta, indent=2))
        mode = "w+" if fresh else "r+"
        self.arrays = {k: np.memmap(self.dir / f"{k}.f16", dtype=np.float16, mode=mode, shape=(self.n, *v))
                       for k, v in self.shapes.items()}
        self.done = np.memmap(self.dir / "done.u8", dtype=np.uint8, mode=mode, shape=(self.n,))
        if fresh:
            self.done[:] = 0
            self.done.flush()

    def pending_rows(self) -> np.ndarray:
        return np.flatnonzero(np.asarray(self.done) == 0)

    def write(self, rows: Sequence[int], features: Mapping[str, np.ndarray]) -> None:
        rows = np.asarray(rows, dtype=np.int64)
        for k in self.kinds:
            arr = np.asarray(features[k])
            if arr.shape != (len(rows), *self.shapes[k]):
                raise FeatureCacheError(f"{k}: expected shape {(len(rows), *self.shapes[k])}, got {arr.shape}")
            a16 = arr.astype(np.float16)
            if not np.isfinite(a16.astype(np.float32)).all():
                raise FeatureCacheError(f"{k}: non-finite features (after the fp16 cast)")
            self.arrays[k][rows] = a16

    def commit(self, rows: Sequence[int]) -> None:
        for a in self.arrays.values():
            a.flush()
        self.done[np.asarray(rows, dtype=np.int64)] = 1
        self.done.flush()

    def finalize(self, extra: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        if len(self.pending_rows()):
            raise FeatureCacheError(f"{len(self.pending_rows())} rows are not written yet")
        for a in self.arrays.values():
            a.flush()
        files = ["index.csv"] + [f"{k}.f16" for k in self.kinds]
        hashes = {f: _sha256(self.dir / f) for f in files}
        (self.dir / "checksums.sha256").write_text("".join(f"{h}  {f}\n" for f, h in hashes.items()))
        self.meta.update({"complete": True, "sha256": hashes, **(extra or {})})
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str))
        return self.meta


class ArrayCache:
    """Read-only view of a complete step-2 cache directory (duck-types ``visual_features.FeatureCache``)."""

    def __init__(self, directory, *, split: str, allow_test: bool = False, verify_sha: bool = False,
                 expected_config: Optional[Dict[str, object]] = None):
        check_split(split, allow_test)
        self.dir = Path(directory)
        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise FeatureCacheError(f"no feature cache at {self.dir}")
        self.meta = json.loads(meta_path.read_text())
        if not self.meta.get("complete"):
            raise FeatureCacheError(f"feature cache {self.dir} is incomplete (resume exp2b_cache_features.py)")
        cfg = self.meta.get("config", {})
        if cfg.get("split") != split:
            raise FeatureCacheError(f"{self.dir} holds split {cfg.get('split')!r}, not {split!r}")
        for k, v in (expected_config or {}).items():
            if cfg.get(k) != v:
                raise FeatureCacheError(f"feature cache config {k!r} = {cfg.get(k)!r}, expected {v!r}")
        index = pd.read_csv(self.dir / "index.csv", dtype={"study_id": "string", "subject_id": "string"})
        self.study_ids: List[str] = index["study_id"].tolist()
        self.subject_ids: List[str] = index["subject_id"].tolist()
        if study_ids_digest(self.study_ids) != self.meta["study_ids_sha256"]:
            raise FeatureCacheError("index.csv does not match the recorded study-id digest")
        self.row_of = {s: i for i, s in enumerate(self.study_ids)}
        self.split = split
        if verify_sha:
            for f, h in self.meta["sha256"].items():
                if _sha256(self.dir / f) != h:
                    raise FeatureCacheError(f"sha256 mismatch for {self.dir / f}")
        self._arrays: Dict[str, np.memmap] = {}

    @property
    def kinds(self) -> List[str]:
        return list(self.meta["kinds"])

    def shape(self, kind: str) -> Tuple[int, ...]:
        return tuple(self.meta["shapes"][kind][1:])

    def __len__(self) -> int:
        return len(self.study_ids)

    def array(self, kind: str) -> np.memmap:
        if kind not in self.kinds:
            raise FeatureCacheError(f"{self.dir} has no {kind!r} features (kinds {self.kinds})")
        if kind not in self._arrays:
            self._arrays[kind] = np.memmap(self.dir / f"{kind}.f16", dtype=np.float16, mode="r",
                                           shape=(len(self), *self.shape(kind)))
        return self._arrays[kind]

    def rows_for(self, study_ids: Sequence[str]) -> np.ndarray:
        try:
            return np.asarray([self.row_of[str(s)] for s in study_ids], dtype=np.int64)
        except KeyError as exc:
            raise FeatureCacheError(f"study {exc.args[0]} is not in the {self.split} feature cache {self.dir}") from None

    def get(self, study_ids: Sequence[str], kind: str) -> np.ndarray:
        return np.asarray(self.array(kind)[self.rows_for(study_ids)])

    def describe(self) -> Dict[str, object]:
        cfg = self.meta.get("config", {})
        return {"dir": _rel(self.dir), "split": self.split, "rows": len(self), "kinds": self.kinds,
                "shapes": self.meta.get("shapes"), "study_ids_sha256": self.meta["study_ids_sha256"],
                "sha256": self.meta.get("sha256"),
                "config": {k: cfg.get(k) for k in ("source", "transform_tag", "precision", "manifest_sha256", "subset",
                                                   "weights_sha256", "checkpoint_sha256")}}


def locate(split: str, source: str, needed_ids: Iterable[str], *, manifest_sha: str, precision: str = "fp16",
           cache_root=None, checkpoint_sha256: Optional[str] = None,
           subset_names: Sequence[Optional[str]] = (None, "generator_train_40pct")) -> ArrayCache:
    """First complete cache of ``split`` / ``source`` that holds every needed study (train/val only)."""
    if split not in ("train", "val"):
        raise FeatureCacheError("step-2 caches are train/val only (no test access in step 2)")
    root = Path(cache_root) if cache_root is not None else DEFAULT_CACHE_ROOT
    tag = cache_tag(manifest_sha, transform_tag_for(source, checkpoint_sha256), precision)
    needed = [str(s) for s in needed_ids]
    errors = []
    for name in subset_names:
        d = split_dir(root, tag, split, name)
        try:
            cache = ArrayCache(d, split=split, expected_config={"source": source, "manifest_sha256": manifest_sha,
                                                                "precision": precision})
        except FeatureCacheError as exc:
            errors.append(str(exc))
            continue
        missing = sum(1 for s in needed if s not in cache.row_of)
        if missing:
            errors.append(f"{d}: lacks {missing} needed studies")
            continue
        if cache.shape(source) != source_shape(source):
            errors.append(f"{d}: shape {cache.shape(source)} != {source_shape(source)}")
            continue
        return cache
    raise FeatureCacheError(f"no usable {split}/{source} cache: " + "; ".join(errors))
