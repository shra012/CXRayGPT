"""Memory-mapped cache of frozen visual features (Q-Former outputs, optional ViT tokens).

Layout (``data/cache/`` is git-ignored; nothing here leaves the machine)::

    <cache_root>/<tag>/<split>[__<subset>][__vit]/
        meta.json          configuration, weights/code hashes, shapes, ``complete`` flag
        index.csv          row, study_id, subject_id  (row order = locked-manifest order)
        qformer.f16        float16 memmap (N, 32, 768)      Q-Former last hidden state
        vit.f16            float16 memmap (N, 257, 1408)    ln_vision(ViT) tokens (optional, C5)
        done.u8            uint8 memmap (N,)  per-row completion mask (resume)
        checksums.sha256   sha256sum-format hashes of the arrays and index (written last)

``tag = exp2vis_<manifest_sha[:12]>_<transform>_<precision>``. Train/val live under
``data/cache/exp2_visual``; the **test** cache lives under a separate root
(``data/cache/exp2_visual_test``) and is created only in Phase 7 (DESIGN.md section 9.2),
behind the ``xraybench`` test guard. :class:`FeatureCache` refuses ``split='test'`` unless
``allow_test=True``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import REPO_ROOT, SPLITS

DEFAULT_CACHE_ROOT = REPO_ROOT / "data" / "cache" / "exp2_visual"
DEFAULT_TEST_CACHE_ROOT = REPO_ROOT / "data" / "cache" / "exp2_visual_test"
CACHE_FORMAT_VERSION = 1
KINDS = {"qformer": (32, 768), "vit": (257, 1408)}


class FeatureCacheError(RuntimeError):
    pass


def check_split(split: str, allow_test: bool) -> None:
    # same rule as xraybench.data.check_split_access, without importing the image stack
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "test" and allow_test is not True:
        from .data import SplitAccessError  # noqa: WPS433 (lazy; cv2 optional)

        raise SplitAccessError("test features are locked: pass allow_test=True only from the logged "
                               "Phase-7 inference path (xraybench guard_split_access)")


def cache_tag(manifest_sha: str, transform: str, precision: str) -> str:
    return f"exp2vis_{manifest_sha[:12]}_{transform}_{precision}"


def split_dir(cache_root, tag: str, split: str, subset_name: Optional[str] = None, with_vit: bool = False) -> Path:
    """``<split>[__<subset>][__vit]``: caches holding ViT tokens get their own directory, so a
    later ViT-token build never collides with the (smaller) Q-Former-only cache of a split."""
    name = split if not subset_name else f"{split}__{subset_name}"
    return Path(cache_root) / tag / (f"{name}__vit" if with_vit else name)


def study_ids_digest(study_ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(str(s) for s in study_ids).encode()).hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


class FeatureCacheWriter:
    """Create or resume a cache directory; rows are written by index, then marked done."""

    def __init__(self, directory, study_ids: Sequence[str], subject_ids: Sequence[str], *, kinds: Iterable[str],
                 config: Dict[str, object]):
        self.dir = Path(directory)
        self.kinds = tuple(kinds)
        for k in self.kinds:
            if k not in KINDS:
                raise ValueError(f"unknown feature kind {k!r}")
        self.n = len(study_ids)
        self.study_ids = [str(s) for s in study_ids]
        digest = study_ids_digest(self.study_ids)
        meta_path = self.dir / "meta.json"
        fresh = not meta_path.exists()
        if not fresh:
            meta = json.loads(meta_path.read_text())
            if meta.get("complete"):
                raise FeatureCacheError(f"{self.dir} is already complete; refusing to overwrite")
            for key in ("study_ids_sha256", "kinds", "config"):
                expected = {"study_ids_sha256": digest, "kinds": list(self.kinds), "config": config}[key]
                if json.loads(json.dumps(meta.get(key))) != json.loads(json.dumps(expected, default=str)):
                    raise FeatureCacheError(f"cannot resume {self.dir}: {key} differs from the existing partial cache")
            self.meta = meta
        else:
            self.dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"row": np.arange(self.n), "study_id": self.study_ids,
                          "subject_id": [str(s) for s in subject_ids]}).to_csv(self.dir / "index.csv", index=False)
            self.meta = {"format_version": CACHE_FORMAT_VERSION, "rows": self.n, "kinds": list(self.kinds),
                         "shapes": {k: [self.n, *KINDS[k]] for k in self.kinds}, "dtype": "float16",
                         "study_ids_sha256": digest, "config": json.loads(json.dumps(config, default=str)),
                         "complete": False}
            meta_path.write_text(json.dumps(self.meta, indent=2))
        mode = "w+" if fresh else "r+"
        self.arrays = {k: np.memmap(self.dir / f"{k}.f16", dtype=np.float16, mode=mode, shape=(self.n, *KINDS[k]))
                       for k in self.kinds}
        self.done = np.memmap(self.dir / "done.u8", dtype=np.uint8, mode=mode, shape=(self.n,))
        if fresh:
            self.done[:] = 0
            self.done.flush()

    def pending_rows(self) -> np.ndarray:
        return np.flatnonzero(np.asarray(self.done) == 0)

    def write(self, rows: Sequence[int], features: Dict[str, np.ndarray]) -> None:
        rows = np.asarray(rows, dtype=np.int64)
        for k in self.kinds:
            arr = np.asarray(features[k])
            if arr.shape != (len(rows), *KINDS[k]):
                raise FeatureCacheError(f"{k}: expected shape {(len(rows), *KINDS[k])}, got {arr.shape}")
            if not np.isfinite(arr.astype(np.float32)).all():
                raise FeatureCacheError(f"{k}: non-finite features")
            self.arrays[k][rows] = arr.astype(np.float16)

    def commit(self, rows: Sequence[int]) -> None:
        """Flush data first, then mark rows done (a crash never leaves 'done' rows unwritten)."""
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


class FeatureCache:
    """Read-only view of a complete cache directory."""

    def __init__(self, directory, *, split: str, allow_test: bool = False, verify_sha: bool = False,
                 expected_config: Optional[Dict[str, object]] = None):
        check_split(split, allow_test)
        self.dir = Path(directory)
        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise FeatureCacheError(f"no feature cache at {self.dir}")
        self.meta = json.loads(meta_path.read_text())
        if not self.meta.get("complete"):
            raise FeatureCacheError(f"feature cache {self.dir} is incomplete (resume cache_visual_features.py)")
        if self.meta.get("config", {}).get("split") != split:
            raise FeatureCacheError(f"{self.dir} holds split {self.meta.get('config', {}).get('split')!r}, not {split!r}")
        for k, v in (expected_config or {}).items():
            if self.meta.get("config", {}).get(k) != v:
                raise FeatureCacheError(f"feature cache config {k!r} = {self.meta['config'].get(k)!r}, expected {v!r}")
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

    def __len__(self) -> int:
        return len(self.study_ids)

    def array(self, kind: str = "qformer") -> np.memmap:
        if kind not in self.kinds:
            raise FeatureCacheError(f"{self.dir} has no {kind!r} features (built with kinds {self.kinds})")
        if kind not in self._arrays:
            self._arrays[kind] = np.memmap(self.dir / f"{kind}.f16", dtype=np.float16, mode="r",
                                           shape=(len(self), *KINDS[kind]))
        return self._arrays[kind]

    def rows_for(self, study_ids: Sequence[str]) -> np.ndarray:
        try:
            return np.asarray([self.row_of[str(s)] for s in study_ids], dtype=np.int64)
        except KeyError as exc:
            raise FeatureCacheError(f"study {exc.args[0]} is not in the {self.split} feature cache") from None

    def get(self, study_ids: Sequence[str], kind: str = "qformer") -> np.ndarray:
        rows = self.rows_for(study_ids)
        return np.asarray(self.array(kind)[rows])

    def describe(self) -> Dict[str, object]:
        return {"dir": _rel(self.dir), "split": self.split, "rows": len(self), "kinds": self.kinds,
                "study_ids_sha256": self.meta["study_ids_sha256"], "sha256": self.meta.get("sha256"),
                "config": {k: self.meta["config"].get(k) for k in ("transform", "precision", "manifest_sha256",
                                                                     "subset")}}


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def open_cache(split: str, *, cache_root=None, manifest_sha: str, transform: str, precision: str,
               subset_name: Optional[str] = None, with_vit: bool = False, allow_test: bool = False,
               verify_sha: bool = False) -> FeatureCache:
    """Locate the cache for (split, config). Test uses the separate test root by default."""
    check_split(split, allow_test)
    if cache_root is None:
        cache_root = DEFAULT_TEST_CACHE_ROOT if split == "test" else DEFAULT_CACHE_ROOT
    d = split_dir(cache_root, cache_tag(manifest_sha, transform, precision), split, subset_name, with_vit)
    return FeatureCache(d, split=split, allow_test=allow_test, verify_sha=verify_sha,
                        expected_config={"transform": transform, "precision": precision,
                                         "manifest_sha256": manifest_sha})


def locate_cache(split: str, kind: str, needed_ids: Sequence[str], *, manifest_sha: str, transform: str,
                 precision: str, cache_root=None, subset_names: Sequence[Optional[str]] = (None, "generator_train_40pct"),
                 allow_test: bool = False) -> FeatureCache:
    """First complete cache of ``split`` holding ``kind`` features for every needed study.

    Tries the whole-split cache, then the named subset caches (e.g. the ViT-token cache built
    only for the generator set)."""
    errors = []
    candidates = [(name, vit) for name in subset_names for vit in ((False, True) if kind == "qformer" else (True,))]
    for name, vit in candidates:
        try:
            cache = open_cache(split, cache_root=cache_root, manifest_sha=manifest_sha, transform=transform,
                               precision=precision, subset_name=name, with_vit=vit, allow_test=allow_test)
        except FeatureCacheError as exc:
            errors.append(str(exc))
            continue
        if kind not in cache.kinds:
            errors.append(f"{cache.dir}: no {kind} features")
            continue
        missing = sum(1 for s in needed_ids if str(s) not in cache.row_of)
        if missing:
            errors.append(f"{cache.dir}: lacks {missing} needed studies")
            continue
        return cache
    raise FeatureCacheError(f"no usable {split}/{kind} feature cache: " + "; ".join(errors))
