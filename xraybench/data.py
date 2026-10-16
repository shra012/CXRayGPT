"""Locked-cohort image dataset for Experiment 2 image classifiers.

Reads the frozen Experiment 1 manifest (condition B: one frontal image per study),
verifies its SHA-256 against the freeze record before use, and serves images with
labels in the fixed 14-label order of the protocol (``protocol.json`` ->
``label_order``; U-Zero binary ``label_*`` columns).

Data-use rules (EVALUATION_PROTOCOL.md, section 3) enforced here:

* ``split='test'`` raises :class:`SplitAccessError` unless ``allow_test=True`` is passed
  explicitly. Training and tuning code must never pass it.
* Only ID, split, path, view and binary label columns are read; report-text columns of
  the manifest are never loaded.

Preprocessing (fixed, versioned as ``PREPROCESSING_VERSION``):

1. Decode the stored grayscale JPEG (long side 1024 px) with OpenCV.
2. Letterbox to a square: zero-pad the short side symmetrically (no crop, so no anatomy
   is cut off and the aspect ratio is preserved).
3. Resize to ``image_size`` x ``image_size`` with area interpolation (``cv2.INTER_AREA``).
4. Train only: light random affine (see :class:`AugmentConfig`). **No flips**: chest
   radiographs are not left-right symmetric (heart, aortic knob, gastric bubble, line and
   tube courses, laterality markers); a mirrored film is anatomically implausible and
   would teach the model a dextrocardia-like appearance.
5. Normalise: uint8 -> [0, 1] -> ImageNet mean/std, grey replicated to 3 channels (the
   backbones are ImageNet-pretrained RGB models). This step can run in the dataset
   (``normalize=True``) or on the GPU with :func:`normalize_batch` (``normalize=False``,
   the dataset then returns uint8 1xSxS tensors; 12x less host->device traffic).

Determinism: the augmentation RNG of each sample is derived from
``(augment_seed, epoch, row index)`` only, so a sample's augmentation does not depend on
the number of workers, worker assignment or batch order. Use :class:`EpochSampler` (or
call :meth:`LockedCohortDataset.set_epoch` with non-persistent workers) to vary
augmentation across epochs. Shuffling is done by :class:`EpochSampler` with a
``torch.Generator`` seeded with ``seed + epoch``.

Fast path: :func:`build_image_cache` writes the letterboxed, resized uint8 images of a
split into a memory-mapped file under ``data/cache/`` (git-ignored, local only). The
dataset uses it when ``cache_dir`` is given and a matching, complete cache exists;
augmentation is then applied to the cached SxS image (identical geometry to the JPEG path
up to resampling of the affine warp).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from xraybench import (  # noqa: F401  shared harness constants (re-exported)
    LABEL_COLUMNS,
    LABELS,
    LOCKED_MANIFEST_SHA256,
    PRIMARY_IDX,
    PRIMARY_LABELS,
    PROB_COLUMNS,
    SPLITS,
    label_key,
)

try:  # OpenCV is ~2x faster than PIL at JPEG decoding here (BENCHMARK.md).
    import cv2

    cv2.setNumThreads(1)
except ImportError:  # pragma: no cover - cv2 is part of the base env
    cv2 = None

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP1_DIR = REPO_ROOT / "experiments" / "experiment1"
LOCKED_COHORT_DIR = EXP1_DIR / "locked_cohort"
DEFAULT_MANIFEST = LOCKED_COHORT_DIR / "manifest.csv"
DEFAULT_IMAGE_ROOT = REPO_ROOT / "data" / "mimic-cxr-jpg" / "2.1.0"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache"
FREEZE_MD = EXP1_DIR / "FREEZE.md"
PROTOCOL_MD = EXP1_DIR / "EVALUATION_PROTOCOL.md"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PREPROCESSING_VERSION = "letterbox_pad0_area_v1"

ID_COLUMNS = ["subject_id", "study_id", "dicom_id", "split", "relative_image_path", "view_position"]
PRIMARY_INDICES: tuple[int, ...] = tuple(PRIMARY_IDX)


class SplitAccessError(PermissionError):
    """Raised when the test split is requested without explicit permission."""


class ManifestIntegrityError(RuntimeError):
    """Raised when the manifest does not match the frozen checksum."""


# --------------------------------------------------------------------------- integrity


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def frozen_manifest_sha256(locked_dir: Path = LOCKED_COHORT_DIR, freeze_md: Path = FREEZE_MD) -> str:
    """Return the frozen manifest hash, cross-checked across the freeze sources.

    ``locked_cohort/checksums.sha256`` and ``FREEZE.md`` must both list the same hash for
    ``manifest.csv``, and it must equal :data:`LOCKED_MANIFEST_SHA256`.
    """
    found: dict[str, str] = {}
    checksums = Path(locked_dir) / "checksums.sha256"
    if checksums.exists():
        for line in checksums.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*") == "manifest.csv":
                found["checksums.sha256"] = parts[0]
    if Path(freeze_md).exists():
        m = re.search(r"\|\s*`manifest\.csv`\s*\|\s*`([0-9a-f]{64})`", Path(freeze_md).read_text())
        if m:
            found["FREEZE.md"] = m.group(1)
    if not found:
        raise ManifestIntegrityError("no freeze record found (checksums.sha256 / FREEZE.md)")
    values = set(found.values()) | {LOCKED_MANIFEST_SHA256}
    if len(values) != 1:
        raise ManifestIntegrityError(f"freeze sources disagree on the manifest hash: {sorted(found)}")
    return LOCKED_MANIFEST_SHA256


def verify_manifest(path: str | os.PathLike, expected_sha256: str | None = None) -> str:
    """Hash ``path`` and compare with the frozen hash (or ``expected_sha256``)."""
    expected = expected_sha256 or frozen_manifest_sha256()
    actual = sha256_file(path)
    if actual != expected:
        raise ManifestIntegrityError(
            f"manifest SHA-256 mismatch for {path}: expected {expected[:16]}..., got {actual[:16]}..."
        )
    return actual


def load_manifest(
    path: str | os.PathLike = DEFAULT_MANIFEST,
    *,
    verify: bool = True,
    expected_sha256: str | None = None,
) -> tuple[pd.DataFrame, str | None]:
    """Load ID/split/path/label columns only (never report text). Returns (frame, sha256)."""
    sha = verify_manifest(path, expected_sha256) if verify else None
    usecols = ID_COLUMNS + list(LABEL_COLUMNS)
    dtypes = {c: "string" for c in ID_COLUMNS}
    frame = pd.read_csv(path, usecols=usecols, dtype=dtypes)
    frame = frame[usecols]
    labels = frame[list(LABEL_COLUMNS)]
    if labels.isna().any().any() or not labels.isin([0, 1]).all().all():
        raise ManifestIntegrityError("label_* columns must be binary 0/1 (U-Zero) with no blanks")
    frame[list(LABEL_COLUMNS)] = labels.astype(np.uint8)
    if not frame["split"].isin(SPLITS).all():
        raise ManifestIntegrityError("unexpected split values in manifest")
    return frame.reset_index(drop=True), sha


def check_split_access(split: str, allow_test: bool) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "test" and allow_test is not True:
        raise SplitAccessError(
            "split='test' is locked (EVALUATION_PROTOCOL.md section 3: test is evaluated once per "
            "primary analysis and must be logged in test_access_log.csv). Pass allow_test=True only "
            "from the logged final-evaluation harness."
        )


def patient_subset(frame: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Seeded patient-level subsample (keeps all studies of each sampled patient)."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if fraction == 1:
        return frame
    subjects = np.array(sorted(frame["subject_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    keep = set(subjects[: max(1, math.ceil(fraction * len(subjects)))])
    return frame[frame["subject_id"].isin(keep)]


class StudyListError(ValueError):
    """Raised when a study-ID list fails its checksum or does not fit the split."""


def checksum_for(checksums_path: str | os.PathLike, name: str) -> str | None:
    """Return the SHA-256 listed for ``name`` (basename) in a ``sha256sum``-style file."""
    for line in Path(checksums_path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == name:
            return parts[0]
    return None


def load_study_list(
    path: str | os.PathLike,
    *,
    checksums_path: str | os.PathLike | None = None,
    expected_sha256: str | None = None,
) -> tuple[list[str], str]:
    """Read the ``study_id`` column of a frozen subset CSV and verify its SHA-256.

    The expected hash is ``expected_sha256`` or the entry for the file's basename in
    ``checksums_path``; one of them is required. Only the ``study_id`` column is read.
    Returns (study_ids as strings, sha256).
    """
    path = Path(path)
    if expected_sha256 is None:
        if checksums_path is None:
            raise StudyListError("a study list needs checksums_path or expected_sha256")
        expected_sha256 = checksum_for(checksums_path, path.name)
        if expected_sha256 is None:
            raise StudyListError(f"{path.name} is not listed in {checksums_path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise StudyListError(
            f"study list SHA-256 mismatch for {path.name}: expected {expected_sha256[:16]}..., got {actual[:16]}..."
        )
    ids = pd.read_csv(path, usecols=["study_id"], dtype={"study_id": "string"})["study_id"]
    if ids.isna().any():
        raise StudyListError(f"{path.name}: blank study_id")
    if ids.duplicated().any():
        raise StudyListError(f"{path.name}: duplicate study_id rows")
    if len(ids) == 0:
        raise StudyListError(f"{path.name}: empty study list")
    return ids.tolist(), actual


def restrict_to_studies(frame: pd.DataFrame, study_ids: Sequence[str]) -> pd.DataFrame:
    """Rows of ``frame`` whose study_id is listed (frame order kept).

    Raises :class:`StudyListError` if any listed study is not in ``frame``."""
    wanted = pd.Index(pd.Series(list(study_ids), dtype="string"))
    if wanted.duplicated().any():
        raise StudyListError("duplicate study_id in the study list")
    present = wanted.isin(frame["study_id"].astype("string"))
    if not present.all():
        raise StudyListError(f"{int((~present).sum())} of {len(wanted)} listed studies are not in this split")
    return frame[frame["study_id"].astype("string").isin(wanted)]


# --------------------------------------------------------------------------- transforms


@dataclass(frozen=True)
class AugmentConfig:
    """Train-time light affine augmentation. No flips (chest laterality)."""

    max_rotate_deg: float = 7.0
    max_translate_frac: float = 0.05
    scale_range: tuple[float, float] = (0.95, 1.05)
    hflip: bool = False  # fixed off; kept as a field so the run record states it

    def __post_init__(self) -> None:
        if self.hflip:
            raise ValueError("horizontal flips are not allowed: chest radiographs encode laterality")


def letterbox_resize(image: np.ndarray, size: int) -> np.ndarray:
    """Zero-pad a 2-D uint8 image to a centred square, then area-resize to size x size."""
    if image.ndim != 2:
        raise ValueError("expected a 2-D grayscale image")
    h, w = image.shape
    side = max(h, w)
    if h != w:
        canvas = np.zeros((side, side), dtype=np.uint8)
        top, left = (side - h) // 2, (side - w) // 2
        canvas[top : top + h, left : left + w] = image
        image = canvas
    if side == size:
        return np.ascontiguousarray(image)
    interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(image, (size, size), interpolation=interp)


def sample_affine(rng: np.random.Generator, size: int, cfg: AugmentConfig) -> np.ndarray:
    """Draw a 2x3 affine matrix (rotation, isotropic scale, translation about the centre)."""
    angle = rng.uniform(-cfg.max_rotate_deg, cfg.max_rotate_deg)
    scale = rng.uniform(*cfg.scale_range)
    tx, ty = rng.uniform(-cfg.max_translate_frac, cfg.max_translate_frac, size=2) * size
    centre = ((size - 1) / 2.0, (size - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(centre, angle, scale)
    matrix[:, 2] += (tx, ty)
    return matrix


def apply_affine(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    size = image.shape[0]
    return cv2.warpAffine(
        image, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )


def sample_rng(seed: int, epoch: int, index: int) -> np.random.Generator:
    """Per-sample RNG that depends only on (seed, epoch, row index)."""
    return np.random.default_rng(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(epoch), int(index)]))


def to_normalized_tensor(image: np.ndarray) -> torch.Tensor:
    """HxW uint8 -> 3xHxW float32 normalised with ImageNet statistics."""
    x = torch.from_numpy(np.ascontiguousarray(image)).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x.unsqueeze(0).expand(3, -1, -1) - mean) / std


def normalize_batch(x: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Bx1xHxW uint8 (any device) -> Bx3xHxW normalised, same maths as the CPU path."""
    if x.dtype != torch.uint8 or x.ndim != 4 or x.shape[1] != 1:
        raise ValueError("expected a Bx1xHxW uint8 batch")
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    out = (x.float().div_(255.0).expand(-1, 3, -1, -1) - mean) / std
    return out.to(dtype)


def decode_grayscale(path: str | os.PathLike) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"could not decode image: {path}")
    return image


# --------------------------------------------------------------------------- cache


def cache_paths(cache_dir: str | os.PathLike, manifest_sha: str, split: str, size: int) -> tuple[Path, Path]:
    stem = f"exp1_{manifest_sha[:12]}_{split}_{size}_{PREPROCESSING_VERSION}"
    return Path(cache_dir) / f"{stem}.u8", Path(cache_dir) / f"{stem}.json"


def _cache_worker(args: tuple[str, int, str, int, int, list[str]]) -> None:
    root, size, data_path, n_rows, start, paths = args
    mm = np.memmap(data_path, dtype=np.uint8, mode="r+", shape=(n_rows, size, size))
    for offset, rel in enumerate(paths):
        mm[start + offset] = letterbox_resize(decode_grayscale(Path(root) / rel), size)
    mm.flush()
    del mm


def build_image_cache(
    split: str,
    size: int,
    *,
    manifest_path: str | os.PathLike = DEFAULT_MANIFEST,
    image_root: str | os.PathLike = DEFAULT_IMAGE_ROOT,
    cache_dir: str | os.PathLike = DEFAULT_CACHE_DIR,
    workers: int = 8,
    allow_test: bool = False,
    chunk: int = 512,
    expected_sha256: str | None = None,
) -> Path:
    """Write the split's preprocessed (letterboxed, resized) uint8 images to a memmap.

    Rows follow manifest order within the split. A JSON sidecar records the manifest
    hash, size, preprocessing version and study order; ``complete`` is set last.
    """
    from concurrent.futures import ProcessPoolExecutor

    check_split_access(split, allow_test)
    frame, sha = load_manifest(manifest_path, expected_sha256=expected_sha256)
    rows = frame[frame["split"] == split].reset_index(drop=True)
    data_path, meta_path = cache_paths(cache_dir, sha, split, size)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    np.memmap(data_path, dtype=np.uint8, mode="w+", shape=(n, size, size)).flush()
    rels = rows["relative_image_path"].tolist()
    jobs = [(str(image_root), size, str(data_path), n, s, rels[s : s + chunk]) for s in range(0, n, chunk)]
    import multiprocessing as mp

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(_cache_worker, jobs))
    meta = {
        "manifest_sha256": sha,
        "split": split,
        "size": size,
        "rows": n,
        "preprocessing": PREPROCESSING_VERSION,
        "study_ids_sha256": hashlib.sha256("\n".join(rows["study_id"]).encode()).hexdigest(),
        "complete": True,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return data_path


def _load_cache_meta(cache_dir, sha, split, size, study_ids: Sequence[str]) -> Path | None:
    data_path, meta_path = cache_paths(cache_dir, sha, split, size)
    if not (data_path.exists() and meta_path.exists()):
        return None
    meta = json.loads(meta_path.read_text())
    ok = (
        meta.get("complete") is True
        and meta.get("manifest_sha256") == sha
        and meta.get("size") == size
        and meta.get("preprocessing") == PREPROCESSING_VERSION
        and meta.get("rows") == len(study_ids)
        and meta.get("study_ids_sha256") == hashlib.sha256("\n".join(study_ids).encode()).hexdigest()
    )
    return data_path if ok else None


# --------------------------------------------------------------------------- dataset


class LockedCohortDataset(Dataset):
    """One item per study: {'image', 'labels', 'index'[, 'study_id', 'subject_id']}.

    ``image`` is 3xSxS float32 (``normalize=True``) or 1xSxS uint8 (``normalize=False``;
    normalise on device with :func:`normalize_batch`). ``labels`` is float32 [14] in
    :data:`LABELS` order. Indices may be ints or ``(index, epoch)`` tuples from
    :class:`EpochSampler`.
    """

    def __init__(
        self,
        split: str,
        *,
        image_size: int = 224,
        train: bool = False,
        augment: AugmentConfig | None = None,
        augment_seed: int = 0,
        normalize: bool = True,
        return_ids: bool = False,
        allow_test: bool = False,
        manifest_path: str | os.PathLike = DEFAULT_MANIFEST,
        image_root: str | os.PathLike = DEFAULT_IMAGE_ROOT,
        cache_dir: str | os.PathLike | None = None,
        subset_fraction: float | None = None,
        subset_seed: int | None = None,
        subset_study_ids: Sequence[str] | None = None,
        verify_manifest_sha: bool = True,
        expected_sha256: str | None = None,
        frame: pd.DataFrame | None = None,
    ) -> None:
        check_split_access(split, allow_test)
        if train and split != "train":
            raise ValueError("train-time augmentation is only valid on split='train'")
        if frame is None:
            frame, sha = load_manifest(manifest_path, verify=verify_manifest_sha, expected_sha256=expected_sha256)
        else:  # injected frame (tests); caller is responsible for provenance
            sha = expected_sha256
        full_split = frame[frame["split"] == split].reset_index(drop=True)
        cache_rows = np.arange(len(full_split))
        rows = full_split
        if subset_study_ids is not None:
            if subset_fraction is not None and subset_fraction < 1:
                raise ValueError("subset_study_ids and subset_fraction are mutually exclusive")
            rows = restrict_to_studies(full_split, subset_study_ids)
            cache_rows = rows.index.to_numpy()
            rows = rows.reset_index(drop=True)
        elif subset_fraction is not None and subset_fraction < 1:
            if subset_seed is None:
                raise ValueError("subset_seed is required with subset_fraction")
            rows = patient_subset(full_split, subset_fraction, subset_seed)
            cache_rows = rows.index.to_numpy()
            rows = rows.reset_index(drop=True)
        self.split = split
        self.image_size = int(image_size)
        self.train = bool(train)
        self.augment = (augment or AugmentConfig()) if train else None
        self.augment_seed = int(augment_seed)
        self.normalize = bool(normalize)
        self.return_ids = bool(return_ids)
        self.manifest_sha256 = sha
        self.image_root = Path(image_root)
        self.epoch = 0
        self.paths = rows["relative_image_path"].tolist()
        self.study_ids = rows["study_id"].tolist()
        self.subject_ids = rows["subject_id"].tolist()
        self.view_positions = rows["view_position"].tolist()
        self.labels = torch.from_numpy(rows[list(LABEL_COLUMNS)].to_numpy(dtype=np.float32))
        self._cache_rows = cache_rows
        self._cache_path: Path | None = None
        self._cache: np.ndarray | None = None
        if cache_dir is not None and sha is not None:
            self._cache_path = _load_cache_meta(
                cache_dir, sha, split, self.image_size, full_split["study_id"].tolist()
            )

    # -- bookkeeping
    @property
    def uses_cache(self) -> bool:
        return self._cache_path is not None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.paths)

    def describe(self) -> dict:
        return {
            "split": self.split,
            "n_studies": len(self),
            "n_patients": len(set(self.subject_ids)),
            "image_size": self.image_size,
            "preprocessing": PREPROCESSING_VERSION,
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD, "channels": "grey x3"},
            "augmentation": asdict(self.augment) if self.augment else None,
            "augment_seed": self.augment_seed if self.augment else None,
            "uses_cache": self.uses_cache,
            "manifest_sha256": self.manifest_sha256,
        }

    # -- loading
    def load_base_image(self, index: int) -> np.ndarray:
        """Letterboxed SxS uint8 image before augmentation."""
        if self._cache_path is not None:
            if self._cache is None:  # opened lazily so each worker maps its own view
                n = int(json.loads(self._cache_path.with_suffix(".json").read_text())["rows"])
                self._cache = np.memmap(
                    self._cache_path, dtype=np.uint8, mode="r", shape=(n, self.image_size, self.image_size)
                )
            return np.array(self._cache[self._cache_rows[index]])
        return letterbox_resize(decode_grayscale(self.image_root / self.paths[index]), self.image_size)

    def __getitem__(self, item):
        if isinstance(item, (tuple, list)):
            index, epoch = int(item[0]), int(item[1])
        else:
            index, epoch = int(item), self.epoch
        image = self.load_base_image(index)
        if self.augment is not None:
            rng = sample_rng(self.augment_seed, epoch, index)
            image = apply_affine(image, sample_affine(rng, self.image_size, self.augment))
        if self.normalize:
            tensor = to_normalized_tensor(image)
        else:
            tensor = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0)
        out = {"image": tensor, "labels": self.labels[index], "index": index}
        if self.return_ids:
            out["study_id"] = self.study_ids[index]
            out["subject_id"] = self.subject_ids[index]
        return out


class EpochSampler(Sampler):
    """Yields ``(index, epoch)``; shuffles with ``torch.Generator(seed + epoch)``.

    Works with persistent workers because the epoch travels with each index.
    """

    def __init__(self, n: int, *, shuffle: bool, seed: int) -> None:
        self.n, self.shuffle, self.seed, self.epoch = int(n), bool(shuffle), int(seed), 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.n

    def __iter__(self) -> Iterator[tuple[int, int]]:
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            order = torch.randperm(self.n, generator=g).tolist()
        else:
            order = range(self.n)
        for i in order:
            yield (i, self.epoch)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id: int) -> None:
    """Seed Python/NumPy/torch per worker from the loader's base seed; 1 cv2 thread.

    The augmentation RNG itself is per-sample (:func:`sample_rng`), so this only guards
    against any library-level randomness.
    """
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    if cv2 is not None:
        cv2.setNumThreads(1)


def loader_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g
