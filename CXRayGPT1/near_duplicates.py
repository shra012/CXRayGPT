"""Two-stage, shift/crop/rotation-tolerant near-duplicate detection for Experiment 1.

Protocol amendment v1 (2026-10-15, before any model comparison). The dry run showed
that 64-bit dHash at Hamming <= 4 yields 5,856,230 candidate pairs (1,375,845
cross-split) on the condition-B cohort, which cannot be reviewed. A synthetic
positive control also showed that unregistered pixel correlation misses crops,
shifts and rotations. v1 replaced dHash with a single global descriptor kNN
(stage 1) plus ECC registration (stage 2).

Amendment v2 (2026-10-16, still before any model comparison). The v1 validation
(scripts/validate_near_duplicate_method.py) found stage-1 recall of only 88.0%
(evaluation half) at k=20: a single centre-crop descriptor is not invariant to
zoom (crop 6-10%: 13-60% recall), larger shifts (5%: 72%) or crop+rotation
(74%). v2 keeps the stage-1/stage-2 design but makes both stages symmetric and
geometry-tolerant:

Stage 1 (candidates, bounded). Every image is reduced to the 256x256 stage-2
array. From it, ``len(DESCRIPTOR_VARIANTS)`` descriptors are computed; variant 0
is the *base* (10% centre crop per side), the others are zoomed-in crops,
diagonally offset crops and +-3 deg rotations (``DESCRIPTOR_VARIANTS``). A
descriptor is: crop (after optional rotation about the centre) -> area-resize to
64x64 -> histogram equalization -> area-downsample to 16x16 -> zero-mean -> L2
norm. The *index* holds only base descriptors; a *query* uses all variants, and
its similarity to an index image is the maximum cosine over its variants. A
crop/zoom of image A is therefore found from A's zoomed variants; the reverse
direction is covered because every image is also a query. Each image's ``k``
nearest neighbours under this similarity are found with exact numpy search,
among images of *other* splits (gating) and of the *same* split (reported),
excluding identical image hashes. The pair score is symmetric:
max(s(i->j), s(j->i)). A neighbour pair is a candidate when its score is >=
``stage1_min_cosine``.

Stage 2 (verification). Both 256x256 arrays are registered in *both* directions
with coarse-to-fine OpenCV ECC (MOTION_AFFINE at 64 and 128 px; v1 also ran a
256 px level, which doubled the cost without changing the scores of positives or
hard negatives in a 3,200-pair check). The warp is applied at 256 px. For each
direction the registered normalized cross-correlation (NCC) and mean SSIM are
measured on the overlap within the central region; implausible warps fall back
to identity. The decision score is the larger registered NCC of the two
directions (v1 used one, arbitrary, direction and missed 15% of 5% crop + 3 deg
rotation copies when the original was the template).

Amendment v3 (2026-10-16, still before any model comparison). v2 passed its
validation, but the dry-run build then auto-confirmed 266 cross-split pairs
(and 962 within-split pairs) that are different patients by construction. They
scored just above the NCC threshold (median 0.986) with low SSIM (0.67-0.86).
Raw intensity NCC at 256 px is dominated by low-frequency anatomy, and the
same-patient hard negatives (a few hundred pairs above 0.95) did not expose the
false-confirm rate seen across ~330,000 different-patient candidate pairs. v3
keeps stages 1 and 2 and adds a confirmation statistic: the NCC of the
difference-of-Gaussians band (``BANDPASS_SIGMAS``) of the same aligned pair.
Only pairs with registered NCC >= T_hi *and* band-pass NCC >= D_hi are
confirmed; band-pass NCC < D_lo is not_duplicate; in between is manual.

Thresholds are frozen in ``FROZEN_RULE`` after validation on positive controls
(synthetic transforms of cohort images) and hard negatives (different studies
of the same patient taken <= 2 days apart, both AP). See
scripts/validate_near_duplicate_method.py and
experiments/experiment1/near_duplicate_validation/AMENDMENT.md.
"""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

METHOD_NAME = "two_stage_multiview_knn_ecc_bandpass_v3"
AMENDMENT_VERSION = 3
AMENDMENT_DATE = "2026-10-15"
AMENDMENT_V2_DATE = "2026-10-16"
AMENDMENT_V3_DATE = "2026-10-16"
STAT_SIZE = 256
DESCRIPTOR_SIZE = 16
DESCRIPTOR_CROP = 0.10
EQUALIZE_SIZE = 64
CENTRAL_MARGIN = 0.10
ECC_LEVELS = (64, 128)  # v2: 256 px level dropped (2x faster, same scores); stats at 256 px
ECC_ITERATIONS = 60
ECC_EPS = 1e-5
MAX_LOG_SCALE = math.log(1.35)
MAX_ROTATION_DEG = 12.0
MAX_TRANSLATION_FRAC = 0.20
# v3: difference-of-Gaussians band for the confirmation statistic (256 px units).
BANDPASS_SIGMAS = (1.5, 5.0)

# (crop fraction per side, x offset, y offset, rotation in degrees), as fractions
# of the 256x256 stage-2 array. Variant 0 is the base (index) descriptor. Query
# variants: 4 centred zoom levels, 4 diagonal offsets at 2 zoom levels, +-3 deg
# rotation at 2 zoom levels (16 in total). Fixed 2026-10-16 (amendment v2).
DESCRIPTOR_VARIANTS: Tuple[Tuple[float, float, float, float], ...] = (
    (0.10, 0.0, 0.0, 0.0),
    (0.13, 0.0, 0.0, 0.0),
    (0.16, 0.0, 0.0, 0.0),
    (0.19, 0.0, 0.0, 0.0),
    (0.13, -0.03, -0.03, 0.0),
    (0.13, -0.03, 0.03, 0.0),
    (0.13, 0.03, -0.03, 0.0),
    (0.13, 0.03, 0.03, 0.0),
    (0.16, -0.03, -0.03, 0.0),
    (0.16, -0.03, 0.03, 0.0),
    (0.16, 0.03, -0.03, 0.0),
    (0.16, 0.03, 0.03, 0.0),
    (0.10, 0.0, 0.0, -3.0),
    (0.10, 0.0, 0.0, 3.0),
    (0.13, 0.0, 0.0, -3.0),
    (0.13, 0.0, 0.0, 3.0),
)
DESCRIPTOR_DIM = DESCRIPTOR_SIZE * DESCRIPTOR_SIZE

# Frozen by validation (scripts/validate_near_duplicate_method.py); the
# near_duplicate_validation_json given to the cohort build must carry the same
# frozen_rule (checked by cohort.load_near_duplicate_validation).
FROZEN_RULE: Dict[str, object] = {
    "method": METHOD_NAME,
    "amendment_version": AMENDMENT_VERSION,
    "amendment_date": AMENDMENT_V3_DATE,
    "status": "frozen",
    "stage1_k": 5,
    "stage1_min_cosine": 0.95,
    "stage2_score": "registered_ncc (max over both registration directions); confirmation also needs bandpass_ncc of that alignment",
    "stage2_not_duplicate_below": 0.985,
    "stage2_confirmed_at_or_above": 0.985,
    "stage2_bandpass_not_duplicate_below": 0.68,
    "stage2_bandpass_confirmed_at_or_above": 0.69,
}


def _cv2():
    import cv2

    cv2.setNumThreads(1)
    return cv2


def load_gray(path: str) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def stage2_array(gray: np.ndarray) -> np.ndarray:
    cv2 = _cv2()
    return cv2.resize(gray, (STAT_SIZE, STAT_SIZE), interpolation=cv2.INTER_AREA)


def _variant_descriptor(
    array: np.ndarray, crop: float, offset_x: float, offset_y: float, rotation: float
) -> np.ndarray:
    cv2 = _cv2()
    size = array.shape[0]
    if rotation:
        matrix = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), rotation, 1.0)
        array = cv2.warpAffine(
            array, matrix, (size, size), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    x0 = int(round((crop + offset_x) * size))
    x1 = int(round((1.0 - crop + offset_x) * size))
    y0 = int(round((crop + offset_y) * size))
    y1 = int(round((1.0 - crop + offset_y) * size))
    small = cv2.resize(
        array[y0:y1, x0:x1], (EQUALIZE_SIZE, EQUALIZE_SIZE), interpolation=cv2.INTER_AREA
    )
    small = cv2.equalizeHist(small)
    tiny = cv2.resize(
        small, (DESCRIPTOR_SIZE, DESCRIPTOR_SIZE), interpolation=cv2.INTER_AREA
    ).astype(np.float32).ravel()
    tiny -= tiny.mean()
    norm = float(np.linalg.norm(tiny))
    return tiny / norm if norm > 0 else tiny


def descriptor_variants(array256: np.ndarray) -> np.ndarray:
    """(V, D) float32 stage-1 descriptors of a 256x256 stage-2 array; row 0 = base."""
    if array256.shape != (STAT_SIZE, STAT_SIZE):
        array256 = stage2_array(array256)
    return np.stack(
        [_variant_descriptor(array256, *variant) for variant in DESCRIPTOR_VARIANTS]
    )


def stage1_descriptor(gray: np.ndarray) -> np.ndarray:
    """Base (index) descriptor of a grayscale image of any size."""
    return descriptor_variants(stage2_array(gray))[0]


def dhash_gray(gray: np.ndarray, hash_size: int = 8) -> str:
    pixels = np.asarray(
        Image.fromarray(gray).resize((hash_size + 1, hash_size))
    )
    bits = (pixels[:, 1:] > pixels[:, :-1]).ravel()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


# --------------------------------------------------------------------------
# Feature extraction (multiprocessing; 256 px arrays go to an on-disk memmap)
# --------------------------------------------------------------------------

_WORKER_CACHE: Dict[str, object] = {}


def _init_worker(cache_path: Optional[str], count: int) -> None:
    _cv2()
    _WORKER_CACHE.clear()
    if cache_path:
        _WORKER_CACHE["memmap"] = np.memmap(
            cache_path, dtype=np.uint8, mode="r+", shape=(count, STAT_SIZE, STAT_SIZE)
        )


def _feature_job(item: Tuple[int, str]) -> Tuple[int, str, str, np.ndarray]:
    index, path = item
    data = Path(path).read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        legacy_dhash = _legacy_dhash(image)
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    array = stage2_array(gray)
    memmap = _WORKER_CACHE.get("memmap")
    if memmap is not None:
        memmap[index] = array
    return index, hashlib.sha256(data).hexdigest(), legacy_dhash, descriptor_variants(array)


def _legacy_dhash(image: Image.Image) -> str:
    pixels = np.asarray(image.convert("L").resize((9, 8)))
    bits = (pixels[:, 1:] > pixels[:, :-1]).ravel()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def extract_features(
    paths: Sequence[str], cache_path: Optional[Path], workers: int = 1
) -> Tuple[List[str], List[str], np.ndarray, Optional[np.memmap]]:
    """Per file: stored-byte SHA-256, legacy 64-bit dHash, stage-1 descriptor variants.

    Descriptors have shape (N, V, D) (``DESCRIPTOR_VARIANTS``; [:, 0] is the base).
    When ``cache_path`` is given, a uint8 memmap of shape (N, 256, 256) with the
    stage-2 arrays is written there and returned (opened read-only).
    """
    count = len(paths)
    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.memmap(
            cache_path, dtype=np.uint8, mode="w+", shape=(max(count, 1), STAT_SIZE, STAT_SIZE)
        ).flush()
    sha = [""] * count
    dhash = [""] * count
    descriptors = np.zeros((count, len(DESCRIPTOR_VARIANTS), DESCRIPTOR_DIM), dtype=np.float32)
    items = list(enumerate(paths))
    init_args = (str(cache_path) if cache_path else None, max(count, 1))
    if workers <= 1 or count < 256:
        _init_worker(*init_args)
        results = map(_feature_job, items)
        for index, digest, legacy, descriptor in results:
            sha[index], dhash[index], descriptors[index] = digest, legacy, descriptor
        _WORKER_CACHE.clear()
    else:
        import multiprocessing

        context = multiprocessing.get_context("fork")
        with context.Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
            for index, digest, legacy, descriptor in pool.imap_unordered(
                _feature_job, items, chunksize=64
            ):
                sha[index], dhash[index], descriptors[index] = digest, legacy, descriptor
    cache = None
    if cache_path is not None:
        cache = np.memmap(
            cache_path, dtype=np.uint8, mode="r", shape=(max(count, 1), STAT_SIZE, STAT_SIZE)
        )
    return sha, dhash, descriptors, cache


# --------------------------------------------------------------------------
# Stage 1: exact kNN on max-over-query-variants cosine similarity
# --------------------------------------------------------------------------


def _as_variants(descriptors: np.ndarray) -> np.ndarray:
    descriptors = np.asarray(descriptors, dtype=np.float32)
    if descriptors.ndim == 2:
        descriptors = descriptors[:, None, :]
    if descriptors.ndim != 3:
        raise ValueError("descriptors must have shape (N, D) or (N, V, D)")
    return descriptors


def query_similarity(query_variants: np.ndarray, index_base: np.ndarray) -> np.ndarray:
    """Max over query variants of cosine to each index base descriptor.

    ``query_variants``: (Q, V, D) or (V, D); ``index_base``: (M, D). Returns (Q, M)
    (or (M,) for a single query).
    """
    single = np.ndim(query_variants) == 2
    query = _as_variants(query_variants[None] if single else query_variants)
    index_t = np.ascontiguousarray(np.asarray(index_base, dtype=np.float32).T)
    result = None
    for variant in range(query.shape[1]):
        sims = np.ascontiguousarray(query[:, variant]) @ index_t
        result = sims if result is None else np.maximum(result, sims, out=result)
    return result[0] if single else result


def pair_scores(
    variants: np.ndarray, left: np.ndarray, right: np.ndarray, chunk: int = 8192
) -> np.ndarray:
    """Symmetric stage-1 pair score: max(s(left->right), s(right->left)).

    Computed in chunks of ``chunk`` pairs to bound memory.
    """
    variants = _as_variants(variants)
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)
    out = np.zeros(len(left), dtype=np.float32)
    for start in range(0, len(left), chunk):
        a = left[start : start + chunk]
        b = right[start : start + chunk]
        forward = np.einsum("pvd,pd->pv", variants[a], variants[b, 0]).max(axis=1)
        backward = np.einsum("pvd,pd->pv", variants[b], variants[a, 0]).max(axis=1)
        out[start : start + chunk] = np.maximum(forward, backward)
    return out


def knn_candidates(
    descriptors: np.ndarray,
    groups: Sequence[str],
    k: int,
    mode: str,
    chunk: int = 512,
    exclude_same: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unique pairs (i < j) where j is among i's k nearest neighbours.

    ``descriptors`` is (N, D) or (N, V, D); queries use every variant and the
    index uses variant 0 (see ``query_similarity``). ``mode='cross'`` searches
    only rows of other groups (splits); ``'within'`` searches the same group,
    excluding the row itself. Rows sharing ``exclude_same`` (e.g. the same image
    hash) are never paired. Returns (left, right, symmetric pair score) sorted by
    (left, right).
    """
    if mode not in {"cross", "within"}:
        raise ValueError("mode must be 'cross' or 'within'")
    variants = _as_variants(descriptors)
    count = len(variants)
    empty = np.zeros(0, dtype=np.int64)
    if count < 2 or k <= 0:
        return empty, empty, np.zeros(0, dtype=np.float32)
    group_codes = np.unique(np.asarray(groups), return_inverse=True)[1]
    exclude_codes = (
        np.unique(np.asarray(exclude_same), return_inverse=True)[1]
        if exclude_same is not None
        else None
    )
    lefts, rights = [], []
    for code in np.unique(group_codes):
        query_rows = np.flatnonzero(group_codes == code)
        index_rows = (
            np.flatnonzero(group_codes != code) if mode == "cross" else query_rows
        )
        if not len(index_rows):
            continue
        index_base = np.ascontiguousarray(variants[index_rows, 0])
        for start in range(0, len(query_rows), chunk):
            rows = query_rows[start : start + chunk]
            sims = query_similarity(variants[rows], index_base)
            if mode == "within":
                sims[np.arange(len(rows)), np.arange(start, start + len(rows))] = -np.inf
            if exclude_codes is not None:
                sims[exclude_codes[rows][:, None] == exclude_codes[index_rows][None, :]] = -np.inf
            take = min(k, len(index_rows))
            top = np.argpartition(-sims, take - 1, axis=1)[:, :take]
            valid = np.isfinite(np.take_along_axis(sims, top, axis=1))
            query = np.repeat(rows[:, None], take, axis=1)
            lefts.append(query[valid])
            rights.append(index_rows[top[valid]])
    if not lefts:
        return empty, empty, np.zeros(0, dtype=np.float32)
    left = np.concatenate(lefts)
    right = np.concatenate(rights)
    low, high = np.minimum(left, right), np.maximum(left, right)
    pairs = np.unique(np.stack([low, high], axis=1), axis=0)
    if not len(pairs):
        return empty, empty, np.zeros(0, dtype=np.float32)
    return pairs[:, 0], pairs[:, 1], pair_scores(variants, pairs[:, 0], pairs[:, 1])


def neighbour_rank(
    query: np.ndarray, descriptors: np.ndarray, target: int, exclude: Optional[int] = None
) -> int:
    """1-based rank of row ``target`` among all index rows for ``query``.

    ``query`` is (D,) or (V, D); ``descriptors`` is (N, D) or (N, V, D) (base used).
    Row ``exclude`` (e.g. the query image itself) is ignored.
    """
    base = _as_variants(descriptors)[:, 0]
    sims = query_similarity(np.atleast_2d(np.asarray(query, dtype=np.float32)), base)
    if exclude is not None:
        sims = sims.copy()
        sims[exclude] = -np.inf
    return int((sims > sims[target]).sum()) + 1


# --------------------------------------------------------------------------
# Stage 2: registration-tolerant similarity
# --------------------------------------------------------------------------


def _central_mask(size: int) -> np.ndarray:
    margin = int(round(CENTRAL_MARGIN * size))
    mask = np.zeros((size, size), dtype=bool)
    mask[margin : size - margin, margin : size - margin] = True
    return mask


def _ncc(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    a = left[mask].astype(np.float64)
    b = right[mask].astype(np.float64)
    if a.size < 100:
        return float("nan")
    a -= a.mean()
    b -= b.mean()
    denominator = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denominator) if denominator > 0 else float("nan")


def _warp_parameters(warp: np.ndarray, size: int) -> Dict[str, float]:
    linear = warp[:, :2]
    determinant = float(np.linalg.det(linear))
    scale = math.sqrt(abs(determinant)) if determinant else 0.0
    rotation = math.degrees(math.atan2(linear[1, 0] - linear[0, 1], linear[0, 0] + linear[1, 1]))
    translation = float(math.hypot(warp[0, 2], warp[1, 2])) / size
    return {"scale": scale, "rotation_deg": rotation, "translation_frac": translation}


def _plausible(params: Dict[str, float]) -> bool:
    return (
        params["scale"] > 0
        and abs(math.log(params["scale"])) <= MAX_LOG_SCALE
        and abs(params["rotation_deg"]) <= MAX_ROTATION_DEG
        and params["translation_frac"] <= MAX_TRANSLATION_FRAC
    )


def register_ecc(template: np.ndarray, moving: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Coarse-to-fine affine ECC aligning ``moving`` onto ``template`` (256 px)."""
    cv2 = _cv2()
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, ECC_ITERATIONS, ECC_EPS)
    converged = False
    previous = None
    for size in ECC_LEVELS:
        if previous is not None:
            warp[:, 2] *= size / previous
        t = cv2.resize(template, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        m = cv2.resize(moving, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        try:
            _, warp = cv2.findTransformECC(
                t, m, warp, cv2.MOTION_AFFINE, criteria, None, 5
            )
            converged = True
        except cv2.error:
            converged = False
        previous = size
    # Express the warp in template pixels (the finest ECC level may be coarser).
    warp[:, 2] *= template.shape[0] / previous
    return warp, converged


def _bandpass(array: np.ndarray) -> np.ndarray:
    """Difference of Gaussians (BANDPASS_SIGMAS, in 256 px units)."""
    cv2 = _cv2()
    low, high = BANDPASS_SIGMAS
    return cv2.GaussianBlur(array, (0, 0), low) - cv2.GaussianBlur(array, (0, 0), high)


def stage2_score_directed(template: np.ndarray, moving: np.ndarray) -> Dict[str, float]:
    """Registered NCC / SSIM of ``moving`` aligned onto ``template`` (uint8 256 px)."""
    cv2 = _cv2()
    from skimage.metrics import structural_similarity

    size = template.shape[0]
    t = template.astype(np.float32)
    m = moving.astype(np.float32)
    central = _central_mask(size)
    identity_ncc = _ncc(t, m, central)
    warp, converged = register_ecc(template, moving)
    params = _warp_parameters(warp, size)
    plausible = converged and _plausible(params)
    if plausible:
        aligned = cv2.warpAffine(
            m, warp, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0,
        )
        valid = aligned >= 0
        valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        mask = valid & central
        registered_ncc = _ncc(t, aligned, mask)
        filled = np.where(valid, aligned, t)
    else:
        mask = central
        registered_ncc = identity_ncc
        filled = m
    if not np.isfinite(registered_ncc):
        registered_ncc = identity_ncc
        mask, filled = central, m
    _, ssim_map = structural_similarity(t, filled, data_range=255.0, full=True)
    ssim = float(ssim_map[mask].mean()) if mask.any() else float("nan")
    bandpass_ncc = _ncc(_bandpass(t), _bandpass(filled), mask)
    score = max(
        value for value in [registered_ncc, identity_ncc] if np.isfinite(value)
    ) if np.isfinite(registered_ncc) or np.isfinite(identity_ncc) else float("nan")
    return {
        "registered_ncc": float(score),
        "registered_ssim": ssim,
        "bandpass_ncc": float(bandpass_ncc),
        "identity_ncc": float(identity_ncc),
        "overlap_fraction": float(mask.sum() / central.sum()),
        "ecc_converged": bool(converged),
        "warp_plausible": bool(plausible),
        "warp_scale": params["scale"],
        "warp_rotation_deg": params["rotation_deg"],
        "warp_translation_frac": params["translation_frac"],
    }


def stage2_score(left: np.ndarray, right: np.ndarray) -> Dict[str, float]:
    """Symmetric stage-2 score: register in both directions, keep the better one.

    ``registered_ncc`` is max(forward, backward); the other statistics come from
    the direction that produced it (``direction`` = 'forward' when ``right`` was
    registered onto ``left``).
    """
    forward = stage2_score_directed(left, right)
    backward = stage2_score_directed(right, left)
    f_score, b_score = forward["registered_ncc"], backward["registered_ncc"]
    use_backward = np.isfinite(b_score) and (not np.isfinite(f_score) or b_score > f_score)
    best = dict(backward if use_backward else forward)
    best["direction"] = "backward" if use_backward else "forward"
    best["registered_ncc_forward"] = float(f_score)
    best["registered_ncc_backward"] = float(b_score)
    return best


STAGE2_COLUMNS = (
    "registered_ncc",
    "registered_ssim",
    "bandpass_ncc",
    "identity_ncc",
    "overlap_fraction",
    "ecc_converged",
    "warp_plausible",
    "warp_scale",
    "warp_rotation_deg",
    "warp_translation_frac",
    "direction",
    "registered_ncc_forward",
    "registered_ncc_backward",
)

_PAIR_CACHE: Dict[str, object] = {}


def _init_pair_worker(cache_path: str, count: int) -> None:
    _cv2()
    _PAIR_CACHE["memmap"] = np.memmap(
        cache_path, dtype=np.uint8, mode="r", shape=(count, STAT_SIZE, STAT_SIZE)
    )


def _pair_job(pair: Tuple[int, int]) -> Dict[str, float]:
    memmap = _PAIR_CACHE["memmap"]
    return stage2_score(np.asarray(memmap[pair[0]]), np.asarray(memmap[pair[1]]))


def score_pairs(
    cache_path: Path, count: int, pairs: Sequence[Tuple[int, int]], workers: int = 1
) -> List[Dict[str, float]]:
    """Stage-2 scores for index pairs into the 256 px memmap (order preserved)."""
    pairs = [(int(a), int(b)) for a, b in pairs]
    if not pairs:
        return []
    if workers <= 1 or len(pairs) < 64:
        _init_pair_worker(str(cache_path), count)
        return [_pair_job(pair) for pair in pairs]
    import multiprocessing

    context = multiprocessing.get_context("fork")
    with context.Pool(
        workers, initializer=_init_pair_worker, initargs=(str(cache_path), count)
    ) as pool:
        return pool.map(_pair_job, pairs, chunksize=32)


def decide(
    score: float,
    rule: Optional[Dict[str, object]] = None,
    bandpass: Optional[float] = None,
) -> str:
    """Frozen stage-2 decision: confirmed_duplicate / not_duplicate / manual.

    ``score`` is the registered NCC (max over directions) and ``bandpass`` the
    band-pass NCC of the same alignment. score < T_lo -> not_duplicate;
    T_lo <= score < T_hi -> manual; score >= T_hi -> decided by ``bandpass``
    when the rule has band-pass thresholds (>= D_hi confirmed, < D_lo
    not_duplicate, otherwise manual), else confirmed.
    """
    rule = rule or FROZEN_RULE
    low = rule.get("stage2_not_duplicate_below")
    high = rule.get("stage2_confirmed_at_or_above")
    if low is None or high is None:
        raise ValueError("near-duplicate rule thresholds are not frozen")
    if score is None or not np.isfinite(score):
        return "manual"
    if score < float(low):
        return "not_duplicate"
    if score < float(high):
        return "manual"
    band_low = rule.get("stage2_bandpass_not_duplicate_below")
    band_high = rule.get("stage2_bandpass_confirmed_at_or_above")
    if band_low is None or band_high is None:
        return "confirmed_duplicate"
    if bandpass is None or not np.isfinite(bandpass):
        return "manual"
    if bandpass >= float(band_high):
        return "confirmed_duplicate"
    if bandpass < float(band_low):
        return "not_duplicate"
    return "manual"


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if total == 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


# --------------------------------------------------------------------------
# Synthetic positive-control transforms (validation only)
# --------------------------------------------------------------------------


def _jpeg(gray: np.ndarray, quality: int) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(gray).save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _crop(gray: np.ndarray, left: float, top: float, right: float, bottom: float) -> np.ndarray:
    height, width = gray.shape
    return gray[
        int(round(top * height)) : height - int(round(bottom * height)),
        int(round(left * width)) : width - int(round(right * width)),
    ]


def _rotate(gray: np.ndarray, degrees: float) -> np.ndarray:
    cv2 = _cv2()
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    return cv2.warpAffine(gray, matrix, (width, height), borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _gamma(gray: np.ndarray, gamma: float) -> np.ndarray:
    table = np.clip(255.0 * (np.arange(256) / 255.0) ** gamma, 0, 255).astype(np.uint8)
    return table[gray]


def _window(gray: np.ndarray, low_pct: float, high_pct: float) -> np.ndarray:
    low, high = np.percentile(gray, [low_pct, high_pct])
    scaled = (gray.astype(np.float32) - low) / max(1.0, high - low)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def _noise(gray: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return np.clip(gray + rng.normal(0, sigma, gray.shape), 0, 255).astype(np.uint8)


def _downscale(gray: np.ndarray, factor: float) -> np.ndarray:
    cv2 = _cv2()
    height, width = gray.shape
    return cv2.resize(gray, (max(8, int(width * factor)), max(8, int(height * factor))), interpolation=cv2.INTER_AREA)


def _shift(gray: np.ndarray, fraction_x: float, fraction_y: float) -> np.ndarray:
    """Shift the field of view: crop |f| from one side (no padding)."""
    left = max(0.0, fraction_x)
    right = max(0.0, -fraction_x)
    top = max(0.0, fraction_y)
    bottom = max(0.0, -fraction_y)
    return _crop(gray, left, top, right, bottom)


POSITIVE_TRANSFORMS = [
    "jpeg_q50",
    "downscale_0.5_jpeg_q85",
    "gamma_0.75",
    "gamma_1.3",
    "window_2_98",
    "noise_sigma4",
    "crop_3pct",
    "crop_6pct",
    "crop_10pct",
    "shift_2pct",
    "shift_5pct",
    "rotate_2deg",
    "rotate_5deg",
    "combo_crop5_rot3_gamma",
    "combo_shift3_jpeg_noise",
    "combo_downscale_window_rot2_crop4",
]


def apply_transform(gray: np.ndarray, name: str, rng: np.random.Generator) -> np.ndarray:
    """Apply a named positive-control transform; signs are drawn from ``rng``."""
    sign = lambda: float(rng.choice([-1.0, 1.0]))  # noqa: E731
    if name == "jpeg_q50":
        return _jpeg(gray, 50)
    if name == "downscale_0.5_jpeg_q85":
        return _jpeg(_downscale(gray, 0.5), 85)
    if name == "gamma_0.75":
        return _gamma(gray, 0.75)
    if name == "gamma_1.3":
        return _gamma(gray, 1.3)
    if name == "window_2_98":
        return _window(gray, 2, 98)
    if name == "noise_sigma4":
        return _noise(gray, 4.0, rng)
    if name.startswith("crop_") and name.endswith("pct"):
        fraction = float(name[5:-3]) / 100.0
        return _crop(gray, fraction, fraction, fraction, fraction)
    if name.startswith("shift_"):
        fraction = float(name[6:-3]) / 100.0
        return _shift(gray, sign() * fraction, sign() * fraction)
    if name.startswith("rotate_"):
        return _rotate(gray, sign() * float(name[7:-3]))
    if name == "combo_crop5_rot3_gamma":
        return _gamma(_rotate(_crop(gray, 0.05, 0.05, 0.05, 0.05), sign() * 3.0), 0.85)
    if name == "combo_shift3_jpeg_noise":
        return _noise(_jpeg(_shift(gray, sign() * 0.03, sign() * 0.03), 70), 3.0, rng)
    if name == "combo_downscale_window_rot2_crop4":
        return _crop(_rotate(_window(_downscale(gray, 0.6), 1, 99), sign() * 2.0), 0.04, 0.04, 0.04, 0.04)
    raise ValueError(f"unknown transform {name!r}")
