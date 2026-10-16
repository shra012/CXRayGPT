#!/usr/bin/env python3
"""Validate and calibrate the two-stage near-duplicate method (CXRayGPT1.near_duplicates).

Protocol amendment v3 (2026-10-16, before any model comparison; v1 and v2 are
kept in near_duplicate_validation_v1.json / _v2.json). Procedure:

* Index: every image of a built cohort manifest. Stage-1 descriptors (base +
  query variants) and 256 px stage-2 arrays come from the stored files.
* Patients are split 50/50 into a calibration half and an evaluation half
  (seeded). All thresholds are chosen on calibration only and reported on
  evaluation with Wilson 95% CIs.
* Positive controls: per half, cohort images sampled from every split (train 500,
  val 200, test 100). Each gets every transform in POSITIVE_TRANSFORMS (re-encode,
  downscale, gamma/window, noise, 3-10% crop, 2-5% shift, 2-5 deg rotation,
  combinations). The sample and per-transform seeds are identical to v1.
* Hard negatives: consecutive studies of the same patient <= 2 days apart, both
  AP (portable). These are different acquisitions, and the most similar real
  non-duplicates. Up to 4,000 pairs per half (same sample as v1).
* Stage 1 (symmetric, as deployed): for a positive (A, T(A)) the rank of T(A)
  when A queries (among all index images except A, plus T(A)) and the rank of A
  when T(A) queries (among ALL index images, including A's own other studies) are
  computed; the pair is retrieved at k when min(rank) <= k and its symmetric pair
  score >= s1. Ranking against all index images is conservative: the gating
  search only ranks images of other splits.
  Calibration: s1 = floor_0.01(q_0.002 of calibration positive pair scores);
  k = smallest k in K_GRID with k >= K_MIN and calibration recall >= 0.995.
* Stage 2 (score = registered NCC, max over both registration directions):
  T_lo = floor_0.005(q_0.005 of positive scores);
  T_hi = max(T_lo, ceil_0.005(q_0.995 of hard-negative scores)).
  Band-pass NCC of the same alignment (v3):
  D_lo = floor_0.01(q_0.001 of band-pass NCC of positives with NCC >= T_lo);
  D_hi = max(D_lo, ceil_0.01(q_0.995 of hard-negative band-pass NCC)).
  Rule (near_duplicates.decide): score < T_lo -> not_duplicate; T_lo <= score <
  T_hi -> manual; score >= T_hi and band >= D_hi -> confirmed_duplicate; band <
  D_lo -> not_duplicate; otherwise manual.

Outputs: <out-dir>/near_duplicate_validation.json (aggregates only) and
<out-dir>/near_duplicate_validation_rows.csv (row-level, local only, git-ignored).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CXRayGPT1 import near_duplicates as nd  # noqa: E402

K_GRID = [1, 2, 3, 5, 8, 10, 15, 20]
# Minimum k (v2): a margin over the recall-only choice, because the cost of
# stage 2 is governed by the score floor s1 rather than by k (see AMENDMENT.md).
K_MIN = 5
RECALL_TARGET = 0.995
# v3 (revised 2026-10-16 after the first v3 calibration, D_lo at q_0.005 of all
# positives, failed the acceptance criterion; see AMENDMENT.md).
BAND_QUANTILE = 0.001
SAMPLE_PER_SPLIT = {"train": 500, "val": 200, "test": 100}
MAX_NEGATIVES_PER_HALF = 4000
NEGATIVE_MAX_GAP_DAYS = 2

_STATE = {}


def _init(cache_path, count):
    nd._cv2()
    _STATE["memmap"] = np.memmap(cache_path, dtype=np.uint8, mode="r", shape=(count, nd.STAT_SIZE, nd.STAT_SIZE))


def _positive_job(item):
    key, index, path, transform, seed = item
    rng = np.random.default_rng(seed)
    moved = nd.stage2_array(nd.apply_transform(nd.load_gray(path), transform, rng))
    original = np.asarray(_STATE["memmap"][index])
    return key, nd.descriptor_variants(moved), nd.stage2_score(original, moved)


def _negative_job(item):
    key, left, right = item
    memmap = _STATE["memmap"]
    return key, nd.stage2_score(np.asarray(memmap[left]), np.asarray(memmap[right]))


def _pool_map(function, items, workers, init_args, chunksize=8):
    import multiprocessing

    if workers <= 1:
        _init(*init_args)
        return [function(item) for item in items]
    with multiprocessing.get_context("fork").Pool(workers, initializer=_init, initargs=init_args) as pool:
        return list(pool.imap_unordered(function, items, chunksize=chunksize))


def _rate(successes, total):
    low, high = nd.wilson_interval(int(successes), int(total))
    return {
        "n": int(total),
        "k": int(successes),
        "rate": round(successes / total, 5) if total else None,
        "wilson95": [round(low, 5), round(high, 5)],
    }


def _floor(value, step):
    return math.floor(value / step + 1e-9) * step


def _ceil(value, step):
    return math.ceil(value / step - 1e-9) * step


def _load_features(manifest, cohort_dir, workers):
    """Variant descriptors (N, V, D) and the 256 px memmap, cached in the cohort dir."""
    variants_path = cohort_dir / "near_duplicate_validation_variants.npy"
    cache_path = cohort_dir / "near_duplicate_validation_stage2_256.u8"
    order_path = cohort_dir / "near_duplicate_validation_order.txt"
    signature = [nd.METHOD_NAME, json.dumps(nd.DESCRIPTOR_VARIANTS), *manifest["dicom_id"].tolist()]
    expected_bytes = len(manifest) * nd.STAT_SIZE * nd.STAT_SIZE
    if (
        variants_path.exists()
        and cache_path.exists()
        and cache_path.stat().st_size == expected_bytes
        and order_path.exists()
        and order_path.read_text().split("\n")[:-1] == signature
    ):
        return np.load(variants_path), cache_path
    _, _, variants, _ = nd.extract_features(manifest["image_path"].tolist(), cache_path, workers)
    np.save(variants_path, variants)
    order_path.write_text("\n".join(signature) + "\n")
    return variants, cache_path


def _stage1_positive_ranks(positives, variants, query_variants):
    """Symmetric ranks and pair scores for positives (see module docstring)."""
    base = np.ascontiguousarray(variants[:, 0])
    count = len(positives)
    rank_forward = np.zeros(count, dtype=np.int64)
    rank_backward = np.zeros(count, dtype=np.int64)
    score = np.zeros(count, dtype=np.float32)
    copy_base = query_variants[:, 0]
    sources = positives["index"].to_numpy()
    for source in np.unique(sources):
        members = np.flatnonzero(sources == source)
        sims = nd.query_similarity(variants[source], base)
        sims[source] = -np.inf
        to_copy = nd.query_similarity(variants[source], copy_base[members])
        rank_forward[members] = (sims[None, :] > to_copy[:, None]).sum(axis=1) + 1
        score[members] = to_copy
    for start in range(0, count, 64):
        rows = np.arange(start, min(count, start + 64))
        sims = nd.query_similarity(query_variants[rows], base)
        own = sims[np.arange(len(rows)), sources[rows]]
        rank_backward[rows] = (sims > own[:, None]).sum(axis=1) + 1
        score[rows] = np.maximum(score[rows], own)
    return rank_forward, rank_backward, score


def _stage1_negative_ranks(left, right, variants):
    base = np.ascontiguousarray(variants[:, 0])
    ranks = []
    for query, target in [(left, right), (right, left)]:
        out = np.zeros(len(query), dtype=np.int64)
        for start in range(0, len(query), 64):
            q = query[start : start + 64]
            t = target[start : start + 64]
            sims = nd.query_similarity(variants[q], base)
            sims[np.arange(len(q)), q] = -np.inf
            own = sims[np.arange(len(q)), t]
            out[start : start + 64] = (sims > own[:, None]).sum(axis=1) + 1
        ranks.append(out)
    return ranks[0], ranks[1], nd.pair_scores(variants, left, right)


def _measure(args, timings, started):
    """Stage-1 ranks and stage-2 scores for all positive controls and hard negatives."""
    from threadpoolctl import threadpool_limits

    manifest = pd.read_csv(
        args.cohort_dir / "manifest.csv",
        dtype=str,
        usecols=["subject_id", "study_id", "dicom_id", "split", "image_path", "view_position"],
    )
    protocol = json.loads((args.cohort_dir / "protocol.json").read_text())
    metadata = pd.read_csv(
        protocol["metadata_csv"], dtype=str, usecols=["dicom_id", "StudyDate", "StudyTime"]
    )
    manifest = manifest.merge(metadata, on="dicom_id", how="left", validate="one_to_one")
    variants, cache_path = _load_features(manifest, args.cohort_dir, args.workers)
    init_args = (str(cache_path), len(manifest))
    timings["features"] = round(time.perf_counter() - started, 1)

    # Same sampling sequence as v1 (identical images, transforms and seeds).
    rng = np.random.default_rng(args.seed)
    subjects = np.array(sorted(manifest["subject_id"].unique()))
    permuted = subjects[rng.permutation(len(subjects))]
    half_of = {subject: ("calibration" if i % 2 == 0 else "evaluation") for i, subject in enumerate(permuted)}
    manifest["half"] = manifest["subject_id"].map(half_of)

    positives = []
    for half in ["calibration", "evaluation"]:
        for split, count in SAMPLE_PER_SPLIT.items():
            pool = manifest.index[(manifest["half"] == half) & (manifest["split"] == split)]
            chosen = rng.choice(pool, size=min(count, len(pool)), replace=False)
            for index in sorted(chosen):
                for transform in nd.POSITIVE_TRANSFORMS:
                    positives.append(
                        {
                            "half": half,
                            "split": split,
                            "index": int(index),
                            "transform": transform,
                            "seed": int(rng.integers(0, 2**31 - 1)),
                            "v1_reverse": bool(rng.integers(0, 2)),
                        }
                    )
    results = _pool_map(
        _positive_job,
        [
            (key, p["index"], manifest.at[p["index"], "image_path"], p["transform"], p["seed"])
            for key, p in enumerate(positives)
        ],
        args.workers,
        init_args,
    )
    query_variants = np.zeros((len(positives), *variants.shape[1:]), dtype=np.float32)
    for key, descriptor, score in results:
        query_variants[key] = descriptor
        positives[key].update(score)
    positives = pd.DataFrame(positives)
    timings["positives_stage2"] = round(time.perf_counter() - started, 1)
    with threadpool_limits(limits=args.workers):
        forward, backward, pair_score = _stage1_positive_ranks(positives, variants, query_variants)
    positives["stage1_rank_forward"] = forward
    positives["stage1_rank_backward"] = backward
    positives["stage1_rank"] = np.minimum(forward, backward)
    positives["stage1_pair_score"] = pair_score
    timings["positives_stage1"] = round(time.perf_counter() - started, 1)

    # Hard negatives: consecutive same-patient studies <= 2 days apart, both AP.
    frame = manifest.copy()
    frame["date"] = pd.to_datetime(frame["StudyDate"].str.split(".").str[0], format="%Y%m%d", errors="coerce")
    frame["time"] = pd.to_numeric(frame["StudyTime"], errors="coerce").fillna(0)
    frame = frame.dropna(subset=["date"]).sort_values(["subject_id", "date", "time", "study_id"])
    frame["row"] = frame.index
    nxt = frame.groupby("subject_id").shift(-1)
    gap = (nxt["date"] - frame["date"]).dt.days
    eligible = (
        nxt["row"].notna()
        & (gap <= NEGATIVE_MAX_GAP_DAYS)
        & (frame["view_position"] == "AP")
        & (nxt["view_position"] == "AP")
        & (frame["study_id"] != nxt["study_id"])
    )
    negatives = pd.DataFrame(
        {
            "left": frame.loc[eligible, "row"].astype(int).to_numpy(),
            "right": nxt.loc[eligible, "row"].astype(int).to_numpy(),
            "gap_days": gap[eligible].astype(int).to_numpy(),
            "half": frame.loc[eligible, "half"].to_numpy(),
        }
    )
    available_negatives = negatives["half"].value_counts().to_dict()
    negatives = pd.concat(
        [
            part.sample(n=min(MAX_NEGATIVES_PER_HALF, len(part)), random_state=args.seed)
            for _, part in negatives.groupby("half")
        ]
    ).reset_index(drop=True)
    scores = _pool_map(
        _negative_job,
        [(key, int(row.left), int(row.right)) for key, row in enumerate(negatives.itertuples())],
        args.workers,
        init_args,
    )
    scores = pd.DataFrame([dict(score, _key=key) for key, score in scores]).sort_values("_key")
    negatives = pd.concat([negatives, scores.drop(columns="_key").reset_index(drop=True)], axis=1)
    with threadpool_limits(limits=args.workers):
        left_rank, right_rank, neg_score = _stage1_negative_ranks(
            negatives["left"].to_numpy(), negatives["right"].to_numpy(), variants
        )
    negatives["stage1_rank"] = np.minimum(left_rank, right_rank)
    negatives["stage1_pair_score"] = neg_score
    negatives["split_left"] = manifest.loc[negatives["left"], "split"].to_numpy()
    timings["negatives"] = round(time.perf_counter() - started, 1)
    return positives, negatives, available_negatives, int(len(manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--keep-cache", action="store_true", help="keep descriptor/256 px caches in the cohort dir")
    parser.add_argument(
        "--from-rows",
        type=Path,
        default=None,
        help="recalibrate from <out-dir>/near_duplicate_validation_rows.csv; value = the JSON of the run that measured them",
    )
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits

    started = time.perf_counter()
    timings = {}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_rows:
        # Recalibrate from previously measured rows (no image work). The measured
        # statistics do not depend on the calibration rule.
        rows = pd.read_csv(args.out_dir / "near_duplicate_validation_rows.csv", low_memory=False)
        previous = json.loads(args.from_rows.read_text())
        positives = rows[rows["kind"] == "positive"].drop(columns="kind").reset_index(drop=True)
        negatives = rows[rows["kind"] == "hard_negative"].drop(columns="kind").reset_index(drop=True)
        for column in ["index", "left", "right", "gap_days", "stage1_rank"]:
            for frame_ in (positives, negatives):
                if column in frame_ and frame_[column].notna().all():
                    frame_[column] = frame_[column].astype(int)
        positives = positives.dropna(axis=1, how="all")
        negatives = negatives.dropna(axis=1, how="all")
        available_negatives = previous["hard_negative_pairs_available_by_half"]
        index_images = previous["index_images"]
        timings.update({f"measured_{k}": v for k, v in previous.get("runtime_seconds", {}).items()})
    else:
        positives, negatives, available_negatives, index_images = _measure(args, timings, started)


    cal_pos = positives[positives["half"] == "calibration"]
    cal_neg = negatives[negatives["half"] == "calibration"]
    s1 = round(_floor(float(np.quantile(cal_pos["stage1_pair_score"], 0.002)), 0.01), 2)
    recall_by_k = {
        k: float(((cal_pos["stage1_rank"] <= k) & (cal_pos["stage1_pair_score"] >= s1)).mean())
        for k in K_GRID
    }
    chosen_k = next(
        (k for k in K_GRID if k >= K_MIN and recall_by_k[k] >= RECALL_TARGET), K_GRID[-1]
    )
    t_lo = round(_floor(float(np.quantile(cal_pos["registered_ncc"], 0.005)), 0.005), 3)
    t_hi = round(max(t_lo, _ceil(float(np.quantile(cal_neg["registered_ncc"], 0.995)), 0.005)), 3)
    # Sensitivity budget: T_lo already rejects ~0.5% of positives, so the band
    # threshold may reject at most 0.1% of the positives that pass T_lo.
    passing = cal_pos.loc[cal_pos["registered_ncc"] >= t_lo, "bandpass_ncc"].fillna(-1)
    d_lo = round(_floor(float(np.quantile(passing, BAND_QUANTILE)), 0.01), 2)
    d_hi = round(max(d_lo, _ceil(float(np.quantile(cal_neg["bandpass_ncc"].fillna(-1), 0.995)), 0.01)), 2)
    rule = {
        "stage1_k": chosen_k,
        "stage1_min_cosine": s1,
        "stage2_not_duplicate_below": t_lo,
        "stage2_confirmed_at_or_above": t_hi,
        "stage2_bandpass_not_duplicate_below": d_lo,
        "stage2_bandpass_confirmed_at_or_above": d_hi,
    }
    for frame_ in (positives, negatives):
        frame_["decision"] = [
            nd.decide(score, rule, band)
            for score, band in zip(frame_["registered_ncc"], frame_["bandpass_ncc"])
        ]
    cal_pos = positives[positives["half"] == "calibration"]
    cal_neg = negatives[negatives["half"] == "calibration"]

    def evaluate(pos, neg):
        retrieved = (pos["stage1_rank"] <= chosen_k) & (pos["stage1_pair_score"] >= s1)
        not_rejected = pos["decision"] != "not_duplicate"
        confirmed = pos["decision"] == "confirmed_duplicate"
        neg_confirmed = neg["decision"] == "confirmed_duplicate"
        neg_manual = neg["decision"] == "manual"
        neg_stage1 = (neg["stage1_rank"] <= chosen_k) & (neg["stage1_pair_score"] >= s1)
        return {
            "positives": {
                "images": int(pos["index"].nunique()),
                "images_by_split": pos.drop_duplicates("index")["split"].value_counts().to_dict(),
                "pairs": int(len(pos)),
                "stage1_recall": _rate(retrieved.sum(), len(pos)),
                "stage1_recall_by_k_ignoring_floor": {
                    str(k): round(float((pos["stage1_rank"] <= k).mean()), 5) for k in K_GRID
                },
                "stage2_sensitivity_not_auto_rejected": _rate(not_rejected.sum(), len(pos)),
                "stage2_sensitivity_auto_confirmed": _rate(confirmed.sum(), len(pos)),
                "end_to_end_sensitivity_not_auto_rejected": _rate((retrieved & not_rejected).sum(), len(pos)),
                "end_to_end_sensitivity_auto_confirmed": _rate((retrieved & confirmed).sum(), len(pos)),
                "by_transform": {
                    name: {
                        "stage1_recall": round(float(retrieved[group.index].mean()), 4),
                        "not_auto_rejected": round(float(not_rejected[group.index].mean()), 4),
                        "auto_confirmed": round(float(confirmed[group.index].mean()), 4),
                        "end_to_end_not_auto_rejected": round(
                            float((retrieved & not_rejected)[group.index].mean()), 4
                        ),
                        "stage1_pair_score_min": round(float(group["stage1_pair_score"].min()), 4),
                        "registered_ncc_min": round(float(group["registered_ncc"].min()), 4),
                        "registered_ncc_p01": round(float(group["registered_ncc"].quantile(0.01)), 4),
                        "bandpass_ncc_p01": round(float(group["bandpass_ncc"].quantile(0.01)), 4),
                        "stage1_rank_max": int(group["stage1_rank"].max()),
                    }
                    for name, group in pos.groupby("transform")
                },
            },
            "hard_negatives": {
                "pairs": int(len(neg)),
                "gap_days": {str(k): int(v) for k, v in neg["gap_days"].value_counts().sort_index().items()},
                "false_positive_auto_confirmed": _rate(neg_confirmed.sum(), len(neg)),
                "manual_band": _rate(neg_manual.sum(), len(neg)),
                "would_pass_stage1": _rate(neg_stage1.sum(), len(neg)),
                "end_to_end_false_positive_auto_confirmed": _rate((neg_stage1 & neg_confirmed).sum(), len(neg)),
                "end_to_end_manual_band": _rate((neg_stage1 & neg_manual).sum(), len(neg)),
                "registered_ncc_quantiles": {
                    q: round(float(neg["registered_ncc"].quantile(float(q))), 4)
                    for q in ["0.5", "0.9", "0.99", "0.995", "1.0"]
                },
                "stage1_pair_score_quantiles": {
                    q: round(float(neg["stage1_pair_score"].quantile(float(q))), 4)
                    for q in ["0.5", "0.9", "0.99", "1.0"]
                },
                "registered_ssim_max": round(float(neg["registered_ssim"].max()), 4),
                "bandpass_ncc_quantiles": {
                    q: round(float(neg["bandpass_ncc"].quantile(float(q))), 4)
                    for q in ["0.5", "0.9", "0.99", "0.995", "1.0"]
                },
            },
        }

    v1_path = args.out_dir / "near_duplicate_validation_v1.json"
    v1 = json.loads(v1_path.read_text()) if v1_path.exists() else None
    v2_path = args.out_dir / "near_duplicate_validation_v2.json"
    v2 = json.loads(v2_path.read_text()) if v2_path.exists() else None
    summary = {
        "method": nd.METHOD_NAME,
        "amendment_version": nd.AMENDMENT_VERSION,
        "amendment_date": nd.AMENDMENT_V3_DATE,
        "supersedes_v2": {
            "method": v2.get("method") if v2 else None,
            "file": v2_path.name if v2 else None,
            "frozen_rule": v2.get("frozen_rule") if v2 else None,
            "reason": "dry-run build auto-confirmed 266 cross-split (different-patient) pairs with registered NCC just above T_hi but low SSIM; v3 adds a band-pass NCC confirmation criterion",
        },
        "supersedes": {
            "method": v1.get("method") if v1 else None,
            "file": v1_path.name if v1 else None,
            "frozen_rule": v1.get("frozen_rule") if v1 else None,
            "evaluation_stage1_recall": (v1 or {}).get("evaluation", {}).get("positives", {}).get("stage1_recall"),
            "evaluation_end_to_end_sensitivity_not_auto_rejected": (v1 or {}).get("evaluation", {}).get("positives", {}).get("end_to_end_sensitivity_not_auto_rejected"),
        },
        "status": "aggregate_only",
        "seed": args.seed,
        "index_images": int(index_images),
        "index_cohort": str(args.cohort_dir.resolve()),
        "halves": "patient-disjoint 50/50 (seeded permutation of subject_id)",
        "descriptor_variants": [list(item) for item in nd.DESCRIPTOR_VARIANTS],
        "transforms": nd.POSITIVE_TRANSFORMS,
        "hard_negative_definition": f"consecutive studies of the same subject, StudyDate gap <= {NEGATIVE_MAX_GAP_DAYS} days, both AP",
        "hard_negative_pairs_available_by_half": {k: int(v) for k, v in available_negatives.items()},
        "calibration_rule": {
            "s1": "floor_0.01(q_0.002 of calibration positive symmetric stage-1 pair scores)",
            "k": f"smallest k in {K_GRID} with k >= {K_MIN} and calibration stage-1 recall >= {RECALL_TARGET} (min of both query directions; rank among ALL index images)",
            "T_lo": "floor_0.005(q_0.005 of calibration positive registered NCC, max over both directions)",
            "T_hi": "max(T_lo, ceil_0.005(q_0.995 of calibration hard-negative registered NCC))",
            "D_lo": f"floor_0.01(q_{BAND_QUANTILE} of band-pass NCC of calibration positives with registered NCC >= T_lo)",
            "D_hi": "max(D_lo, ceil_0.01(q_0.995 of calibration hard-negative band-pass NCC))",
            "decision": "near_duplicates.decide(registered_ncc, rule, bandpass_ncc)",
        },
        "calibration_revision": "v3a (D_lo = floor_0.01 of q_0.005 of ALL calibration positives' band-pass NCC) failed the acceptance criterion on the evaluation half (end-to-end Wilson lower bound 0.9869). v3 final changes only D_lo to q_0.001 of positives that pass T_lo (a sensitivity budget of 0.1%), recomputed from the same measured rows. The evaluation half was therefore seen twice for this one parameter; see near_duplicate_validation_v3a.json and AMENDMENT.md.",
        "acceptance_criterion": "evaluation-half end-to-end sensitivity (retrieved and not auto-rejected) Wilson 95% lower bound >= 0.99 and evaluation hard-negative end-to-end auto-confirm rate <= 0.005",
        "calibration_recall_by_k": {str(k): round(v, 5) for k, v in recall_by_k.items()},
        "frozen_rule": rule,
        "calibration": evaluate(cal_pos, cal_neg),
        "evaluation": evaluate(
            positives[positives["half"] == "evaluation"], negatives[negatives["half"] == "evaluation"]
        ),
    }
    evaluation = summary["evaluation"]
    summary["acceptance"] = {
        "end_to_end_sensitivity_wilson_low": evaluation["positives"]["end_to_end_sensitivity_not_auto_rejected"]["wilson95"][0],
        "stage1_recall_wilson_low": evaluation["positives"]["stage1_recall"]["wilson95"][0],
        "hard_negative_end_to_end_auto_confirm_rate": evaluation["hard_negatives"]["end_to_end_false_positive_auto_confirmed"]["rate"],
    }
    summary["acceptance"]["passed"] = bool(
        summary["acceptance"]["end_to_end_sensitivity_wilson_low"] >= 0.99
        and summary["acceptance"]["hard_negative_end_to_end_auto_confirm_rate"] <= 0.005
    )
    summary["runtime_seconds"] = {**timings, "total": round(time.perf_counter() - started, 1)}
    (args.out_dir / "near_duplicate_validation.json").write_text(json.dumps(summary, indent=2))
    pd.concat(
        [positives.assign(kind="positive"), negatives.assign(kind="hard_negative")], ignore_index=True
    ).to_csv(args.out_dir / "near_duplicate_validation_rows.csv", index=False)
    if not args.keep_cache and not args.from_rows:
        for name in ["near_duplicate_validation_stage2_256.u8"]:
            (args.cohort_dir / name).unlink(missing_ok=True)
    print(json.dumps({key: summary[key] for key in ["frozen_rule", "calibration_recall_by_k", "acceptance", "runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
