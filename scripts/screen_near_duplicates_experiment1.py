#!/usr/bin/env python3
"""Informational full-coverage screen of dHash near-duplicate candidates.

The cohort build stores at most ``max_near_duplicate_pairs`` pairs per kind
(cross-/within-split). On chest radiographs a 64-bit dHash at Hamming <= 4 yields
millions of candidates, so the stored review queue covers only a small fraction.
This script scores EVERY candidate pair with a cheap objective statistic: the
Pearson correlation of 64x64 grayscale thumbnails of the stored files. It checks
that statistic against the build's 256x256 correlation on the stored pairs, then
re-scores the high-correlation pairs at 256x256 (plus SSIM).

Nothing here changes the cohort or the protocol. PROPOSED_NEAR_DUPLICATE_RULE
buckets are reported for information only.

Outputs (in the build's output directory):
  near_duplicate_full_screen.json       aggregate counts only
  near_duplicate_full_screen_high.csv   row-level pairs with r64 >= --keep-threshold
                                        (MIMIC IDs; local only, git-ignored)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CXRayGPT1.cohort import (  # noqa: E402
    PROPOSED_NEAR_DUPLICATE_RULE,
    _BKTree,
    _parallel_map,
    default_hash_workers,
    near_duplicate_pair_statistics,
    proposed_near_duplicate_bucket,
)

THUMB = 64


def _thumbnail(path: str) -> np.ndarray:
    with Image.open(path) as image:
        pixels = np.asarray(
            image.convert("L").resize((THUMB, THUMB), Image.BILINEAR), dtype=np.float32
        ).ravel()
    std = pixels.std()
    if std == 0:
        return np.zeros_like(pixels)
    return (pixels - pixels.mean()) / (std * np.sqrt(pixels.size))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", required=True, type=Path)
    parser.add_argument("--hamming", type=int, default=4)
    parser.add_argument("--keep-threshold", type=float, default=0.90)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    workers = args.workers or default_hash_workers()
    started = time.perf_counter()
    timings = {}

    manifest = pd.read_csv(
        args.cohort_dir / "manifest.csv",
        dtype=str,
        usecols=[
            "subject_id", "study_id", "dicom_id", "split", "image_path",
            "view_position", "image_dhash", "image_sha256",
            "ledger_width_original", "ledger_height_original",
        ],
    )
    metadata_path = json.loads((args.cohort_dir / "protocol.json").read_text())["metadata_csv"]
    dates = pd.read_csv(metadata_path, dtype=str, usecols=["dicom_id", "StudyDate"])
    manifest = manifest.merge(dates, on="dicom_id", how="left", validate="one_to_one")

    vectors = np.stack(_parallel_map(_thumbnail, manifest["image_path"].tolist(), workers))
    timings["thumbnails"] = round(time.perf_counter() - started, 1)

    values = [int(value, 16) for value in manifest["image_dhash"]]
    sha = manifest["image_sha256"].tolist()
    tree = _BKTree()
    left, right, distance = [], [], []
    for index, value in enumerate(values):
        for dist, other in tree.query(value, args.hamming):
            if sha[index] != sha[other]:
                left.append(other)
                right.append(index)
                distance.append(dist)
        tree.add(value, index)
    left = np.asarray(left, dtype=np.int32)
    right = np.asarray(right, dtype=np.int32)
    distance = np.asarray(distance, dtype=np.int8)
    timings["candidate_search"] = round(time.perf_counter() - started, 1)

    corr = np.empty(len(left), dtype=np.float32)
    chunk = 20000
    for start in range(0, len(left), chunk):
        stop = start + chunk
        corr[start:stop] = np.einsum(
            "ij,ij->i", vectors[left[start:stop]], vectors[right[start:stop]]
        )
    timings["correlation"] = round(time.perf_counter() - started, 1)

    split_codes = manifest["split"].to_numpy()
    cross = split_codes[left] != split_codes[right]
    bins = [-1.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.01]
    labels = ["<0.5", "0.5-0.7", "0.7-0.8", "0.8-0.9", "0.9-0.95", "0.95-0.98", "0.98-0.99", ">=0.99"]

    def histogram(mask):
        counts, _ = np.histogram(corr[mask], bins=bins)
        return dict(zip(labels, map(int, counts)))

    # Agreement of the 64 px statistic with the build's 256 px statistic.
    review = pd.read_csv(args.cohort_dir / "near_duplicate_review.csv", dtype={"left_dicom_id": str, "right_dicom_id": str})
    position = {dicom: index for index, dicom in enumerate(manifest["dicom_id"])}
    agreement = {}
    if len(review):
        li = review["left_dicom_id"].map(position).to_numpy()
        ri = review["right_dicom_id"].map(position).to_numpy()
        r64 = np.einsum("ij,ij->i", vectors[li], vectors[ri])
        r256 = review["pixel_correlation_256"].to_numpy(dtype=float)
        agreement = {
            "pairs": int(len(review)),
            "pearson_r64_vs_r256": round(float(np.corrcoef(r64, r256)[0, 1]), 4),
            "mean_r64_minus_r256": round(float(np.mean(r64 - r256)), 4),
            "max_abs_diff": round(float(np.max(np.abs(r64 - r256))), 4),
            "bucket_agreement": round(
                float(np.mean([
                    proposed_near_duplicate_bucket(a) == proposed_near_duplicate_bucket(b)
                    for a, b in zip(r64, r256)
                ])),
                4,
            ),
        }

    keep = corr >= args.keep_threshold
    high = pd.DataFrame(
        {
            "left_dicom_id": manifest["dicom_id"].to_numpy()[left[keep]],
            "right_dicom_id": manifest["dicom_id"].to_numpy()[right[keep]],
            "left_subject_id": manifest["subject_id"].to_numpy()[left[keep]],
            "right_subject_id": manifest["subject_id"].to_numpy()[right[keep]],
            "left_split": split_codes[left[keep]],
            "right_split": split_codes[right[keep]],
            "hamming_distance": distance[keep].astype(int),
            "cross_split": cross[keep],
            "pixel_correlation_64": corr[keep],
        }
    )
    enriched = pd.DataFrame(
        near_duplicate_pair_statistics(high.to_dict("records"), manifest, workers)
    )
    timings["rescore_high_pairs_256"] = round(time.perf_counter() - started, 1)
    if len(enriched):
        enriched = enriched.sort_values(
            ["cross_split", "pixel_correlation_256"], ascending=[False, False]
        )
    enriched.to_csv(args.cohort_dir / "near_duplicate_full_screen_high.csv", index=False)

    def high_summary(frame):
        if not len(frame):
            return {"pairs": 0}
        return {
            "pairs": int(len(frame)),
            "proposed_rule_buckets_r256": frame["proposed_rule_bucket"].value_counts().to_dict(),
            "same_subject": int(frame["same_subject"].sum()),
            "same_study_date": int((frame["same_study_date"] == True).sum()),  # noqa: E712
            "same_view": int(frame["same_view"].sum()),
            "ssim_256_max": round(float(frame["ssim_256"].max()), 4),
            "ssim_256_ge_0.9": int((frame["ssim_256"] >= 0.9).sum()),
            "r256_ge_0.98_and_ssim_ge_0.9": int(
                ((frame["pixel_correlation_256"] >= 0.98) & (frame["ssim_256"] >= 0.9)).sum()
            ),
        }

    result = {
        "status": "informational_not_applied",
        "hamming_threshold": args.hamming,
        "thumbnail_size": THUMB,
        "manifest_images": int(len(manifest)),
        "candidate_pairs": {
            "total": int(len(left)),
            "cross_split": int(cross.sum()),
            "within_split": int((~cross).sum()),
            "cross_split_by_split_pair": pd.Series(
                [
                    "-".join(sorted(pair))
                    for pair in zip(split_codes[left[cross]], split_codes[right[cross]])
                ]
            ).value_counts().to_dict(),
            "hamming_distance_cross_split": {
                int(k): int(v) for k, v in zip(*np.unique(distance[cross], return_counts=True))
            },
        },
        "r64_histogram": {"cross_split": histogram(cross), "within_split": histogram(~cross)},
        "r64_vs_r256_agreement_on_stored_review_pairs": agreement,
        "proposed_rule": PROPOSED_NEAR_DUPLICATE_RULE,
        "proposed_rule_buckets_r64": {
            kind: {
                "confirmed_duplicate": int((corr[mask] >= 0.98).sum()),
                "manual": int(((corr[mask] > 0.90) & (corr[mask] < 0.98)).sum()),
                "not_duplicate": int((corr[mask] <= 0.90).sum()),
            }
            for kind, mask in [("cross_split", cross), ("within_split", ~cross)]
        },
        "rescored_pairs_r64_ge_keep_threshold": {
            "keep_threshold": args.keep_threshold,
            "cross_split": high_summary(enriched[enriched["cross_split"]] if len(enriched) else enriched),
            "within_split": high_summary(enriched[~enriched["cross_split"]] if len(enriched) else enriched),
        },
        "runtime_seconds": {"workers": workers, **timings,
                            "total": round(time.perf_counter() - started, 1)},
    }
    (args.cohort_dir / "near_duplicate_full_screen.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
