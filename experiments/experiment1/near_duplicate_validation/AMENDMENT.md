# Protocol amendment: near-duplicate detection (v1 2026-10-15; v2 and v3 2026-10-16)

All three versions were fixed before any model was trained or compared on the
cohort. The amendment changes only how near-duplicate images are found and
decided. It does not change the cohort definition, labels, report targets or
splits. All numbers here are aggregates; row-level validation output stays in
local, git-ignored `*_rows.csv` files.

## Summary

| Version | Stage-1 recall (eval) | End-to-end sensitivity (eval) | Outcome |
|---|---:|---:|---|
| v1 | 88.0% (87.5–88.6) | 87.6% | Failed the stage-1 target |
| v2 | 99.81% (99.72–99.87) | 99.44% (99.29–99.55) | Passed validation; 266 cross-split false confirmations on the real cohort |
| v3a | 99.81% | 98.88% (98.69–99.05) | Failed the acceptance criterion |
| **v3 (frozen)** | **99.81% (99.72–99.87)** | **99.19% (99.02–99.33)** | Passed; hard-negative end-to-end false confirms 0/4,000 |

Recall is on the evaluation half, with Wilson 95% CIs. Each half has 12,800
synthetic positive pairs and 4,000 same-patient hard negatives.

## Why the dHash queue was replaced (v1)

The protocol originally sent every pair of images within 64-bit dHash Hamming
distance 4 to manual review. On the dry-run cohort (condition B plus the
prespecified train subset, 107,508 images) this gave 5,856,230 pairs, 1,375,845
of them cross-split. That cannot be reviewed. A full screen of those pairs found
no cross-split pair with 256 px pixel correlation >= 0.98 or SSIM >= 0.9 (max
SSIM 0.77). A synthetic check also showed that unregistered pixel statistics
miss small crops, shifts and rotations.

v1 was designed as:

- Stage 1: kNN on a single 16x16 descriptor (10% centre crop, histogram
  equalized).
- Stage 2: affine ECC registration of one image onto the other, scored by
  registered NCC.

**Validation design, kept unchanged in v2 and v3:**

- **Positive controls:** 800 cohort images per half, drawn from train, val and
  test (500/200/100). Each gets 16 synthetic transforms: re-encode, downscale,
  gamma, window, noise, 3–10% crop, 2–5% shift, 2–5° rotation, and
  combinations.
- **Hard negatives:** different studies of the same patient taken 0–2 days
  apart, both AP.
- **Halves:** patient-disjoint calibration and evaluation halves. All versions
  use the same images, transforms, seeds and hard negatives.

## Why v1 failed

- **Stage-1 recall:** 88.0% on the evaluation half, even at the largest k on
  the grid (k = 20). By transform:
  - crop 10% per side: 13%
  - crop 6%: 61%
  - shift 5%: 69%
  - crop 5% + rotation 3° + gamma: 74%
- **Cause:** a single centre-crop descriptor is not invariant to zoom. Copies
  ranked as low as 98,000th, so no k could have fixed it.
- **Second defect, stage 2:** registration ran in one, arbitrary direction. When
  the original was the template, 15% of crop + rotation copies fell below the
  rejection threshold.
- v1 was not used for any cohort decision.

## v2: multi-view query and symmetric stage 2

**Stage 1.**

- Every stored image is resized to a 256x256 array.
- The index keeps one *base* descriptor per image: a 10% centre crop, resized
  to 64x64, histogram equalized, reduced to 16x16, zero-mean, L2-normalized.
- A query uses 16 variants (`near_duplicates.DESCRIPTOR_VARIANTS`):
  - 4 centred zoom levels: 10, 13, 16 and 19% crop per side;
  - 8 diagonal ±3% offsets at the 13% and 16% zooms;
  - 4 rotations of ±3° at the 10% and 13% zooms.
- The query's similarity to an index image is the maximum cosine over its
  variants. Pair score = max(s(i→j), s(j→i)).
- Exact search returns the k nearest neighbours among images of other splits
  (gating) and of the same split (reported only), excluding identical SHA-256.

**Stage 2.**

- ECC registration in both directions, at 64 and 128 px, with the warp applied
  at 256 px. v1's extra 256 px level doubled the cost without changing scores.
- Score = the larger registered NCC of the two directions.

**Calibration on the calibration half.** The rules match v1, plus K_MIN:

| Parameter | Rule | Value |
|---|---|---:|
| s1 | floor to 0.01 of q0.002 of positive pair scores | 0.95 |
| k | smallest k in {1,2,3,5,8,10,15,20} with k ≥ K_MIN = 5 and recall ≥ 99.5% | 5 |
| T_lo | floor to 0.005 of q0.005 of positive NCC | 0.985 |
| T_hi | max(T_lo, ceil to 0.005 of q0.995 of hard-negative NCC) | 0.985 |

K_MIN is a safety margin. Calibration recall was already 99.48% at k = 1 and
99.78% at k = 5, and cost is controlled mainly by s1.

**Acceptance criterion, fixed with v2 and enforced by gate check
`near_duplicate_rule_validated`:** on the evaluation half,

- end-to-end sensitivity (retrieved and not auto-rejected) has a Wilson 95%
  lower bound ≥ 0.99, and
- the hard-negative end-to-end auto-confirm rate is ≤ 0.5%.

The validation JSON's `frozen_rule` must also equal `near_duplicates.FROZEN_RULE`.

**Disclosure on the variant set.** Several variant sets were compared in
exploratory runs on the same positive-control images:

| Variant set | Variants | Calibration recall at k = 5 |
|---|---:|---:|
| base only | 1 | 85.7% |
| centred zooms | 4 | 97.3% |
| zooms × 3×3 offsets | 36 | 99.2% |
| zooms + diagonal offsets + rotations (chosen) | 16 | 99.87% |

Those runs printed both halves (agreement within 0.2 points). The variant grid
is generic (zoom, offset, rotation), but it was chosen knowing the geometric
transforms in the positive-control set.

**v2 results (evaluation half).**

- Stage-1 recall 99.81% (99.72–99.87).
- End-to-end sensitivity 99.44% (99.29–99.55).
- Hard negatives: 0.35% auto-confirmed by stage 2 alone, 0.10% end to end.

v2 passed. Its record is in `near_duplicate_validation_v2.json`.

## Why v2 was revised: a specificity failure on the real cohort

The v2 dry-run build (with the MS-CXR holdout) auto-confirmed:

- **266 cross-split pairs.** Cross-split pairs are different patients by
  construction, because the splits are patient-disjoint (gate-checked).
- **962 within-split pairs**, of which 351 were same-patient pairs.

Together these dropped 832 images, 38 of them test images. The confirmed pairs
sat just above the threshold: registered NCC median 0.986 (max 0.991), and
their SSIM was low (0.67–0.86). The 266 cross pairs were concentrated on a few
hub images (degree up to 25).

Raw-intensity NCC at 256 px is dominated by low-frequency anatomy. Two very
similar AP portable films of different patients can exceed 0.985 after affine
registration. The 4,000 same-patient hard negatives estimated a 0.35% stage-2
false-confirm rate. Applied to about 330,000 different-patient cross-split
candidates, even a much lower rate produces hundreds of false confirmations. The
hard-negative set could not reveal this.

A diagnostic on the pairs v2 had confirmed looked at difference-of-Gaussians
(band-pass) NCC of the same alignment:

| Pair set | Band-pass NCC (σ 1.5/5 px) |
|---|---|
| v2-confirmed cross-split pairs | median 0.20; only 4–6 of 266 above 0.7 |
| Positive controls | ≥ 0.95 for every transform except the two below (1st percentile) |
| gamma 1.3 | 1st percentile 0.87 |
| crop 5% + rotation 3° + gamma | 1st percentile 0.57 |

## v3: band-pass confirmation

Stage 1 and the registration are unchanged. The aligned pair also gets
`bandpass_ncc`, the NCC of the difference-of-Gaussians band (σ = 1.5 and 5 px at
256 px) on the same overlap mask. Decision (`near_duplicates.decide`):

- registered NCC < T_lo → `not_duplicate`;
- T_lo ≤ registered NCC < T_hi → `manual`;
- registered NCC ≥ T_hi, then by band-pass NCC:
  - ≥ D_hi → `confirmed_duplicate`;
  - < D_lo → `not_duplicate`;
  - otherwise `manual`.

Band-pass thresholds:

- **D_hi** = max(D_lo, ceil to 0.01 of q0.995 of hard-negative band-pass NCC).
- **D_lo, first calibration (v3a):** floor to 0.01 of q0.005 of all positives →
  0.76. This failed the acceptance criterion: evaluation end-to-end sensitivity
  98.88% (98.69–99.05). The cause is that T_lo already rejects about 0.5% of
  positives by construction, and a second q0.005 cut compounds the loss. Almost
  all of the loss is crop 5% + rotation 3° + gamma (85% end to end).
- **D_lo, final:** q0.001 of the band-pass NCC of calibration positives that
  pass T_lo, i.e. a 0.1% sensitivity budget for the second cut. It was
  recomputed from the same measured rows (`--from-rows`).

**Disclosure.** The evaluation half was seen twice for this one parameter
(v3a, then v3), and the real-cohort result motivated v3. The evaluation half is
therefore not an untouched test of the final D_lo. Both records are kept
(`near_duplicate_validation_v3a.json`, `near_duplicate_validation.json`).

**Frozen v3 rule:** k = 5, s1 = 0.95, T_lo = T_hi = 0.985, D_lo = 0.68,
D_hi = 0.69. Pairs with band-pass NCC in 0.68–0.69 are manual.

| Metric | Calibration | Evaluation (95% Wilson CI) |
|---|---:|---:|
| Stage-1 recall | 99.78% | **99.81%** (99.72–99.87) |
| Stage-2 not auto-rejected | 99.58% | 99.38% (99.22–99.50) |
| End-to-end not auto-rejected | 99.36% | **99.19%** (99.02–99.33) |
| End-to-end auto-confirmed | 99.34% | 99.17% (99.00–99.31) |
| Hard negatives auto-confirmed (stage 2 alone) | 0.03% | 0.00% (0.00–0.10) |
| Hard negatives retrieved by stage 1 | 3.25% | 3.15% |
| Hard negatives auto-confirmed end to end | 0.00% | **0.00%** (0.00–0.10) |
| Hard negatives manual end to end | 0.00% | 0.03% |

The acceptance criterion passes (Wilson lower bound 0.9902). Per-transform
end-to-end sensitivity on the evaluation half is 1.000 for every transform
except three:

| Transform | End-to-end sensitivity | Reason |
|---|---:|---|
| shift 2% | 0.996 | stage-1 miss |
| shift 3% + JPEG + noise | 0.976 | stage-1 miss: noise lowers the cosine below s1 |
| crop 5% + rotation 3° + gamma 0.85 | 0.898 | double resampling blurs the fine band, and gamma lowers NCC |

## Residual risk and why it is acceptable

On the evaluation half, 0.8% of synthetic copies (upper CI 1.0%) would be
missed. The misses concentrate in the harshest combined geometric + intensity
edit. This is acceptable for Experiment 1 for three reasons:

1. **Cross-split duplicates require an identifier error.** The splits are
   patient-disjoint (zero shared subjects, gate-checked), and MIMIC-CXR stores
   one DICOM per acquisition, so a cross-split near-duplicate would need an
   identifier error in the source data. Exact SHA-256 cross-split duplicates
   were 0.
2. **The realistic failure mode is fully covered.** A duplicate in the source
   data would most plausibly be the same acquisition exported twice, which
   differs at most by re-encoding or windowing. Recall for those transforms is
   100% in both halves.
3. **The gate enforces the criterion.** It was fixed with v2, before any v2 or
   v3 evaluation result, and the gate records it.

False confirmations only remove images, so they cannot create leakage. v3 makes
them rare: 0 of 4,000 hard negatives were confirmed end to end. The dry-run
build reports the real-cohort counts.

## Files

- `near_duplicate_validation.json`: v3, frozen (aggregates only).
- `near_duplicate_validation_v3a.json`, `near_duplicate_validation_v2.json`,
  `near_duplicate_validation_v1.json`: superseded records.
- `*_rows.csv`: row-level, local, git-ignored.
- Code: `CXRayGPT1/near_duplicates.py` (method, `FROZEN_RULE`) and
  `scripts/validate_near_duplicate_method.py` (procedure).

**Validation index.** The index is the pre-holdout dry-run manifest of 107,508
images, the same as v1 and v2. It was reconstructed into
`locked_cohort_validation_index/` (git-ignored) from `validation_index_order.txt`
(local; SHA-256
`1c34aae5ae115811e19b088882580c160ae8a205c4e75842cdffb9615d0cf431`), the
official split table and `val_carveout_patients.csv`. The reconstructed split
counts match the original dry run exactly: train 92,748, val 11,767, test 2,993.

Reproduce with:

```
python scripts/validate_near_duplicate_method.py \
  --cohort-dir experiments/experiment1/locked_cohort_validation_index \
  --out-dir experiments/experiment1/near_duplicate_validation
```

This takes about 16 minutes on 16 CPU workers with cached features. Adding
`--from-rows <json>` recalibrates from the stored rows without any image work.
