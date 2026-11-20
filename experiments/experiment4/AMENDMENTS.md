# Experiment 4: protocol amendments (`A-E4-n`)

Amendments are dated, written before the outputs they could influence, and do not edit `DESIGN.md`.

## A-E4-1 (2026-11-18): implementation choices fixed before any pool image was opened

Written with the code (`xraybench/exp4_design.py`, `exp4_saliency.py`, `exp4_metrics.py`,
`scripts/exp4_worker.py`, `scripts/exp4_analysis.py`, `scripts/run_experiment4.py`) and checked on
synthetic images (`tests/test_exp4_*.py`) and on the `valsyn` part (30 val images, MS-CXR-shaped
synthetic boxes, a fixed non-MIMIC phrase per category). None of them changes an endpoint, a family, a
threshold of the gate or the access plan.

1. **Map frame.** Every map is mapped by the exact inverse of its model's preprocessing (§1 image path)
   to a *work frame* = stored image / 4 (one cell = 4 × 4 stored pixels). Pointing: the centre of the
   argmax work cell (ties: first in row-major order) is mapped to original pixels and tested against
   the original-pixel boxes, so the §4.1 "original pixel grid" test is kept at 4-stored-pixel
   resolution. IoU, CNR, energy, side and the evidence statement use the work frame.
2. **Live features, access 1.** Feature caches are not written: each model invocation recomputes
   EVA ViT tokens (fp16, frozen), Q-Former tokens and C2-comp stage-4 tokens live on the original and
   masked images (gradients need the live graph anyway, and OP depends on the model's own map).
   Planned access 1 ("perturbed-image caches") is therefore the **region realisation** step (`realise`:
   OR, OI chain A-E3-1 with seed 20261015 and key `exp4|<unit>|OI`, image-mean fill value), which reads
   pool pixels. The count stays 18 per stage. C2_s and C1_s run in one process per seed (K-ENS2 needs
   both maps before its OP image exists) and log two rows (C2, C1), as planned.
3. **Generator relevance target.** Mean log-likelihood over the target's tokens, the `###` end symbol
   excluded; prompt = the model's trained inference template with the original image's injected labels
   (decoupled). Gradient × activation at the post-`ln_vision` EVA patch tokens (CLS dropped; 16 × 16)
   and, for G-FUSE, at the C2-comp stage-4 map (7 × 7), batch 1, no checkpointing needed.
4. **T-own.** Sentences of the C0 report (split after `.`, `!`, `?`) that CheXbert labels positive (1) for
   the category, joined by one space; only category units that the C0 report asserts. CheXbert runs
   locally inside the generator invocation (xrb-llm env), the same weights and code as Exp 2.
5. **OP region.** Grown on the work frame from the argmax of the model's map, 4-neighbour connected,
   highest frontier value first (ties: lowest index), to the OR region's cell count; up-sampled
   (nearest) to stored pixels; filled like OR (mean = image mean; blur sigma rule of
   `perturbations.occlude` on the mask's bounding box). Generators: T-phrase map on phrase units
   (primary RE / FF). For finding-loss generations and the GFR on category units the OP comes from the
   T-own map (the explanation of the asserted finding). Classifiers: own Grad-CAM (K-ENS2: its ensemble
   map, both members re-run on that image).
6. **Masking scope.** Classifier probabilities are raw sigmoid outputs (Δp, no calibration). End-to-end
   masking (D7 secondary) covers OR / OI of phrase units: C4-lab_s (G1) and C2 s20261015 (G-FUSE, C2-lab)
   labels of the masked image; no end-to-end OP. Blur OR / OI: G-FUSE, G1 s20261015, C2 / C1 s20261015
   (K-ENS2 s20261015), C4-lab / G1-cls s20261015.
7. **Thresholds (§2.3 item 1).** One *t* per (model family, method), shared by its three seeds
   (maximizing the seed-pooled dev mean IoU; ties -> smaller *t*); generator T-own uses the model's
   T-phrase *t*; the category prior and the centre Gaussian get their own dev *t*. Components < 0.5 % of
   the image dropped; 8-connectivity.
8. **Prior on dev.** The frozen prior is the mean dev GT mask per category on a 64 × 64 normalized grid
   (category units). On dev itself, prior metrics use the leave-one-subject-out prior (no in-sample
   advantage in the MDD inputs).
9. **Model-randomization check (§4.4)**, dev only, first 20 units: CNNs: last block + classifier
   re-initialized (ConvNeXt stage 4; DenseNet denseblock4 + norm5); Q-Former classifiers: `llama_proj`
   + head (their trained layers); generators: the image projector(s) (G1 `llama_proj`; G-FUSE both
   projectors), seed 20261015 only. Spearman ρ on the model grid.
10. **Repeat checks (§10).** Classifier: the first image's probabilities computed twice in-process
    (bit-identical, cuDNN deterministic). Generator: teacher-forced log-likelihood of the first 20
    phrase units recomputed (|Δ|).
11. **Evidence statement (§3.3).** Fixed lung window x, y in [0.10, 0.90] of the image, split at the
    vertical midline (image left = patient right) into upper / mid / lower thirds; cardiac box x in
    [0.35, 0.70], y in [0.45, 0.85]. Statement = midline + cardiac if the cardiac box holds the largest
    region mass; else side = right / left if that side holds >= 65 % of lung-window mass, otherwise
    bilateral; zone = the third with most mass. GT statement = the same rule on the GT box-union mask.
12. **MDD (§9.5).** Dev patient-cluster bootstrap SE (B = 2000, seed 20261015) × sqrt(n dev subjects /
    604) × (z0.975 + z0.80), per contrast.
13. **Scoring.** RadGraph F1 (partial reward, Exp 2 scorer) of C0 vs `target_original`
    (`targets_v1.csv.gz`); GREEN (4-bit, Exp 2 scorer) for G-FUSE and G1 s20261015; CheXbert micro-F1-14
    of C0 vs the official MIMIC-CXR CheXpert row (positive = 1; uncertain, negative and blank = 0).
14. **Round-trip check (§7.1)** uses a soft Gaussian blob (sigma 3 % of the short side) drawn on a
    black canvas of each val image's stored size (a hard disc wider than a 37-grid cell yields tied
    plateau cells, a tie artefact rather than a mapping error). Result on 50 val images
    (`results/experiment4/roundtrip_check_val.json`): max error 0.61 cells (EVA squash 16 × 16), 0.59
    (letterbox 7 × 7), 0.55 (RAD-DINO resize-crop 37 × 37); all within 1 cell.

## A-E4-2 (2026-11-19): measured rates and VRAM (§17 step 2), compute section revised

Measured on val only (`valsyn`, no MS-CXR image), through `scripts/gpu_lock.sh`. An isolated benchmark
(G1 s20261015, 8 val images, nothing else on the GPU) gave:

| Quantity | Planning value (§13) | Measured | Difference |
|---|---:|---:|---:|
| teacher-forced forward + backward per pair (batch 1) | 1.5 s | 1.3 s (median of 8; first call 4.0 s) | −13 % |
| teacher-forced forward per image, incl. live EVA | 0.25 s | 0.33 s (batch 4) | +32 % |
| greedy generation per study | 0.9 s | 9.9 s at batch 8 (8 studies); Exp 8 measured 1.43 s at batch 24 (200 studies) | > +50 % |
| peak VRAM, generator invocation (EVA + LLM + CheXbert, G-FUSE) | ≤ 14,848 MiB stop rule | 8,549 MiB (torch allocated) | within the 12,288 MiB cap |

Forward and generation differ by more than 30 %, so §13 is revised:
* Generation uses batch 20 (VRAM headroom to the 12,288 MiB cap) and the P8 continuous loop; the
  planning rate becomes 1.6 s per study. Teacher-forced conditions of one unit are scored in one
  batched call (original included, so Δ is computed within one batch), planning 0.3 s per image.
* Wall-clock note: while other agents' CPU / RAM-heavy jobs ran on the same 23.5 GiB machine, the
  same `valsyn` generator invocations took 8,241–8,405 s for 30 images (model load 1,420 s, 4.5 s per
  forward, 14.5 s per backward), i.e. about 6–10× the isolated rates. GPU-hours here are lock-held
  wall-clock hours, so contention counts against the ceiling.
* Revised central estimate (isolated rates): pool-dev ≈ 3 GPU-h (no GREEN), pool-confirm ≈ 11 GPU-h (incl.
  GREEN for both generators, 1.7 GPU-h), test part ≈ 3 GPU-h; total ≈ 17.5 GPU-h plus the ≈ 5 GPU-h
  already spent on the `valsyn` check under contention. This exceeds the 20 GPU-h ceiling (D11).
  The §13 reductions are therefore pre-committed for the single-use runs, in this order, applied
  before a run whenever the remaining budget does not cover its estimate: R3 GREEN on G-FUSE only
  (−0.9), R1 drop blur masking (−0.3), R2 T-own for G1 seed 20261015 only (−0.6). Pool-dev runs the
  full pipeline (it is the only rehearsal of the confirm run) except GREEN, which no §2.3 item uses
  and which is rehearsed on `valsyn` (RadGraph runs in the same logged scoring access, so the dev
  access count stays 18). If the ceiling is still exceeded, the
  main session asks the user (no silent cuts).

## A-E4-3 (2026-11-20): compute after pool-dev; reductions for the single-use runs

GPU time used so far (lock-held worker time): `valsyn` checks ≈ 5.5 GPU-h (≈ 4.7 of it from two
generator invocations slowed by machine contention, A-E4-2), pool-dev 1.9 GPU-h; total ≈ 7.4 of the
20 GPU-h ceiling (D11). Measured on pool-dev: G1 / G-FUSE invocations 0.21–0.43 GPU-h each,
classifiers 0.02–0.20 GPU-h each. GREEN on `valsyn` took 17.6 s per report (planning value 11 s).

Projection (dev rates × 699 / 184 images): pool-confirm ≈ 7.1 GPU-h without GREEN; GREEN for two
generators on 699 reports ≈ 6.8 GPU-h; test part ≈ 1.6 GPU-h plus G-ENC / K-RAD (≈ 0.5). With the full
GREEN plan the remaining 12.6 GPU-h are exceeded. Pre-committed, before the confirm run:
**R3 applies (GREEN on G-FUSE only, ≈ 3.4 GPU-h)**, giving confirm ≈ 10.5 and test ≈ 2.1, total
≈ 20 GPU-h. R1 (drop blur) and R2 (T-own for G1 seed 20261015 only) apply in that order if the
confirm run's measured progress projects beyond the ceiling. Any further shortfall goes to the user.

## A-E4-4 (2026-11-20, user decision): border-robust secondary analysis

Decided by the user after `POOL_DEV_FINDINGS.md` §4 and written before any pool-confirm or test-part
access. Defined and computed on pool-dev only. **The frozen primary endpoint (ΔPG of G-FUSE T-phrase
vs the category prior, MDD 0.053), every family of design §9.2 and the gate are unchanged.**

* **Rule.** For every map of every model *and* for the category prior, the work-frame cells in the
  outer 10 % band of the image (rows < 0.1 H or ≥ 0.9 H, columns < 0.1 W or ≥ 0.9 W, rounded) are set
  to 0 before every metric; GT boxes, units, thresholds *t* (the frozen dev values), the frozen dev
  prior and the bootstrap are unchanged. No unit of the pool-dev set has its GT boxes wholly inside the
  band (0 / 206 phrase units, 0 / 200 category units).
* **Family B (secondary, own Holm family, α = 0.05):** ΔPG vs the border-masked prior for G-FUSE
  (T-phrase), G1 (T-phrase, 3 seeds), G1-cls, C4-lab and K-ENS2 on pool-confirm; same credit rule
  (CI excludes 0, all seeds share the sign). Recall@IoU, mIoU, CNR, energy and per-category values
  are reported descriptively for every model under the same rule. Test part: descriptive only.
* **Dev values (descriptive):** ΔPG G-FUSE −0.238 [−0.322, −0.160]; G1 −0.293 [−0.382, −0.214];
  G1-cls −0.118 [−0.214, −0.026]; C4-lab −0.133 [−0.228, −0.042]; K-ENS2 +0.115 [0.039, 0.190].
  MDD on pool-confirm (dev SE scaled to 604 subjects): 0.057, 0.058, 0.066, 0.067, 0.053
  (`results/experiment4/mdd_addendum.json`, keys `B:`).
* It answers only whether the EVA border-token artefact (high-norm background tokens) drives the low
  pointing of EVA-based maps; it cannot rescue a failed primary.

## A-E4-5 (2026-11-20, user decision): D-E4-2 resolved

1. **Exploratory attribution methods dropped.** Grad-CAM++, occlusion sensitivity (§3.1) and the
   Chefer et al. attention explainability (§3.2) are removed from Experiment 4. They were exploratory
   and fed no endpoint, family or gate criterion. Limitation: maps are gradient-based only.
2. **Test-part RAD-DINO systems built** (`exp4_worker.py gen --model G-ENC`, `krad`), rehearsed on the
   val `valsyn` part only (no pool access for RAD-DINO systems, design §1.1):
   * G-ENC: frozen Exp 2b checkpoint (`TEST_FREEZE.json`, sha-checked), C2-lab injected labels as
     G-FUSE, live RAD-DINO (own BitImageProcessor: shortest edge 518, centre crop 518; fp16), gradient ×
     activation at the 37 × 37 last-layer patch tokens (before the 145-token pooling), mapped by the
     exact `resize_crop` inverse; units whose GT has no overlap with the crop are excluded for that
     model and counted (§9.4). C0 test reports are generated inside the G-ENC access (not re-read from
     Exp 2b) so that every model uses the same pipeline; no extra access.
   * K-RAD × 3 (frozen heads, sha-checked): gradient × activation of the category logit at the same
     RAD-DINO tokens. K-ENS3 map = ReLU of the sum of its members' signed maps on the work frame
     (C2 / C1 pre-ReLU Grad-CAM, K-RAD signed gradient × activation); probabilities = seed-matched
     logit mean as in Exp 2b. OP regions from these maps. The planned 2 accesses are logged as
     `RAD-DINO` and `K-RAD`; the C2_s / C1_s probabilities on the K-ENS3 OP images are computed
     inside the K-RAD access (their other conditions come from the planned C2 / C1 accesses).
   * Thresholds (no dev data exist for these models): G-ENC uses G-FUSE's frozen *t*, K-RAD and K-ENS3
     use K-ENS2's frozen *t*; the frozen dev prior applies.
3. GREEN is not run on the test part (design D8 covers pool C0 reports; budget, A-E4-3). Planned
   test-part accesses stay 21 (18 of §12.1 + G-ENC 1 + RAD-DINO / K-RAD 2).
