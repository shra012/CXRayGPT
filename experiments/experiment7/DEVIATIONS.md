# Experiment 7: amendments and deviations log

Amendments (A-E7-n) and deviations (D-E7-n) to `DESIGN.md` (verbatim promotion of `DESIGN_DRAFT.md` + the
decision record of 2026-11-18). Append-only. Nothing here changes a model, checkpoint, threshold or
calibration map, and nothing was chosen from a test-split or external-set result. A-E7-1 (S2 within AP) is
in the design itself.

## A-E7-2 (2026-11-18, build): IU X-ray source = Hugging Face mirror

The official NLM Open-i download link was broken. IU X-ray was taken from the Hugging Face mirror
`ykumards/open-i` (5 parquet shards, SHA256SUMS verified; licence field CC BY-ND 4.0): 3,851 reports
(the design's 3,955 counts the NLM release), 3,689 with a frontal image (`img_frontal`). The mirror's images
are JPEG re-encodings (median about 2,050 x 2,048 px), not the NLM PNGs: one more lossy step before our
storage rule. Exclusions: no frontal image 162, both FINDINGS and IMPRESSION empty 25 (2 overlap) ->
**3,666 studies**. Stored by the MIMIC-CXR-JPG rule (grey, LANCZOS long side 1,024, JPEG q95, code
`download_mimic_jpg.process_image_bytes`). Reference text = FINDINGS + " " + IMPRESSION, original
(`XXXX` kept, no lateral-sentence removal; D8). Build record `build/iu_build.json`.

## A-E7-3 (2026-11-18, build): LLaVA-Rad on IU treated as contaminated (D12)

The LLaVA-Rad paper says Open-I was held out; its model-card data summary lists Open-I as training data.
Conservatively IU is contaminated for LLaVA-Rad: every G-ENC - LLaVA-Rad contrast on IU is descriptive.
X-rep becomes 4 tests (G-ENC - LLaVA-Rad and G-ENC - G1 on CheXpert test and VinDr); X-sec becomes 1 test
(RadGraph F1 on IU, G-ENC - G1). CheXpert test and VinDr test are clean for LLaVA-Rad. See `CONTAMINATION_E7.md`.

## A-E7-4 (2026-11-18, build): subgroup definitions made operational

- S6 "fallback" = `report_target_source` not in {both, findings, impression} (292 `fallback` + 1
  `last_paragraph` = the design's 293).
- S2 "missing or placeholder" = empty description or the literal placeholder `Performed Desc` (15 + 2 =
  the design's 17 test AP studies).
- S8 age uses `StudyDate` year (MIMIC shifted dates, consistent with `anchor_year`).
- S5 has no val counterpart (all MS-CXR subjects are held out to test), so no val interaction MDD exists for S5.

## A-E7-5 (2026-11-18, build): robustness parameter scales and the val sweep grid

Fixed in `xraybench/exp7_corruptions.py` before any model output: R1 sigma (grey levels), R2 sigma (px),
R3 OpenCV JPEG quality, R4 target long side (INTER_AREA down, INTER_LINEAR up), R5 |log gamma| with seeded sign,
R6 degrees with seeded sign (bilinear, black border). Val sweep (descriptive) levels: SSIM 0.975 / 0.95 / 0.85 /
0.70 / 0.55 (the middle three = the frozen test levels) and rotation 2.5 / 5 / 10 / 15 / 20 degrees. Where a
target SSIM is not reachable inside the bracket (R3 JPEG at q = 1 stays near 0.70), the bracket end is used and
flagged `reachable: false` in `build/robustness_levels.json`.

## A-E7-6 (2026-11-18, build): external pipeline implementation and guard extension

External images and corrupted MIMIC images run through the unchanged Experiment 3 / arm-E engines
(`exp3_worker`, `exp3_arm_e_worker`, `exp3_arm_e_generate`, `generate_reports --conditions`) via
`scripts/exp7_worker.py`, which adds two image kinds (`corrupt`, `file`), re-labels every test access the
engines log as `experiment7` / `exp7:<model>`, and gates every external step with
`xraybench.exp7_external.guard_external_access` (analysis freeze must list the dataset manifest SHA-256;
`experiments/experiment7/external_access_log.csv`). Inside the engines external rows carry the split label
`val` (pseudo-manifest rows added in memory); the external log is the record of the access. LLaVA-Rad runs
through `external_models.LlavaRadAdapter` (path input). Pre-freeze format checks (<= 20 images, no metric,
outputs deleted) are logged with `kind=format_check` and do not count.

## A-E7-7 (2026-11-18, build): VinDr label set from counts

VinDr test consensus labels (3,000 images) mapped by the fixed table: Edema 0, Fracture 13, Pneumothorax 18
positives -> counts only; Support Devices not annotated; Enlarged Cardiomediastinum descriptive only. The
classification endpoint is therefore **macro-AUROC-7** (the protocol-9 labels with >= 30 positives: Atelectasis,
Cardiomegaly, Consolidation, Lung Opacity, No Finding, Pleural Effusion, Pneumonia; `build/vindr_labels.json`)
instead of the design's "macro-AUROC-8"; report label F1 uses the 9 non-descriptive labels with >= 30 positives. Fixed from counts before any inference.

## D-E7-1 (2026-11-18, build): RAD-DINO image list re-downloaded

`training_images.csv` was not kept locally after Experiment 2b; it was re-downloaded from the same revision
(`110cbc18`) to `data/external/rad-dino-list/` (git-ignored). No effect.

## D-E7-2 (2026-11-19, val preflight): L* condition template

The first preflight run built the L* (G3-C2lab) condition manifest with template `label_injected`, which the
engine refuses for G3 (its template is `label_only`, as in Exp 3 arm E). Fixed in `scripts/exp7_worker.py
conditions`; the preflight resumed (finished steps skipped). The run had also been interrupted by a session
stop; nothing was scored. Val only, no effect.

## A-E7-8 (2026-11-19, build): CheXpert test label set from counts

CheXpert test consensus labels (`groundtruth.csv`, 500 studies, public labels repository; images pending):
Consolidation 29, Fracture 5, Lung Lesion 8, Pleural Other 4, Pneumonia 11, Pneumothorax 9 positives -> counts
only. Classification endpoint = **macro-AUROC-7** over the protocol-9 labels with >= 30 positives (Atelectasis,
Cardiomegaly, Edema, Lung Opacity, No Finding, Pleural Effusion, Support Devices); report label F1 over the 8
labels with >= 30 positives (`build/chexpert_test_labels.json`). Fixed from counts before any inference.
