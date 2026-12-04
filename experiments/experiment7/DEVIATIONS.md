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

## A-E7-8 (2026-11-19, build): CheXpert test label set from counts [SUPERSEDED by design amendment "A-E7-1 (2026-11-19)": CheXpert test images unavailable; the test labels stay unused]

CheXpert test consensus labels (`groundtruth.csv`, 500 studies, public labels repository; images pending):
Consolidation 29, Fracture 5, Lung Lesion 8, Pleural Other 4, Pneumonia 11, Pneumothorax 9 positives -> counts
only. Classification endpoint = **macro-AUROC-7** over the protocol-9 labels with >= 30 positives (Atelectasis,
Cardiomegaly, Edema, Lung Opacity, No Finding, Pleural Effusion, Support Devices); report label F1 over the 8
labels with >= 30 positives (`build/chexpert_test_labels.json`). Fixed from counts before any inference.

## Numbering note (2026-11-19)

`DESIGN_DRAFT.md` uses "A-E7-1" twice: for the S2 within-AP subgroup (section 4) and for the appended
amendment "CheXpert test -> CheXpert validation (secondary)". This log keeps the S2 meaning for A-E7-1 and
refers to the appended one as **A-E7-1b**. A-E7-2 ... A-E7-8 here are numbered after both.

## A-E7-9 (2026-11-19, build): CheXpert validation set built (implements A-E7-1b)

CheXpert Plus `png_valid`: 234 images, 200 studies, every study has a frontal image -> 200 studies (lowest
frontal file name; no AP/PA field used). Reference = CheXpert Plus `report_fixed.json` labels of the selected
frontal image, U-Zero (1.0 positive). In 26 studies the per-image label rows differ between the study's
images; the selected frontal image's row is used (fixed rule, no model output). Positives: only Atelectasis 31,
Edema 47, Lung Opacity 89, Pleural Effusion 81, Support Devices 121 reach 30 -> macro-AUROC-5 / label F1 over
these 5; all other labels counts only (`build/chexpert_valid_build.json`). Contamination: G-ENC, K-ENS3, K-RAD
(RAD-DINO saw CheXpert valid) and, conservatively, LLaVA-Rad (its model card lists CheXpert Plus images and
reports, which include valid) are descriptive only; G1, C1, C2 clean. Families: X-rep = G-ENC - LLaVA-Rad and
G-ENC - G1 on VinDr (2 tests); X-cls = K-ENS3 - C2 on VinDr (1 test); every CheXpert-valid row is descriptive
except clean single-system estimates (G1, C1, C2), which are descriptive as well (no test). External accesses:
IU, VinDr test, CheXpert valid = 10 each, 30 in total (unchanged).

## D-E7-3 (2026-11-19, build): committed JSON hygiene

The pre-push hook rejected an 8-digit integer (a 12-gram count) in `build/contamination_checks.json`. All
committed Exp 7 aggregates are now written through `exp7_external.safe_aggregate` (integers >= 10,000,000 as
comma-formatted strings, floats rounded to 6 decimals). Existing build JSONs were rewritten in place; values
unchanged up to rounding.

## D-E7-4 (2026-11-20, val): val chain stalled about 22 h (infra only)

`runs/chain_val.sh` waited for the MIMIC-val preflight with `while pgrep -f "exp7_pipeline.sh .../preflight/mimic_val"`.
That pattern also matched a stale watcher shell whose own command line contained it, so the wait never
ended although the preflight had finished ("pipeline done"). With the user's approval the coordinator killed
the watcher at about 18:45 UTC; the chain then continued (IU format check, R-val). No output changed; no
effect on results. Future waits use PID files or a self-excluding pattern (`pgrep -f '[e]xp7_pipeline...'`).

## D-E7-5 (2026-11-20, val preflight): results and LLaVA-Rad VRAM

External-pipeline preflight on 16 MIMIC val studies (stored JPEGs read as external files; `build/preflight_mimic_val.json`):
every system produced 16 non-empty outputs; classifier probabilities match the stored val predictions (max |dp|
C1 0.0005, C2 0.0016, C4-lab 0.0029, K-RAD 6e-7; C2-lab labels 99.1%, C4-lab labels 100%); RAD-DINO array path
bit-identical on 8/8. Exact text match with the stored val generations: G-ENC 75%, G1 88%, L* 75% (batch
composition changes bf16 numerics, as the Exp 3 C0r noise floor showed); not a pipeline error. LLaVA-Rad peaked at
13,921 MiB allocated, above the 12,288 MiB agent cap but below the 14,848 MiB stop rule its Exp 2 / Exp 8 runs used
(14.3 GB measured); it cannot run under 12,288 at fp16 batch 1. External LLaVA-Rad runs need the user's go-ahead
for this cap (or are dropped first under the D9 reductions).

## D-E7-5a (2026-11-21, user decision): LLaVA-Rad allowed above the 12,288 MiB cap

The user approved LLaVA-Rad runs above the 12,288 MiB agent cap (about 14 GB, fp16 batch 1), as in Exp 2 / Exp 8.
It still runs as the only GPU job (scripts/gpu_lock.sh) with VRAM recorded per run. Affects LLaVA-Rad only.

## D-E7-6 (2026-11-28, val R-val): G-ENC generation OOM at the 12,288 MiB cap

The R-val G-ENC generation (15,500 rows, batch 24) stopped with CUDA OOM at the 12,288 MiB allocator cap
(7.1 GiB allocated + 4.9 GiB reserved: fragmentation). `scripts/exp7_pipeline.sh` had not set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which the Exp 3 runners set for every xrb-llm GPU job. Fixed;
rerun at the frozen batch 24 (step down to 16 via `GENC_BATCH` only if it fails again). Val only, nothing scored.

## Freeze record (2026-12-01, user decisions; written 2026-12-02)

The user decided on 2026-12-01 (asked directly by the main session, AskUserQuestion):
1. Level-3 robustness settings are kept as designed (no amendment). The report treats L1-L2 as the realistic
   range and notes that L3 is extreme for blur (sigma 46 px) and resolution (11 px). The R-val results were seen
   before this decision; no level was changed.
2. IU-Xray and CheXpert valid are treated as contaminated for LLaVA-Rad (descriptive only on those sets).
3. Go-ahead for the analysis freeze and all single-use runs: 17 MIMIC test accesses (T1-T17; T16 LLaVA-Rad above
   the 12,288 MiB cap per D-E7-5a) and 30 external accesses (IU, VinDr test, CheXpert valid), once each, results
   reported whatever they are.
The work paused on 2026-12-01 before the freeze was written (no access in between). DESIGN.md is promoted as a
verbatim copy of DESIGN_DRAFT.md in the same commit. The freeze steps were run by the main session because the
permission system blocked them for the Exp 7 agent.

## D-E7-7 (2026-12-02, before the first single-use access): access logging granularity
The frozen plan counts logical steps (MIMIC T1-T17; external 10 per dataset). The engines log one row per
invocation, and several steps need more than one invocation: the feature cache is two (EVA/Q-Former and
RAD-DINO), each classifier is three seeds, and the K-ENS3 ensemble (which reads only this run's own classifier
outputs) logs one more test row under T12. Every logged row carries its plan number in the reason
("Exp7 planned access T<n>/17: ..." in `experiments/test_access_log.csv`, "Exp7 planned external access <n>/10
(<dataset>): ..." in `external_access_log.csv`). G-ACCESS-7 therefore checks the set of distinct plan numbers
(17 MIMIC; 10 per external dataset) and that no plan number has a row outside its stated invocations; it does
not compare raw row counts. No step is repeated to change a result. Code: `scripts/exp7_pipeline.sh` MODE=test /
MODE=external, `scripts/exp7_worker.py` (test LLaVA-Rad on corrupted images is written once as lossless PNG under
the git-ignored `data/cache/exp7/llava_png/` and read by path, so LLaVA-Rad keeps its own preprocessing).
For IU the evaluation step (10/10) is two invocations: RadGraph scoring of the generated reports against the IU
reference text (`scripts/exp7_eval.py radgraph`, GPU, xrb-radgraph venv (/home/shravan/venvs/xrb-radgraph), own annotation cache under
`data/cache/exp7/`) and the metric evaluation (`scripts/exp7_eval.py external`); both log under 10/10.
Code written after the freeze implements the frozen analysis without changing any endpoint, label set, level,
family or system: `scripts/exp7_subgroups_eval.py` (T1-T8), `scripts/exp7_eval.py` (external 10/10 and T17),
the MODE switch in the pipeline and the LLaVA-Rad corrupt-image path in the worker. The frozen code hashes in
ANALYSIS_FREEZE.json stay as the record of the pre-access state; the post-freeze commit is cited in the results.
Preflight on val only: argument order checked by an expected refusal (`--test-run` on val), LLaVA-Rad on 3
corrupted `audit_val` images, subgroup evaluation S1-S8 on the official-validate stratum, external evaluation
and RadGraph on the 16-study MIMIC val preflight run, robustness evaluation on the R-val outputs.

## D-E7-8 (2026-12-04, after the single-use runs): CheXpert valid reference not usable
All classifiers score macro-AUROC-5 of 0.53-0.54 on CheXpert valid, close to chance, including K-RAD whose
encoder saw CheXpert. A structural check of the reference that uses no score shows why: the CheXpert Plus
`report_fixed.json` labels (A-E7-9), which should be identical across the images of one study, differ inside
27 of the 31 multi-image studies. Image-to-label alignment of that file is therefore not trustworthy. CheXpert
valid was descriptive only (no hypothesis test), so no frozen family is affected. It is reported as unusable,
with no rerun and no re-mapping; using it would need a radiologist-label source (original CheXpert `valid.csv`)
and a new, documented access.
