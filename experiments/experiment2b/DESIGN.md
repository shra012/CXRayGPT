# Experiment 2b, step 1: better injected labels (G1-C2lab). Pre-registration

Status: **PRE-REGISTERED 2026-11-10, before any Experiment 2b training, label building or
generation.** This file is committed before the step-1 queue starts. Later changes go to
`experiments/experiment2b/DEVIATIONS.md` as dated entries; this file is not edited after
that commit except to fix typos that do not change meaning.

## 0. Scope and standing rules

- **Purpose.** Experiment 2b is a follow-up study (user decision 2026-10-26, resumed
  2026-11-10) that tries to close the gap between our system (G1) and LLaVA-Rad. Step 1 asks
  one question: does a stronger injected-label source improve G1's reports?
- **Validation only.** The val split is the development set of Experiment 2b. All tuning,
  selection and go/no-go decisions in this step use val, and nearly all use the frozen
  2,500-study val selection subset. **No test-split access of any kind**: no test feature
  cache, inference, generation, labelling or evaluation. The `xraybench` guard is never
  called with `--test-run`. A future test evaluation happens **once**, for a final system,
  in a separately pre-registered step that is not part of this file.
- **Experiment 2 is complete and frozen.** No file under `experiments/experiment1/` or
  `experiments/experiment2/` is edited. Experiment 2 run outputs (checkpoints, label sets,
  generations, CheXbert labels, RadGraph scores) are read only. Experiment 2b writes to
  `experiments/experiment2b/` (run outputs under `experiments/experiment2b/runs/`,
  git-ignored).
- **Data rules (PhysioNet DUA).** Local models only. No report text or row-level data is
  printed or committed; committed files hold aggregates only.
- **What is already known (val outputs seen: yes, from Experiment 2).** Every Experiment 2
  val number is known, including those of the comparator: G1 seed 20261015 scores
  CheXbert micro-F1-14 = 0.3557 [0.3361, 0.3740] at ckpt50 (its A13 choice) and 0.3241 at
  ckpt100 on the val selection subset. Across G1's three seeds, the A13-selected
  val-subset values are 0.3557, 0.3097 and 0.3909: a range of 0.081 and SD ≈ 0.041. The
  label sources are known too. C4-lab full model: full-val macro-AUROC-9 0.781 (Exp 2
  PHASE3_SUMMARY). C2 seed 20261015: 0.842 (PHASE1_SUMMARY). No G1-C2lab output and no
  C2 out-of-fold label exists when this file is written.

## 1. Variant

**G1-C2lab** is the G1 recipe with one change: the injected labels come from the ConvNeXt-T
classifier C2 instead of C4-lab, both in training prompts (cross-fitted, out of fold) and at
inference (full model).

| Item | G1 (Exp 2, comparator) | G1-C2lab (this step) |
|---|---|---|
| Generator recipe | P3, P6, P7, P8 (+ P11/P12 allocator) | identical |
| Generator train set | `generator_train_40pct.csv` (35,106 studies; SHA-256 verified) | identical |
| Seed | 20261015 | 20261015 (probe seed) |
| Optimisation | AdamW 1e-4, wd 0.01, 3% warm-up, cosine, clip 1.0, micro-batch 8 × accumulation 2 (effective 16), 1 epoch, bf16, gradient checkpointing, LoRA r16/α32/0.05 on 7 module types, 2·BCE + LM | identical |
| Prompt template | `label_injected` (SHA-256 `4f973a33…a637`, recorded per P3) | identical file and hash |
| Checkpoints | 50% (step 1098) and 100% (step 2195) | identical |
| Training-prompt labels | C4-lab out of fold (A14) | **C2-lab out of fold (§2)** |
| Inference (val) labels | C4-lab full model, seed 20261015, val F1-max thresholds (P1) | **C2 full model seed 20261015, its P1 params (§2)** |
| Decoding | greedy, 160 new tokens, `###`/EOS stop, bf16 non-quantised modules, batch 40, length bucketing, continuous loop (P7/P8) | identical (allocator cap see §6) |

Only the label source differs. The comparison therefore estimates the effect of changing the
label source as a whole: training prompts and inference labels together.

## 2. Label source C2-lab

### 2.1 Cross-fitted out-of-fold training labels

- **Folds.** K = 5 patient folds of the generator set, the existing `cv_fold` column of
  `generator_train_40pct.csv` (A14). No new split.
- **Fold model k.** ConvNeXt-T (C2), trained on **locked train minus every study of the
  fold-k generator patients** (`xraybench.cached_classifiers.crossfit_partitions`: about
  80.7 k studies; patient-disjoint from fold k, checked in code). It then predicts the fold-k
  generator studies.
- **C2 settings (P2), unchanged:**
  - ImageNet init; zero-pad to square, area resize to 224 px; light affine augmentation
    (rotation ±7°, translation ±5%, scale 0.95–1.05), no flips;
  - BCE (mean, no pos_weight); AdamW lr 1e-4, wd 0.05; 5% linear warm-up then cosine;
  - bf16 autocast, batch 64 (eval 128), channels-last, 8 loader workers;
  - seed 20261015 for init, data order and augmentation.
- **Fixed epoch count, no early stopping.** The schedule horizon is the P2 maximum of
  10 epochs over the fold's training set, as in C2. Training stops after a fixed **4
  epochs**, and the weights at the end of the 4th epoch are the fold model. Why 4: the
  median C2 best epoch in Phase 1 is epoch index 3 (0-based; seeds 20261015/16/17 →
  3, 2, 3). Index 3 means 4 completed epochs, and the full C2 seed-20261015 model was also
  selected after 4 epochs. Val plays no part in choosing the fold weights. No val
  evaluation runs before the 4th epoch ends.
- **Fold binarisation (as the C4-lab folds, A14).** Each fold model predicts full val once,
  after its 4th epoch. Per-label temperature scaling is fit on full val (P1), then the
  per-label F1-max threshold on calibrated val (ties → lowest). The code is
  `cached_classifiers.fit_label_params` and `binarize_with_params`. These params binarise
  the fold-k probabilities.
- **Prediction inputs.** The fold-k generator studies are read with the deterministic eval
  transform (no augmentation), as val is.

### 2.2 Inference (val) labels

- **Source.** The existing full C2 seed-20261015 model,
  `experiments/experiment2/runs/c2_convnext_tiny_224_seed20261015`. It was trained on full
  locked train, and its best epoch (index 3) was chosen on full val in Exp 2. Its existing
  full-val predictions are used, unchanged.
- **Binarisation.** The model's frozen Exp 2 P1 params, `params_val.json`: temperature
  calibration fit on full val, then F1-max thresholds on calibrated val.
- **Integrity checks.** Before the params are used, two SHA-256s must match the run record:
  the val predictions file, and the predictions hash recorded inside the params. No
  inference is rerun.
- **Asymmetry.** It is the same kind as in Exp 2 for C4-lab, and stated here, not corrected:
  - the full model saw 100% of locked train, each fold model about 92%;
  - the full model's epoch was chosen on val, the fold models' epoch is fixed.

  In both arms the val labels are fit in-sample on val (P1), so they are optimistic to the
  same degree as in Exp 2.

### 2.3 Label-set format and leakage guard

- **Format.** The label set is written in the C4-lab format, as a directory:
  - `crossfit_train_labels.csv`: 35,106 rows, with `cv_fold` and `source_fold_model`;
  - `val_labels.csv`: 11,218 rows;
  - `params_fold{1..5}.json` and `params_full.json`;
  - `label_manifest.json`, which records the SHA-256 of every file and of the source
    checkpoints.
- **Generator side.** `train_generator.py` and `generate_reports.py` read this directory
  unchanged, and their existing guards apply:
  - `InjectedLabels.from_labels_dir` verifies the hashes and requires the matching seed;
  - `check_training_labels` requires every generator study to be labelled by the fold
    model that excluded its fold (`source_fold_model == cv_fold`);
  - val labels must not come from a fold model.
- **Assembly refuses** a fold run if any of these hold:
  - its record is not C2-lab fold k at seed 20261015;
  - its training set is not "locked train minus fold k";
  - it was not trained for exactly the prespecified 4 epochs;
  - its fold-label file changed after training.

## 3. Comparator

- **Comparator: G1 seed 20261015 at its A13-selected checkpoint (ckpt50).** Its existing
  Exp 2 val-subset outputs are reused, read only:
  - generations `G1_seed20261015_valsel_ckpt50`;
  - CheXbert labels;
  - RadGraph per-study scores.

  Nothing is regenerated.
- **Same population.** Both arms are scored on the identical 2,500-study val selection
  subset: `val_selection_subset.csv`, SHA-256 checked by the harness (P6(7)).

## 4. Checkpoint selection (A13 rule, unchanged)

- G1-C2lab generates the val selection subset at both ckpt50 and ckpt100.
- The checkpoint with the higher CheXbert micro-F1-14 (U-Zero, `target_original`
  reference) is selected; ties → ckpt100.
- The comparator was chosen by the same rule on the same subset. Both arms therefore carry
  the same "best of two" optimism, and the paired contrast is between two selected
  checkpoints, as in Exp 2.

## 5. Endpoints, analysis and decision rule

- **Primary endpoint.** CheXbert micro-F1-14. Labels of the generated report are compared
  with CheXbert labels of `target_original`, using the U-Zero policy. The reference label
  file is the existing Exp 2 `ref_target_original_val.csv`.
- **Co-endpoint.** RadGraph F1: `radgraph` model, `partial` reward (`radgraph_f1`), reference
  `report_target` (P9). A study scores 0 when either text is empty or has no entity.
- **Analysis.** Δ = G1-C2lab − G1, both at their A13 checkpoints, on the val selection
  subset. The method is the paired patient cluster bootstrap of `xraybench`
  (`evaluate_predictions.py compare --split val --study-list val_selection_subset.csv`,
  B = 2000, bootstrap seed 20261015), with 95% percentile CIs. CheXbert F1 and RadGraph F1
  use the same resamples.
- **Prespecified go/no-go:**
  - **GO (proceed to 3 seeds)** only if all three hold:
    - Δ CheXbert micro-F1-14 ≥ +0.02 (point estimate);
    - the 95% CI of that Δ excludes 0 (lower bound > 0);
    - Δ RadGraph F1 ≥ 0 (point estimate).
  - **NO-GO** otherwise. G1-C2lab is not extended to more seeds in step 1, and the result
    is reported as it is.

  GO only means that seeds 20261016 and 20261017 are trained, with labels cross-fitted
  per seed exactly as here. That 3-seed extension is not part of this file and would get
  its own short pre-registration.
- **Interpretation limit (stated in advance).** The bootstrap CI covers val sampling only,
  not seed-to-seed variation. In Exp 2, G1's own seed SD on this subset was about 0.04
  micro-F1-14. A single-seed Δ of +0.02 is therefore a screening signal, not evidence of an
  effect, and the report will say so whichever way the rule falls.
- **Secondary and descriptive (no decisions).** These come from the same compare and
  evaluate outputs:
  - CheXbert micro-F1-5, macro-F1-14 and macro-F1-5;
  - per-label F1;
  - the U-Ones policy;
  - the `report_target` CheXbert reference;
  - RadGraph `simple` and `complete`;
  - both G1-C2lab checkpoints;
  - mean generated length and the stop-reason counts.

## 6. Diagnostics (descriptive; no decisions)

- **D1. OOF label quality, C2-lab vs C4-lab (seed 20261015).** On the 35,106 generator-train
  studies, the out-of-fold binary labels are compared with the manifest U-Zero labels:
  - micro-F1-14 and macro-F1-14, micro-F1-9, per-label F1, precision and recall;
  - mean positives per study (vs the reference), exact-match rate and cell agreement.

  The same is computed for the out-of-fold probabilities: macro-AUROC-9 and -14. On full
  val, the inference labels of each source are compared with the val U-Zero labels.
  Agreement between the two sources is reported as cell agreement and per-label Cohen κ.
  Only aggregates are reported.
- **D2. Label copying.** For each arm on the val subset, the generated report's CheXbert
  U-Zero labels are compared with the labels injected into its prompt:
  - per label and pooled over the 14 labels:
    - P(generated positive | injected positive) ("copy recall");
    - P(injected positive | generated positive) ("copy precision");
  - cell agreement and the exact-set match rate;
  - mean positives, generated vs injected.

  This shows how far G1's reports follow the injected labels. Stronger labels help only to
  the extent that they are copied.

## 7. Compute and GPU rules

- **One GPU process at a time**, on an RTX 3080 Ti Laptop 16 GB under WSL2. A sequential
  queue (`scripts/exp2b_step1.py`) runs the jobs. It reuses the Exp 2 queue runner, with
  skip-if-done outputs, one status file and per-job logs.
- **VRAM limit.** At most 14,848 MiB, measured by nvidia-smi. The measured value includes
  about 1.2 GB used by Windows-side applications. The queue stops after any job whose
  nvidia-smi or torch peak is above the limit.
- **Before each GPU job,** total GPU memory in use must be below 2,560 MiB, meaning other
  usage ≤ about 2.5 GB. The queue waits up to 2 h, then stops and reports.
- **nvidia-smi** is logged every 10 s per GPU job (`experiments/experiment2b/logs/`).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set for torch ≥ 2 environments only
  (P12). It is not set for the `xraygpt` CheXbert environment.
- **Generation allocator cap.** The torch allocator cap (`--vram-cap-mib`) is
  **12,288 MiB** instead of P7's 14,336, which leaves room for the Windows-side usage
  inside the 14,848 MiB nvidia-smi limit. Like P7's cap, this is a memory setting with no
  numerical effect: batch 40, bf16, bucketing and the continuous greedy loop are
  unchanged. The comparator's peak allocation was 9.6 GB.
- **Generation out of memory.** The job is rerun once with identical settings after other
  GPU usage has been checked. If it fails again, it runs at batch 32 and a deviation is
  logged. A batch change is a bf16 batch-composition effect only (P13) and is reported as
  such.
- **Laptop sleep and restarts.** Every job is skip-if-done. Neither trainer can resume
  mid-run, so on a queue restart an incomplete fold or generator run directory (no
  `finished_utc`) is moved aside (`.incomplete-<UTC>`) and that job restarts from scratch.
- **Estimated GPU time:**

  | Block | GPU-h |
  |---|---:|
  | 5 C2 fold models (4 epochs × about 4.0 min, plus val and fold prediction) | about 1.6 |
  | G1-C2lab training (G1 seed 20261015 took 5.4 h) | about 5.4 |
  | 2 × 2,500-study val-subset generations | about 0.9 |
  | CheXbert + RadGraph scoring | < 0.1 |
  | **Total** | **about 8 GPU-h** |

## 8. Code and outputs

- `scripts/exp2b_cnn_crossfit.py`:
  - `train-fold`: one C2-lab fold model, fixed 4 epochs, then val and fold-k predictions
    and fold labels;
  - `assemble-labels`: the C4-lab-format label set from the 5 folds and the full C2 run;
  - `label-quality`: D1;
  - `copy-diagnostics`: D2.
- `scripts/exp2b_step1.py`. The step-1 queue (`run`, `--dry-run`) and the `summarize`
  command. `summarize` applies the §5 rule to the `compare` output and writes
  `experiments/experiment2b/step1_results.json` (aggregates only).
- Existing scripts are used unchanged: `train_generator.py`, `generate_reports.py` and
  `evaluate_predictions.py` (`chexbert-label`, `radgraph-score`, `evaluate`, `compare`).
- **Run outputs** (git-ignored) go to `experiments/experiment2b/runs/`:
  - `c2lab_seed20261015_fold{k}/` and `c2lab_labels_seed20261015/`;
  - `G1-C2lab_seed20261015/`;
  - `generations/`, `scoring/`.
- **Status file.** `experiments/experiment2b/logs/step1_queue.status`.
- **Results.** `experiments/experiment2b/STEP1_RESULTS.md` (aggregates only), written after
  the queue finishes.
