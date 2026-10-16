# Experiment 2: fair baselines and factorial architecture ablation (final design)

Status: **FINAL 2026-10-16**, prespecified before any Experiment 2 model is trained beyond
pipeline smoke tests and before any test access (`experiments/test_access_log.csv` does
not exist yet). It supersedes `DESIGN_DRAFT.md`. User decisions D1–D9 (2026-10-16) are
binding.

This design inherits every rule of the frozen `experiments/experiment1/EVALUATION_PROTOCOL.md`
(SHA-256 `26db0136…7856`, `FREEZE.md`). Departures are logged as amendments A11–A16 in
`PROTOCOL_AMENDMENTS.md`. The frozen protocol file is not edited.

Companion documents:
- `ARCHITECTURE.md`: the legacy system and the trainable-module and loss-path matrix.
- `CONTAMINATION.md`: weight verdicts.
- `BENCHMARK.md`: measured GPU throughput.
- `subsets/subsets_summary.json`: the frozen data subsets.

## 1. Fixed inputs

| Item | Value |
|---|---|
| Cohort | `locked_cohort/manifest.csv`, SHA-256 `ed6a787c…e733`. Condition B (one frontal image per study). train 27,380 patients / 87,765 studies; val 3,596 / 11,218 (official 483 / 1,583; carve-out 3,113 / 9,635); test 289 / 2,986 |
| Labels | 14 outputs, U-Zero CheXpert table; manifest `label_*` |
| Classification endpoint | macro-AUROC over the 9 protocol labels (§5.1), full test |
| Report endpoint | CheXbert micro-F1-14. Labels of the generated report are compared with CheXbert labels of `target_original`. Training target text is `report_target` (`target_gilbert_v2_valsel`) |
| Seeds | 20261015, 20261016, 20261017 for every trainable variant. Seed *s* of one variant is paired with seed *s* of every other |
| Statistics | paired patient cluster bootstrap, B = 2000, seed 20261015; seed-averaged point estimates; between-seed SD and range reported separately (§6) |
| Thresholds | per label and per seed, F1-max on full val, ties → lowest; frozen before test. Youden-J as a sensitivity analysis |
| Calibration (fixed for Exp 2) | per-label temperature scaling, fit on full val per seed. Uncalibrated metrics are reported as well. AUROC endpoints are unaffected |
| Harness | `xraybench` (`scripts/evaluate_predictions.py`) for every row. Test access only through its guard (§9) |

### 1.1 Frozen data subsets (`subsets/`, built by `scripts/make_experiment2_subsets.py`)

| Subset | Definition | Patients | Studies |
|---|---|---:|---:|
| **Generator train** `generator_train_40pct.csv` (A12) | Locked-train patients in the frozen balanced order of the Exp 1 train subset (`train_subset_manifest.csv` `patient_rank`, seed 20261015). This is the smallest patient-boundary prefix with ≥ round(0.40 × 87,765) = 35,106 studies | 11,235 | 35,106 |
| **A6 prefix** `a6_train_prefix50.csv` (A16) | Same order and cut rule at 50%. It contains the generator set | 14,003 | 43,882 |
| **Cross-fit folds** (`cv_fold` in the generator file; A14) | K = 5 patient folds inside the generator set, balanced (51 features, same-size swaps) | 2,247 each | 7,009–7,033 |
| **Val selection subset** `val_selection_subset.csv` (A13) | Exactly 2,500 val studies, whole patients, proportional by `split_source` (official 353 studies / 103 patients; carve-out 2,147 / 695), balanced sampler of `make_train_subset.select` | 798 | 2,500 |

Prevalence deviation from the parent split (U-Zero, study level):
- **Generator set vs locked train:** max |relative deviation| is 0.79% over the 9 primary
  labels and 2.2% over all 14 (Pleural Other). PA share 0.4079 vs 0.4081.
- **Folds vs the generator set:** at most 0.91% (9 labels) and at most 8.9% (14 labels,
  Pleural Other, about 59 positives per fold).
- **Val selection subset vs val:** 1.8% (9 labels) and 6.8% (14 labels, Pleural Other,
  25 positives). PA share 0.4088 vs 0.4089.

All prespecified acceptance checks pass. The CSVs are gitignored; the summary JSON and
`checksums.sha256` are tracked.

## 2. Variant table

Shared backbone for every G-variant and for C3–C5:
- **Image path:** a deterministic 224 px transform (the legacy random-crop processor is
  removed) → EVA ViT-g/14 (fp16, frozen) → BLIP-2 Q-Former + 32 query tokens (frozen
  unless stated) → `llama_proj` Linear(768→4096), initialised from MiniGPT-4.
- **LLM:** Vicuna_Radiology 7B, frozen, 4-bit NF4 with double quantisation and bf16
  compute.
- **Classifier head:** LN(4096) → Dropout 0.1 → Linear(4096→14) on the mean of the 32
  projected tokens.
- **Losses:** BCE is mean BCE without pos_weight, matching the CNNs. The multitask loss is
  2·BCE + LM (legacy weight). LM is causal cross-entropy on target tokens only; the target
  is `report_target` truncated to 160 tokens plus `###`.
- **Initialisation:** every variant starts from the same initialisation. There is no
  head-only → LoRA chaining.
- **Feature caching:** ViT and Q-Former outputs are cached once for train and val. The
  test cache is created only in Phase 7.

Generator optimisation (fixed a priori, identical for every trained generator):
- AdamW, lr 1e-4, weight decay 0.01, 3% linear warm-up, cosine decay to 0, gradient clip
  1.0.
- Effective batch 16 (micro-batch × accumulation; micro-batch set by VRAM at the Phase 2
  smoke run).
- **1 epoch** over the generator train set (35,106 studies).
- bf16 autocast and gradient checkpointing.
- Two evaluated checkpoints: 50% and 100% of the steps.

LoRA, where present: r 16, α 32, dropout 0.05, on q/k/v/o/gate/up/down in all 32 layers
(39.98 M parameters, as legacy).

Prompts (SHA-256 of each template recorded before training):
- **Label-free:** `###Patient: <Img><ImageHere></Img> Write the findings and impression of this chest x-ray report. ###Doctor: `
- **Label-injected:** the same, with `Classifier predicts: {positive labels, comma-separated, or "none"}.`
  inserted before `Write`. All labels at or above their val F1-max threshold are listed.
  There is no top-3 fallback and no 0.5 default.
- **G3:** the label-injected template without `<Img><ImageHere></Img>`.

Decoding: greedy, `max_new_tokens = 160`, stop at `###` or EOS, no repetition penalty.
This is fixed before any val generation.

Injected-label source (A14): **C4-lab**, the C4 recipe trained on full locked train,
seed-matched.
- **Inference:** labels on val and test come from C4-lab seed *s* at its own val F1-max
  thresholds.
- **Training:** each generator-train study gets cross-fitted labels. For fold *k*, the
  label model is C4-lab trained on locked train minus fold-*k* patients (same seed and
  recipe; thresholds from that model's val predictions). It predicts fold *k*.
- The fold models see 92% of locked train and the inference model sees 100%, so the
  label-error rate in training prompts approximates the rate at inference.

| ID | Role | Trainable modules | Losses | Prompt / label injection | RAG | Train data | Seeds | Checkpoint criterion | Endpoint family |
|---|---|---|---|---|---|---|---|---|---|
| **C1** | P-cls comparator (DenseNet-121, ImageNet init) | all | BCE | — | — | full locked train | 3 | best epoch, full-val macro-AUROC-9 | **P-cls** |
| C1-40 | data-matched P-cls sensitivity | all | BCE | — | — | generator train (40%) | 3 | same | P-cls sensitivity; classification family |
| C1-512 | strongest image-only (DenseNet-121 at 512 px) | all | BCE | — | — | full locked train | 3 | same | classification family |
| C2 | modern image-only (ConvNeXt-T 224, bf16) | all | BCE | — | — | full locked train | 3 | same | classification family |
| C3 | frozen features | head only (proj frozen at MiniGPT-4 init) | BCE | — | — | generator train | 3 | same | classification family |
| C4 | projection + head (= legacy `head_only`, cleanly retrained) | proj + head | BCE | — | — | generator train | 3 | same | classification family |
| C4-lab | label source (not an endpoint row) | proj + head | BCE | — | — | full locked train (+ 5 fold models on train minus fold) | 3 (+15 fold models) | same | none (input to G-variants) |
| C5 | Q-Former trainability | Q-Former + queries + proj + head | BCE | — | — | generator train | 3 | same | classification family |
| **G1** / **G1-cls** | full system | LoRA + proj + head | 2·BCE + LM | injected (cross-fitted in training; C4-lab at inference) | off | generator train | 3 | report: val-subset CheXbert micro-F1-14; cls: full-val macro-AUROC-9 (D6) | **P-rep**, **P-cls**, report and classification families |
| **G0b** | XRayGPT recipe retrained on locked data | proj only | LM | label-free | off | generator train | 3 | val-subset CheXbert micro-F1-14 | **P-rep** |
| G2 | no label injection (train and inference) | LoRA + proj + head | 2·BCE + LM | label-free | off | generator train | 3 | as G1 (report) | report family |
| G2+inj | legacy-faithful zero-shot injection | = G2 checkpoint | — | injected at inference only | off | — | 3 (G2's) | G2's checkpoint | report family |
| G3 | label-only generator (no image tokens) | LoRA | LM | injected, no image tokens | off | generator train | 3 | val-subset CheXbert micro-F1-14 | report family |
| G4 / G4-cls | LoRA off | proj + head | 2·BCE + LM | injected | off | generator train | 3 | as G1 (D6) | report and classification families |
| G5 | RAG on | = G1 checkpoint | — | injected + evidence block | **on**: legacy lexical retriever on the legacy non-MIMIC evidence corpus. Grid of 4 (top-k {3, 5} × chunking {sentence-600, char-400}) tuned on the val subset with seed 20261015, then fixed | — | 3 (G1's) | G1's checkpoint; RAG config by val-subset CheXbert micro-F1-14 | report family |
| G0a | released XRayGPT, inference only | none | — | repo prompt; generic decoding fixed a priori | off | (official train, VAL-ONLY) | — | none; no val tuning (A15) | external reference |
| EXT | LLaVA-Rad, inference only | none | — | model-card prompt; generic decoding fixed a priori | off | (official train, VAL-ONLY) | — | none; no val tuning (A15) | external reference |

Classifier settings for C1, C1-40, C1-512 and C2 (prespecified; `scripts/train_image_classifier.py`):
- **Input:** zero-pad to square, then area resize to 224 px (C1-512: 512 px). The 224 px
  input matches the system's 224 px EVA ViT input.
- **Augmentation:** light affine (rotation ±7°, translation ±5%, scale 0.95–1.05). No
  flips (laterality).
- **Optimisation:** BCE (mean, no pos_weight); AdamW (DenseNet lr 1e-4 / wd 1e-5;
  ConvNeXt lr 1e-4 / wd 0.05); 5% linear warm-up, then cosine.
- **Precision and batch:** fp16 at batch 64 (C2 bf16 at batch 64; C1-512 fp16 at batch
  16).
- **Schedule:** at most **10 epochs**, early stopping with patience 3 on **full-val**
  macro-AUROC-9.
- **Seeds:** 20261015, 20261016, 20261017.

C3, C4, C4-lab and C5 use the same loss, warm-up and cosine schedule, with lr 1e-4, wd
1e-4, at most 20 epochs (C5: 10), patience 3, on cached features.

Out of scope (§12): a Q-Former-trainable generator (D9), ViT fine-tuning, CheXagent and
MAIRA-2 (D4), and the legacy `head_only*`/`lora*` checkpoints (D4; not reported).

## 3. Primary comparisons (A11: two co-primaries, Bonferroni α = 0.025 each)

| ID | Contrast Δ | Endpoint | Population | Test |
|---|---|---|---|---|
| **P-cls** | G1-cls − C1 (seed-averaged, 3 × 3 seeds) | macro-AUROC-9 | full test, 2,986 studies | two-sided paired cluster bootstrap p < 0.025; 97.5% percentile CI is the decision interval; 95% CI also reported |
| **P-rep** | G1 − G0b (seed-averaged) | CheXbert micro-F1-14 vs `target_original` labels (U-Zero) | full test | same |

- Each co-primary is interpreted on its own. There is no gatekeeping between them.
- **Known asymmetry in P-cls.** C1 trains on 87,765 studies and G1-cls on 35,106 (D2).
  This biases P-cls against the system. C1-40 (same 40% data) is the prespecified
  data-matched sensitivity analysis, reported with its CI next to P-cls. It is not a
  separate hypothesis.
- **Secondary metrics for the primary pairs** (one Holm family, α = 0.05):
  - P-cls: 14-label macro-AUROC, macro-AUPRC-9, macro-F1-9 at val thresholds, ECE-9 and
    Brier-9.
  - P-rep: CheXbert macro-F1-14, micro- and macro-F1-5, RadGraph F1 (vs `report_target`),
    GREEN (vs `report_target`).
- **Protocol sensitivity analyses for P-cls** (reported, no extra hypothesis): S1
  (radiologist labels, 589 studies), S2 (all-blank exclusions), U-Ones, and Youden-J
  thresholds.
- **Protocol sensitivity analyses for P-rep:** CheXbert labels of `report_target` as the
  reference, and U-Ones label mapping.

## 4. Holm families (paired Δ on the same 2,986 test studies; α = 0.05 within family)

| Family | Contrasts (Δ = first − second) | Isolates |
|---|---|---|
| **Classification** (macro-AUROC-9) | 1. G1-cls − C2 | full system vs a modern CNN |
| | 2. G1-cls − C1-512 | full system vs the strongest image-only baseline |
| | 3. G4-cls − C4 | multitask LM supervision of `llama_proj` |
| | 4. G1-cls − G4-cls | LoRA, indirect effect (ARCHITECTURE §4) |
| | 5. C4 − C3 | projection trainability |
| | 6. C5 − C4 | Q-Former trainability |
| | 7. C4 − C1-40 | frozen foundation features + projection vs CNN, matched data |
| **Report** (CheXbert micro-F1-14) | 1. G1 − G2 | label injection, training matched |
| | 2. G1 − G3 | image tokens, given the same labels |
| | 3. G1 − G4 | LoRA |
| | 4. G5 − G1 | RAG |
| | 5. G2+inj − G2 | legacy zero-shot injection |
| **External reference** (CheXbert micro-F1-14) | 1. G1 − G0a; 2. G1 − EXT | descriptive context; training data differ by design; never used to credit a component |
| **Secondary metric, ablations** | RadGraph F1 for each report-family contrast; macro-AUPRC-9 and ECE-9 for each classification-family contrast | one Holm family |
| **Per-label** | per-label AUROC Δ for P-cls (9 labels), per protocol | one Holm family per contrast reported |

The 5 descriptive labels are reported with CIs only (protocol §5.1). GREEN is computed only
for the primary pairs (G1 and G0b, 3 seeds each), on test only.

## 5. Credit rule (completion gate)

A component is credited with a benefit only if **all** of the following hold for its
ablation contrast:
1. the Holm-adjusted p < 0.05 within its family;
2. the 95% CI of the seed-averaged Δ excludes 0 in the direction of benefit;
3. all three seed-wise Δs (seed *s* vs seed *s*) have that same sign.

If the CI includes 0 and |Δ| is below the contrast's MDD (§6), the result is reported as
"not detectable at this sample size", never as "no effect" or "equivalent".

External-reference contrasts and P-cls credit no component. P-cls and P-rep are each
declared "superior" or "inferior" only at p < 0.025.

## 6. MDD step (closes TBD-7), before any test access

Inputs: val predictions of **locally trained models only**. G0a and EXT are excluded
because their val is contaminated (A15).

1. **P-cls:** on full val, run the paired patient bootstrap (B = 2000) of the
   seed-averaged macro-AUROC-9 for G1-cls and C1. Record each model's SD, the correlation
   r of the replicates, and SD(Δ).
   - Scale to test: compute per-model SE from per-label Hanley–McNeil variances at
     **test** positive and negative counts, using the val AUROCs (POWER_ANALYSIS.md
     method). Average them with the val-estimated between-label correlation. Inflate by the
     test design effect (m\* = 22.7, deff from val ICC).
   - SE(Δ) = √(SE₁² + SE₂² − 2r·SE₁·SE₂).
   - MDD = (z₀.₉₈₇₅ + z₀.₈₀)·SE(Δ) = 3.08·SE(Δ) at α = 0.025.
2. **P-rep:** the same, from the val bootstrap of CheXbert micro-F1-14 for G1 vs G0b on
   **full val**. If reduction R1 is triggered, the val selection subset is used instead.
   - SE is scaled by √(n_eff,val / n_eff,test), with n_eff = N/deff.
   - MDD = 3.08·SE(Δ).
3. **Ablation contrasts:** the same method on the val selection subset (report family)
   or full val (classification family), at the most stringent Holm level α/m (m = 7 or 5).
   These are reported as planning MDDs.
4. Write inputs, code hash and results to `results/experiment2/mdd.json` and the run log,
   then commit. All of this happens **before** the first Experiment 2 row of
   `test_access_log.csv`.

## 7. Train-subset escalation check (A6; D7 binds classifiers only), run first

- **Runs:** DenseNet-121 224, seed 20261015, with C1 settings (§2):
  - (a) on `a6_train_prefix50.csv` (14,003 patients / 43,882 studies);
  - (b) on full locked train. Run (b) also serves as C1 seed 20261015.
- Evaluation is on val only (best-epoch full-val metrics).
- **Trigger** (protocol A6, unchanged): (b) − (a) > 0.005 on val macro-AUROC-9, or > 0.01
  on any of the 9 labels.
- **If triggered:**
  - Download the remainder (`train_remainder_paths.txt`, about 109 k images).
  - Rebuild the cohort with full train under identical rules. This is an amendment
    recorded before any test access.
  - The rebuild must reproduce the val and test study sets exactly (same study IDs and
    labels). Otherwise stop and consult the user.
  - Retrain all CNN rows and C4-lab on the new full train. C3/C4/C5 stay on the generator
    set.
  - The **generator train set and folds are fixed by study ID and do not change** (D2,
    D7).
- **If not triggered:** proceed on locked train.
- The 50%/100% difference for C4 (cached features) is also reported, as an indicator only.

## 8. Generator checkpoint and endpoint-specific selection (A13; D5, D6)

- **Generators:**
  - Evaluate the 50% and 100% checkpoints on the val selection subset (2,500 studies).
  - Choose the higher CheXbert micro-F1-14; ties → the 100% checkpoint.
  - Full val is generated once, for the selected checkpoint, only for G1 and G0b (for the
    P-rep MDD; dropped under reduction R1).
- **Multitask variants (G1, G4):**
  - The report endpoints use the checkpoint chosen by the generator criterion.
  - The classification endpoints (G1-cls, G4-cls) use whichever of the same two
    checkpoints has the higher **full-val** macro-AUROC-9. Classifier outputs need no
    generation.
- **CNNs and C-variants:** best epoch on full val.
- **G5 RAG configuration:** chosen on the val selection subset with G1 seed 20261015, then
  frozen for all three seeds.

## 9. Test-access procedure

1. **Freeze the Experiment 2 analysis record:**
   - Write `experiments/experiment2/ANALYSIS_FREEZE.md` and a JSON copy, and commit them.
   - Contents:
     - selected checkpoint paths and SHA-256 for every row and seed;
     - xraybench params JSONs (thresholds, temperature maps) fit on val per seed;
     - prompt-template hashes, decoding settings, and the retriever index hash and k;
     - C4-lab label files and their hashes;
     - `mdd.json`;
     - this design's SHA-256 and the `PROTOCOL_AMENDMENTS.md` SHA-256;
     - the code commit;
     - the **planned test-access list** (below).
2. **Create the test feature cache** (ViT/Q-Former outputs for the 2,986 test studies) in a
   separate directory. Its creation is itself a logged test access.
3. **Inference:** each model's test inference runs once through the `xraybench` test guard
   (`check_split_access(..., allow_test=True)` / `guard_split_access(test_run=True,
   reason=...)`). Every access is appended to `experiments/test_access_log.csv`.
4. **Evaluation:** one `scripts/evaluate_predictions.py --split test --test-run --reason
   "<analysis>"` run per primary analysis, on the frozen params files:
   - **Analysis P-cls+classification family:** all classification rows in one evaluation.
   - **Analysis P-rep+report and external families:** all report rows in one evaluation.

   The planned list has those 2 evaluation accesses plus 1 inference access per model ×
   seed and 1 cache access.
5. **Access check:** before reporting, `count_test_accesses(experiment="experiment2")`
   must equal the planned list. Any extra access is a deviation (`DEVIATIONS` table format
   of protocol §9, kept in `experiments/experiment2/DEVIATIONS.md`).
6. **Re-runs:** only to fix a documented bug that does not depend on test results. The
   re-run is logged as a deviation and both results are reported.
7. **No feedback:** no test-derived quantity feeds back into any model, prompt or setting.

## 10. Compute plan (one RTX 3080 Ti Laptop 16 GB; one GPU job at a time; VRAM monitored)

**Measured** (`BENCHMARK.md`, sustained end-to-end at 120 steps): DenseNet-121 224
takes about 4.8 min/epoch including val, DenseNet-121 512 about 19.3, and ConvNeXt-T 224
about 4.5.

**Thermal throttling** costs about 30% versus burst over long runs. CNN rows add a 15%
margin, because the end-to-end figures already include most of the throttling. LLM-stage
estimates are still assumptions (QLoRA 500 trained tokens/s, about 200 tokens per sample;
4-bit generation 300 new tokens/s, about 110 tokens per report). They are multiplied by
×1.3 until Phase 2 measures sustained rates.

| Phase | Block | Runs | GPU-h (central) | GPU-h (planning) | Stop/go gate at end of phase |
|---|---|---:|---:|---:|---|
| 0 (CPU, done) | design, amendments, subsets | — | 0 | 0 | subsets acceptance checks pass ✔ |
| **1** CNN | A6 (a) C1 on 50% (≤ 10 ep × 2.5 min) + (b) C1 seed 1 on 100% (≤ 10 × 4.8) | 2 | 1.2 | 1.4 | **G-A6:** apply the trigger (§7). If it triggers, +≈ 18 GPU-h and about 4 h of download; re-cost before Phase 2 |
| | C1 seeds 2–3 | 2 | 1.6 | 1.8 | |
| | C1-40 × 3 (≤ 10 × 2.1 min) | 3 | 1.0 | 1.2 | |
| | C2 ConvNeXt-T 224 × 3 | 3 | 2.3 | 2.6 | |
| | C1-512 × 3 (≤ 10 × 19.3 min) | 3 | 9.7 | 11.1 | **G-CNN:** every CNN run has a run record and full-val predictions that load in `xraybench` |
| **2** LLM bring-up | new pinned QLoRA env; ViT/Q-Former throughput; train+val feature cache (Q-Former out ≈ 5 GB, ViT tokens ≈ 72 GB; 260 GB free) | 1 | 0.5 | 0.7 | |
| | **QLoRA smoke**: ≥ 30 min sustained G1 training on generator-train samples, and 200 val-subset generations (pipeline only; no metric is used) | 1 | 2.5 | 2.5 | **G-SMOKE (binding).** Measure sustained trained-token rate *r* and generation rate *g*; peak VRAM must be ≤ 14.5 GB; loss finite and decreasing. Re-cost the whole table with *r* and *g* (no ×1.3 on measured rates). **Go** if the re-costed total is ≤ 150 GPU-h. **Go with R1–R3** if ≤ 150 h only after reductions. **Stop and ask the user** otherwise. See the re-costing rule below the table |
| **3** cached classifiers | C4-lab × 3 + 15 fold models; C3, C4 × 3 | 24 | 1.5 | 2.0 | |
| | C5 (Q-Former trainable, ViT-token cache) × 3 | 3 | 1.1 | 1.4 | **G-LAB:** cross-fitted training labels and val/test-ready C4-lab thresholds written and hashed **before** generator training starts |
| **4** generators (1 epoch, 35,106 samples; 3.9 h per 1.0× run at *r* = 500) | G1 × 3, then G0b (0.9×) × 3 | 6 | 22.2 | 28.9 | **G-G1:** after G1 seed 20261015, replace estimates with its measured wall time; continue only if the projection stays ≤ 150 h (else R1–R3, then ask). The primary pairs finish all seeds before any ablation generator starts |
| | G2 (1.0×), G4 (0.9×), G3 (0.75×) × 3 | 9 | 31.0 | 40.3 | |
| **5** val generation | selection: 15 runs × 2 checkpoints × 2,500 studies | 30 | 7.6 | 9.9 | |
| | full val for the selected G1 and G0b (× 3 seeds) | 6 | 6.9 | 9.0 | |
| | G2+inj (val subset × 3); G5 RAG grid (4 configs × 3× cost, seed 1) + seeds 2–3 at the chosen config | — | 5.3 | 6.9 | |
| | G0a, EXT on 500 val-subset studies (pipeline check only; A15) | 2 | 0.3 | 0.4 | |
| **6** val scoring + MDD | CheXbert + RadGraph on all val sets; MDD (CPU). No GREEN on val (≈ 5.6 GPU-h per full-val set; not needed for any decision) | — | 3.0 | 3.9 | **G-FREEZE:** analysis freeze record (§9.1) and `mdd.json` committed |
| **7** test (once) | test cache; classification inference; generation for 15 trained + G2+inj × 3 + G5 × 3 (3× cost) + G0a + EXT (29 test-set equivalents × 0.30 h) | — | 8.9 | 11.6 | **G-ACCESS:** access count equals the planned list |
| | CheXbert + RadGraph on test; GREEN on test for G1 and G0b × 3 seeds (6 sets × 1.5 h) | — | 3.0 + 9.0 | 3.9 + 11.7 | |
| **Total** | | | **≈ 119** | **≈ 151** | |

Phase subtotals (central / planning):
- 1: 15.8 / 18.1
- 2: 3.0 / 3.2
- 3: 2.6 / 3.4
- 4: 53.2 / 69.2
- 5: 20.1 / 26.2
- 6: 3.0 / 3.9
- 7: 20.9 / 27.2

The planning column applies ×1.3 to every unmeasured LLM-stage rate, so it is a
throttled-pessimistic bound on the central assumptions. It is not a worst case.

**G-SMOKE re-costing rule.**
- Measured sustained rates replace the assumptions without the ×1.3 factor.
- Unmeasured items (GREEN, cached classifiers) keep their planning values.
- The generator-training block costs 53.2 h × (500 / *r*).
- Worked example at a measured *g* = 300 new tokens/s:
  - everything except generator training costs about 73 h;
  - **go** if *r* ≳ 350 trained tokens/s;
  - **go with R1–R3** if 310 ≲ *r* < 350;
  - **stop and ask the user** if *r* ≲ 310.

**Prespecified reductions**, applied in this order only if a gate projects > 150 GPU-h. They
change no user decision (D1–D9):
- **R1:** the P-rep MDD uses the val selection subset instead of full-val generation for G1
  and G0b (−6.9 h at *g* = 300).
- **R2:** the G5 RAG grid is reduced to 2 configs, top-k {3, 5} with sentence-600 chunking
  only (−1.5 h).
- **R3:** the external models' val pipeline checks are reduced to 200 studies (−0.1 h).

With R1–R3 the planning total is about 140 h.

**Not affordable inside 150 h; requires a user decision:**
- pessimistic QLoRA throughput: at 300 tok/s, generator training costs 88.7 h, for a total of
  about 153 h even after R1–R3;
- A6 escalation (about +18 GPU-h for the CNN rows and C4-lab on about 2× the train data, plus
  about 4 h of download) combined with central or worse throughput;
- any change to the 40% prefix or the variant list, or a cloud GPU.

## 11. Order of execution

1. Phase 1 can start now (CNN env exists). Run A6 first, then decide on G-A6.
2. Phase 2 needs the new QLoRA env (owned by another agent). G-SMOKE is binding.
3. Phases 3 → 4 → 5 → 6, with gates G-LAB, G-G1 and G-FREEZE.
4. Phase 7, once.

## 12. Deferred or excluded (with reason)

- **Q-Former-trainable generator (G6):** excluded (D9, budget). Q-Former trainability is
  covered for classification only (C5).
- **ViT fine-tuning:** infeasible on 16 GB. Stated as a limitation.
- **CheXagent:** excluded. Its MIMIC-derived task splits are unverified (D4).
- **MAIRA-2:** excluded. It was plausibly exposed to MS-CXR test images (CONTAMINATION
  §2.3; D4).
- **Legacy checkpoints** (`head_only*`, `lora*`): not reported (D4).
- **TorchXRayVision CXR-pretrained init (C1-xrv):** deferred. It is optional and not
  budgeted.
- **GREEN beyond the primary pairs:** deferred (D9).
- **Condition-A (single-image) sensitivity for Exp 2 rows:** deferred to Experiment 7
  robustness. It needs separate test inference.
- **Experiment 3 items** (image-use and prompt-shortcut audit, contradictory-label
  injection): deferred. The G-checkpoints and prompts frozen here are their inputs.
- **Experiment 4 (MS-CXR localization):** the external models are Exp-4-contaminated and
  are not reused there.

## 13. Required figures and table

- **Ablation forest plot:** Δ with 95% CIs by family. The co-primaries are drawn with
  97.5% CIs and marked.
- **Parameter/latency vs performance plot:**
  - trainable and total parameters;
  - p50/p95 per-study latency and peak VRAM on the RTX 3080 Ti at fixed batch size and
    precision, measured on val;
  - the endpoint value, from test.
- **Plan table** "Variant | Trainable modules | Prompt / RAG | Primary performance |
  Calibration / efficiency": filled from §2 and the frozen results.
