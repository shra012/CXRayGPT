# Experiment 2: fair baselines and factorial architecture ablation (design draft)

Status: **DRAFT for user decision**, 2026-10-16. It inherits every rule of the frozen
`experiments/experiment1/EVALUATION_PROTOCOL.md`. Anything below that departs from that
protocol is marked **[amendment needed]** and must be logged as an amendment (protocol §9)
before any test access.

Companion documents: `ARCHITECTURE.md` (how the current system works and the
trainable-module matrix) and `CONTAMINATION.md` (which weights may be reused).

## 0. Fixed inputs

| Item | Value |
|---|---|
| Cohort | `locked_cohort/manifest.csv` (sha256 `ed6a787c…e733`): train 27,380 pts / 87,765 studies; val 3,596 / 11,218; test 289 / 2,986. Condition B, one frontal image per study |
| Labels | 14 outputs (`MIMIC_CXR_LABELS`), U-Zero CheXpert table |
| Classification endpoint | macro-AUROC over the 9 well-powered labels, full test (protocol §5.1) |
| Report endpoint | CheXbert micro-F1-14; generated-report labels vs CheXbert labels of `target_original` (§4.2, §5.2). Training target text = `report_target` (`target_gilbert_v2_valsel`) |
| Seeds | 20261015, 20261016, 20261017 for every trainable variant |
| Statistics | paired patient cluster bootstrap, B = 2000, seed 20261015; seed-averaged point estimates; between-seed SD reported separately (§6) |
| Selection | classifiers: best val macro-AUROC-9; generators: best val CheXbert micro-F1-14 (§5.1) |
| Thresholds | per label, F1-max on val, ties → lowest; frozen before test (§5.1) |

## 1. Plan step 1: image-only classifiers (same split, same label policy)

| ID | Model | Init | Input | Training |
|---|---|---|---|---|
| **C1** | DenseNet-121 | ImageNet-1k (torchvision, CLEAN) | 224 px, fixed resize/pad; light augmentation (small affine and brightness, **no horizontal flip** because of laterality) | full fine-tune, BCE with pos_weight, AdamW, cosine, ≤ 25 epochs, early stop on val macro-AUROC-9, fp16 |
| **C2** | ConvNeXt-Tiny | ImageNet-1k (CLEAN) | same | same recipe |
| C1-512 (optional, exploratory) | DenseNet-121 | ImageNet | 512 px | same; dropped if the budget is tight |
| C1-xrv (optional, exploratory) | DenseNet-121 | TorchXRayVision `-nih` or `-pc` or `-chex` (MIMIC-free) | 224 | domain-pretraining sensitivity only |

`scripts/train_image_classifier.py` already implements C1/C2 on val only. It has no test
path.

## 2. Plan step 2: XRayGPT reproduction and a contemporary report model

| ID | What | Weights | Training |
|---|---|---|---|
| **G0a** | XRayGPT as released, zero-shot | released XRayGPT checkpoint (download needed; **VAL-ONLY**: trained on official train, 0 test patients) + Vicuna_Radiology | none. XRayGPT demo prompt and decoding fixed **a priori** (no val tuning; CONTAMINATION.md §3, rule 2) |
| **G0b** | **XRayGPT recipe reproduced locally on locked train** | EVA ViT-g + BLIP-2 Q-Former (frozen) → `llama_proj` (init: MiniGPT-4 proj) → Vicuna_Radiology frozen (4-bit) | XRayGPT stage-1 recipe: **only `llama_proj` trained, LM loss only**, label-free prompt, no classifier, no LoRA. This is the fair, matched "XRayGPT" baseline |
| **EXT** | LLaVA-Rad, zero-shot | microsoft/llava-rad (official MIMIC split; **test-clean, VAL-ONLY**) | none. Model-card prompt and decoding fixed a priori. Findings-only output is a declared mismatch |
| excluded | MAIRA-2; CheXagent until verified; TorchXRayVision MIMIC/all weights | TEST RISK (CONTAMINATION.md §2.3, §2.2) | — |

All models use the same 2,986 test studies. Each uses its own preprocessing, run on the
same stored images, and is scored by the same CheXbert/RadGraph/GREEN scripts. No
published numbers are used as evidence.

## 3. Plan step 3: trainable-module matrix

See `ARCHITECTURE.md` §3 for the legacy modes. The per-variant matrix for Experiment 2 is
in §4 (columns "trainable" and "losses").

## 4. Plan step 4: matched variants

Shared backbone for every G/C3–C5 variant:
- Deterministic 224 px eval transform: the legacy random-crop processor is removed.
- EVA ViT-g fp16 (frozen), BLIP-2 Q-Former, MiniGPT-4 `llama_proj` init, and
  Vicuna_Radiology in 4-bit NF4.
- The same epoch budget and the same initialisation for every variant. There is no
  head-only → LoRA chaining (ARCHITECTURE.md §2).

Because ViT and Q-Former are frozen in most variants, their outputs are **cached once**:
- Q-Former outputs, 32×768 fp16, about 5 GB for all splits.
- ViT tokens for the Q-Former-trainable variants, 257×1408 fp16, about 74 GB.

The test cache is written to a separate directory that is not read until the logged test
pass.

**Label source for injection (proposed; decision D3):**
- Injected labels come from a separately trained pooled-Q-Former classifier (C4, matched by
  seed), at val-chosen thresholds. This replaces the legacy fixed 0.5.
- For training prompts, C4 predictions on train are **5-fold cross-fitted by patient**, so
  the generator sees realistic, not in-sample, label errors. On cached features this costs
  about 0.5 GPU-h.

### 4.1 Classification family (pooled-Q-Former head = LN → Dropout → Linear(4096→14) on mean of projected tokens)

| ID | Trainable | Losses | Purpose |
|---|---|---|---|
| C3 | classifier only (proj frozen at MiniGPT-4 init) | BCE | frozen general-domain features |
| **C4** | classifier + `llama_proj` | BCE | = legacy `head_only`, retrained cleanly; also the label source for G1/G3 |
| C5 | classifier + proj + **Q-Former + query tokens** | BCE | Q-Former trainability |
| G4-cls | classifier + proj (no LoRA), jointly with LM | 2·BCE + LM | effect of multitask LM supervision (vs C4) |
| **G1-cls** | classifier + proj + LoRA, jointly with LM | 2·BCE + LM | full-system classifier; the indirect LoRA effect is G1-cls vs G4-cls |
| C1, C2 | — (§1) | BCE | image-only baselines |

ViT trainability is **out of scope**: full fine-tuning of the 1 B-parameter EVA ViT-g is not
feasible on 16 GB at this data scale. This is stated as a limitation.

### 4.2 Report-generation family (all decode greedily, max 160 new tokens, same stop rules; decoding fixed before val scoring)

| ID | Image tokens | Labels in prompt | LoRA | Proj | Classifier | RAG | Losses | New training? |
|---|---|---|---|---|---|---|---|---|
| **G1** full system | yes | yes (C4 labels; trained with cross-fitted labels) | yes (r16, α32, 7 modules × 32 layers, as legacy) | trainable | trainable (G1-cls) | off | 2·BCE + LM | yes |
| **G2** no label injection | yes | **no** (train and test) | yes | trainable | trainable | off | 2·BCE + LM | yes (D3a: no) |
| G2+inj (legacy-faithful) | yes | injected **only at inference**, as in the legacy code | = G2 checkpoint | | | off | — | no (inference only) |
| **G3** label-only generator | **no** | yes (same C4 labels) | yes | — | — | off | LM | yes (text only, shorter sequences) |
| **G4** LoRA off | yes | yes | **no** | trainable | trainable (G4-cls) | off | 2·BCE + LM | yes |
| **G5** RAG on | yes | yes | = G1 checkpoint | | | **on**: legacy lexical retriever; corpus, chunking and top-k tuned **on val only** | — | no (inference only) |
| G6 Q-Former trainable (exploratory, budget permitting) | yes | yes | yes | trainable | trainable | off | 2·BCE + LM; Q-Former receives both | yes |
| G0b, G0a, EXT | §2 | | | | | | | |

Matched pairs and what each isolates:

| Pair | Isolates |
|---|---|
| G1 vs G2 | label injection, with training matched |
| G1 vs G3 | image tokens, given the same labels |
| G1 vs G4 | LoRA |
| G1 vs G5 | RAG |
| G2+inj vs G2 | the legacy zero-shot injection |
| G1 vs G0b | the full system vs the XRayGPT recipe on identical data |
| G1 vs G6 | Q-Former adaptation |

## 5. Plan step 5: fixed across variants

- **Data:** identical locked train/val/test, or the same generator training subset (D2).
- **Preprocessing:** per backbone family, deterministic.
- **Prompts:** one fixed template per condition, stored with SHA-256 in the run record. The
  label-free and label-injected templates differ only in the injected clause.
- **Decoding:** greedy, `max_new_tokens = 160`, no sampling, for every locally trained
  generator. Model-card defaults for G0a and EXT, recorded a priori.
- **Thresholds:** from val only.
- **Scoring:** one `xraybench` evaluation harness, used for every row.

## 6. Plan step 6: seeds and checkpoint selection

- Three seeds for every trainable variant: C1–C5, G0b, G1, G2, G3, G4, and G6 if run.
- Per-run selection:
  - Classifiers: every epoch, choose the best val macro-AUROC-9.
  - Generators: evaluate 2 checkpoints per run (½ epoch and end) and choose the best val
    CheXbert micro-F1-14.
- **[amendment needed, D5]** To save compute, selection uses a prespecified, seeded,
  patient-level val subset of about 2,500 studies (natural prevalence). The full val set is
  generated once, for the selected checkpoint, and only for the primary-pair models. The
  frozen protocol says "on val" and does not forbid a subset, but it must be declared
  before any val generation.
- **Multitask variants (G1, G4) [decision D6]:** the generator criterion picks the
  checkpoint for report endpoints. The classifier criterion picks, among the same evaluated
  checkpoints, the one used for classification endpoints.

## 7. Plan step 7: primary comparisons, families, statistics

**Proposed primary comparisons (D1).** The protocol allows exactly one primary comparison
per experiment. Experiment 2 has two endpoints, so the recommendation is two co-primary
comparisons at Bonferroni α = 0.025 each **[amendment needed]**:

- **P-cls:** G1-cls (the full system's pooled-Q-Former classifier) vs **C1 DenseNet-121**,
  macro-AUROC-9 on test, seed-averaged, two-sided. Δ = G1-cls − C1.
- **P-rep:** **G1 vs G0b** (the full system vs the XRayGPT recipe reproduced on identical
  data), CheXbert micro-F1-14. Δ = G1 − G0b.

Fallback if the user wants one primary: P-rep only. P-cls then becomes the first contrast
of the classification ablation family.

**Ablation families** (Holm within family; Δ vs the reference, paired, same 2,986 studies):

| Family | Contrasts |
|---|---|
| Classification (macro-AUROC-9) | C2 vs G1-cls; C4 vs G4-cls (LM supervision); G4-cls vs G1-cls (LoRA, indirect); C3 vs C4 (projection); C5 vs C4 (Q-Former); C1 vs C4 (CNN vs frozen foundation features) |
| Report (CheXbert micro-F1-14) | G1 vs G2 (label injection); G1 vs G3 (image use); G1 vs G4 (LoRA); G1 vs G5 (RAG); G2+inj vs G2 (legacy injection); G1 vs G6 (if run) |
| External reference (report) | G1 vs G0a; G1 vs EXT (LLaVA-Rad). Reported as an external comparison; training data differ by design |
| Secondary metrics | per protocol §5 (14-label macro-AUROC, AUPRC, calibration; CheXbert macro-F1-14, F1-5, RadGraph F1, GREEN), Holm within the secondary-metric family |

**Attribution rule (completion gate).** A component is credited with a benefit only if all
three hold:
- removing it lowers the endpoint with a Holm-adjusted p < 0.05;
- the 95% CI of Δ excludes 0;
- each of the three seed-wise Δs has the same sign.

Non-significant differences smaller than the MDD are reported as "not detectable", not as
"no effect".

**Figures.**
- Ablation forest plot: Δ with 95% CIs, by family.
- Parameter/latency vs performance plot, with axes:
  - trainable and total parameters;
  - p50/p95 per-study inference latency and peak VRAM on the RTX 3080 Ti, at a fixed batch
    size and precision;
  - endpoint.

The plan table "Variant | Trainable modules | Prompt / RAG | Primary performance |
Calibration / efficiency" is filled from §4.

## 8. MDD computation (closes TBD-7; before any test access)

1. After all variants in the primary pairs are trained and selected on val, take the val
   predictions of **locally trained models only**. VAL-ONLY external models (G0a, EXT) are
   excluded, because their val is contaminated.
2. P-cls (G1-cls vs C1): on val, run the paired patient bootstrap (B = 2000) of
   seed-averaged macro-AUROC-9. Record:
   - each model's SD;
   - the correlation r of the two models' bootstrap replicates;
   - SD(Δ).
3. Scale to test size:
   - Compute each model's test-sized SE from per-label Hanley–McNeil variances at **test
     prevalence and positive counts** (POWER_ANALYSIS.md method), using the val AUROCs.
     Average over the 9 labels with the val-estimated between-label correlation.
   - Inflate by the test design effect (m\* = 22.7; deff from val ICC; protocol §2).
   - SE(Δ) = sqrt(SE₁² + SE₂² − 2·r·SE₁·SE₂).
   - MDD = (z₁₋α/₂ + z₀.₈)·SE(Δ): 2.80·SE at α = 0.05, 3.04·SE at α = 0.025 for co-primaries.
4. P-rep: the same, from the val bootstrap of CheXbert micro-F1-14. SE is scaled by
   sqrt(n_eff,val / n_eff,test), with n_eff = N/deff.
5. Write inputs, code hash and results to `results/experiment2/mdd.json` and to the run
   log, then commit, **before** the first line of `test_access_log.csv`.

## 9. Train-subset escalation rule (A6), run first

1. Train C1 (DenseNet-121, seed 20261015) on the 50% and 100% nested, balanced prefixes of
   the locked train subset. Evaluate both on val.
2. **Trigger:** val macro-AUROC-9 improves by > 0.005, or any of the 9 labels improves by
   > 0.01, from 50% to 100%. If it triggers, download the remainder
   (`train_remainder_paths.txt`, about 109 k images, about 4 h via S3), rebuild the locked
   cohort with the full train under the same rules (a recorded amendment), and train the
   final classifiers on full train.
3. Recommend running the same check on C4 (cached features, minutes) as a secondary
   indicator.
4. **Generators [D2]:** even without escalation, the full train is too expensive for 4–5
   QLoRA variants × 3 seeds (§10). Proposal: all generator variants train on one fixed,
   prevalence-preserving nested prefix of locked train, 40% ≈ 35,100 studies (2.5× the
   legacy 14 k), for 1 epoch **[amendment needed]**. Classifiers C1–C5 still use the full
   locked train, or full train if A6 triggers.

## 10. Compute estimate (one RTX 3080 Ti Laptop, 16 GB)

**Measured (benchmark_results.json, 2026-10-16), fp16, batch 64, 224 px:**
- DenseNet-121: 505 train / 1,567 infer img/s.
- ConvNeXt-T: 379 / 1,275 img/s.
- DenseNet-121 at 512 px: 104 / 300 img/s.
- Loader at 16 workers: 1,285–1,545 img/s.

**Assumed (not yet measured; benchmark first, §11 step 1):**
- EVA ViT-g + Q-Former forward: 100–150 img/s, fp16.
- Q-Former fwd+bwd on cached ViT tokens: about 400 img/s.
- **QLoRA (4-bit NF4, gradient checkpointing, LoRA r16 on 7 modules):** 300–900 trained
  tokens/s, central 500.
- Training sequence about 200 tokens: BOS + about 45 prompt + 32 image + about 110 target
  tokens (capped at 160), so about 2.5 samples/s at the central rate.
- Batched 4-bit generation: about 300 new tokens/s in aggregate, about 110 tokens per
  report.
- Resulting generation times: full val about 1.15 h, val-selection subset about 0.25 h,
  test about 0.3 h. RAG generation costs about 3× (two extra generations and long
  evidence prefill).
- GREEN-RadLlama2-7b: about 1.5 h per test output set.
- VRAM: 4-bit Vicuna about 3.9 GB + LoRA/Adam about 0.5 GB + activations (batch 4,
  sequence 256, checkpointing) about 3 GB. ViT not resident when cached, about 2 GB if
  resident. This fits 16 GB.
- **Environment:** the existing `xraygpt` env has bitsandbytes 0.37 (no 4-bit), PEFT 0.6
  and transformers 4.29. QLoRA needs a new pinned env.

| Block | Runs | GPU-h (central) | Notes |
|---|---:|---:|---|
| A6 check (C1 at 50%) | 1 | 0.7 | 25 epochs × 1.5 min |
| C1 DenseNet-121 | 3 | 3.8 | 25 epochs × 3.0 min (incl. val) |
| C2 ConvNeXt-T | 3 | 5.0 | 25 epochs × 4.0 min |
| Feature cache (ViT tokens + Q-Former out, all splits) | 1 | 0.5 | 74 GB + 5 GB disk |
| C3 + C4 (+ 5-fold cross-fit of C4) | 6 + 5 | 1.0 | cached features |
| C5 Q-Former trainable | 3 | 2.8 | 15 epochs on cached ViT tokens |
| QLoRA smoke and throughput benchmark | — | 3.0 | gates the rest of the table |
| G0b XRayGPT recipe (0.9×) | 3 | 10.5 | 40% subset, 1 epoch; ≈ 3.9 h × 0.9 |
| G1 full (1.0×) | 3 | 11.7 | |
| G2 no labels (1.0×; 0 if D3a) | 3 | 11.7 | |
| G3 label-only (≈ 0.75×, no image tokens) | 3 | 8.8 | |
| G4 LoRA off (0.9×) | 3 | 10.5 | |
| Generation for selection, val, test | 15 runs | 17 | 2 checkpoints on the selection subset per run + test; full val only for G1, G0b, C-pair |
| G2+inj, G5 RAG (val tuning on the subset + test × 3) | — | 9 | inference only |
| G0a + LLaVA-Rad zero-shot (val + test) | 2 | 3.5 | |
| CheXbert + RadGraph scoring, all sets | — | 6 | |
| GREEN on test (G1, G2, G0b × 3 seeds; G0a; EXT) | 11 sets | 16.5 | GREEN on the other sets only if budget remains |
| **Total (central)** | | **≈ 122** | |
| + 20% contingency | | **≈ 146** | |
| G6 Q-Former-trainable generator (optional) | 3 | +15 | exploratory |
| Pessimistic QLoRA throughput (300 tok/s) | | +37 | ≈ 183 total |
| Generators on the full locked train instead of 40% | | +80 | ≈ 200+; **infeasible** without a cloud GPU |
| A6 triggers (full-train classifiers + download) | | +12 | |

**Infeasible or flagged:**
- Generators on the full locked train (about 10 h per run per seed): about 200 GPU-h for
  this family alone at the central rate.
- ViT fine-tuning (not planned).
- G6, unless throughput is better than central.
- GREEN on every output set: +15 h.

**Reductions, in order of preference, if the total exceeds about 150 h:**
1. Generators on the 40% prefix, 1 epoch (already in the table).
2. Checkpoint selection on the val subset; full-val generation only for the primary-pair
   models.
3. D3a: train label-free only, so G2 = G1-checkpoint-without-injection, saving 12 h. This
   gives up the "trained-with-labels" design.
4. Drop G6.
5. Restrict GREEN to the primary pairs.
6. Drop C1-512 and C1-xrv.

Last resort: a 30% prefix for generators.

## 11. Order of execution

1. New env. QLoRA smoke run on 500 train samples (tokens/s, peak VRAM). Re-cost §10 and
   confirm the D2 subset size.
2. A6 check (C1 at 50% and 100%, seed 1). Decide on escalation.
3. Feature cache. C3/C4/C5 × 3 seeds. Cross-fitted C4 labels on train. C1/C2 × 3 seeds.
4. Generator variants × 3 seeds, one GPU job at a time, VRAM monitored. Selection on val.
5. Inference-only variants on val; RAG tuning on val only.
6. Freeze the Experiment 2 analysis record: checkpoints, thresholds, prompts, decoding and
   retriever hashes. MDD (§8). Commit.
7. One logged test pass for all rows. Bootstrap, Holm, figures, report.

## 12. Decisions needed from the user

- **D1:** co-primary P-cls (G1-cls vs DenseNet-121) and P-rep (G1 vs G0b) at α = 0.025
  each, or one primary (P-rep).
- **D2:** generators trained on a 40% nested prefix of locked train for 1 epoch (amendment)
  vs full train (about +80 GPU-h or a cloud GPU).
- **D3:** label injection during training with cross-fitted C4 labels (recommended; G2
  trained separately), or **D3a** legacy-faithful (train label-free, inject at inference
  only; G2 = same checkpoint, saving about 12 h).
- **D4:** contemporary model = LLaVA-Rad zero-shot (test-clean, findings-only). CheXagent
  only after split verification. MAIRA-2 excluded.
- **D5:** checkpoint selection on a prespecified about 2,500-study patient-level val subset
  (amendment).
- **D6:** separate checkpoint choice per endpoint for multitask variants.
- **D7:** the A6 escalation check uses C1 as "the primary model", and its outcome binds
  classifiers. Confirm whether it should also bind generators (that would require D2 = full
  train).
- **D8:** whether to download the released XRayGPT checkpoint for G0a (VAL-ONLY), and
  whether to report the legacy `*.pt` checkpoints as a descriptive "as-built" row (not
  recommended).
- **D9:** budget ceiling (150 GPU-h assumed), and whether G6 and GREEN beyond the primary
  pairs are wanted.
