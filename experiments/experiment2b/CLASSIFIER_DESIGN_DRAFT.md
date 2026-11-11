# Experiment 2b: classifier arm for the system's classification output

**VAL ONLY, NOT PRE-REGISTERED. DRAFT, 2026-11-11.**

- Written before any step-2 cache, probe or model exists, and before any step-1 result was read.
- It becomes a pre-registration only when the user signs off §8. The file is then copied to
  `CLASSIFIER_DESIGN.md` and committed before the first classifier-arm run on real features.
- Related documents: step 2 `STEP2_DESIGN_DRAFT.md` (RAD-DINO / C2-comp caches, G-ENC, G-FUSE);
  encoder evidence `ENCODER_OPTIONS.md`; step 1 `DESIGN.md` (frozen, not edited).
- Code: `scripts/exp2b_classifier_arm.py`. CPU synthetic tests: `tests/test_exp2b_classifier_arm.py`.

## 0. Scope and standing rules

**Goal (user, 2026-11-11).** Give the system a classifier that is better than its current head
(G1-cls). Ideally it matches or beats the strongest CNN baseline, which is C2 (ConvNeXt-T).

**Rules carried over unchanged.** These are the rules of `STEP2_DESIGN_DRAFT.md` §0:
- val only, and no test access of any kind;
- frozen files are not touched;
- PhysioNet DUA: local models only, aggregates only in tracked files and in conversation;
- one GPU job at a time.

The arm code has no `test` choice. It refuses prediction files that hold any split other than
`val`.

**Val numbers already seen** (declared). All are Exp 2 records, full val (11,218 studies / 3,596
patients), U-Zero reference, uncalibrated macro-AUROC-9:

| Model | What | Train set | Seeds | Val macro-AUROC-9 [95% CI] | Source |
|---|---|---|---|---:|---|
| **C2** | ConvNeXt-T, 224 px | locked train (87,765) | 3 | **0.8409** [0.8349, 0.8463] | `PHASE3_SUMMARY.md` §2 |
| C1 | DenseNet-121, 224 px | locked train | 3 | 0.8361 [0.8300, 0.8415] | same |
| C1-40 | DenseNet-121 | 40% generator set (35,106) | 3 | 0.8254 [0.8190, 0.8311] | same |
| C5 | Q-Former + proj + head on EVA | generator set | 3 | 0.8158 [0.8093, 0.8219] | same |
| C4-lab | proj + head on EVA (label source) | locked train | 3 | 0.7814 [0.7744, 0.7881] | same |
| C4 | proj + head on EVA | generator set | 3 | 0.7750 | same |
| C3 | head on EVA | generator set | 3 | 0.7590 | same |
| **G1-cls** | system head (LoRA + proj + head, 2·BCE + LM) | generator set | 3 | **0.7493** (seed-1 ckpt50 / ckpt100: 0.7441 / 0.7502) | `experiment2_results_summary.json` → `val_reference`; `PHASE4_G1_SEED1.md` |

Test results are also known: C2 0.788, C1 0.781, C1-40 0.771, C5 0.754, C4 0.705, C3 0.682,
G1-cls 0.666, G4-cls 0.660. They play no role here. No selection uses test.

**The bar is C2.** Every C-row above is an existing Exp 2 arm and is **not** proposed again. The
arms below are new: they use a new encoder, a new head objective, or a new combination.

**What the val numbers already say.**
- Every EVA-feature head, including G1-cls, sits 0.025–0.09 below the CNNs.
- LM supervision costs G1-cls about 0.03 against C4 on val (0.7493 vs 0.7750), as it does on
  test.
- A classifier for the system therefore needs either a **better image representation** or the
  **CNNs themselves**.

## 1. Candidate arms considered

Every candidate reuses step-2 feature caches, or Exp 2 prediction files.

| Code | Arm | Inputs | New training | Comment |
|---|---|---|---|---|
| (a) | linear / MLP head on the RAD-DINO [CLS ⊕ mean patch] vector | RAD-DINO cache | head only | The linear version **is** the P-gate probe of step 2 (`exp2b_linear_probe.py`), so it is reported there and not duplicated |
| (b) | head on the C2-comp ConvNeXt map | C2-comp cache | head only | C2-comp is the C2 recipe on 60% of the data. A head on its features cannot beat C2 by construction. Not shortlisted |
| (c) | late ensemble of CNN probabilities, with or without a RAD-DINO head | Exp 2 prediction files (+ K-RAD) | none | Ensembling independently trained CXR classifiers is the most reliable cheap AUROC gain |
| (d) | the G-ENC / G-FUSE classifier path trained **cls-only** | RAD-DINO; or EVA + C2-comp | projector + head | In G1 / G-ENC / G-FUSE the head sits on the **mean of the projected image tokens**, before the LLM. So a cls-only version needs no LLM, and is cheap. It isolates "better encoder" from "LM loss hurts" |
| (e) | partial fine-tuning of RAD-DINO, or a 512-px CNN | images | backbone | Several GPU-h per seed, and against the step-2 decision that encoders stay frozen. Not shortlisted |

## 2. Shortlist (3 arms) and fixed recipes

### K-RAD: cls-only G-ENC classifier path on RAD-DINO

This is (a) and (d) combined.

**Inputs.** The step-2 RAD-DINO cache: frozen RAD-DINO, 518 px, CLS + 12×12 pooled patches,
145 × 768, fp16.

**Model.** The exact G-ENC classifier path:
`mlp2x_gelu` projector (768 → 4096 → GELU → 4096) on each token → mean over the 145 tokens →
LN → Dropout 0.1 → Linear(4096 → 14).
- There is no LLM, no LoRA and no LM loss.
- Projector init: default PyTorch init under the RNG `seed + 1009`, as G-ENC.
- Exact speed-up. The projector's second layer is affine, so the code computes
  `L2(mean_t GELU(L1 x_t))`. It is identical to projecting every token and then averaging
  (tested). It is about 3.4× cheaper.

**Training data.** The 35,106 generator-train studies (`generator_train_40pct.csv`). These are
the same 40% as G1, G-ENC and C1-40. Labels are the U-Zero manifest labels, as for every
C-series model.

**Recipe** (fixed in advance; nothing is tuned on val):
- BCE (mean, no `pos_weight`);
- AdamW lr 1e-4, wd 1e-4 (the C4 / G1 projector values);
- 5% warm-up then cosine, batch 64;
- **10 epochs, last epoch kept**: no early stopping, no val-based selection;
- fp32;
- seeds 20261015, 20261016, 20261017 (init and batch order).

**Why it is new.** No Exp 2 model used a CXR-specific encoder, and no system-path head was
trained without the LM loss.

### K-ENS2: late ensemble C2 + C1 (no new model)

**Members.** The existing Exp 2 val predictions `C2_val_seeds3.csv` and `C1_val_seeds3.csv`.

**Combination.** Fixed equal weights. For each seed s and label j:
`p = σ( mean_m logit(clip(p_{m,s,j}, 1e-6, 1 − 1e-6)) )`.
- Members are matched by seed: C2 seed s goes with C1 seed s. This gives 3 per-seed ensembles,
  scored as 3 seeds, as in the Exp 2 harness.
- No weight, temperature or calibration is fitted, on train or on val. C1 and C2 saw all of
  locked train, so a stacker trained on train would be fitted on in-sample predictions.

**Cost.** Zero GPU. It can run as soon as the design is signed off.

### K-ENS3: late ensemble C2 + C1 + K-RAD

Same combination rule as K-ENS2, with K-RAD seed s as the third member.
- It tests whether an SSL CXR-ViT representation adds information that the two supervised CNNs
  lack.
- Encoder diversity is the usual source of ensemble gains.

### Optional, not shortlisted (code exists, descriptive only)

**K-FUSE.** The cls-only G-FUSE classifier path: EVA Q-Former tokens → `llama_proj` (MiniGPT-4
init), plus C2-comp 49 tokens → `mlp2x_gelu`, mean of the 81 projected tokens → head. Same
recipe as K-RAD.
- It answers (d) for G-FUSE.
- It is not shortlisted, because C2-comp caps it below C2 (see (b)).
- It runs only if the user asks for it, and it never enters the selection.

### Data sizes, declared

- K-RAD uses the 40% generator set, and C1 / C2 use 100% of locked train.
- Exp 2 measured the gap from data size alone at about +0.01 (C1 − C1-40: +0.011 val, +0.010
  test). K-RAD is therefore handicapped against C2 by about 0.01.
- K-RAD-100, a K-RAD trained on all of locked train, is a user option (§8).

## 3. Leakage and cross-fitting rules

1. **Training data.** Heads train on generator-train only, never on val. Every val study is
   out of sample for every head and every CNN member.
2. **No fitted combination.** Ensembles have fixed equal weights and use no calibration. Nothing
   is fitted on val except the single selection rule of §4.
3. **Encoder exposure.**
   - RAD-DINO's SSL pre-training included MIMIC-CXR images of the 5% train carve-out stratum of
     val, as images only, without labels or reports (`ENCODER_OPTIONS.md` §2.1).
   - Selection therefore uses the **official-validate stratum**: 1,583 studies / 483 patients,
     which RAD-DINO never saw.
   - Full val is reported descriptively.
   - The step-2 optimism flag applies: if K-RAD − C2 on the carve-out stratum exceeds the same
     Δ on official-validate by more than 0.02, the flag is raised.
4. **In-sample encoder features.** RAD-DINO saw the generator-train images (SSL, no labels).
   This is accepted, as for G-ENC (`STEP2_DESIGN_DRAFT.md` §9).
5. **Ensemble member independence.**
   - K-ENS2 and K-ENS3 **contain** C1 and C2, so Δ against C1 or C2 is "ensemble vs one of its
     members". That is a legitimate deployment comparison, but not an independent one.
   - The report must state it.

## 4. Endpoint, statistics and the prespecified val selection rule

**Endpoint.** Macro-AUROC-9 over the 9 protocol labels, uncalibrated, U-Zero reference.
- Point estimate: the mean over the 3 seeds, as in the Exp 2 harness.
- Per-label AUROC-14 and macro-AUROC-14 are descriptive.

**Statistics.**
- Paired patient-cluster bootstrap with `xraybench.stats`: B = 2000, seed 20261015, every model
  on identical draws.
- Seed-averaged metric per replicate.
- Two-sided percentile CIs at **98.33%**: Bonferroni over the 3 shortlisted arms.
- Comparators:
  - C2 (the bar);
  - C1;
  - G1-cls (the current system head);
  - all from their Exp 2 `*_val_seeds3.csv` files.

**Primary population.** The official-validate stratum (`split_source == official`): 1,583
studies / 483 patients.

**Secondary population.** Full val, 11,218 studies; the carve-out stratum is also reported.

**Selection rule** (applied by `exp2b_classifier_arm.py select`):
1. **Eligibility.** Arm K is eligible if the lower CI bound of Δ(K − G1-cls) is > 0 on the
   primary population.
2. **Status against C2** on the primary population:
   - **EXCEEDS** if the lower CI bound of Δ(K − C2) is > 0;
   - **MATCHES** if the lower bound is > −0.010 (non-inferiority margin 0.010 AUROC);
   - **BELOW** otherwise.
3. **Choice of K\*.**
   - Take the eligible arm with the best status (EXCEEDS > MATCHES > BELOW).
   - Within that status, take the highest primary-population point estimate.
   - An arm within 0.003 of that best point is preferred if it needs fewer models at
     inference. The order is K-RAD (1) < K-ENS2 (2) < K-ENS3 (3).
4. **No arm eligible:** NO-GO. G1-cls stays the system classifier.
5. **Descriptive flags:**
   - full-val Δ(K − C2) with a different sign from the primary Δ;
   - the optimism flag of §3.3.

**Interpretation limits** (stated now):
- Selection and estimation both use val, so K\*'s val Δ is optimistic (winner's curse over 3
  arms).
- No claim is made from val. A claim needs the single, later, pre-registered test evaluation,
  through the `xraybench` guard.
- For K-ENS2 and K-ENS3 that test evaluation needs no new test inference: C1 and C2 test
  predictions exist from Exp 2 Phase 7. K-RAD would need a RAD-DINO test cache (about 7 min of
  GPU), which is one logged access under that later pre-registration.

## 5. Wiring K\* in as the system's classification output

- The system's classification output becomes K\*'s probabilities, in place of G1-cls.
- The report generator is unchanged. Label injection stays as decided by step 1 / step 2.
- Swapping the injection source to K\* is a separate decision that the user did not ask for. It
  would change the generator's training labels, and so needs a new generator run.
- At inference, K\* adds:
  - C1 + C2 forward passes (224 px, about 300 img/s), for K-ENS2 or K-ENS3; and/or
  - one RAD-DINO pass plus a 20 M-parameter head, for K-RAD or K-ENS3.
- RAD-DINO's pass is shared with G-ENC if G-ENC is the chosen generator.
- **Exp 4 note.** K-RAD and K-ENS3 inherit RAD-DINO's Exp 4 contamination
  (`STEP2_DESIGN_DRAFT.md` §9). K-ENS2 is Exp-4-clean.

## 6. Compute

| Block | GPU-h | CPU alternative |
|---|---:|---|
| RAD-DINO cache (train generator set + val) | 0 extra (already in step 2 §4) | — |
| K-ENS2 | 0 | seconds |
| K-RAD, 3 seeds × 10 epochs | ≈ 0.15–0.3 (35,106 × 145-token batches; IO-bound) | ≈ 11 CPU-h (measured: 2.4 s per batch of 64 on 16 threads, i.e. about 22 min per epoch), runnable beside the GPU queue |
| K-ENS3 | 0 beyond K-RAD | seconds |
| `select` (bootstrap, 2 populations, 3 arms + 3 comparators) | 0 | about 5–15 min |
| *Option* K-RAD-100: RAD-DINO cache of the other 52,659 locked-train studies + 3 × 10 epochs | ≈ 0.4 (cache) + 0.4–0.7 (heads); about 12 GB disk | ≈ 0.4 GPU-h cache + ≈ 28 CPU-h |
| *Option* K-FUSE, 3 seeds (C2-comp cache from step 2) | ≈ 0.1–0.2 | ≈ 6 CPU-h |
| **Shortlist total** | **≈ 0.15–0.3, or 0 if K-RAD runs on CPU** | |

## 7. Order of work

1. After sign-off, K-ENS2 can be scored immediately: `ensemble` then `select`, with K-RAD
   absent. The selection rule is applied only once all three shortlisted arms exist. An earlier
   K-ENS2-only run is reported as interim and does not choose K\*.
2. K-RAD runs after the step-2 RAD-DINO cache is complete (`train` × 3 seeds, then `pool`).
3. Then K-ENS3 (`ensemble`), then `select` writes `experiments/experiment2b/runs/classifier/classifier_results.json`
   (aggregates only, git-ignored). A tracked `CLASSIFIER_RESULTS.md` summary follows.

## 8. Decisions needed from the user

1. **C1 and C2 as system components.** Is a system whose classification output is a CNN
   ensemble (K-ENS2 or K-ENS3) acceptable as "our system's classifier"? If not, only K-RAD
   remains (and K-FUSE optionally).
2. **Non-inferiority margin** of 0.010 AUROC for MATCHES (§4). Alternative: 0.005.
3. **Data for K-RAD.** 40% (default, comparable with G1 / G-ENC) or K-RAD-100 (about +0.8 GPU-h
   and 12 GB disk, comparable with C2).
4. **Where K-RAD trains.** CPU (about 11 h, no GPU contention; default) or GPU (about 0.2 h,
   queued after step 2's jobs).
5. **Interim K-ENS2 run** before K-RAD exists (§7.1). Yes or no.
