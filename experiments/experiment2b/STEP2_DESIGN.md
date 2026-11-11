# Experiment 2b, step 2: chest-X-ray image path (G-ENC, G-FUSE) and classifier arm. Pre-registration

Status: **PRE-REGISTERED 2026-11-11, frozen once committed.**
- It is committed **before** any step-2 GPU job: no cache, probe, smoke run, training,
  generation or classifier-arm run exists yet. No step-2 val metric exists.
- Its SHA-256 is recorded in `experiments/PROGRESS.md`; a file cannot carry its own hash.
- Later changes go to `DEVIATIONS.md` as dated entries. This file is not edited after its
  commit, except for typo fixes that do not change meaning.
- The queue refuses to run unless this file is committed and unmodified
  (`scripts/exp2b_step2.py`, `check_frozen_design`).

**Sources.**
- Finalised from `STEP2_DESIGN_DRAFT.md` (2026-11-10; user decisions in its §12).
- Folds in `CLASSIFIER_DESIGN_DRAFT.md` (commit 23c2adc) as part C.
- The drafts stay as history.

**Inputs.** Step 1 result (`STEP1_RESULTS.md`): **GO**, so this design follows the drafts'
GO branch. Encoder evidence: `ENCODER_OPTIONS.md`. Weights: `EXTERNAL_MODELS_2B.md`.

---

## 0. Scope and standing rules

- **Questions.**
  - Part A: does a chest-X-ray image representation make the image path matter for G1's
    reports, given the same injected labels?
  - Part C: can the system get a classifier at least as good as the strongest CNN (C2)?
- **Validation only.** The val split is the development set. Nothing is tuned or selected on
  test, and **step 2 makes no test access of any kind**:
  - no test feature cache, inference, generation, labelling or evaluation;
  - the `xraybench` guard is never called with `--test-run`;
  - no step-2 CLI has a `test` choice, and the step-2 caches refuse the test split.

  A final system may be tested **once**, later, under its own pre-registration and through
  the guard.
- **Frozen files untouched:**
  - every Exp 1 and Exp 2 file, including Exp 2 `PROTOCOL_AMENDMENTS.md` and `ANALYSIS_FREEZE.*`;
  - step-1 `DESIGN.md`.

  Exp 2 and step-1 run outputs are read only. Step-2 outputs go to
  `experiments/experiment2b/runs/` and `data/cache/exp2b_visual/` (both git-ignored).
- **PhysioNet DUA.**
  - Local models only.
  - No report text or row-level data in tracked files or in conversation; aggregates only.
  - Every agent prompt that touches the data repeats these rules.
- **One GPU job at a time.** RTX 3080 Ti Laptop 16 GB under WSL2. Rules as step 1:
  - nvidia-smi limit 14,848 MiB;
  - total GPU use < 2,560 MiB before each GPU job;
  - nvidia-smi logged every 10 s;
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for torch ≥ 2 environments only.
- **Val numbers already seen** (declared; none is used as a tuning signal):
  - All Exp 2 val results. Generators G1, G0b, G2, G3, G4, G5 and G2+inj on the val subset;
    G3 (labels only, C4-lab) has a 3-seed val-subset micro-F1-14 of 0.342. Full-val AUROCs of
    C1 0.836, C1-40 0.825, C2 0.841, C3 0.759, C4 0.775, C4-lab 0.781, C5 0.816 and
    G1-cls 0.749.
  - All step-1 val results (`STEP1_RESULTS.md`):
    - G1-C2lab val subset micro-F1-14: ckpt50 0.405, ckpt100 0.408 (A13: ckpt100);
    - RadGraph F1 0.233 (ckpt100);
    - C2-lab and C4-lab label quality;
    - label-copy diagnostics.
  - No val output of any step-2 model (probe, C2-comp, G-ENC, G-FUSE, G3-C2lab, K-RAD,
    K-ENS2 or K-ENS3) exists at this commit.

---

# Part A. Report generator image path

## 1. Arms and fixed references

Two arms are screened. Both keep G1's LLM, LoRA, prompt and C2-lab label injection; only
the image path changes.

| Arm | Image path → tokens inside `<Img>…</Img>` | New trainable modules |
|---|---|---|
| **G-ENC** | Frozen **RAD-DINO** ViT-B/14 (`microsoft/rad-dino` @ `110cbc18`), 518 px, `last_hidden_state` → CLS + `adaptive_avg_pool2d` 12×12 of the 37×37 grid (row-major) = **145 × 768** → `mlp2x_gelu` projector (768 → 4096 → GELU → 4096) | new projector (random init) + LoRA + head |
| **G-FUSE** | Existing EVA → Q-Former → `llama_proj` (MiniGPT-4 init, trained as in G1): **32 tokens**, plus **C2-comp** ConvNeXt-T stage-4 map 7×7×768 (row-major) = **49 tokens** → own `mlp2x_gelu` projector. **81 tokens**, EVA first | CNN projector (random init) + `llama_proj` + LoRA + head |

Fixed references, all seed 20261015 at their A13 checkpoints:

| Symbol | Model | Status |
|---|---|---|
| **G\*** (current system) | **G1-C2lab** (step 1), A13 = **ckpt100** | exists: val subset generated and scored. Its remaining 1,230 official-validate studies are generated here |
| **L\*** (labels-only counterpart) | **G3-C2lab** (new): G3 recipe (labels only, no image tokens; Exp 2 `train_generator.py --variant G3`) with the C2-lab labels | trained, generated and scored here |

- **"The image must matter" is tested as arm − L\*.** L\* gets exactly the same labels and
  prompt, minus `<Img>…</Img>`.
- **C2-comp** is ConvNeXt-T trained with the C2 recipe (P2): ImageNet init, letterbox 224,
  bf16, batch 64, AdamW 1e-4 / wd 0.05, 5% warm-up and cosine over the 10-epoch horizon,
  **stopped after a fixed 4 epochs** with no val selection.
  - Training data: locked train minus every study of the 11,235 generator-train patients,
    i.e. 52,659 studies (`subsets/c2comp_train_complement.csv`, SHA-256 `993c513b…`).
  - Its features are out of sample for every generator-train and val study.

## 2. Label injection (C2-lab; step 1 GO)

**Source.** The step-1 label set `experiments/experiment2b/runs/c2lab_labels_seed20261015`:
- label manifest SHA-256 `340f16d5050373deca3d41541c05754b897668a62837f1c8101fee667c17a964`;
- cross-fit file SHA-256 `ebe1c3982208f6a4cbbfacc4fcff444fcec27818211b1e4d3efba25a10bb0ddb`.

**Use.**
- Training prompts use the out-of-fold C2-lab labels. Val prompts use the full-C2 labels at
  their frozen P1 parameters. This holds for G-ENC, G-FUSE and L\* (G3-C2lab), exactly as in
  G1-C2lab.
- The template is the identical `label_injected` file. Only the number of spliced image
  embeddings changes.
- Stage-1 alignment (§5.3) uses the label-free template.

## 3. Pre-gates (before any generator spend)

**P-gate (linear probe).**
- **Encoders.** EVA (existing Q-Former cache) and RAD-DINO, with the same head and data.
  - Probe input: EVA uses the mean of its 32 tokens (768); RAD-DINO uses [CLS ⊕ mean of the
    144 pooled tokens] (1536).
  - Head: LayerNorm → Linear(→14), BCE on the U-Zero manifest labels.
  - Recipe: AdamW lr 1e-3, wd 1e-4, batch 256, **10 epochs, last epoch kept**, seed 20261015.
  - Training data: the 35,106 generator-train studies.
- **Endpoint.** Macro-AUROC-9 on the **official-validate stratum** (1,583 studies / 483
  patients; RAD-DINO never saw these patients). Full val and the carve-out stratum are
  descriptive.
- **Rule.** **G-ENC runs only if probe(RAD-DINO) − probe(EVA) ≥ +0.02.** Otherwise G-ENC is
  dropped as no-go, and the CI level becomes 95% (§6).
- **E\* is fixed to RAD-DINO.** The draft also probed BiomedCLIP-CXR as a candidate E\*. The
  user's decision "G-ENC = RAD-DINO, no second-encoder arm" (draft §12) makes that probe
  unable to change anything, so it is not run (§11, item 1).
- No C2-comp probe is run. C2-comp has no CLS token, and its own head's val AUROC already
  serves as the sanity check below.

**C2-comp sanity check.** C2-comp's full-val macro-AUROC-9 (its final-epoch val predictions)
is compared with C2's 0.841. **If it is < 0.80, G-FUSE stops for a user decision.** The queue
leaves G-FUSE out and records why.

**S5** of §6 is "the arm's pre-gate passed": the P-gate for G-ENC, the sanity check for
G-FUSE.

## 4. Feature caches

| Cache | Content | Preprocessing | Studies | Disk |
|---|---|---|---:|---:|
| RAD-DINO | 145 × 768 fp16, computed under fp16 autocast | RAD-DINO `BitImageProcessor`: shortest edge 518 bicubic, centre-crop 518, mean/std 0.5307 / 0.2583, from the stored 1024-px JPEGs | 35,106 generator-train + 11,218 full val | ≈ 10.3 GB |
| C2-comp | 49 × 768 fp16 (stage-4 `features(x)`, before the head's LayerNorm2d), computed in fp32 | P2 eval: letterbox 224, ImageNet mean/std | same | ≈ 3.5 GB |
| EVA / Q-Former | existing Exp 2 cache, read only | — | — | 0 |

- **Code.** `scripts/exp2b_cache_features.py` and `xraybench/feature_cache_2b.py`. Caches are
  resumable by row. Transform tags are `raddino518_pool12cls`, and `c2comp224_s4_<ckpt
  sha[:12]>` for C2-comp.
- **Integrity.** Manifest SHA-256, study-ID digests and the RAD-DINO weight hashes are
  checked on every build.
- **Not made:**
  - no full patch-token caches;
  - no BiomedCLIP-CXR cache;
  - no test cache.

## 5. Training and inference recipe

**Unchanged from G1** (P3/P6/P7/P8):
- Vicuna_Radiology in 4-bit NF4. LoRA r16 / α32 / dropout 0.05 on the 7 module types.
- AdamW lr 1e-4, wd 0.01, 3% warm-up then cosine, grad clip 1.0. Effective batch 16, 1 epoch
  over the 35,106-study 40% generator set (`generator_train_40pct.csv`). Seeded epoch order.
- 2·BCE + LM, with the head (LN → Dropout 0.1 → Linear(4096→14)) on the mean of the
  projected image tokens.
- Target 160 tokens + `###`. Checkpoints at 50% and 100% (A13).
- Inference:
  - greedy decoding, 160 new tokens;
  - continuous decoding loop (P8), non-quantised modules in bf16 (P7);
  - prompt-length bucketing on the arm's token count;
  - allocator cap 12,288 MiB (step-1 setting).
- Seed 20261015 for the screen.

**Differences** (fixed now; none is val-informed):
1. **Encoders frozen.** Features come from the caches.
2. **New projectors are `mlp2x_gelu`.** Default PyTorch init under an RNG seeded with
   seed + 1009.
3. **Stage-1 alignment.** Before the main run, each arm trains **only its new projector**:
   - the first ⌈0.25 × 35,106⌉ = 8,777 positions of the main run's seeded epoch order;
   - the **label-free** template; LM loss only; lr 1e-3, 3% warm-up then cosine; effective
     batch 16; no LoRA and no head; one checkpoint at the end;
   - for G-FUSE, `llama_proj` stays frozen at the MiniGPT-4 init during stage 1.

   The main run loads the projector from that checkpoint (hash-checked). **Declared
   confound:** the arms get 0.25 epoch of extra projector-only training that G\* and L\* do
   not get.
4. **Memory settings, fixed by a smoke run per arm** (pipeline check only; no val metric is
   read). These are memory settings, not tuning: an effective batch of 16 is kept, and a
   batch change is a bf16 batch-composition effect only (P13).
   - **Micro-batch:** the first of (8, 4) whose 50-step smoke run (`--smoke`, no stage 1)
     finishes with torch peak reserved ≤ 11,500 MiB, under a training allocator cap of
     13,312 MiB.
   - **Generation batch:** the first of (40, 32, 24) that completes a 100-study smoke
     generation of the val selection subset under the 12,288 MiB cap.
   - The stage-1 run uses the same micro-batch as the main run.
   - The settings are written to `runs/step2/smoke/<arm>_settings.json`.
5. **Training allocator cap 13,312 MiB.** It is a memory setting with no numerical effect. A
   micro-batch that does not fit then fails with an out-of-memory error instead of spilling
   into WSL shared memory.
6. **Restart safety (resume).**
   - The step-2 trainer saves `resume_state.pt` every **100 optimizer steps**: trainable
     tensors, AdamW, scheduler and scaler state, and the torch, CUDA and NumPy RNG. It
     writes to a temporary file, then renames it.
   - On a queue restart, a run with that file continues from the saved step. Data order is a
     function of the step index, so the same studies are seen.
   - A resume is refused if any argument, label set, stage-1 run or data digest differs
     (fingerprint).
   - Resumes are recorded in the run record (`resumes`). A resumed run is valid. It is not
     guaranteed to be bitwise identical on the GPU; on CPU it is (tested).
   - The file is deleted when the run finishes.
   - **Restart cost without resume:** G3-C2lab (Exp 2 trainer, no resume) loses up to about
     4.7 GPU-h; C2-comp up to about 0.3; a generation up to about 0.8. Caches resume by row.

**Generation out of memory during a real (non-smoke) job.** The queue stops. The step-1
rule then applies: rerun once with identical settings after checking other GPU use; if it
fails again, step down one batch size and log a deviation.

## 6. Endpoints and go/no-go (val only)

**Data.**
- Each arm generates the 2,500-study **val selection subset** at ckpt50 and ckpt100.
- A13 picks its checkpoint: higher val-subset CheXbert micro-F1-14, ties → ckpt100.
- At the chosen checkpoint, each arm also generates:
  - the **remaining 1,230 official-validate studies** (`subsets/val_official_validate_remaining.csv`,
    SHA-256 `c6aeb342…`). With the 353 already in the subset, this gives the full stratum of
    1,583 studies / 483 patients;
  - the **swapped-image control** on the val subset: image features permuted across studies
    by a seeded derangement, seed 20261015. Descriptive only.
- L\* follows the same procedure, without the swap. G\* is generated on the remaining 1,230.

**Endpoints.**
- Primary: CheXbert micro-F1-14, U-Zero, against the CheXbert labels of `target_original`
  (`ref_target_original_val.csv`).
- Co-endpoint: RadGraph F1 (`radgraph` model, `partial` reward, against `report_target`).

**Analysis.**
- Paired patient cluster bootstrap with `xraybench.stats`: B = 2000, seed 20261015, every
  model on identical draws per population.
- **CI level 97.5%** when both arms are screened (Bonferroni over arms); **95%** if only one
  arm runs.
- Code: `scripts/exp2b_step2.py summarize`. It reproduces the step-1 compare exactly: Δ +0.0527
  [0.0376, 0.0691] in a check run before the freeze.

**GO for arm X** (screen, seed 20261015). All five must hold:

| # | Criterion | Population |
|---|---|---|
| S1 | **Image matters:** Δ(X − L\*) ≥ +0.02 micro-F1-14 **and** CI lower bound > 0 | val selection subset |
| S2 | **Beats the current system:** Δ(X − G\*) ≥ +0.02 **and** CI lower bound > 0 | val selection subset |
| S3 | **Holds where the encoder is blind:** Δ(X − L\*) > 0 **and** Δ(X − G\*) > 0 (point estimates) | full official-validate stratum (1,583) |
| S4 | RadGraph not worse: Δ(X − G\*) ≥ 0 (point estimate) | val selection subset |
| S5 | Pre-gate passed (§3) | — |

**Which arm goes forward.** If both arms pass, the one with the larger val-subset Δ(X − L\*)
goes forward. If the two are within 0.01, **G-FUSE** goes forward (Exp-4-clean, cheaper).

**Optimism flag** (descriptive). It is raised if Δ(X − L\*) on the carve-out part of the val
subset (2,147 studies) exceeds Δ(X − L\*) on official-validate by more than 0.03.

**Confirmation** (only after a GO; prespecified now; a separate queue).
- Train seeds 20261016 and 20261017 of the forward arm and of L\*. Labels are cross-fitted
  per seed: the C2-lab fold models are retrained per seed, as in step 1.
- **CONFIRMED** only if all three hold:
  - Δ(X − L\*) > 0 in **3/3** seeds;
  - the 3-seed mean Δ(X − L\*) ≥ +0.02;
  - the seed-paired bootstrap 95% CI of the mean excludes 0.
- About 32–36 GPU-h. The confirmation queue is built after the screen summary and launched
  on the user's go-ahead (budget).
- A confirmed arm becomes the candidate for the single later test evaluation, under a new
  pre-registration.

**Descriptive outputs (no decisions):**
- the swapped-image control Δ(X − X_swap);
- CheXbert macro-F1-14 and micro-F1-5;
- arm-cls full-val macro-AUROC-9 at the chosen checkpoint;
- probe AUROCs;
- stratum-wise Δs;
- training throughput, peak VRAM and resumes;
- generation lengths and stop reasons.

**Interpretation limit.** One seed. G1's seed SD on the subset is about 0.04, and the
bootstrap covers sampling only. GO leads to confirmation, not to a claim.

---

# Part C. Classifier arm (system classification output)

Folded in from `CLASSIFIER_DESIGN_DRAFT.md` (commit 23c2adc) with the user's decisions of
2026-11-11. Code: `scripts/exp2b_classifier_arm.py`.

**Goal and bar.** The goal is a system classifier better than G1-cls (full-val macro-AUROC-9
0.749), ideally matching or beating **C2** (0.841). Endpoint: macro-AUROC-9, uncalibrated,
U-Zero, mean over 3 seeds.

**Arms (all three kept, user decision).**

| Arm | Definition | Training |
|---|---|---|
| **K-RAD** | cls-only G-ENC classifier path on the RAD-DINO cache: `mlp2x_gelu` (768→4096→GELU→4096) per token → mean over 145 tokens → LN → Dropout 0.1 → Linear(4096→14). No LLM, no LoRA, no LM loss (exact affine shortcut `L2(mean GELU(L1 x))`) | **40% generator set** (35,106 studies), U-Zero manifest labels. BCE, AdamW lr 1e-4, wd 1e-4, 5% warm-up then cosine, batch 64, **10 epochs, last epoch kept**, fp32. Seeds 20261015, 20261016, 20261017. **On the GPU, queued after the step-2 generator jobs** (user decision) |
| **K-ENS2** | Fixed equal-weight, seed-matched logit mean of the Exp 2 C2 and C1 val predictions: p = σ(mean_m logit(clip(p_m, 1e-6, 1 − 1e-6))) | none; nothing is fitted |
| **K-ENS3** | Same rule over C2 + C1 + K-RAD | none beyond K-RAD |

K-FUSE (cls-only G-FUSE path) is not run (draft: optional, descriptive).

**Statistics and selection rule** (applied once, after all three arms exist).
- **Primary population:** the official-validate stratum (1,583 / 483), which RAD-DINO never
  saw. Full val and the carve-out stratum are secondary.
- **Method:** paired patient-cluster bootstrap, B = 2000, seed 20261015. Two-sided **98.33%**
  CIs (Bonferroni over 3 arms). Comparators C2, C1 and G1-cls come from their Exp 2
  `*_val_seeds3.csv` files.
- **Steps:**
  1. **Eligible** if CI_low(K − G1-cls) > 0.
  2. Status against C2:
     - **EXCEEDS** if CI_low(K − C2) > 0;
     - **MATCHES** if CI_low(K − C2) > **−0.010** (non-inferiority margin 0.010; user decision);
     - **BELOW** otherwise.
  3. K\* = the eligible arm with the best status, then the highest point estimate. An arm
     within 0.003 of that best point is preferred if it needs fewer models at inference
     (K-RAD < K-ENS2 < K-ENS3).
  4. If no arm is eligible: NO-GO, and G1-cls stays the system classifier.
- **Flags** (descriptive):
  - full-val Δ(K − C2) with the other sign from the primary Δ;
  - optimism: for K-RAD and K-ENS3, the carve-out Δ(K − C2) exceeds the official-validate
    Δ by more than 0.02.

**Caveats (stated now).**
- **An ensemble against its own member is not an independent comparison.** K-ENS2 and
  K-ENS3 contain C2 and C1. Δ(K-ENS − C2) and Δ(K-ENS − C1) are legitimate deployment
  comparisons, but not tests of an independent model, and every report of them says so.
- **Data size.** K-RAD uses 40% of the data, against 100% for C1 and C2. That is a handicap
  of about 0.01 AUROC (C1 − C1-40, Exp 2).
- **Winner's curse.** Selection and estimation both use val, and K\*'s val Δ is optimistic.
  No claim is made from val.
- **Exp 4.** K-RAD and K-ENS3 inherit RAD-DINO's MS-CXR exposure (§9). K-ENS2 is
  Exp-4-clean.

**Wiring.** K\*'s probabilities replace G1-cls as the system's classification output. The
generator and its label injection are unchanged. Swapping the injection source to K\* would
need new generator runs and is not part of this design.

---

## 8. Compute and GPU budget (this laptop, throttled; planning estimates)

| Queue stage | Content | GPU-h |
|---|---|---:|
| `c2comp` | C2-comp, 4 epochs × 52,659 studies + full-val predictions | 0.3 |
| `caches` | RAD-DINO (46,324 images) + C2-comp (46,324) | 0.6 |
| `probe` | EVA and RAD-DINO probes + gate (CPU, about 0.2 CPU-h) | 0 |
| `smoke` | 2 arms × (50 steps + 100-study generation), at up to 2 + 3 attempts | 0.5 |
| `train` | G-ENC stage 1 (1.6–1.9) + main (8.1–9.8); G-FUSE stage 1 (1.3–1.5) + main (6.5–7.6) | 17.5–20.8 |
| `generate` | 2 arms × 2 checkpoints × 2,500 + CheXbert | 2.9 |
| `extend` | 2 arms × (1,230 remaining + 2,500 swap) + G\* 1,230 + CheXbert | 2.0 |
| `score` | RadGraph of all step-2 generations | 0.3 |
| `lstar` | G3-C2lab training (4.7) + 2 × 2,500 + 1,230 generation + scoring | 6.0 |
| `classifier` | K-RAD 3 seeds × 10 epochs (GPU) + ensembles + selection (CPU) | 0.3 |
| **Screen total** | | **≈ 30–34 (planning 32)** |

- **Wall clock.** About 1.4–1.6 days of continuous GPU.
- **Ceiling 45 GPU-h.** The queue starts no new GPU job once the recorded total passes it,
  and stops for a user decision. The ceiling has margin for one more kill and restart.
- **Confirmation (later, on a GO):** about 32–36 GPU-h. Step 1's 3-seed extension would add
  about 2 × 7.6 GPU-h. Neither is in this queue.

## 9. Risks, and the Exp 4 consequence

| Risk | Mitigation |
|---|---|
| **Exp 4 contamination.** RAD-DINO's pre-training images include **752 of the 851** MS-CXR holdout subjects (`ENCODER_OPTIONS.md` §2.1) | **A G-ENC system, and K-RAD or K-ENS3, cannot be used for the Exp 4 grounding claims.** G-FUSE (ConvNeXt C2-comp trained on locked train, which excludes the holdout), K-ENS2 and the Exp 2 system stay Exp-4-clean. The forward-arm tie rule prefers G-FUSE |
| **Val optimism for RAD-DINO.** It saw images of all 3,113 carve-out patients (images only; no labels or reports) | Every encoder-sensitive decision uses the official-validate stratum: P-gate, S3, classifier selection. Optimism flags |
| In-sample encoder features (RAD-DINO saw generator-train images, SSL only) | Accepted, as in LLaVA-Rad. G-FUSE avoids it via C2-comp |
| Under-trained random-init projector | Stage-1 alignment; the swap control shows whether the image is ignored |
| Label redundancy: C2 tokens add nothing beyond the C2 labels | S1 is designed to detect exactly this |
| VRAM: longer prefix and KV cache | Smoke-fixed micro-batch and generation batch (§5.4); allocator caps |
| Driver update or sleep kills a run | Resume state every 100 steps (§5.6); skip-if-done |
| Seed noise (SD ≈ 0.04) | 3-seed confirmation with a 3/3 sign rule |
| Centre crop trims the long axis | Encoder-native preprocessing kept. Per-label F1 is reported descriptively |
| Expectation gap to LLaVA-Rad (0.562) | Stated: different LLM, LoRA r64, about 20× data, findings-only targets |
| Licences (RAD-DINO research-only; derived checkpoints) | Nothing in `models_external/` or `runs/` is committed or shared |

## 10. Queue, code and outputs

**Queue:** `scripts/exp2b_step2.py` (`plan`, `run [--dry-run] [--stages ...]`, `smoke`,
`select`, `summarize`).
- Stage order: `c2comp` → `caches` → `probe` (gate) → `smoke` → `train` (G-ENC stage 1, main;
  G-FUSE stage 1, main) → `generate` → `select` → `extend` → `score` → `lstar` → `classifier`
  → `summary`.
- Skip-if-done and a status file (`logs/step2_queue.status`).
- nvidia-smi logs: `logs/gpu_monitor_step2_<job>.log`.
- An unfinished run directory is moved aside, unless the trainer can resume it.

**Code.**
- `xraybench/{feature_cache_2b, encoders_2b, generator_2b}.py`.
- `scripts/exp2b_{step2_prep, cache_features, linear_probe, train_generator,
  generate_reports, classifier_arm}.py`.
- Exp 2 `train_generator.py`, `generate_reports.py` and `evaluate_predictions.py` (read-only
  reuse, unchanged).

**Run outputs** (git-ignored): `runs/step2/`, `runs/classifier/`, `data/cache/exp2b_visual/`.

**Results:** `experiments/experiment2b/step2_results.json` and `STEP2_RESULTS.md`, aggregates
only.

## 11. Open items of the drafts, resolved here (defaults unless stated)

1. **BiomedCLIP-CXR probe.** Not run; E\* is fixed to RAD-DINO. Reason: the user decided
   "G-ENC = RAD-DINO, no second-encoder arm", so the probe could not change any decision.
   This saves about 0.4 GPU-h and 10 GB of disk.
2. **Step-1 dependency (draft §11.8).** Resolved by step 1 GO. Label source C2-lab; G\* =
   G1-C2lab ckpt100; L\* = G3-C2lab (new).
3. **Exp 4 consequence (draft §11.3).** Recorded in §9: G-ENC, K-RAD and K-ENS3 systems are
   Exp-4-contaminated. G-FUSE and K-ENS2 are Exp-4-clean.
4. **Budget (draft §11.7).** The screen at about 32 GPU-h is accepted as implied by the
   user's arm decisions. A 45 GPU-h ceiling is a queue safety stop (§8).
5. **Implementation choices of draft §12.** Confirmed unchanged: stage-1 studies and order,
   projector init seed + 1009, token layouts, cache precision, C2-comp settings, swap control
   by seeded derangement, P3/P7/P8 generation with the 12,288 MiB cap, no test path.
6. **Micro-batch (draft §5.4).** Fixed by the smoke rule of §5.4. The draft said "the smoke
   run measures it"; the threshold and fallbacks are fixed here.
7. **Generation batch for the arms.** Fixed by the smoke rule of §5.4. The draft did not say
   how to handle the longer prefix. The step-1 out-of-memory rule applies to real jobs.
8. **Restart safety.** Resume state added to the step-2 trainer (§5.6). Not in the drafts.
9. **CI level.** 97.5% with two arms, 95% with one (draft §6, unchanged). It is applied by
   the summary code according to how many arms survive the pre-gates.
10. **Classifier arm (classifier draft §8).**
    - Keep all three arms (user).
    - K-RAD on 40% data (user).
    - K-RAD on the GPU after step 2's generator jobs (user).
    - Margin 0.010 (user).
    - No interim K-ENS2 run: draft §8.5 default, so selection runs once with all arms.
    - No K-FUSE and no K-RAD-100: draft defaults.
11. **Classifier-arm code status strings** now point to this file (section C).
12. **Confirmation queue and step-1 3-seed extension.** Prespecified (§6) or deferred to
    their own pre-registration (step 1). Not launched by this queue.

## 12. User decisions on record

- **2026-11-10** (draft §12):
  - download RAD-DINO;
  - both arms;
  - stage-1 alignment;
  - 145 tokens;
  - the same 40% generator set as Exp 2;
  - linear-probe screen first;
  - freeze after step 1.
- **2026-11-11:**
  - step-1 GO accepted, with C2-lab as the label source;
  - both arms kept (G-ENC RAD-DINO, G-FUSE ConvNeXt-token fusion);
  - classifier arm with all 3 arms; K-RAD on the 40% set on the GPU after the generator jobs;
    MATCHES margin 0.010;
  - caveat recorded: an ensemble against its own member is not an independent comparison.
