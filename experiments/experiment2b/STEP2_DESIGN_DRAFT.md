# Experiment 2b, step 2: chest-X-ray image encoder (DESIGN DRAFT, not pre-registered)

Status: **DRAFT, 2026-11-10.** It is written before any step-2 code, cache, training or
generation, and before any step-1 result exists.
- It becomes a pre-registration only after the user decides on §11. The step-1 outcome
  then fixes the label source (§2), and the file is copied to `STEP2_DESIGN.md` and
  committed before the first step-2 GPU job.
- Encoder evidence and contamination verdicts: `ENCODER_OPTIONS.md`.
- Step 1: `DESIGN.md`.

## 0. Scope and standing rules

- **Question.** Does a chest-X-ray-specific image representation make the image path
  matter for G1's reports, given the same injected labels?
- **Validation only.** Nothing is tuned or selected on test.
  - Step 2 makes **no test access**: no test feature cache, inference, generation or
    evaluation.
  - A final system may be tested once, later, under its own pre-registration and through
    the `xraybench` guard.
- **Frozen files are untouched.** That covers every file of Experiments 1 and 2. Exp 2
  and step-1 outputs are read only. Step-2 outputs go to `experiments/experiment2b/runs/`
  (git-ignored).
- **PhysioNet DUA.**
  - Report text is processed by local models only.
  - Only aggregates are written to tracked files or to the conversation.
  - Every agent prompt that touches the data repeats these rules.
- **Val numbers already seen** (declared, as in step-1 `DESIGN.md` §0):
  - all Exp 2 val results: G1 / G3 / G2 val-subset values; C1–C5 and G1-cls full-val
    AUROCs;
  - every step-1 val result that exists when this draft is frozen.

  None of them is re-used as a tuning signal here. The design choices below are fixed
  from the literature and from compute limits.
- **One GPU job at a time.** The VRAM limit and queue rules are those of step-1
  `DESIGN.md` §7: 14,848 MiB nvidia-smi limit, 12,288 MiB generation allocator cap,
  skip-if-done, `expandable_segments`.

## 1. Arms

Two candidate arms are screened. Both keep G1's LLM, LoRA, prompt and label injection;
only the image path changes.

| Arm | Image path → tokens into Vicuna | New trainable modules | Why |
|---|---|---|---|
| **G-ENC** (primary) | Frozen **RAD-DINO** ViT-B/14 at 518 px, last-layer patch grid 37×37×768 → fixed adaptive average pool to **12×12** plus the CLS token = **145 tokens × 768** → `mlp2x_gelu` projector (768→4096→GELU→4096, 19.9 M params, LLaVA-Rad's shape) | projector (random init) | Best matched-pipeline report-generation evidence; test-clean, verified (`ENCODER_OPTIONS.md` §2.1). BiomedCLIP-CXR replaces RAD-DINO only if it wins the §3 probe gate |
| **G-FUSE** (user's idea, option C of 2026-10-21) | Existing EVA → Q-Former → `llama_proj` (MiniGPT-4 init, as G1): **32 tokens**. **Plus** ConvNeXt-T "C2-comp" stage-4 map 7×7×768 = **49 tokens** → its own `mlp2x_gelu` projector. Total **81 tokens**, all inside `<Img>…</Img>` (EVA tokens first) | CNN projector (random init); `llama_proj` trained as in G1 | Cheapest arm. The only arm that keeps val, test **and Exp 4** clean. Tests whether CXR-supervised CNN features add to EVA tokens |

Fixed reference arms. All use seed 20261015 at their A13 checkpoints.

| Symbol | If step 1 is GO | If step 1 is NO-GO |
|---|---|---|
| **G\*** (current system) | G1-C2lab (step 1) | G1 (Exp 2) |
| **L\*** (labels-only counterpart: same labels, no image tokens; G3 recipe) | **G3-C2lab: new**, G3 recipe with C2-lab labels | G3 (Exp 2), existing outputs |

**"The image must matter" is tested as arm − L\*.** L\* gets exactly the same labels and
prompt, minus `<Img>…</Img>`.

**C2-comp** is ConvNeXt-T trained with the C2 recipe (P2, 4 fixed epochs as the step-1 fold
models, seed 20261015) on **locked train minus all 11,235 generator-train patients**, i.e.
52,659 studies.
- Its features are out-of-sample on every generator-train, val and future test study, from
  one model.
- The existing C2, and the step-1 fold models, saw generator studies, or have
  fold-dependent feature spaces.

## 2. Label injection (kept)

- **If step 1 is GO:** training prompts use the C2-lab out-of-fold labels, and val prompts
  the full-C2 labels, exactly as in G1-C2lab (step-1 `DESIGN.md` §2).
- **If step 1 is NO-GO:** C4-lab labels, exactly as in G1 (A14).
- The template is the identical `label_injected` file (SHA-256 recorded per P3). Only the
  number of spliced image embeddings changes.

## 3. Encoder pre-screen (cheap; runs before any generator spend)

**P-gate.**
- **Probes.** Same head and data for three encoders: EVA (existing Q-Former cache),
  RAD-DINO and BiomedCLIP-CXR.
- **Probe input:**
  - EVA: mean of its 32 tokens;
  - RAD-DINO and BiomedCLIP-CXR: [CLS ⊕ mean of the 144 pooled tokens].
- **Probe head:** LayerNorm → Linear(→14) with BCE (C3-style), fixed recipe:
  - AdamW lr 1e-3, wd 1e-4, batch 256;
  - **10 epochs, last epoch kept**: no early stopping, no val-based selection.
- **Training data:** the 35,106 generator-train studies, the same prefix for all three
  encoders.
- **Endpoint:** macro-AUROC-9 on the **official-validate stratum of val**, 1,583 studies /
  483 patients. Neither RAD-DINO nor, per its paper, BiomedCLIP-CXR saw these patients
  (`ENCODER_OPTIONS.md` §2.1). Full-val and carve-out values are reported descriptively.

**Rule.**
1. **Encoder choice.** E\* = argmax(probe AUROC) over RAD-DINO and BiomedCLIP-CXR. If they
   differ by < 0.005, E\* = RAD-DINO (licence, verifiable split, no report-text exposure).
2. **G-ENC runs only if** probe(E\*) − probe(EVA) ≥ **+0.02**. Otherwise G-ENC is dropped as
   no-go, and only G-FUSE proceeds.
3. **C2-comp sanity check.** It is reported descriptively against C2's known 0.841
   full-val macro-AUROC-9. If C2-comp's full-val macro-AUROC-9 is < 0.80, G-FUSE stops for
   a user decision.

**Why this is legitimate.** The probe is a val-based selection, which the protocol allows.
It uses the encoder-unseen stratum so that memorisation of carve-out patients cannot pick
the encoder.

## 4. Feature caching

| Cache | Content | Resolution / preprocessing | Studies | Disk |
|---|---|---|---:|---:|
| RAD-DINO | CLS + adaptive-avg-pooled 12×12 last-layer patches, fp16 | encoder-native: shortest edge → 518 bicubic, centre-crop 518, mean/std 0.5307 / 0.2583, from our stored 1024-px JPEGs | 35,106 train-prefix + 11,218 full val = 46,324 | 145×768×2 B = 223 KB/study, **≈ 10.3 GB** |
| BiomedCLIP-CXR (probe; G-ENC only if it wins) | same layout, **layer −2** (LLaVA-Rad's choice) | open_clip 518 preprocessing (shorter-side resize, centre-crop, CLIP mean/std) | 46,324 | ≈ 10.3 GB |
| C2-comp | stage-4 map 7×7×768, fp16 | P2: zero-pad to square, resize 224 | 46,324 | 75 KB/study, ≈ 3.5 GB |
| EVA / Q-Former | existing Exp 2 cache, read only | — | — | 0 |

- **Throughput (estimates).** ViT-B/14 at 518 px is about 0.30 TFLOP/image, against EVA-g at
  224 px at about 0.52. Expected ≥ 40 img/s, so about 20 min per encoder cache. C2-comp runs
  at about 300 img/s.
- **Format.** The existing `FeatureCacheWriter` layout, with new transform tags, e.g.
  `raddino518_pool12cls_fp16` and `c2comp224_s4_fp16`. Manifest SHA-256 and study-ID
  digests are checked as now.
- **Full patch tokens are not cached.** The full 1,369-token grid would be about 97 GB per
  encoder, and no learned resampler is planned.
- A future test cache would add about 0.7 GB and would count as one logged access in a
  later pre-registration. None is made here.

## 5. Training recipe (P3 / P7 / P8 reused; differences listed)

**Unchanged from G1.**
- Vicuna_Radiology in 4-bit NF4. LoRA r16 / α32 / dropout 0.05 on the 7 module types.
- AdamW lr 1e-4, wd 0.01, 3% warm-up then cosine. Effective batch 16, 1 epoch over the 40%
  generator prefix (35,106 studies).
- 2·BCE + LM, with the classifier head (LN → Dropout 0.1 → Linear(4096→14)) on the mean of
  the projected image tokens.
- Target truncated at 160 tokens + `###` (P6).
- A13 checkpoints at 50% / 100%.
- Inference:
  - greedy decoding, 160 new tokens, continuous loop (P8), bf16 casts (P7);
  - batch 40, or 32 under the step-1 out-of-memory rule.
- Seed 20261015 for the screen.

**Differences** (all fixed now; none is val-tuned):
1. **Encoder frozen in every arm.** No partial tuning: tuning would prevent caching, and
   the RAD-DINO card says fine-tuning is "typically not necessary".
2. **New projectors are `mlp2x_gelu`**, as in LLaVA-Rad and the RAD-DINO report-generation
   setup. Default PyTorch init, seeded.
3. **Stage-1 alignment for the randomly initialised projector.** G1's `llama_proj` starts
   from a pretrained alignment (MiniGPT-4); the new projectors start from nothing. Before
   the main run, each new arm trains **only its new projector** for 0.25 epoch:
   - the first 8,777 studies of the frozen generator order;
   - **label-free** G0b prompt, so the image is the only patient signal;
   - LM loss only; lr 1e-3, 3% warm-up then cosine; LoRA absent.

   This mirrors LLaVA stage 1. The main run then starts from that projector.
   **Declared confound:** new arms see 0.25 epoch of extra projector-only training.
4. **Micro-batch.** Longer sequences may not fit 8 × 2 within the VRAM limit.
   - The smoke run measures it, and if needed the run uses **4 × 4** (effective batch 16
     unchanged).
   - This is a throughput setting, recorded like P7.
5. **Prompt lengths and bucketing** use the arm's token count (145 or 81) instead of 32.

## 6. Endpoints and go/no-go (val only, prespecified)

**Data and analysis.**
- **Data.** Each arm generates the 2,500-study **val selection subset** (A13) at ckpt50 and
  ckpt100. The A13-selected checkpoint (ties → ckpt100) then also generates the **remaining
  1,230 official-validate studies**. With the 353 already in the subset, that gives the full
  official-validate stratum of 1,583 studies / 483 patients.
- The same is done for G\* and L\* where outputs are missing:
  - G1 already has full-val outputs for all 3 seeds (P10);
  - G3 has the val subset only.
- **Endpoints:**
  - primary: CheXbert micro-F1-14 against U-Zero labels of `target_original`;
  - co-endpoint: RadGraph F1 (`partial`, against `report_target`).
- **Analysis.** Paired patient cluster bootstrap (`evaluate_predictions.py compare --split
  val`, B = 2000, seed 20261015). The CI level is **97.5%** while two arms are screened
  (Bonferroni over arms), 95% if only one arm runs.

**GO for arm X (screen, seed 20261015).** All five must hold:

| # | Criterion | Set |
|---|---|---|
| S1 | **Image matters:** Δ(X − L\*) ≥ +0.02 micro-F1-14 **and** CI lower bound > 0 | val selection subset |
| S2 | **Beats the current system:** Δ(X − G\*) ≥ +0.02 **and** CI lower bound > 0 | val selection subset |
| S3 | **Holds where the encoder is blind:** Δ(X − L\*) > 0 **and** Δ(X − G\*) > 0 (point estimates) | full official-validate stratum, 1,583 studies |
| S4 | RadGraph not worse: Δ(X − G\*) ≥ 0 (point estimate) | val selection subset |
| S5 | **Pre-gate passed:** P-gate (§3) for G-ENC; C2-comp sanity check for G-FUSE | — |

Notes on the criteria:
- S3 is a direction check. The stratum's MDD is probably about 0.03, so S3 is not a
  significance test.
- An **optimism flag** (descriptive) is raised if Δ(X − L\*) on the carve-out stratum
  exceeds the same Δ on official-validate by > 0.03. That pattern would point to
  carve-out memorisation by the encoder.

**If both arms pass:** the larger Δ(X − L\*) on the val subset goes forward. If the two are
within 0.01, G-FUSE goes forward (Exp-4-clean, cheaper).

**Confirmation (only after a GO).**
- Train seeds 20261016 and 20261017 of the chosen arm and of L\*. G\* seeds come from Exp 2
  or the step-1 extension.
- **CONFIRMED** only if all three hold:
  - Δ(X − L\*) > 0 in **3/3** seeds;
  - the 3-seed mean Δ(X − L\*) ≥ +0.02;
  - the seed-paired bootstrap 95% CI of the mean excludes 0.
- A confirmed arm becomes the candidate for the single later test evaluation, under a new
  pre-registration.

**Descriptive (no decisions):**
- **Swapped-image control:** X generated with image features permuted across val-subset
  studies (seeded derangement); Δ(X − X_swap) is a direct reliance measure, as in Exp 3.
- CheXbert macro-F1-14, micro-F1-5 and macro-F1-5; per-label F1.
- Step-1 diagnostic D2 (label copying).
- X-cls full-val macro-AUROC-9 and calibrated ECE.
- Probe AUROCs.
- Stratum-wise Δs.
- Mean output length.

**Interpretation limit (stated in advance).**
- G1's seed SD on the val subset is about 0.04 (step-1 `DESIGN.md` §0), so a single-seed
  screen is noisy.
- The bootstrap CI covers sampling only.
- That is why GO leads to confirmation seeds, not to a claim.

## 7. Compute estimate (GPU-h, this laptop, throttled)

**Basis.**
- G1 training 5.43 GPU-h at 32 image tokens. The cost is assumed to scale with sequence
  length, about (n_img + 150) / 182:
  - 145 tokens: ×1.5–1.8;
  - 81 tokens: ×1.2–1.4.
- G0b-type projector-only training: 4.32 GPU-h/epoch.
- Generation: 0.7–1.0 s/study.

| Block | GPU-h |
|---|---:|
| Code smoke tests: 200 training steps + 100-study generation per new arm | 0.5 |
| RAD-DINO + BiomedCLIP-CXR caches (2 × about 20 min) | 0.7 |
| Probes (3 encoders) | 0.1 |
| C2-comp training (4 epochs × 52,659 studies) + cache | 0.4 |
| **G-ENC:** stage 1 (1.6–1.9) + main (8.1–9.8) + generation 2×2,500 + 1,230 (≈ 1.6) + swap control (0.6) | 12–14 |
| **G-FUSE:** stage 1 (1.3–1.5) + main (6.5–7.6) + generation (≈ 1.5) + swap control (0.6) | 10–11 |
| **L\*:** G3-C2lab train 4.7 + generation 1.3 (step-1 GO); or G3 official-validate fill 0.25 (NO-GO) | 6.0 / 0.25 |
| G\* official-validate fill (G1-C2lab: 1,230 studies; G1: none) | 0.25 / 0 |
| CheXbert + RadGraph scoring | 0.5 |
| **Screen total** | **≈ 31–35** (step-1 GO) / **≈ 25–29** (NO-GO) |
| Optional second-encoder G-ENC arm | +12–14 |
| Confirmation: 2 seeds × (chosen arm ≈ 10–12 without swap + L\* 6.0) | ≈ 32–36 |
| **Screen + confirmation** | **≈ 60–70** (about 3–4 days of continuous GPU) |

## 8. Code needed (CPU-first; no GPU until the smoke run)

1. **Encoder cache.** `scripts/cache_visual_features.py`, or a sibling script:
   - RAD-DINO (`transformers.Dinov2Model`, pinned revision `110cbc18…`, SHA-256 checked);
   - BiomedCLIP-CXR vision trunk (open_clip + the existing offline shim; layer −2);
   - C2-comp (stage-4 hook);
   - the 12×12 adaptive pool + CLS layout.
2. **`xraybench/generator.py`.**
   - Generic visual input: a list of (tokens, projector) blocks; `n_image_tokens` from the
     cache.
   - `mlp2x_gelu` option; checkpoint save/load of the extra projectors.
   - `prompt_lengths` already takes `n_image_tokens`.
3. **`scripts/train_generator.py`.** `--stage1-align` mode: new projector only, label-free
   prompt, LM loss, 0.25 epoch, lr 1e-3.
4. **C2-comp training.** A `--exclude-generator-patients` partition in the step-1 CNN
   cross-fit script. Reuse; no new trainer.
5. **Queue `scripts/exp2b_step2.py`.** Dry-run, skip-if-done, a status file, and a
   `summarize` command that applies §3 and §6 and writes `step2_results.json` (aggregates
   only).
6. **Tests (CPU).**
   - Token splice positions for 145 and 81 tokens.
   - Projector shapes.
   - Cache round trip on synthetic images.
   - A guard that refuses `--split test`.

## 9. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| **Val optimism.** RAD-DINO saw 100% of carve-out patients' images; BiomedCLIP-CXR saw their images **and reports** | G-ENC looks better on val than it will on test | Encoder chosen on the official-validate stratum (§3). S3 on that stratum. Optimism flag. Test is clean for both |
| **Exp 4 contamination** of RAD-DINO and BiomedCLIP-CXR systems (752/851 MS-CXR holdout subjects for RAD-DINO) | A G-ENC final system cannot be used for the Exp 4 grounding claims | User decision (§11). G-FUSE is Exp-4-clean; the Exp 2 system remains available for Exp 4 |
| **In-sample features.** The encoder saw the generator-train images | Train/val/test feature shift (also present in LLaVA-Rad) | Accepted for G-ENC (SSL, image-only). Avoided for G-FUSE via C2-comp |
| **Under-trained projector** (random init, 1 epoch, 35 k studies) | False no-go | Stage-1 alignment (§5.3). The swap control reveals an ignored image |
| **Label redundancy.** C2 tokens may carry nothing beyond injected C2 labels | G-FUSE fails S1 | That is an informative result. S1 exists to detect it |
| **VRAM.** Longer prefix plus KV cache (+113 tokens × 0.5 MB/token × batch) | Out of memory at train micro-batch 8 or generation batch 40 | Micro-batch 4×4 (§5.4); step-1 out-of-memory rule (batch 32); allocator cap 12,288 MiB |
| **Seed noise** (SD ≈ 0.04) | Screen passes or fails by chance | 3-seed confirmation with a 3/3 sign rule |
| **Centre crop** trims the long axis (costophrenic angles, apices) | Missed basal effusions | Encoder-native preprocessing kept (as LLaVA-Rad). Per-label F1 for Pleural Effusion is reported. Letterbox is a later option, not tuned here |
| **Expectation gap** | Step 2 alone will not reach 0.562. LLaVA-Rad also differs in LLM (Vicuna-1.5), LoRA r64, about 20× data, findings-only targets. G0a − G0b (+0.118) shows how much data volume matters | Stated up front. A data-scale step (100% locked train) is a separate decision |
| **Licences** | Derived checkpoints cannot be shared (BiomedCLIP-CXR: MSR licence; RAD-DINO: research use only) | Nothing in `models_external/` or `runs/` is committed |

## 10. Outputs (planned)

- `experiments/experiment2b/runs/step2/...` (git-ignored):
  - caches under `data/cache/exp2b_*`;
  - probe, C2-comp and generator runs;
  - generations and scoring.
- `experiments/experiment2b/STEP2_RESULTS.md` and `step2_results.json`: aggregates only.

## 11. Decisions needed from the user before freezing

1. **Download RAD-DINO** (`model.safetensors`, 346 MB, MIT, not gated). Yes or no.
2. **Which arms:**
   - G-ENC + G-FUSE (default);
   - one of them only;
   - also an optional second-encoder arm (BiomedCLIP-CXR, about +13 GPU-h).
3. **Exp 4 consequence.** Accept that a G-ENC system is Exp-4-contaminated. Or prefer
   G-FUSE as the only Exp-4-clean path.
4. **Stage-1 projector alignment** (§5.3, about +1.5 GPU-h per arm, a declared confound).
   Default: yes.
5. **Token budget.** 145 tokens for G-ENC (default) or 65 (8×8 + CLS; about −25% training
   cost, more pooling).
6. **Data.** Keep the 40% generator prefix for comparability (default). Going to 100%
   locked train costs about 2.5× the training GPU-h.
7. **Budget.** About 31–35 GPU-h screen, about 60–70 with confirmation. Is this acceptable?
8. **Step-1 dependency.** Freeze this design only after step 1's GO/NO-GO (default). Or
   freeze now with both branches (§1 table) and start the caches and probes in parallel
   with step-1 CPU work.

## 12. User decisions 2026-11-10 (recorded; this file is still a DRAFT, not pre-registered)

Answers to §11, given on 2026-11-10 before any step-2 cache, probe, training or generation, and
before any step-1 result. No val output of any step-2 model existed.

| §11 item | Decision |
|---|---|
| 1. Download RAD-DINO | **Approved.** Done 2026-11-10 at the pinned revision `110cbc18…`, hashes verified against the HF LFS records (`EXTERNAL_MODELS_2B.md`) |
| 2. Arms | **Both:** G-ENC (frozen RAD-DINO 518 px → 12×12 pooled patches + CLS = 145 tokens → 2-layer `mlp2x_gelu` projector) **and** G-FUSE (the existing 32 EVA/Q-Former tokens + 49 ConvNeXt-T 7×7 tokens through their own projector; ConvNeXt = C2-comp, retrained on locked train minus the generator-set patients). No optional second-encoder arm |
| 3. Exp 4 consequence | Not decided separately. Running G-ENC implies that a G-ENC system is Exp-4-contaminated (§9); G-FUSE stays the Exp-4-clean path. To be confirmed at the freeze |
| 4. Stage-1 projector alignment | **Yes** (default): ¼ epoch, label-free prompt, new projector only; a declared confound |
| 5. Token budget | **145** tokens for G-ENC (default) |
| 6. Generator data | **The same 40% generator subset as Exp 2** (`generator_train_40pct.csv`, 35,106 studies) |
| 7. Budget | Not stated separately; the arms above imply the §7 screen estimate |
| 8. Freeze timing | **Freeze after step 1's GO/NO-GO** (default). This file is not pre-registered or frozen now; it is copied to `STEP2_DESIGN.md` and committed before the first step-2 GPU job |
| P-gate (§3) | **Linear-probe encoder screen first** (default), on the official-validate stratum |

**Implementation choices made while writing the code (CPU only; to be confirmed or changed at
the freeze, none val-informed):**
- **Stage-1 studies.** The first ⌈0.25 × 35,106⌉ = 8,777 positions of the main run's seeded epoch
  order (`generator_data.epoch_order(n, seed)`), in that order. LM loss on the `label_free`
  template, lr 1e-3, 3% warm-up then cosine, effective batch 16, one checkpoint at the end. G-FUSE
  stage 1 trains only the CNN projector; `llama_proj` stays frozen at the MiniGPT-4 init and the
  EVA tokens are present. The main run loads the new projector from that checkpoint
  (`--init-from-align`, hash-checked).
- **Projector init.** Default PyTorch init under its own RNG seeded with `seed + 1009`, so the
  init does not depend on LLM or LoRA construction order.
- **Token layout.** RAD-DINO: `last_hidden_state` (after the final LayerNorm); CLS first, then
  the 12×12 `adaptive_avg_pool2d` of the 37×37 grid in row-major order. BiomedCLIP-CXR (probe):
  hidden state −2 (block 11 of 12, no final norm), same pooling. C2-comp: raw stage-4 map
  `features(x)` (768×7×7, before the head's LayerNorm2d), row-major. G-FUSE: EVA tokens first.
- **Cache precision.** Stored fp16. Computed under fp16 autocast for the ViTs and in fp32 for
  C2-comp. RAD-DINO uses its own `BitImageProcessor`.
- **C2-comp.** The P2 C2 settings, fixed 4 epochs under the 10-epoch cosine horizon, no val
  selection (as the step-1 fold models). It runs through `scripts/exp2b_step2_prep.py
  train-c2comp`, which reuses the `train_image_classifier.py` helpers; that script itself has no
  fixed-epoch mode. Training list `experiments/experiment2b/subsets/c2comp_train_complement.csv`
  (hash in that folder's `checksums.sha256`).
- **Swapped-image control.** A seeded derangement over the generated population (`--swap-images-seed`).
- **Generation.** P3/P7/P8 as G1, with the step-1 allocator cap of 12,288 MiB.
- **No test access** anywhere in the step-2 code: no `test` choice in any CLI, and the step-2
  cache classes refuse the test split.
