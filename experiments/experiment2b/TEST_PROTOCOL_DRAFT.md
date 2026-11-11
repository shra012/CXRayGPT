# Experiment 2b: final test-run protocol (DRAFT)

Status: **DRAFT, 2026-11-11. Not frozen. Not pre-registered.** The user's decisions U1–U6 (§11) are
recorded here as of 2026-11-11; the draft is still not frozen.
- Written blind to step 2. No step-2 val result (probe, smoke, generation, scoring, selection,
  classifier or summary file) was read to write it. Only the frozen designs, the step-1 results
  and Exp 2 file names, sizes and timing metadata were used.
- It becomes binding only when it is copied to `TEST_PROTOCOL.md` with the open decisions of
  §11 filled in, and that file is committed. That commit must come **before** any step-2-informed
  edit and before `freeze`. The draft stays as history.
- No test access of any kind was made to write it or its code. The CPU tests use synthetic data and
  temporary access logs.

**Sources.**
- `STEP2_DESIGN.md` (frozen, sha256 `aa94573e…`): arms, selection rules S1–S5, forward-arm rule,
  classifier rule (part C).
- `DESIGN.md` (step 1) and `STEP1_RESULTS.md`: G\* = G1-C2lab ckpt100, C2-lab labels.
- Exp 2 Phase 7 machinery (`scripts/exp2_pipeline.py`, `xraybench.evaluate.guard_split_access`,
  `G_ACCESS.json`).

**Standing rules.**
- The test split is used **once**, for the systems this protocol names, through the `xraybench`
  guard. Every access is logged in `experiments/test_access_log.csv` as `experiment2b`.
- Nothing is tuned or selected on test.
- PhysioNet DUA:
  - local models only;
  - aggregates only in tracked files and in conversation;
  - row-level outputs stay in git-ignored `experiments/experiment2b/runs/test/`.
- One GPU job at a time. The test run starts only after the step-2 queue has finished and the GPU
  is idle (< 2,560 MiB in use).
- Frozen files are not edited: Exp 1 files; Exp 2 `PROTOCOL_AMENDMENTS.md`, `ANALYSIS_FREEZE.*`
  and `G_ACCESS.json`; Exp 2b `DESIGN.md` and `STEP2_DESIGN.md`. Changes go to `DEVIATIONS.md`.

---

## 1. Questions answered on test

| # | Question | Contrast (Δ = B − A) | Family |
|---|---|---|---|
| Q1 | Does the Exp 2b report system beat the Exp 2 system? | R\* − G1 seed 20261015 (seed-matched) | F1 (primary), F2 |
| Q2 | How far is it from LLaVA-Rad? | R\* − EXT | F1 (primary), F2 |
| Q3 | If R\* is an image arm: do the step-2 claims hold on test? | R\* − G\*, R\* − L\* | F3 |
| Q4 | If a new classifier K\* was chosen: is it better than G1-cls, and how does it compare with C2 and C1? | K\* − G1-cls, K\* − C2, K\* − C1 | F4 |

## 2. Selection of the systems (strict STEP2_DESIGN.md rules; no choice made here)

The branch is read from `experiments/experiment2b/step2_results.json` by
`scripts/exp2b_test_run.py freeze`, which calls `resolve_branch()`.

### 2.1 Report system R\*

| `forward_arm` in step2_results.json | Meaning (STEP2_DESIGN.md §6) | R\* | Checkpoint | New test generations |
|---|---|---|---|---|
| `null` (both arms NO-GO or dropped at a pre-gate) | Neither image arm beat G\* and L\* on val | **G1-C2lab** (= G\*) | ckpt100 (step-1 A13) | R\* only |
| `G-ENC` | G-ENC passed S1–S5 (and won the forward-arm rule if both passed) | **G-ENC** | its A13 checkpoint (`selection_G-ENC.json`) | R\*, G\* (G1-C2lab ckpt100), L\* (G3-C2lab at its A13 checkpoint) |
| `G-FUSE` | G-FUSE passed S1–S5 (or tied within 0.01 with G-ENC: G-FUSE goes forward) | **G-FUSE** | its A13 checkpoint (`selection_G-FUSE.json`) | R\*, G\*, L\* |

- **One seed (deviation from STEP2_DESIGN.md §6).** §6 sends a GO arm to a 3-seed confirmation
  and makes only a confirmed arm the test candidate. The user decided on 2026-11-11 that
  Exp 2b uses one seed only, with no confirmation seeds and the 45 GPU-h ceiling kept. A
  screen-GO arm therefore becomes R\* directly.
  - This must be logged as **D-2b-2** in `DEVIATIONS.md` before the freeze (draft text in §12).
  - It is the single largest limitation of the test claims (§9).
- **G\* and L\* on test** (only when R\* is an image arm).
  - G\* is needed for Q3 ("beats the current system").
  - L\* is needed for "the image matters". L\* is included by default (`--include-lstar auto`).
  - Dropping L\* saves about 0.8 GPU-h and one test access, but Q3 then has only one contrast.
    This is decision U3 (§11).
- When R\* = G1-C2lab, L\* is not generated. Exp 2 already tested the image effect (G1 − G3) on
  test, and the protocol makes no new image claim.

### 2.2 Classifier K\*

| `classifier.decision.k_star` | Meaning (STEP2_DESIGN.md part C) | System classifier on test | New test outputs |
|---|---|---|---|
| `null` ("NO-GO: keep G1-cls") | No arm eligible (CI_low(K − G1-cls) ≤ 0) | **G1-cls** (Exp 2, already tested) | none; no F4 |
| `K-RAD` | Eligible, best status, highest point, fewest models within 0.003 | **K-RAD** (3 seeds) | RAD-DINO test cache, 3 K-RAD inferences |
| `K-ENS2` | as above | **K-ENS2** = logit mean of C2 + C1 (seed-matched) | 1 ensemble output from Exp 2 C2/C1 test predictions |
| `K-ENS3` | as above | **K-ENS3** = logit mean of C2 + C1 + K-RAD | RAD-DINO test cache, 3 K-RAD inferences, 1 ensemble |

- If the decision is not final (an arm is missing), `freeze` refuses and the user decides.
- K\*'s probabilities replace G1-cls as the system classifier. Generator label injection stays
  C2-lab (STEP2_DESIGN.md part C, "Wiring").

### 2.3 Every branch (accesses and GPU)

The test-access count is the same for every K\* column except as shown:

| R\* \ K\* | none (G1-cls) | K-RAD | K-ENS2 | K-ENS3 |
|---|---|---|---|---|
| G1-C2lab | 3 accesses, ~0.7 GPU-h | 8, ~0.8 | 5, ~0.7 | 9, ~0.8 |
| G-ENC (L\* on) | 6, ~3.2 | 10, ~3.2 | 8, ~3.2 | 11, ~3.2 |
| G-FUSE (L\* on) | 6, ~3.0 | 11, ~3.1 | 8, ~3.0 | 12, ~3.1 |

- **GPU-h** = the test run plus the val preflight. It is planning only, from measured Exp 2 timings:
  - G1 test generation 0.74 s/study; G3 0.86 s/study;
  - test feature cache 104 s;
  - CheXbert about 15 s and RadGraph about 25 s per set.
- **K-RAD inference** runs on the CPU.
- Exact lists: `python scripts/exp2b_test_run.py plan --branch R=<R*>,K=<K*>`.

## 3. Endpoints and data

- **Population.** The full locked test split: **2,986 studies, 289 patients**, identical for every
  model.
- **Primary.** CheXbert micro-F1-14, U-Zero, against the CheXbert labels of `target_original`
  (`ref_target_original_test.csv`, Exp 2). This is the same endpoint as step 1 and step 2, and as
  the Exp 2 P-rep analysis.
- **Secondary.** RadGraph F1 (`radgraph` model, `partial` reward) against `report_target`.
- **Descriptive.**
  - U-Ones micro-F1-14, macro-F1-14 and micro-F1-5;
  - sensitivity reference `report_target` (CheXbert labels of `ref_report_target_test.csv`);
  - generation lengths and stop reasons.
- **Classification (F4).** Macro-AUROC-9, uncalibrated, U-Zero manifest labels, averaged over 3 seeds
  (K-RAD, C2, C1 and G1-cls each have 3 seeds; ensembles are seed-matched).
- **GREEN: not run (user decision U4, 2026-11-11).** The option is kept in the code but is off.
  - Scope: R\* only, on the pre-registered Exp 2 B2 patient-level subset (1,011 studies), paired
    with the existing G1 and G0b GREEN subset scores. Descriptive.
  - Cost: about **3.4 GPU-h**. Exp 2 measured about 3.3 h per 1,011-study set in 4-bit, which is
    more than the rest of the test run.
  - No EXT comparison is possible: LLaVA-Rad has no GREEN scores.
  - Decision U4: no.

### 3.1 Re-using the Exp 2 test results (no regeneration)

A paired comparison needs per-study outputs of both systems on the same studies, scored by the same
scorer against the same reference. Exp 2 Phase 7 left exactly that on disk (git-ignored), and it is
re-used as is:

| Model | Exp 2 per-study files re-used | Seeds |
|---|---|---|
| G1 (Exp 2 system, C4-lab injection) | `runs/scoring/test/merged/G1_test_seeds3_{chexbert,radgraph}.csv` | 20261015–17, ckpt50 |
| G0b (XRayGPT recipe retrained) | `merged/G0b_test_seeds3_{chexbert,radgraph}.csv` | 3 |
| G0a (released XRayGPT) | `chexbert/G0a_test.csv`, `radgraph/G0a_test.csv` | — |
| EXT (LLaVA-Rad) | `chexbert/EXT_test.csv`, `radgraph/EXT_test.csv` | — |
| References | `chexbert/ref_target_original_test.csv` (primary), `ref_report_target_test.csv` (sensitivity) | — |
| C2, C1, G1-cls (F4, ensembles) | `merged/{C2,C1,G1-cls}_test_seeds3.csv`; C2 seed 20261015 `test_predictions/C2_seed20261015_test.csv` (C2-lab labels) | 3 |

**Rules.**
- Exp 2 **aggregate** numbers are **not** re-used for any contrast: they cannot be paired.
  Contrasts are recomputed from the per-study files on identical bootstrap draws.
- The re-used files are sha256-hashed at freeze time, re-checked before the run and inside the
  analysis, and checked against the input hashes in Exp 2's `spec_report_test.json`
  (`exp2_spec_contains_reused_sha256`).
- New generations are scored with the same scorer code, through private copies of the Exp 2 test
  scorer caches. Exp 2 files are never written.
- `freeze` refuses if any scorer or statistics module (`evaluate_predictions.py`,
  `report_metrics.py`, `radgraph_scorer.py`, `green_scorer.py`, `evaluate.py`, `stats.py`,
  `metrics.py`) differs from the Exp 2 test commit `84b0c50`. Today they are identical (tested).
- The Exp 2 texts are not re-scored. CheXbert labelling and RadGraph scoring are deterministic
  with identical code, so re-scoring would reproduce the same files.

### 3.2 Comparator for "the Exp 2 system" (decision U1, user 2026-11-11)

- **Primary (F1, F2): G1 seed 20261015 only**, seed-matched to R\* and to the step-1/step-2
  reference seed. Both sides of the contrast are then single runs of the same seed.
- **G1 3-seed mean** (the number Exp 2 reported) appears only as a **descriptive** row, never in
  a Holm family.
- The bootstrap covers study sampling only (§9).

## 4. Statistics, families and multiplicity

**Method.**
- Paired patient-cluster bootstrap (`xraybench.stats`): **B = 2000, seed 20261015**, the same draws
  for every model.
- Two-sided 95% percentile CIs.
- p = min(1, (2·min(#Δ\* ≤ 0, #Δ\* ≥ 0) + 1)/(B + 1)) (Exp 2 protocol §6).
- Multi-seed models enter as the per-replicate mean over seeds.

**Holm families.** Holm runs within each family at α = 0.05.

| Family | Metric | Contrasts | When |
|---|---|---|---|
| F1 primary | CheXbert micro-F1-14 | R\* − G1 seed 20261015, R\* − EXT | always |
| F2 secondary | RadGraph F1 | R\* − G1 seed 20261015, R\* − EXT | always |
| F3 image path | CheXbert micro-F1-14 | R\* − G\*, R\* − L\* (R\* − G\* only if L\* is off) | R\* ∈ {G-ENC, G-FUSE} |
| F4 classification | macro-AUROC-9 | K\* − G1-cls, K\* − C2, K\* − C1 | K\* ≠ G1-cls |

**Descriptive, unadjusted.**
- R\* − G1 3-seed mean (U1: descriptive only), R\* − G0b, R\* − G0a;
- G\* − G1 seed 20261015 (label-source effect, when G\* is generated) and G\* − L\*;
- the F1 contrasts against the `report_target` reference;
- U-Ones;
- (GREEN is not run, U4.)

**Claims allowed.**

| Claim | Condition |
|---|---|
| "R\* improves on the Exp 2 system" | F1 R\* − G1 seed 20261015 Holm-rejected with Δ > 0 |
| "R\* outperforms LLaVA-Rad" | F1 Holm-rejected with Δ(R\* − EXT) > 0 |
| Gap to LLaVA-Rad | Otherwise reported as Δ with its 95% CI. No equivalence or non-inferiority claim: no margin was pre-registered |
| "Image path matters on test" | F3 R\* − L\* Holm-rejected with Δ > 0 |
| "Beats the current system on test" | F3 R\* − G\* Holm-rejected with Δ > 0 |
| Classifier claims (F4) | Superiority as Holm-rejected with Δ > 0 |

**Classifier status against C2** (STEP2_DESIGN.md margin, now at 95%):
- EXCEEDS if CI_low(K\* − C2) > 0;
- MATCHES if > −0.010;
- BELOW otherwise.

For K-ENS2 and K-ENS3, every Δ against C2 or C1 is reported with the caveat that an ensemble is
not independent of its own members.

## 5. Freeze (G-FREEZE-2B)

`python scripts/exp2b_test_run.py freeze` writes `experiments/experiment2b/TEST_FREEZE.json`. It
never overwrites, and it refuses unless `TEST_PROTOCOL.md` is committed. The record holds:

- **Branch.** R\*, K\*, G\*/L\* inclusion, GREEN; the `step2_results.json` sha256; the
  `STEP2_DESIGN.md` sha256; the `TEST_PROTOCOL.md` sha256.
- **Checkpoints, hashed now** (each re-hashed against its run record; filled at freeze time):

  | System | Checkpoint | sha256 |
  |---|---|---|
  | R\* | `<A13 tag from selection_<R*>.json, or ckpt100 for G1-C2lab>` | `<filled at freeze>` |
  | G\* = G1-C2lab | ckpt100 | `7f2d0f02…` (step-1 run record; re-hashed at freeze) |
  | L\* = G3-C2lab | `<A13 tag>` | `<filled at freeze>` |
  | C2-comp (G-FUSE only) | final | `<filled at freeze>` |
  | K-RAD heads (seeds 20261015–17) | `head.pt` | `<filled at freeze>` |

- **Generation settings.**
  - R\* uses its smoke-fixed generation batch (`runs/step2/smoke/<arm>_settings.json`);
  - G\* and L\* use batch 40;
  - all use the 12,288 MiB allocator cap, greedy decoding, 160 new tokens, P7 bf16 and the P8
    continuous loop. These are unchanged from val.
- **Thresholds.**
  - The only thresholded step is C2-lab label injection: C2's frozen P1 temperature and
    val F1-max thresholds (`params_val.json`, sha256 recorded). These are the same parameters as
    the val labels of step 1.
  - AUROC needs no threshold.
  - Nothing else has a threshold.
- **Inputs.** The re-used Exp 2 files and references with sha256 (§3.1); the C2 test predictions
  and parameters used for the C2-lab test labels.
- **Plan.** The planned test-access list (§6) and the GPU estimate.
- **Code.** The code fingerprint (sha256 of `scripts/*.py`, `scripts/*.sh`, `xraybench/*.py`) and
  the scorer-code check.

`TEST_FREEZE.json` is committed (no row data in it). `run` re-hashes every file in it and refuses
on any difference.

## 6. Allowed test accesses (G-ACCESS-2B)

**What counts as an access.** Any step that reads test images or features, makes a new model output
on test, or computes a test metric. Each one:
- is one invocation of `xraybench.evaluate.guard_split_access`;
- is logged as `experiment=experiment2b` with reason
  `Exp2b test planned access k/N: <kind> <model> [seed s]`;
- is made by `scripts/exp2b_test_workers.py` or by `exp2b_test_run.py analyze`, after every input
  has been verified and before any test row is read.

**What is not an access** (Exp 2 P10(3)): CheXbert, RadGraph or GREEN scoring of generated test
text; copying scorer caches; G-ACCESS and the summary.

**Planned list, in order.** k runs 1…N; the number is per branch (§2.3).

| # | kind (logged `analysis`) | model | When |
|---|---|---|---|
| 1 | labels (`labels`) | C2-lab, seed 20261015: binarise the Exp 2 C2 test probabilities with the frozen P1 parameters (no image read) | always |
| · | cache (`feature_cache`) | RAD-DINO test token cache (2,986 studies, separate root `data/cache/exp2b_visual_test`) | R\* = G-ENC or K\* ∈ {K-RAD, K-ENS3} |
| · | cache (`feature_cache`) | C2-comp test token cache | R\* = G-FUSE |
| · | generation (`generation`) | R\*, full test split | always |
| · | generation | G\* = G1-C2lab ckpt100 | R\* image arm |
| · | generation | L\* = G3-C2lab | R\* image arm and L\* on |
| · | cls_inference (`cls_inference`) | K-RAD seeds 20261015, 20261016, 20261017 (CPU) | K\* ∈ {K-RAD, K-ENS3} |
| · | cls_inference | K-ENS2 / K-ENS3 logit mean | K\* ∈ {K-ENS2, K-ENS3} |
| N−1 (or N) | evaluation (`evaluate`) | report families F1–F3 + descriptive, one analysis | always |
| N | evaluation | classification family F4, one analysis | K\* ≠ G1-cls |

- The EVA/Q-Former test cache for G-FUSE and G1-C2lab is Exp 2's existing test cache. Reading it
  is part of the generation access, not a new cache access.
- **Before the run** (`precheck`):
  - the executor's access list equals the frozen list entry by entry;
  - the log holds no `experiment2b` rows;
  - the tracked tree is clean;
  - every frozen file has its sha256;
  - the val preflight (§8.2) passed with the same code fingerprint.
- **After the run**, `g-access` writes `G_ACCESS_2B.json`. It passes only if the logged
  `experiment2b` rows equal the plan:
  - count, numbers 1…N each exactly once;
  - analysis kind per entry;
  - unique ids, split = test.

## 7. Failure handling (no automatic retry; as Exp 2 Phase 7 / DESIGN 9.6)

- The first failure stops the queue and writes `runs/test/test_failure.json`. The record names the
  job, its access and whether that access was already logged.
- A second start is refused without `--resume-approved <deviation id>`.
- A logged access is never repeated unless `--rerun-access <n>` names it.
- Both need:
  - a documented cause (bug, out-of-memory, driver kill);
  - a `DEVIATIONS.md` entry;
  - user approval.
- A repeated access is reported in G-ACCESS-2B as a deviation, never hidden.
- **Out of memory during a test generation** follows the step-1 rule:
  - rerun once with identical settings after checking other GPU use (approved resume);
  - otherwise step down one batch size, as a deviation.
- **Driver updates.** Pause Windows Update driver installs for the duration (D-2b-1).

## 8. Order and GPU budget

### 8.1 Order

1. Step-2 queue finishes; `summarize` writes `step2_results.json`.
2. Log D-2b-2 (one seed) in `DEVIATIONS.md`.
3. Fill §11 in `TEST_PROTOCOL.md` and commit it.
4. `freeze`, then commit `TEST_FREEZE.json`.
5. `run --stages preflight` (val only, §8.2). The result must pass.
6. `run`. The stages run in this order (GPU jobs one at a time; scoring and analyses on the CPU
   where they can):
   1. copy scorer caches;
   2. C2-lab test labels;
   3. caches;
   4. generations (R\*, then G\*, then L\*);
   5. CheXbert and RadGraph of the new sets (GREEN if on);
   6. K-RAD inference and the ensemble;
   7. report analysis;
   8. classification analysis;
   9. G-ACCESS-2B;
   10. `test_results.json`.
7. Write `TEST_RESULTS.md` from `test_results.json` (aggregates only), and update
   `experiments/PROGRESS.md`.

### 8.2 Val preflight (no test access)

Every worker code path is run on val and compared with the existing step-2 / step-1 val outputs
(`PREFLIGHT_2B.json`):

| Worker path | Check | Tolerance |
|---|---|---|
| C2-lab labels on val | identical to step-1 `val_labels.csv` | exact |
| R\* generation, image arms, on the remaining 1,230 official-validate studies | identical text to the step-2 generation | exact-text agreement ≥ 0.99 |
| Cache, first 256 val studies | equal to the step-2 val cache | max \|Δ\| ≤ 0.02 and cosine ≥ 0.999 |
| K-RAD | equal to `val_probs.csv` | max \|Δ\| ≤ 1e-4 |
| Ensemble | equal to the step-2 ensemble file | max \|Δ\| ≤ 1e-4 |

A failed check stops the test run for a decision.

### 8.3 GPU budget

| Item | GPU-h |
|---|---:|
| R\* generation (G1-C2lab / G-ENC / G-FUSE) | 0.7 / 1.05 / 0.9 |
| G\* generation (image-arm branches) | 0.7 |
| L\* generation (if on) | 0.8 |
| Test caches | ≤ 0.1 |
| CheXbert + RadGraph, per new set | 0.03 |
| Val preflight (image arm) | ~0.5 |
| **Total** | **~0.7 (R\* = G1-C2lab) to ~3.2 (G-ENC with G\* + L\*)** |
| GREEN for R\* (optional) | +3.4 |

The test run is outside the step-2 45 GPU-h ceiling, which applies to the step-2 queue. It is
logged separately.

## 9. Limitations stated in advance

- **One training seed.**
  - R\* is a single run (seed 20261015). G1's val-subset seed SD is about 0.04 micro-F1-14, and
    the bootstrap covers study sampling only.
  - A test difference is a statement about this trained model, not about the recipe.
  - The 3-seed confirmation of STEP2_DESIGN.md §6 was dropped (D-2b-2).
  - The Exp 2 comparators G1 and G0b have 3 seeds; that asymmetry is reported.
- **Selection on val.** R\* and K\* were chosen on val. Their val Δs are optimistic, and test
  removes that optimism. The seed draw stays uncontrolled.
- **Small test cluster count.** 289 patients, so the CIs are wide. Exp 2's MDD record applies as
  a reference for detectability.
- **System comparison, not a factorial one.**
  - R\* − G1 changes the label source (C4-lab → C2-lab) and, for image arms, the image path.
  - The G\* and L\* contrasts (F3) separate those.
- **LLaVA-Rad** differs in LLM, LoRA rank, data scale (about 20×) and targets. Δ(R\* − EXT)
  compares deployed systems, not recipes.
- **Classifier ensembles.** K-ENS2 and K-ENS3 contain C2 and C1. Their Δs against them are
  deployment comparisons, not tests of an independent model.
- **Exp 4 cleanliness.**
  - RAD-DINO's pre-training images include 752 of the 851 MS-CXR holdout subjects
    (`ENCODER_OPTIONS.md` §2.1). A **G-ENC** R\*, **K-RAD** or **K-ENS3** cannot be used for any
    Exp 4 grounding claim.
  - G1-C2lab, **G-FUSE** (C2-comp is trained on locked train only) and **K-ENS2** remain
    Exp-4-clean.
  - The test run itself does not touch MS-CXR.

## 10. Code and tests

- **`scripts/exp2b_test_run.py`.**
  - Commands: `plan [--branch R=..,K=..] [--jobs] [--preflight]`, `freeze`,
    `run [--dry-run] [--stages ...] [--resume-approved ID] [--rerun-access n]`,
    `analyze --kind report|cls`, `g-access`, `summarize`, `copy-caches`, `preflight-compare`.
  - Also holds: branch resolution, access plan, job list, executor with no-retry semantics,
    prechecks, analyses and G-ACCESS-2B.
- **`scripts/exp2b_test_workers.py`.**
  - The guarded test workers: `c2lab-labels`, `cache`, `generate --engine exp2|exp2b`,
    `krad-predict`, `ensemble`.
  - The generators run unchanged code. For the step-2 script, the worker supplies the test split,
    test labels and test caches in-process.
  - No file used by the running step-2 queue was modified.
- **`tests/test_exp2b_test_run.py`** (CPU, synthetic, temporary logs). It covers:
  - every branch's plan and job list (executor list = planned list);
  - guard refusals (nothing logged);
  - one logged `experiment2b` row per worker or analysis;
  - G-ACCESS-2B pass and fail cases;
  - no-retry, resume and rerun-access;
  - the busy-GPU stop;
  - the test cache writer;
  - report and classification analyses with Holm;
  - scorer code unchanged since the Exp 2 test.

  Under `xrb-llm`, it also runs the G-ENC test generation through the worker on a tiny model (one
  access) and checks that val-mode output equals the unwrapped step-2 script byte for byte.

## 11. User decisions (recorded 2026-11-11; the draft is still not frozen)

| # | Decision | User decision 2026-11-11 | Effect on the code |
|---|---|---|---|
| U1 | Comparator "Exp 2 system" in F1/F2 | **G1 seed 20261015 only (seed-matched) is primary.** The G1 3-seed mean is a descriptive row only, in no Holm family | `comparisons()`: F1/F2 pairs use `G1-s20261015`; `G1` is in `descriptive_pairs` |
| U2 | D-2b-2: one seed, the screen GO arm goes straight to test, no confirmation seeds | **Accepted.** Log D-2b-2 at freeze time as drafted in §12 | none (a `DEVIATIONS.md` entry at freeze) |
| U3 | L\* (G3-C2lab) on test when R\* is an image arm (+0.8 GPU-h, +1 access) | **Yes** | `freeze --include-lstar auto` (default) = on for image arms |
| U4 | GREEN for R\* on the B2 subset (+3.4 GPU-h) | **No** | `freeze` without `--green` (default) |
| U5 | No non-inferiority or equivalence claim against LLaVA-Rad; superiority or "gap with CI" only | **Acknowledged** | none (§4 claims table) |
| U6 | If `forward_arm` is null | **Test G1-C2lab alone** | `resolve_branch()`: R\* = G1-C2lab |

The open item left before the freeze: the step-2 summary (`step2_results.json`), then
`TEST_PROTOCOL.md` committed from this draft.

## 12. Draft text of D-2b-2 (to append to DEVIATIONS.md at freeze time)

> **D-2b-2 (2026-11-11): one seed only; no confirmation seeds before the test.**
>
> - **Type.** Protocol change (user decision).
> - **What changes.** `STEP2_DESIGN.md` §6 prespecified a 3-seed confirmation (seeds 20261016,
>   20261017 of the forward arm and of L\*) before an arm could become the test candidate. The
>   user decided on 2026-11-11 that Exp 2b uses a single seed (20261015), with the 45 GPU-h
>   ceiling kept. The screen's forward arm (or G1-C2lab if none) goes to the single test run under
>   `TEST_PROTOCOL.md`.
> - **Effect.** Test claims concern one trained model per arm. Seed variance (SD ≈ 0.04 on the val
>   subset) is not covered by the bootstrap and is stated as a limitation.
> - **Decided before** any step-2 val result was read.
