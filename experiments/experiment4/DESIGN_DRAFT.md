# Experiment 4: anatomical grounding and localization (design draft)

Status: **DRAFT, 2026-11-18.** Docs only. No Experiment 4 code exists, and no Experiment 4 model
output has been produced or seen. No GPU job was run. No MS-CXR image was opened, and nothing was
run on the 883-image held-out pool. The only data touched while drafting were aggregate counts
computed on the CPU from the MS-CXR CSV (`data/ms-cxr/MS_CXR_Local_Alignment_v1.1.0.csv`) and the
`dicom_id`/`split` columns of the locked manifest (test membership only). No MIMIC text and no
row-level data appear here.

Items marked **[USER Dn]** need a user decision before the freeze (§16). Everything else is a
proposal that becomes binding when this draft is promoted to `DESIGN.md` and committed, before any
Experiment 4 inference on MS-CXR images.

Inherits, unchanged:
- `experiments/experiment1/EVALUATION_PROTOCOL.md` (FROZEN): units of analysis, data-use rules
  (§3, incl. rule 4: holdout subjects absent from train/val, "Experiment 4 may use them"),
  statistics, reproducibility record, amendment rule.
- Experiment 2 `DESIGN.md` + `PROTOCOL_AMENDMENTS.md` (decoding P3/P6–P8, VRAM stop rule
  14,848 MiB, test-access counting P10(3)), `CONTAMINATION.md` §3 rule 5 (Exp 4 set defined by our
  subject-level holdout, not by MS-CXR's split column).
- Experiment 2b `STEP2_DESIGN.md` §9 (contamination verdicts) and `TEST_FREEZE.json` (weights).
- Experiment 3 `DESIGN.md` §5.2 and amendment A-E3-1 (occlusion geometry, fill and the
  irrelevant-region chain), decision D2 (pool untouched by Exp 3), firewall §13.4.

Experiment 4 amendments: `A-E4-n`; deviations: `experiments/experiment4/DEVIATIONS.md` (`D-E4-n`).
Frozen documents of Experiments 1–3 are not edited.

## 0. Question and what is at stake

The revision plan (Experiment 4): a finding counts as **grounded** only if it is clinically
correct, anatomically localized, and causally sensitive to the relevant region. Otherwise
"grounded reasoning" leaves the title and claims. The claim table needs Experiments 3 **and** 4
for "visually grounded".

Facts carried in:
- **Exp 3 (test):** G1 (Exp 2 system) is not image-dependent (IDI −0.003; OVR-FP G1 − G3 −0.009
  n.s.). G-ENC is image-dependent (IDI 0.159) but fails the gate (NORM-override 0.52; occlusion
  RE −0.078 on 64 pairs, 47 cardiomegaly, underpowered). Neither system is "visually grounded".
- **Contamination (Exp 2b §9):** RAD-DINO's pre-training images include 752 of the 851 MS-CXR
  holdout subjects. Those subjects are almost all in the held-out pool, while the 96 test
  subjects are RAD-DINO-unseen (0/289 test patients). So G-ENC, K-RAD and K-ENS3 are
  contaminated **on the pool** but clean **on the MS-CXR test part**.
- **G-FUSE** (EVA 32 tokens + C2-comp ConvNeXt 7×7 = 49 tokens) is the strongest pool-clean
  generator (val CheXbert micro-F1-14 0.468 vs G-ENC 0.486). It was never tested and never
  audited in Exp 3. Its ConvNeXt tokens form a native 7×7 spatial grid.
- G1's image enters the LLM only through 32 Q-Former queries (no spatial tokens); spatial maps
  must be traced back through the Q-Former to the 16×16 EVA patch grid.

Consequence: Experiment 4 can say whether the clean systems *localize* findings. It cannot by
itself grant "visually grounded" to any system: G1 and G-ENC already failed Exp 3, and G-FUSE was
not audited there (§11).

## 1. Fixed inputs

| Item | Value |
|---|---|
| Localization resource | MS-CXR v1.1.0 (checksums OK, PROGRESS 2026-10-15): 1,448 boxes, 1,047 frontal images, 8 categories, radiologist-verified phrase–box pairs |
| Holdout | `experiments/experiment1/holdout_ms_cxr_subjects.csv` (851 subjects, SHA-256 `4cfa0f39…`) |
| Weights | read by path + SHA-256 from Exp 2 `ANALYSIS_FREEZE.json` (G1 ×3, G1-cls ×3, C1 ×3, C2 ×3, C4-lab ×3) and Exp 2b `TEST_FREEZE.json` / `step2_results.json` (G-FUSE, C2-comp, G-ENC, K-ENS3). **No Exp 4 training, re-selection or threshold change** (except the optional D10 head) |
| Injected labels | G1: C4-lab seed *s* at its frozen val thresholds, run on the pool image; G-FUSE / G-ENC: C2-lab (C2 seed 20261015, frozen P1 temperature and thresholds) |
| Decoding | Exp 2 settings for G1; Exp 2b settings for G-FUSE / G-ENC (greedy, 160 new tokens) |
| Image path | stored 1024 px JPG → perturbation (if any) → each model's own preprocessing (EVA `blip2_eval_224` squash; C1/C2 letterbox 224; RAD-DINO 518 resize + centre crop). Heatmaps are mapped back to original pixel coordinates through the exact inverse of that transform (`perturbations.map_box`) |
| Report labeller | CheXbert, U-Zero primary (as Exp 2/3), also run per sentence (§4.2) |
| Category map | MS-CXR category = CheXpert label of the same name (all 8 are among the 14) |

### 1.1 Systems and eligibility **[USER D1]**

| ID | What it is | Pool (883) | Test part (164) | Role |
|---|---|---|---|---|
| **G-FUSE** | Exp 2b generator, EVA + C2-comp tokens, seed 20261015, ckpt100 | clean | clean | **primary generator** |
| G1 ×3 | Exp 2 system (seeds 20261015/16/17) | clean | clean | manuscript system; expected near prior (Exp 3) |
| **K-ENS2** ×3 | seed-matched logit mean of C2_s and C1_s | clean | clean | **primary classifier** |
| C2 ×3, C1 ×3 | ConvNeXt-T / DenseNet-121, letterbox 224 | clean | clean | components of K-ENS2; C2 is G-FUSE's label source |
| G1-cls ×3 | G1's classifier head | clean | clean | secondary (Q-Former bottleneck) |
| C4-lab ×3 | G1's label source | clean | clean | needed for G1 prompts; descriptive maps only |
| G-ENC, K-ENS3, K-RAD | RAD-DINO systems | **excluded** (752/851 subjects seen) | clean (subjects unseen) | **secondary, test part only**; never pooled with pool results |
| G3 / L\* | labels-only anchors | — | — | not needed: no image path, relevance and masking effects are 0 by construction |
| G0a, EXT, MAIRA-2, CheXagent | external | excluded (CONTAMINATION §3: Exp-4-contaminated) | excluded | none |

"Clean" means no training, selection or threshold ever used these subjects' images or reports.
C2-comp (inside G-FUSE) was trained on the locked-train complement, which excludes the holdout.
Vicuna_Radiology: low residual risk as in CONTAMINATION §2.1 (text only, 0% 12-gram overlap).

## 2. Data

### 2.1 Aggregate counts (CPU, 2026-11-18)

| Part | Images | Subjects | Boxes | (image, phrase) pairs | (image, category) pairs | Images with ≥ 2 categories |
|---|---:|---:|---:|---:|---:|---:|
| held-out pool | 883 | 755 | 1,217 | 971 | 945 | 59 |
| test part | 164 | 96 | 231 | 189 | 188 | 23 |

(image, category) pairs per category:

| Category | Pool | Test | Pool median box area (% image) |
|---|---:|---:|---:|
| Pneumothorax | 226 | 7 | 3.2 |
| Cardiomegaly | 222 | 111 | 16.4 |
| Pneumonia | 164 | 1 | 6.3 |
| Pleural Effusion | 94 | 2 | 4.4 |
| Consolidation | 92 | 25 | 5.5 |
| Lung Opacity | 73 | 9 | 3.9 |
| Atelectasis | 44 | 17 | 5.5 |
| Edema | 30 | 16 | 7.0 |

Pool box area: median 6.0% of the image (IQR 3.2–11.6%); 1.38 boxes per image (max 5). 72 pool
subjects contribute more than one image. All 883 pool studies have an official CheXpert row;
874 have `target_original` (Exp 3 §2.4).

### 2.2 Splits of the MS-CXR material **[USER D2, D3]**

- **Pool-dev (recommended, D2):** 20% of pool subjects (≈ 151 subjects, ≈ 190 pairs), drawn by
  seeded subject hash (seed 20261015), stratified by the subject's rarest category. Used only for
  the a-priori-listed uses in §2.3. Its outputs are seen.
- **Pool-confirm:** the other ≈ 604 subjects (≈ 755 pairs). Run once after the analysis freeze.
  Carries the primary endpoint and the gate.
- **Test part (D3):** 164 images / 96 patients, official test split. Accessed only through the
  `xraybench` guard (`guard_split_access("test", test_run=True)`), logged in
  `experiments/test_access_log.csv` with `experiment="experiment4"`. Secondary: cardiomegaly
  dominates (111/188), and it is the only clean set for the RAD-DINO systems.
- **Val:** has no MS-CXR subject and no boxes. Used only for pipeline checks with synthetic boxes
  (Exp 3 §5.3 code) and, if D9 = yes, for Chest ImaGenome silver analyses.

### 2.3 What pool-dev may set (exhaustive list)

1. Per model and method, the heatmap→region threshold *t* (fraction of the map maximum, grid
   {0.2, 0.3, …, 0.8}) maximizing dev mean IoU. One scalar per (model, method), shared by all
   categories.
2. The category location prior (§4.4): mean GT box mask per category in normalized coordinates.
3. MDD inputs (SD of paired differences, intra-patient correlation; §9.5).
4. Pipeline and sanity checks (§10).

Nothing else (layers, targets, fills, endpoints, thresholds of the gate) is chosen on dev.

### 2.4 Firewall (extends Exp 3 §13.3–13.4)

- Every inference on pool images is logged per (stage, model, seed) in
  `experiments/exp4_holdout_access_log.csv` (does not exist yet; Exp 3 D2 left the pool
  untouched). Columns as `test_access_log.csv` plus `stage` (dev/confirm) and `subjects_sha256`.
- Pool-confirm and test-part outputs never feed back into any model, threshold, prompt or later
  experiment setting. Later experiments may cite pool-dev only, and only if written before the
  confirm run.
- MS-CXR phrase text and pool reports are processed by local models only. No image, phrase,
  report or per-image value is committed or printed; figures are aggregate. Example panels
  (image + region + sentence, plan figure) are rendered locally under a git-ignored path.

## 3. Localization methods

All maps are computed on the model's input grid, mapped to original pixel coordinates, and
normalized to [0, 1] by their own maximum. Ties at the maximum are broken by the first index.

### 3.1 Classifiers (C1, C2, K-ENS2, G1-cls, C4-lab; G-ENC/K-ENS3 on test part)

- **Primary: Grad-CAM** of the category logit at the last spatial feature map (C1: final dense
  block 7×7; C2: stage-4 7×7; C4-lab: its last spatial stage). K-ENS2: Grad-CAM of the ensemble
  logit, i.e. ReLU(½(S_C2 + S_C1)) with S the pre-ReLU weighted maps of each member (the logit mean
  is linear, so this is exact).
- G1-cls: gradient × activation on the EVA last-layer patch tokens (16×16), traced through the
  Q-Former and pooled head (no spatial map exists after the Q-Former).
- Exploratory: Grad-CAM++ and occlusion sensitivity (sliding 1/8-image patch, mean fill).

### 3.2 Generators (G1, G-FUSE; G-ENC on test part) **[USER D4, D5]**

Target score: mean per-token log-likelihood of a target text under teacher forcing, with the
model's trained prompt and its injected labels (decoupled: labels from the unperturbed image,
held fixed). Two targets:
- **T-phrase (primary, phrase grounding):** the MS-CXR phrase of the pair, as the assistant
  response. Available for every pair, so all models are compared on identical units.
- **T-own (secondary, plan step 2 "for each asserted finding"):** the sentence(s) of the
  model's own greedy report that CheXbert (per sentence) labels positive for the category. Only
  pairs where the model asserts the category; N differs by model, so no paired model contrast.

Relevance method:
- **Primary: gradient × activation (token Grad-CAM)** at the last spatial representation of each
  image path: EVA last-layer patch tokens (16×16) for G1 and G-FUSE's EVA path; the C2-comp
  stage-4 map (7×7) for G-FUSE's CNN path; RAD-DINO patch tokens (37×37) for G-ENC. Relevance per
  location = ReLU(Σ_channels grad·act). G-FUSE map = sum of its two upsampled path maps on the
  original grid (raw scale, not renormalized per path); the share of positive relevance per path
  is reported.
- **Exploratory:** generic attention explainability (Chefer et al. 2021) through Q-Former
  cross-attention and ViT self-attention (G1, G-FUSE EVA path); not a gate input.
- Not used: Integrated Gradients (cost), raw attention maps (not class-specific).

### 3.3 Region outputs and evidence statement (plan step 2) **[USER D10]**

Default (no training): the system's region for an asserted finding is (i) the heatmap (§3.2
T-own), (ii) the box set from thresholding it at the dev *t* (connected components → bounding
boxes, components < 0.5% of image dropped), and (iii) a deterministic structured evidence
statement "*finding*: *side* (right/left/bilateral/midline), *zone* (upper/mid/lower; cardiac)"
from the heatmap mass over a fixed 2×3 lung-zone grid plus a cardiac box. No free-text rationale,
no chain-of-thought. Side and zone are scored against the GT boxes' side and zone (§4.3).

## 4. Metrics

Unit: the (image, category) pair; the GT region of a pair is the union of that category's boxes.
For T-phrase the unit is the (image, phrase) pair, with that phrase's boxes.

### 4.1 Localization (per model, method, target)

| Metric | Definition |
|---|---|
| **Pointing game (PG)** | hit = 1 if the map's argmax lies inside any GT box of the pair (no tolerance; original pixel grid). PG = mean hit |
| **ΔPG** | PG(model) − PG(category prior, §4.4), paired on the same pairs |
| **Recall@IoU τ** | fraction of GT boxes matched by a predicted box (§3.3 ii) with IoU ≥ τ, τ ∈ {0.25, 0.50} (plan) and 0.10 (descriptive); greedy one-to-one matching by IoU |
| **mean IoU (mIoU)** | IoU between the thresholded map mask (dev *t*) and the GT box-union mask, averaged over pairs |
| **CNR** (threshold-free, as BioViL / MS-CXR) | \|μ_in − μ_out\| / √(σ²_in + σ²_out) of map values inside vs outside the GT union |
| **Energy-in-box** | share of total map mass inside the GT union, minus the GT area fraction (0 = uninformative) |
| **Side accuracy** | for pairs whose GT boxes lie wholly in one half of the image (vertical midline): 1 if map mass on that side > other side. Chance and prior = 0.5 |

### 4.2 Report correctness on the same cases (plan step 5)

On pool C0 reports (and test part): CheXbert micro-F1-14 vs the official CheXpert row (U-Zero),
recall of the MS-CXR category (radiologist-verified positive), RadGraph F1 vs `target_original`
(874 studies), GREEN if D8. RadFact needs a ~70B LLM: out of scope.

### 4.3 Causal region masking (plan step 6; reuses Exp 3 code)

For each pair, conditions on the stored image (`xraybench/perturbations.py`, unchanged):
- **OR** GT region (Exp 3 §5.2: box union, 5% padding, mean fill);
- **OI** matched irrelevant region (A-E3-1 chain: intensity-matched search → mirror → two
  patches → exclude; level recorded);
- **OP** the model's own predicted region: top-mass region of its T-phrase map with area equal
  to OR's area (connected, grown from the argmax), mean fill;
- sensitivity: OR/OI with blur fill (Exp 3 σ rule), for G-FUSE, K-ENS2 and G1 seed 20261015.

Effects (Δ = original − masked; positive = evidence removed):
- classifiers: Δp_c (probability), logits as sensitivity;
- generators, primary: Δ T-phrase log-likelihood; secondary: finding loss L = 1 − retention of
  the category in the greedy report (CheXbert), as in Exp 3 §6.6 (only pairs asserted in C0).

Derived:
- **RE** (relevance effect) = Δ(OR) − Δ(OI): does the model use the annotated region?
- **FF** (faithfulness) = Δ(OP) − Δ(OI): does the explanation point at a region the model uses?
- **FF-gap** = Δ(OP) − Δ(OR) (descriptive).
- Modes: decoupled (labels fixed, primary for generators); end-to-end (label source re-run on
  the masked image) secondary **[USER D7]**.

### 4.4 Baselines and controls

- **Category location prior:** pool-dev mean GT mask per category (prior PG, IoU, CNR computed
  on confirm). Answers "beats knowing where cardiomegaly usually is".
- Centre Gaussian (σ = ¼ image side) and uniform map (descriptive).
- **Model-randomization check** (Adebayo et al. 2018): maps after re-initializing the last block
  must change (Spearman ρ with original map < 0.5 on dev); otherwise the method is dropped for
  that model and reported.

### 4.5 Grounded-finding rate (plan completion gate, per pair)

GFR = share of pairs where all three hold: (correct) the C0 report asserts the category;
(localized) T-own map pointing hit; (causal) finding loss under OR = 1 and under OI = 0, or for the
continuous version Δ(OR) > Δ(OI) on T-own. Reported per model and category with CIs; the gate (§11)
uses the system-level criteria, the GFR is the plan's per-finding quantity.

## 5. Primary endpoint and comparison **[USER D6]**

**Primary:** ΔPG of G-FUSE (T-phrase, gradient × activation) vs the category prior on
pool-confirm. H1: ΔPG > 0.

Rationale: phrase grounding on the clean, image-using generator; threshold-free; identical units
for model and prior; the prior removes the cardiomegaly/location advantage.

Key secondary (own Holm family, §9.2): ΔPG of K-ENS2 (seed-averaged); RE and FF of G-FUSE.

## 6. Plan-step map

| Plan step | Where |
|---|---|
| 1 resource, label mapping, exclusions | §1, §2 (category map; exclusions counted in §10) |
| 2 system outputs region + evidence statement | §3.3 (D10) |
| 3 patient-disjoint test cases | §2 (holdout; pool-dev/confirm by subject; RAD-DINO exclusions) |
| 4 PG, Recall@0.25/0.50, mIoU, per finding, CIs | §4.1, §9 |
| 5 correctness on the same cases | §4.2 |
| 6 mask predicted region vs irrelevant control | §4.3 (OP, OI, OR) |
| 7 two clinical readers | not available (FEASIBILITY); MS-CXR radiologist boxes are the reference; limitation (§15) |

## 7. Execution stages

1. **Synthetic val check (CPU/GPU, 50 val images, synthetic boxes):** heatmap mapping round-trip
   (a synthetic blob at a known location must be recovered within 1 grid cell after each
   preprocessing inverse), masking geometry, no metric used.
2. **Pool-dev run:** all eligible pool models on pool-dev; set §2.3 items; sanity checks §10;
   MDD; write `POOL_DEV_FINDINGS.md`.
3. **Analysis freeze:** `DESIGN.md` (verbatim draft + amendments), `ANALYSIS_FREEZE.json` (dev
   *t* per model/method, prior maps hash, manifests, planned access list, MDD), committed before
   any confirm or test-part access.
4. **Pool-confirm run** (once), then **test-part run** (once, if D3).
5. Scoring, figures, gate table, G-ACCESS-4 (§12), report.

## 8. Required figures and tables

All aggregate; no image or text from MIMIC/MS-CXR in the repo.
1. **Plan table:** Model / finding × PG / Recall@0.25 / Recall@0.50 / mIoU / GREEN (or RadGraph),
   with 95% CIs; prior row.
2. **Per-finding localization plot:** PG and Recall@0.25 per category, models side by side,
   prior marked; pool-confirm and test part as separate panels.
3. **Masking plot:** Δ under OR / OI / OP per model (RE, FF), seed dots for 3-seed models.
4. **Grounded-finding funnel:** pairs → correct → localized → causal, per model.
5. **Gate table** (§11).
6. Supplementary: CNR, energy-in-box, side accuracy, zone accuracy of evidence statements,
   threshold sensitivity (*t* grid on confirm, descriptive), blur and end-to-end masking,
   attention-rollout maps, randomization check, exclusions.
7. Paired example panels (plan figure): local only, git-ignored.

## 9. Statistics

### 9.1 General
- Patient-cluster bootstrap, B = 2000, seed 20261015, 95% percentile CIs (protocol §6). Pool-confirm
  resamples its ≈ 604 subjects; test part its 96 patients. The two are never pooled.
- Paired contrasts only (same pairs, same bootstrap draws). Seed-averaged estimates for 3-seed
  models with between-seed SD; credit rule as Exp 2/3: CI excludes 0 in the stated direction
  **and** all seed estimates share its sign. G-FUSE is one seed (D-2b-2): claims cover this
  trained model.
- Recall@IoU resamples at patient level with boxes nested.

### 9.2 Holm families (α = 0.05 within each)

| Family | Contrasts (pool-confirm) |
|---|---|
| **Primary** | ΔPG G-FUSE (single test, no Holm) |
| **L: localization vs prior** | ΔPG of K-ENS2, C2, C1, G1, G1-cls; ΔRecall@0.25 (G-FUSE, K-ENS2) vs prior |
| **M: causal masking** | RE and FF of G-FUSE (T-phrase), K-ENS2, G1 |
| **C: model contrasts** | PG G-FUSE − G1; PG G-FUSE − C2 (does the generator localize beyond its label source?); PG K-ENS2 − G1-cls |
| **T: test part (secondary)** | ΔPG and RE of G-FUSE, K-ENS2, G-ENC, K-ENS3 (separate family; small, cardiomegaly-heavy) |

### 9.3 Descriptive (CIs, no tests)
Per-category results; Recall@0.50, Recall@0.10, mIoU, CNR, energy-in-box; T-own results; GFR;
side/zone accuracy; end-to-end and blur masking; exploratory methods.

### 9.4 Exclusions
Pairs whose GT region falls outside a model's input crop (RAD-DINO centre crop) are excluded for
that model only and counted. OI exclusions follow A-E3-1 and are counted per level.

### 9.5 MDD (before confirm) **[USER D2, D9]**
Val has no MS-CXR boxes, so val cannot serve as the MDD proxy. Default: pool-dev SD of paired
differences and intra-patient correlation, scaled to pool-confirm, 80% power, α = 0.05, written to
`results/experiment4/mdd.json` and committed in the freeze. Alternative: Chest ImaGenome silver
anatomy-linked regions on val (D9). A priori (paired binary, ≈ 40% discordant, design effect 1.1):
ΔPG MDD ≈ 0.067 on pool-confirm (≈ 755 pairs), ≈ 0.15 on the test part (≈ 189 pairs, DE 1.3); per
category ≈ 0.14 for the three largest pool categories (≈ 175 confirm pairs each). Non-significant
results below the MDD are "not detectable".

## 10. Sanity checks (pipeline gates, not endpoints)

| Check | Expected | Action if not |
|---|---|---|
| Synthetic blob round-trip (§7.1) | peak recovered within 1 grid cell for every preprocessing | stop; fix mapping |
| Model randomization (§4.4) | ρ < 0.5 | drop method for that model, report |
| G3 / L\* image gradient | exactly 0 | stop: image path leak |
| Classifier outputs on unmasked pool images | bit-identical across two runs | stop |
| Teacher-forced log-lik repeat (20 pairs) | |Δ| < 1e-3 | report noise floor; use it as minimal effect |
| Box geometry vs ledger (`check_box_geometry`) | all pass | exclude and count |
| VRAM | ≤ 14,848 MiB (generator backward at batch 1, gradient checkpointing) | stop by rule |

## 11. Completion gate: "localizes findings" (and the plan's "grounded") **[USER D6 thresholds]**

Per system (G-FUSE; K-ENS2; G1), on pool-confirm, all must hold (seed rule for 3-seed models):

| # | Criterion | Proposed threshold |
|---|---|---|
| L-a | Localized: ΔPG > 0, CI excludes 0, and point estimate ≥ 0.05 | 0.05 |
| L-b | Localized (overlap): Recall@0.25 above the prior's, CI excludes 0 | — |
| L-c | Uses the annotated region: RE > 0, CI excludes 0 (generator: T-phrase decoupled; classifier: Δp) | — |
| L-d | Explanation faithful: FF > 0, CI excludes 0 | — |
| L-e | Clinically correct on the same cases: MS-CXR category recall of C0 reports and GFR (§4.5) reported with CIs; no threshold | descriptive |

- Per-category wording ("localizes cardiomegaly and pneumothorax") only for categories with ≥ 50
  confirm pairs and L-a/L-c passing in that category (descriptive CIs, no Holm credit).
- **Pass:** "localizes [findings] (pointing above an anatomical prior, causally used)". The
  plan's "grounded" additionally requires the Exp 3 gate for the same system. G1 and G-ENC failed
  Exp 3, so "grounded reasoning" is removed for them regardless. G-FUSE can reach "grounded" only
  through a new pre-registered Exp 3-style audit (out of scope here; noted as follow-up).
- **Fail:** no localization claim; report numbers as measured.
- Test-part results (incl. G-ENC) can only support descriptive statements.

## 12. Access plan

### 12.1 Pool (per stage; dev and confirm each, logged in `exp4_holdout_access_log.csv`)

| # | Access (one invocation covers all conditions of that model on that stage) | Count |
|---|---|---:|
| 1 | perturbed-image feature caches (EVA, C2-comp) for OR/OI/OP | 1 |
| 2 | C4-lab ×3 (labels for G1 prompts; masked images for end-to-end) | 3 |
| 3 | C2 ×3, C1 ×3 (Grad-CAM, masking; K-ENS2 derived, no extra access) | 6 |
| 4 | G1-cls ×3 | 3 |
| 5 | G1 ×3, G-FUSE ×1 (generation, teacher-forced relevance, masking) | 4 |
| 6 | scoring/evaluate (CheXbert, RadGraph, GREEN if D8, metrics) | 1 |
| | **Per stage** | **18** |

Dev 18 + confirm 18 = 36 planned pool accesses. OP masks need the model's own map, so access 5/3/4
compute maps first and masks second inside the same invocation.

### 12.2 Test part (if D3; `test_access_log.csv`, guard)

Same as 12.1 restricted to the 164 images (18), plus G-ENC (1), K-ENS3 members' RAD-DINO cache and
K-RAD (2): **21**. Exp 2/2b C0 test reports of G1 and G-ENC are re-read, not regenerated (not new
inference accesses); G-FUSE has no test C0 and generates it inside access 5.

### 12.3 G-ACCESS-4
`count_test_accesses(experiment="experiment4")` and the pool ledger count must equal the frozen
lists before reporting. No automatic retry; a failure stops the queue; re-runs only for a
documented bug, logged as `D-E4-n` (protocol §3).

## 13. Compute plan (one RTX 3080 Ti Laptop 16 GB; one GPU job at a time)

Rates: generation 0.71 s/study (G1, P8), ≈ 0.9 s assumed for G-FUSE (81 tokens); teacher-forced
forward ≈ 0.25 s, forward+backward ≈ 1.5 s per pair (7B 4-bit, batch 1, checkpointing; **unmeasured
planning value**); classifiers ≈ 100 img/s with backward; feature caches ≈ 40 img/s. Pairs:
1,133 (pool 945 + test 188).

| Block | Content | GPU-h central |
|---|---|---:|
| A relevance maps | T-phrase 1,160 + T-own ≈ 700 pairs × (G1 ×3, G-FUSE) × 1.5 s; G-ENC test part ≈ 350 | 3.2 |
| B masking, teacher-forced | OR/OI/OP × 1,133 × 4 generators × 0.25 s + blur (2 generators) | 1.3 |
| C generation | C0 pool 883 (+ G-FUSE test 164) + OR/OI/OP for asserted pairs; G1 ×3, G-FUSE | 3.7 |
| D classifiers | Grad-CAM + masking: C1/C2/G1-cls/C4-lab ×3, K-RAD/K-ENS3 test part | 0.4 |
| E caches | EVA + C2-comp for ≈ 4,500 perturbed images; RAD-DINO test part | 0.4 |
| F scoring | CheXbert (reports + sentences ≈ 20 k texts), RadGraph (C0) | 0.4 |
| G checks | synthetic val, randomization, repeats | 0.5 |
| **Total** | | **≈ 9.9 central; ≈ 13 planning (× 1.3)** |
| Optional | GREEN on pool C0 for G-FUSE + G1 s20261015 (≈ 1,770 pairs × 11 s) | +5.4 |
| Optional | Chest ImaGenome val proxy (D9) | +3 |
| Optional | trained localization head (D10 b) | +8–10 |

Proposed ceiling **20 GPU-h [USER D11]** (planning 13 + GREEN 5.4). Reductions if a stage projects
over: R1 drop blur masking (−0.4); R2 T-own for G1 seed 20261015 only (−0.7); R3 GREEN on G-FUSE
only (−2.7). Peak VRAM risk: generator backward; measured on the synthetic val check before dev.

## 14. Code to build (CPU first; reuse before new)

- `xraybench/exp4_design.py`: MS-CXR manifest (pool-dev/confirm/test part by subject; phrase IDs
  hashed, text local), OR/OI/OP region specs reusing `perturbations.py` (`map_box`,
  `relevant_rects`, `match_irrelevant_chain`, `occlude`).
- `xraybench/exp4_saliency.py`: Grad-CAM, token grad × act (EVA, C2-comp, RAD-DINO),
  preprocessing inverses, thresholding → boxes, zone statement.
- `xraybench/exp4_metrics.py`: PG, Recall@IoU, mIoU, CNR, energy, side, RE/FF, GFR; reuse
  `stats.py` bootstrap and Holm.
- `scripts/run_experiment4.py` (plan/freeze/run --stage dev|confirm|test/analyze/g-access;
  no-retry executor; ledger writes) and `scripts/exp4_worker.py`; `tests/test_exp4_*.py` on
  synthetic images only.

## 15. Out of scope and limitations

- **No clinical readers** (plan step 7): the MS-CXR radiologist boxes are the reference;
  evidence statements are scored automatically against box side/zone. Limitation.
- **Post-hoc attribution, not trained localization** (unless D10 b): maps explain the frozen
  models; they are not a localization module trained for the task.
- **One seed** for G-FUSE (and G-ENC); 3 seeds for G1 and the CNNs.
- **Decoupled generator** relevance ignores the label path (labels come from a separate
  classifier); end-to-end masking is secondary.
- **MS-CXR coverage:** 8 categories, frontal only, one site; pool dominated by pneumothorax,
  cardiomegaly, pneumonia. No external boxes (VinDr-CXR deferred to Exp 7).
- **RadFact** not run (needs ~70B LLM). GREEN optional (D8).
- RAD-DINO systems only on 164 test images (96 patients): descriptive.
- Masking fills are out of distribution; controlled by matched OI and blur sensitivity.

## 16. Decisions needed from the user

| ID | Decision | Recommended default |
|---|---|---|
| **D1** | Eligible systems: G-FUSE (primary generator), G1 ×3, K-ENS2 ×3 (primary classifier), C1/C2/G1-cls/C4-lab secondary; G-ENC/K-ENS3/K-RAD excluded from the pool, test part only | **as listed**; RAD-DINO systems secondary on the test part, never pooled |
| **D2** | Pool split: (a) 20% subject-level pool-dev + 80% confirm; (b) no dev, everything fixed a priori (*t* = 0.5, prior from MS-CXR test part, MDD a priori); (c) tune on Chest ImaGenome val only | **(a)** |
| **D3** | Use the 164-image MS-CXR test part (21 logged test accesses; only clean set for G-ENC) | **yes**, secondary family T |
| **D4** | Generator target: T-phrase (MS-CXR phrase, teacher-forced) primary; T-own (own asserted sentence) secondary | **as listed** |
| **D5** | Attribution: gradient × activation / Grad-CAM primary for all models; Chefer attention explainability exploratory; no IG | **as listed** |
| **D6** | Primary endpoint ΔPG G-FUSE vs category prior; gate L-a..L-d with ΔPG ≥ 0.05 | **as listed** |
| **D7** | Masking mode for generators: decoupled primary, end-to-end secondary; mean fill primary, blur sensitivity | **as listed** (consistent with Exp 3) |
| **D8** | GREEN on pool C0 reports (G-FUSE + G1 s20261015, +5.4 GPU-h) or CheXbert/RadGraph only | **GREEN on**, drop first if over ceiling (R3) |
| **D9** | Download Chest ImaGenome (silver val proxy for MDD/thresholds; secondary val analysis). Not present locally. VinDr-CXR also absent | **defer** both (D2 = a makes it unnecessary; VinDr to Exp 7) |
| **D10** | Plan step 2 region output: (a) post-hoc heatmap + boxes + deterministic side/zone statement, no training; (b) train a box/heatmap head on Chest ImaGenome silver boxes (locked train) | **(a)**; (b) as a later, separately pre-registered follow-up |
| **D11** | GPU ceiling | **20 GPU-h** |
| **D12** | Follow-up Exp 3-style audit of G-FUSE so "grounded" can be evaluated for a clean system | **decide after Exp 4 confirm**; not budgeted here |

## 17. Order of execution

1. **Now (CPU, no GPU, no MS-CXR image opened):** user decisions D1–D12; code (§14) with unit
   tests on synthetic images; MS-CXR manifest with subject-level dev/confirm assignment (hash
   committed); empty `exp4_holdout_access_log.csv` with header.
2. **GPU, val only:** synthetic-box check (§7.1), VRAM and rate measurement for generator
   backward; revise §13 if rates differ by > 30% (amendment, no outputs on MS-CXR yet).
3. **Pool-dev** (18 logged accesses) → §2.3 settings, sanity checks, MDD →
   `POOL_DEV_FINDINGS.md`.
4. **Analysis freeze** (`DESIGN.md`, `ANALYSIS_FREEZE.json`, `mdd.json`), committed.
5. **Pool-confirm** (18) → **test part** (21, if D3) → G-ACCESS-4.
6. Scoring, figures, gate table, `EXPERIMENT4_REPORT.md`; update PROGRESS and the claim table.

## Decisions recorded (2026-11-18)

User: "accept all defaults". D1-D12 take the recommended defaults in the decisions table above.
This draft becomes binding when promoted unchanged (plus this record) to `DESIGN.md`.
