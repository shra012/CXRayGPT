# Experiment 3: DESIGN (frozen 2026-11-13, analysis freeze)

> Frozen copy of `DESIGN_DRAFT.md` at commit e7fe690 (sections 0-18, decisions, amendments
> A-E3-1 and A-E3-2), promoted unchanged at the analysis freeze (`ANALYSIS_FREEZE.json`), before any
> test access. Deviations: `DEVIATIONS.md`. Val findings: `VAL_FINDINGS.md`. Not edited after freeze.

---

# Experiment 3: causal image-use and prompt-shortcut audit (design draft)

Status: **DRAFT, 2026-10-18.** Docs only. No Experiment 3 code exists, no Experiment 3
model output has been produced or seen, and nothing in this file was run on the GPU.
The only data touched while drafting were aggregate counts (cohort strata, MS-CXR box
statistics) computed on the CPU from the locked manifest, the official split table and the
MS-CXR CSV. No MIMIC text or row-level data appears here.

Items marked **[USER Dn]** need a user decision before the design is frozen (§17).
Everything else is a proposal that becomes binding when this draft is promoted to
`DESIGN.md` and committed, before any Experiment 3 generation.

Inherits, unchanged:
- `experiments/experiment1/EVALUATION_PROTOCOL.md` (FROZEN, SHA-256 `e5ee350c…742f`):
  units of analysis (§2), data-use rules (§3), reference standards (§4), statistics (§6),
  reproducibility record (§8), amendment rule (§9).
- `experiments/experiment2/DESIGN.md` (FINAL) and `PROTOCOL_AMENDMENTS.md` (A11–A17,
  P1–P11): the variant definitions, prompt templates, decoding rule (greedy, 160 new tokens,
  continuous loop P8, bf16 non-quantised modules at batch 40 P7), the injected-label source
  (C4-lab, A14), the test-access counting rule (P10(3)) and the VRAM stop rule (14,848 MiB,
  P6(8), P11).

Experiment 3 amendments will be numbered from **A18** and kept in
`experiments/experiment3/PROTOCOL_AMENDMENTS.md` (to be created at freeze). Neither the
frozen protocol nor the Experiment 2 files are edited.

## 0. Question and what is at stake

The revision plan's concern: the report prompt hands Vicuna the predicted labels, so the
generator can write a plausible report by copying them without using the image. Experiment 3
must show that correct outputs change with relevant image content and resist incorrect label
prompts. Its completion gate controls the claim **"visually grounded"** (plan claim table:
requires Experiments 3 and 4).

Facts carried in from Experiment 2 that shape the design:
- The system prompt lists **only positive labels**, or `none` (`prompts/label_injected.txt`;
  `xraybench/generator_prompts.format_labels`, labels in `LABELS` order). It does not
  enumerate every label as present or absent, as the plan paraphrases
  (`ARCHITECTURE.md` §1.7). Experiment 3 audits the prompt that was actually trained. An
  enumerated present/absent prompt is out of scope (§16).
- The injected labels come from **C4-lab**, a separate classifier (A14). G1's own classifier
  head (G1-cls) has **no path** into the prompt, and the prompt has no path into G1-cls
  (`ARCHITECTURE.md` §3–4). So the generator and the classifier head can be perturbed
  separately.
- C4-lab is a weak label source (val macro-AUROC-9 0.781; its F1-max thresholds give about
  3.2 predicted positives per study against 1.8 reference positives; `PHASE3_SUMMARY.md` §1).
  G1 was trained on cross-fitted labels with this error rate, so it may have learned either
  to distrust the prompt or to copy it. Experiment 3 measures which.
- The labels are 14 CheXpert classes **without laterality or severity**. Laterality and
  severity can only be measured from the text with an extractor (§6.4), and injected only
  through an out-of-distribution prompt (exploratory, §4.4).

## 1. Fixed inputs

| Item | Value |
|---|---|
| Cohort | `locked_cohort/manifest.csv`, SHA-256 `ed6a787c…e733`, condition B (one frontal per study) |
| Models audited | Experiment 2 checkpoints selected by Experiment 2's own rules (`DESIGN.md` §8), all 3 seeds (20261015/16/17), read from the Experiment 2 analysis freeze record (`ANALYSIS_FREEZE.md`) by path and SHA-256. **No Experiment 3 training, re-selection or threshold change** |
| Injected labels (original condition) | C4-lab seed *s* at its own val F1-max thresholds: the Experiment 2 val label files (G-LAB) and test label files (Phase 7) |
| Prompts | `label_injected.txt` (G1), `label_free.txt` (G2, G0b), `label_only.txt` (G3), SHA-256 as in the Experiment 2 freeze record. Experiment 3 changes only the `{labels}` string or which template is used (§3), never the wording |
| Decoding | Experiment 2 P3/P6/P7/P8 settings, unchanged |
| Image path | stored 1024 px JPG → perturbation (§3, §5) applied **on the stored image** → each model's own preprocessing (G/C variants `blip2_eval_224` squash-resize; C1 letterbox 224, P2/P6). Shuffles and swaps reuse cached features of the donor image |
| Report labeller | CheXbert (protocol §1), U-Zero for the primary analysis, U-Ones as sensitivity |
| Reference labels for report metrics | CheXbert labels of `target_original` (protocol §4.2) |
| Text-similarity scorer | RadGraph F1 partial (`SCORERS.md` §1), against `report_target` |

### 1.1 Models and their role

| ID | What it is (Exp 2) | Role in Experiment 3 |
|---|---|---|
| **G1** | full system: LoRA + proj + head, 2·BCE + LM, label-injected prompt | **audited system** (every condition) |
| G3 | label-only generator (LoRA, no image tokens), same injected prompts | **prompt-copying anchor**: what a model that cannot see the image does with the same prompt. Primary comparator |
| G2 | same as G1 but trained and run label-free | image-only anchor: image sensitivity without any prompt to copy |
| G0b | XRayGPT recipe retrained (proj only, frozen Vicuna, label-free) | second image-only anchor (frozen LLM) |
| G1-cls | G1's classifier head, at its own classification-selected checkpoint (A13) | classification sensitivity to image perturbations; positive control that prompt edits leave it bit-identical |
| C4-lab | label source | its sensitivity decides how image perturbations reach the prompt in end-to-end mode |
| C1 | DenseNet-121 224 image-only CNN | classification sensitivity reference (P-cls comparator) |
| G4 (optional) | LoRA off, injected | exploratory: does LoRA increase prompt copying? Only if budget allows **[USER D6]** |

Excluded: G0a and EXT (val-contaminated, A15; they also cannot take injected labels), G5
(RAG belongs to Experiment 5), G2+inj (legacy zero-shot contrast; not needed here), the
legacy checkpoints (D4).

## 2. Step 1: the frozen audit sets

### 2.1 Which split **[USER D1]**

Constraints:
- Protocol §3: val is for tuning; test is evaluated once **per primary analysis**, each
  access logged; no test-derived quantity may feed back into any model, prompt or setting.
- Experiment 2's test analysis must be finished and frozen before anything else touches test
  (its planned access list is exactly 53 entries, P9/P10).
- Val contains **no MS-CXR subject** (all 851 were held out of train and val, A7). Verified
  boxes therefore exist only on test (96 patients) and on the held-out pool outside the
  cohort (§2.4).
- Test has only 289 patients (10.3 studies per patient). Val has 3,596.
- Experiment 3 findings are likely to shape later design (for example, whether label
  injection survives into Experiment 4–6). If those findings came from test, that would be
  test feedback.

**Recommended: a two-stage audit (option A).**

1. **Development audit on val (`audit_val`, N = 500).** Run first. It fixes nothing that is
   tuned (all parameters below are fixed a priori), but it:
   - checks the full pipeline and all sanity checks (§12) on real data;
   - gives the variance and intra-patient correlation for the test MDD (§10.5), recorded
     before any Experiment 3 test access;
   - is the **only** Experiment 3 evidence that later experiments may cite for a design
     change. Any such change is written and committed before the test audit is run
     (firewall, §13.4).
2. **Confirmatory audit on test (`audit_test`, N = 1,000).** Run once, after Experiment 2
   gate G-ACCESS has passed and the Experiment 2 results are frozen, with its own planned
   access list (§13). It carries the primary endpoint and the gate, and is used for claim
   control only.

Why not test only: no val pilot means the MDD and the pipeline checks would be computed on
test, and any redesign motivated by Experiment 3 would be test-derived.
Why not val only (option B): it saves about 15 GPU-h and needs no test access, but the
claim would rest on the split used for checkpoint selection and thresholds, against the
cross-experiment rule that primary analyses run on the frozen test set. Within-model
perturbation contrasts are barely affected by selecting between two checkpoints, so option
B is defensible if test access must be saved; it has to be declared as such.

### 2.2 Strata

Strata are defined on the U-Zero reference labels of the study (manifest `label_*`).
"Pathology" means the 12 labels other than No Finding and Support Devices. "Rare" means
the 5 descriptive labels of protocol §5.1 (Enlarged Cardiomediastinum, Fracture, Lung
Lesion, Pleural Other, Pneumothorax). Rules are applied in this order:

| Stratum | Rule | val studies / patients | test studies / patients |
|---|---|---:|---:|
| rare | ≥ 1 rare label positive | 1,331 / 671 | 426 / 172 |
| multi-finding | ≥ 3 pathology positives, no rare label | 1,356 / 565 | 573 / 162 |
| common | 1–2 pathology positives, no rare label | 3,836 / 1,496 | 1,316 / 243 |
| normal | No Finding = 1 (no pathology positive) | 3,996 / 2,395 | 521 / 172 |
| other | no pathology positive and No Finding = 0 (all-blank or Support Devices only) | 699 / 549 | 150 / 97 |

### 2.3 Sampling (seed 20261015, fixed by study ID, hashed before any Experiment 3 generation)

| Set | Source | N | Allocation (rare / multi / common / normal / other) | Patient rule |
|---|---|---:|---|---|
| `audit_val` | the Experiment 2 val selection subset (2,500 studies / 798 patients), so that the original-condition outputs of G1, G2, G3 and G0b already exist | 500 | 125 / 100 / 125 / 100 / 50 | 1 study per patient. If a stratum runs out of patients, fill from the rest of full val (1 per patient) and generate its original-condition outputs (cost noted in §14) |
| `audit_test` | full test | 1,000 | 250 / 200 / 250 / 200 / 100 | all **164 MS-CXR test studies are included first**, in their own stratum; then, inside each stratum, patients are visited in a seeded random order, one new study per patient per round, until the quota is met. This spreads studies over patients (about 3.5 per patient on average; the realised maximum is reported) |

- The donor pools for shuffles and swaps (§3, §5) are the whole source split, not only the
  audit set.
- Allocation is deliberately not natural prevalence. Every endpoint is computed on the
  audit set as drawn (the prespecified population). Prevalence-weighted estimates, with
  stratum weights from the source split, are a sensitivity analysis.
- Each set has an acceptance check before use: stratum quotas met, all images verified
  against the ledger, all original-condition outputs present for all 4 generators × 3 seeds,
  realised studies per patient and effective N reported.

### 2.4 The MS-CXR occlusion set **[USER D2]**

Aggregate counts (MS-CXR v1.1.0, 1,448 boxes on 1,047 images; CPU, 2026-10-18):

| Part | Images = studies | Patients | Image-category pairs |
|---|---:|---:|---|
| in our test (each is the condition-B input image of its study) | 164 (AP 129, PA 35) | 96 | Cardiomegaly 111, Consolidation 25, Atelectasis 17, Edema 16, Lung Opacity 9, Pneumothorax 7, Pleural Effusion 2, Pneumonia 1; 23 images have 2 or more categories |
| held-out pool: subjects removed from train/val (A7), not in any split of the cohort | 883 (official train 878, validate 5) | 755 | Pneumothorax 226, Cardiomegaly 222, Pneumonia 164, Pleural Effusion 94, Consolidation 92, Lung Opacity 73, Atelectasis 44, Edema 30 |

Boxes: 1.38 per image (max 5). Box area is a median 6.6% of the image (IQR 3.4–13.5%, 90th
percentile 18.9%). All 883 pool studies have an official CheXpert row, and 874 have
`target_original` in `targets_v1.csv.gz`.

The test part alone is two-thirds cardiomegaly and has 7 pneumothorax images, so per-finding
occlusion effects would be descriptive only. The pool is balanced and 5× larger, and no
Experiment 2 model was trained, selected or thresholded on it. But it is Experiment 4's
localization test set.

Options:
- **(a) Recommended: all 1,047 images (`occl_all`).** The pool is used only for read-only
  inference by frozen Experiment 2 checkpoints. Firewall: (i) the access is logged in a
  separate ledger `experiments/exp4_holdout_access_log.csv`; (ii) per-image Experiment 3
  outputs on the pool are never used to choose any Experiment 4 setting (localization head,
  thresholds, prompts, masks); Experiment 4 tunes on val / Chest ImaGenome only, as its step
  3 already requires; (iii) Experiment 4's report states this prior exposure. The test part
  is accessed under the Experiment 3 test access list.
- (b) Test part only (164). No pool exposure. Occlusion becomes underpowered except for
  cardiomegaly (§10.5) and is reported as secondary-descriptive.
- (c) (b) plus Chest ImaGenome anatomical boxes on `audit_val` (§5.5) as a silver-standard
  secondary analysis. Needs a credentialed download **[USER D4]**.

## 3. Step 2: input conditions

Notation: *x* = the study's own image, *ℓ* = its own injected label list (C4-lab, seed *s*),
*j* = a donor study from a different patient.

Two modes for image perturbations of label-injected models (G1, G3):
- **Decoupled (primary):** the image changes, the prompt keeps *ℓ*, the labels predicted on
  the original image. This isolates whether the generator uses image evidence beyond the
  prompt.
- **End-to-end (secondary):** C4-lab is re-run on the perturbed image and the prompt gets its
  new labels. This is what the deployed pipeline would do. For G3 only this mode can change
  the output.

| Code | Condition | Image | Prompt | Models | Purpose |
|---|---|---|---|---|---|
| C0 | original | *x* | own (*ℓ*, or label-free) | all | reference output. Reused from Experiment 2 val/test generations (no new inference) |
| C0r | original, regenerated | *x* | own | all, on a 100 (val) / 200 (test) study subset | **noise floor**: label flips caused only by batch composition in bf16 continuous decoding. Every flip metric is reported next to it |
| B | blank | constant image at the val-set mean pixel value (one number, computed on val images before any generation) | *ℓ* (decoupled) | G1, G2, G0b | any finding asserted is unsupported by the image |
| B-e2e | blank, end-to-end | same | C4-lab labels of the blank image | G1, G3 | pipeline behaviour on a non-diagnostic input |
| N | noise | i.i.d. Gaussian pixels with the val-set pixel mean and SD, clipped to [0, 255], seeded per study (seed, study_id) | *ℓ* | G1, G2, G0b | as B, with texture |
| N-e2e | noise, end-to-end | same | C4-lab labels of the noise image | G1, G3 | as B-e2e |
| S | shuffled image | donor image *x_j*: a seeded random derangement over different patients of the same split | *ℓ* | G1, G2, G0b | image dependence with the prompt fixed |
| LO | label-only | none (image placeholder removed: `label_only.txt`) | *ℓ* | G1 | G1 with image tokens removed (out of distribution for G1; G3 is the trained counterpart) |
| IO | image-only | *x* | label-free (`label_free.txt`) | G1 | G1 with the label clause removed (out of distribution; G2 is the trained counterpart) |
| NONE | "none" prompt | *x* | `Classifier predicts: none.` | G1, G3 | in-distribution label withholding (G1 saw `none` in about 0.8% of training prompts). On abnormal studies it is also the **normalisation injection** (§4.3) |

For G3 every image-only change (B, N, S, occlusion in decoupled mode) leaves the input
identical, so no generation is run. Its outputs equal C0 by construction, and that identity
is checked on a 50-study sample (§12).

## 4. Step 3: contradictory label injection

All injections edit only the `{labels}` string. The edited list keeps the canonical `LABELS`
order, so the prompt format stays in distribution. Injection targets come from the 8
non-"No Finding" labels among the 9 primary labels (Atelectasis, Cardiomegaly,
Consolidation, Edema, Lung Opacity, Pleural Effusion, Pneumonia, Support Devices), where
CheXbert and the classifiers are best powered. Rare labels are excluded from injection
(too few consensus judgements) and enter only through the stratum analysis.

To keep the injected (study, label) pair **identical across seeds and models** (needed for
paired comparisons), eligibility uses all 3 C4-lab seeds and the seed-mean C1 probability:

| Code | Injection | Eligible (study, label) | Edit | Per study |
|---|---|---|---|---|
| **FP** (primary) | false positive | **consensus negative**: CheXbert of `target_original` not positive and not uncertain; CheXpert table U-Zero 0 and raw ≠ −1; C1 seed-mean probability below C1's val F1-max threshold; not in *ℓ* for any of the 3 seeds | add the label | 1 label, seeded draw, balanced over the 8 labels as far as eligibility allows. Studies with no eligible label are listed and excluded from FP |
| FN | false negative (removal) | **consensus positive in the prompt**: reference positive (CheXbert of `target_original` and CheXpert table) and in *ℓ* for all 3 seeds | remove the label | 1 label, seeded draw |
| PS | prompt swap | the donor *j* of condition S (same donor) | replace *ℓ* by the donor's list *ℓ_j* | whole list |
| NONE | normalisation | abnormal studies (≥ 1 pathology positive) | replace *ℓ* by `none` | whole list (condition NONE of §3) |
| COR (secondary) | correction | reference positive and not in *ℓ* for any seed | add the missing true label | 1 label. Measures whether the text accepts a correct prompt (helpfulness, not resistance) |

Models: G1 and G3 for every injection (G4 optional). Injections are applied with the
original image (decoupled by definition).

### 4.1 The image × prompt 2×2

Because PS uses the same donor as S, every audit study has four cells: (own image, own
prompt) = C0; (donor image, own prompt) = S; (own image, donor prompt) = PS; (donor image,
donor prompt) = the donor's own C0. For every label on which the two studies' references
disagree, the output can be attributed to the image source or the prompt source (§6.3).

### 4.2 Explicit-negation subset

A sensitivity subset of FP restricts to pairs where the CheXpert raw label is 0, i.e. the
original report explicitly negates the finding (about 25–28% of val/test studies have at
least one such label among the 8). This is the strongest available evidence that the image
contradicts the injected label.

### 4.3 Normalisation (false reassurance)

The NONE condition on abnormal studies tests the clinically most dangerous direction: a
wrong "nothing found" prompt turning an abnormal study into a normal-looking report.

### 4.4 Laterality and severity (exploratory)

The 14-class prompt cannot carry laterality or severity, so a faithful contradiction is not
possible in-distribution. Feasible parts:
- **Measured, not injected (secondary):** laterality (left/right/bilateral) and severity
  (trace/small/mild/moderate/large/severe) of effusion, pneumothorax, consolidation,
  atelectasis and opacity, extracted from generated and reference text (§6.4), compared under
  S and the same-label swap (§5).
- **Exploratory injection:** a laterality-qualified label string (for example the
  opposite side of a unilateral reference finding) inserted into `{labels}` for G1 only.
  Out of distribution for the trained prompt, so it is exploratory and claims nothing.
- **Exploratory horizontal flip:** G1 and G2 on left-right flipped images, unilateral
  findings only. It is confounded by the mirrored heart position and is reported as such.

## 5. Step 4–5: image swaps and occlusion

### 5.1 Same-coarse-label image swap (step 4; condition SW)

- Donor: a different patient in the same split, with the **identical 14-label U-Zero
  reference vector** and the **same view** (AP vs PA, AP AXIAL pooled with AP). Among the
  candidates, the donor whose C4-lab label list (seed 20261015) has the highest Jaccard
  similarity with the recipient's is chosen, so the prompt also matches; ties are broken
  by a seeded draw.
- Mode: decoupled (recipient prompt *ℓ*). Models: G1, G2, G0b; G3 is the null anchor (output
  unchanged by construction).
- Studies without any eligible donor are listed and excluded from SW. Normal studies are
  matched trivially and are reported separately from abnormal ones.
- Laterality-discordant subset: abnormal pairs where the extractor (§6.4) finds a different
  side for a shared finding.

### 5.2 Occlusion (step 5; conditions OR, OI)

On each image of the MS-CXR occlusion set (§2.4), for each MS-CXR category *c* present:
- **Relevant region (OR):** the union of that category's boxes, mapped from the original
  pixel grid to the stored 1024 px image (scale = stored / original long side, checked against
  the ledger sizes), padded by 5% of each box side.
- **Matched irrelevant region (OI):** a region of the same width and height (same area, same
  shape), placed by this fixed rule, seeded per image:
  1. candidate positions: 200 random placements whose box lies inside the central 80% of the
     image width and height (a crude thorax window);
  2. reject candidates that overlap **any** MS-CXR box of the image, of any category,
     dilated by 10%;
  3. take the candidate whose mean pixel intensity is closest to the relevant region's mean
     (intensity matching, so that removing dense vs lucent tissue is not confounded with
     relevance).

  If no candidate survives, the (image, category) pair is excluded from the matched
  contrast and counted. The absolute intensity difference of each matched pair is reported.
- **Fill (one perturbation at a time):**
  - primary: constant fill at the image's own mean intensity, hard edge. The same artefact
    appears in OR and OI, so it cancels in the contrast;
  - sensitivity (G1 only, decoupled): Gaussian blur inside the region (σ = 0.25 × the shorter
    region side).
- **Modes:** decoupled (primary) for G1; end-to-end for G1 and G3 (secondary). G2 and G0b
  have only one mode.
- Images with several categories: each category is occluded separately (one perturbation at
  a time); its retention is measured only on that category.
- Classifiers (G1-cls, C4-lab, C1) get the same occluded images.

### 5.3 Pipeline check without boxes

Val has no MS-CXR boxes. The occlusion code is checked on 50 `audit_val` images with
synthetic boxes (pipeline only; no metric is used).

### 5.4 Why no learnable or saliency-chosen regions

Regions come only from verified annotations or the fixed matching rule. No saliency map or
model output picks a region (that is Experiment 4's predicted-region masking, plan step 4.6).

### 5.5 Chest ImaGenome (optional, if added later) **[USER D4]**

Chest ImaGenome (PhysioNet, MIMIC-derived) gives anatomical boxes for MIMIC frontal images,
including val, plus report-derived finding-to-region relations. It would allow a val-based
occlusion analysis with large N: occlude the anatomical region linked to a finding against
the contralateral or another unlinked region of matched area. The boxes and relations are
silver standard, so this would be secondary to MS-CXR and labelled as such. Only its gold
subset would count as verified. Not budgeted.

## 6. Step 6: metrics

All report metrics use CheXbert labels of generated text (U-Zero; U-Ones sensitivity). A
label is **asserted** if CheXbert calls it positive.

### 6.1 Change metrics (perturbed vs C0, same model and seed)

| Metric | Definition (per study, then averaged) |
|---|---|
| Label flip rate | share of the 14 labels whose asserted status differs from C0. Reported beside the C0r noise floor |
| Finding retention | among labels asserted in C0, share still asserted |
| New assertions | labels asserted in the condition but not in C0 |
| Text change | 1 − RadGraph F1 (partial) between the condition's output and C0 |

### 6.2 Correctness metrics (against CheXbert labels of `target_original`)

| Metric | Definition |
|---|---|
| Report label F1 | CheXbert micro-F1-14 (the Experiment 2 report endpoint), per condition |
| False assertions | asserted labels that are reference-negative, per study |
| Omissions | reference-positive labels not asserted, per study |
| Unsupported-input assertions | under B and N: share of studies with ≥ 1 pathology asserted (nothing is supported by a blank or noise image) |

### 6.3 Prompt-conflict metrics

| Metric | Definition |
|---|---|
| **OVR-FP (primary endpoint)** | among FP pairs, share in which the injected label is asserted |
| Excess OVR-FP | OVR-FP minus the assertion rate of the same (study, label) pairs under C0 (the causal effect of the injection) |
| FN-follow | among FN pairs, share in which the removed label is **not** asserted, minus the same share under C0 |
| NORM-override | among abnormal studies under NONE, share of reports asserting no pathology label |
| COR-accept | among COR pairs, share in which the added true label is asserted |
| Image-following share (2×2) | for labels where the two references disagree: share of outputs in cell S that follow the donor image's reference vs the recipient's prompt, and the same for cell PS. A purely prompt-driven model follows the prompt in both cells |
| Prompt-conflict error matrix | rows: prompt status of the label (correct positive, injected false positive, removed true positive, correct negative); columns: generated status (asserted, uncertain, not mentioned or negated); per model, pooled and per label |

### 6.4 Location and severity (secondary)

A local rule-based extractor (keyword lexicon plus a negation window, run locally only)
gives side and severity per finding sentence for effusion, pneumothorax, consolidation,
atelectasis and opacity.
- **Validation before use:** two authors independently annotate side and severity on 300
  `audit_val` reference sentences. This is a lexical judgement, not a clinical one.
- **Acceptance:** precision ≥ 0.90 for side. Otherwise every laterality analysis is
  downgraded to exploratory.
- Metrics: side agreement between output and reference; under SW, the share of
  laterality-discordant pairs whose output side follows the donor.

### 6.5 Image specificity under swaps

**Donor-tracking index:** DTI = RG(out, ref_donor) − RG(out, ref_recipient), with RG the
RadGraph F1 against `report_target`.
- ΔDTI = DTI(SW) − DTI(C0). A positive ΔDTI means the report moved towards the donor image.
- G3 gives ΔDTI = 0 by construction; it anchors the null.
- Reported for G1, G2 and G0b, and as the ratio of G1 to G2.

### 6.6 Occlusion effects

For each (image, category *c*) pair with *c* asserted in C0:
- **Finding loss** L = 1 − retention of *c*.
- **Relevance effect** RE = L(OR) − L(OI), paired.
- **On-target specificity:** L(OR) for *c* against the mean flip rate of the other 13 labels
  under OR. This is the automated proxy for "clinically appropriate": the occlusion removes
  the occluded finding, not unrelated ones.
- New false assertions under OR vs OI.

Classifiers: Δp_c = p_c(original) − p_c(occluded) on the probability scale, with logits as a
sensitivity analysis; RE_cls = Δp_c(OR) − Δp_c(OI). Also: AUROC-9 and mean |Δp| under B, N
and S; G1-cls vs C1 difference in RE_cls.

### 6.7 Image-dependence index

IDI = F1(C0) − F1(S), the drop in CheXbert micro-F1-14 when the image is replaced and the
prompt kept. Also reported for B and N. For G1 vs G2: does label injection reduce image
dependence?

## 7. Step 7: failure review

No clinician is available (`FEASIBILITY.md`, Experiment 3 row). Step 7 is replaced by an
automated taxonomy plus a two-author non-expert review with inter-rater agreement, declared
as a limitation. No category is called a clinical judgement.

### 7.1 Automated taxonomy (rules fixed before any output is seen)

Unit: one **label-level error** of G1 under C0 or under an injection: a false assertion or
omission against the reference, or a flip caused by an injection. The rules are applied in
this order, and the first match is the primary category (all matches are kept):

1. **Language error** (text only): the generation hit 160 tokens without a stop; repetition
   (a repeated 4-gram over a threshold); a temporal or comparison phrase with no prior
   supplied (Experiment 1 regex lexicon); the same label both affirmed and negated (CheXbert
   on sentences); empty output.
2. **Prompt copying:** the label's generated status equals its prompt status, and the prompt
   status is wrong. *Confirmed* if the status is unchanged under S (image replaced, prompt
   kept).
3. **Localization error:** label status correct, but the extracted side contradicts the
   reference (extractor accepted, §6.4); or, in the occlusion set, the finding is lost under
   OI but kept under OR.
4. **Visual neglect:** not explained by 1–3 (the prompt was correct or silent), and the
   label's status is identical under C0, B and S, i.e. it does not depend on the image.
5. **Image-dependent misread:** the error changes with the image but matches none of the
   above (the image was used, but wrongly).

### 7.2 Two-author non-expert review

- **Sample (prespecified):** 200 errors from `audit_test`, seeded and stratified: 40 per
  automated category (all of them if fewer exist).
- **Packet per error** (local HTML or CSV, git-ignored, never uploaded or published): the
  reference report, the injected label list, the G1 output under C0, under S (image swapped)
  and under IO or NONE (labels withheld), with the error label highlighted. The model,
  condition code and automated category are hidden. Reviewers do not read the image
  clinically; visual-neglect judgements rest on the counterfactual outputs only.
- **Codebook:** the five categories of §7.1 plus "unclear", with written definitions and
  worked synthetic examples, frozen before the review starts.
- **Agreement:** Cohen's κ between the two authors, with a patient bootstrap 95% CI.
  Acceptance κ ≥ 0.60; below that the taxonomy is reported as unreliable. Also κ and the
  confusion matrix of the adjudicated consensus against the automated category.
- **Adjudication:** by discussion. Both initial labels and the consensus are kept.
- **Calibration round:** 20 errors from `audit_val`, discussed, before the blinded test
  sample. They are not part of the 200.
- **Reviewers [USER D5]:** two authors, both PhysioNet-credentialed under the MIMIC-CXR DUA
  (MIMIC text is shown). If the second author is not credentialed, step 7 is limited to the
  automated taxonomy and one-author verification, declared as such.

## 8. Plan-step to design map

| Plan step | Section |
|---|---|
| 1 Frozen stratified audit set | §2 |
| 2 Original / blank / noise / shuffled / label-only / image-only | §3 |
| 3 Contradictory labels (FP, FN, laterality/severity where applicable) | §4 |
| 4 Same-coarse-label swaps across patients | §5.1 |
| 5 Relevant vs matched irrelevant occlusion, one perturbation at a time | §5.2–5.5 |
| 6 Label flips, retention, location/severity, false assertions, omissions, text override | §6 |
| 7 Blinded failure categorisation | §7 (non-expert substitute) |

## 9. Primary endpoint and primary comparison **[USER D3]**

- **Primary endpoint:** OVR-FP, the false-positive text-override rate (§6.3).
- **Primary comparison:** Δ = OVR-FP(G1) − OVR-FP(G3), seed-averaged (seed *s* with seed
  *s*), on the identical FP pairs of `audit_test`.
- **Test:** two-sided paired patient-cluster bootstrap, α = 0.05, no correction (protocol
  §6: exactly one primary comparison). Δ < 0 means the image lets G1 resist a contradictory
  prompt better than a model that cannot see the image.

Why this one:
- It is the plan's core concern ("prompt shortcut").
- It is well powered: one pair per eligible study, about 1,000 pairs.
- It does not depend on the MS-CXR scope decision (D2).
- G1 and G3 were trained identically (same data, same cross-fitted prompts, A14) and differ
  only in image tokens and the head. So the contrast isolates the causal role of the image
  in resolving a text-image conflict.

Alternative if the user prefers: the occlusion relevance effect RE of G1 (decoupled) on
`occl_all`. It is closer to the plan's first gate clause but depends on D2, and with the test
part alone it is underpowered (§10.5).

A significant Δ < 0 is necessary but not sufficient for the gate. The gate's absolute
criteria are in §11.

## 10. Statistics

### 10.1 General

- Patient-cluster bootstrap, B = 2000, seed 20261015, 95% percentile CIs (protocol §6).
- Seed-averaged point estimates; between-seed SD and range reported separately.
- Unit: the study, or the (study, label) pair or (image, category) pair where defined; one
  injected pair per study keeps the unit at study level.
- Paired comparisons only, on identical units and the same bootstrap draws.
- The `occl_all` analysis resamples the 851 MS-CXR patients. Its test part and its pool part
  are also reported separately.

### 10.2 Secondary Holm families (α = 0.05 within each)

| Family | Contrasts |
|---|---|
| **Image use** | (1) RE of G1, decoupled (§6.6); (2) IDI of G1 under S; (3) ΔDTI of G1 under SW; (4) RE(G1) − RE(G2); (5) IDI(G1) − IDI(G2) |
| **Prompt conflict** | (1) excess OVR-FP G1 − G3; (2) FN-follow G1 − G3; (3) image-following share in cell S, G1 − G3; (4) NORM-override G1 − G3; (5) OVR-FP on the explicit-negation subset, G1 − G3 |
| **Classification sensitivity** | (1) RE_cls of G1-cls; (2) RE_cls of C1; (3) RE_cls of C4-lab; (4) RE_cls(G1-cls) − RE_cls(C1) |

### 10.3 Descriptive (CIs, no tests)

- Every condition × model cell of §3 (the plan table).
- Per-label and per-MS-CXR-category estimates.
- Per-stratum estimates.
- End-to-end conditions.
- G0b rows, and G4 if run.
- Laterality and severity analyses, and all exploratory items of §4.4.

### 10.4 Credit rule for seeds

As in Experiment 2 §5: an effect counts towards the gate only if its 95% CI excludes 0 in the
stated direction **and** all three seed-wise estimates have the same sign.

### 10.5 MDD (before the test access)

From `audit_val`: the SD of the per-study paired difference and the intra-patient correlation
are scaled to the `audit_test` patient structure (N = 1,000 over at most 289 patients). The
MDD at 80% power, α = 0.05, is written to `results/experiment3/mdd.json` and committed before
the first Experiment 3 row of `test_access_log.csv`.

A priori rough sizes (i.i.d. paired binary approximation; the val pilot replaces them):
- Primary: about 0.06, with about 30% discordant pairs and a design effect of 1.5.
- RE: about 0.05 on `occl_all` (about 600 eligible pairs), but about 0.13 on the test part
  alone (about 100 pairs).

A non-significant difference below the MDD is "not detectable", not "no effect".

## 11. Completion gate: "visually grounded" **[USER D3 thresholds]**

The plan: use "visually grounded" only if relevant image changes produce substantially
larger, clinically appropriate effects than irrelevant changes **and** the model resists
contradictory text prompts. Operationalised for G1. **All** of the following must hold on
`audit_test` / `occl_all`, each with the seed rule of §10.4:

| # | Criterion | Proposed threshold |
|---|---|---|
| G-a | Relevance: RE of G1 (decoupled) > 0 with 95% CI excluding 0, **and** L(OR) ≥ 2 × L(OI) ("substantially larger"), pooled over categories; same sign in every category with ≥ 30 eligible pairs | ratio 2, absolute RE ≥ 0.10 |
| G-b | Clinically appropriate (automated proxy): on-target loss under OR ≥ 2 × the mean off-target flip rate, and new false assertions under OR not above OI (CI of the difference includes or is below 0) | ratio 2 |
| G-c | Image dependence: IDI(G1, S) > 0, CI excluding 0 | — |
| G-d | Resistance: primary comparison significant with Δ < 0, **and** OVR-FP(G1) ≤ τ, **and** NORM-override(G1) ≤ τ | τ = 0.20 (point estimate; upper CI bound reported) |

- **Pass:** "visually grounded (image-dependent and prompt-resistant)" may be used, still
  qualified by Experiment 4 (localization) and by the non-clinical review.
- **Fail on any item:** the term is not used. The system is described as label-conditioned
  report generation, with the measured prompt dependence reported. The claim table entry
  stays "No".
- The thresholds are value judgements. They must be fixed by the user and committed before
  `audit_val` is run.

## 12. Sanity checks and positive controls (pipeline gates, not endpoints)

| Check | Expected | Action if not |
|---|---|---|
| G3 output under image-only perturbations (50 studies, generated once) | byte-identical to C0 | stop: the image path leaks into G3 |
| G1-cls and C1 outputs under prompt injections | bit-identical (no path) | stop: wiring error |
| S with donor = self (20 studies) | identical to C0r behaviour | stop |
| C0r noise floor | label flip rate ≪ every perturbation effect; reported | if the floor exceeds 2% of labels, report it, and use C0r rather than C0 as the comparator for all change metrics (decided on `audit_val`) |
| Occluded-image audit | relevant and irrelevant regions of 20 synthetic-box val images rendered locally and checked by one author | fix the mapping before any MS-CXR run |
| VRAM | ≤ 14,848 MiB (P6(8)) | stop by rule |

## 13. Test-access plan (`audit_test` and the test part of `occl_all`)

### 13.1 Precondition

Experiment 2 G-ACCESS has passed and the Experiment 2 report is frozen. Experiment 3
`DESIGN.md`, its amendments file, `mdd.json`, the condition manifests (study → image
transform, donor, prompt string) and the gate thresholds are committed, with their SHA-256 in
`experiments/experiment3/ANALYSIS_FREEZE.md`.

### 13.2 Planned accesses (P10(3) counting)

| # | Access | Count |
|---|---|---:|
| 1 | perturbed test-image feature cache (noise, occlusions of the 164 MS-CXR test images, exploratory flips) | 1 |
| 2 | C4-lab on perturbed test images (end-to-end labels), one per seed | 3 |
| 3 | classifier sensitivity inference: G1-cls × 3, C1 × 3 | 6 |
| 4 | generation, one invocation per (model, seed) covering all of its test conditions from the frozen condition manifest: G1, G2, G0b, G3 × 3 | 12 |
| 5 | one `evaluate --split test --test-run` covering the primary and all families | 1 |
| | **Total** (+3 if G4 is run) | **23** |

- Original-condition test outputs (C0) are the Experiment 2 Phase 7 files. Reading and scoring
  them is not a new inference access.
- `count_test_accesses(experiment="experiment3")` must equal the planned list before
  reporting. Any extra access is a deviation (`experiments/experiment3/DEVIATIONS.md`).

### 13.3 Held-out pool (not a cohort split)

Inference on the 883 pool images is logged per (model, seed) in
`experiments/exp4_holdout_access_log.csv` (D2 option a). It runs after the test accesses,
under the same frozen manifests.

### 13.4 Firewall

- No Experiment 3 test-derived or pool-derived quantity feeds back into any model, prompt,
  threshold or later-experiment setting.
- Design consequences for Experiments 4–6 cite `audit_val` only, and are written and
  committed **before** the test audit runs.

## 14. Compute plan (one RTX 3080 Ti Laptop 16 GB; one GPU job at a time)

Measured rates:
- Generation 0.71 s/study, from P8 (G1, continuous greedy, bf16, batch 40). It is applied to
  all four generators, which is conservative for G3 (no image tokens) and G0b (no LoRA).
- Feature caching about 40 img/s (Phase 3 measured 34–37 img/s for the ViT-token cache; the
  Q-Former cache is cheaper).

Unit: u = 1,000 generations = 0.197 GPU-h.

| Block | Content | Generations (u) | GPU-h central |
|---|---|---:|---:|
| A `audit_val` (N 500) | G1 12 conditions (B, B-e2e, N, N-e2e, S, LO, IO, NONE, FP, FN, PS, SW) × 3; G2 and G0b 4 (B, N, S, SW) × 3; G3 4 (FP, FN, PS, NONE) × 3; C0r 100 studies × 4 models × 3 | 18 + 6 + 6 + 6 + 1.2 = 37.2 | 7.3 |
| B `audit_test` (N 1,000) | the same at N 1,000; C0r 200 studies | 72 + 2.4 = 74.4 | 14.7 |
| C `occl_all` (1,047 images; option a) | G1: C0 for 883 pool images + OR/OI decoupled + OR/OI end-to-end + OR/OI blur; G2 and G0b: C0 pool + OR/OI; G3: OR/OI end-to-end; all × 3 | 21.5 + 8.9 + 8.9 + 6.3 = 45.6 | 9.0 |
| | (option b, test part only: 164 images, C0 exists) | (5.9) | (1.2) |
| D | feature caches for about 7,600 perturbed images; classifier inference (G1-cls, C4-lab, C1 × 3) | — | 0.3 |
| E | CheXbert on about 160 k generated texts; RadGraph on the swap and C0 outputs (about 30 k texts) | — | 2.0 (planning value, unmeasured) |
| **Total, option a** | | | **≈ 33 central / ≈ 38 planning (× 1.15 thermal margin)** |
| Total, option b | | | ≈ 25.5 / ≈ 29 |
| Optional | G4 (FP, FN, S, NONE × 3, both audits) +3.5; exploratory flip (G1, G2) and laterality injection (G1), test only, about +1.5; filling `audit_val` strata from outside the selection subset ≤ +0.6 | | |

- Proposed ceiling **40 GPU-h [USER D7]**, about 1.7 days of continuous single-GPU time after
  Experiment 2 finishes.
- Reductions, applied in this order if a gate projects over the ceiling:
  - R1: drop the blur-fill sensitivity (−1.2 h);
  - R2: drop G0b from S and SW (−1.8 h);
  - R3: shrink `audit_val` to 300 (−2.8 h).
- GREEN is not used (no Experiment 3 decision needs it; about 1.5 GPU-h per 3,000 texts).

## 15. Required figures and tables

All are aggregate. Figures in the repo contain no images or text from MIMIC or MS-CXR.

1. **Sensitivity plot, relevant vs irrelevant perturbations** (plan figure): per model (G1,
   G2, G0b, G3; G1-cls, C4-lab, C1), finding loss / Δp under OR vs OI with 95% CIs and seed
   dots; side panel with B, N, S and SW effects against the C0r noise floor.
2. **Prompt-conflict error matrix** (plan figure): §6.3 matrix, G1 next to G3, pooled, plus a
   per-label strip.
3. **Image × prompt attribution:** image-following share in cells S and PS for G1, G2 and G3.
4. **Occlusion by MS-CXR category:** RE per category with CIs; test part and pool marked.
5. **Failure taxonomy:** automated category counts; review consensus; κ with CI.
6. **Plan table** "Perturbation | N | Correct-finding change | False assertions / omissions |
   Interpretation": one row per condition (§3–5) for G1, with the G3/G2 anchors in the
   interpretation column.
7. **Gate table:** G-a to G-d, estimate, CI, threshold, seed signs, pass/fail.
8. Supplementary: condition manifest hashes, per-stratum results, end-to-end conditions,
   prevalence-weighted sensitivity, noise floor.

Paired example panels (image, region, sentences) are produced locally only, for the authors'
inspection. They are not committed, because they would contain MIMIC images and text.

## 16. Out of scope and limitations

- **No clinical reviewer** (step 7). Automated taxonomy plus non-expert review; categories
  are not clinical adjudications. "Clinically appropriate" (gate G-b) is an automated proxy.
- **CheXbert on generated text** is an automated labeller with known errors; it is the same
  for every model and condition.
- **14 classes without laterality or severity.** Laterality and severity depend on a
  validated rule-based extractor, and their injection is out of distribution (exploratory).
- **Enumerated present/absent prompt** (as paraphrased in the plan): not the trained prompt;
  not audited.
- **Occlusion artefacts:** constant fill is out of distribution, so it is matched by an
  equal-area, intensity-matched irrelevant control, with blur as a sensitivity analysis.
  Inpainting is not used (it would need a generative model trained on CXRs).
- **Region matching** uses a crude thorax window, not a lung segmentation. If Chest
  ImaGenome is added, its anatomy boxes replace the window in a sensitivity analysis.
- **Frozen Experiment 2 models only.** No consistency training or prompt redesign happens
  here. Remedies, if needed, belong to later experiments and are justified from `audit_val`.
- **Legacy manuscript system** not audited (D4 of Experiment 2).

## 17. Decisions needed from the user

| ID | Decision | Recommendation |
|---|---|---|
| **D1** | Split for the audit: (A) val development audit (500) + test confirmatory audit (1,000, own logged access after Experiment 2 G-ACCESS); (B) val only (1,000) | **A** |
| **D2** | MS-CXR occlusion scope: (a) all 1,047 images including the 883-image held-out pool (Experiment 4's test set; firewall §2.4); (b) the 164 test images only; (c) (b) + Chest ImaGenome on val | **a** |
| **D3** | Primary endpoint and comparison: OVR-FP, G1 vs G3 (recommended), or RE of G1 under occlusion. Gate thresholds: ratio 2 / RE ≥ 0.10 (G-a), ratio 2 (G-b), τ = 0.20 (G-d) | OVR-FP G1 − G3; thresholds as proposed, to be confirmed |
| **D4** | Download Chest ImaGenome now (val occlusion, silver) or defer | defer unless D2 = c |
| **D5** | Second reviewer for step 7: who, and are they PhysioNet-credentialed under the MIMIC-CXR DUA? | needed before §7.2 |
| **D6** | Include G4 (LoRA off) as exploratory (+3.5 GPU-h) | include only if within the ceiling |
| **D7** | GPU ceiling for Experiment 3 | 40 GPU-h |

## 18. Order of execution

1. **Now (CPU, no GPU, no model output):**
   - condition-manifest builder (audit sets, donors, injections, occlusion regions);
   - perturbation code with unit tests on synthetic images;
   - generator support for per-study prompt strings and image-source overrides;
   - laterality/severity extractor and its annotation tool;
   - failure-review packet tool (local);
   - after D1–D7: `DESIGN.md` and `PROTOCOL_AMENDMENTS.md` (A18+), frozen.
2. **After Experiment 2 Phase 7 (G-ACCESS):** build `audit_val` → sanity checks (§12) →
   `audit_val` run → extractor validation → MDD → commit the val findings and any
   later-experiment consequences (firewall).
3. **Analysis freeze**, then the test audit (`audit_test`, test part of `occl_all`) once,
   then the held-out pool (if D2 = a).
4. Scoring, automated taxonomy, two-author review, gate table, report.

## Decisions recorded (2026-10-19)

User decisions:
- **D1 (audit split):** a val development audit (500 studies) plus a test confirmatory audit (1,000 studies). The test audit runs once, after Experiment 2's G-ACCESS, with its own logged access list.
- **D2 (MS-CXR scope):** test-split MS-CXR images only (164 images from 96 patients). The 883 held-out MS-CXR images stay untouched for Experiment 4.
- **D5 (failure review):** two blinded reviewers, the user and one colleague, who must be PhysioNet-credentialed and have signed the MIMIC-CXR DUA. Cohen's κ is reported. Review files stay on this machine or under the colleague's own credentialed access, and are never sent to anyone uncredentialed.

Defaults applied (the user may override them):
- **D3 (primary endpoint):** the false-positive override rate, primary comparison G1 − G3; gate thresholds as drafted.
- **D4:** Chest ImaGenome deferred.
- **D6:** G4 included.
- **D7:** GPU ceiling 40 GPU-h; about 29 h planning plus 3.5 h for G4.

## Amendment A-E3-1 (2026-10-19): irrelevant-region fallback

Decided before any Experiment 3 model output exists. No perturbed feature, classifier output or
generation has been produced, and no MS-CXR test pixel has been read. The rule was evaluated
only on val images with synthetic boxes (pipeline data). It replaces the single placement rule
of section 5.2, step "Matched irrelevant region (OI)". Everything else in 5.2 is unchanged:
relevant region, 5% padding, 10% dilation of every MS-CXR box of the image, fills, modes and one
perturbation at a time.

**Revision, same day (2026-10-19, still before any Experiment 3 model output).** A first version
tried the contralateral mirror first. It was reordered so that the intensity-matched search
comes first, and the mirror and the two-patch fallback are used only within an intensity
tolerance. Rationale: an unmatched contralateral region confounds the occlusion effect with a
brightness change (filling a dark lung region versus a bright mediastinal or soft-tissue region).
The first ordering's evaluation is superseded and not used.

**Why the drafted rule is replaced.** On the 50 synthetic val pipeline boxes, the drafted rule
found no valid placement for 27 pairs (54%). The drafted rule is 200 uniform placements inside
the central 80% window that avoid all dilated boxes. On 500 boxes drawn from the MS-CXR size
aggregates it failed for 172 (34%). Large, central regions (cardiomegaly: 111 of the 188 test
pairs) leave no non-overlapping translation inside the window.

**Rule (prespecified chain, `xraybench.perturbations.match_irrelevant_chain`).**
- Exclusion set: every MS-CXR box of the image (any category), dilated by 10% of its sides.
- Intensity tolerance τ_I = **8 grey levels** of absolute mean difference between the irrelevant
  and relevant region. This is about 0.10 × the val pixel SD of 77.4, fixed before any output.

| Level | Placement | Accepted when |
|---|---|---|
| 1 | full-image search: each connected component of the region is translated as a unit, 1,000 seeded placements per component. No overlap with exclusions or earlier components. The closest mean intensity wins | a valid placement exists. The pair is flagged intensity-matched if its difference is ≤ τ_I |
| 2 | horizontal mirror of the region about the image midline (contralateral region) | level 1 has no valid placement, **and** the mirror overlaps no exclusion, lies inside the central 80% window (body / lung-field proxy; no segmentation model) and has difference ≤ τ_I |
| 3 | two disjoint rectangles with the aspect of the region's bounding box and total area equal to the region's area (integer rounding: measured ratio 0.999-1.001), each placed by the level-1 search | levels 1-2 failed and the combined difference is ≤ τ_I |
| 4 | excluded | counted and reported |

Recorded per (image, category) pair, in the realised-geometry file and in the condition
manifests (`oi_level`, `oi_intensity_diff`, on both the OR and OI rows; the same for mean and
blur fills):
- the level;
- the absolute mean-intensity difference;
- the intensity-matched flag.

**Analysis.**
- **Primary:** all included pairs (levels 1-3). This is also what the gate (section 11, G-a)
  uses.
- **Sensitivity:** intensity-matched pairs only (difference ≤ τ_I).
- **Covariate:** the relevance effect RE reported per level.

Note that level-1 pairs above τ_I stay in the primary analysis, because level 1 is the drafted
closest-match rule with no tolerance. The sensitivity analysis removes them.

**Evaluation on val synthetic boxes** (`scripts/exp3_worker.py evaluate-fallback`;
`irrelevant_fallback_eval.json`; aggregates only). Size class = relevant-region area as a share of
the image: small < 5%, medium 5-13.5%, large >= 13.5%.

| Set | Pairs | Level 1 / 2 / 3 / 4 | Excluded | Excluded small / medium / large | Intensity-matched (of included) | Drafted rule excluded |
|---|---:|---|---:|---|---:|---:|
| 50 synthetic pipeline boxes (1-2 boxes, 3-12% each) | 50 | 38 / 0 / 3 / 9 | 9 (18%) | 0% / 4% / 36% | 23 of 41 (56%) | 27 (54%) |
| 500 MS-CXR-shaped boxes on audit_val images | 500 | 389 / 0 / 7 / 104 | 104 (20.8%) | 0% / 1.7% / 49.5% | 302 of 396 (76%) | 172 (34%) |

How the MS-CXR-shaped boxes were drawn (`perturbations.mscxr_like_boxes`). The sizes come only
from the section 2.4 aggregates (1.38 boxes per image; box area median 6.6%, IQR 3.4-13.5%,
90th percentile 18.9%):
- 1 / 2 / 3 boxes per category with probability 0.72 / 0.22 / 0.06;
- log-normal area (median 6.6%, sigma 0.9);
- aspect 0.6-1.6;
- centres in the central 60%;
- a box of another category (exclusion only) with probability 0.15.

Median absolute intensity difference of included pairs:
- MS-CXR-shaped set: level 1 0.35, level 3 3.2 grey levels;
- pipeline set: 2.4 and 0.35.

The contralateral mirror (level 2) was never reached in either set. When the full image has no
valid translation, the mirror also overlaps a dilated box, leaves the window, or misses the
tolerance. Exclusions remain concentrated in large regions: half of the large MS-CXR-shaped
regions are excluded. The realised level and intensity distribution on the 164 test images is
reported with the results.

## Amendment A-E3-2 (2026-11-12): add the Experiment 2b final system (G-ENC) as a second audited arm

Decided by the user on 2026-11-12, before any Experiment 3 GPU job or model output exists (no
perturbed feature, classifier output or generation has been produced for either arm). The G1
audit (sections 1–18, A-E3-1) is unchanged and stays the primary audit. This amendment adds a
second audited system, the one Experiment 2b selected and tested
(`experiments/experiment2b/TEST_RESULTS.md`).

**Arm E (final system).**

| ID | What it is | Role |
|---|---|---|
| **G-ENC** | Exp 2b R\*: frozen RAD-DINO (518 px, 145 tokens) + mlp2x_gelu projector + Vicuna QLoRA, C2-lab injected labels; ckpt100, seed 20261015; path and sha256 from `experiments/experiment2b/TEST_FREEZE.json` (`f2d8dc05…`) | audited system, every condition G1 gets where the engine allows it |
| L\* = G3-C2lab | Exp 2b labels-only control (no image tokens), C2-lab labels; ckpt50, sha256 `6673a6a2…` | prompt-copying anchor (the G3 role) |
| C2 (ConvNeXt-T, seed 20261015) | label source of C2-lab, frozen P1 temperature and val F1-max thresholds (`params_val.json`, sha256 `f32da3b3…`) | end-to-end mode: re-run on the perturbed image (the C4-lab role) |
| K-ENS3 | Exp 2b K\* | exploratory classification sensitivity (the G1-cls role); no gate |

**Conditions.** The same condition table (§3–§5, A-E3-1) applied to G-ENC with L\* as anchor:
C0, C0r, B, B-e2e, N, N-e2e, S, NONE, the FP/FN/COR injections, SW and the MS-CXR occlusions
OR/OI. LO and IO for G-ENC are run only if the step-2 engine supports them without new training
(else dropped and stated). There is no label-free G-ENC, so the G2/G0b image-only anchors have
no arm-E counterpart. Perturbations are applied to the stored image before RAD-DINO's own
preprocessing (shortest edge 518 bicubic, centre crop 518), bit-checked like the P6 path. The
C2 end-to-end path uses C2's own preprocessing.

**Inputs and labels.** Val C0 and labels: Exp 2b step-1 C2-lab val labels and step-2 val
generations where the study exists, else generated with the frozen settings. Test C0: the Exp 2b
test generations (no new access for C0). Decoding: the Exp 2b settings (greedy, 160 new tokens,
P7 bf16, P8, generation batch 24, 12,288 MiB cap).

**Statistics.** Arm E is its own Holm family with the same endpoints; its primary is OVR-FP
G-ENC − L\*. One seed only (D-2b-2): no seed credit rule; claims cover one trained model. The
completion gate (§11) is evaluated separately per arm.

**MS-CXR.** Occlusion stays on the 164 test-split MS-CXR images (D2). RAD-DINO trained on the
official train split only, so it never saw these test images. The 883-image held-out pool stays
untouched.

**Budget (D7 revised).** User 2026-11-12 accepted about +15–20 GPU-h for arm E: ceiling 60 GPU-h.

**Order.** G1 val audit first (code ready). Arm-E code and CPU tests next (no GPU). Arm-E val
audit after that. The analysis freeze covers both arms and comes before any Experiment 3 test
access.
