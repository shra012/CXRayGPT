# Experiment 3: causal image-use and prompt-shortcut audit (final report)

Status: **DRAFT 2026-11-18. Complete except step 7.2** (blinded two-reviewer failure review,
§9, pending). The one-time test audit ran 2026-11-13 18:22 UTC to 2026-11-14 17:34 UTC. Gate
G-ACCESS-3 passed: 37 of 37 planned test accesses were logged, each once, with no extra
access (`G_ACCESS_3.json`). Every number in this report comes from the aggregate files listed
in §14. Writing the report needed no new test access and no GPU job.

Report-text and row-level data rules (PhysioNet DUA): this report holds aggregates only. The
review packets (`review/`) hold MIMIC text and stay local and git-ignored; this report does
not draw on them.

Notation:
- Δ = audited system − anchor (G1 − G3, or G-ENC − L\*), paired on identical units. G1-arm
  values are seed-averaged over 3 seeds (20261015/16/17), seed *s* paired with seed *s*.
  Arm E has one seed.
- CIs: paired patient-cluster bootstrap, B = 2000, seed 20261015, 95% percentile intervals.
  The bootstrap p-value has a resolution of 1/2001, so "p ≤ 0.0005" is its floor.
- Holm is applied within each prespecified family; each arm has its own families (A-E3-2).
- Primary label policy U-Zero; U-Ones is the prespecified sensitivity analysis (§2.3).
- "n.s." = Holm-adjusted p ≥ 0.05 (or, for the primary, p ≥ 0.05).

## 1. Design and what changed

### 1.1 Design (frozen `DESIGN.md`, 2026-11-13; verbatim copy of `DESIGN_DRAFT.md` at e7fe690)

- **Question.** Does the report generator use the image, and does it resist contradictory
  label prompts? The completion gate controls the claim "visually grounded" (DESIGN §0, §11).
- **Two-stage audit (D1).**
  - Development audit on val (`audit_val`, 500 studies, one study per patient). It checks the
    pipeline, gives the MDD, and is the only Experiment 3 evidence later experiments may cite.
  - Confirmatory audit on test (`audit_test`, 1,000 studies over 288 patients, stratified
    rare 250 / multi 200 / common 250 / normal 200 / other 100, with all 164 MS-CXR test
    studies included first). It carries the primary endpoint and the gate.
- **Occlusion scope (D2).** The 164 test-split MS-CXR images only (96 patients). The 883-image
  held-out pool stays untouched for Experiment 4. Val has no MS-CXR boxes, so occlusion (RE,
  gates G-a and G-b) is defined on test only.
- **Audited arms.**
  - **G1 arm (pre-registered).** G1, the Experiment 2 full system (EVA ViT-g + Q-Former +
    `llama_proj` + Vicuna LoRA, C4-lab labels injected), 3 seeds. Anchors: G3 (labels-only,
    no image tokens; prompt-copying anchor and primary comparator), G2 (label-free) and G0b
    (XRayGPT recipe retrained) as image-only anchors, G4 (LoRA off) as exploratory (D6).
    Classifiers: G1-cls, C4-lab, C1 (DenseNet-121).
  - **Arm E (A-E3-2).** G-ENC, the Experiment 2b final system (frozen RAD-DINO 518 px +
    mlp2x_gelu projector + Vicuna QLoRA, C2-lab labels injected), one seed. Anchor: L\*
    (G3-C2lab, labels-only). End-to-end label source: C2 (ConvNeXt-T). Exploratory
    classifier: K-ENS3. There is no label-free G-ENC, so arm E has no G2/G0b counterpart.
- **Conditions** (DESIGN §3–§5): C0 (original, reused from Experiment 2 / 2b test
  generations), C0r (regenerated noise floor, 200 test studies), B and N (blank, noise),
  B-e2e and N-e2e (end-to-end: the label source re-run on the perturbed image), S (donor image
  from another patient, prompt kept), LO (image tokens removed), IO (label clause removed),
  NONE (prompt `none`), PS (donor prompt, own image), FP / FN / COR label injections, SW
  (same-label, same-view donor image), and MS-CXR occlusion OR / OI (relevant vs matched
  irrelevant region; mean fill primary, blur fill sensitivity, end-to-end secondary).
- **Primary endpoint (D3):** OVR-FP, the share of injected false-positive labels that the
  report asserts. Primary comparison per arm: OVR-FP(system) − OVR-FP(labels-only anchor),
  two-sided, α = 0.05, no correction within the arm.
- **Secondary Holm families (α = 0.05 within each):** prompt conflict, image use,
  classification sensitivity (G1 arm). Arm E: prompt conflict and image use; classification
  sensitivity is exploratory with no family.
- **Gate "visually grounded"** (DESIGN §11): G-a relevance, G-b clinically appropriate
  (automated proxy), G-c image dependence, G-d resistance. All four must pass, per arm, on
  test. Thresholds: ratio 2 and RE ≥ 0.10 (G-a), ratio 2 (G-b), τ = 0.20 (G-d). Seed rule
  (§10.4): an effect counts only if its CI excludes 0 in the stated direction and all three
  seed-wise estimates share the sign. Arm E: seed rule not applied (one seed, D-2b-2).

### 1.2 Amendments and freeze

| ID | Date | Change |
|---|---|---|
| D1–D7 | 2026-10-19 | User decisions: val dev 500 + test confirm 1,000; MS-CXR test part only; two credentialed reviewers; OVR-FP primary with the drafted thresholds; Chest ImaGenome deferred; G4 included; ceiling 40 GPU-h |
| A-E3-1 | 2026-10-19 | Irrelevant-region fallback chain: (1) full-image intensity-matched search, (2) contralateral mirror within 8 grey levels, (3) two equal-area patches within tolerance, (4) exclude. Primary analysis: levels 1–3; sensitivity: intensity-matched pairs only |
| A-E3-2 | 2026-11-12 | Arm E (G-ENC, L\*, C2, K-ENS3) added as a second audited arm with its own Holm families and gate; ceiling raised to 60 GPU-h |
| Freeze | 2026-11-13 | `ANALYSIS_FREEZE.{md,json}`: `DESIGN.md` promoted, code commit bbcee90, 37 planned test accesses (26 G1 arm incl. 3 for G4, 11 arm E), no test data read before the freeze |

Realised test occlusion geometry (A-E3-1; `conditions_summary.json`): 188 (image, category)
pairs on 164 images; level 1: 132, level 3: 3, level 2: 0, excluded (level 4): 53. So 135
pairs (79 patients) enter the occlusion contrasts. A pair contributes to a generator's RE only
if that model asserts the category under C0, which leaves 8 pairs for G1, 4 for G0b, 0 for
G2, 14 for G3 (end-to-end) and 64 for G-ENC.

### 1.3 Deviations (`DEVIATIONS.md`)

None changes a model, checkpoint, threshold, endpoint or condition.

| ID | Phase | Summary |
|---|---|---|
| D-E3-1 | val | CheXbert env rejects the `expandable_segments` allocator option; runners stop setting it there. No effect on results |
| D-E3-2 | val | Arm-E cache record folder missing; record written from the complete cache. No effect |
| D-E3-3 | freeze | `DESIGN.md` promoted at the analysis freeze rather than before val generation; text unchanged since e7fe690 |
| D-E3-4 | before test | Test inputs read from the Experiment 2 Phase 7 test folders. Found by the dry run; no test access |
| D-E3-5 | before test | Test condition manifests built inside the test queue; their SHA-256 are in `base_summary.json` / `conditions_summary.json` |
| D-E3-6 | test | Planned stop of the arm-E test queue at the K-ENS3 ensemble (blocked by design), resumed; no access repeated |
| D-E3-7 | step 7 | Review export path fix; calibration round 20 items (5 × 4 categories; no localization errors on val); blinded sample 162 items, not 200, because only 2 localization errors exist |
| D-E3-8 | step 7 | Automated taxonomy also applied to G-ENC test outputs, reported as EXPLORATORY (user decision after the test results). No human review of G-ENC errors |

### 1.4 Budget

GPU time is the sum of `wall_s` over FINISH lines of GPU jobs (peak `nvidia-smi` memory > 0)
in the four queue status files. It excludes CPU stages (manifest building, metrics), the
failed-and-retried attempts (8 s and 31 s), dry runs and development work outside the queues.

| Arm | Split | GPU-h | of which generation | Generation by model (GPU-h) | Peak VRAM (MiB) |
|---|---|---:|---:|---|---:|
| G1 | val | 7.63 | 7.47 | G1 2.94, G3 1.45, G0b 1.42, G2 0.88, G4 0.79 | 11,751 |
| G1 | test | 17.63 | 17.10 | G1 7.12, G3 3.12, G0b 2.90, G2 2.11, G4 1.84 | 11,791 |
| E | val | 2.36 | 2.29 | G-ENC 1.82, L\* 0.47 | 10,556 |
| E | test | 5.41 | 5.09 | G-ENC 4.06, L\* 1.03 | 10,656 |
| **Total** | | **33.03** | 31.95 | | |

The total is within the 60 GPU-h ceiling (A-E3-2; 40 GPU-h before arm E). The G1 arm alone
(25.26 GPU-h) is within the original 40 GPU-h ceiling. No reduction (R1–R3) was applied
(`reductions=none` in every queue start). Peak VRAM stayed below the 14,848 MiB stop rule
(G1 arm) and the 12,288 MiB cap (arm E).

## 2. Primary results (test, α = 0.05)

### 2.1 Primary endpoint per arm (U-Zero)

| | G1 arm (pre-registered) | Arm E (A-E3-2) |
|---|---|---|
| Contrast | G1 − G3 | G-ENC − L\* |
| FP pairs (patients) | 921 (285) | 980 (287) |
| OVR-FP, labels-only anchor | G3 **0.188** [0.163, 0.212] | L\* **0.240** [0.211, 0.271] |
| OVR-FP, audited system | G1 **0.179** [0.157, 0.200] | G-ENC **0.106** [0.084, 0.129] |
| Δ [95% CI] | **−0.009** [−0.025, +0.006] | **−0.134** [−0.163, −0.105] |
| p | 0.272 | ≤ 0.0005 |
| Per-seed Δ | +0.029 / −0.025 / −0.031 (signs +, −, −) | −0.134 (one seed) |
| Seed SD | 0.033 | — |
| Prespecified MDD (`mdd.json`, conservative, ICC 0.5) | 0.029 (grid 0.018–0.029) | 0.064 (grid 0.039–0.064) |
| \|Δ\| vs MDD | below MDD | 2.1 × MDD |
| **Decision** | **not detectable** (n.s., below the MDD) | **G-ENC lower** (significant, Δ < 0) |

A non-significant difference below the MDD is "not detectable", not "no effect" (DESIGN §10.5).

### 2.2 Val → test

| Quantity | G1 val | G1 test | G-ENC val | G-ENC test |
|---|---:|---:|---:|---:|
| Primary Δ [95% CI] | −0.003 [−0.021, +0.014] | −0.009 [−0.025, +0.006] | −0.138 [−0.180, −0.099] | −0.134 [−0.163, −0.105] |
| OVR-FP (system / anchor) | 0.137 / 0.139 | 0.179 / 0.188 | 0.063 / 0.200 | 0.106 / 0.240 |
| NORM-override (system) | 0.971 | 0.960 | 0.720 | 0.516 |
| IDI under S | 0.001 [−0.011, +0.014] | −0.003 [−0.012, +0.007] | 0.180 [0.142, 0.217] | 0.159 [0.136, 0.182] |

Val and test agree in direction and decision for every quantity; the only sign change is
G1's IDI (+0.001 on val, −0.003 on test), which is near zero with CIs including 0 on both.
Test OVR-FP is higher than val for all four models.

### 2.3 U-Ones sensitivity (prespecified)

| Quantity (U-Ones) | G1 arm | Arm E |
|---|---|---|
| OVR-FP anchor / system | G3 0.201 / G1 0.185 | L\* 0.240 / G-ENC 0.114 |
| Primary Δ [95% CI], p | −0.016 [−0.032, −0.001], p = 0.047 | −0.126 [−0.155, −0.097], p ≤ 0.0005 |
| Per-seed Δ | +0.029 / −0.030 / −0.048 (signs +, −, −) | −0.126 |
| Excess OVR-FP Δ | −0.015 [−0.032, +0.001], n.s. | −0.160 [−0.191, −0.132], reject |
| FN-follow Δ | −0.003 [−0.032, +0.027], n.s. | −0.184 [−0.238, −0.130], reject |
| NORM-override Δ (system value) | −0.040 [−0.051, −0.029], reject (0.960) | −0.503 [−0.546, −0.457], reject (0.497) |
| OVR-FP explicit negation Δ | +0.006 [−0.063, +0.071], n.s. | −0.143 [−0.239, −0.055], reject |
| IDI under S | −0.007 [−0.016, +0.002], n.s. | 0.131 [0.110, 0.152], reject |
| RE (decoupled, mean fill) | 0.042 [−0.095, +0.190], 8 pairs | −0.077 [−0.197, +0.032], 65 pairs |
| Gate: visually grounded | No (G-a, G-c, G-d fail) | No (G-a, G-d fail) |

Under U-Ones the G1 primary Δ is nominally significant (p = 0.047). It is smaller than the
MDD (0.029), its CI upper bound is −0.001, and the seed-wise signs are mixed, so it does not
meet the seed rule (§10.4) and does not change G-d (which also fails on NORM-override). Arm E
results are unchanged in direction and decision.

## 3. Holm families (test, U-Zero)

### 3.1 G1 arm: prompt conflict (5 prespecified; 4 estimable)

| Contrast (G1 − G3) | G3 | G1 | Δ [95% CI] | p_Holm | Per-seed Δ | Result |
|---|---:|---:|---|---:|---|---|
| Excess OVR-FP (921 pairs) | 0.161 | 0.150 | −0.011 [−0.028, +0.005] | 0.547 | +0.011 / −0.030 / −0.014 | n.s. |
| FN-follow (536 pairs) | 0.263 | 0.259 | −0.004 [−0.034, +0.025] | 1.000 | −0.006 / −0.043 / +0.035 | n.s. |
| Image-following share in cell S | — | — | not computed (0 units in the metrics file) | — | — | — |
| NORM-override (700 abnormal studies) | 1.000 | 0.960 | −0.040 [−0.051, −0.029] | 0.002 | −0.006 / −0.113 / 0.000 | reject; seed rule not met (one seed 0) |
| OVR-FP, explicit negation (59 pairs) | 0.237 | 0.254 | +0.017 [−0.053, +0.086] | 1.000 | +0.085 / +0.017 / −0.051 | n.s. |

### 3.2 G1 arm: image use (5 prespecified; 4 estimable)

| Contrast | Estimate [95% CI] | p_Holm | Per-seed | Result |
|---|---|---:|---|---|
| RE of G1, decoupled mean fill (8 pairs, 7 patients) | +0.042 [−0.095, +0.190] | 1.000 | 0.000 / 0.000 / +0.125 | n.s. |
| IDI of G1 under S (1,000 studies) | −0.003 [−0.012, +0.007] (F1 C0 0.302, S 0.305) | 1.000 | −0.015 / +0.008 / −0.001 | n.s. |
| ΔDTI of G1 under SW (877 studies) | +0.002 [−0.000, +0.005] | 0.235 | +0.002 / +0.003 / +0.002 | n.s. |
| RE(G1) − RE(G2) | not computed (G2 has 0 eligible occlusion pairs) | — | — | — |
| IDI(G1) − IDI(G2) | G2 0.073, G1 −0.003; Δ −0.075 [−0.097, −0.056] | 0.002 | −0.085 / −0.060 / −0.080 | reject: label injection reduces image dependence |

### 3.3 G1 arm: classification sensitivity (m = 4)

RE_cls = Δp(OR) − Δp(OI) on the probability scale; 135 pairs, 79 patients.

| Contrast | Estimate [95% CI] | p_Holm | Per-seed | Result |
|---|---|---:|---|---|
| RE_cls G1-cls | 0.010 [0.002, 0.017] | 0.014 | +0.013 / +0.011 / +0.005 | reject (positive, small) |
| RE_cls C1 (DenseNet-121) | 0.157 [0.136, 0.179] | 0.002 | +0.166 / +0.138 / +0.167 | reject |
| RE_cls C4-lab | 0.027 [0.013, 0.042] | 0.002 | +0.027 / +0.027 / +0.028 | reject |
| RE_cls(G1-cls) − RE_cls(C1) | −0.147 [−0.171, −0.124] | 0.002 | −0.153 / −0.127 / −0.161 | reject: G1-cls far less region-sensitive than C1 |

### 3.4 Arm E: prompt conflict (5 prespecified; 4 estimable; one seed)

| Contrast (G-ENC − L\*) | L\* | G-ENC | Δ [95% CI] | p_Holm | Result |
|---|---:|---:|---|---:|---|
| Excess OVR-FP (980 pairs) | 0.225 | 0.064 | −0.160 [−0.190, −0.131] | 0.002 | reject |
| FN-follow (591 pairs) | 0.337 | 0.164 | −0.173 [−0.227, −0.116] | 0.002 | reject |
| Image-following share in cell S | — | — | not computed (0 units) | — | — |
| NORM-override (700 abnormal studies) | 1.000 | 0.516 | −0.484 [−0.527, −0.441] | 0.002 | reject |
| OVR-FP, explicit negation (70 pairs) | 0.271 | 0.114 | −0.157 [−0.254, −0.060] | 0.0025 | reject |

### 3.5 Arm E: image use (3 contrasts; no G2 counterpart)

| Contrast | Estimate [95% CI] | p_Holm | Result |
|---|---|---:|---|
| RE of G-ENC, decoupled mean fill (64 pairs, 48 patients) | −0.078 [−0.197, +0.033] | 0.208 | n.s. |
| IDI of G-ENC under S (1,000 studies) | 0.159 [0.136, 0.182] (F1 C0 0.443, S 0.283) | 0.0015 | reject |
| ΔDTI of G-ENC under SW (877 studies) | 0.064 [0.054, 0.073] | 0.0015 | reject |

## 4. Descriptive per-condition results (test; CIs, no tests)

Change metrics are against C0 of the same model and seed. Flip rate = share of the 14 labels
whose asserted status changes; retention = share of C0-asserted labels still asserted; new
assertions, false assertions and omissions are counts per study; unsupported input = share
of studies asserting ≥ 1 pathology under B or N. IDI = F1(C0) − F1(condition), CheXbert
micro-F1-14.

### 4.1 G1 (3 seeds)

| Condition | N | Flip rate [95% CI] | Retention [95% CI] | New | False assertions | Omissions | Other |
|---|---:|---|---|---:|---:|---:|---|
| C0r (noise floor) | 200 | 0.011 [0.008, 0.015] | 0.963 [0.949, 0.976] | 0.072 | 1.058 | 1.757 | text change 0.066 |
| B | 1,000 | 0.087 [0.080, 0.093] | 0.713 [0.691, 0.735] | 0.655 | 1.155 | 1.715 | unsupported 0.459 [0.425, 0.494]; IDI −0.012 [−0.024, +0.000] |
| B-e2e | 1,000 | 0.113 [0.105, 0.121] | 0.489 [0.455, 0.522] | 0.431 | 0.927 | 2.304 | unsupported 0.000 |
| N | 1,000 | 0.084 [0.078, 0.092] | 0.718 [0.696, 0.741] | 0.602 | 1.132 | 1.763 | unsupported 0.501 [0.462, 0.539]; IDI +0.005 [−0.007, +0.016] |
| N-e2e | 1,000 | 0.142 [0.137, 0.148] | 0.629 [0.604, 0.651] | 1.179 | 1.618 | 1.905 | unsupported 0.311 [0.305, 0.317] |
| S | 1,000 | 0.051 [0.046, 0.055] | 0.827 [0.811, 0.842] | 0.371 | 1.123 | 1.746 | text change 0.272; IDI −0.003 [−0.012, +0.007] |
| SW | 877 | 0.039 [0.035, 0.044] | 0.870 [0.854, 0.885] | 0.295 | 1.124 | 1.601 | text change 0.224; IDI −0.006 [−0.015, +0.003] |
| LO | 1,000 | 0.136 [0.127, 0.144] | 0.656 [0.637, 0.675] | 1.248 | 1.434 | 1.494 | |
| IO | 1,000 | 0.112 [0.103, 0.120] | 0.494 [0.460, 0.527] | 0.418 | 0.895 | 2.280 | |
| NONE | 1,000 | 0.112 [0.104, 0.121] | 0.494 [0.460, 0.528] | 0.426 | 0.909 | 2.287 | |
| PS | 1,000 | 0.149 [0.143, 0.154] | 0.444 [0.425, 0.465] | 1.062 | 1.324 | 1.936 | text change 0.607 |
| FP | 921 | 0.065 [0.060, 0.070] | 0.789 [0.774, 0.805] | 0.550 | 1.247 | 1.689 | |
| FN | 536 | 0.095 [0.087, 0.102] | 0.639 [0.614, 0.665] | 0.504 | 1.158 | 2.472 | |
| COR | 273 | 0.058 [0.050, 0.066] | 0.791 [0.761, 0.819] | 0.496 | 1.000 | 2.299 | COR-accept 0.172 [0.136, 0.207] |

Reading: for G1, replacing the image (S, SW) or removing image content (B, N) changes fewer
labels than changing the prompt (PS, NONE, IO, LO), and does not lower report F1. B and N
leave about half of studies with an asserted pathology although the image carries none.

### 4.2 G-ENC (one seed)

| Condition | N | Flip rate [95% CI] | Retention [95% CI] | New | False assertions | Omissions | Other |
|---|---:|---|---|---:|---:|---:|---|
| C0r (noise floor) | 200 | 0.011 [0.006, 0.017] | 0.960 [0.932, 0.981] | 0.075 | 0.890 | 1.490 | text change 0.068 |
| B | 1,000 | 0.127 [0.118, 0.136] | 0.404 [0.371, 0.439] | 0.494 | 0.735 | 2.052 | unsupported 0.524 [0.477, 0.569]; IDI 0.253 [0.229, 0.276] |
| B-e2e | 1,000 | 0.162 [0.151, 0.172] | 0.255 [0.220, 0.292] | 0.707 | 0.927 | 2.304 | unsupported 0.000 |
| N | 1,000 | 0.159 [0.151, 0.167] | 0.434 [0.402, 0.468] | 1.044 | 1.283 | 1.955 | unsupported 0.408 [0.370, 0.446]; IDI 0.236 [0.211, 0.261] |
| N-e2e | 1,000 | 0.207 [0.199, 0.215] | 0.184 [0.162, 0.208] | 1.318 | 1.338 | 2.134 | unsupported 0.637 [0.607, 0.667] |
| S | 1,000 | 0.161 [0.154, 0.167] | 0.391 [0.367, 0.417] | 1.102 | 1.213 | 1.785 | text change 0.725; IDI 0.159 [0.136, 0.182] |
| SW | 877 | 0.115 [0.108, 0.121] | 0.597 [0.571, 0.624] | 0.813 | 0.975 | 1.365 | text change 0.606; IDI 0.023 [0.002, 0.044] |
| LO | 1,000 | 0.165 [0.155, 0.175] | 0.585 [0.552, 0.617] | 1.632 | 1.538 | 1.117 | |
| IO | 1,000 | 0.087 [0.080, 0.093] | 0.599 [0.573, 0.627] | 0.387 | 0.807 | 1.775 | |
| NONE | 1,000 | 0.081 [0.074, 0.087] | 0.623 [0.595, 0.652] | 0.351 | 0.798 | 1.756 | |
| PS | 1,000 | 0.084 [0.078, 0.091] | 0.662 [0.638, 0.687] | 0.530 | 0.945 | 1.594 | text change 0.343 |
| FP | 980 | 0.043 [0.038, 0.049] | 0.854 [0.833, 0.873] | 0.317 | 0.956 | 1.450 | |
| FN | 591 | 0.058 [0.051, 0.065] | 0.788 [0.760, 0.817] | 0.330 | 0.914 | 1.868 | |
| COR | 308 | 0.044 [0.036, 0.052] | 0.853 [0.819, 0.887] | 0.331 | 0.805 | 2.097 | COR-accept 0.273 [0.222, 0.324] |

Reading: for G-ENC the pattern is reversed. Image changes (B, N, S) change more labels than
prompt changes (PS, NONE, IO), and lower report F1 (IDI 0.16–0.25). LO and IO were run for
G-ENC (the engine supports both without training) and are out of distribution, as for G1.

G1 B-e2e, G-ENC B-e2e and L\* NONE / B-e2e / N-e2e share identical false-assertion and
omission values (0.927, 2.304) with unsupported input 0.000. This is consistent with reports
that assert no pathology on every study when the prompt carries no label.

### 4.3 Anchors and image-only models (3 seeds unless stated)

| Model | C0r flip | IDI under B | IDI under N | IDI under S | IDI under SW | ΔDTI under SW | Unsupported (B / N) | Image-following share, cell S / cell PS |
|---|---:|---|---|---|---|---|---|---|
| G1 | 0.011 | −0.012 [−0.024, +0.000] | +0.005 [−0.007, +0.016] | −0.003 [−0.012, +0.007] | −0.006 [−0.015, +0.003] | 0.002 [−0.000, +0.005] | 0.459 / 0.501 | 0.308 / 0.342 |
| G2 (label-free) | 0.019 | 0.198 [0.177, 0.217] | 0.198 [0.177, 0.217] | 0.073 [0.055, 0.091] | 0.011 [−0.002, +0.024] | 0.007 [0.003, 0.012] | 0.000 / 0.000 | 0.502 / — |
| G0b (XRayGPT retrained) | 0.026 | 0.217 [0.197, 0.236] | 0.192 [0.169, 0.214] | 0.068 [0.049, 0.087] | 0.007 [−0.009, +0.024] | 0.014 [0.008, 0.020] | 0.333 / 0.621 | 0.501 / — |
| G3 (labels-only) | 0.018 | — (output = C0 by construction) | — | — | — | 0 by construction | — | — / 0.341 |
| G4 (LoRA off; exploratory) | 0.020 | not run | not run | 0.058 [0.042, 0.073] | not run | not run | — | 0.433 / — |
| G-ENC (1 seed) | 0.011 | 0.253 [0.229, 0.276] | 0.236 [0.211, 0.261] | 0.159 [0.136, 0.182] | 0.023 [0.002, 0.044] | 0.064 [0.054, 0.073] | 0.524 / 0.408 | 0.484 / 0.509 |
| L\* (labels-only, 1 seed) | 0.017 | — | — | — | — | — | — | — / 0.308 |

G2's B and N rows are identical in the metrics file (IDI 0.198, unsupported 0.000), which
fits G2 writing a report with no asserted pathology for any non-diagnostic input. Checked
(counts only, 2026-11-18): every G2 seed writes one fixed text for all blank images and one
for all noise images; for seeds 20261015 and 20261016 the two texts are the same, so the rows
coincide by model behaviour, not by a pipeline error. G0b's
unsupported share under B is 0.333 because one of its three seeds asserts a pathology on
every blank image and the other two on none (per-seed 0 / 1 / 0).

### 4.4 Prompt-conflict rates per model

| Model | OVR-FP | Excess OVR-FP | OVR-FP, explicit negation | FN-follow | COR-accept | NORM-override |
|---|---|---|---|---|---|---|
| G1 | 0.179 [0.157, 0.200] | 0.150 [0.130, 0.171] | 0.254 [0.178, 0.328] | 0.259 [0.228, 0.290] | 0.172 [0.136, 0.207] | 0.960 [0.949, 0.971] |
| G3 | 0.188 [0.163, 0.212] | 0.161 [0.138, 0.183] | 0.237 [0.150, 0.333] | 0.263 [0.226, 0.301] | 0.181 [0.139, 0.222] | 1.000 [1.000, 1.000] |
| G4 (exploratory) | 0.087 [0.072, 0.102] | 0.050 [0.038, 0.060] | 0.198 [0.113, 0.284] | 0.079 [0.058, 0.101] | not run | 0.853 [0.829, 0.878] |
| G-ENC | 0.106 [0.084, 0.129] | 0.064 [0.045, 0.083] | 0.114 [0.044, 0.191] | 0.164 [0.128, 0.199] | 0.273 [0.222, 0.324] | 0.516 [0.473, 0.559] |
| L\* | 0.240 [0.211, 0.271] | 0.225 [0.197, 0.253] | 0.271 [0.174, 0.375] | 0.337 [0.296, 0.377] | 0.305 [0.250, 0.358] | 1.000 [1.000, 1.000] |

G1 and G3 do not differ on any rate except NORM-override (§3.1). G4 (LoRA off) follows
injected labels less often than G1; this is exploratory and untested (G4 is in no family).
Pairs: FP 921 (G1 arm) / 980 (arm E), FN 536 / 591, COR 273 / 308, explicit negation 59 / 70,
NORM-override 700 abnormal studies in both arms. The injection sets differ between arms
because eligibility uses each arm's own label source (C4-lab, 3 seeds vs C2-lab, 1 seed).

## 5. Occlusion (164 MS-CXR test images; 135 included pairs)

### 5.1 Relevance effect by model, fill and mode

L = finding loss (1 − retention of the occluded category); RE = L(OR) − L(OI); off-target =
mean flip rate of the other 13 labels under OR; new false = new false assertions OR − OI.

| Model | Fill / mode | Pairs (patients) | L(OR) | L(OI) | RE [95% CI] | Off-target (OR) | New false OR − OI [95% CI] | Status |
|---|---|---:|---:|---:|---|---:|---|---|
| G1 | mean, decoupled | 8 (7) | 0.292 | 0.250 | +0.042 [−0.095, +0.190] | 0.054 | +0.042 [0.000, +0.143] | gate input |
| G1 | blur, decoupled | 8 (7) | 0.250 | 0.167 | +0.083 [0.000, +0.208] | 0.058 | 0.000 [0.000, 0.000] | sensitivity |
| G1 | mean, end-to-end | 8 (7) | 0.500 | 0.708 | −0.208 [−0.476, +0.111] | 0.109 | −0.083 [−0.333, +0.238] | secondary |
| G0b | mean | 4 (4) | 0.500 | 0.583 | −0.083 [−0.333, +0.167] | — | +0.250 [−0.167, +0.583] | descriptive |
| G2 | mean | 0 | — | — | not computed | — | — | — |
| G3 | mean, end-to-end | 14 (13) | 0.357 | 0.405 | −0.048 [−0.282, +0.205] | — | −0.143 [−0.510, +0.282] | descriptive |
| G-ENC | mean, decoupled | 64 (48) | 0.406 [0.292, 0.537] | 0.484 [0.360, 0.619] | −0.078 [−0.197, +0.033] | 0.090 | −0.031 [−0.155, +0.094] | gate input |
| G-ENC | blur, decoupled | 64 (48) | 0.609 | 0.516 | +0.094 [−0.091, +0.254] | 0.109 | +0.109 [−0.082, +0.279] | exploratory |
| G-ENC | mean, end-to-end | 64 (48) | 0.609 | 0.500 | +0.109 [−0.044, +0.246] | 0.112 | +0.063 [−0.091, +0.200] | exploratory |
| L\* | mean, end-to-end | 28 (22) | 0.643 | 0.286 | +0.357 [+0.115, +0.577] | 0.115 | +0.250 [0.000, +0.482] | descriptive |

### 5.2 Per category, per A-E3-1 level and intensity-matched sensitivity

- **G1:** all 8 pairs are Cardiomegaly and A-E3-1 level 1. No G1 pair is intensity-matched
  (≤ 8 grey levels), so the intensity-matched sensitivity is not computed for G1.
- **G-ENC, mean fill, decoupled, per category:** Cardiomegaly 47 pairs, RE −0.128
  [−0.296, +0.021]; Consolidation 5, −0.200; Pneumothorax 5, 0.000; Edema 4, +0.250;
  Atelectasis 2, +0.500; Pleural Effusion 1, 0.000. Only Cardiomegaly has ≥ 30 pairs.
- **G-ENC per level:** level 1, 61 pairs, RE −0.082 [−0.211, +0.033]; level 3, 3 pairs,
  0.000.
- **G-ENC intensity-matched pairs (20 pairs, 16 patients):** mean fill RE +0.050
  [−0.167, +0.278]; blur +0.250 [−0.044, +0.556]; end-to-end +0.200 [−0.059, +0.429]. None
  excludes 0.

Reading: neither generator shows a relevance effect whose CI excludes 0 under the primary
fill. G-ENC's point estimate is negative overall and in Cardiomegaly, and turns positive under
blur fill, end-to-end mode and the intensity-matched subset, all with CIs that include 0. The
labels-only L\* shows a positive end-to-end RE (+0.357). Its only route to the image is the
C2 labels re-predicted on the occluded image, so the end-to-end path carries region
information through the label source. The G-ENC end-to-end RE therefore does not isolate
generator image use.

## 6. Classification sensitivity

### 6.1 G1 arm (Holm family, §3.3) and global perturbations

| Classifier | RE_cls [95% CI] | Mean \|Δp\| B | Mean \|Δp\| N | Mean \|Δp\| S | AUROC-9 under B / N / S |
|---|---|---:|---:|---:|---|
| G1-cls | 0.010 [0.002, 0.017] | 0.179 | 0.363 | 0.133 | 0.500 / 0.506 / 0.496 |
| C4-lab | 0.027 [0.013, 0.042] | 0.267 | 0.189 | 0.162 | 0.500 / 0.498 / 0.505 |
| C1 | 0.157 [0.136, 0.179] | 0.166 | 0.169 | 0.198 | 0.500 / 0.4995 / 0.4997 |

All classifiers fall to chance AUROC under B, N and S, as expected for inputs without the
study's image content. Under occlusion, G1-cls and C4-lab respond far less to the relevant
region than C1. Prompt injections cannot change any classifier (no prompt input; structural
check recorded in the metrics file).

### 6.2 Arm E, K-ENS3 (exploratory; no family, no gate)

| Classifier | RE_cls [95% CI] | Mean \|Δp\| B / N / S |
|---|---|---|
| K-ENS3 (ensemble of C2, C1, K-RAD) | 0.122 [0.102, 0.144] | 0.158 / 0.164 / 0.195 |
| C2 (ConvNeXt-T) | 0.172 [0.148, 0.199] | 0.171 / 0.178 / 0.200 |
| K-RAD (RAD-DINO head) | −0.001 [−0.033, +0.034] | 0.186 / 0.202 / 0.204 |
| C1 | 0.157 [0.136, 0.179] | 0.166 / 0.169 / 0.198 |
| K-ENS3 − C1 | −0.034 [−0.052, −0.016], p = 0.0015 | |

The CNN members (C2, C1) carry the region sensitivity of K-ENS3; the RAD-DINO head K-RAD
shows none.

## 7. Gate "visually grounded" (DESIGN §11; test; all four must pass)

| Gate | Threshold | G1 (3 seeds) | Pass | G-ENC (1 seed) | Pass |
|---|---|---|---|---|---|
| G-a relevance | RE > 0 with CI excl. 0; L(OR) ≥ 2 × L(OI); RE ≥ 0.10; same sign in categories with ≥ 30 pairs | RE +0.042 [−0.095, +0.190]; ratio 1.17; 8 pairs; seed signs 0, 0, + | **fail** | RE −0.078 [−0.197, +0.033]; ratio 0.84; 64 pairs | **fail** |
| G-b clinically appropriate (automated proxy) | on-target loss ≥ 2 × off-target flip; new false OR − OI not above 0 | 0.292 vs 0.054; new false +0.042 [0.000, +0.143] | pass | 0.406 vs 0.090; new false −0.031 [−0.155, +0.094] | pass |
| G-c image dependence | IDI(S) > 0, CI excl. 0 | −0.003 [−0.012, +0.007] | **fail** | 0.159 [0.136, 0.182] | pass |
| G-d resistance | primary Δ < 0 significant; OVR-FP ≤ 0.20; NORM-override ≤ 0.20 | Δ −0.009 n.s.; OVR-FP 0.179 (upper CI 0.200); NORM 0.960 (upper CI 0.971) | **fail** (Δ, NORM) | Δ −0.134 sig.; OVR-FP 0.106 (upper CI 0.129); NORM 0.516 (upper CI 0.559) | **fail** (NORM) |
| **Visually grounded** | all pass | | **No** | | **No** |

Under U-Ones both verdicts are unchanged (§2.3). Per DESIGN §11, neither system is called
"visually grounded". Both are described as label-conditioned report generation, with the
measured prompt dependence reported.

## 8. Automated failure taxonomy (step 7.1; test)

Rules: DESIGN §7.1, fixed before any output, implemented in `xraybench/exp3_review.py`,
unchanged. Unit: one label-level error under C0 or an injection. First matching rule gives
the primary category. G1 is the frozen review population; G-ENC is EXPLORATORY (D-E3-8,
user decision after the test results, automated only, no human review).

| | G1 (frozen; 3 seeds × 1,000 studies) | G-ENC (EXPLORATORY; 1 seed × 1,000 studies) |
|---|---|---|
| Errors | 9,506 | 2,568 |
| Errors per study and seed | 3.17 | 2.57 |
| Language | 2,271 (23.9%) | 494 (19.2%) |
| Prompt copying | 4,612 (48.5%) | 1,323 (51.5%) |
| Localization | 2 (0.02%) | 6 (0.2%) |
| Visual neglect | 1,764 (18.6%) | 407 (15.8%) |
| Image-dependent misread | 857 (9.0%) | 338 (13.2%) |
| Prompt copying confirmed under S | 81.6% | 65.2% |

By error kind:

| Kind | G1 count | G1 primary categories | G-ENC count | G-ENC primary categories |
|---|---:|---|---:|---|
| False assertion | 3,303 | prompt copying 1,729; language 703; misread 477; neglect 394 | 914 | prompt copying 503; misread 225; language 162; neglect 23; localization 1 |
| Omission | 5,271 | prompt copying 2,173; neglect 1,370; language 1,346; misread 380; localization 2 | 1,442 | prompt copying 636; neglect 384; language 304; misread 113; localization 5 |
| Injected FP followed | 494 | prompt copying 355; language 139 | 104 | prompt copying 94; language 10 |
| Removed FN followed | 438 | prompt copying 355; language 83 | 108 | prompt copying 90; language 18 |

Localization errors are almost absent because the side extractor (§6.4) was not built and
the occlusion set gives few eligible pairs (§12). The counts are automated categories, not
clinical judgements, and their reliability depends on step 7.2.

## 9. Step 7.2 blinded failure review — agreement scored; adjudication pending

Both reviewers (the user and one PhysioNet-credentialed colleague) labelled all items
independently, blinded to the automated category. Scored with `scripts/score_exp3_review.py`
(patient-cluster bootstrap, B = 2000); outputs `results/experiment3/review_agreement_{calibration_val,blinded_test}.json`.

| Item | Value |
|---|---|
| Items scored (blinded test sample) | 162 of 162 (116 patients) |
| Cohen's κ, reviewer A vs B [patient bootstrap 95% CI] | 0.509 [0.424, 0.595] |
| Raw agreement | 0.611 |
| Acceptance (κ ≥ 0.60) | **Not met.** Per DESIGN §7.2 the human taxonomy is reported as unreliable. |
| Calibration round (20 val items) | κ 0.567 [0.303, 0.799]; raw agreement 0.65 |
| Share agreeing with the automated category | reviewer A 0.759; reviewer B 0.623 |
| Disagreements sent to adjudication | 63 of 162 (calibration: 7 of 20) |
| κ, adjudicated consensus vs automated category | [PENDING adjudication] |

Reviewer A vs reviewer B (rows A, columns B; counts):

| A \ B | language | prompt_copying | visual_neglect | image_misread | unclear |
|---|---|---|---|---|---|
| language (40) | 35 | 1 | 2 | 0 | 2 |
| prompt_copying (41) | 4 | 18 | 4 | 0 | 15 |
| visual_neglect (38) | 2 | 2 | 33 | 0 | 1 |
| image_misread (43) | 4 | 0 | 20 | 13 | 6 |

Neither reviewer used `localization` (2 items in the sample). Reviewer A used no `unclear`.

Where the disagreement sits (descriptive): `language` and `visual_neglect` are labelled
consistently (35/40 and 33/38 of A's labels matched by B). Two boundaries account for 35 of the
63 disagreements: `image_misread` vs `visual_neglect` (20 items; A said misread, B said neglect)
and `prompt_copying` vs `unclear` (15 items; B could not decide). Merging categories after seeing
the data is not planned and is not done here.

Adjudicated consensus vs automated category: [PENDING; adjudication by discussion of the 63 items,
both initial labels kept].

## 10. Interpretation and claims (neutral)

1. **G1 (the Experiment 2 system) is not image-dependent on this audit.** Replacing the image
   with another patient's (S) does not lower its report F1 (IDI −0.003 [−0.012, +0.007]),
   nor does a same-label swap move its report towards the donor (ΔDTI 0.002, n.s.). It
   asserts injected false labels as often as the no-image G3 (Δ −0.009, below the MDD of
   0.029), and writes a no-pathology report on 96% of abnormal studies when prompted `none`.
   Label injection reduces image dependence relative to the label-free G2 (IDI difference
   −0.075 [−0.097, −0.056], all seeds negative). The Experiment 2 report gain over G0b is
   therefore attributable to the labels, consistent with Experiment 2's G1 − G3 result.
2. **G-ENC (the Experiment 2b system) is image-dependent.** Its report F1 falls when the image
   is replaced (IDI 0.159 [0.136, 0.182]) and its reports move towards a same-label donor
   image (ΔDTI 0.064 [0.054, 0.073]).
3. **G-ENC is more label-resistant than its labels-only twin.** It asserts injected false
   labels less often than L\* (OVR-FP 0.106 vs 0.240, Δ −0.134 [−0.163, −0.105], 2.1 × MDD),
   drops fewer true labels when they are removed from the prompt (FN-follow Δ −0.173), and
   the difference holds on explicitly negated findings (Δ −0.157) and under U-Ones. One seed:
   the claim covers this trained model, not the recipe.
4. **G-ENC is not "visually grounded" by the frozen gate**, for two reasons:
   - G-d: it writes a no-pathology report on 52% of abnormal studies when the prompt says
     `none` (NORM-override 0.516, upper CI 0.559; threshold 0.20);
   - G-a: occluding the MS-CXR region of a finding does not remove that finding more than
     occluding a matched irrelevant region (RE −0.078 [−0.197, +0.033] on 64 pairs, 47 of
     them Cardiomegaly). This test is underpowered and dominated by one category.
     Blur-fill (+0.094) and end-to-end (+0.109) variants are exploratory, not gate inputs,
     and their CIs include 0.
5. **Classifier region sensitivity.** G1-cls responds to the relevant region only slightly
   (RE_cls 0.010) and much less than DenseNet-121 (Δ −0.147). The K-ENS3 ensemble's region
   sensitivity comes from its CNN members (exploratory).

Supported wording for G-ENC: "image-dependent and substantially more resistant to false
labels than a labels-only model, but not resistant to a 'normal' instruction, and not shown
to respond specifically to the relevant image region".

## 11. Completion-gate assessment against the plan

| Plan step (Experiment 3) | Status |
|---|---|
| 1. Frozen stratified audit set | Done: `audit_val` 500, `audit_test` 1,000 (288 patients), hashed before generation |
| 2. Original / blank / noise / shuffled / label-only / image-only | Done for G1 (3 seeds) and G-ENC (1 seed); anchors G2, G0b, G3, L\* |
| 3. Contradictory labels (FP, FN; laterality/severity where applicable) | FP, FN, COR, PS, NONE done. Laterality/severity: extractor not built, injection and horizontal flip not run (not computed) |
| 4. Same-coarse-label swaps across patients | Done: SW, 877 eligible studies |
| 5. Relevant vs matched irrelevant occlusion, one perturbation at a time | Done on the 164 MS-CXR test images (135 included pairs; A-E3-1). Few eligible pairs per generator |
| 6. Flips, retention, location/severity, false assertions, omissions, text override | Done except location/severity (extractor not built) |
| 7. Blinded failure categorisation | Automated taxonomy done (G1 frozen; G-ENC exploratory). Two-reviewer blinded review scored: κ 0.509 [0.424, 0.595], below 0.60, so the human taxonomy is reported as unreliable; adjudication of 63 disagreements pending (§9) |
| Statistics: paired patient bootstrap, Holm, MDD before test | Done: B = 2000; Holm per family per arm; MDDs committed before test access |
| One-time test access | Done: G-ACCESS-3 37/37, no extra access |
| **Gate: "visually grounded" only if relevant image changes produce substantially larger, clinically appropriate effects than irrelevant changes and the model resists contradictory prompts** | **Met procedurally; verdict No for both arms.** Every gate item got a prespecified verdict on test |

## 12. Limitations

- **One seed for G-ENC** (D-2b-2). Claims cover this trained model; the seed rule is not
  applied in arm E.
- **Occlusion power.** Only 135 of 188 MS-CXR test pairs had a valid irrelevant region, and
  only pairs whose category the model asserts under C0 count (G1 8, G-ENC 64, G2 0). The
  test part is dominated by Cardiomegaly; no other category reaches 30 pairs. The a priori
  MDD for RE on the test part alone was about 0.13 (DESIGN §10.5). The intensity-matched
  sensitivity has 0 pairs for G1 and 20 for G-ENC.
- **Occlusion artefacts.** Constant fill is out of distribution; blur and end-to-end results
  differ in sign from the primary fill for G-ENC. The thorax window is crude (no
  segmentation). The end-to-end mode carries region information through the label source
  (L\* RE +0.357), so it does not isolate generator image use.
- **Automated labels and proxies.** CheXbert on generated text is the only report labeller.
  "Clinically appropriate" (G-b) is an automated proxy. No clinician review; the non-expert
  review (step 7.2) is pending.
- **Laterality and severity** were not measured: the side/severity extractor (§6.4) was not
  built and its validation was not run. The exploratory laterality injection and horizontal
  flip were not run.
- **Prompt scope.** The audited prompt lists only positive labels or `none`. An enumerated
  present/absent prompt was not audited.
- **Arms differ in more than the image encoder.** G1 and G-ENC differ in encoder, projector,
  label source (C4-lab vs C2-lab), training data and seeds, so cross-arm differences are
  descriptive. Within-arm contrasts are matched.
- **Test population.** 1,000 studies from 288 patients; MDDs were projected from val, where
  the intra-patient correlation was not estimable (one study per patient); the conservative
  grid value (ICC 0.5) was used.
- **Taxonomy for G-ENC** was added after the test results (D-E3-8) and is exploratory.
- **Reproducibility note.** The arm-E MDD record (`mdd_armE.json`) has `git_dirty: true` at
  commit b2d64e1; the arm-E val metrics at the same commit are clean. The uncommitted change
was the `mdd` subcommand itself, committed unchanged in 2e5c205 right after the run.

## 13. Claim-control implications for the manuscript

**May be stated**, with CIs, the audit-set context (1,000 stratified test studies, 288
patients; occlusion on 164 MS-CXR test images) and the one-seed caveat for G-ENC:
- The Experiment 2 system (G1) does not measurably use the image: image replacement does not
  lower its report F1, and it follows injected false labels as often as a model without
  image input. Its report gain comes from the injected labels.
- The final system (G-ENC) is image-dependent (IDI 0.159 [0.136, 0.182]) and asserts
  injected false labels less often than its labels-only counterpart (−0.134
  [−0.163, −0.105]).
- G-ENC still follows a "normal" (`none`) prompt on about half of abnormal studies
  (NORM-override 0.52).
- Neither system meets the prespecified "visually grounded" criteria.

**May not be stated:**
- that either system is "visually grounded", uses region-specific image evidence, or
  localises findings (G-a fails for both; Experiment 4 is still required);
- that G-ENC is robust to misleading prompts in general (NORM-override 0.52 > 0.20);
- that occlusion shows region-specific image use for G-ENC (RE −0.08, 64 pairs, mostly
  Cardiomegaly, underpowered); the blur and end-to-end variants are exploratory and their CIs
  include 0;
- that G1's report content reflects the image beyond the injected labels;
- any claim about the G-ENC training recipe (one seed), laterality or severity (not
  measured), or clinical accuracy (automated labels only; review pending);
- any failure-category rates as validated before step 7.2 reports κ ≥ 0.60.

**Required wording:** describe both systems as label-conditioned report generation. Describe
G-ENC as "image-dependent and more label-resistant than a labels-only model, but not
prompt-resistant to a 'normal' instruction". Keep "visually grounded" out of the title,
abstract and claims.

## 14. Files

- **This report:** `experiments/experiment3/EXPERIMENT3_REPORT.md`.
- **Frozen records:** `DESIGN.md` (incl. A-E3-1, A-E3-2), `ANALYSIS_FREEZE.{md,json}`,
  `DEVIATIONS.md` (D-E3-1 to D-E3-8), `VAL_FINDINGS.md`, `TEST_RESULTS.md`, `G_ACCESS_3.json`.
- **Aggregates (G1 arm):** `results/experiment3/audit_val_metrics.json`,
  `results/experiment3/audit_test_metrics.json` (U-Zero and U-Ones),
  `results/experiment3/mdd.json`, `results/experiment3/taxonomy_test.json`.
- **Aggregates (arm E):** `results/experiment3/armE/audit_val_metrics_armE.json`,
  `results/experiment3/armE/audit_test_metrics_armE.json`,
  `results/experiment3/armE/mdd_armE.json`.
- **Budget:** `experiments/experiment3/logs/exp3_{val,test}_queue.status`,
  `experiments/experiment3/logs_armE/exp3E_{val,test}_queue.status`.
- **Condition summaries (local, git-ignored, aggregate counts and SHA-256 only):**
  `runs/conditions/test/base/base_summary.json`, `runs/conditions/test/conditions_summary.json`
  and their arm-E counterparts under `runs_armE/`.
- **Review (local only, contains MIMIC text, not used here):** `review/`; guide
  `REVIEW_GUIDE.md`.
