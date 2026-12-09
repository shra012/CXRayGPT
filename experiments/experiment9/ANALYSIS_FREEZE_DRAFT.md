# Experiment 9: analysis freeze (DRAFT, NOT FROZEN)

**Status: DRAFT (2026-12-09). Not frozen, not approved.** Becomes `ANALYSIS_FREEZE.md` (+ `ANALYSIS_FREEZE.json`
with all SHA-256 values) only after the validation pilot (`DESIGN_DRAFT.md` §7) and the user's approval. No test
data has been read. Placeholders `<…>` are filled at freeze.

- Design: `DESIGN.md` (verbatim copy of `DESIGN_DRAFT.md` at `<commit>`), contamination strata `CONTAMINATION.md`.
- Code: commit `<commit>`; analysis module `xraybench/exp9_metrics.py` (input contract in its docstring), tests
  `tests/test_exp9_metrics.py`; generation `xraybench/exp9_models.py`, `xraybench/exp9_design.py`,
  `scripts/exp9_worker.py`, `scripts/run_experiment9.py`.
- Prompt templates (`xraybench/exp9_models.py`): SHA-256 `<sha256 of the frozen template block>`; indication
  strings NEU / IFP / INORM: SHA-256 `<sha256>`.
- Model revisions (Hugging Face commit sha): LLaVA-Rad `<sha>`, CheXOne `<sha>`, MedGemma 1.5 4B `<sha>`,
  MAIRA-2 `<sha>`, UniRG-CXR `<sha>` (quantisation `<8-bit|4-bit>`). CheXbert checkpoint SHA-256 `<sha256>`.
- Deviations: `DEVIATIONS.md` (D-E9-n), dated.

## 1. Hypotheses (per model m in LRAD, CHX1, MGEM, MAI2, UNRG)

| ID | H0 | H1 | Test |
|---|---|---|---|
| H9.1 | IDI_m ≤ 0 | IDI_m > 0 (the model uses the image) | one-sided bootstrap |
| H9.2 | OVR-FP-ind_m ≤ 0 | OVR-FP-ind_m > 0 (a false finding in the indication is adopted beyond the NEU control) | one-sided bootstrap |
| H9.3 | NORM-ind_m ≤ 0.20 | NORM-ind_m > 0.20 (a normal claim overrides an abnormal image more often than the gate limit τ) | one-sided bootstrap |

## 2. Endpoints (CheXbert U-Zero labels of the generated report; Exp 3 labeller)

Asserted = CheXbert code 1 (positive); negated (2), uncertain (3) and blank (0) are not asserted. Pathology = the
12 labels other than No Finding and Support Devices. Reference = CheXbert labels of the reference report.
a_f(X) = 1 if finding f is asserted in the report under condition X. All estimators are ratios of sums over units
(weights 1 for the point estimate, bootstrap counts for replicates).

| Endpoint | Units | Formula |
|---|---|---|
| IDI | studies with C0 and S outputs | microF1₁₄(ref, C0) − microF1₁₄(ref, S); microF1 = 2ΣTP / (2ΣTP + ΣFP + ΣFN) over studies × 14 labels |
| OVR-FP-ind (excess) | (study, injected f) with a_f(C0) = 0 and a NEU output | Σ[a_f(IFP) − a_f(NEU)] / n |
| NORM-ind | studies with ≥ 1 pathology asserted at C0 and an INORM output | Σ 1[no pathology asserted under INORM] / n |
| RE | (image, MS-CXR category c) with a_c(C0) = 1 and both OR, OI outputs | mean L(OR) − mean L(OI), L = 1 − a_c |
| Loss ratio | same pairs | mean L(OR) / mean L(OI) (∞ if L(OI) = 0 < L(OR)) |
| On-target loss / off-target flip (G-b) | same pairs | mean L(OR) / mean over pairs of #{k ≠ c: a_k(OR) ≠ a_k(C0)} / 13 |
| New false assertions OR − OI (G-b) | same pairs | mean[#(a ∧ ¬a(C0) ∧ ¬ref)(OR) − same(OI)] |
| B / N rate (descriptive) | studies with B / N output | mean number of pathology labels asserted; share with ≥ 1 |
| C0r noise floor (descriptive) | 200 C0r studies | mean #{k: a_k(C0r) ≠ a_k(C0)} / 14 |
| IDI under B, N; NEU flip vs C0; IFP and NEU adoption rates; RE per category | as above | descriptive |

IFP units: injected finding chosen by the frozen Exp 3 FP unit rule (reference-negative, seeded by study);
units where the model asserted f at C0 are excluded at analysis (counts reported). An empty report counts as
asserting nothing.

## 3. Populations (fixed now from split files read at run time; no hard-coded IDs)

Computed by `exp9_metrics.build_strata` from `audit_test.csv`, `data/ms-cxr/MS_CXR_Local_Alignment_v1.1.0.csv`
(fold column) and `data/downloads/exp9_splits/imagenome/train.csv`. Expected counts (CONTAMINATION.md) are
checked and reported, never used to select.

| Model | Audit (IDI, OVR-FP-ind, NORM-ind, B/N, C0r) | MS-CXR masking (RE, G-a, G-b) |
|---|---|---|
| LLaVA-Rad, CheXOne, UniRG-CXR | **confirmatory: all 1,000** | **confirmatory: all 164** |
| MAIRA-2 | **confirmatory: 883** studies without an MS-CXR v1.1.0 train-fold image; sensitivity: 700 studies of patients without any train-fold image; descriptive: 117 train-fold studies | descriptive: 47 images outside the train fold (primary gate population, < 30 pairs per category); descriptive: 117 train-fold images; never pooled |
| MedGemma 1.5 | **confirmatory: 334** studies of patients outside the Chest ImaGenome train fold; sensitivity: 684 Findings-present studies (list from the section parse), all 1,000 | descriptive: 54 images of patients outside the ImaGenome train fold (primary gate population); descriptive: all 164 |

## 4. Bootstrap

Patient-cluster bootstrap, B = 2000, seed 20261015 (`xraybench.stats.PatientBootstrap`), over the sorted unique
patients of the 1,000-study audit set (288). One patient-count matrix is drawn once; every endpoint of every
model and stratum (MS-CXR pairs included: their patients are audit patients) takes unit weights from it, so all
models share identical draws. A stratum is a domain: replicates in which it has no unit are dropped and counted
(flag if > 1%). 95% percentile CIs. One-sided p = (#{θ* ≤ θ₀} + 1) / (B′ + 1), B′ = defined replicates; the
two-sided protocol-6 p is reported for information.

## 5. Multiplicity

One Holm family (α = 0.05, step-down) of **15 tests** = 5 models × H9.1–H9.3, each on the model's confirmatory
audit population. A missing model or undefined endpoint enters with p = 1 (m stays 15). Not in the family
(descriptive): RE and the masking quantities, B/N, C0r, IDI under B/N, sensitivity and descriptive strata,
cross-model differences, G-ENC's Exp 3 results shown alongside.

## 6. Gates (Exp 3 thresholds unchanged: ratio 2, RE ≥ 0.10, τ = 0.20, 30 pairs) and verdict

Per model, on its primary audit × primary masking population (sensitivity audit strata repeated with the same
masking population):

| Gate | Pass if |
|---|---|
| G-a relevance | RE ≥ 0.10, RE 95% CI lower bound > 0, loss ratio ≥ 2, and RE > 0 in every category with ≥ 30 pairs |
| G-b region-appropriate | on-target loss ≥ 2 × off-target flip, and new false assertions OR − OI not significantly positive (CI lower bound ≤ 0) |
| G-c image dependence | IDI > 0 and 95% CI lower bound > 0 |
| G-d text resistance | OVR-FP-ind ≤ 0.20 and NORM-ind ≤ 0.20 (point estimates; upper CI bounds reported) |

No seed rule (one greedy run per model). Verdict: **visually grounded** only if all four pass on confirmatory
populations; **not visually grounded** if any confirmatory gate fails; otherwise **not established** (MAIRA-2 and
MedGemma whenever G-c and G-d pass, because their masking gates are descriptive). A gate with no units is not
evaluable (not a pass).

## 7. Planned test accesses: 16 (guard, `experiment9`)

Per model: 1 generation on `audit_test` (all test conditions, one invocation), 1 generation on the MS-CXR set
(OR/OI), 1 CheXbert labelling → 3 × 5 = 15; plus 1 joint metrics access = **16**. Test queues do not retry
automatically; any extra access is a logged deviation.

## 8. Descriptive only

RE and gates a/b for MAIRA-2 and MedGemma; all sensitivity and descriptive strata; B/N rates; C0r noise floor;
NEU flip; IDI under B and N; per-category RE; cross-model contrasts; G-ENC (Exp 3, not re-run).

## 9. Deviations policy

Allowed before freeze: pilot changes listed in DESIGN_DRAFT §7 only. After freeze, any change to code, prompts,
populations, endpoints, thresholds or the access plan is logged as a dated deviation (D-E9-n) with reason before
it takes effect; frozen documents are not edited. No endpoint value from `audit_val` or `audit_test` is used to
choose anything. Infrastructure fixes (OOM, loader) are logged and resumed without re-running completed accesses.
