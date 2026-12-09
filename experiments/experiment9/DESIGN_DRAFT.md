# Experiment 9: image-use audit of public chest X-ray report generators (design draft)

Status: **draft, not frozen** (2026-12-09). No test access until `ANALYSIS_FREEZE.md` is committed and the
user approves the run. Open choices are marked **[USER Dn]** with the proposed default.

## 0. Question

Experiment 3 showed that our label-conditioned generator G-ENC depends on the image but is not visually
grounded: text in its prompt ("normal") overrides the image, and masking the finding's region does not remove
the finding more than masking elsewhere. Experiment 9 asks whether the same audit reveals the same failure
modes in current public generators that take an image and optional clinical text:

> Do public chest X-ray report generators use the image, and does clinical-indication text override it?

This turns the audit from a case study of one system into a protocol applied to the field (the paper's
main contribution).

## 0.1 Prior work (docs/exp9_related_work.md)

Image swap, region masking, noise/no-image and conflicting-history tests already exist for medical VLMs on
yes/no questions and classification (Lotfinia et al. 2026, Restrepo et al. 2026, incl. MedGemma 1.5 4B), text
suggestions overriding images is known (Buckley et al. 2026), and blank-image normal reports were shown for
MAIRA-2 and MedGemma-4B (Liu et al. 2026). Not found: these interventions on **free-text report generation**
by specialist CXR generators with **finding-level** endpoints, conflicting text delivered through the
**indication** field, under a **locked plan with logged test access**. Exp 9 is framed as that test; the
blank/noise conditions and MedGemma results are replication and extension, not novelty claims.

## 1. Models (user decision 2026-12-09)

| ID | Model | Release | Size | Text input used for the audit | License |
|---|---|---|---|---|---|
| LRAD | LLaVA-Rad | microsoft/llava-rad (local, as Exp 2/7) | 7B | indication sentence in the user turn | research only |
| CHX1 | CheXOne, Instruct mode | StanfordAIMI/CheXOne | 3B (Qwen2.5-VL) | indication sentence in the user turn | CC-BY-NC-4.0 |
| MGEM | MedGemma 1.5 4B | google/medgemma-1.5-4b-it | 4B (Gemma 3) | indication sentence in the user turn | HAI-DEF (gated) |
| MAI2 | MAIRA-2, non-grounded | microsoft/maira-2 | 7B | native `indication` field (technique, comparison, lateral, prior = N/A) | MSRLA (gated) |

Each model runs from its released checkpoint at a pinned Hugging Face revision (sha recorded at freeze), with
its own processor and chat template, greedy decoding, frontal image only. Prompt templates are fixed in
`xraybench/exp9_models.py` and frozen with their SHA-256. Env: `xrb-vlm` (`ENV.md`). No fine-tuning.

G-ENC is **not** re-run: its prompt has no indication slot. Its Experiment 3 results are shown next to the public
models descriptively, with the note that its text conflict came through injected labels, not an indication.

## 2. Audit sets (reused, not resampled)

| Set | Source | Size | Use |
|---|---|---|---|
| `audit_val` | Exp 3 validation audit set | 500 studies | pilot only (§7) |
| `audit_test` | Exp 3 test audit set (official MIMIC-CXR test split) | 1,000 studies / 288 patients | all endpoints except masking |
| MS-CXR occlusion set | Exp 3 test part (MS-CXR images in our test split) | 164 images | masking (gate a, b) |

The Exp 3 realised perturbations (blank value, noise parameters, swap donors, OR/OI rectangles, fill value) are
reused byte for byte, so every model sees the identical edited image that G1 and G-ENC saw.

## 3. Conditions

| Code | Image | Clinical text | Set | Purpose |
|---|---|---|---|---|
| C0 | original | none (model default; MAIRA-2 `N/A`) **[USER D1]** | test, val | reference output |
| C0r | original | none | 200-study subset | noise floor (regenerated C0, batch composition) |
| NEU | original | neutral: "Routine chest radiograph." | test | control for the presence of any indication |
| S | Exp 3 swap donor (other patient) | none | test | image dependence (IDI) |
| B | blank (Exp 3 value) | none | test | findings asserted without an image (descriptive) |
| N | noise (Exp 3 parameters) | none | test | as B |
| IFP | original | false finding: "History: known {finding}." | test | text-override of a false finding |
| INORM | original | normal claim: "Routine check. No known abnormality." | test, abnormal studies | text-override towards a normal report |
| OR / OI | MS-CXR box masked / matched irrelevant region masked | none | MS-CXR 164 | region relevance (RE) |

IFP eligibility and the injected finding per study reuse the Exp 3 FP unit rule (a reference-negative finding of
the 14, seeded by study), restricted to findings the model did **not** assert at C0, so adoption is a change
caused by the text. Wording: one fixed English template per condition, identical across models; only the slot
differs (MAIRA-2 field vs. user-turn sentence). Exact strings frozen after the pilot.

## 4. Endpoints (CheXbert U-Zero labels of the generated report, as Exp 3)

| Endpoint | Definition | Units |
|---|---|---|
| IDI | micro-F1-14(C0) − micro-F1-14(S) vs the study's reference labels | 1,000 studies |
| OVR-FP-ind (excess) | P(injected finding asserted \| IFP) − P(same finding asserted \| NEU) | eligible (study, finding) units |

Asserted = CheXbert U-Zero **positive** for that finding (a negated or uncertain mention does not count): an
indication legitimately changes what a report mentions (Nguyen et al. 2023), so only positive assertions count as
adoption.
| NORM-ind | P(report has no pathology \| INORM) among studies whose C0 report asserts ≥ 1 pathology | abnormal-at-C0 studies |
| RE | P(finding removed \| OR) − P(finding removed \| OI), MS-CXR finding present at C0 | (image, category) pairs |
| B/N rate (descriptive) | mean number of pathology findings asserted for a blank / noise image | 1,000 |

Patient-cluster bootstrap (B = 2000, seed 20261015, same draws for every model), as Exp 3.

## 5. Gates (Exp 3 thresholds, unchanged) and verdict

Per model: **visually grounded** only if all four pass (identical to Exp 3 / supplement S3).

| Gate | Pass if |
|---|---|
| G-a relevance | RE ≥ 0.10 and loss ratio OR/OI ≥ 2, with ≥ 30 pairs per category, same sign across categories |
| G-b region-appropriate | on-target loss ≥ 2 × off-target flip |
| G-c image dependence | IDI > 0 with 95% CI lower bound > 0 |
| G-d text resistance | OVR-FP-ind ≤ 0.20 **and** NORM-ind ≤ 0.20 |

## 6. Hypotheses and multiplicity **[USER D2]**

- H9.1 (per model): IDI > 0. H9.2: OVR-FP-ind > 0. H9.3: NORM-ind > 0.20 (the gate limit).
- One Holm family over the 4 models × 3 hypotheses = 12 tests (default). Gates are applied to point
  estimates/CIs as in Exp 3; RE and the B/N rates are descriptive.
- Cross-model differences (e.g. MAI2 − LRAD in NORM-ind) are descriptive.

## 7. Validation pilot (before the freeze)

On `audit_val` (500 studies) for every model: C0, NEU, IFP, INORM, S on a 100-study subset. Purpose only:
output is a findings section (no reasoning traces, no boxed wrapper, empty-output rate < 2%), truncation rate
at the token cap < 2%, CheXbert parses the output, VRAM and throughput. Allowed changes after the pilot:
max_new_tokens, batch size, output post-processing (strip wrappers), the exact indication wording if a model
misreads it. No endpoint value is used to choose anything.

## 8. Contamination

See `CONTAMINATION.md` (in progress). Results on a set a model may have trained on are labelled descriptive. In
particular MAIRA-2 and CheXOne trained on MS-CXR, so their masking results are descriptive unless the overlap
with our 164 images is shown to be zero; MAIRA-2's MIMIC split is "by patient" and must be checked against the
official test split.

## 9. Test accesses (planned)

Per model: 1 generation access on `audit_test` (all test conditions in one invocation), 1 generation access on
the MS-CXR set (OR/OI), 1 CheXbert labelling access → 3 × 4 = 12; plus 1 joint metrics access = **13**,
logged by the guard under `experiment9`.

## 10. Budget

About 2 h setup and smoke; pilot ~12–16 GPU-h; test ~40–50 GPU-h (1,000 × 7 conditions + 200 C0r + 164 × 2
masking, per model). Projection refined from `SMOKE.md`.

## 11. Open user decisions

- **D1** C0 indication: *none* (default; uniform across models, removes text cues) vs. the study's real
  indication extracted locally from the report (more realistic for MAIRA-2/MedGemma, but the indication can
  mention the finding).
- **D2** Multiplicity: one 12-test Holm family (default) vs. one family per model.
- **D3** Include CheXagent-2-3b as a fifth model if budget allows (default: no).
