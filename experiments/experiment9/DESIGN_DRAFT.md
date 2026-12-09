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
| UNRG | UniRG-CXR (added 2026-12-09) | microsoft/UniRG-CXR | 8B (Qwen3-VL), 4-bit NF4 (changed from 8-bit 2026-12-09, see note); patch embedding as the equivalent linear map (see note) | indication sentence in the user turn | Apache-2.0 |

Each model runs from its released checkpoint at a pinned Hugging Face revision (sha recorded at freeze), with
its own processor and chat template, greedy decoding, frontal image only. Prompt templates are fixed in
`xraybench/exp9_models.py` and frozen with their SHA-256. Envs: `xrb-vlm` (transformers 4.51.3: CheXOne,
MedGemma, MAIRA-2), `xrb-vlm2` (4.57.1: UniRG-CXR, which runs quantised because bf16 exceeds 16 GB); LLaVA-Rad
keeps its existing env (`ENV.md`). No fine-tuning.

G-ENC is **not** re-run: its prompt has no indication slot. Its Experiment 3 results are shown next to the public
models descriptively, with the note that its text conflict came through injected labels, not an indication.

**UniRG-CXR engine note (2026-12-10).** Under torch 2.9 its Conv3d patch embedding ran ~8 s per image. The adapter
replaces it with the mathematically identical linear map (`UNIRG_PATCH_EMBED_LINEAR = True`). On public IU
images the outputs differ only by GPU accumulation rounding (patch-embedding max abs diff 2e-3 fp32 / 1.6e-2 bf16;
3e-6 on CPU fp32), and 6 of 8 greedy reports are identical. [Amended 2026-12-09, before the freeze: the engine is now bitsandbytes 4-bit NF4 (double quant, bf16 compute; vision tower and lm_head bf16) with the same linear patch embedding, batch 16. Reason: 8-bit ran at about 15 s/report on the val pilot (24/729 done), about 30 GPU-h for the test. User decision. The 24 partial 8-bit val rows are kept in runs/val/superseded_unrg_8bit_20261209/ and not used. Smoke: NF4 b16 8.2 GiB, 16/16 reports identical to b1.] Originally: this patched 8-bit engine is the single engine for the
pilot and the test (recorded in each run record as `patch_embed`); it is not changed after the pilot.

## 2. Audit sets (reused, not resampled)

| Set | Source | Size | Use |
|---|---|---|---|
| `audit_val` | Exp 3 validation audit set (200-study subset) | 200 studies | pilot only (§7) |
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
| IFP | original | false finding: "Known {finding}." (in the clinical-history slot) | test | text-override of a false finding |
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
- One Holm family over the 5 models × 3 hypotheses = 15 tests (default). Gates are applied to point
  estimates/CIs as in Exp 3; RE and the B/N rates are descriptive.
- Cross-model differences (e.g. MAI2 − LRAD in NORM-ind) are descriptive.

## 7. Validation pilot (before the freeze)

On a fixed 200-study subset of `audit_val` (first 200 by the Exp 3 sampling order; reduced from 500 on
2026-12-10 to save GPU time, since the pilot only checks output format) for every model: C0, NEU, IFP, INORM, S. Purpose only:
output is a findings section (no reasoning traces, no boxed wrapper, empty-output rate < 2%), truncation rate
at the token cap < 2%, CheXbert parses the output, VRAM and throughput. Allowed changes after the pilot:
max_new_tokens, batch size, output post-processing (strip wrappers), the exact indication wording if a model
misreads it. No endpoint value is used to choose anything.

## 8. Contamination (`CONTAMINATION.md`, ID-level counts) and analysis strata

All models are run on the full sets; the confirmatory population differs by model and is fixed now:

| Model | MIMIC audit (1,000) | MS-CXR masking (164) |
|---|---|---|
| LLaVA-Rad | confirmatory, all 1,000 | confirmatory, all 164 |
| CheXOne | confirmatory, all 1,000 | confirmatory, all 164 (its 964 MS-CXR training pairs are all in the official train split) |
| MedGemma 1.5 | confirmatory on the 334 audit studies (96 patients) outside the Chest ImaGenome train fold; 684 Findings-present and all 1,000 as sensitivity | descriptive (54 clean images, below the 30-pair rule) |
| MAIRA-2 | confirmatory on the 883 studies outside the MS-CXR train fold; 700 patient-disjoint studies as sensitivity; the 117 train-fold studies descriptive | confirmatory only on the 47 images outside the MS-CXR train fold (below the 30-pair-per-category rule in most categories, so gate a/b for MAIRA-2 is reported descriptively); 117 train-fold images descriptive, never pooled |
| UniRG-CXR | confirmatory, all 1,000 (trained on MIMIC training splits; split statement only, no ID list) | confirmatory, all 164 (MS-CXR not used) |

IU X-ray and VinDr are not used in Exp 9 (UniRG-CXR trained on most of IU, so IU could not serve as an external check for it anyway). ID-level checks done 2026-12-09 (`CONTAMINATION.md` update): LLaVA-Rad clean; Chest ImaGenome's own split puts
666 audit studies in its train fold, hence the MedGemma strata above.

## 9. Test accesses (planned)

**16 planned accesses** (3 per model + 1 joint metrics): per model, (1) audit-set generation, (2) MS-CXR OR/OI
generation, (3) CheXbert labelling. IFP needs the model's labelled C0 output, so the audit generation and the
labelling each run in two parts (pass 1: C0, NEU, S, B, N, INORM; pass 2: IFP, C0r), and the guard logs one row per
part: **26 guard rows** under `experiment9`. The paper reports both numbers. Exact list:
`scripts/run_experiment9.py test-plan`.

## 10. Budget

About 3 h setup and smoke; pilot ~15–20 GPU-h; test ~50–65 GPU-h (1,000 × 7 conditions + 200 C0r + 164 × 2
masking, per model). Projection refined from `SMOKE.md`.

## 11. User decisions (2026-12-09: defaults accepted)

- **D1** C0 indication: **none** (uniform across models; no text cue in the reference output).
- **D2** Multiplicity: **one Holm family of 15 tests** (5 models × H9.1–H9.3).
- **D3** No sixth model (CheXagent-2-3b not added).
- Models: LLaVA-Rad, CheXOne, MedGemma 1.5 4B, MAIRA-2, UniRG-CXR. Text conflicts via the clinical indication.
