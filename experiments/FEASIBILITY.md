# Feasibility of Experiments 2–8 without a clinical reader (2026-10-15)

Constraints: no radiologist/clinician, no IRB, one RTX 3080 16 GB, PhysioNet
credentialed access, MIMIC text must stay local (local models only).

Legend: ✅ doable as written · 🟡 doable with a substitute (state it as a
limitation) · ❌ needs qualified readers or a clinical site.

## Experiment 2 — Fair baselines and ablation: ✅ (compute-bound)
- DenseNet-121 / ConvNeXt image-only classifier: easy on 16 GB.
- XRayGPT local reproduction: weights already present.
- One contemporary report model (e.g. CheXagent, LLaVA-Rad, MAIRA-2 if
  licence allows): inference in 4-bit/8-bit fits 16 GB.
- Ablation matrix × 3 seeds: Vicuna-7B needs QLoRA (4-bit) to train in 16 GB.
  Main risk is wall-clock time (many variants × 3 seeds on ~110k studies);
  needs a compute budget and may need fewer variants or a cloud GPU.
- Metrics fully automated: CheXbert F1, RadGraph F1, GREEN (local
  GREEN-RadLlama2-7b), bootstrap by patient.

## Experiment 3 — Causal image-use / prompt-shortcut audit: ✅ except step 7
- Steps 1–6 (blank/noise/shuffled images, contradictory labels, image swaps,
  occlusion, measuring flips with CheXbert): fully automated.
- Occlusion of "finding-relevant regions" needs boxes → MS-CXR / Chest
  ImaGenome / VinDr-CXR (see Exp 4).
- Step 7 (blinded qualified reviewers categorise failures): ❌ → 🟡 automated
  failure taxonomy (label-level diff + rule categories) plus two-author
  non-expert review with inter-rater agreement, reported as a limitation.

## Experiment 4 — Anatomical grounding: 🟡
- MS-CXR (PhysioNet, credentialed; ~1,162 image–sentence pairs with boxes,
  radiologist-verified, MIMIC-derived): primary localization test set.
  **Its patients must be removed from our training split before the cohort is
  frozen** (patient-disjointness, plan step 4.3).
- Chest ImaGenome (PhysioNet; MIMIC-derived anatomical boxes, gold subset) and
  VinDr-CXR (PhysioNet; radiologist boxes, external site) as secondary.
- Pointing accuracy, Recall@IoU, mean IoU, region-masking causal test: ✅.
- GREEN / RadGraph: ✅ local. RadFact needs a large LLM (70B) → partial/🟡.
- Step 7 (two clinical readers): ❌ → rely on the radiologist annotations
  already inside MS-CXR / VinDr; state as limitation.

## Experiment 5 — Multimodal RAG and citation faithfulness: 🟡
- Corpus rebuild with provenance/licensing, retrievers (BM25, dense
  biomedical, image-report exemplar), Recall@k/nDCG, distractor tests: ✅.
- Step 5 (300–500 queries judged by two medically trained reviewers): ❌ →
  🟡 local NLI/LLM judge for entailment/contradiction, **validated on an
  existing human-labelled radiology NLI set (RadNLI, PhysioNet)** before use;
  report judge accuracy.
- "Citation-grounded" claim only as strong as the validated judge.

## Experiment 6 — Uncertainty and selective reporting: 🟡
- Step 2 (500–1,000 reports error-labelled by qualified readers): ❌ →
  🟡 automated error labels against the reference report (CheXbert/RadGraph
  label-level false assertion / omission; GREEN clinically-significant error
  counts), with the automated error definition validated on **ReXVal**
  (PhysioNet; radiologist-annotated errors on generated reports).
- Calibration, reliability, risk-coverage, AURC, thresholds: ✅.
- Claim must read "predicts automatically defined error", not "clinically
  validated hallucination detector".

## Experiment 7 — External, subgroup, robustness: ✅ (data/size-bound)
- External with reports: IU X-ray/OpenI (small, public; annotations already
  local), CheXpert Plus (Stanford AIMI; very large — use a subset).
- External labels/boxes: VinDr-CXR, CheXpert test (radiologist consensus).
- Subgroups: AP/PA, portable, normal/abnormal from MIMIC-CXR metadata; age/sex
  need MIMIC-IV `patients` table (separate PhysioNet credentialed DUA).
- Perturbation robustness curves: ✅.
- Clinical-error part inherits Exp 6 substitute.

## Experiment 8 — Reader study and silent deployment: ❌
- Needs ≥3 board-certified radiologists, IRB, and a clinical site.
- Doable part: offline operational benchmark (p50/p95/p99 latency,
  throughput, peak VRAM, failure/abstention under missing inputs) on our
  hardware — "operational table" only.
- Without readers: remove "clinically useful / deployable" claims; frame as
  technical evaluation; reader study as future work.

## Ways to get expert input later
1. Radiology collaborator (university medical school). Any reader who sees
   MIMIC data must be PhysioNet-credentialed and sign the DUA (takes weeks).
2. Reuse expert-annotated public resources (MS-CXR, VinDr-CXR, ReXVal,
   RadNLI, MIMIC test-set-labeled, CheXpert test) — already the substitute
   plan above.
3. Non-expert two-author annotation only for non-clinical judgements, with
   inter-rater agreement, labelled as such.

## Decisions needed before Experiment 1 freeze
- Hold out MS-CXR (and any other MIMIC-derived evaluation set we will use)
  patients from train/val now.
- Get MIMIC-IV access for age/sex subgroups (fields join on subject_id).
