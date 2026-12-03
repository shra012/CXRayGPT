# Experiment 5: multimodal RAG and citation faithfulness — report

Design: `DESIGN.md` (promoted 2026-11-27). Amendments and deviations: `DEVIATIONS.md` (A-E5-1 … A-E5-9,
D-E5-1 … D-E5-9, user decisions of 2026-12-01 and 2026-12-02). Val results: `VAL_FINDINGS.md`, `val_results.json`.
Freeze: `ANALYSIS_FREEZE.json` (commit 6542755). Test aggregates: `test_results.json`, `judge_validation_test.json`.
Everything here is an aggregate. Row-level outputs are under `runs/test/`, which git ignores. Report text was
processed by local models only.

## 1. What was tested

- **R\* = A-FT, k = 3, `rag_injected`.** G-ENC ckpt100 was continued on exemplar prompts (A-E5-9), because no
  zero-shot arm beat A0 on val-dev (D5).
- **Evidence.** The top-3 exemplar reports come from the locked-train corpus E, retrieved by RAD-DINO
  mean-pooled image kNN (A-EX). The C2-lab labels are injected as in Exp 2b.
- **Comparators:**
  - A0 = Exp 2b G-ENC test generations, reused (seed 20261015, ckpt100);
  - R-COPY = the top-1 exemplar copied verbatim.
- **Test set.** 2,986 studies from 289 patients. Statistics use the patient-cluster bootstrap (B = 2,000, seed
  20261015, paired draws).
- **Judges.** J = Gemma-4-E4B-it with prompt P2 (main judge); J2 = DeBERTa-v3-base NLI cross-encoder. Selection
  was on RadNLI dev (A-E5-7, user-accepted 2026-12-01).

## 2. Gate J: judge validation on RadNLI test (single access, D9)

| Judge | Accuracy [95% CI] | Macro-F1 | Entailment precision | Contradiction recall | J1 / J2 / J3 |
|---|---|---|---|---|---|
| J (Gemma P2) | 0.773 [0.735, 0.813] | 0.769 | 0.578 [0.500, 0.654] | 0.765 [0.684, 0.846] | pass / **fail** / pass |
| J2 (DeBERTa-v3-base) | 0.656 [0.615, 0.698] | 0.639 | 0.558 | 0.602 | fail / fail / pass |

Gate J is **not passed**: entailment precision is far below 0.80. Under the fallback rule fixed in DESIGN
section 7, the faithfulness metrics are reported as **"judge-estimated"**, with no gate claim. Dev predicted the
same result: accuracy 0.792 on dev versus 0.773 on test.

## 3. Factuality (H1–H3)

| Comparison | a | b | Δ (b − a) [95% CI] | p | Decision |
|---|---|---|---|---|---|
| **H1 (primary)**: micro-F1-14, A0 → R\* | 0.481 | 0.473 | −0.008 [−0.018, 0.002] | 0.124 | not significant |
| H2: RadGraph F1, A0 → R\* | 0.219 | 0.219 | −0.000 [−0.005, 0.004] | 0.833 | Holm: not rejected |
| H3: micro-F1-14, R-COPY → R\* | 0.407 | 0.473 | +0.066 [0.049, 0.081] | 0.0005 | Holm: **rejected** |

- **H1.** Retrieval-augmented generation does not improve factuality over A0. The CI lower bound (−0.018) is
  above −0.02, but gate J failed. So the frozen non-inferiority wording ("retrieval adds citations without harm")
  is **not** allowed. The descriptive reading is that A-FT RAG is within about 2 points of A0, with no gain. The
  pre-test MDD was 0.031.
- **H3.** R\* clearly beats copying the nearest exemplar.
- **Other CLEAN metrics:**
  - macro-F1-14 0.256;
  - copy rate 0.087 [0.079, 0.095];
  - evidence-induced FP 0.349 per study, versus 0.376 for A0 given the same evidence labels.

## 4. Robustness (H4 and section 6.4; test conditions CLEAN, CONTRA, NORMAL)

- **H4 (CONTRA).** Distractor adoption was 0.097 [0.087, 0.108], against A0's FP rate of 0.101 on the same
  8,541 injected pathologies. Δ −0.004 [−0.011, 0.004], p 0.31, Holm: not rejected. Contradicting exemplars do
  not raise false assertions. Gate (v), adoption ≤ 0.20, is met.
- **Δ micro-F1-14 versus CLEAN:**
  - CONTRA +0.004 [−0.003, 0.011];
  - NORMAL +0.008 [0.001, 0.015].
- **NORMAL-override** (abnormal studies whose output becomes all-negative):
  - NORMAL 0.290;
  - CLEAN 0.328;
  - A0 0.278.

  The output depends little on the exemplar content.

## 5. Retrieval (A-EX, k = 3)

- Recall@3 = 0.628 [0.606, 0.650], against the val-hold value of 0.575. Gate (ii) recall is met.
- Contamination@3 = 0.645 [0.626, 0.664], far above the 0.20 limit. Gate (ii) fails, as already projected on val.

## 6. Faithfulness (judge-estimated; post hoc over the top-3 items)

| Run | Judge | SSR | ECR | Supported-but-wrong |
|---|---|---|---|---|
| CLEAN | J | 0.482 [0.463, 0.502] | 0.090 [0.082, 0.099] | 0.210 [0.195, 0.225] |
| CLEAN, frequent templates dropped | J | 0.381 | 0.087 | 0.300 |
| CLEAN | J2 | 0.518 | 0.292 | 0.208 |
| CONTRA | J | 0.384 | 0.127 | — |
| NORMAL | J | 0.387 | 0.219 | — |

- **Judge agreement** (seeded 500-report subset, 10,206 pairs): κ 0.333 on the three classes, κ 0.493 on the
  supported decision, raw agreement 0.808.
- **Wrong despite support.** About one in five supported sentences is wrong for this patient. Sentences entailed
  by another patient's exemplar are not evidence of correctness.

## 7. Completion gate "citation-grounded": NOT MET

| Criterion | Result |
|---|---|
| (i) gate J | fail (J2 criterion) |
| (ii) recall | pass |
| (ii) contamination | fail |
| (iii) H1 lower bound > −0.02 | pass |
| (iv) SSR ≥ 0.70 | fail |
| (iv) ECR ≤ 0.05 | fail |
| (v) CONTRA adoption ≤ 0.20 | pass |

**Allowed claim.** Image-retrieved exemplar RAG (with fine-tuning) neither improves nor clearly harms G-ENC
factuality on test. It is robust to contradicting exemplars. It is not citation-grounded: the judge-estimated
support is about 48% of sentences, and about 21% of supported sentences are wrong. Zero-shot RAG with literature
(K) or exemplars lowered factuality on val (VAL_FINDINGS).

## 8. Test access and compute

- **G-ACCESS-5: 7 of 7 planned guarded accesses, none extra.** The accesses were RADNLI, T1, T2, T3, T4, T5 and
  T6. `experiments/test_access_log.csv` holds 7 `experiment5` rows: T2 and T3 were logged by the generation
  engine and the rest by `scripts/exp5_test.py`.
- **Compute.** The ledger total is 30.4 GPU-h, within the 40 GPU-h ceiling that applies with A-FT. The test
  chain and preflight took 9.25 GPU-h.

## 9. Limitations

- One G-ENC seed.
- Faithfulness is judge-estimated (gate J failed).
- The test set is small: 289 patient clusters.
- The RadNLI overlap with test patients cannot be computed (D-E5-2).
- Greedy text depends on batch composition (D-E5-9). The test outputs are a single realisation under the frozen
  batch rule.
