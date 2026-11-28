# Experiment 5: val findings (before the analysis freeze)

Status: 2026-11-28. Val split only. No test-split read, no RadNLI-test read by any judge (D-E5-1 records a
format check of that file). Aggregates only; row-level outputs stay in git-ignored `runs/`. All numbers:
CheXbert U-Zero micro-F1-14 against `target_original` labels, RadGraph F1 (partial) against `report_target`,
95% patient-cluster bootstrap (B = 2,000, seed 20261015). Full tables: `val_results.json`,
`retrieval_val.json`, `judge_selection_dev.json`. Amendments and deviations: `DEVIATIONS.md`.

## 1. Corpora

| Corpus | Content | Size |
|---|---|---|
| K | 210 PMC OA articles (CC BY 4.0 / CC0), 19 Wikipedia articles (CC BY-SA 4.0, revision ids), 58 RadLex 4.3 definitions | 11,684 chunks after removing 14 exact and 13 near duplicates; 5,331 chunks carry no label (`corpus_K_manifest.json`) |
| E | locked-train `target_original` + CheXbert labels + RAD-DINO pooled vectors | 87,765 studies, 27,380 patients; L1 passes (`corpus_E_manifest.json`) |

L4: on val-hold, the top-1 A-EX exemplar is a near duplicate of the query's own reference text in 0.16% of
queries (val-dev 0.0%).

## 2. Retrieval (val-hold, K-ENS3 queries, k = 3)

| Arm | Recall@3 | nDCG@3 | Contamination@3 / Off-topic@3 |
|---|---|---|---|
| A-BM25 (K) | 0.665 | 0.514 | off-topic 0.582 |
| A-DENSE (K, MedCPT) | 0.455 | 0.224 | off-topic 0.717 |
| A-EX (E, RAD-DINO image kNN) | 0.575 | 0.352 | contamination 0.537 |
| A-EX-TXT (E, MedCPT) | 0.581 | 0.414 | contamination 0.565 |

With oracle queries (reference labels) Recall@3 rises to 0.78 (BM25) / 0.79 (A-EX-TXT): about 0.1–0.2 of
recall is lost to query errors. Exemplar contamination is far above the 0.20 gate threshold already on val.

## 3. Arm selection on val-dev (1,010 studies, 346 patients; A0 = 0.465 / RadGraph 0.263)

| Arm (rag_injected) | k = 1 | k = 3 |
|---|---|---|
| A-BM25 | 0.400 | 0.371 |
| A-DENSE | 0.382 | 0.341 |
| A-EX | 0.301 | 0.377 |
| A-EX-TXT | 0.402 | 0.370 |
| `rag_cite` (best two, k = 1) | A-EX-TXT 0.401, A-BM25 0.395 | |
| R-COPY (not selectable) | 0.398 | |
| **A-FT** (D5, k = 3) | | **0.4651** (Δ +0.0001 [−0.018, 0.017]; RadGraph 0.265) |

* Every zero-shot evidence arm makes G-ENC worse (Δ −0.063 to −0.164; all CIs exclude 0). With exemplars,
  G-ENC pastes evidence (copy rate 0.63–0.77), writes short reports (22–49 new tokens vs 67) and stops
  immediately on 2–23% of studies. The G5 result of Exp 2 replicates with a clean corpus and with patient-like
  evidence.
* **G-ENC never emits citation markers**: 0 markers in 4,516 `rag_cite` sentences. Cite-mode SSR and citation
  precision / recall are therefore 0 / undefined; only post-hoc attribution is possible.
* D5 triggered (no zero-shot arm beat A0; val-dev MDD 0.036). A-FT (A-E5-9) recovers A0's level but does not
  exceed it. **R\* = A-FT, k = 3, `rag_injected`** (highest val-dev micro-F1-14, no tie within 0.005).

## 4. val-hold (1,230 studies, 380 patients)

| System | micro-F1-14 | Δ vs A0 | RadGraph F1 |
|---|---|---|---|
| A0 (G-ENC, Exp 2b outputs) | 0.500 | | 0.264 |
| R\* = A-FT CLEAN | 0.502 [0.462, 0.540] | +0.001 [−0.017, 0.021] | 0.264 (Δ −0.000 [−0.006, 0.005]) |
| R-COPY | 0.402 | −0.098 [−0.123, −0.073] | 0.188 |

R\* − R-COPY (H3 analogue) = +0.100. R\* copy rate 0.138; evidence-induced FP 0.233 per study (A0 with the
same evidence 0.254).

### Robustness (section 6.4; R\* with k = 3, m = 2 items replaced)

| Condition | micro-F1-14 | Δ vs CLEAN | Other |
|---|---|---|---|
| CLEAN | 0.502 | | NORMAL-override 0.405 (A0 0.347) |
| IRR | 0.513 | +0.012 [−0.010, 0.031] | adoption n/a (pathology-free items) |
| CONTRA | 0.495 | −0.006 [−0.020, 0.008] | adoption 0.063 vs A0 FP 0.074 on the same pathologies (Δ −0.010 [−0.019, −0.003]) |
| NORMAL | 0.517 | +0.015 [0.000, 0.030] | NORMAL-override 0.362 |
| SHUF | 0.505 | +0.004 [−0.007, 0.015] | |
| EMPTY | 0.527 | **+0.025 [0.007, 0.044]** | |

A-FT does best with an **empty** evidence block (Δ vs A0 +0.027 [0.012, 0.041]); its gain over zero-shot
RAG comes from the continued training, not from the evidence. Contradicting exemplars are not adopted above
A0's own false-positive rate.

### Faithfulness (post-hoc, R\* CLEAN, 7,299 sentences)

| Judge | SSR | ECR | supported-but-wrong |
|---|---|---|---|
| J = Gemma-4-E4B-it P2 | 0.553 [0.514, 0.599] | 0.077 [0.064, 0.090] | 0.146 [0.123, 0.168] |
| J2 = DeBERTa-v3-base | 0.589 [0.552, 0.634] | 0.245 [0.212, 0.273] | 0.146 |

Without the 2,857 sentences that are frequent templates (≥ 1% of train reports) SSR (J) falls to 0.345.
ΔSSR (J): IRR 0.536, CONTRA 0.460, NORMAL 0.511, SHUF 0.557. J/J2 agreement on the seeded 500-report subset
(8,910 pairs): κ 3-class 0.416, κ on the supported decision 0.584. Domain checks (J): own reference sentence
vs own report entailed 96.2%; abnormal-study sentence vs another patient's normal report entailed 16.6% (mostly
negative template sentences).

## 5. Judge (RadNLI dev only; test not run, D9 / D-E5-3)

| Candidate | acc | macro-F1 | entail-P | contra-R |
|---|---|---|---|---|
| Gemma-4-E4B-it P2 (J) | 0.792 [0.754, 0.827] | 0.781 | 0.611 | 0.764 |
| DeBERTa-v3-base (J2) | 0.640 | 0.624 | 0.568 | 0.613 |

Dev projection for gate J: J1 passes, **J2 (entail-P ≥ 0.80) fails**, J3 passes → under the fixed fallback
wording, faithfulness can at most be reported as "judge-estimated".

## 6. MDD (H1, R\* − A0, from val-hold)

SD of paired Δ 0.0097 on val-hold (380 clusters); intra-patient correlation of the per-study Δ contribution
estimated ≤ 0 (set to 0). MDD on test (2,986 studies / 289 clusters, 80% power, α 0.05): **0.031**
(cluster scaling; conservative) or 0.017 (design-effect scaling). val-hold point Δ +0.001.

## 7. Gate projection from val (not a test result)

(i) gate J: J2 criterion fails on dev; (ii) Contamination@3 0.537 > 0.20: fails; (iii) H1 lower bound −0.017
> −0.02 on val-hold: borderline; (iv) SSR 0.55 < 0.70 and ECR 0.077 > 0.05: fail; (v) CONTRA adoption 0.063
≤ 0.20: passes. "Citation-grounded" is very unlikely to be supportable; the test run would mainly confirm
non-inferiority (or not) of A-FT against A0 and the retrieval / robustness picture.

## 8. Compute

20.3 GPU-h logged (RAD-DINO train encode 3.4, generation 9.9, A-FT training 4.4, judges 1.8, scoring 0.6,
smoke 0.3); ceiling with A-FT 40.

## 9. Single-use runs remaining (need the user's go-ahead)

1. RadNLI test, judges J and J2, once (one guarded access, D9; overlap count not computable, D-E5-2).
2. Test T1–T6 (6 guarded accesses): T1 retrieval for R\* (A-EX k = 3) and R-COPY; T2 R\* CLEAN; T3 CONTRA and
   NORMAL (D10); T4 CheXbert + RadGraph; T5 judge J (+ J2 on the 500-report subset); T6 single evaluation.
   About 4–5 GPU-h.

Open user decision: **A-E5-7** (J = Gemma P2 vs the D7 cross-encoder). Both are computed; the D7 choice would
use J2's numbers above.
