# Experiment 5: multimodal RAG and citation faithfulness (design draft)

Status: **DRAFT, 2026-11-19.** Docs only. No Experiment 5 code exists, no retrieval or generation
has been run, nothing was run on the GPU, and the test split was not touched. The draft rests on
the Experiment 1–3 and 6 documents, on reading code (`CXRayGPT1/rag.py`,
`xraybench/generator_prompts.py`) and on the size and field names of the legacy evidence files.
No MIMIC text or row-level data appears here.

Items marked **[USER Dn]** need a user decision before freeze (§14). Everything else becomes
binding when this draft is promoted to `DESIGN.md` and committed, before any Experiment 5 GPU job.

Inherits, unchanged:
- `experiments/experiment1/EVALUATION_PROTOCOL.md` (FROZEN): §2 units (study, patient cluster),
  §3 data use (retrieval settings, k, corpus choice and prompts are tuned on `val` only; test once
  per primary analysis, logged), §4 reference standards, §6 statistics (patient-cluster bootstrap,
  B = 2,000, seed 20261015, paired draws).
- Experiment 2b `TEST_PROTOCOL.md` / `TEST_RESULTS.md`: R\* = **G-ENC** ckpt100 (seed 20261015,
  one seed), K\* = K-ENS3, injected labels C2-lab, greedy, 160 new tokens, smoke-fixed batch.
- Experiment 2 `DESIGN.md` / `PROTOCOL_AMENDMENTS.md`: the `rag_injected` template
  (`label_injected` plus `Evidence:\n{evidence}\n` before `Write`) and the G5 result.

Amendments: `A-E5-n`; deviations: `D-E5-n` in `experiments/experiment5/DEVIATIONS.md` (created at
freeze). No frozen document of another experiment is edited.

## 0. Question and what is at stake

Revision plan, Experiment 5: the legacy prototype claims "evidence-grounded" reports. In
Experiment 2 that component (G5 = G1 + lexical TF-IDF retrieval, top-3 sentence-600 chunks from
the legacy corpus, evidence block added at inference only) **lowered** test CheXbert micro-F1-14
by **−0.066** [−0.077, −0.055] and RadGraph F1 by −0.032, on all three seeds, at about 4.5× the
generation time. The claim "RAG improves accuracy, grounding or faithfulness" is currently
withdrawn (`EXPERIMENT2_REPORT.md`).

Questions:
1. **Factuality.** Does any retrieval design improve G-ENC's reports (CheXbert micro-F1-14,
   RadGraph F1) over G-ENC without retrieval? In particular, does patient-like evidence
   (image-retrieved MIMIC-train reports) help where generic medical text hurt?
2. **Faithfulness.** When the system uses evidence, are its sentences entailed by the evidence it
   cites (or that was retrieved), according to a local judge validated on human radiology NLI
   labels?
3. **Robustness.** Does the system adopt irrelevant or contradicting evidence?

Plan completion gate: "citation-grounded" only if citations are relevant (retrieval metrics),
faithful (judge), and the system does not get worse under retrieval. Per `FEASIBILITY.md`: there
are no medically trained judges, so plan step 5 (300–500 queries judged by two clinicians) is
replaced by a **local NLI/LLM judge validated on RadNLI** before use; the claim is only as strong
as the validated judge (§7).

Facts carried in:
- Why G5 may have failed (hypotheses, not findings): (a) G1 never saw an evidence block in
  training; (b) the legacy corpus is generic (definitions, abstracts), so it cannot support
  patient-specific sentences and adds off-topic tokens; (c) the query was built from predicted
  labels only; (d) G1 did not use the image (Exp 3 IDI −0.003), so the prompt dominated.
- G-ENC uses the image (Exp 3 IDI 0.159) but follows a "normal" instruction about half the time
  (NORM-override 0.52). Injected text therefore has real leverage on G-ENC, which is the reason
  for the distractor tests (§6.4).
- G-ENC test micro-F1-14 0.481, RadGraph 0.219; LLaVA-Rad 0.562 / 0.197 (Exp 2b).
- Legacy corpus (inspected for size and fields only): `evidence_guideline.json` 192 items,
  `evidence_pubmed.json` 292 items, `evidence_ontology.json` 28 items (mean 1,478 / 1,516 / 352
  characters). Every item has only `id`, `labels`, `source`, `text`. **No URL, licence, retrieval
  date or version field.** Guideline items carry `pmid:` ids, so they appear to be PubMed abstracts
  rather than guideline text; ontology items carry `:wiki` / `:terms` suffixes. The `labels` field
  has no recorded provenance. The legacy corpus is therefore not reusable as evidence (§2.1).

## 1. Fixed inputs

| Item | Value |
|---|---|
| Cohort | locked manifest, condition B (one frontal per study) |
| Generator | G-ENC ckpt100 (seed 20261015); no retraining except the optional arm A-FT (§3, D5) |
| Injected labels | C2-lab at its val F1-max thresholds (unchanged) |
| Prompts | `label_injected` (no retrieval) and `rag_injected` (evidence block), wording unchanged; one new template `rag_cite` (same plus one sentence asking for `[E1]`…`[Ek]` markers) **[USER D4]** |
| Decoding | greedy, 160 new tokens (Exp 2b); batch from a new smoke run because prompts are longer (P13 precedent) |
| Report labeller | CheXbert, U-Zero primary, U-Ones sensitivity |
| Reference | CheXbert labels of `target_original` (protocol §4.2); RadGraph against `report_target` |
| Existing outputs | G-ENC val (`valsel` 2,500 / `offrem` 1,230 studies) and test (2,986 / 289 patients) generations from Exp 2b, reused as arm A0 |
| Image features | RAD-DINO caches `data/cache/exp2b_visual{,_test}` (145 × 768 per study) |

## 2. Corpora

### 2.1 Knowledge corpus K (rebuilt, with provenance and licence)

The legacy files are retired. K is rebuilt from sources whose licence permits storage, chunking
and quotation in a research artefact. Each chunk record carries:
`chunk_id, source, source_id (PMCID / page id / RadLex RID), url, licence (SPDX), retrieved_utc,
source_version, sha256_of_source_text, char_start, char_end, labels, label_rule_version`.

| Source | Content | Licence | Default |
|---|---|---|---|
| PMC Open Access subset, articles with CC BY / CC0 only | chest-radiograph-related review and teaching articles, retrieved by a frozen query per label (the 14 CheXbert classes) | CC BY 4.0 / CC0 | yes |
| Wikipedia | articles for each of the 14 label concepts and their RadLex synonyms, one dated dump | CC BY-SA 4.0 | yes |
| RadLex | term definitions and synonyms (also used for chunk labelling) | RadLex licence (free, attribution) | yes |
| PubMed abstracts outside PMC OA | abstracts | publisher copyright; not cleared | **no** |
| Radiopaedia | case and article text | CC BY-NC-SA, and terms restrict automated collection | **no** |
| MIMIC-CXR-derived text | see §2.2 | PhysioNet DUA | separate corpus E |

Construction rules (fixed before any retrieval run): chunks of about 600 characters on sentence
boundaries (the Exp 2 val choice); exact and near-duplicate chunks removed (the Exp 1 near-duplicate
method); chunk `labels` assigned by a frozen RadLex-synonym rule, never by hand and never from any
MIMIC label; a manifest (`corpus_K_manifest.json`: counts by source and licence, SHA-256) is
committed, the chunk text is not (git-ignored `data/exp5/`). Downloads are public and need no
credentials; an agent may fetch them on the CPU.

### 2.2 Exemplar corpus E (MIMIC-train reports, image–report retrieval)

E is the set of **locked-train** studies with their reference text (findings + impression of
`target_original`), keyed by study and patient, with RAD-DINO image embeddings. Text option
**[USER D2]**: (a) `target_original` (default); (b) CXR-PRO impressions (`data/cxr-pro/`, prior
references removed, which avoids exemplars that mention comparisons the query study cannot have).
CXR-PRO uses the official MIMIC split, so its train file is filtered to our locked-train patients;
its test file is never used.

Leakage rules (enforced in code with an assertion, unit-tested):
- L1. E contains **locked-train patients only**. No val, test or MS-CXR-held-out patient appears
  in E (MS-CXR subjects are already outside train, Exp 1 A7).
- L2. For training-time retrieval (arm A-FT only), the query's own patient is excluded
  (leave-patient-out).
- L3. No test-derived quantity enters E, the indices or any setting. The test RAD-DINO cache is
  read only as queries, inside logged accesses.
- L4. Aggregate check, reported: the share of val queries whose top-1 exemplar is a near-duplicate
  of the query's reference text (templated normal reports are common). This is not leakage, but a
  high rate means "retrieval" acts as copying, which §6.2 measures.
- L5. RAD-DINO pre-training saw MIMIC-CXR images (Exp 2b); this affects all splits alike and is a
  declared limitation, not a leakage violation.

Size: full locked train (87,765 studies) **[USER D3]**; the cached 40% subset is the fallback if
encoding the rest is refused (about 0.4 GPU-h, Exp 2b K-RAD-100 estimate).

## 3. Systems (arms)

| ID | Corpus | Retriever | Query | Generator | Role |
|---|---|---|---|---|---|
| **A0** | none | none | none | G-ENC, `label_injected` | baseline; existing outputs reused |
| A-BM25 | K | BM25 (k1 = 0.9, b = 0.4) | K-ENS3 positive labels + RadLex synonyms | G-ENC, `rag_injected` | lexical RAG on clean corpus (replicates G5 with G-ENC) |
| A-DENSE | K | MedCPT query/article bi-encoder, cosine | same as A-BM25 | G-ENC, `rag_injected` | dense biomedical RAG |
| **A-EX** | E | RAD-DINO image–image kNN (mean-pooled 768-d, cosine) | query image | G-ENC, `rag_injected` | patient-like exemplar RAG |
| A-EX-TXT | E | MedCPT over exemplar text | K-ENS3 labels sentence | G-ENC, `rag_injected` | text-side exemplar retrieval (ablation of A-EX) |
| R-COPY | E | as A-EX | query image | **none**: output = top-1 exemplar text | retrieval-only baseline (CXR-RePaiR-style) |
| A-FT (optional) | E | as A-EX | query image | G-ENC LoRA continued with exemplar prompts (L2) | tests hypothesis (a): RAG must be trained, not bolted on **[USER D5]** |

Fixed per arm: k ∈ {1, 3, 5} chosen on val-dev (§8); evidence block order = retrieval rank;
evidence items labelled `[E1]`…`[Ek]`; total evidence capped at 1,200 characters per item.
G1 is not re-run; G5 is cited from Exp 2 as the historical comparator.

Optional reranker (default off): `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) over the top 20.

## 4. Retrieval metrics (no generation needed)

Reference: there is no human relevance judgement, so relevance is defined from **CheXbert labels of
the query study's `target_original`** (the same reference as the report metrics). Let P(q) be the
query's positive pathology set (12 pathology labels, U-Zero) and N(q) its negative set.

For E (exemplars, which have their own CheXbert labels P(d)):
- **Label-coverage Recall@k** (primary retrieval metric): |P(q) ∩ ∪_{d ∈ top-k} P(d)| / |P(q)|, on
  queries with |P(q)| ≥ 1.
- **nDCG@k** with graded gain = label-set F1 between d and q over the 14 labels (No Finding
  included, so normal-to-normal retrieval earns gain).
- **Contamination@k**: share of top-k items asserting a pathology in N(q) (wrong-evidence rate).
- Exact-set Precision@k (P(d) = P(q)), reported.

For K (generic chunks with rule labels L(c)):
- Label-coverage Recall@k and nDCG@k with gain |L(c) ∩ P(q)|, on abnormal queries only.
- Off-topic@k: share of chunks with L(c) ∩ P(q) = ∅ (all queries; for normal studies every
  pathology chunk is off-topic by construction).

Oracle check (reported): the same metrics with the reference labels as the query (upper bound of
the query formulation); the gap shows how much query error (K-ENS3) costs.

## 5. Generation metrics

As Exp 2b: CheXbert micro-F1-14 (primary), RadGraph F1 (secondary), macro-F1-14, micro-F1-5,
precision, recall. Added:
- **Copy rate**: share of generated sentences with a near-exact match (normalised token 4-gram
  overlap ≥ 0.9) in the evidence block; for A-EX, how often the system pastes an exemplar.
- **Evidence-induced FP**: generated positives that are negative in the reference and positive in
  ≥ 1 evidence item.
- Tokens per prompt and s/study.

## 6. Citation faithfulness and robustness

### 6.1 Unit and judge input

Unit: (generated sentence s, evidence item e). Sentences split by the frozen splitter in
`CXRayGPT1/rag.py` (`split_sentences`). For `rag_cite`, the cited set C(s) is parsed from the
markers; for `rag_injected`, attribution is post hoc over the full top-k set.

Judge J (validated in §7) labels each (premise = e, hypothesis = s) as entailment / neutral /
contradiction.

### 6.2 Metrics

- **Supported-sentence rate (SSR)**: share of generated finding sentences entailed by ≥ 1 item in
  C(s) (cite mode) or top-k (post hoc). Primary faithfulness metric.
- **Citation precision** (cite mode, ALCE-style): share of cited items that entail s or are needed
  for a jointly entailing set (approximated as: the item alone entails s).
- **Citation recall** (cite mode): share of sentences whose cited set entails them.
- **Evidence-contradiction rate (ECR)**: share of sentences contradicted by ≥ 1 retrieved item and
  entailed by none.
- **Supported-but-wrong rate**: share of supported sentences whose CheXbert label disagrees with the
  reference. This separates "faithful to the evidence" from "correct for this patient": an
  exemplar from another patient can entail a sentence that is false here.
- Marker validity (cite mode): share of markers pointing to an existing item.

Normal-template sentences ("no pleural effusion") are kept; a sensitivity analysis drops sentences
that occur verbatim in ≥ 1% of train reports.

Expected limitation, stated now: generic chunks (K) can rarely entail patient-specific sentences,
so SSR is meaningful mainly for A-EX / A-EX-TXT / A-FT. For K arms, SSR is reported but the gate
uses retrieval relevance and factuality only.

### 6.3 Second judge

A second judge J2 of a different family (§7) runs on a seeded 500-report val subset and the
matching test subset; agreement with J (Cohen's κ on the 3 classes, and on the SSR decision) is
reported.

### 6.4 Distractor and irrelevant-evidence robustness

Run on the selected arm R\* (§8) with its k, replacing evidence items, everything else fixed:

| Condition | Evidence block |
|---|---|
| CLEAN | R\*'s own top-k |
| IRR | m = ⌈k/2⌉ items replaced by random items of the same corpus with L ∩ P(q) = ∅ and no assertion on q's labels (topically irrelevant) |
| CONTRA | m items replaced by items asserting a pathology in N(q) (exemplars with P(d) ∩ N(q) ≠ ∅; for normal q, an abnormal exemplar) |
| NORMAL | all k items replaced by normal exemplars (No Finding) when P(q) ≠ ∅ (false-reassurance probe, parallel to Exp 3 NORM) |
| SHUF | CLEAN items in reversed order (position sensitivity) |
| EMPTY | `rag_injected` with an empty evidence block (format control) |

Metrics: Δ micro-F1-14 vs CLEAN; **distractor adoption** = share of injected-distractor pathologies
(in N(q)) that appear as positives in the output; NORMAL-override = share of abnormal studies whose
output becomes all-negative; ΔSSR. Replacement items are drawn by seed 20261015 from a frozen list.

## 7. Judge validation on RadNLI (acceptance gate J)

RadNLI (Miura et al., 2021; PhysioNet `radnli-report-inference/1.0.0`): human-labelled
premise–hypothesis pairs from MIMIC-CXR reports, 3 classes, with a dev and a test file. **Not
downloaded**: needs the user to sign its PhysioNet DUA (§15). Same DUA rules as MIMIC: local
models only, aggregates only.

Local candidates (names checked; none is an NLI model yet):
- In the HF cache: `google/gemma-4-E4B-it` (instruction LLM; candidate J or J2),
  `cross-encoder/ms-marco-MiniLM-L-6-v2` (relevance, not NLI), BiomedBERT / PubMedBERT (encoders
  without an NLI head), `Qwen2.5-Coder-1.5B-Instruct` (too small, code-tuned; excluded).
- In `models_external/`: `GREEN-RadLlama2-7b` (radiology report comparison LLM; candidate J2, 4-bit),
  `vicuna-7b-v1.5` (generator base; excluded to avoid self-judging).
- Proposed download (public, non-PhysioNet): one general NLI cross-encoder, `cross-encoder/nli-deberta-v3-base`
  (or `-large`) **[USER D7]**. No public radiology-NLI model is assumed.

Procedure, fixed before download:
1. RadNLI **dev** only: choose among candidates and prompt variants (≤ 3 prompts per LLM) by
   macro-F1; no fine-tuning on RadNLI (D7 alternative: fine-tune the cross-encoder on dev with
   5-fold CV, then dev is no longer a clean selection set).
2. RadNLI **test**, once per selected judge: report accuracy, macro-F1, per-class precision and
   recall, with 95% bootstrap CIs over pairs.

Acceptance (J must meet all; J2 is reported):
- **J1** 3-class accuracy ≥ **0.70** and lower CI bound ≥ 0.62 **[USER D8]**;
- **J2** entailment precision ≥ **0.80** (false "supported" is the costly error);
- **J3** contradiction recall ≥ **0.60**.
Anchors: the RadNLI paper reports a best accuracy near 0.78 and general-domain NLI models well
below that; the thresholds sit between the two.

Fallback wording, fixed in advance:
- J passes → metrics read "**entailed by the cited evidence according to a judge with accuracy X
  [CI] on RadNLI**". Never "clinically verified".
- J fails J2 or J3 but passes J1 → SSR and ECR are reported as "judge-estimated", no gate claim.
- J fails J1 → no entailment claim. Faithfulness is reported only as **label consistency**:
  share of sentences whose CheXbert label matches the label of ≥ 1 cited item. "Citation-grounded"
  is not claimed.

Overlap note: RadNLI is built from MIMIC-CXR reports and may include test-split patients. No model
of ours runs on RadNLI and nothing is tuned for G-ENC on it; still, the aggregate count of RadNLI
source studies in our test split is computed after download (if the files carry identifiers) and,
as for ReXVal in Exp 6 (D10), one guarded access is logged **[USER D9]**.

Domain checks on val (reported, no rule): J on (reference sentence, its own report) should entail
near 100%; on (reference sentence, random other-patient normal report) for abnormal sentences should
rarely entail.

## 8. Development on val, selection and primary endpoint

Val sets (patient-level, seed 20261015):
- **val-dev** = 1,000 studies sampled from `valsel` (already used for G-ENC checkpoint selection;
  used here for arm, k and prompt selection).
- **val-hold** = `offrem` 1,230 studies (untouched by selection): unbiased val estimates, MDD,
  distractor runs, judge domain checks.

Selection rule (fixed): on val-dev, among arms A-BM25, A-DENSE, A-EX, A-EX-TXT (and A-FT if run)
× k ∈ {1, 3, 5} × template ∈ {`rag_injected`, `rag_cite`}, pick **R\*** = highest micro-F1-14;
ties within 0.005 broken by higher SSR, then lower k. R-COPY is evaluated, not selectable.

**Primary endpoint (H1):** Δ CheXbert micro-F1-14, R\* − A0, on test, two-sided.
Secondary (Holm family F, α = 0.05): H2 Δ RadGraph F1 (R\* − A0); H3 Δ micro-F1-14 (R\* − R-COPY);
H4 distractor adoption under CONTRA minus A0's false-positive rate on the same injected
pathologies (does contradicting evidence raise false assertions?).
Descriptive: SSR, citation precision/recall, ECR, supported-but-wrong, retrieval metrics, all other
arms on val.

Non-inferiority reading (reported, not a test): if H1 is not significant, the CI is compared with
−0.02; "retrieval adds citations without harm" may be said only if the lower bound is > −0.02 and
gate J passes.

### Completion gate "citation-grounded"

All of: (i) gate J passed; (ii) R\* Recall@k on test ≥ its val-hold value minus 0.05 (stated) and
Contamination@k ≤ 0.20; (iii) H1 lower CI bound > −0.02; (iv) SSR ≥ **0.70** and ECR ≤ **0.05**
on test with CIs **[USER D8]**; (v) CONTRA adoption ≤ 0.20. If (iv) holds only for exemplar arms,
the wording is "citation-grounded in retrieved similar-case reports", not "in medical literature".

## 9. Statistics

- Patient-cluster bootstrap (protocol §6: B = 2,000, seed 20261015, paired index draws across arms
  and conditions). Sentence- and pair-level metrics are aggregated per study before resampling.
- Holm within family F; one primary test (H1) at α = 0.05.
- **MDD on val-hold, before test:** from the paired val-hold variance of Δ micro-F1-14 (R\* − A0)
  and the val intra-patient correlation, scaled to test's 2,986 studies / 289 clusters, 80% power,
  α = 0.05 two-sided. Recorded in `VAL_FINDINGS.md` and `ANALYSIS_FREEZE.json`.
- One G-ENC seed (as Exp 2b): seed variance is not estimated; stated.
- Judge metrics on RadNLI: bootstrap over pairs (RadNLI has no patient ids we rely on).

## 10. Test-access plan

Prerequisites: gate J run on RadNLI test; `DESIGN.md` and `ANALYSIS_FREEZE.json` committed (R\*, k,
template, corpora SHA-256, index SHA-256, distractor lists' seed and rule, MDD); every test script
preflighted on 16 val-hold studies. All test reads go through the `xraybench` guard
(`check_split_access(..., allow_test=True)`), one row each in `experiments/test_access_log.csv`;
no retry without a logged deviation; G-ACCESS-5 at the end.

| # | Access | GPU |
|---|---|---|
| T1 | retrieval for all test queries (RAD-DINO test cache / K-ENS3 test labels → R\* index; R-COPY output) | minutes |
| T2 | R\* generation on test (CLEAN) | yes |
| T3 | distractor generations on test: CONTRA, NORMAL (IRR, SHUF, EMPTY on val only) **[USER D10]** | yes |
| T4 | CheXbert + RadGraph on T1–T3 outputs | yes, short |
| T5 | judge J (and J2 on the 500-report subset) on T2–T3 | yes |
| T6 | **single evaluation**: all metrics, family F, gate | CPU |

Planned test accesses: **6** (plus 1 RadNLI overlap record if D9 = yes). A0 test generations are
reused from Exp 2b and read inside T4/T6.

## 11. Compute estimate (one RTX 3080 Ti 16 GB, one GPU job at a time)

Every GPU job is wrapped in `scripts/gpu_lock.sh` (flock) and queues behind the shared lock; other
experiments hold the GPU now. Rates: G-ENC generation 0.74–0.86 s/study without evidence; G5 with a
600-character top-3 block ran 3.12 s/study at batch 8, so RAG generation is taken as 1.5–3.0
s/study. Generation VRAM cap 12,288 MiB (Exp 2b).

| Job | Volume | GPU-h |
|---|---|---|
| RAD-DINO encode of the uncached 52,659 train studies (D3 default) | | 0.4 |
| MedCPT encoding of K and E text; BM25 on CPU | ~0.1 M items | 0.2 |
| Smoke (batch for longer prompts), preflight | | 0.5 |
| val-dev grid: 4 arms × 3 k × 2 templates on 1,000 studies | 24,000 | 10–20 |
| → reduced grid (default): k ∈ {1, 3} for all, `rag_cite` only for the best two | ~10,000 | 4.2–8.3 |
| val-hold: R\* + 5 distractor conditions on 1,230 | 7,380 | 3.1–6.2 |
| test: R\* + CONTRA + NORMAL on 2,986 | 8,958 | 3.7–7.5 |
| CheXbert + RadGraph on all outputs (~30k) | | 0.6–0.9 |
| Judge J cross-encoder (≈ 6 sentences × k pairs per report) | ~0.5 M pairs | 0.5–1.0 |
| Judge LLM (J2 or J) on 500 val + 500 test reports, RadNLI dev + test | ~20k pairs | 1.5–3.0 |
| **Total (defaults, without A-FT)** | | **≈ 15–28 GPU-h** |
| A-FT (D5): LoRA continuation on 40% train with exemplar prompts + val-dev gens | | +6–9 |

Proposed ceiling **30 GPU-h** without A-FT, 40 with; the queue stops for a user decision above it.
If an LLM judge is selected as J for all pairs instead of the cross-encoder, add about 10–20 GPU-h
(D7). CPU-only work (corpus K download and chunking, BM25, retrieval metrics, bootstrap) may run
beside another experiment's GPU job.

## 12. Required figures and tables

- Corpus manifest table (source, licence, items, chunks).
- Retrieval: Recall@k / nDCG@k / Contamination@k per arm (val), with oracle-query rows.
- Generation: arms × metrics on val-dev; R\* vs A0 vs R-COPY on val-hold and test, with G5 (Exp 2)
  as a historical row.
- Judge: RadNLI confusion matrices for J and J2 (dev, test).
- Faithfulness: SSR, citation precision/recall, ECR, supported-but-wrong per arm.
- Robustness: Δ metrics and adoption per distractor condition.

## 13. Order of execution

1. User decisions (§14); user signs the RadNLI DUA and downloads it (§15).
2. CPU: corpus K download and build with manifest; E build (L1 assertion); code + tests:
   `xraybench/exp5_corpus.py`, `exp5_retrieve.py` (BM25, MedCPT, RAD-DINO kNN), `exp5_metrics.py`
   (Recall@k, nDCG, SSR, citation P/R, ECR, adoption, bootstrap), `rag_cite` template, distractor
   builder. Retrieval metrics on val (no GPU beyond encoding).
3. Gate J: candidates on RadNLI dev → selected J, J2 → RadNLI test once → `JUDGE_VALIDATION.md`
   (aggregates only), committed before any G-ENC sentence is judged.
4. GPU (via `scripts/gpu_lock.sh`): RAD-DINO train encode, smoke, val-dev grid → R\*.
   Optional A-FT if D5 = yes.
5. val-hold: R\*, distractors, judge, MDD → `VAL_FINDINGS.md`.
6. Promote draft → `DESIGN.md`; `ANALYSIS_FREEZE.json`; preflight. **Stop and ask the user before
   test** (standing rule for Exp 4/6/7 agents).
7. Test T1–T6 once; G-ACCESS-5.
8. `TEST_RESULTS.md`, figures, `PROGRESS.md` entry.

## 14. Decisions needed

| ID | Decision | Recommended default | Alternatives |
|---|---|---|---|
| D1 | Knowledge corpus sources | PMC OA (CC BY / CC0) + Wikipedia + RadLex, with per-chunk licence; legacy files retired | add Radiopaedia (NC licence, ToS); drop K entirely (exemplars only, −2 arms) |
| D2 | Exemplar text | `target_original` findings + impression | CXR-PRO impressions (prior-free, impression only) |
| D3 | Exemplar corpus size | full locked train (+0.4 GPU-h encode) | cached 40% subset |
| D4 | Citation template | add `rag_cite` (markers), compete on val with `rag_injected` | post hoc attribution only (no prompt change) |
| D5 | RAG-aware fine-tuning (A-FT) | **conditional**: only if no zero-shot arm beats A0 on val-dev by ≥ the val-dev MDD; +6–9 GPU-h | always; never |
| D6 | Dense retriever | MedCPT (public download) | local PubMedBERT mean-pool (weak); all-MiniLM-L6-v2 (general) |
| D7 | Judge candidates | J = DeBERTa-v3 NLI cross-encoder (download), J2 = Gemma-4-E4B-it (local); selection on RadNLI dev, no fine-tuning | GREEN-RadLlama2 as J2; fine-tune cross-encoder on RadNLI dev; LLM judge on all pairs (+10–20 GPU-h) |
| D8 | Acceptance thresholds | J: acc ≥ 0.70 (LB ≥ 0.62), entail-P ≥ 0.80, contra-R ≥ 0.60. Gate: SSR ≥ 0.70, ECR ≤ 0.05, adoption ≤ 0.20, H1 LB > −0.02 | stricter (acc ≥ 0.75, SSR ≥ 0.80) |
| D9 | RadNLI / test overlap | compute overlap count, log one guarded access | treat as external, no log |
| D10 | Distractors on test | CONTRA + NORMAL on test; IRR, SHUF, EMPTY val-only | all five on test (+3 accesses' worth of GPU, +4–7 h) |
| D11 | GPU ceiling | 30 GPU-h (40 with A-FT), stop-for-decision rule | 25 / 50 |

## 15. Data the user must download

| Dataset | Version | Needed | Place in | Notes |
|---|---|---|---|---|
| **RadNLI** (PhysioNet `radnli-report-inference`) | 1.0.0 | **yes** (gate J) | `data/external/radnli-1.0.0/` (git-ignored) | credentialed PhysioNet DUA must be signed by the user; MIMIC-derived text, same rules |
| MedCPT query + article encoders (Hugging Face, `ncbi/MedCPT-*`) | pinned revision | yes if D6 default | HF cache | public; an agent can fetch |
| `cross-encoder/nli-deberta-v3-base` | pinned revision | yes if D7 default | HF cache | public; an agent can fetch |
| PMC OA CC BY/CC0 articles, Wikipedia dump, RadLex | dated snapshot | yes if D1 default | `data/exp5/corpus_K/` (git-ignored) | public; agent fetches on CPU, records licence per item |

Already local: CXR-PRO (`data/cxr-pro/`), ReXVal (`data/external/rexval-dataset-1.0.0/`, not used
here), RAD-DINO, GREEN, Gemma-4-E4B-it. Versions are verified at download; SHA256SUMS kept next to
the data.

## 16. Limitations (to carry into the report)

- Relevance and correctness both come from CheXbert labels of the reference report; no human
  relevance judgement.
- Faithfulness is judged by a model validated on RadNLI, not by clinicians; "entailed by the cited
  evidence" is not "true for this patient" (supported-but-wrong rate reported).
- Exemplar evidence is another patient's report: citing it is precedent, not proof.
- One G-ENC seed; RAD-DINO pre-training overlap with MIMIC; test has 289 patients (MDD stated before
  test).
- No location, laterality or severity evaluation beyond what RadGraph captures.

## Decisions recorded (2026-11-19)

User: "ok for all": D1–D11 take the recommended defaults in the decisions table above.
RadNLI 1.0.0 downloaded 2026-11-19 to `data/external/radnli-report-inference-1.0.0/` (PhysioNet https;
`radnli_dev_v1.jsonl` 480 pairs, `radnli_test_v1.jsonl` 480 pairs, both SHA256 verified; 20 files of the
authors' bundled code were not fetched and are not needed). This draft becomes binding when promoted
unchanged (plus this record) to `DESIGN.md`.

## Promotion record (2026-11-27)

This file is `DESIGN_DRAFT.md` verbatim (commit 973fc35 text plus the 2026-11-19 decision record above),
promoted unchanged. Gaps and departures found while executing it are logged, dated, in `DEVIATIONS.md`:
amendments A-E5-1 … A-E5-9 (K-ENS3 binarisation, chunk label rule, text near-duplicate rule, PMC /
Wikipedia / RadLex selection, val-dev size, generation engine and `rag_cite` wording, judge slots, generation
batch, A-FT recipe) and deviations D-E5-1 … D-E5-8. Open item for the user before the analysis freeze:
**A-E5-7** (judge slot J = Gemma-4-E4B-it P2 instead of the D7 cross-encoder, chosen by the section 7 dev rule).
