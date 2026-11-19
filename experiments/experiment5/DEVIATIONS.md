# Experiment 5: amendments and deviations

Amendments (`A-E5-n`) fill gaps or fix rules of the design draft before any result they could
influence was seen; deviations (`D-E5-n`) record departures from the draft or from the working rules,
with their effect. Dates are UTC. No frozen document of another experiment is edited.

## Amendments

| ID | Date | Change | Reason / effect |
|---|---|---|---|
| A-E5-1 | 2026-11-19 | **K-ENS3 query labels.** The draft names "K-ENS3 positive labels" as the K-arm and A-EX-TXT query but K-ENS3 has no binarisation. Rule: mean of the three seeds' K-ENS3 val probabilities, positive iff ≥ the per-label F1-max threshold (protocol 5.1 rule, `metrics.f1_optimal_threshold`) fitted on val **minus val-hold** (9,988 studies) against CheXbert U-Zero labels of `target_original`. Thresholds in `ens3_thresholds.json`; the same thresholds binarise the test probabilities. | Fixed before any retrieval was run; val-hold untouched. |
| A-E5-2 | 2026-11-19 | **Chunk label rule.** RadLex 4.3 has few synonyms for the 14 concepts (no term for cardiomegaly or enlarged cardiomediastinum). Rule `exp5-lexicon-v1`: CheXpert-labeler mention phrases (stanfordmlgroup/chexpert-labeler, MIT, pinned commit; substring match as in that labeler) ∪ RadLex preferred names and multi-word synonyms of frozen RIDs and their direct children (whole-word match). "No Finding" is not assigned to K chunks; K metrics use the 12 pathology labels. | Fixed before retrieval; written in `xraybench/exp5_corpus.py`. |
| A-E5-3 | 2026-11-19 | **Text near-duplicate rule.** The Exp 1 near-duplicate method is an image (dHash) method. For K chunks: exact duplicates of the lower-cased normalised text, then word 5-gram shingle Jaccard ≥ 0.8 (MinHash candidates, exact verification), first chunk kept. | Text analogue of the cited method. |
| A-E5-4 | 2026-11-19 | **PMC selection.** Per label: Europe PMC query (label terms in title/abstract AND a chest-radiograph term; open access, full text, licence CC BY or CC0, licence of each hit re-checked) sorted by citation count; the first 15 new articles with ≥ 1,000 characters of abstract + body text are kept. Wikipedia: frozen titles per concept (redirects resolved), plain-text extract of the current revision; the revision id is the snapshot (no dump download). RadLex: definitions of the frozen RIDs and direct children. | The draft fixed sources and licences but not the selection rule. |
| A-E5-5 | 2026-11-19 | **val-dev size.** Whole patients in seeded order until ≥ 1,000 studies: 1,010 studies / 346 patients (no patient shared with val-hold). | Patient-level sampling cannot hit 1,000 exactly. |
| A-E5-6 | 2026-11-19 | **Generation engine.** Evidence prompts run through the Exp 3 arm-E condition engine (`scripts/exp3_arm_e_generate.py`, loaded read-only) via `scripts/exp5_generate.py`, which adds the two RAG templates and relabels the test guard `experiment5` (`exp5:` model ids). No shared engine file is edited; `tests/test_exp5.py` checks that rows of the original templates render byte-identically. `rag_cite` = `rag_injected` + one sentence ("After each sentence, cite the evidence items that support it as [E1], [E2], and so on.") before `###Doctor:`. | D4 wording fixed here. |

## Deviations

| ID | Date | What happened | Effect / handling |
|---|---|---|---|
| D-E5-1 | 2026-11-19 | During the data format check the RadNLI **test** file was opened together with the dev file and its field names and gold-label class counts were printed (no text, no model run). | Nothing was selected or tuned; the class counts are also given in the dataset's documentation. The judge's single RadNLI-test validation (D9) is still unused. |
| D-E5-2 | 2026-11-19 | RadNLI files carry only 1–3 digit `pair_id`s, no MIMIC study or patient identifiers. | The D9 overlap count with our test split cannot be computed; it is recorded as "not computable". The single guarded access for the RadNLI-test run is still logged (D9). Also noted: RadNLI pairs are annotated in both directions and split in half, so dev and test can contain the same sentences with premise and hypothesis swapped; dev selection is therefore not fully independent of test (no fine-tuning is done). |
| D-E5-3 | 2026-11-19 | Order of section 13 changed by the main-session instruction: RadNLI test is **not** run before the analysis freeze, so the val faithfulness numbers are computed with a judge selected on RadNLI dev only. | Val faithfulness is provisional until gate J is run on RadNLI test (one guarded access, before test). |
