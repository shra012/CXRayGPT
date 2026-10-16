# Candidate report target `target_gilbert_v2`

Status (2026-10-16, revised): the **recommended primary is `target_gilbert_v2_valsel`**
(Rules 1–2, Rule 3 off), selected on **val**. `target_gilbert_v2` (with Rule 3) is a
sensitivity analysis. Pending user approval; not locked. See
`../DEVIATIONS.md`: the rules were first iterated on test aggregates, and a val replay
changed the Rule 3 decision. Built by `scripts/build_targets_v2.py`. The rules are
implemented in `scripts/target_v2_rules.py`, and the regex patterns there are the
normative definition. Row-level output goes to `targets_v2.csv.gz`, which is local and
git-ignored. Aggregate evaluation is stored in `label_preservation_summary.json` under
the key `v2` (v1 keys untouched). Rule iterations (aggregates only) are in
`v2_iterations/iter*.json`; see **Iteration log** below.

## Inputs

- `target_original`: FINDINGS/IMPRESSION text from `targets_v1.csv.gz`, with
  lateral-view sentences removed. It is split into sentences with
  `CXRayGPT1.cohort.SENTENCE_SPLIT_RE`.
- GILBERT output per original sentence (`rajpurkarlab/gilbert`, revision
  `1f2165b5…`, fp32, the v1 production word-level policy). The script re-runs this
  output and checks it against v1 `target_gilbert`; the match rate is recorded in the
  summary.
- CheXbert sentence labels (`scripts/chexbert_label.py`, `StanfordAIMI/RRG_scorers`
  `chexbert.pth`, sha256 `6550703c…`). They cover 13 labels: everything except
  No Finding. Statuses are blank, positive, negative and uncertain. Labels are cached
  by the sha1 of the text.

## RULES

Each original sentence `s` is processed independently and deterministically. The
following candidates are computed:

- `g` = GILBERT(`s`)
- `c` = `phrase_clean(g)` (Rule 2 applied to the GILBERT output)
- `t` = `phrase_clean(s)` (Rule 2 applied to the original sentence; the "template")
- `t_safe` = `phrase_clean(s, SAFE_RULES)`, which only deletes comparison objects and
  temporal adverbs and never touches a stability predicate

### Rule 2: phrase-level removal of residual temporal phrases (`PHRASE_RULES`, applied in order)

| # | rule | edit |
|---|---|---|
| 1 | comparison_only_sentence | the whole sentence "Comparison is made to OBJ." → removed |
| 2 | compared_clause | ", (as/when) compared to/with OBJ," / "in comparison with OBJ" → removed |
| 3 | relative_to_clause | "relative to / versus OBJ" → removed |
| 4 | since_clause | "since OBJ" (e.g. "since ___", "since the prior study") → removed |
| 5 | on_prior_clause | "(as seen) on/in/from the prior/previous STUDY …" → removed |
| 6 | similar_to_prior | "(is) similar/identical to prior/OBJ/before" → removed |
| 7 | from_obj_after_change_word | "unchanged/stable from OBJ" → "unchanged/stable" (handled by rules 9–12) |
| 8 | no_new | "no new / no interval X" → "no X"; "without new X" → "without X" |
| 9 | no_change_clause | "(there is) no (significant) (interval) change (in …)" → removed |
| 10 | stable_predicate | "is/are/remains (essentially) stable/unchanged/similar/not changed (in size/position…)" → removed |
| 11 | not_changed_predicate | "has/have not (significantly) changed" → removed |
| 12 | trailing_temporal | ", unchanged." / "stable." / "as before." / "again." at clause end → removed |
| 13 | prenominal_stable | "stable/unchanged X" → "X" |
| 14 | as_before | "as before / as previously (seen)" → removed |
| 15 | again | "again (seen)" → "(seen)" |
| 16 | redemonstrated_initial | sentence-initial "Redemonstrated/Redemonstration of X" → "X" |
| 17 | redemonstrate | "redemonstrat*" → "demonstrat*" |
| 18 | previously_participle | "previously seen/noted/described … X" → "X" |
| 19 | previously | other "previously" → removed |
| 20 | persists / persist | "persists / has persisted" → "is present"; "persist / have persisted" → "are present" |
| 21 | persistent_adj | "persistent(ly)/persisting X" → "X" |
| 22 | interval_presence | "interval increase/development/placement/… of/in (the size of) X" → "X" |
| 23 | interval_word | other "interval" → removed |

Rules added during iteration (inserted in the order given in `PHRASE_RULES`;
`rules_module_sha256` in the summary identifies the final version):

| iter | rule | edit |
|---|---|---|
| 4 | no_comparison_available | "(there are) no prior studies (available) for comparison" / "for comparison" → removed |
| 4 | limits_comparison_sentence | short sentence "… limits comparison" → removed |
| 1 (4) | resolved_sentence | whole sentence "(The) X (has/is) (now/completely) resolved." → "No X." (iter 4: auxiliary optional; X must be a verbless noun phrase) |
| 1 | resolution_of_sentence | whole sentence "(Interval/complete) resolution of (the) X." → "No X." ("near/partial resolution" is not matched) |
| 4 | in_the_interval | "in/over/during the interval" → removed |
| 1 | no_longer_participle | "no longer seen/visualized/present/…" → "not seen/…" |
| 1 | no_longer_np | "there is no longer (any) X" → "there is no X" |
| 4 | trailing_change_participle | whole sentence "X (has) (slightly) improved/increased/decreased/worsened/progressed (in size)." → "X is/are present." only when X names a finding (`FINDING_RE`) and has no predicate (number from the head noun) |
| 1 (4) | change_predicate | "has/have (slightly) improved/decreased/increased/worsened/progressed/developed (in size)" → "is/are present" (iter 4: only when the text before it names a finding) |
| 1 (4) | change_is_predicate | "is/are (now) new/worse/worsened/improved/improving/…" → "is/are present" (same finding guard; "-ing of/in" nominal uses excluded) |
| 4 | trailing_comma_change | clause-final ", (slightly) worse/better/improved/larger/smaller" → removed |
| 1 | change_adjective | prenominal "new/newly (placed)/increasing/decreasing/worsening/improving/enlarging/resolving/developing X" → "X" |
| 1 | prior_adjective | "prior/previous" before a word, outside comparison objects (history: "prior sternotomy", "sequelae of prior granulomatous disease") → removed; "prior to" kept |
| 4 | trailing_bare_prior | clause-final bare "(on/from/than/compared to) (the) prior/previous/interval" (GILBERT remnants) → removed |

`_TAIL_ITEM` also accepts "and/through/to ___" (iter 4), so "compared to ___ and ___" is
removed as one comparison object.

`OBJ` is a comparison-object noun phrase: an optional determiner, optional modifiers
(prior/previous/recent/portable/chest/…), and a study noun (radiograph, film, study,
exam, x-ray, CT, image, one, `___`), followed by date/time tails such as "from ___",
"at 10:15" or "two days ago". Bare "prior/previous/before" is also accepted. The word
"prior" is removed only inside these comparison objects, so "prior sternotomy" stays.
The word "new" is removed only in "no new X" / "without new X". Change-direction
statements (improved, worsened, increased, decreased, resolved, no longer, new X) are
current-state information and are not edited.

After the edits, `tidy` collapses whitespace and repairs punctuation. It removes a
dangling conjunction or preposition at a clause end and a leading conjunction. It then
capitalises the first character and restores the terminal period. If no content word
is left (only words like "there is", "the", "seen"), the sentence becomes empty: it
was a temporal-only statement.

### Rule 1: fragment repair and sentence-level label preservation (`choose_sentence`)

Definitions:

- **Verbless fragment:** at most 6 words and no predicate, according to a small POS
  lexicon. The predicate words are auxiliaries/copulas; negators ("no", "not",
  "without"); predicate adjectives (normal, clear, intact, …); irregular participles
  ("seen", "shown", …); inflections of unambiguous radiology verbs (appear,
  demonstrate, terminate, extend, measure, …); and non-initial -ed/-ing words that are
  not listed adjectival or nominal forms ("enlarged", "thickening", …).
  Noun/verb-ambiguous words (tip, end, course, silhouette, …) do not count as verbs.
  spaCy 3.5.1 is installed in the xraygpt env but has no models, so it was not used.
- **Label-preserving:** `labels_ok(ref = labels(s), cand)`. The candidate must keep
  every non-blank status of `s` and must add no positive or uncertain label. One
  exception: uncertain → positive is accepted for label j when the candidate names
  that finding explicitly (`LABEL_LEXICON[j]`). This covers cases like "Stable mild
  cardiomegaly" (uncertain) → "Mild cardiomegaly." (positive). A bare anatomical
  phrase such as "Cardiomediastinal silhouette." or "Heart size." never names a
  finding.
- **finding:** `s` has any non-blank label among the 13.
- **Current finding:** `s` is positive for some label, or uncertain for label j while
  naming that finding (`LABEL_LEXICON[j]`). CheXbert codes stability statements
  without a named finding as uncertain (e.g. "The cardiomediastinal silhouette is
  unchanged." → Enlarged Cardiomediastinum uncertain). These are not current findings.

Decision, first match wins:

1. `c == s` → keep `s` (**unchanged**).
2. `c` is empty (GILBERT and/or Rule 2 removed everything):
   - `s` has a finding and `t` is label-preserving and free of temporal terms → `t`
     (**restored_from_original**);
   - `s` has a current finding → fallback ladder;
   - otherwise drop (**dropped_temporal_only**).
3. `c` is a verbless fragment:
   - `s` has a finding and `t` is label-preserving, temporal-free and not a fragment
     → `t` (**fragment_repaired_from_original**);
   - else `s` has a finding and `c` is label-preserving → keep `c`
     (**fragment_kept_label_preserved**, e.g. "Moderate cardiomegaly is stable." →
     "Moderate cardiomegaly.");
   - else `t` is label-preserving and temporal-free → `t`;
   - else `s` has a current finding → fallback ladder;
   - else drop (**fragment_dropped**, e.g. "The cardiomediastinal silhouette is
     unchanged." → removed rather than "Cardiomediastinal silhouette.").
4. `c` is label-preserving → `c` (**edited_label_preserved**).
5. `t` is label-preserving and temporal-free → `t` (**label_changed_repaired_from_original**).
6. `g` (GILBERT without Rule 2) is label-preserving and not a fragment → `g`
   (**gilbert_without_phrase_rules**).
7. Fallback ladder:
   - `t`, then `t_safe`, if label-preserving, not a fragment and containing fewer
     core temporal terms than `s` (**partial_template / partial_safe_rules**);
   - otherwise keep `s` verbatim (**reverted_to_original**). No label-changing edit is
     ever accepted, and a current finding is never lost at sentence level.
   - *(iter 1) per-rule fallback:* for a sentence left at `reverted_to_original` or
     `partial_*` that still has a core temporal term, every phrase rule that fires on `s`
     is applied **alone** (`rule_singletons`). The singletons that are label-preserving,
     not fragments and have fewer core temporal terms than `s` are accepted; their union
     is applied together (`phrase_clean(s, only=accepted)`), and is used if it is also
     label-preserving (**partial_rule_subset**), else the accepted singleton with the
     fewest temporal terms (**partial_single_rule**). It replaces the earlier choice only
     if it has fewer temporal terms.

`--policy positive_only` is a sensitivity option. In step 7 it accepts `c` when `s`
has no positive label and `c` only weakens statuses (to blank or negative, or an
allowed upgrade). The default is `conservative`.

### Rule 3 (iter 2–3): report-level label repair

Rules 1–2 preserve CheXbert labels sentence by sentence, but CheXbert labels the whole
report with context, so ~7% of test reports still lost a positive and ~8.5% gained one
after assembly (iteration 1). Counterfactual single-sentence reverts showed that most of
these changes (~75% of lost, ~80% of spurious) come from one edited sentence whose own
labels are unchanged.

For every assembled row (except empty-row fallbacks) whose report-level CheXbert labels
differ from `target_original` by a lost positive or a spurious positive (13 labels,
the evaluation definition), a greedy repair runs for at most 4 rounds. In each round,
for each changed sentence k it tries replacing the output of k with an alternative:
the original sentence `s`, `t_safe`, `t`, GILBERT `g`, or one of the
`rule_singletons(s)`. Non-original alternatives must not be verbless fragments. The
replacement chosen is the one with the lowest mismatch count, then the fewest core
temporal terms in the report, then the earliest k. It is applied only when it reduces
the mismatch count, and the row stops when the mismatch is 0 or no replacement helps.
Rows that are still unresolved keep their best state. The per-row flags are
`v2_report_repair_reverts` (number of replacements) and `v2_report_repair`
(`resolved` / `unresolved` / empty), and summary `v2.report_repair` has the counts.
CLI: `--report-repair-rounds 4` (default; 0 disables it) and `--repair-partial 1`
(0 = revert to the original sentence only).

**Circularity caveat (important):** Rule 3 optimises the same CheXbert report-level
quantity that the evaluation reports. After Rule 3, lost/spurious rates measure what
the greedy repair could not fix, not an independent estimate of label preservation.
The pre-repair numbers (iteration 5 below) are the less circular estimate. Official
CheXpert labels (a rule-based labeler, independent of CheXbert) are reported as Cohen's
kappa per variant (`v2.official_chexpert_uzero_kappa`) as the independent check.

### Assembly

The kept sentences are joined in report order, then lateral-view sentences are
removed (`is_lateral_view_sentence`), as in v1. Empty-row fallback: if every sentence
was dropped, the row uses, in this order, the phrase-cleaned GILBERT sentences
without dropping, then `target_gilbert`, then `target_original`. The fallback is
recorded in `v2_empty_fallback`.

### Per-row flags in `targets_v2.csv.gz`

Columns: `subject_id, study_id, split, report_target_source, target_gilbert_v2`,
followed by flags (`target_original` / `target_gilbert` are in `targets_v1.csv.gz`).
`v2_sentences_*` give action counts per row. Also included:
`v2_lateral_removed_post`, `v2_empty_fallback`, `v2_report_repair_reverts`,
`v2_report_repair`, `v2_has_core_temporal`,
`v2_new_verbless_fragment` (robust verb test), `v2_empty`, and
`v2_lost_positive_labels` / `v2_spurious_positive_labels` (report-level CheXbert vs
`target_original`).

## Evaluation

The evaluation is identical to Task D (`scripts/label_preservation_check.py`).
Report-level CheXbert labels of each variant are compared with those of
`target_original`. Measures:

- lost positive (positive → not positive), spurious positive (not positive →
  positive), split into blank/negative → positive and uncertain → positive;
- uncertain changes, any change;
- residual core temporal-term rate, also split into comparison terms and
  change-direction terms;
- new verbless fragments, using both the Task D criterion and the robust verb test;
- empty rows.

These are reported overall, for test, by source, and for test × source. `combo` and
v1 `gilbert` are shown alongside. For information, the summary also gives Cohen's
kappa between CheXbert and the official CheXpert labels, binarised positive vs not
(U-Zero).

Caveat: Rule 1 uses CheXbert at sentence level, and the evaluation uses CheXbert at
report level. The evaluation is therefore not independent of the rule. Report-level
changes that remain are effects of context in the labeler, or of GILBERT edits whose
sentence-level labels are unchanged.

## Iteration log (2026-10-16)

**Protocol deviation:** this log is the original iteration, which was done on test.
The val replay and its decisions are in the section "Val replay" below and in
`../DEVIATIONS.md`. The rules were iterated on **test-split aggregates only** (2,993 rows, `--limit 3000
--iteration-tag iterN`; the first 3,000 rows of targets_v1 are the test split plus
7 train rows). Train and val (212k rows) were not looked at during tuning, so they
serve as a check of generalisation. No report text was inspected. Diagnostics used
counts only: counterfactual single-sentence reverts keyed by action names, residual
terms keyed by action, and corpus-wide counts (≥40) of (previous word, term, next word)
for residual terms. Each line is a v2 test aggregate (%). The baselines are original
88.37 residual; GILBERT 47.51 / 7.82 / 15.14; combo 27.46 / 17.94 / 15.47.

| iter | change | residual core | residual comparison | lost ≥1 pos | spurious ≥1 pos | uncertain change | any change | new verbless (robust) | empty |
|---|---|---|---|---|---|---|---|---|---|
| 0 | rules as specified above at start (v2 initial) | 27.76 | 15.84 | 6.92 | 8.55 | 21.35 | 30.94 | 27.73 | 0 |
| 1 | + resolved/resolution → "No X", no_longer, change_predicate, change_is_predicate, change_adjective, prior_adjective; per-rule fallback | 21.32 | 12.13 | 7.08 | 8.55 | 21.42 | 31.27 | 25.33 | 0 |
| 2 | iter 1 + Rule 3 (revert to original sentence only) | 28.77 | 20.05 | 2.04 | 1.87 | 16.31 | 21.38 | 24.19 | 0 |
| 3 | iter 1 + Rule 3 with partial alternatives | 26.09 | 16.64 | 1.74 | 1.64 | 16.57 | 21.35 | 24.12 | 0 |
| 4 | iter 1 + no_comparison_available, limits_comparison, trailing_change_participle, in_the_interval, trailing_bare_prior, trailing_comma_change, finding guard on change predicates, OBJ "and ___" tail (no Rule 3) | 18.81 | 10.39 | 7.12 | 8.39 | 21.45 | 31.24 | 24.93 | 0 |
| 5 | iter 4 + fix: "No X" requires verbless X (iter 4 produced a malformed clause); in_the_interval moved before trailing rules (no Rule 3) | 18.98 | 10.42 | 7.08 | 8.39 | 21.45 | 31.24 | 24.93 | 0 |
| **5r (final)** | **iter 5 + Rule 3 with partial alternatives (4 rounds)** | **23.79** | **14.80** | **1.77** | **1.60** | **16.54** | **21.35** | **23.82** | **0** |

Effect of each change:

- Phrase rules (iter 1 and 4) removed 8.8 pp of residual temporal terms (27.8 → 19.0)
  with no change in lost or spurious positives. The terms most reduced were prior,
  previous, interval, compar*, improv*, resolv* and "no longer".
- Without Rule 3, the remaining ~7% lost and ~8.4% spurious are almost all report-level
  CheXbert context effects. The edited sentences keep their own sentence-level labels.
- Rule 3 cuts lost and spurious positives by ~4–5× but raises residual by ~4.8 pp,
  because about half of its replacements go back to the original sentence. Allowing
  partially cleaned alternatives in Rule 3 recovers ~2.7 pp of residual compared with
  reverting to the original only (iter 2 vs 3).
- The trade-off frontier on test, given as (residual, lost, spurious), is
  iter 5 (19.0, 7.1, 8.4) ↔ iter 5r (23.8, 1.8, 1.6). For reference, combo is
  (27.5, 17.9, 15.5) and GILBERT is (47.5, 7.8, 15.1). Both v2 points dominate
  combo and GILBERT on every axis except that iter 5 is ~equal on lost positives.
  Iteration stopped there: all four acceptance targets were met at 5r.

## Final results of the test-selected `target_gilbert_v2` (now a sensitivity analysis; full run, 215,340 rows; summary key `v2`)

| variant | split | residual core | residual comparison | lost ≥1 pos | spurious ≥1 pos | uncertain change | any change | new verbless (robust) | empty |
|---|---|---|---|---|---|---|---|---|---|
| original | test / all | 88.37 / 71.30 | 85.23 / 68.03 | – | – | – | – | – | 0 / 0 |
| regex | test / all | 60.71 / 44.23 | 42.93 / 30.17 | 40.60 / 29.73 | 5.55 / 3.82 | 19.21 / 12.83 | 52.49 / 39.22 | 0 / 0 | 0 / 0 |
| GILBERT (v1) | test / all | 47.51 / 36.38 | 41.60 / 31.66 | 7.82 / 5.09 | 15.14 / 10.80 | 17.07 / 11.07 | 28.70 / 20.13 | 36.45 / 27.74 | 1 / 9 |
| combo | test / all | 27.46 / 20.44 | 18.58 / 13.74 | 17.94 / 12.65 | 15.47 / 10.72 | 22.49 / 14.74 | 41.00 / 29.56 | 35.92 / 27.29 | 1 / 9 |
| v2 without Rule 3 | test / all | 18.98 / 13.09 | 10.42 / 7.33 | 7.08 / 5.13 | 8.39 / 5.79 | 21.45 / 15.43 | 31.24 / 23.21 | 24.93 / 17.21 | 0 / 0 |
| **v2 (final)** | test / all | **23.79 / 16.52** | **14.80 / 10.42** | **1.77 / 0.97** | **1.60 / 1.06** | **16.54 / 12.30** | **21.35 / 16.03** | **23.82 / 16.47** | **0 / 0** |

On train and val, which were not used for tuning, v2 has residual 16.41 / 16.48,
lost 0.97 / 0.84 and spurious 1.05 / 0.95. Mean kappa with the official CheXpert
labels (U-Zero, positive vs not, 14 labels) is: original 0.7225, regex 0.6303,
GILBERT 0.7108, combo 0.7004, v2 0.7247. On test the values are 0.6839, 0.5828,
0.6703, 0.6563 and 0.6866. So v2 agrees with an independent rule-based labeler at least
as well as the uncleaned text does. Rule 3 touched 18,694 rows (19,139 sentence
replacements: 9,106 original, 10,033 partial). It resolved 18,198 of the 22,480 rows
that needed repair, and 4,282 rows remain unresolved. Acceptance targets on test were
all met: residual ≤ 25, lost ≤ 6, spurious ≤ 8, empties 0. The GILBERT
reconstruction of v1 matched 99.9995%: 1 row differs because the sentences were tagged
in two GPU batches with different composition (smoke and full run).

## Val replay (2026-10-16): selection moved to val

Every iteration was replayed from caches. The replay covered val (11,767) and a seeded
20% subject-level train sample (39,433 studies). The decision rules were fixed before
any val numbers were viewed. Test was re-run in the same replays, and all 7 original
iterations reproduced exactly. Full results are in
`v2_iterations/iteration_metrics_by_split.json`. The decision table is in
`../DEVIATIONS.md`.

The phrase-rule decisions (D1 and D4) and the Rule 3 variant choices (D3 and D7) are
identical on val. The adoption of Rule 3 (D2 and D6) is **not** identical. On val, the
configurations without Rule 3 already meet all four criteria: iter5 on val gives
residual 12.81, lost 5.01, spurious 5.81 and 0 empties. So the val-selected final is
**iter5 without Rule 3**. It was built as `targets_v2_valsel.csv.gz` (column
`target_gilbert_v2_valsel`, summary key `v2_valsel`; `--report-repair-rounds 0
--output-variant valsel`).

Val metrics per configuration (residual / lost / spurious / robust verbless):

| config | val | train sample |
|---|---|---|
| iter0 | 20.64 / 4.78 / 5.70 / 18.64 | 20.26 / 5.04 / 5.22 / 18.82 |
| iter1 | 14.83 / 4.96 / 5.88 / 16.78 | 14.84 / 5.06 / 5.35 / 16.98 |
| iter2 (Rule 3 revert-only) | 20.18 / 1.05 / 1.22 / 16.10 | 19.69 / 1.20 / 1.25 / 16.29 |
| iter3 (Rule 3 partial) | 18.23 / 0.84 / 0.94 / 16.10 | 17.83 / 0.94 / 1.05 / 16.28 |
| iter4 | 12.71 / 5.01 / 5.83 / 16.53 | 12.75 / 5.07 / 5.34 / 16.69 |
| **iter5 = valsel** | **12.81 / 5.01 / 5.81 / 16.54** | 12.85 / 5.07 / 5.33 / 16.71 |
| iter5r (Rule 3 partial) | 16.48 / 0.84 / 0.95 / 15.92 | 16.07 / 0.94 / 1.05 / 16.02 |
| iter5 + Rule 3 revert-only | 18.31 / 1.07 / 1.19 / 15.88 | 17.90 / 1.20 / 1.22 / 16.02 |
| GILBERT v1 | 35.38 / 4.62 / 10.69 / 27.21 | 35.58 / 5.07 / 10.19 / 26.86 |
| combo | 19.89 / 11.86 / 10.57 / 26.91 | 19.90 / 12.12 / 10.10 / 26.44 |
| regex | 43.32 / 28.43 / 3.80 / 0 | 43.09 / 28.70 / 3.59 / 0 |

## Recommendation (revised 2026-10-16 after the val replay)

- **Primary report target: `target_gilbert_v2_valsel`.**
  - **Metrics:** full data, val / train / test (checked):
    - residual temporal 12.81 / 13.02 / 18.98
    - lost ≥1 positive 5.01 / 5.11 / 7.08
    - spurious ≥1 positive 5.81 / 5.75 / 8.39
    - empties 0
    - kappa with official CheXpert 0.7192 overall, versus 0.7225 for the original text.
  - **Why:** it is selected on val and is the least circular variant, because no
    report-level CheXbert repair is applied.
  - **Test status:** the test lost and spurious thresholds are not met (7.08 / 8.39).
    Report this as a check. Test quality must be described as "checked", not
    "held-out".
  - **Known weakness:** 15.0% of Enlarged Cardiomediastinum positives are lost on
    val, and 6.6% of Pneumonia positives.
- **Sensitivity analyses:**
  1. `target_gilbert_v2` (Rule 3 on; test-selected). Its lost and spurious rates are
     about 1%, but only by construction (circular). Its residual is higher
     (16.5 overall). It also limits the Enlarged Cardiomediastinum loss to 2.7%.
  2. `target_original`: no prior-reference removal; the upper bound on label content.
  3. `target_combo`: the CXR-PRO-style analogue, for comparability with the
     literature.
- **Not recommended:** `target_regex`, which loses ≥1 positive in 28–41% of reports,
  and v1 `target_gilbert`, which has ~10–15% spurious positives and 27–36% verbless
  fragments. Report them as historical baselines only.
- A small blinded human read of valsel versus original is still advisable before
  locking. Automated checks cannot catch fluent rewrites that lose information, such
  as "X has decreased" becoming "X is present", or "X has resolved" becoming "No X".

Compute note: the full run took 61 min (GILBERT 578 s, sentence CheXbert 934 s,
Rule 3 1,294 s). Whole-GPU nvidia-smi peak was 16,159 / 16,384 MiB during
report-level labelling in Rule 3. torch reserved up to 21 GB, so WSL spilled into
shared memory. Fixed 2026-10-16: `CheXbertLabeler` now defaults to `max_batch_tokens=8192` and
empties the CUDA cache whenever reserved memory exceeds 6 GB. On a 20k report-length
sample (the 10k longest plus 10k random `target_original`), the whole-GPU peak was
5,893 MiB, torch reserved 6,190 MiB, and labels were 100% identical to the cache
(`chexbert_vram_check_20k.csv`). The valsel build peaked at 1,125 MiB. The CheXbert
cache is checkpointed every 50k texts.

