# Experiment 1: protocol deviations

## 2026-10-16: report-target (v2) rules iterated on test-split aggregates

**What happened.** The acceptance targets for the candidate report target
`target_gilbert_v2` were phrased on the official test split. They were: residual
core temporal ≤ ~25%, reports losing ≥1 CheXbert positive ≤ ~6%, reports gaining ≥1
spurious positive ≤ ~8%, and empties ≈ 0. Rule iterations iter0–iter5, the decision
to adopt Rule 3 (CheXbert-guided report-level repair) and the choice of Rule 3
variant were therefore all made on aggregate metrics computed on the 2,993 test
studies (`--limit 3000`). The protocol forbids tuning anything on test. No row-level
test text was viewed, and the only data involved were report text, its CheXbert
labels and aggregate counts. No image model and no test images were involved. Train
and val were not used during tuning. Details are in
`report_targets/TARGET_RULES_v2.md` (Iteration log).

**Impact.** The target-construction rules are deterministic and have no learned
parameters, and they are applied identically to every split. However, the choice
between rule configurations, in particular adopting Rule 3, was driven by the test
split failing the lost and spurious thresholds. Test-split quality metrics for the
report targets (residual temporal, lost and spurious positives, fragments) are
therefore **not an untouched estimate**. Report-target quality on test must be
described as **"checked", not "held-out"**. This affects only how the report targets
are described. It does not affect the cohort, the images or the labels used for model
evaluation.

**Remedy: val replay.** Every iteration was replayed deterministically from the
caches (GILBERT sentence cache, CheXbert hash cache, and each iteration's rules module
reconstructed from saved copies). The replays covered val (11,767 studies, the primary
selection split) and a seeded 20% subject-level train sample (11,981 subjects,
39,433 studies; seed 20261015). Fidelity was checked first: test was re-evaluated in
the same runs, and all 7 original test-tuned iterations reproduced **exactly**. The
train sample also matches the full train split for the final configuration within
0.35 pp. Results are in `report_targets/v2_iterations/iteration_metrics_by_split.json`.

The decision rules were written down before any val-specific replay number was viewed
(2026-10-16 02:11; the first val result arrived 02:19). They encode the criteria used
on test. Disclosure: overall (all-split, which includes val) aggregates of the final
and no-Rule-3 configurations had already been seen when they were written. The rules
are:

- (A) Acceptance, applied to val: the four targets above.
- (R1) A phrase-rule change is kept if val residual falls and neither lost nor spurious
  rises by more than 0.5 pp.
- (R2) The iter5 change is a correctness fix and is kept regardless.
- (R3) Rule 3 is adopted only if the best configuration without Rule 3 fails (A) on lost
  or spurious.
- (R4) The Rule 3 variant chosen is the one meeting (A) with the lowest residual.
- (F) The final configuration is the one meeting (A) with the lowest residual.

| decision | made on test | val replay | same |
|---|---|---|---|
| D1 keep iter1 phrase rules + per-rule fallback (val residual 20.64 → 14.83; lost +0.18, spurious +0.18 pp) | keep | keep | yes |
| D2 adopt Rule 3 on iter1 rules (iter1 on val: residual 14.83, lost 4.96, spurious 5.88, so (A) is met) | adopt | **not adopt** | **no** |
| D3 Rule 3 variant on iter1 rules (val residual: revert-only 20.18 vs partial 18.23) | partial (iter3) | partial | yes |
| D4 keep iter4 phrase rules (val residual 14.83 → 12.71; lost +0.05, spurious −0.05) | keep | keep | yes |
| D5 iter5 correctness fix (val residual 12.71 → 12.81) | keep | keep | yes |
| D6 adopt Rule 3 on iter5 rules (iter5 on val: 12.81 / 5.01 / 5.81 / 0, so (A) is met) | adopt | **not adopt** | **no** |
| D7 Rule 3 variant on iter5 rules (val residual: revert-only 18.31 vs partial 16.48) | partial (iter5r) | partial | yes |
| F final configuration | iter5r (with Rule 3) | **iter5 (no Rule 3)** | **no** |

Run on test, the same decision rules reproduce every original decision. The
divergence arises because val (and train) have far fewer prior-study references than
test: original residual is 69.9% on val versus 88.4% on test. As a result, the
configurations without Rule 3 already meet the lost and spurious thresholds on val.

**Consequence.** The val-selected variant, iter5 rules without Rule 3, was built for
all splits as `target_gilbert_v2_valsel` (`report_targets/targets_v2_valsel.csv.gz`;
summary key `v2_valsel`). It becomes the **recommended primary report target**. The
test-selected `target_gilbert_v2` (with Rule 3) is kept as a sensitivity analysis.
Results for `target_gilbert_v2_valsel`:

| split | residual core temporal | residual comparison terms | lost ≥1 positive | spurious ≥1 positive | any label change | empty |
|---|---|---|---|---|---|---|
| val | 12.81 | 7.26 | 5.01 | 5.81 | 23.19 | 0 |
| train | 13.02 | 7.29 | 5.11 | 5.75 | 23.09 | 0 |
| test (checked) | 18.98 | 10.42 | 7.08 | 8.39 | 31.24 | 0 |

On test, the lost (7.08 > 6) and spurious (8.39 > 8) thresholds are not met. This is
reported as a check, not used for selection. Known weakness: per-label loss of
Enlarged Cardiomediastinum positives is 15.0% on val. GILBERT v1 shows the same
pattern at 13.5% overall, and Rule 3 reduced it to 2.7%.

## 2026-10-16: Rule 3 circularity and the independent check

Rule 3 (used only in the sensitivity variant `target_gilbert_v2`) repairs reports
using CheXbert report-level label agreement with `target_original`. The evaluation
uses that same quantity, so after Rule 3 the lost and spurious rates are partly zero
by construction and are not an independent estimate of label preservation. Rule 1
also uses CheXbert at sentence level, so even `target_gilbert_v2_valsel` is not fully
independent of the evaluating labeler, though it is less circular.

**Independent check.** Agreement with the official MIMIC-CXR CheXpert labels, which
come from a rule-based labeler (NegBio/CheXpert) and not CheXbert: mean Cohen's kappa
over 14 labels, positive vs not (U-Zero), overall / test.

| variant | kappa (overall / test) |
|---|---|
| target_original | 0.7225 / 0.6839 |
| target_regex | 0.6303 / 0.5828 |
| target_gilbert | 0.7108 / 0.6703 |
| target_combo | 0.7004 / 0.6563 |
| target_gilbert_v2_valsel | 0.7192 / 0.6835 |
| target_gilbert_v2 (Rule 3) | 0.7247 / 0.6866 |

Both v2 variants agree with the independent labeler about as well as the uncleaned
text does. A blinded human read is still advisable before the targets are locked.
