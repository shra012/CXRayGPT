# Experiment 6: ReXVal metric validation (gate V)

One guarded access (D10), test_access_id `dbec026024d94c0c86ffed9b2b7dfb54`. Local scorers only (CheXbert, GREEN, RadGraph); nothing tuned on ReXVal. Aggregates only.

Pairs: 200 (50 studies x 4 candidates); 95% CIs: cluster bootstrap over studies, B = 2,000.

| Check | Kendall tau_b [95% CI] | Rule | Result |
|---|---|---|---|
| V1: E1-count vs radiologist mean significant errors | 0.414 [0.286, 0.522] | >= 0.3 and CI > 0 | pass |
| V2: FA count vs false finding | 0.453 [0.312, 0.571] | reported | |
| V2: OM count vs omitted finding | 0.328 [0.163, 0.474] | reported | |
| V4: GREEN significant count | 0.744 [0.661, 0.810] | >= 0.3 and CI > 0 | pass |
| anchor: bleu2 (negated) | 0.428 [0.283, 0.546] | no rule | |
| anchor: radgraph_f1 (negated) | 0.572 [0.457, 0.668] | no rule | |

V3: AUROC of E1-count for 'radiologist mean above the ReXVal median' = 0.698 (95 pairs above).

Descriptive: radiologist mean significant errors 1.17 per pair; E1-count mean 0.78; share E1 >= 1 0.415.

Overlap with the locked cohort (aggregate counts of ReXVal studies): in_test 48, test_patients 39, in_val 0, in_train 0, not_in_cohort 2.

## Decision (design 3.2 fallback, fixed in advance)

- Primary outcome: **E1**
- Wording: automatically defined error
- GREEN scope: D-cal + test B2 subset (D3 default)
- G6-V: pass
