# Experiment 4: freeze addendum (2026-11-20)

Written after the user decisions of 2026-11-20 and before any pool-confirm or test-part access.
`ANALYSIS_FREEZE.json` is unchanged; this addendum (`FREEZE_ADDENDUM.json`) adds:

* the code commit and per-file SHA-256 of the Experiment 4 code used for the single-use runs;
* family B (A-E4-4, border-robust, secondary) with its MDDs (`results/experiment4/mdd_addendum.json`);
* A-E4-5: exploratory attribution methods dropped; G-ENC, K-RAD, K-ENS3 built for the test part,
  with thresholds inherited from G-FUSE / K-ENS2;
* planned accesses: pool-confirm 18 (`exp4_holdout_access_log.csv`, stage confirm), test part 21
  (`experiments/test_access_log.csv`, guard, experiment4); GREEN on pool-confirm for G-FUSE only (R3),
  none on the test part.

Accesses logged at the addendum: pool-dev 18, pool-confirm 0, test part 0.
