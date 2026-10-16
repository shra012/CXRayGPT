# Experiment 2 deviations

Experiment 1's `DEVIATIONS.md` is frozen; its checksum is recorded in `FREEZE.md`.
Experiment 2 deviations are logged here.

## D-E2-1 (2026-10-16): A6 escalation triggered but not applied (user decision)

- **Rule (A6, prespecified):** if DenseNet-121 trained on the full locked train
  beats the same model on the nested 50% prefix by more than 0.005 val
  macro-AUROC-9, or by more than 0.01 on any of the 9 labels, download the train
  remainder and retrain the classifiers on all of official train.
- **Observed (val only, seed 20261015):** 0.8359 vs 0.8287, so Δ = +0.0072.
  The paired patient bootstrap gives 95% CI [+0.0051, +0.0093]. Three labels
  were over 0.01: Lung Opacity +0.0114, Pneumonia +0.0194, Support Devices
  +0.0137. The rule triggered (`a6_check.json`).
- **Decision:** the user chose not to escalate. All classifiers stay on the
  prespecified locked train (the Experiment 1 train subset, 87,765 studies).
  No test data had been accessed when this was decided.
- **Impact:**
  - Image-only baselines (C1, C2, C1-512) are probably below their full-MIMIC
    performance. Our val estimate of the shortfall is about 0.007
    macro-AUROC-9 for each doubling of data. Any extrapolation beyond that is
    an assumption.
  - The direction of bias in P-cls (G1-cls trained on 40% vs C1 on the locked
    train) is unchanged by this decision: the comparator still has more data
    than the system.
- **Reporting:** this deviation and the A6 numbers are stated wherever
  classifier results are reported. Claims are about the locked training set,
  not full MIMIC-CXR. Absolute AUROCs are not compared with published
  full-MIMIC baselines as evidence.
