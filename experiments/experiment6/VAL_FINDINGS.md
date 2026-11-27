# Experiment 6: val findings (development set D, before freeze)

Status 2026-11-27: all val work is done; there has been **no test access and no ReXVal access**.
Design: `DESIGN.md` (verbatim draft plus promotion record). Deviations and implementation choices:
`DEVIATIONS.md`. Numbers: `val_results.json` (aggregates). Draft freeze: `ANALYSIS_FREEZE_DRAFT.json`.
All claims read "predicts **automatically defined** error". Gate V (ReXVal) has not been run yet.

## Data

- D = 3,730 val studies / 1,178 patients (valsel 2,500 + offrem 1,230), split 50/50 by patient.
  - D-fit: 1,925 studies / 589 patients.
  - D-cal: 1,805 studies / 589 patients.
- E1 (≥ 1 FA/OM over the 12 pathology labels, U-Zero) on D: 0.648. D-fit 0.671, D-cal 0.624.
- Other outcomes on D:
  - mean E1-count 0.98;
  - E-rare 0.18;
  - E1 against a U-Ones reference 0.70.
- E-GREEN on D-cal (target_original reference): mean 4.02 significant errors per report; 92.5% of
  reports have ≥ 1. Kendall τ_b with E1-count is 0.47.

## Signals (single-signal AUROC for E1, D-fit / D-cal)

| Signal | D-fit | D-cal | | Signal | D-fit | D-cal |
|---|---|---|---|---|---|---|
| U1 K-ENS3 entropy | 0.861 | 0.870 | | U4 token NLL mean | 0.822 | 0.807 |
| U1 C2 entropy | 0.855 | 0.866 | | U4 token entropy mean | 0.827 | 0.811 |
| U1 G-ENC-cls entropy | 0.856 | 0.854 | | U5 vote entropy (K = 5) | 0.844 | 0.832 |
| U2 threshold margin | 0.771 | 0.770 | | U5 disagreement with greedy | 0.856 | 0.838 |
| U2 near-threshold count | 0.797 | 0.801 | | U6a NONE-prompt flips | 0.712 | 0.697 |
| U3a report vs K-ENS3 | 0.838 | 0.828 | | U6b TTA flips | 0.584 | 0.577 |
| U3b prompt deviation | 0.824 | 0.816 | | U7 length / cap / repeat | 0.683 / 0.513 / 0.556 | 0.673 / 0.514 / 0.558 |
| U3c ensemble spread | 0.266 | 0.298 | | U8 OOD (Mahalanobis) | 0.614 | 0.571 |
| H0 legacy heuristic | 0.803 | 0.791 | | U4 finding-sentence NLL (expl.) | 0.536 | 0.493 |

U3c has AUROC below 0.5: ensemble members disagree *more* on reports without errors. It stays oriented as
designed (higher = riskier) and is reported as is.

Noise floor (C0r, 200 D studies re-decoded greedily in a different batch composition): mean 0.065
label flips per study, and 4.0% of studies have any flip. Against this floor:
- NONE prompt (U6a): 0.63 mean flips, 38.7% of studies with any flip;
- TTA (U6b): 0.22 mean flips, 14.1% with any flip;
- sampling (U5): 71.0% of studies have at least one sample that differs from greedy.

## Models (fitted on D-fit only)

- **B-best** = U1 K-ENS3 entropy (highest D-fit AUROC of the five free baselines).
- **R** = L2 logistic regression on {U1 K-ENS3, U5 disagreement}, C = 0.01.
  - CV AUROC 0.859, then 0.869 after adding U5 disagreement.
  - Selection stopped at step 3 (U3a would have added 0.0043 < 0.005). No U7 feature entered.
- Platt calibration on D-cal (isotonic as sensitivity). The label-level model (5.3) uses C = 0.1.

## D-cal results (development estimates; maps fitted on D-cal itself)

| Score | AUROC | AURC | E-AURC | ECE | Brier | E1 at 90 / 80 / 70 / 50% coverage |
|---|---|---|---|---|---|---|
| R | 0.872 | 0.341 | 0.085 | 0.042 | 0.141 | 0.586 / 0.540 / 0.490 / 0.357 |
| B-best | 0.870 | 0.341 | 0.085 | 0.035 | 0.140 | 0.585 / 0.542 / 0.492 / 0.359 |
| H0 | 0.791 | 0.395 | 0.138 | 0.083 | 0.181 | 0.587 / 0.552 / 0.521 / 0.419 |

Reference points: random AURC 0.624 (full-coverage E1 rate) and oracle AURC 0.256. R isotonic
sensitivity: AURC 0.337, ECE 0.019.

Paired patient-cluster bootstrap on D-cal (B = 2,000, R and maps fixed):

| Contrast | Point | 95% CI | Holm |
|---|---|---|---|
| ΔAURC R − B-best (F1) | −0.0007 | [−0.0026, 0.0012] | not rejected |
| ΔAURC R − H0 (F1) | −0.054 | [−0.069, −0.040] | rejected |
| ΔAUROC R − B-best (F2) | +0.002 | [−0.002, +0.006] | not rejected |
| ΔAUROC R − H0 (F2) | +0.081 | [+0.060, +0.105] | rejected |

Other D-cal properties of R:
- Calibration: cross-fitted ECE 0.039 and slope 0.99 (in-sample slope 1.00, CI [0.91, 1.10]).
- Selective risk: E1 falls by 0.084 at 80% coverage (CI [0.075, 0.095]); monotonicity share 1.0.
- Optimism of R's AUROC (200 refits, features fixed): −0.0006, i.e. negligible.

**Development gate preview** (the gate is decided on test):
- G6-a **fails**: R does not beat B-best.
- G6-b passes: ECE ≤ 0.05 and the slope CI includes 1.
- G6-c passes: monotone selective risk.
- G6-V is pending ReXVal.

If this holds on test, the design 8 claim is "a simple classifier-based score (K-ENS3 entropy) gives
calibrated selective reporting; the learned model adds nothing". The legacy heuristic is clearly
outperformed.

## Bands (frozen thresholds, D-cal)

- τ_A = 0.563 (selective E1 ≤ 0.5 × the overall rate) and τ_X = 0.971 (90% coverage).
- auto-draft: 44.7% of reports, E1 rate 0.311;
- mandatory review: 45.3%, E1 rate 0.856;
- abstain: 10.0%, E1 rate 0.967.

False reassurance on D-cal (development preview of design 10): the auto-draft band holds 251 reports
with E1 = 1, carrying 334 label-level errors. By primary category (frozen Exp 3 7.1 rules, with the
NONE / TTA outputs as counterfactuals):
- prompt copying 87.7%;
- visual neglect 10.8%;
- language 1.2%;
- image misread 0.3%.

The reassuring-but-wrong reports are mostly cases where the generator repeats a wrong injected label.

## Subgroups and sensitivities (D-cal, descriptive)

- View: AP has E1 0.75, ECE 0.028, AUROC 0.85; PA has E1 0.45, ECE 0.079, AUROC 0.85.
- Reference normal vs abnormal: this is the main caveat.
  - Reference-normal studies (no positive pathology label): E1 0.078, AUROC 0.97, but R
    over-predicts (mean risk 0.36, ECE 0.28).
  - Reference-abnormal studies: E1 0.94 and AUROC **0.50**.
  - So, within D, much of R's discrimination separates "the reference has findings" from "it does
    not". Within abnormal studies R does not rank errors. The test report must state this.
- Official-validate vs carve-out: AUROC 0.872 / 0.872; ECE 0.053 / 0.049. Official-validate only:
  R AURC 0.343 vs B-best 0.343.
- U-Ones outcome (prevalence 0.676): R AUROC 0.866; AURC R 0.4044 vs B-best 0.4045.
- E-GREEN count-AURC: R 2.661, B-best 2.661, H0 2.772 (oracle 1.956, random 4.025).
- Label level (F4): model macro-AUROC 0.814 vs K-ENS3 margin 0.758, Δ +0.057 [+0.044, +0.068].
  Pooled ECE 0.016.

## MDD (design 9.2, scaled to test)

- Scaling: D-cal ICC(E1) 0.88 and deff 8.6 (effective N 210). Test: m\* 22.2, deff 19.6,
  effective N 152.
- Test MDDs (80% power):
  - ΔAURC R − B-best 0.0032 (the D-cal effect 0.0007 is below it: **underpowered, stated in
    advance**);
  - ΔAUROC R − B-best 0.0070;
  - ΔAURC R − H0 0.025 and ΔAUROC R − H0 0.039 (the D-cal effects of 0.054 and 0.081 exceed them).

## G1 comparison (D11, descriptive; same D studies, G1's own E1 = 0.673)

AUROC on D for G1:
- U1 C4-lab 0.847; U1 G1-cls 0.818;
- U3a vs K-ENS3 0.859; U3b prompt deviation 0.795;
- U4 NLL 0.807; U4 entropy 0.816;
- U7 length 0.720; H0 0.779.

Unexpectedly, prompt deviation still carries signal for G1 (0.80). Where G1 departs from its
prompt, it errs more often, even though G1 ignores the image (Exp 3).

## Compute

Val GPU wall time (`logs/gpu_hours.jsonl`): **15.96 GPU-h**. This includes 1.65 h of smoke runs
(slowed by host contention before a reboot) and a 0.3 h partial run lost to an OOM (D-E6-3). By
job:
- U5 sampling 5.90 h, GREEN on D-cal 5.24 h;
- NONE + C0r 1.49 h, TTA 1.15 h + cache 0.11 h;
- rescoring 0.24 h, G1 rescoring 0.14 h, CheXbert 0.03 h.

Test is planned at about 10 h, so the projected Exp 6 total is about 26 of the 30 GPU-h ceiling.

## What remains before test

1. ReXVal gate V: one guarded access (D10), `scripts/exp6_rexval.py label → green → radgraph → gate`.
   It decides the primary outcome by the fixed fallback.
2. User go-ahead, then rename `ANALYSIS_FREEZE_DRAFT.json` to `ANALYSIS_FREEZE.json` (adding the
   ReXVal outcome), and commit `DESIGN.md` as promoted.
3. Test accesses T1-T9 (`scripts/exp6_run.py test T1..T9 --test-run --reason ...`). Planned total
   **10 logged accesses**, ReXVal included.
