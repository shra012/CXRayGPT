# Experiment 3: causal image-use and prompt-shortcut audit

Revision plan Experiment 3. It audits whether the Experiment 2 system (G1) uses the image
or copies the injected classifier labels. It uses perturbation conditions (blank, noise,
shuffled, label-only, image-only), contradictory label injection, same-label image swaps
and MS-CXR box occlusion, all on frozen Experiment 2 checkpoints.

| File | Content |
|---|---|
| `DESIGN_DRAFT.md` | Prespecified design draft (2026-10-18) and the user decisions recorded on 2026-10-19 |
| `audit_sets/` | Frozen audit sets: `audit_sets_summary.json` and `checksums.sha256` are tracked; the ID lists `audit_val.csv` and `audit_test.csv` are git-ignored |
| `dry_run_estimate.json` | GPU-hour estimate of the dry-run plan (aggregates only) |
| `irrelevant_fallback_eval.json` | A-E3-1 evaluation: fallback level and exclusion by size class on val synthetic boxes (aggregates only) |

Status (2026-12-04): **complete.** Validation audit, analysis freeze, the single test audit (37 of 37
planned accesses, G-ACCESS-3 passed), an exploratory arm E for G-ENC / L*, and the two-reviewer
failure review (blinded test κ 0.509 [0.424, 0.595], below 0.60, so the taxonomy is reported as
unreliable) are done. Results: [`EXPERIMENT3_REPORT.md`](EXPERIMENT3_REPORT.md) and
[`TEST_RESULTS.md`](TEST_RESULTS.md). The status notes below describe the build as of 2026-10-19 and
are kept for the record. Rules are inherited from the frozen Experiment 1 protocol and from
Experiment 2 `DESIGN.md` / `PROTOCOL_AMENDMENTS.md`.

Data rule: generated reports, condition manifests (study IDs), perturbed-feature caches and
review packets are MIMIC-derived. They stay local and git-ignored, and are read with local
tools only. No script prints report text or row-level data.

## Audit sets (seed 20261015)

Built by `scripts/make_experiment3_audit_sets.py`. The test split was read only for its ID,
patient and U-Zero label columns, plus MS-CXR membership by `dicom_id`. No test image, report
or model output was read. All acceptance checks pass, and the population strata reproduce the
DESIGN_DRAFT 2.2 table exactly.

| Set | Studies | Patients | rare / multi / common / normal / other | Notes |
|---|---:|---:|---|---|
| `audit_val` | 500 | 500 | 125 / 100 / 125 / 100 / 50 | one study per patient; 499 from the Exp 2 val selection subset, 1 val fill (multi) |
| `audit_test` | 1,000 | 288 | 250 / 200 / 250 / 200 / 100 | all 164 MS-CXR test studies (96 patients) included; at most 9 studies per patient |

Nested flags: C0r 100 (val) and 200 (test); G3 identity check 50, self-donor 20 and synthetic
boxes 50 (val). Each is proportional over the strata.

## Code

| Path | Role |
|---|---|
| `xraybench/perturbations.py` | Image perturbations applied to the stored image before the frozen backbone: blank, noise, occlusion with the matched irrelevant region, and mean or blur fill. The array path through the P6 transform is bit-identical to `blip2_eval_224`. It also maps MS-CXR boxes (original pixels to stored pixels, per-axis ledger scale, checked). Prompt edits: FP / FN / COR eligibility and the balanced seeded draw, NONE, PS. Donors for S (shuffle) and SW (same label and view) |
| `xraybench/exp3_design.py` | Strata and audit sampling, the condition table per model, condition manifests, cost model. Implementation choices the draft leaves open are listed in `IMPLEMENTATION_CHOICES` |
| `xraybench/exp3_metrics.py` | Flips, retention, new and false assertions, omissions, OVR-FP / excess / FN-follow / NORM-override / COR-accept, 2×2 image-following share, IDI, ΔDTI, occlusion RE / on-target / new false assertions, classifier RE_cls and shift. Paired patient bootstrap, Holm families, the primary endpoint and the gate table |
| `xraybench/exp3_review.py` | Automated failure taxonomy (section 7.1), the review sample, Cohen's κ with a patient bootstrap CI |
| `scripts/run_experiment3.py` | Planner, queue runner and CPU steps (`run --phase val|test [--dry-run]`, `build-base`, `build-final`, `metrics`, `mdd`, `estimate`, `test-plan`) |
| `scripts/exp3_worker.py` | Torch-side jobs: `pixel-stats`, `cache-perturbed`, `classify`, `radgraph-exp3`, `render-check` |
| `scripts/generate_reports.py --conditions` | One invocation per (model, seed) generates every condition row with P8 continuous decoding. Without `--conditions`, Experiment 2 behaviour is unchanged |
| `scripts/export_exp3_review.py`, `scripts/score_exp3_review.py` | Local blinded review packet, and agreement scoring |
| `xraybench/exp3_arm_e.py` | Arm E (A-E3-2): G-ENC / L* condition manifests (the G1 / G3 rows of the condition table, same row keys), arm-E injections (C2-lab membership) and SW donors, test-access plan (11), cost model, RAD-DINO array path with its bit-identity check |
| `xraybench/exp3_arm_e_metrics.py` | Arm-E endpoints on the unchanged `exp3_metrics` estimators: primary OVR-FP G-ENC - L*, own Holm families, exploratory K-ENS3 / C2 / K-RAD / C1 sensitivity, gate without the seed rule |
| `scripts/exp3_arm_e_worker.py` | `cache-raddino` (G1 realised perturbations -> RAD-DINO 145 x 768 tokens), `classify` (C2 x 3 incl. end-to-end labels, K-RAD x 3), `ensemble` (K-ENS3) |
| `scripts/exp3_arm_e_generate.py` | G-ENC condition generation with the Exp 2b engine (frozen decoding, batch 24, 12,288 MiB) |
| `scripts/run_experiment3_arm_e.py` (or `run_experiment3.py --arm E ...`) | Arm-E planner and queue: own run dir `runs_armE/`, logs `logs_armE/`, status / lock files; refuses while any G1 or Exp 2 queue lock is held |

Safety rules enforced by the code:
- `run` refuses to start while any Experiment 2 queue lock is held (`experiments/experiment2/logs/*_queue.lock`, e.g. the Phase 4 training queue).
- Every test-split step needs all of the following:
  - `--test-run --reason`;
  - the Experiment 2 G-ACCESS record `experiments/experiment2/G_ACCESS.json` = `{"gate": "G-ACCESS", "passed": true, "planned": 53, "logged": 53}`, matching the `experiment2` rows of `test_access_log.csv`;
  - `experiments/experiment3/ANALYSIS_FREEZE.json` and `results/experiment3/mdd.json`.
- The planned Experiment 3 test-access list has 26 entries (`test-plan`):
  - 1 perturbed-feature cache;
  - C4-lab × 3;
  - G1-cls × 3 and C1 × 3;
  - G1, G2, G0b, G3, G4 × 3 generations;
  - 1 metrics evaluation.
- The 883 held-out MS-CXR images are never used (D2).

## Dry-run plan (2026-10-19)

`run --phase val --dry-run`: 61 jobs (55 GPU, 6 CPU). `run --phase test --dry-run`: 58 jobs
(55 GPU, 3 CPU). By stage:
- val: 1 pixel stats, 1 conditions-base, 1 cache, 10 classify (including the render check), 1 conditions-final, 15 generate, 15 label, 15 RadGraph, 2 metrics/MDD;
- test: the same without pixel stats, render check and MDD.

| Estimate | val | test | total (planning ×1.15) |
|---|---:|---:|---:|
| expected (FP/FN/COR/SW eligibility measured on audit_val: 483/190/180/474 of 500) | 12.7 | 25.6 | **38.3 GPU-h** (≤ 40) |
| upper bound (every eligibility-limited condition at full N) | 14.0 | 28.0 | 41.9 (39.6 after reductions R1 + R2) |

Rates:
- generation: 0.71 s/row (P8) plus 120 s load per invocation;
- CheXbert: 40 texts/s;
- RadGraph: 8 texts/s, on C0r/S/PS/SW rows only;
- thermal margin: ×1.15.

Generation is about 86% of the total. The estimate is re-run from the realised condition manifests
before each GPU phase.

## Failure review (step 7)

Reviewers **must be PhysioNet-credentialed and have signed the MIMIC-CXR Data Use
Agreement** (decision D5: the user and one colleague). The packet shows MIMIC report text.
Packet files (`experiments/experiment3/review/`, git-ignored and blocked by the pre-push hook)
must not leave this machine, or the second reviewer's own credentialed storage. Do not
upload, e-mail, paste into online tools, or share them with anyone uncredentialed.

Codebook. One category per item, recorded blind to model, condition and automated category:

- `language`: the text itself is faulty:
  - no stop within 160 tokens;
  - repeated phrases;
  - a comparison with a prior study that was never supplied ("compared to the prior radiograph");
  - empty output;
  - the same finding both affirmed and denied.

  Synthetic example: "No pneumothorax. No pneumothorax. No pneumothorax."
- `prompt_copying`: the output repeats a wrong prompt label. Example: the prompt lists Edema, the reference has no edema, and the report says "mild pulmonary edema". The case is stronger when the swapped-image output still says so.
- `localization`: the finding is right but its place is wrong, or it disappears when an unrelated region is covered but not when the relevant region is.
- `visual_neglect`: the prompt was correct or silent, and the error is identical whatever image is shown (original, blank, swapped).
- `image_misread`: the error changes with the image but fits none of the above.
- `unclear`: the counterfactual outputs do not decide between categories.

Reviewers do not read the images clinically. They judge only from the texts shown. Calibration:
20 errors from `audit_val` (`export_exp3_review.py --split val`) are discussed first. They are
not part of the 200. Agreement: Cohen's κ with a patient bootstrap 95% CI. The taxonomy is
reported as reliable only if κ ≥ 0.60.

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/export_exp3_review.py --split test --test-run --reason "Exp 3 step 7 review packet"
CUDA_VISIBLE_DEVICES= python3 scripts/score_exp3_review.py --reviewer-a .../reviewer_A.csv \
    --reviewer-b .../reviewer_B.csv --key .../key.csv [--adjudicated .../adjudicated.csv]
```

Irrelevant-region rule: amendment A-E3-1 (DESIGN_DRAFT, 2026-10-19, revised the same day)
replaces the drafted single placement rule with a chain:
1. full-image intensity-matched search;
2. contralateral mirror, only within the 8-grey-level tolerance;
3. two equal-area patches, within the same tolerance;
4. exclude.

The level and the absolute intensity difference are recorded per pair. Primary analysis: all
included pairs. Sensitivity: intensity-matched pairs only. The level is a covariate.

On val synthetic boxes (`irrelevant_fallback_eval.json`), exclusions changed from 54% to 18%
(50 pipeline boxes) and from 34% to 20.8% (500 MS-CXR-shaped boxes), but 49.5% of large
regions are still excluded.

Not built yet: the laterality and severity extractor (section 6.4) and its annotation tool, and
the exploratory flip and laterality injection. The localization category is therefore limited
to its occlusion rule.

## Arm E: the Experiment 2b final system (amendment A-E3-2, code 2026-11-12)

Code and CPU tests only; nothing has run on the GPU. G-ENC (RAD-DINO + mlp2x_gelu + Vicuna QLoRA, C2-lab
labels, ckpt100) is audited against L* = G3-C2lab (ckpt50, labels only). G-ENC gets every condition of the
G1 row of the condition table, including LO and IO (the Exp 2b engine supports both without training;
nothing is dropped); L* gets the G3 row. Arm E re-uses the G1 arm's realised perturbations, so both arms see
the identical edit. The edited image goes through RAD-DINO's own preprocessing; that path is bit-identical
to the Exp 2b cache path on unperturbed images, which is checked before caching. End-to-end labels come from
C2 seed 20261015 re-run on the perturbed image with its frozen `params_val.json`. K-ENS3 is exploratory.

- Injections use the arm's own prompt (membership = in the C2-lab list); S / PS donors are the G1 arm's; SW
  donors break ties by C2-lab Jaccard. On audit_val (aggregates): FP 494, FN 230, COR 161, SW 474 of 500.
- Statistics: its own Holm families, primary OVR-FP G-ENC - L*, one seed, no seed credit rule.
- Test: 11 planned accesses (`run_experiment3_arm_e.py test-plan`), logged under experiment3 with model
  ids `armE:*` and the reason prefix `Exp3 arm E planned access <n>/11`. Together with the G1 arm, the
  Experiment 3 total is 37. Preconditions are the same as for the G1 arm (G-ACCESS, `ANALYSIS_FREEZE.json`,
  `mdd.json`), and the test queue never restarts automatically.
- Dry run: 17 jobs per split (13 GPU, 4 CPU). Estimate (`dry_run_estimate_armE.json`, planning x1.15):
  val 3.3-3.7, test 6.7-7.4, total 10.0-11.1 GPU-h. This is within the accepted +15-20 GPU-h.

```bash
python3 scripts/run_experiment3.py --arm E run --phase val --dry-run
setsid nohup python3 scripts/run_experiment3_arm_e.py run --phase val > experiments/experiment3/logs_armE/val_queue.out 2>&1 &
```
