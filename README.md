# XRayGPT revision experiments

Code and records for the experimental revision plan
(`Experimental_Revision_Plan.docx`): grounded multitask chest X-ray reporting
with Vicuna and retrieval-augmented generation, rebuilt on a leakage-free
MIMIC-CXR benchmark.

Progress across all eight experiments is tracked in
[`experiments/PROGRESS.md`](experiments/PROGRESS.md); what can and cannot be
done without clinical readers is in
[`experiments/FEASIBILITY.md`](experiments/FEASIBILITY.md).

## Layout

| Path | Contents |
|---|---|
| `CXRayGPT1/cohort.py` | Experiment 1 cohort builder: official splits, carve-out, train subset, holdout, label policy, report targets, duplicate audit, gate checks |
| `CXRayGPT1/near_duplicates.py` | Validated two-stage near-duplicate image method (amendment v3) |
| `CXRayGPT1/core.py`, `rag.py`, `cache.py` | Legacy model, training, RAG and caching code (basis for Experiment 2 baselines) |
| `CXRayGPT1/config/` | Legacy runtime paths (machine-specific) |
| `scripts/` | Command-line entry points: downloads, cohort build, train subset, power analysis, label audit, report-target cleaning (GILBERT v2), CheXbert labelling, validations |
| `tests/` | Unit tests (`python3 -m pytest -q tests/`) |
| `experiments/experiment1/` | Frozen Experiment 1 record: report, protocol, deviations, configs, aggregate summaries, figures, checksums |
| `experiments/environment/` | Hardware and frozen package lists |

## Experiment 1 (complete, frozen 2026-10-16)

Start with [`experiments/experiment1/EXPERIMENT1_REPORT.md`](experiments/experiment1/EXPERIMENT1_REPORT.md),
then `EVALUATION_PROTOCOL.md`, `FREEZE.md` and `DEVIATIONS.md`. Rebuild the
locked cohort with:

```bash
python3 scripts/build_experiment1_cohort.py build \
  --config experiments/experiment1/cohort_config.json
```

## Experiment 2 (complete 2026-10-25)

Fair baselines and factorial ablation. Start with
[`experiments/experiment2/EXPERIMENT2_REPORT.md`](experiments/experiment2/EXPERIMENT2_REPORT.md)
(co-primaries, Holm families, credit-rule verdicts, claim control), then
`DESIGN.md`, `PROTOCOL_AMENDMENTS.md`, `DEVIATIONS.md` and `BUDGET_LOG.md`.
Aggregates are in `experiment2_results_summary.json`; figures in
`experiments/experiment2/figures/` (rebuilt by `scripts/exp2_report_summary.py`
and `scripts/exp2_report_figures.py`).

## Data handling

MIMIC-CXR, MIMIC-CXR-JPG, CXR-PRO and MS-CXR are PhysioNet credentialed data.
They live under `data/` and in the git-ignored `locked_cohort*/` and CSV
outputs, and are never committed. Only code, documentation, configs,
aggregate summaries, figures and checksums are tracked. Report text must stay
on this machine and be processed with local models only.
