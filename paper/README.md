# Paper: "Does It Look at the Image? A Pre-Specified Evaluation of a Label-Conditioned Chest X-Ray Report Generator"

Build: `cd paper && latexmk -pdf main.tex supplement.tex`. `supplement.tex` (Supplement S1–S11: settings, prompts,
definitions, finding sets, access accounting, Holm families, artifact) takes its values from the run records,
freezes and design documents. Update it with them. Figures: `python3 paper/make_figures.py`. Tables: `python3 paper/make_tables.py`.
Both scripts read only committed aggregate result files.

## Experiment numbering (paper vs repository)

| Paper | Repository folder | Topic |
|---|---|---|
| Benchmark (Section III-A) | `experiments/experiment1/` | Patient-disjoint cohort |
| Experiment 1 | `experiments/experiment2/` | Ablation of G1 |
| Experiment 2 | `experiments/experiment2b/` | Revised system G-ENC |
| Experiments 3 to 8 | `experiments/experiment3/` to `experiment8/` | Same numbers |
