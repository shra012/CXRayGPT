# Paper: "Does It Look at the Image? A Pre-Registered Evaluation of a Label-Conditioned Chest X-Ray Report Generator"

Build: `cd paper && latexmk -pdf main.tex`. Figures: `python3 paper/make_figures.py`. Tables: `python3 paper/make_tables.py`.
Both scripts read only committed aggregate result files.

## Experiment numbering (paper vs repository)

| Paper | Repository folder | Topic |
|---|---|---|
| Benchmark (Section III-A) | `experiments/experiment1/` | Leakage-free cohort |
| Experiment 1 | `experiments/experiment2/` | Ablation of G1 |
| Experiment 2 | `experiments/experiment2b/` | Revised system G-ENC |
| Experiments 3 to 8 | `experiments/experiment3/` to `experiment8/` | Same numbers |
