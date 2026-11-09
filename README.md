# CXRayGPT

A pre-registered audit of a Vicuna-based chest X-ray report generator, run on a leakage-free,
patient-disjoint MIMIC-CXR benchmark with fair baselines, factorial ablations and a one-time
test set.

![Experiment 2 test results: report quality and classification](docs/images/hero.png)

## What it does

CXRayGPT started as a multitask chest X-ray model: an XRayGPT-style vision-language model
(EVA ViT-g, BLIP-2 Q-Former, Vicuna_Radiology 7B) that predicts 14 findings, writes a report,
and can add retrieved evidence (RAG). This repository holds the experimental revision of that
system, which asks which parts actually help:

1. **Experiment 1: rebuild the benchmark.** A locked MIMIC-CXR-JPG cohort with zero
   patient, study or image overlap between splits, validated near-duplicate removal, report
   targets with prior-study references stripped, and an exact, byte-identical rebuild.
2. **Experiment 2: fair baselines and ablations.** 15 trained or derived variants x 3 seeds,
   plus two external models, scored once on the held-out test set under Holm-corrected
   families and a prespecified credit rule.
3. **Experiment 3: causal image-use audit** (code built, test phase pending). Perturbs images
   and injected labels to test whether the model reads the image or copies the label prompt.

## Key results

Test split: 2,986 studies from 289 patients, 3-seed means, paired patient-cluster bootstrap
(B = 2,000). Source: [`EXPERIMENT2_REPORT.md`](experiments/experiment2/EXPERIMENT2_REPORT.md).

| Question | Result |
|---|---|
| Does the full system write better reports than the XRayGPT recipe retrained on the same data? | Yes: CheXbert micro-F1-14 **0.322 vs 0.259**, +0.062 (97.5% CI +0.050 to +0.074) |
| Where does that gain come from? | **Injected labels.** Removing them costs 0.065; with the same labels, image tokens add +0.005 (CI -0.004 to +0.013, not detectable) |
| Does RAG help? | No. It lowers micro-F1-14 by 0.066 and RadGraph F1 by 0.032, at about 4.5x the generation time |
| Is the LLM's classifier competitive with a CNN? | No. Macro-AUROC-9 **0.666 vs 0.781** for DenseNet-121 (-0.115), and still -0.105 at matched training data |
| What helps the classifier? | Training the projection (+0.023) and the Q-Former (+0.050). Language-model supervision lowers it (-0.044) |
| How does it compare with public models on the same test cases? | Below both: released XRayGPT 0.377 and LLaVA-Rad 0.562 micro-F1-14 |

Other recorded facts:
- Experiment 1 cohort: 31,265 patients / 101,969 studies; 20 of 20 gate checks pass;
  near-duplicate method end-to-end recall 99.19% with 0 of 4,000 hard negatives confirmed.
- Experiment 2 used about 159 GPU-hours on one RTX 3080 Ti Laptop GPU (16 GB). All 53 planned
  test accesses were logged and no extra access occurred (`G_ACCESS.json`).
- Everything is scored with automated metrics (CheXbert, RadGraph, GREEN). No clinician read
  the generated reports, so none of this supports a clinical-accuracy claim.

![Ablation forest plot](experiments/experiment2/figures/ablation_forest_plot.png)

## How it works

```mermaid
flowchart LR
    IMG["Frontal chest X-ray<br/>224 px"] --> VIT["EVA ViT-g/14<br/>frozen"]
    VIT --> QF["BLIP-2 Q-Former<br/>32 query tokens"]
    QF --> PROJ["llama_proj<br/>Linear 768 to 4096"]
    PROJ --> TOK["32 image tokens"]
    PROJ --> HEAD["Classifier head<br/>14 findings"]
    QF --> LAB["C4-lab classifier<br/>cross-fitted labels"]
    LAB --> PROMPT["Prompt with<br/>predicted findings"]
    RAG["Lexical RAG<br/>evidence block (G5 only)"] -.-> PROMPT
    TOK --> LLM["Vicuna_Radiology 7B<br/>4-bit NF4 + LoRA r16"]
    PROMPT --> LLM
    LLM --> REP["Generated report"]
```

Each ablation removes one piece and is compared on the same test cases:

| Variant | What changes |
|---|---|
| G1 | Full system: image tokens + injected labels + LoRA |
| G0b | XRayGPT recipe retrained: projection only, label-free prompt |
| G2 / G2+inj | No label injection / labels added at inference only |
| G3 | Labels only, no image tokens |
| G4 | LoRA off |
| G5 | G1 + RAG evidence |
| C1 / C2 | DenseNet-121 / ConvNeXt-T image-only classifiers |
| C3 / C4 / C5 | Frozen features / + trained projection / + trainable Q-Former |
| G0a / EXT | Released XRayGPT / LLaVA-Rad, inference only |

The benchmark is protected by process as well as code:
- the cohort is frozen with SHA-256 manifests before any model is trained;
- all selection (checkpoints, thresholds, calibration, RAG settings) uses validation data only;
- test data is reachable only through the `xraybench` guard, which logs each access against a
  frozen list (`ANALYSIS_FREEZE.json`);
- minimum detectable differences were computed on validation before the test run.

## Tech stack

- **Models:** PyTorch, Hugging Face Transformers, PEFT (LoRA), bitsandbytes (4-bit NF4 QLoRA),
  EVA ViT-g / BLIP-2 Q-Former (vendored from XRayGPT), Vicuna_Radiology 7B, torchvision
  DenseNet-121 and ConvNeXt-T, LLaVA-Rad.
- **Scoring:** CheXbert labeller, RadGraph F1, GREEN (GREEN-RadLlama2-7b), GILBERT for
  removing prior-study references from report targets.
- **Statistics:** paired patient-cluster bootstrap, Holm and Bonferroni correction,
  validation-projected minimum detectable differences.
- **Data:** MIMIC-CXR-JPG 2.1.0, MIMIC-CXR reports, CXR-PRO, MS-CXR (PhysioNet credentialed),
  downloaded through a resumable, hash-verifying downloader.

## Quickstart

The unit tests and figures run without any patient data:

```bash
git clone https://github.com/shra012/CXRayGPT.git
cd CXRayGPT

# Unit tests (CPU; tests that need model weights, local data or another env are skipped)
python3 -m pytest -q tests/

# Rebuild the Experiment 2 figures from the aggregate summary JSON
python3 scripts/exp2_report_figures.py \
  experiments/experiment2/experiment2_results_summary.json \
  experiments/experiment2/figures
```

Reproducing the cohort and models needs PhysioNet credentials for MIMIC-CXR, MIMIC-CXR-JPG,
CXR-PRO and MS-CXR, the model weights listed in
[`EXTERNAL_MODELS.md`](experiments/experiment2/EXTERNAL_MODELS.md), and a 16 GB GPU.
Package lists for the four environments (`base`, `xraygpt`, `xrb-llm`, `xrb-radgraph`) are
in [`experiments/environment/`](experiments/environment/). With the data in place:

```bash
# Download reports and images (credentials from ~/.netrc)
python3 scripts/download_mimic_jpg.py --help

# Rebuild the locked Experiment 1 cohort
python3 scripts/build_experiment1_cohort.py build \
  --config experiments/experiment1/cohort_config.json

# Train a baseline classifier on train, select on val
python3 scripts/train_image_classifier.py --model densenet121 --image-size 224 \
  --epochs 1 --train-fraction 0.1 --seed 20261015
```

The Experiment 2 phases run through the queue wrappers in `scripts/run_phase*.sh`
(see [`DESIGN.md`](experiments/experiment2/DESIGN.md)).

## Project layout

| Path | Contents |
|---|---|
| `CXRayGPT1/cohort.py`, `near_duplicates.py` | Experiment 1 cohort builder and validated two-stage near-duplicate method |
| `CXRayGPT1/core.py`, `rag.py`, `cache.py` | Original multitask model, training, RAG and caching code (basis for the baselines) |
| `xraybench/` | Shared harness: data loader with test guard, metrics, bootstrap stats, generator, classifiers, scorers, perturbations |
| `xraybench/third_party/xraygpt/` | Vendored EVA ViT and Q-Former code (see `NOTICE`) |
| `scripts/` | Entry points: download, cohort build, training, generation, scoring, phase queues, figures |
| `tests/` | Unit tests |
| `experiments/experiment1/` | Frozen Experiment 1 record: report, protocol, deviations, configs, aggregate summaries, figures, checksums |
| `experiments/experiment2/` | Design, amendments, analysis freeze, final report, aggregate results, figures |
| `experiments/experiment3/` | Causal image-use audit design and frozen audit-set summaries |
| `experiments/PROGRESS.md` | Progress across all eight planned experiments |
| `results/experiment2/` | Minimum-detectable-difference records computed before test access |
| `Experimental_Revision_Plan.docx` | The revision plan these experiments follow |

## Data handling

MIMIC-CXR, MIMIC-CXR-JPG, CXR-PRO and MS-CXR are PhysioNet credentialed data. Images, report
text, manifests, predictions and model weights live in git-ignored paths and are never
committed. Only code, documentation, configs, aggregate summaries, figures and checksums are
tracked. Report text is processed with local models only, never with online LLM APIs.

## Status

| Experiment | Status |
|---|---|
| 1. Leakage-free cohort | Done, frozen 2026-10-16 |
| 2. Fair baselines and ablation | Done 2026-10-25 |
| 2b. Stronger labels and a chest X-ray image encoder | Planned, paused |
| 3. Causal image-use audit | Code built; test phase pending |
| 4-8. Grounding, RAG faithfulness, uncertainty, robustness, reader study | Planned ([`FEASIBILITY.md`](experiments/FEASIBILITY.md)) |

## Acknowledgements

Built on [XRayGPT](https://github.com/mbzuai-oryx/XrayGPT), MiniGPT-4 and BLIP-2 (Salesforce
LAVIS), with LLaVA-Rad as an external reference and CheXbert, RadGraph, GREEN and GILBERT for
scoring and target cleaning. Data from MIMIC-CXR, MIMIC-CXR-JPG, CXR-PRO and MS-CXR on
PhysioNet.

## License

No license file is included. The vendored code in `xraybench/third_party/xraygpt/` comes from
XRayGPT (CC BY-NC-SA 4.0) and carries Salesforce LAVIS BSD-3-Clause headers; see its `NOTICE`.
Model weights and MIMIC-derived data are not distributed.
