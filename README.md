# CXRayGPT

A pre-registered evaluation of a label-conditioned, Vicuna-based chest X-ray report generator:
a leakage-free, patient-disjoint MIMIC-CXR benchmark, factorial ablations, a causal image-use
audit, localization, retrieval faithfulness, selective reporting, external validation and
robustness, each with a frozen analysis plan and single-use, logged test access.

**Status (2026-12-04): all eight experiments are complete.** Summary for readers outside the
project: [`docs/CXRayGPT_Revision_Status_Report_2026-12-04.docx`](docs/CXRayGPT_Revision_Status_Report_2026-12-04.docx).

## What it does

CXRayGPT started as a multitask chest X-ray model (here **G1**): an XRayGPT-style
vision-language model (EVA ViT-g, BLIP-2 Q-Former, Vicuna_Radiology 7B with LoRA) that predicts
14 findings, injects the predicted labels into its prompt, writes a report, can add retrieved
evidence (RAG) and scores hallucination risk. This repository holds the experimental revision
of that system. It asks which parts actually help, rebuilds the system from the answer
(**G-ENC**), and then tests the stronger claims one at a time:

1. **Experiment 1: rebuild the benchmark.** A locked MIMIC-CXR-JPG cohort with zero
   patient, study or image overlap between splits, validated near-duplicate removal, report
   targets with prior-study references stripped, and an exact, byte-identical rebuild.
2. **Experiment 2: fair baselines and ablations.** 15 trained or derived variants x 3 seeds,
   plus two external models, scored once on the held-out test set under Holm-corrected
   families and a prespecified credit rule.
3. **Experiment 2b: revised system.** RAD-DINO image encoder and ConvNeXt-T labels (G-ENC),
   chosen on validation, tested once.
4. **Experiment 3: causal image-use audit.** Image swaps, injected false labels, "normal"
   instructions and region occlusion against labels-only twins; two-reviewer failure taxonomy.
5. **Experiment 4: localization.** Pointing game on MS-CXR boxes against an anatomical prior.
6. **Experiment 5: retrieval and citation grounding.** Image-retrieved exemplars, a validated
   NLI judge of evidence support, contradicting-evidence injection.
7. **Experiment 6: selective reporting.** Uncertainty risk score, risk–coverage, calibration,
   with the error metric validated against radiologists (ReXVal).
8. **Experiment 7: external validity, subgroups, robustness.** IU X-ray, VinDr-CXR,
   CheXpert valid; view and acquisition subgroups; six image corruptions at three levels.
9. **Experiment 8: operational cost.** Latency, throughput, memory, reproducibility.

## Key results

MIMIC-CXR test split: 2,986 studies from 289 patients; paired patient-cluster bootstrap
(B = 2,000), Holm within pre-registered families. Main metric: CheXbert micro-F1-14.

| Exp. | Question | Result | Verdict |
|---|---|---|---|
| 2 | Where does G1's gain come from? | Injected labels +0.065 (credited); image tokens +0.005 (n.s.); RAG −0.066; LLM classifier head 0.666 vs DenseNet-121 0.781 macro-AUROC | Labels, not image |
| 2b | Better system? | G-ENC **0.481** vs G1 0.307 (+0.174 [0.156, 0.192]); LLaVA-Rad 0.562; RadGraph F1 0.219 (LLaVA-Rad 0.197) | Positive |
| 3 | Does it use the image? | Image-swap index 0.159 (G1 −0.003); false-label following 0.106 vs labels-only 0.240; "normal" instruction obeyed 52%; reviewer κ 0.509 < 0.60 | Image-dependent, not grounded |
| 4 | Does it localize? | ΔPG vs anatomical prior: G-FUSE −0.318 [−0.358, −0.276]; G-ENC −0.508 (test part); classifiers +0.08 to +0.11 but fail the gate | Negative |
| 5 | Does retrieval help? | −0.008 [−0.018, 0.002] n.s.; judge gate fails (entailment precision 0.578 < 0.80); Contamination@3 0.645 | Negative |
| 6 | Can uncertainty flag errors? | ReXVal τ_b 0.414 (metric valid); risk score AUROC 0.784 vs classifier entropy 0.778 (n.s.); 89% of missed errors are copied labels | Mixed, gate fails |
| 7 | Does it transfer and hold up? | IU +0.067 [0.057, 0.077] over G1; VinDr +0.073, −0.050 vs LLaVA-Rad; at blur / resolution L2 LLaVA-Rad 0.563 → 0.35, G-ENC +0.15 to +0.32 ahead | Positive |
| 8 | What does it cost? | p50 8.4 s/study, 0.64 studies/s batched, peak 11.6 GB; reproducible for 78.5% of studies across batch composition | Descriptive |

In one line: label injection buys report accuracy, not visual grounding; the gains that hold
are external transfer and robustness, and the main failure mode is copying injected labels.

Other recorded facts:
- Experiment 1 cohort: 31,265 patients / 101,969 studies; 20 of 20 gate checks pass;
  near-duplicate method end-to-end recall 99.19% with 0 of 4,000 hard negatives confirmed.
- 165 MIMIC test accesses were logged across Experiments 2–7, each equal to its frozen plan
  (`experiments/test_access_log.csv`); external accesses in `experiments/experiment7/`.
- CheXpert valid was excluded from Experiment 7: its reference labels appear misaligned with
  the images (D-E7-8).
- Scoring uses automated metrics (CheXbert, RadGraph, GREEN, an NLI judge). Apart from the
  ReXVal metric check and the two-reviewer taxonomy, no clinician read generated reports, so
  none of this supports a clinical-accuracy claim.

![Experiment 2 test results: report quality and classification](docs/images/hero.png)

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

G1 is shown above. G-ENC replaces the EVA ViT-g / Q-Former path with a frozen RAD-DINO encoder
at 518 px and an MLP projector, takes its injected labels from ConvNeXt-T (C2), and drops RAG.
K-ENS3 (C2 + DenseNet-121 + RAD-DINO head) is the reported classifier.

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
- **Data:** MIMIC-CXR-JPG 2.1.0, MIMIC-CXR reports, CXR-PRO, MS-CXR, ReXVal (PhysioNet credentialed);
  IU X-ray, VinDr-CXR, CheXpert (external);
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
| `scripts/` | Entry points: download, cohort build, training, generation, scoring, phase queues, figures; `run_experiment4.py`, `exp4_*` … `exp8_*` per experiment; `gpu_lock.sh` serialises GPU jobs |
| `tests/` | Unit tests |
| `experiments/experiment1/` | Frozen Experiment 1 record: report, protocol, deviations, configs, aggregate summaries, figures, checksums |
| `experiments/experiment2/` | Design, amendments, analysis freeze, final report, aggregate results, figures |
| `experiments/experiment2b/` | Revised system (G-ENC) selection and single test run |
| `experiments/experiment3/` | Causal image-use audit: design, freeze, test results, two-reviewer review, report |
| `experiments/experiment4/` … `experiment8/` | Localization, retrieval faithfulness, selective reporting, external / subgroup / robustness, operational cost: design, analysis freeze, deviations, aggregate results, report |
| `experiments/test_access_log.csv` | Guard log of every test access |
| `docs/` | Professor status report and paper v2 outline |
| `paper/` | Paper v2 (LaTeX: `main.tex`, `refs.bib`), figure script `make_figures.py` (aggregates only), figures and demo screenshots |
| `demo/` | Gradio research demo of the frozen G-ENC pipeline on public IU X-ray images (see `demo/README.md`) |
| `experiments/PROGRESS.md` | Progress across all eight planned experiments |
| `results/experiment2/` | Minimum-detectable-difference records computed before test access |
| `Experimental_Revision_Plan.docx` | The revision plan these experiments follow |

## Data handling

MIMIC-CXR, MIMIC-CXR-JPG, CXR-PRO and MS-CXR are PhysioNet credentialed data. Images, report
text, manifests, predictions and model weights live in git-ignored paths and are never
committed. Only code, documentation, configs, aggregate summaries, figures and checksums are
tracked. Report text is processed with local models only, never with online LLM APIs.

## Status

| Experiment | Status | Report |
|---|---|---|
| 1. Leakage-free cohort | Done, frozen 2026-10-16 | [`EXPERIMENT1_REPORT.md`](experiments/experiment1/EXPERIMENT1_REPORT.md) |
| 2. Fair baselines and ablation | Done 2026-10-25 | [`EXPERIMENT2_REPORT.md`](experiments/experiment2/EXPERIMENT2_REPORT.md) |
| 2b. Revised system G-ENC | Done 2026-11-12 | [`TEST_RESULTS.md`](experiments/experiment2b/TEST_RESULTS.md) |
| 3. Causal image-use audit + review | Done 2026-11-20 | [`EXPERIMENT3_REPORT.md`](experiments/experiment3/EXPERIMENT3_REPORT.md) |
| 4. Localization | Done 2026-12-02 | [`EXPERIMENT4_REPORT.md`](experiments/experiment4/EXPERIMENT4_REPORT.md) |
| 5. Retrieval and citation grounding | Done 2026-12-03 | [`EXPERIMENT5_REPORT.md`](experiments/experiment5/EXPERIMENT5_REPORT.md) |
| 6. Selective reporting | Done 2026-12-02 | [`EXPERIMENT6_REPORT.md`](experiments/experiment6/EXPERIMENT6_REPORT.md) |
| 7. External validity, subgroups, robustness | Done 2026-12-04 | [`EXPERIMENT7.md`](experiments/experiment7/EXPERIMENT7.md) |
| 8. Operational cost | Done 2026-11-18 | [`OPERATIONAL_RESULTS.md`](experiments/experiment8/OPERATIONAL_RESULTS.md) |

Paper v2 (LaTeX) is in [`paper/`](paper/); the research demo is in [`demo/`](demo/). Running
log: [`experiments/PROGRESS.md`](experiments/PROGRESS.md).

## Acknowledgements

Built on [XRayGPT](https://github.com/mbzuai-oryx/XrayGPT), MiniGPT-4 and BLIP-2 (Salesforce
LAVIS), with LLaVA-Rad as an external reference, RAD-DINO as the revised image encoder, and CheXbert,
RadGraph, GREEN and GILBERT for scoring and target cleaning. Data from MIMIC-CXR,
MIMIC-CXR-JPG, CXR-PRO, MS-CXR and ReXVal on PhysioNet, plus IU X-ray, VinDr-CXR and
CheXpert.

## License

No license file is included. The vendored code in `xraybench/third_party/xraygpt/` comes from
XRayGPT (CC BY-NC-SA 4.0) and carries Salesforce LAVIS BSD-3-Clause headers; see its `NOTICE`.
Model weights and MIMIC-derived data are not distributed.
