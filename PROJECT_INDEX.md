# XRayGPT project index

## Active implementation

- `CXRayGPT1/core.py` — model loading, legacy data builders, training,
  classification/report generation, and evaluation.
- `CXRayGPT1/rag.py` — lexical retrieval, evidence prompting, support
  heuristics, and RAG evaluation.
- `CXRayGPT1/cache.py` — checkpoint and result persistence.
- `CXRayGPT1/config/` — machine-specific runtime paths. The committed values
  point to `/home/shra012/...` and must be overridden on this workspace.
- `CXRayGPT1/cohort.py` — canonical Experiment 1 cohort reconstruction and
  leakage/duplicate audit.
- `scripts/build_experiment1_cohort.py` — Experiment 1 CLI.

## Data and models present

- `mimic_preprossed_annotations.json` — 214,539 image annotations covering
  54,494 subjects and 114,689 studies; no official splits, views, or labels.
- `openl_preprossed_annotations.json` and ZIP — OpenI-derived annotations.
- `data/evidence_*.json` — small RAG evidence corpora.
- `Vicuna_Radiology_fp16/` — local Vicuna tokenizer/config and sharded weights.
- `prerained_minigpt4_7b_weights.pth` — image-language projection checkpoint.
- `CXRayGPT1/artifacts/` — current checkpoints, training histories, evaluation
  configs, and small result exports.
- `CXRayGPT.7z` — archived duplicate of the `CXRayGPT` Python/artifact tree; it
  does not contain the official MIMIC metadata or images.
- `notebook_outputs.tar.gz` — archived generated results and exported comparison
  cases; it is not a reproducible cohort source.

## Experiment 1 gaps found in the legacy path

The legacy `build_mimic14_manifest` function uses report-keyword labels, chooses
one apparent frontal image without retaining patient/view metadata, and turns
the first half of validation rows into test rows. Its output cannot demonstrate
patient disjointness or reconstruct the official cohort. Existing evaluation
artifacts contain only 64-case test runs and point to a different machine path.

The canonical replacement and its prespecification are in
`experiments/experiment1/README.md`. The remaining external prerequisite is
access to the official MIMIC-CXR-JPG metadata, split, CheXpert label tables, and
JPG files.
