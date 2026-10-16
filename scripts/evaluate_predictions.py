#!/usr/bin/env python3
"""xraybench evaluation CLI (Experiment 2+; frozen Experiment 1 protocol).

CPU only (run with ``CUDA_VISIBLE_DEVICES=``) except ``chexbert-label`` (GPU, xraygpt env).
Prints aggregate metrics only; never prints report text or row-level data.

Examples::

    # val: fit calibration/thresholds on val (in-sample), write frozen params
    python3 scripts/evaluate_predictions.py evaluate --split val \\
        --predictions experiments/experiment2/predictions/densenet_val.csv \\
        --calibration temperature --params-out experiments/experiment2/params/densenet.json

    # test (once per primary analysis; logged in experiments/test_access_log.csv)
    python3 scripts/evaluate_predictions.py evaluate --split test --test-run --reason "Exp2 primary" \\
        --predictions .../densenet_test.csv --params experiments/experiment2/params/densenet.json

    # paired comparison B - A, MDD on val (TBD-7), CheXbert labels (GPU)
    python3 scripts/evaluate_predictions.py compare --split val --a A_val.csv --b B_val.csv
    python3 scripts/evaluate_predictions.py mdd --a A_val.csv --b B_val.csv
    python3 scripts/evaluate_predictions.py chexbert-label --manifest-column target_original --split val --out ref_val.csv

    # P6(7): score only the frozen 2,500-study val selection subset (evaluate/compare/mdd);
    # the CSV's SHA-256 is checked against --study-list-checksums
    # (default experiments/experiment2/subsets/checksums.sha256) and recorded in the outputs
    python3 scripts/evaluate_predictions.py evaluate --split val --gen-labels gen_val.csv --ref-labels ref_val.csv \\
        --study-list experiments/experiment2/subsets/val_selection_subset.csv

See ``xraybench/evaluate.py`` for the prediction file format.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xraybench.evaluate import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
