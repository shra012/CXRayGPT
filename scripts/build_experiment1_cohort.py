#!/usr/bin/env python3
"""Command-line entry point for the locked Experiment 1 cohort."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CXRayGPT1.cohort import (
    CohortConfig,
    audit_annotation_index,
    build_experiment1_cohort,
    plan_experiment1_download,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser(
        "build", help="Build and freeze the canonical cohort"
    )
    build_parser.add_argument("--config", required=True, type=Path)
    build_parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="CPU processes for image hashing/pair statistics (default: cores-4, max 16). Does not change results.",
    )

    plan_parser = subparsers.add_parser(
        "plan-download", help="Create the cohort JPG download list for all splits"
    )
    plan_parser.add_argument("--config", required=True, type=Path)
    plan_parser.add_argument("--output-dir", type=Path)
    plan_parser.add_argument(
        "--ignore-report-source",
        action="store_true",
        help=(
            "IMAGE-DOWNLOAD PLANNING ONLY: skip the report-target filter and list "
            "every image selected by the input condition. Not a cohort definition."
        ),
    )

    audit_parser = subparsers.add_parser(
        "audit-annotations", help="Inventory a legacy annotation JSON"
    )
    audit_parser.add_argument("--annotations", required=True, type=Path)
    audit_parser.add_argument("--output", type=Path)

    args = parser.parse_args()
    if args.command == "build":
        result = build_experiment1_cohort(
            CohortConfig.from_json(args.config), workers=args.workers
        )
    elif args.command == "plan-download":
        result = plan_experiment1_download(
            CohortConfig.from_json(args.config),
            args.output_dir,
            ignore_report_source=args.ignore_report_source,
        )
    else:
        result = audit_annotation_index(args.annotations, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
