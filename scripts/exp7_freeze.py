#!/usr/bin/env python3
"""Assemble the Experiment 7 analysis freeze (DESIGN.md 10.1). CPU; hashes and plans only.

Default: writes ``experiments/experiment7/ANALYSIS_FREEZE_DRAFT.json`` (does NOT enable any access; the
external guard reads only ``ANALYSIS_FREEZE.json``). ``--final --user-approved "<who/when>"`` writes
``ANALYSIS_FREEZE.json``; run it only after the user's go-ahead, then commit it with DESIGN.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench.exp7_external import planned_external_accesses, safe_aggregate, sha256_file  # noqa: E402

E7 = REPO / "experiments" / "experiment7"
RUNS = E7 / "runs"
EXT = {"iu": ("external/iu/manifest.csv", ["external/iu/reference_text.csv", "external/iu/chexbert_reference.csv"]),
       "vindr_test": ("external/vindr_test/manifest.csv", ["external/vindr_test/labels.csv"]),
       "chexpert_valid": ("external/chexpert_valid/manifest.csv", ["external/chexpert_valid/labels.csv"])}
MIMIC_TEST_PLAN = (
    [{"n": i + 1, "id": f"T{i + 1}", "what": f"subgroup evaluation S{i + 1} (existing Phase 7 outputs, all systems)"}
     for i in range(6)]
    + [{"n": 7, "id": "T7", "what": "subgroup S7 sex (MIMIC-IV available, D2)"},
       {"n": 8, "id": "T8", "what": "subgroup S8 age (MIMIC-IV available, D2)"},
       {"n": 9, "id": "T9", "what": "robustness: corrupted audit_test images, RAD-DINO + EVA caches"},
       {"n": 10, "id": "T10", "what": "robustness: C2 (end-to-end labels; K-ENS3 member)"},
       {"n": 11, "id": "T11", "what": "robustness: C1"}, {"n": 12, "id": "T12", "what": "robustness: K-RAD"},
       {"n": 13, "id": "T13", "what": "robustness: C4-lab (G1 end-to-end labels)"},
       {"n": 14, "id": "T14", "what": "robustness: G-ENC generation, 18 conditions"},
       {"n": 15, "id": "T15", "what": "robustness: G1 generation, 18 conditions"},
       {"n": 16, "id": "T16", "what": "robustness: LLaVA-Rad reduced set (R-ext; needs the VRAM go-ahead, D-E7-5)"},
       {"n": 17, "id": "T17", "what": "robustness evaluation, one invocation (families R, R-ext)"}])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--final", action="store_true")
    p.add_argument("--user-approved", default=None)
    a = p.parse_args()
    if a.final and not (a.user_approved or "").strip():
        raise SystemExit("--final needs --user-approved '<who, when>'")
    docs = ["DESIGN.md", "CONTAMINATION_E7.md", "DEVIATIONS.md", "mdd.json"] + \
        [f"build/{f.name}" for f in sorted((E7 / "build").glob("*.json"))]
    fz = {
        "experiment": "experiment7", "status": "FROZEN" if a.final else "DRAFT (not a freeze; enables nothing)",
        "user_approved": a.user_approved,
        "documents": {d: sha256_file(E7 / d) for d in docs if (E7 / d).exists()},
        "external_manifests": {k: {"path": f"experiments/experiment7/runs/{m}", "sha256": sha256_file(RUNS / m),
                                   "reference_files": {r: sha256_file(RUNS / r) for r in refs if (RUNS / r).exists()}}
                               for k, (m, refs) in EXT.items() if (RUNS / m).exists()},
        "subgroup_table": {"path": "experiments/experiment7/runs/subgroups/assignment.csv",
                           "sha256": sha256_file(RUNS / "subgroups/assignment.csv")},
        "robustness_manifests": {f: sha256_file(RUNS / "robustness/test" / f)
                                 for f in ("rtest.realised.csv", "rext.realised.csv", "studies.csv")},
        "mimic_test_access_plan": MIMIC_TEST_PLAN, "mimic_test_accesses_planned": len(MIMIC_TEST_PLAN),
        "external_access_plan": planned_external_accesses(),
        "holm_families": {
            "S": "interactions S1-S8 x {G-ENC micro-F1-14, K-ENS3 macro-AUROC-9} (S4: G-ENC only) = 15 tests",
            "S-gap": "G-ENC - LLaVA-Rad micro-F1-14 interactions S1-S8 = 8 tests",
            "P-E7 (primary)": "G-ENC - G1 CheXbert micro-F1-14 on IU X-ray, alpha 0.05",
            "X-rep": "G-ENC - LLaVA-Rad and G-ENC - G1 label F1 on VinDr test (2 tests); IU LLaVA-Rad and all CheXpert-valid "
                     "G-ENC rows descriptive (A-E7-3, A-E7-9)",
            "X-cls": "K-ENS3 - C2 macro-AUROC-7 on VinDr test (1 test; CheXpert valid descriptive)",
            "X-sec": "RadGraph F1 on IU, G-ENC - G1 (1 test)",
            "R": "R1-R6 at level 3, delta-from-clean G-ENC vs G1 (6 tests)",
            "R-ext": "R1, R2, R4 x levels 2, 3, G-ENC vs LLaVA-Rad on the reduced subset (6 tests)"},
        "gpu_ceiling_hours": 50,
        "code": {f: sha256_file(REPO / f) for f in (
            "xraybench/exp7_corruptions.py", "xraybench/exp7_external.py", "scripts/exp7_build.py",
            "scripts/exp7_worker.py", "scripts/exp7_pipeline.sh", "scripts/exp7_mdd.py", "scripts/exp7_val_metrics.py",
            "scripts/exp3_worker.py", "scripts/exp3_arm_e_worker.py", "scripts/exp3_arm_e_generate.py",
            "scripts/generate_reports.py", "xraybench/evaluate.py")}}
    out = E7 / ("ANALYSIS_FREEZE.json" if a.final else "ANALYSIS_FREEZE_DRAFT.json")
    out.write_text(json.dumps(safe_aggregate(fz), indent=1) + "\n")
    print(json.dumps({"written": out.name, "documents": len(fz["documents"]), "external": sorted(fz["external_manifests"]),
                      "mimic_test_accesses_planned": fz["mimic_test_accesses_planned"],
                      "external_accesses_planned": len(fz["external_access_plan"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
