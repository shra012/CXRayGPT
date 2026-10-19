#!/usr/bin/env python3
"""Frozen Experiment 3 audit sets (DESIGN_DRAFT section 2; decisions D1/D2 of 2026-10-19).

CPU only, deterministic (seed 20261015, every draw keyed by study / patient ID), aggregates-only
stdout. Inputs (all hash-checked):

* locked manifest ``experiments/experiment1/locked_cohort/manifest.csv`` (FREEZE.md hash). Only
  ``subject_id, study_id, dicom_id, split`` and the 14 U-Zero ``label_*`` columns are read; no
  report text, no image, no model output.
* Experiment 2 val selection subset ``experiments/experiment2/subsets/val_selection_subset.csv``
  (``subsets/checksums.sha256``).
* MS-CXR v1.1.0 ``data/ms-cxr/MS_CXR_Local_Alignment_v1.1.0.csv``: only the ``dicom_id`` column,
  for membership. The test split is read only for its ID, patient and label columns plus this
  membership (no image, no report, no model output); the 883 held-out MS-CXR images are not in
  the cohort and are never touched (D2).

Sets:

* ``audit_val`` (N 500): one study per patient from the val selection subset, strata quotas
  rare/multi/common/normal/other = 125/100/125/100/50, strata visited scarcest first; a fill from
  the rest of val only if a stratum runs out of subset patients (``source = val_fill``).
* ``audit_test`` (N 1,000): quotas 250/200/250/200/100; all 164 MS-CXR test studies first, in their
  own label stratum; then seeded patient rounds, one new study per patient per round.
* Nested flags: ``c0r`` (100 val / 200 test), ``g3_identity`` (50), ``self_donor`` (20),
  ``synthetic_box`` (50) on val; proportional over strata.

Outputs (``--out-dir``, default ``experiments/experiment3/audit_sets/``): ``audit_val.csv`` and
``audit_test.csv`` (IDs, stratum, flags; git-ignored), ``audit_sets_summary.json`` (aggregates,
parameters, input hashes, acceptance checks) and ``checksums.sha256`` (tracked). Refuses to
overwrite existing outputs whose hashes differ unless ``--force``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xraybench import LABEL_COLUMNS, LABELS, stats  # noqa: E402
from xraybench import exp3_design as d3  # noqa: E402
from xraybench.data import DEFAULT_MANIFEST, checksum_for, sha256_file, verify_manifest  # noqa: E402

E2_SUBSETS = ROOT / "experiments" / "experiment2" / "subsets"
DEFAULT_VAL_SUBSET = E2_SUBSETS / "val_selection_subset.csv"
DEFAULT_SUBSET_CHECKSUMS = E2_SUBSETS / "checksums.sha256"
DEFAULT_MSCXR = ROOT / "data" / "ms-cxr" / "MS_CXR_Local_Alignment_v1.1.0.csv"
DEFAULT_OUT = ROOT / "experiments" / "experiment3" / "audit_sets"
EXPECTED_STRATA = {  # DESIGN_DRAFT 2.2 table (studies / patients), checked before sampling
    "val": {"rare": (1331, 671), "multi": (1356, 565), "common": (3836, 1496), "normal": (3996, 2395),
            "other": (699, 549)},
    "test": {"rare": (426, 172), "multi": (573, 162), "common": (1316, 243), "normal": (521, 172),
             "other": (150, 97)},
}
OUT_FILES = ("audit_val.csv", "audit_test.csv", "audit_sets_summary.json")


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def load_inputs(manifest: Path, val_subset: Path, subset_checksums: Path, mscxr: Path, expected_sha: str | None):
    msha = verify_manifest(manifest, expected_sha)
    cols = ["subject_id", "study_id", "dicom_id", "split", *LABEL_COLUMNS]
    frame = pd.read_csv(manifest, usecols=cols, dtype={c: "string" for c in cols[:4]})
    frame[list(LABEL_COLUMNS)] = frame[list(LABEL_COLUMNS)].astype(int)
    frame = frame.astype({c: str for c in cols[:4]})
    want = checksum_for(subset_checksums, val_subset.name)
    vsha = sha256_file(val_subset)
    if want is None or want != vsha:
        raise SystemExit(f"{val_subset.name}: sha256 does not match {subset_checksums.name}")
    sub = pd.read_csv(val_subset, usecols=["study_id", "subject_id"], dtype=str)
    ms = pd.read_csv(mscxr, usecols=["dicom_id"], dtype=str)
    return frame, msha, sub, vsha, ms, sha256_file(mscxr)


def strata_table(df: pd.DataFrame) -> dict:
    return {s: {"studies": int((df["stratum"] == s).sum()),
                "patients": int(df.loc[df["stratum"] == s, "subject_id"].nunique())} for s in d3.STRATA}


def per_patient(df: pd.DataFrame) -> dict:
    m = df.groupby("subject_id").size()
    return {"studies": int(len(df)), "patients": int(len(m)), "studies_per_patient_mean": float(m.mean()),
            "studies_per_patient_max": int(m.max()), "m_star": float((m ** 2).sum() / m.sum())}


def effective_n(df: pd.DataFrame, frame: pd.DataFrame) -> dict:
    Y = frame.set_index("study_id").loc[df["study_id"], list(LABEL_COLUMNS)].to_numpy()
    de = stats.design_effect(Y, df["subject_id"].to_numpy())
    deffs = np.array([v["deff"] for v in de["labels"].values()], dtype=float)
    deffs = deffs[~np.isnan(deffs)]
    return {"label_deff_median": float(np.median(deffs)) if len(deffs) else None,
            "label_deff_max": float(np.max(deffs)) if len(deffs) else None,
            "effective_n_at_median_deff": float(len(df) / np.median(deffs)) if len(deffs) else None,
            "note": "design effect of the 14 U-Zero labels (protocol 6); the val pilot gives the endpoint ICC"}


def build(frame: pd.DataFrame, sub: pd.DataFrame, ms: pd.DataFrame, seed: int) -> tuple:
    frame = frame.copy()
    frame["stratum"] = d3.strata_of(frame[list(LABEL_COLUMNS)].to_numpy())
    val = frame[frame["split"] == "val"]
    test = frame[frame["split"] == "test"]
    if not set(sub["study_id"]) <= set(val["study_id"]):
        raise SystemExit("val selection subset contains studies outside val")
    in_sub = val["study_id"].isin(set(sub["study_id"]))
    audit_val = d3.sample_val(val[in_sub], val[~in_sub], seed=seed)
    for name, sizes in d3.NESTED.items():
        if "val" in sizes:
            audit_val[name] = d3.nested_flag(audit_val, sizes["val"], f"nested_{name}_val", seed)
    ms_ids = set(ms["dicom_id"])
    test_ms = test[test["dicom_id"].isin(ms_ids)]
    audit_test = d3.sample_test(test, test_ms["study_id"], seed=seed)
    audit_test["c0r"] = d3.nested_flag(audit_test, d3.NESTED["c0r"]["test"], "nested_c0r_test", seed)
    return frame, val, test, audit_val, audit_test, test_ms


def checks(frame, val, test, sub, audit_val, audit_test, test_ms) -> dict:
    c = {}
    c["strata_population_match_design"] = {
        split: strata_table(df) == {s: {"studies": a, "patients": b} for s, (a, b) in EXPECTED_STRATA[split].items()}
        for split, df in (("val", val), ("test", test))}
    c["val_quotas_met"] = {s: int((audit_val["stratum"] == s).sum()) == q for s, q in d3.VAL_QUOTA.items()}
    c["test_quotas_met"] = {s: int((audit_test["stratum"] == s).sum()) == q for s, q in d3.TEST_QUOTA.items()}
    c["val_one_study_per_patient"] = bool(audit_val["subject_id"].is_unique)
    c["val_all_in_val"] = bool(audit_val["study_id"].isin(set(val["study_id"])).all())
    c["val_from_selection_subset"] = int(audit_val["study_id"].isin(set(sub["study_id"])).sum())
    c["test_all_in_test"] = bool(audit_test["study_id"].isin(set(test["study_id"])).all())
    c["no_duplicate_studies"] = bool(audit_val["study_id"].is_unique and audit_test["study_id"].is_unique)
    c["all_mscxr_test_studies_included"] = bool(set(test_ms["study_id"]) <= set(audit_test["study_id"]))
    c["mscxr_test_studies"] = int(len(test_ms))
    c["mscxr_flag_count"] = int(audit_test["mscxr"].sum())
    c["mscxr_one_image_per_study"] = bool(test_ms["study_id"].is_unique)
    c["nested_sizes"] = {**{f"{n}_val": int(audit_val[n].sum()) for n in d3.NESTED if "val" in d3.NESTED[n]},
                         "c0r_test": int(audit_test["c0r"].sum())}
    ok = (all(c["strata_population_match_design"].values()) and all(c["val_quotas_met"].values())
          and all(c["test_quotas_met"].values()) and c["val_one_study_per_patient"] and c["val_all_in_val"]
          and c["test_all_in_test"] and c["no_duplicate_studies"] and c["all_mscxr_test_studies_included"]
          and c["mscxr_test_studies"] == d3.N_MSCXR_TEST and c["mscxr_flag_count"] == d3.N_MSCXR_TEST
          and c["mscxr_one_image_per_study"]
          and c["nested_sizes"] == {f"{n}_val": d3.NESTED[n]["val"] for n in d3.NESTED if "val" in d3.NESTED[n]}
          | {"c0r_test": d3.NESTED["c0r"]["test"]})
    c["all_pass"] = bool(ok)
    return c


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--manifest-sha256", default=None, help="tests only (default: the frozen hash)")
    p.add_argument("--val-subset", type=Path, default=DEFAULT_VAL_SUBSET)
    p.add_argument("--subset-checksums", type=Path, default=DEFAULT_SUBSET_CHECKSUMS)
    p.add_argument("--mscxr-csv", type=Path, default=DEFAULT_MSCXR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=d3.SEED)
    p.add_argument("--skip-design-count-check", action="store_true", help="tests only (synthetic cohorts)")
    p.add_argument("--force", action="store_true", help="overwrite outputs that differ from checksums.sha256")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    frame, msha, sub, vsha, ms, mssha = load_inputs(args.manifest, args.val_subset, args.subset_checksums,
                                                     args.mscxr_csv, args.manifest_sha256)
    frame, val, test, audit_val, audit_test, test_ms = build(frame, sub, ms, args.seed)
    c = checks(frame, val, test, sub, audit_val, audit_test, test_ms)
    if args.skip_design_count_check:
        c["strata_population_match_design"] = {"skipped": True}
        c["all_pass"] = bool(all(v for k, v in c.items() if isinstance(v, bool) and k != "all_pass")
                             and all(c["val_quotas_met"].values()) and all(c["test_quotas_met"].values()))
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    val_cols = ["study_id", "subject_id", "stratum", "source", *[n for n in d3.NESTED if "val" in d3.NESTED[n]]]
    test_cols = ["study_id", "subject_id", "stratum", "mscxr", "c0r"]
    av = audit_val[val_cols].sort_values(["stratum", "study_id"]).reset_index(drop=True)
    at = audit_test[test_cols].sort_values(["stratum", "study_id"]).reset_index(drop=True)
    payload = {"audit_val.csv": av.to_csv(index=False).encode(), "audit_test.csv": at.to_csv(index=False).encode()}
    lab = frame.set_index("study_id")
    summary = {
        "experiment": "experiment3", "what": "frozen audit sets (DESIGN_DRAFT section 2; D1, D2 2026-10-19)",
        "seed": args.seed, "script": rel(Path(__file__)), "script_sha256": sha256_file(Path(__file__)),
        "design_module_sha256": sha256_file(ROOT / "xraybench" / "exp3_design.py"),
        "inputs": {"manifest": {"path": rel(args.manifest), "sha256": msha},
                   "val_selection_subset": {"path": rel(args.val_subset), "sha256": vsha},
                   "mscxr_csv": {"path": rel(args.mscxr_csv), "sha256": mssha, "columns_read": ["dicom_id"]}},
        "columns_read_from_manifest": ["subject_id", "study_id", "dicom_id", "split", *LABEL_COLUMNS],
        "test_split_use": "ID, patient and U-Zero label columns plus MS-CXR membership only (no image, report or "
                          "model output)",
        "quotas": {"val": d3.VAL_QUOTA, "test": d3.TEST_QUOTA}, "val_stratum_order": list(d3.VAL_STRATUM_ORDER),
        "nested": d3.NESTED, "implementation_choices": d3.IMPLEMENTATION_CHOICES,
        "population_strata": {"val": strata_table(val), "test": strata_table(test)},
        "audit_val": {**per_patient(av), "strata": strata_table(av),
                      "source": av["source"].value_counts().to_dict(), "effective_n": effective_n(av, frame),
                      "label_prevalence": {n: float(lab.loc[av["study_id"], c].mean())
                                           for n, c in zip(LABELS, LABEL_COLUMNS)}},
        "audit_test": {**per_patient(at), "strata": strata_table(at), "effective_n": effective_n(at, frame),
                       "mscxr": {"studies": int(at["mscxr"].sum()),
                                 "patients": int(at.loc[at["mscxr"] == 1, "subject_id"].nunique()),
                                 "by_stratum": at.loc[at["mscxr"] == 1, "stratum"].value_counts().to_dict()},
                       "label_prevalence": {n: float(lab.loc[at["study_id"], c].mean())
                                            for n, c in zip(LABELS, LABEL_COLUMNS)}},
        "checks": c,
        "outputs": {n: hashlib.sha256(b).hexdigest() for n, b in payload.items()},
    }
    summary_bytes = (json.dumps(summary, indent=1, sort_keys=False) + "\n").encode()
    checks_path = out / "checksums.sha256"
    if checks_path.exists() and not args.force:
        old = {line.split()[1]: line.split()[0] for line in checks_path.read_text().splitlines() if line.strip()}
        for n, b in payload.items():
            if n in old and old[n] != hashlib.sha256(b).hexdigest():
                raise SystemExit(f"{n} differs from the frozen checksum; refusing to overwrite (use --force)")
    if not c["all_pass"]:
        print(json.dumps({"checks": c}, indent=1), file=sys.stderr)
        raise SystemExit("acceptance checks failed; nothing written")
    for n, b in payload.items():
        (out / n).write_bytes(b)
    (out / "audit_sets_summary.json").write_bytes(summary_bytes)
    lines = [f"{hashlib.sha256(b).hexdigest()}  {n}" for n, b in payload.items()]
    lines.append(f"{hashlib.sha256(summary_bytes).hexdigest()}  audit_sets_summary.json")
    lines += [f"{msha}  input:{rel(args.manifest)}", f"{vsha}  input:{rel(args.val_subset)}",
              f"{mssha}  input:{rel(args.mscxr_csv)}"]
    checks_path.write_text("\n".join(lines) + "\n")
    print(json.dumps({"audit_val": {k: summary["audit_val"][k] for k in ("studies", "patients", "strata", "source")},
                      "audit_test": {k: summary["audit_test"][k] for k in ("studies", "patients", "strata", "mscxr",
                                                                           "studies_per_patient_max")},
                      "checks_all_pass": c["all_pass"], "out_dir": rel(out)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
