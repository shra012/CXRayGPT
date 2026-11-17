#!/usr/bin/env python3
"""Experiment 3 step 7.1: automated failure-taxonomy counts on audit_test (aggregates only).

* G1 (3 seeds): the frozen taxonomy (DESIGN 7.1), the population the blinded review samples from.
* G-ENC (one seed): the same rules applied to the arm-E test outputs. EXPLORATORY (user 2026-11-17,
  decided after the test results; not in A-E3-2). No human review of G-ENC errors.

Reads existing local test outputs only (no inference, no new test access). Writes
``results/experiment3/taxonomy_test.json`` with counts and rates; prints counts only, never text.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from xraybench import exp3_review as R  # noqa: E402

OUT = REPO / "results" / "experiment3" / "taxonomy_test.json"


def summarise(errors, n_studies: int, n_seeds: int) -> dict:
    prim = Counter(e.primary for e in errors)
    kinds = Counter(e.kind for e in errors)
    by_kind = {k: dict(Counter(e.primary for e in errors if e.kind == k)) for k in kinds}
    n = len(errors)
    return {"n_errors": n, "errors_per_study_seed": n / max(n_studies * n_seeds, 1),
            "primary_counts": {c: prim.get(c, 0) for c in R.CATEGORIES},
            "primary_share": {c: prim.get(c, 0) / n if n else None for c in R.CATEGORIES},
            "kind_counts": dict(kinds), "primary_by_kind": by_kind,
            "prompt_copy_confirmed_share": (sum(e.confirmed_copy for e in errors if e.primary == "prompt_copying")
                                            / max(prim.get("prompt_copying", 0), 1))}


def g1_errors(split: str):
    import export_exp3_review as EX

    data = EX.load_inputs(split)
    errs = []
    for s, run in sorted(data["runs"].items()):
        errs += R.flag_errors(run["cond"], run["codes"], run["texts"], run["stops"], run["c0"], data["ref"],
                              data["prompt_labels"][s], s, data["subjects"])
    return errs, len(data["ref"]), len(data["runs"])


def genc_errors(split: str):
    import run_experiment3 as X
    import run_experiment3_arm_e as RE

    from xraybench import CHEXBERT_COLUMNS
    from xraybench import generator_prompts as gp

    E = RE._E()
    audit = X.load_audit(split)
    ids = set(audit["study_id"])
    ref = pd.read_csv(X.ref_labels(split), dtype={"study_id": str}).set_index("study_id")
    refd = {s: ref.loc[s, list(CHEXBERT_COLUMNS)].to_numpy(int) for s in ids}
    subjects = dict(zip(audit["study_id"], audit["subject_id"]))
    labels = gp.InjectedLabels.from_labels_dir(E.C2LAB_DIR[split], split, seed=E.SEED).table
    name = RE.gen_name_e(E.GENC, split)
    cond = pd.read_csv(RE.cond_csv_e(split, E.GENC), dtype=str, keep_default_na=False)
    gen = pd.read_csv(RE.gen_dir_e(split) / f"{name}.csv", dtype={"study_id": str}, keep_default_na=False)
    lab = pd.read_csv(RE.lab_dir_e(split) / f"{name}.csv", dtype={"study_id": str})
    src = RE.c0_files(split, E.GENC)
    c0g = pd.read_csv(src["generations"], dtype={"study_id": str}, keep_default_na=False).set_index("study_id")
    c0l = pd.read_csv(src["labels"], dtype={"study_id": str}).set_index("study_id")
    c0 = {sid: (c0l.loc[sid, list(CHEXBERT_COLUMNS)].to_numpy(int), str(c0g.loc[sid, "generated_report"]),
                str(c0g.loc[sid, "stop_reason"])) for sid in ids if sid in c0l.index and sid in c0g.index}
    errs = R.flag_errors(cond, lab[list(CHEXBERT_COLUMNS)].to_numpy(int), gen["generated_report"].tolist(),
                         gen["stop_reason"].tolist(), c0, refd, labels, E.SEED, subjects)
    return errs, len(ids), 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--test-run", action="store_true")
    ap.add_argument("--reason", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.split == "test":
        import run_experiment3 as X

        X.refuse_test(args)
    from xraybench.evaluate import git_state, utc_now

    res = {"split": args.split, "rules": "DESIGN 7.1 (xraybench/exp3_review.py), unchanged"}
    e, n, k = g1_errors(args.split)
    res["G1"] = {"status": "frozen taxonomy (review population)", "seeds": k, "studies": n, **summarise(e, n, k)}
    e, n, k = genc_errors(args.split)
    res["G-ENC"] = {"status": "EXPLORATORY (user 2026-11-17, after test results; automated only)", "seeds": k,
                    "studies": n, **summarise(e, n, k)}
    res.update({"code": git_state(), "finished_utc": utc_now()})
    out = args.out or (OUT if args.split == "test" else OUT.with_name("taxonomy_val.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    for m in ("G1", "G-ENC"):
        print(m, json.dumps({"n_errors": res[m]["n_errors"], "per_study_seed": round(res[m]["errors_per_study_seed"], 2),
                             "primary": res[m]["primary_counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
