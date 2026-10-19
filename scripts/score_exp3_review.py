#!/usr/bin/env python3
"""Experiment 3 step 7: inter-rater agreement and the adjudicated taxonomy (aggregates only).

Inputs (local, git-ignored; ``scripts/export_exp3_review.py`` wrote the forms): the two reviewers'
completed forms (``item_id, category[, note]``), the unblinding ``key.csv`` and, after the
discussion, an adjudicated form (``item_id, category``). Categories: the five automated categories
plus ``unclear`` (``xraybench.exp3_review.REVIEW_CATEGORIES``).

Reports (DESIGN_DRAFT 7.2): Cohen's kappa between the two reviewers with a patient-cluster bootstrap
95% CI (B = 2000, seed 20261015) and the acceptance rule kappa >= 0.60; the reviewer confusion
matrix; and, with the adjudicated labels, the kappa and confusion matrix of the consensus against
the automated category, plus the consensus category counts. Output: one JSON of counts and kappas
(no text, no IDs), by default ``results/experiment3/review_agreement.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import exp3_review as R  # noqa: E402


def _form(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"item_id", "category"} <= set(df.columns):
        raise SystemExit(f"{path.name}: needs item_id and category columns")
    if df["item_id"].duplicated().any():
        raise SystemExit(f"{path.name}: duplicate item_id")
    empty = df["category"].str.strip() == ""
    if empty.any():
        raise SystemExit(f"{path.name}: {int(empty.sum())} items have no category")
    try:
        df["category"] = R.validate_labels(df["category"])
    except ValueError as exc:
        raise SystemExit(f"{path.name}: {exc}")
    return df.set_index("item_id")


def score(a_path: Path, b_path: Path, key_path: Path, adjudicated: Path = None, n_boot: int = 2000) -> dict:
    a, b = _form(a_path), _form(b_path)
    key = pd.read_csv(key_path, dtype=str).set_index("item_id")
    items = list(key.index)
    for name, f in (("reviewer A", a), ("reviewer B", b)):
        if set(f.index) != set(items):
            raise SystemExit(f"{name}: the form's items differ from key.csv")
    ca, cb = a.loc[items, "category"].tolist(), b.loc[items, "category"].tolist()
    subj = key.loc[items, "subject_id"].tolist()
    res = {"n_items": len(items), "categories": list(R.REVIEW_CATEGORIES),
           "reviewers": {"kappa": R.kappa_with_ci(ca, cb, subj, n_boot=n_boot),
                         "raw_agreement": float(sum(x == y for x, y in zip(ca, cb)) / len(items)),
                         "confusion_A_rows_B_cols": R.confusion(ca, cb, R.REVIEW_CATEGORIES, R.REVIEW_CATEGORIES),
                         "counts_A": pd.Series(ca).value_counts().to_dict(),
                         "counts_B": pd.Series(cb).value_counts().to_dict()}}
    k = res["reviewers"]["kappa"]
    res["reviewers"]["accepted"] = bool(k["kappa"] == k["kappa"] and k["kappa"] >= R.KAPPA_ACCEPT)
    res["reviewers"]["interpretation"] = ("taxonomy reliable (kappa >= 0.60)" if res["reviewers"]["accepted"]
                                          else "taxonomy reported as unreliable (kappa < 0.60)")
    auto = key.loc[items, "automated_category"].tolist()
    res["automated_counts"] = pd.Series(auto).value_counts().to_dict()
    if adjudicated is not None:
        adj = _form(adjudicated)
        if set(adj.index) != set(items):
            raise SystemExit("adjudicated form: items differ from key.csv")
        cons = adj.loc[items, "category"].tolist()
        res["adjudicated"] = {"counts": pd.Series(cons).value_counts().to_dict(),
                              "kappa_vs_automated": R.kappa_with_ci(cons, auto, subj, n_boot=n_boot),
                              "confusion_consensus_rows_automated_cols":
                                  R.confusion(cons, auto, R.REVIEW_CATEGORIES, R.CATEGORIES),
                              "by_condition": pd.crosstab(pd.Series(cons, name="consensus"),
                                                          key.loc[items, "condition"].rename("condition"))
                              .to_dict()}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviewer-a", type=Path, required=True)
    ap.add_argument("--reviewer-b", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--adjudicated", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "experiment3" / "review_agreement.json")
    args = ap.parse_args(argv)
    res = score(args.reviewer_a, args.reviewer_b, args.key, args.adjudicated, args.n_boot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=float))
    k = res["reviewers"]["kappa"]
    print(json.dumps({"n_items": res["n_items"], "kappa": k["kappa"], "ci": [k["ci_low"], k["ci_high"]],
                      "accepted": res["reviewers"]["accepted"], "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
