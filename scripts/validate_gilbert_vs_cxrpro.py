#!/usr/bin/env python3
"""Validate our GILBERT impressions against CXR-PRO (PhysioNet cxr-pro 1.0.0).

Inputs (not yet downloaded; place them in data/cxr-pro/):
  mimic_train_impressions.csv  GILBERT-processed MIMIC-CXR train impressions
  mimic_test_impressions.csv   2,188 expert-edited test impressions
Both are keyed by dicom_id/study_id/subject_id (several dicoms per study share the
impression; rows are collapsed to one per study).

Ours: ``impression_original`` / ``impression_gilbert`` columns of
experiments/experiment1/report_targets/targets_v1.csv.gz (IMPRESSION section, no
lateral-view removal, produced by scripts/remove_priors_gilbert.py). Comparisons are
restricted to studies in our cohort candidates (inner join on study_id).

(a) Reproduction check vs CXR-PRO train GILBERT outputs: normalized exact match and
    bag-of-words token F1 (should be near 1; residual differences come from section
    extraction and upstream's ``str.split('.')`` / ``capitalize()``). Our raw
    ``impression_original`` is scored too as a "no removal" reference.
    ``--rerun-upstream`` additionally re-runs the verbatim upstream function
    (HF pipeline, CPU fp32) on our impression_original for the matched studies.
(b) Expert test impressions: token F1, % rows with residual temporal terms (core
    lexicon), over-removal (expert tokens missing from ours) and under-removal
    (our tokens absent from the expert edit), for original / regex / GILBERT.

Usage:
    python -I scripts/validate_gilbert_vs_cxrpro.py [--root /path/to/XRayGpt]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for _path in (PROJECT_ROOT, SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from CXRayGPT1.cohort import COMPARISON_RE  # noqa: E402
from remove_priors_gilbert import (  # noqa: E402
    TEMPORAL_CORE_ANY_RE,
    content_words,
    split_sentences,
)

TEXT_COLUMN_CANDIDATES = ["report", "impression", "impressions", "text", "caption", "edited_report"]


def normalize(text: object) -> str:
    return " ".join(content_words("" if pd.isna(text) else str(text)))


def token_f1(pred: object, ref: object) -> float:
    """Bag-of-words F1 on lower-cased alphanumeric tokens; two empty texts score 1."""
    p, r = Counter(normalize(pred).split()), Counter(normalize(ref).split())
    if not p and not r:
        return 1.0
    common = sum((p & r).values())
    if common == 0:
        return 0.0
    precision, recall = common / sum(p.values()), common / sum(r.values())
    return 2 * precision * recall / (precision + recall)


def removal_errors(pred: object, ref: object) -> Dict[str, float]:
    """Over-removal: ref tokens missing from pred. Under-removal: pred tokens not in ref."""
    p, r = Counter(normalize(pred).split()), Counter(normalize(ref).split())
    over = sum((r - p).values())
    under = sum((p - r).values())
    return {"over_removed_tokens": over, "over_removed_frac": over / max(sum(r.values()), 1),
            "under_removed_tokens": under, "under_removed_frac": under / max(sum(p.values()), 1)}


def regex_filter(text: object) -> str:
    """cohort.py comparison-sentence rule applied to an impression."""
    return " ".join(s for s in split_sentences("" if pd.isna(text) else str(text))
                    if not COMPARISON_RE.search(s))


def _norm_id(value: object) -> str:
    text = str(value).strip()
    if text[:1] in "sSpP":
        text = text[1:]
    try:
        return str(int(float(text)))
    except ValueError:
        return text


def load_cxrpro(path: Path, text_col: Optional[str] = None) -> pd.DataFrame:
    """One row per study: study_id, subject_id (if present), cxrpro_text, n_dicoms, conflicting."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    lower = {c.lower(): c for c in frame.columns}
    if "study_id" not in lower:
        raise ValueError(f"{path}: no study_id column in {list(frame.columns)}")
    col = text_col or next((lower[c] for c in TEXT_COLUMN_CANDIDATES if c in lower), None)
    if col is None:
        raise ValueError(f"{path}: cannot find text column in {list(frame.columns)}; pass --text-col")
    frame = frame.rename(columns={lower["study_id"]: "study_id", col: "cxrpro_text"})
    frame["study_id"] = frame["study_id"].map(_norm_id)
    grouped = frame.groupby("study_id", sort=True)
    out = grouped.agg(cxrpro_text=("cxrpro_text", "first"),
                      n_rows=("cxrpro_text", "size"),
                      n_distinct_text=("cxrpro_text", lambda s: s.map(normalize).nunique()))
    out["conflicting_text"] = out["n_distinct_text"] > 1
    return out.reset_index()


def load_ours(path: Path) -> pd.DataFrame:
    cols = ["subject_id", "study_id", "split", "report_target_source", "impression_original",
            "impression_gilbert"]
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=cols)
    frame["study_id"] = frame["study_id"].map(_norm_id)
    return frame


def compare_train(ours: pd.DataFrame, cxrpro: pd.DataFrame,
                  upstream: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, object], pd.DataFrame]:
    merged = ours.merge(cxrpro, on="study_id", how="inner")
    merged["exact_gilbert"] = merged["impression_gilbert"].map(normalize) == merged["cxrpro_text"].map(normalize)
    merged["f1_gilbert"] = [token_f1(a, b) for a, b in zip(merged["impression_gilbert"], merged["cxrpro_text"])]
    merged["exact_original"] = merged["impression_original"].map(normalize) == merged["cxrpro_text"].map(normalize)
    merged["f1_original"] = [token_f1(a, b) for a, b in zip(merged["impression_original"], merged["cxrpro_text"])]
    metrics: Dict[str, object] = {
        "cxrpro_studies": int(len(cxrpro)), "matched_cohort_studies": int(len(merged)),
        "matched_by_split": merged["split"].value_counts().to_dict(),
        "our_impression_empty": int((merged["impression_original"].str.len() == 0).sum()),
        "cxrpro_conflicting_text_studies": int(merged["conflicting_text"].sum()),
        "exact_match_gilbert_pct": _pct(merged["exact_gilbert"]),
        "token_f1_gilbert_mean": _mean(merged["f1_gilbert"]),
        "token_f1_gilbert_ge_0.95_pct": _pct(merged["f1_gilbert"] >= 0.95),
        "exact_match_original_pct": _pct(merged["exact_original"]),
        "token_f1_original_mean": _mean(merged["f1_original"]),
    }
    if upstream is not None:
        merged["impression_upstream"] = merged["study_id"].map(upstream).fillna("")
        merged["exact_upstream"] = merged["impression_upstream"].map(normalize) == merged["cxrpro_text"].map(normalize)
        merged["f1_upstream"] = [token_f1(a, b) for a, b in zip(merged["impression_upstream"], merged["cxrpro_text"])]
        metrics["exact_match_upstream_rerun_pct"] = _pct(merged["exact_upstream"])
        metrics["token_f1_upstream_rerun_mean"] = _mean(merged["f1_upstream"])
    return metrics, merged


def compare_test(ours: pd.DataFrame, expert: pd.DataFrame) -> Tuple[Dict[str, object], pd.DataFrame]:
    merged = ours.merge(expert.rename(columns={"cxrpro_text": "expert_text"}), on="study_id", how="inner")
    merged["impression_regex"] = merged["impression_original"].map(regex_filter)
    metrics: Dict[str, object] = {
        "expert_studies": int(len(expert)), "matched_cohort_studies": int(len(merged)),
        "matched_by_split": merged["split"].value_counts().to_dict(),
        "expert_residual_temporal_pct": _pct(merged["expert_text"].map(_has_temporal)),
    }
    for name in ["original", "regex", "gilbert"]:
        col = f"impression_{name}"
        merged[f"f1_{name}"] = [token_f1(a, b) for a, b in zip(merged[col], merged["expert_text"])]
        errors = pd.DataFrame([removal_errors(a, b) for a, b in zip(merged[col], merged["expert_text"])],
                              index=merged.index)
        for key in errors:
            merged[f"{key}_{name}"] = errors[key]
        metrics[name] = {
            "token_f1_mean": _mean(merged[f"f1_{name}"]),
            "exact_match_pct": _pct(merged[col].map(normalize) == merged["expert_text"].map(normalize)),
            "residual_temporal_pct": _pct(merged[col].map(_has_temporal)),
            "over_removal_any_pct": _pct(errors["over_removed_tokens"] > 0),
            "over_removed_frac_mean": _mean(errors["over_removed_frac"]),
            "under_removal_any_pct": _pct(errors["under_removed_tokens"] > 0),
            "under_removed_frac_mean": _mean(errors["under_removed_frac"]),
            "empty": int((merged[col].str.len() == 0).sum()),
        }
    return metrics, merged


def _has_temporal(text: object) -> bool:
    return bool(TEMPORAL_CORE_ANY_RE.search("" if pd.isna(text) else str(text)))


def _pct(mask: pd.Series) -> float:
    return round(100 * float(mask.mean()), 2) if len(mask) else float("nan")


def _mean(values: pd.Series) -> float:
    return round(float(values.mean()), 4) if len(values) else float("nan")


def rerun_upstream(texts: Dict[str, str]) -> Dict[str, str]:
    """Verbatim upstream remove_priors on CPU fp32 (slow; matched train studies only)."""
    from transformers import pipeline

    from remove_priors_gilbert import load_model, upstream_remove_priors

    tokenizer, model, _ = load_model(device="cpu", dtype="fp32")
    pipe = pipeline(task="token-classification", model=model, tokenizer=tokenizer,
                    aggregation_strategy="simple", device=-1)
    return {sid: upstream_remove_priors(pipe, text) if text else "" for sid, text in texts.items()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--targets", type=Path, default=None)
    parser.add_argument("--cxr-pro-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--text-col", default=None, help="CXR-PRO text column (auto-detected)")
    parser.add_argument("--rerun-upstream", action="store_true")
    parser.add_argument("--rerun-limit", type=int, default=2000)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    targets = args.targets or root / "experiments/experiment1/report_targets/targets_v1.csv.gz"
    cxr_dir = args.cxr_pro_dir or root / "data/cxr-pro"
    out_dir = args.out_dir or root / "experiments/experiment1/report_targets/cxrpro_validation"
    train_csv, test_csv = cxr_dir / "mimic_train_impressions.csv", cxr_dir / "mimic_test_impressions.csv"
    if not (train_csv.exists() or test_csv.exists()):
        print(f"No CXR-PRO files in {cxr_dir}; download PhysioNet cxr-pro 1.0.0 first.", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    ours = load_ours(targets)
    summary: Dict[str, object] = {"targets": str(targets), "cxr_pro_dir": str(cxr_dir)}
    if train_csv.exists():
        cxrpro = load_cxrpro(train_csv, args.text_col)
        upstream = None
        if args.rerun_upstream:
            matched = ours[ours["study_id"].isin(cxrpro["study_id"])].head(args.rerun_limit)
            upstream = rerun_upstream(dict(zip(matched["study_id"], matched["impression_original"])))
        metrics, merged = compare_train(ours, cxrpro, upstream)
        summary["train_reproduction"] = metrics
        merged.to_csv(out_dir / "train_reproduction_rows.csv.gz", index=False)
    if test_csv.exists():
        expert = load_cxrpro(test_csv, args.text_col)
        metrics, merged = compare_test(ours, expert)
        summary["test_expert"] = metrics
        merged.to_csv(out_dir / "test_expert_rows.csv.gz", index=False)
    (out_dir / "cxrpro_validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
