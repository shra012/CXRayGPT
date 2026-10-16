#!/usr/bin/env python3
"""Prespecified Experiment 2 data subsets (CPU only, deterministic, aggregates-only output).

Builds, from the frozen locked cohort (``experiments/experiment1/locked_cohort/manifest.csv``,
SHA-256 verified against ``FREEZE.md``), three patient-level subsets fixed by
``experiments/experiment2/PROTOCOL_AMENDMENTS.md`` (A12, A13, A14) before any Experiment 2
model is trained beyond smoke tests and before any test access:

(a) Generator training set (A12): the first 40% of locked-train *studies* in the frozen,
    prevalence-balanced patient order of the Experiment 1 train subset
    (``download_plan_B/train_subset_manifest.csv`` ``patient_rank``; built by
    ``scripts/make_train_subset.py`` with seed 20261015, systematic interleaving across
    strata plus greedy look-ahead so that every patient-boundary prefix is balanced).
    Restricted to locked-train patients, cut at the first patient boundary whose cumulative
    study count reaches ``round(0.40 * N_train)``. Whole patients only. Because it is a prefix
    of one fixed order, it is nested in every longer prefix (the A6 50% prefix is written
    with the same rule, so 40% c 50% c 100%).
(b) K = 5 patient folds inside (a) for cross-fitting the injected labels (A14). Patients
    are sorted by (studies per patient, rarest positive label, view pattern, seeded key),
    folds are dealt in seeded random order within consecutive blocks of K, then
    same-studies-per-patient swaps between folds are accepted when they lower the summed
    squared standardised prevalence deviation of the folds. Every patient is in exactly one
    fold; fold study totals stay equal to the initial deal.
(c) Generator checkpoint-selection subset of val (A13): exactly 2,500 val studies, whole
    patients, allocated proportionally to ``split_source`` (official validate vs train
    carve-out) and drawn inside each stratum with the balanced sampler of
    ``scripts/make_train_subset.py`` (``select``: implicitly stratified systematic sample,
    exact study total, same-size balancing swaps) on 14 U-Zero labels, uncertain counts,
    PA share, lateral share, patient-level any-positive flags and studies-per-patient bins.

Outputs (``--out-dir``, default ``experiments/experiment2/subsets/``):
  generator_train_40pct.csv      study_id, subject_id, patient_order_rank, cv_fold   (gitignored)
  a6_train_prefix50.csv          study_id, subject_id, patient_order_rank            (gitignored)
  val_selection_subset.csv       study_id, subject_id, split_source                  (gitignored)
  subsets_summary.json           parameters, input hashes, counts, prevalence deviations, checks
  checksums.sha256               SHA-256 of the outputs and inputs

No report text is read (``usecols`` excludes every text column) and nothing row-level is
printed; stdout carries aggregate counts only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP1 = ROOT / "experiments" / "experiment1"
DEFAULT_MANIFEST = EXP1 / "locked_cohort" / "manifest.csv"
DEFAULT_ORDER = EXP1 / "download_plan_B" / "train_subset_manifest.csv"
DEFAULT_FREEZE = EXP1 / "FREEZE.md"
DEFAULT_OUT = ROOT / "experiments" / "experiment2" / "subsets"
MAKE_TRAIN_SUBSET = ROOT / "scripts" / "make_train_subset.py"

# Hard-coded frozen values (FREEZE.md); the script also parses FREEZE.md and requires agreement.
FROZEN_MANIFEST_SHA256 = "ed6a787cd3bd20c48b2b2a42800ed6b19ebfc4aa6cdd99ea244b8def9d95e733"
FROZEN_ORDER_SHA256 = "e3e35c0654fdd070876733bb4ca9c215bc9628cb824495183887a83f833b294b"

SEED = 20261015
GENERATOR_FRACTION = 0.40
A6_FRACTION = 0.50
N_FOLDS = 5
VAL_SELECTION_STUDIES = 2500

LABEL_KEYS = (
    "atelectasis", "cardiomegaly", "consolidation", "edema", "enlarged_cardiomediastinum",
    "fracture", "lung_lesion", "lung_opacity", "no_finding", "pleural_effusion",
    "pleural_other", "pneumonia", "pneumothorax", "support_devices",
)
PRIMARY_KEYS = ("atelectasis", "cardiomegaly", "consolidation", "edema", "lung_opacity",
                "no_finding", "pleural_effusion", "pneumonia", "support_devices")
MANIFEST_COLUMNS = (["subject_id", "study_id", "split", "official_split", "split_source", "view_position",
                     "study_has_lateral"] + [f"label_{k}" for k in LABEL_KEYS]
                    + [f"raw_label_{k}" for k in LABEL_KEYS])

# Prespecified acceptance checks (A12-A14). Fixed before the script was first run on real data.
MAX_REL_DEV_PRIMARY_SUBSET = 0.05   # (a) and (c): |relative prevalence deviation|, 9 primary labels
MAX_REL_DEV_PRIMARY_FOLD = 0.10     # (b): per fold vs the generator set, 9 primary labels
MAX_ABS_DEV_PA = 0.01               # PA share, (a) and (c)


# ----------------------------------------------------------------------------- utilities
def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_make_train_subset():
    spec = importlib.util.spec_from_file_location("make_train_subset", MAKE_TRAIN_SUBSET)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MTS = _load_make_train_subset()


def frozen_hashes_from_freeze_md(freeze_md: Path) -> dict:
    """Parse the primary-cohort manifest hash and the train-subset manifest hash from FREEZE.md."""
    text = Path(freeze_md).read_text(encoding="utf-8")
    out = {}
    primary = text.split("## Outputs: primary cohort", 1)
    if len(primary) == 2:
        section = primary[1].split("\n## ", 1)[0]
        m = re.search(r"\|\s*`manifest\.csv`\s*\|\s*`([0-9a-f]{64})`", section)
        if m:
            out["manifest"] = m.group(1)
    m = re.search(r"\|\s*`download_plan_B/train_subset_manifest\.csv`\s*\|\s*`([0-9a-f]{64})`", text)
    if m:
        out["order"] = m.group(1)
    return out


def verify_inputs(manifest: Path, order: Path, freeze_md: Path | None,
                  expected_manifest: str | None = FROZEN_MANIFEST_SHA256,
                  expected_order: str | None = FROZEN_ORDER_SHA256) -> dict:
    got = {"manifest": sha256_file(manifest), "order": sha256_file(order)}
    if freeze_md is not None:
        frozen = frozen_hashes_from_freeze_md(freeze_md)
        for key in ("manifest", "order"):
            if key not in frozen:
                raise SystemExit(f"FREEZE.md: no frozen hash found for {key}")
            if expected := {"manifest": expected_manifest, "order": expected_order}[key]:
                if frozen[key] != expected:
                    raise SystemExit(f"FREEZE.md {key} hash {frozen[key]} != hard-coded frozen {expected}")
            if got[key] != frozen[key]:
                raise SystemExit(f"{key} sha256 {got[key]} != FREEZE.md {frozen[key]}")
    else:
        for key, expected in (("manifest", expected_manifest), ("order", expected_order)):
            if expected is not None and got[key] != expected:
                raise SystemExit(f"{key} sha256 {got[key]} != expected {expected}")
    return got


def load_manifest(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in MANIFEST_COLUMNS if c not in header]
    if missing:
        raise SystemExit(f"manifest lacks columns {missing}")
    df = pd.read_csv(path, usecols=MANIFEST_COLUMNS)
    if not df["study_id"].is_unique:
        raise SystemExit("manifest study_id not unique")
    labels = df[[f"label_{k}" for k in LABEL_KEYS]].to_numpy()
    raw = df[[f"raw_label_{k}" for k in LABEL_KEYS]].to_numpy(dtype=float)
    if int(((raw == 1).astype(int) != labels).sum()):
        raise SystemExit("label_* (U-Zero) disagrees with raw_label_* == 1")
    return df


def profiles(frame: pd.DataFrame):
    """Patient profiles and balancing features via make_train_subset (same feature set)."""
    frame = frame.sort_values(["subject_id", "study_id"], kind="stable").reset_index(drop=True)
    labels = frame[[f"label_{k}" for k in LABEL_KEYS]].to_numpy(dtype=np.int8)
    raw = frame[[f"raw_label_{k}" for k in LABEL_KEYS]].to_numpy(dtype=float)
    uncertain = (raw == -1).astype(np.int8)
    pat = MTS.patient_profiles(frame, labels, uncertain)
    F, kinds, names = MTS.build_features(pat)
    return pat, F, kinds, names


def prevalence_table(frame: pd.DataFrame, subset: pd.DataFrame) -> dict:
    """Study-level U-Zero prevalence, PA and lateral shares: parent vs subset (aggregates only)."""
    rows = {}
    for k in LABEL_KEYS:
        col = f"label_{k}"
        p, s = float(frame[col].mean()), float(subset[col].mean())
        rows[k] = {"parent_positives": int(frame[col].sum()), "parent_prevalence": round(p, 6),
                   "subset_positives": int(subset[col].sum()), "subset_prevalence": round(s, 6),
                   "abs_deviation": round(s - p, 6), "rel_deviation": round((s - p) / p, 6) if p > 0 else None,
                   "primary_label": k in PRIMARY_KEYS}
    def share(df, mask):
        return float(mask(df).mean())
    pa = lambda df: df["view_position"].astype(str) == "PA"
    lat = lambda df: df["study_has_lateral"].astype(bool)
    extra = {
        "pa_share": {"parent": round(share(frame, pa), 6), "subset": round(share(subset, pa), 6),
                     "abs_deviation": round(share(subset, pa) - share(frame, pa), 6)},
        "lateral_share": {"parent": round(share(frame, lat), 6), "subset": round(share(subset, lat), 6),
                          "abs_deviation": round(share(subset, lat) - share(frame, lat), 6)},
        "studies_per_patient_mean": {
            "parent": round(len(frame) / frame["subject_id"].nunique(), 4),
            "subset": round(len(subset) / subset["subject_id"].nunique(), 4)},
    }
    rel_primary = [abs(r["rel_deviation"]) for k, r in rows.items() if k in PRIMARY_KEYS and r["rel_deviation"] is not None]
    rel_all = [abs(r["rel_deviation"]) for r in rows.values() if r["rel_deviation"] is not None]
    abs_all = [abs(r["abs_deviation"]) for r in rows.values()]
    worst = max(((abs(r["rel_deviation"]), k) for k, r in rows.items() if r["rel_deviation"] is not None))
    return {"labels_u_zero": rows, **extra,
            "max_abs_rel_deviation_primary9": round(max(rel_primary), 6),
            "max_abs_rel_deviation_all14": round(max(rel_all), 6),
            "worst_rel_label_all14": worst[1],
            "max_abs_deviation_all14": round(max(abs_all), 6)}


# --------------------------------------------------------------------- (a) prefix subsets
def ordered_train_patients(train: pd.DataFrame, order: pd.DataFrame) -> pd.DataFrame:
    """Locked-train patients in frozen ``patient_rank`` order, with study counts."""
    rank = order.groupby("subject_id")["patient_rank"].min()
    m = train.groupby("subject_id").size().rename("m")
    missing = sorted(set(m.index) - set(rank.index))
    if missing:
        raise SystemExit(f"{len(missing)} locked-train patients have no frozen patient_rank")
    pts = m.to_frame().join(rank, how="left").sort_values("patient_rank", kind="stable")
    pts["order_rank"] = np.arange(1, len(pts) + 1)
    return pts


def prefix_patients(pts: pd.DataFrame, fraction: float) -> tuple[pd.Index, int]:
    total = int(pts["m"].sum())
    target = int(round(fraction * total))
    cum = pts["m"].cumsum().to_numpy()
    k = int(np.searchsorted(cum, target, side="left")) + 1
    k = min(k, len(pts))
    return pts.index[:k], target


# --------------------------------------------------------------------------- (b) folds
def assign_folds(frame: pd.DataFrame, k: int, seed: int, swap_iters: int = 20000, cand_cap: int = 2000):
    """Patient-level K folds, balanced on the make_train_subset feature set."""
    pat, F, kinds, names = profiles(frame)
    m = pat["m"].to_numpy()
    n = len(m)
    if n < k:
        raise SystemExit(f"cannot make {k} folds from {n} patients")
    rng = np.random.default_rng([seed, 2])
    total_studies = m.sum()
    study_prev = np.array([pat[f"pos::{name}"].sum() for name in MTS.LABELS]) / total_studies
    rarity_order = [MTS.LABELS[i] for i in np.argsort(study_prev, kind="stable")]
    rare_key = MTS.rarest_label_key(pat, rarity_order)
    vpat = MTS.view_pattern(pat)
    order = np.lexsort((rng.random(n), vpat, rare_key, m))
    fold = np.empty(n, dtype=np.int64)
    for start in range(0, n, k):
        block = order[start:start + k]
        fold[block] = rng.permutation(k)[: len(block)]

    is_study = kinds == "study"
    P = np.where(is_study, F.sum(0) / m.sum(), F.sum(0) / n)
    S = np.vstack([F[fold == f].sum(0) for f in range(k)])
    ns = np.array([m[fold == f].sum() for f in range(k)], dtype=float)
    npat = np.array([(fold == f).sum() for f in range(k)], dtype=float)
    denom = np.where(is_study[None, :], ns[:, None], npat[:, None])
    se = np.sqrt(np.maximum(P * (1 - P), 1e-12)[None, :] / denom * (1 - 1 / k))

    def fold_obj(sums, f):
        """Sum of squared standardised deviations; ``f`` scalar or array aligned with ``sums`` rows."""
        return (((sums / denom[f] - P) / se[f]) ** 2).sum(-1)

    O = np.array([fold_obj(S[f], f) for f in range(k)])
    obj_before = float(O.sum())
    by_m = {int(s): np.flatnonzero(m == s) for s in np.unique(m)}
    accepted = 0
    for _ in range(swap_iters):
        a = int(rng.integers(n))
        fa = int(fold[a])
        pool = by_m[int(m[a])]
        cand = pool[fold[pool] != fa]
        if len(cand) == 0:
            continue
        if len(cand) > cand_cap:
            cand = rng.choice(cand, cand_cap, replace=False)
        fb = fold[cand]
        new_a = fold_obj(S[fa] - F[a] + F[cand], fa)
        new_b = fold_obj(S[fb] - F[cand] + F[a], fb)
        delta = new_a + new_b - O[fa] - O[fb]
        j = int(np.argmin(delta))
        if delta[j] < -1e-12:
            c, f2 = int(cand[j]), int(fb[j])
            S[fa] += F[c] - F[a]
            S[f2] += F[a] - F[c]
            O[fa], O[f2] = new_a[j], new_b[j]
            fold[a], fold[c] = f2, fa
            accepted += 1
    obj_after = float(O.sum())
    fold_of = pd.Series(fold + 1, index=pat.index, name="cv_fold")  # folds 1..K
    info = {"swap_iterations": swap_iters, "swaps_accepted": accepted, "candidate_cap": cand_cap,
            "objective_sum_z2_before": round(obj_before, 4), "objective_sum_z2_after": round(obj_after, 4),
            "objective_expected_random_assignment_approx": int(k * len(P)),
            "balanced_features": len(names)}
    return fold_of, info


# ----------------------------------------------------------------- (c) val selection subset
def val_selection(val: pd.DataFrame, n_target: int, seed: int, swap_iters: int = 30000,
                  cand_cap: int = 3000):
    """Exactly ``n_target`` val studies, whole patients, proportional to split_source."""
    total = len(val)
    if not 0 < n_target < total:
        raise SystemExit(f"val selection target {n_target} out of range (val has {total} studies)")
    strata = sorted(val["split_source"].astype(str).unique())
    sizes = {s: int((val["split_source"].astype(str) == s).sum()) for s in strata}
    # Largest-remainder allocation of the study total.
    raw = {s: n_target * sizes[s] / total for s in strata}
    alloc = {s: int(np.floor(raw[s])) for s in strata}
    for s in sorted(strata, key=lambda s: (-(raw[s] - alloc[s]), s))[: n_target - sum(alloc.values())]:
        alloc[s] += 1
    chosen, info = [], {}
    for i, s in enumerate(strata):
        part = val[val["split_source"].astype(str) == s]
        if part.groupby("subject_id")["split_source"].nunique().max() > 1:
            raise SystemExit("a val patient spans several split_source strata")
        pat, F, kinds, names = profiles(part)
        rng = np.random.default_rng([seed, 3, i])
        fraction = alloc[s] / len(part)
        selected, _bal, target, initial, refinement, _strata = MTS.select(pat, F, kinds, fraction, rng,
                                                                           swap_iters, cand_cap)
        if target != alloc[s]:
            raise SystemExit(f"stratum {s}: target {target} != allocation {alloc[s]}")
        subj = pat.index.to_numpy()[selected]
        chosen.append(part[part["subject_id"].isin(subj)])
        info[s] = {"stratum_studies": len(part), "stratum_patients": int(part["subject_id"].nunique()),
                   "allocated_studies": alloc[s], "selected_studies": int(pat["m"].to_numpy()[selected].sum()),
                   "selected_patients": int(selected.sum()), "initial_sample": initial,
                   "refinement": refinement, "balanced_features": len(names)}
    sub = pd.concat(chosen).sort_values(["subject_id", "study_id"], kind="stable").reset_index(drop=True)
    return sub, info


# --------------------------------------------------------------------------------- build
def build(manifest_df: pd.DataFrame, order_df: pd.DataFrame, *, seed: int = SEED,
          generator_fraction: float = GENERATOR_FRACTION, a6_fraction: float = A6_FRACTION,
          n_folds: int = N_FOLDS, val_studies: int = VAL_SELECTION_STUDIES,
          fold_swap_iters: int = 20000, val_swap_iters: int = 30000) -> dict:
    """Pure function: returns the three output frames and the summary dict (no I/O)."""
    train = manifest_df[manifest_df["split"] == "train"].copy()
    val = manifest_df[manifest_df["split"] == "val"].copy()
    if len(train) == 0 or len(val) == 0:
        raise SystemExit("manifest needs train and val rows")

    pts = ordered_train_patients(train, order_df)
    gen_pids, gen_target = prefix_patients(pts, generator_fraction)
    a6_pids, a6_target = prefix_patients(pts, a6_fraction)
    gen = train[train["subject_id"].isin(gen_pids)].copy()
    a6 = train[train["subject_id"].isin(a6_pids)].copy()
    gen["patient_order_rank"] = gen["subject_id"].map(pts["order_rank"])
    a6["patient_order_rank"] = a6["subject_id"].map(pts["order_rank"])

    fold_of, fold_info = assign_folds(gen, n_folds, seed, swap_iters=fold_swap_iters)
    gen["cv_fold"] = gen["subject_id"].map(fold_of).astype(int)
    gen = gen.sort_values(["patient_order_rank", "study_id"], kind="stable").reset_index(drop=True)
    a6 = a6.sort_values(["patient_order_rank", "study_id"], kind="stable").reset_index(drop=True)

    vsel, val_info = val_selection(val, val_studies, seed, swap_iters=val_swap_iters)

    # Structural checks (all must hold).
    checks = {
        "generator_patient_complete": bool(len(gen) == int(pts.loc[gen_pids, "m"].sum())),
        "generator_reaches_target_minimal": bool(len(gen) >= gen_target
                                                 and len(gen) - int(pts.loc[gen_pids[-1], "m"]) < gen_target),
        "generator_nested_in_a6_prefix50": bool(set(gen["study_id"]) <= set(a6["study_id"])),
        "generator_train_split_only": bool(set(gen["study_id"]) <= set(train["study_id"])),
        "folds_partition_generator_set": bool(gen["cv_fold"].between(1, n_folds).all()
                                              and gen.groupby("subject_id")["cv_fold"].nunique().max() == 1),
        "val_selection_exact_size": bool(len(vsel) == val_studies),
        "val_selection_patient_complete": bool(
            (vsel.groupby("subject_id").size()
             == val[val["subject_id"].isin(vsel["subject_id"])].groupby("subject_id").size()).all()),
        "val_selection_val_split_only": bool(set(vsel["study_id"]) <= set(val["study_id"])),
    }

    gen_prev = prevalence_table(train, gen)
    a6_prev = prevalence_table(train, a6)
    val_prev = prevalence_table(val, vsel)
    val_prev_by_source = {s: prevalence_table(val[val["split_source"] == s], vsel[vsel["split_source"] == s])
                          for s in sorted(val["split_source"].unique())}
    folds = {}
    for f in range(1, n_folds + 1):
        part = gen[gen["cv_fold"] == f]
        tab = prevalence_table(gen, part)
        folds[str(f)] = {"patients": int(part["subject_id"].nunique()), "studies": int(len(part)),
                         "max_abs_rel_deviation_primary9": tab["max_abs_rel_deviation_primary9"],
                         "max_abs_rel_deviation_all14": tab["max_abs_rel_deviation_all14"],
                         "worst_rel_label_all14": tab["worst_rel_label_all14"],
                         "pa_share_abs_deviation": tab["pa_share"]["abs_deviation"],
                         "labels_u_zero": {k: {"positives": v["subset_positives"],
                                               "prevalence": v["subset_prevalence"],
                                               "rel_deviation": v["rel_deviation"]}
                                           for k, v in tab["labels_u_zero"].items()}}
    acceptance = {
        "generator_primary9_rel_dev_le_0.05": gen_prev["max_abs_rel_deviation_primary9"] <= MAX_REL_DEV_PRIMARY_SUBSET,
        "generator_pa_abs_dev_le_0.01": abs(gen_prev["pa_share"]["abs_deviation"]) <= MAX_ABS_DEV_PA,
        "val_selection_primary9_rel_dev_le_0.05": val_prev["max_abs_rel_deviation_primary9"] <= MAX_REL_DEV_PRIMARY_SUBSET,
        "val_selection_pa_abs_dev_le_0.01": abs(val_prev["pa_share"]["abs_deviation"]) <= MAX_ABS_DEV_PA,
        "every_fold_primary9_rel_dev_le_0.10": all(v["max_abs_rel_deviation_primary9"] <= MAX_REL_DEV_PRIMARY_FOLD
                                                   for v in folds.values()),
    }
    summary = {
        "seed": seed,
        "parent_counts": {
            "train": {"patients": int(train["subject_id"].nunique()), "studies": int(len(train))},
            "val": {"patients": int(val["subject_id"].nunique()), "studies": int(len(val)),
                    "by_split_source": {s: {"patients": int(g["subject_id"].nunique()), "studies": int(len(g))}
                                        for s, g in val.groupby("split_source")}},
        },
        "generator_train_40pct": {
            "fraction": generator_fraction, "target_studies": gen_target,
            "patients": int(gen["subject_id"].nunique()), "studies": int(len(gen)),
            "study_fraction_of_locked_train": round(len(gen) / len(train), 6),
            "patient_fraction_of_locked_train": round(gen["subject_id"].nunique() / train["subject_id"].nunique(), 6),
            "rule": "locked-train patients in frozen patient_rank order (train_subset_manifest.csv); smallest "
                    "patient-boundary prefix with cumulative studies >= round(fraction * locked-train studies)",
            "prevalence_vs_locked_train": gen_prev,
        },
        "a6_train_prefix50": {
            "fraction": a6_fraction, "target_studies": a6_target,
            "patients": int(a6["subject_id"].nunique()), "studies": int(len(a6)),
            "rule": "same order and cut rule as generator_train_40pct",
            "prevalence_vs_locked_train": a6_prev,
        },
        "cv_folds": {"k": n_folds, "unit": "patient", "method": fold_info, "folds": folds},
        "val_selection_subset": {
            "target_studies": val_studies, "studies": int(len(vsel)),
            "patients": int(vsel["subject_id"].nunique()),
            "study_fraction_of_val": round(len(vsel) / len(val), 6),
            "by_split_source": val_info,
            "prevalence_vs_val": val_prev,
            "prevalence_vs_val_by_split_source": val_prev_by_source,
        },
        "structural_checks": checks,
        "acceptance_checks_prespecified": {
            "thresholds": {"max_rel_dev_primary9_subset": MAX_REL_DEV_PRIMARY_SUBSET,
                           "max_rel_dev_primary9_fold": MAX_REL_DEV_PRIMARY_FOLD,
                           "max_abs_dev_pa_share": MAX_ABS_DEV_PA},
            "results": {k: bool(v) for k, v in acceptance.items()},
        },
        "all_checks_passed": bool(all(checks.values()) and all(acceptance.values())),
    }
    return {"generator": gen, "a6": a6, "val_selection": vsel, "summary": summary}


def write_outputs(result: dict, out_dir: Path, input_info: dict) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_csv = out_dir / "generator_train_40pct.csv"
    a6_csv = out_dir / "a6_train_prefix50.csv"
    val_csv = out_dir / "val_selection_subset.csv"
    summary_json = out_dir / "subsets_summary.json"
    checksums = out_dir / "checksums.sha256"
    result["generator"][["study_id", "subject_id", "patient_order_rank", "cv_fold"]].to_csv(gen_csv, index=False)
    result["a6"][["study_id", "subject_id", "patient_order_rank"]].to_csv(a6_csv, index=False)
    result["val_selection"][["study_id", "subject_id", "split_source"]].to_csv(val_csv, index=False)
    summary = {"script": "scripts/make_experiment2_subsets.py",
               "script_sha256": sha256_file(Path(__file__)),
               "make_train_subset_sha256": sha256_file(MAKE_TRAIN_SUBSET),
               "inputs": input_info, **result["summary"],
               "outputs_sha256": {p.name: sha256_file(p) for p in (gen_csv, a6_csv, val_csv)}}
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [f"{sha256_file(p)}  {p.name}" for p in (gen_csv, a6_csv, val_csv, summary_json)]
    for name, meta in input_info.items():
        lines.append(f"{meta['sha256']}  input:{meta['path']}")
    checksums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [gen_csv, a6_csv, val_csv, summary_json, checksums]


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--order", type=Path, default=DEFAULT_ORDER)
    ap.add_argument("--freeze-md", type=Path, default=DEFAULT_FREEZE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    hashes = verify_inputs(args.manifest, args.order, args.freeze_md)
    manifest_df = load_manifest(args.manifest)
    order_df = pd.read_csv(args.order, usecols=["patient_rank", "subject_id", "study_id"])
    result = build(manifest_df, order_df, seed=args.seed)
    input_info = {"manifest": {"path": _rel(args.manifest), "sha256": hashes["manifest"]},
                  "patient_order": {"path": _rel(args.order), "sha256": hashes["order"]},
                  "freeze_md": {"path": _rel(args.freeze_md), "sha256": sha256_file(args.freeze_md)}}
    paths = write_outputs(result, args.out_dir, input_info)
    s = result["summary"]
    brief = {
        "generator_train_40pct": {k: s["generator_train_40pct"][k] for k in ("patients", "studies", "target_studies")}
        | {k: s["generator_train_40pct"]["prevalence_vs_locked_train"][k]
           for k in ("max_abs_rel_deviation_primary9", "max_abs_rel_deviation_all14", "worst_rel_label_all14")},
        "a6_train_prefix50": {k: s["a6_train_prefix50"][k] for k in ("patients", "studies")},
        "cv_folds": {f: {k: v[k] for k in ("patients", "studies", "max_abs_rel_deviation_primary9")}
                     for f, v in s["cv_folds"]["folds"].items()},
        "val_selection_subset": {k: s["val_selection_subset"][k] for k in ("patients", "studies")}
        | {k: s["val_selection_subset"]["prevalence_vs_val"][k]
           for k in ("max_abs_rel_deviation_primary9", "max_abs_rel_deviation_all14", "worst_rel_label_all14")},
        "structural_checks": s["structural_checks"],
        "acceptance": s["acceptance_checks_prespecified"]["results"],
        "outputs": [_rel(p) for p in paths],
    }
    print(json.dumps(brief, indent=2))
    if not s["all_checks_passed"]:
        print("FAILED: a structural or prespecified acceptance check did not pass", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
