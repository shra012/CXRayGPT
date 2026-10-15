#!/usr/bin/env python3
"""Deterministic, patient-level, prevalence-preserving train subset for Experiment 1.

Why: bandwidth may only allow about half of the condition-B (``one_frontal_per_study``)
images. Validation and test are always downloaded in full (natural prevalence, never
subsampled). This script picks a subset of *train patients* (whole patients only, never
splitting a patient) whose study-level label prevalence, view mix, and studies-per-patient
distribution match the full eligible train split.

Method (balanced sampling, seed fixed):
  1. Aggregate each train patient into a profile: number of studies m, study-level positive
     counts for the 14 labels (U-Zero), uncertain (-1) counts from the raw CheXpert table,
     PA / AP study counts, studies with a lateral, and patient-level "any positive" flags.
  2. Implicit stratification + systematic sampling: patients are sorted by
     (m, rarest positive label carried by the patient, view pattern, seeded random key) and
     an equal-probability systematic sample is drawn at the requested fraction. Sorting by
     the rarest label follows the idea of iterative stratification (Sechidis et al., 2011):
     rare labels are allocated first, so their carriers are spread evenly.
  3. The study total is moved to the exact target by adding/removing single patients.
  4. Balancing refinement (in the spirit of the cube method, Deville & Tille, 2004): seeded
     random swaps of one selected and one unselected patient *with the same number of
     studies* are accepted when they reduce the sum of squared standardised prevalence
     deviations. Same-size swaps keep the study total and the studies-per-patient
     distribution exactly unchanged.
  5. Download order: selected patients are interleaved across strata in proportion to their
     study counts (systematic interleaving with seeded random order inside each stratum),
     then a small greedy look-ahead window picks, at each step, the next patient that keeps
     the running prefix closest to the full-train prevalence. All studies of a patient are
     contiguous, so stopping the download at any patient boundary leaves a patient-level,
     approximately prevalence-preserving prefix. The unselected train patients are ordered
     the same way (train_remainder_paths.txt) so the subset can later be extended to the
     full train split without changing anything already downloaded.

The downloader (scripts/download_mimic_jpg.py) submits paths in file order, so the order of
train_subset_paths.txt is the download order.

Outputs (in --out-dir):
  train_subset_paths.txt        relative_image_path per line, in download order
  train_subset_manifest.csv     download_rank, patient_rank, subject_id, study_id, dicom_id,
                                relative_image_path, view_position, stratum
  train_remainder_paths.txt     unselected train images, in extension order
  train_subset_prevalence.csv   per-feature full vs subset comparison
  train_subset_summary.json     parameters, exact counts, deviations, prefix checks
  train_subset_checksums.sha256 SHA-256 of all of the above and of the inputs
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum",
    "Fracture", "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion",
    "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices",
]
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / "experiments/experiment1/download_plan_B/download_plan.csv"
DEFAULT_CHEXPERT = ROOT / "mimic-cxr-2.0.0-chexpert.csv/mimic-cxr-2.0.0-chexpert.csv"
DEFAULT_OUT = ROOT / "experiments/experiment1/download_plan_B"
SEED = 20261015
DEFAULT_FRACTION = 0.4625
PREFIX_CHECKPOINTS = (0.05, 0.10, 0.25, 0.50, 0.75, 1.00)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_train(plan_path, chexpert_path):
    cols = ["subject_id", "study_id", "dicom_id", "split", "official_split", "split_source",
            "view_position", "study_has_lateral", "relative_image_path", "label_vector"]
    plan = pd.read_csv(plan_path, usecols=cols)
    n_all_images = len(plan)
    nontrain_images = int((plan["split"] != "train").sum())
    train = plan[plan["split"] == "train"].copy().reset_index(drop=True)
    if train["study_id"].duplicated().any():
        raise SystemExit("plan has more than one train image per study")
    labels = np.array([json.loads(v) for v in train["label_vector"]], dtype=np.int8)
    if labels.shape[1] != len(LABELS):
        raise SystemExit(f"expected {len(LABELS)} labels, got {labels.shape[1]}")

    raw = pd.read_csv(chexpert_path)
    raw = train[["subject_id", "study_id"]].merge(raw, on=["subject_id", "study_id"], how="left",
                                                   validate="one_to_one")
    ternary = raw[LABELS].to_numpy(dtype=float)
    # Consistency: U-Zero vector must equal (raw == 1).
    mismatch = int(((ternary == 1).astype(np.int8) != labels).sum())
    if mismatch:
        raise SystemExit(f"label_vector disagrees with raw CheXpert table in {mismatch} cells")
    uncertain = (ternary == -1).astype(np.int8)
    return train, labels, uncertain, n_all_images, nontrain_images


def patient_profiles(train, labels, uncertain):
    view = train["view_position"].astype(str)
    study = pd.DataFrame({"subject_id": train["subject_id"].to_numpy()})
    study["m"] = 1
    study["pa"] = (view == "PA").astype(int)
    study["ap"] = view.isin(["AP", "AP AXIAL"]).astype(int)
    study["lat"] = train["study_has_lateral"].astype(bool).astype(int)
    for j, name in enumerate(LABELS):
        study[f"pos::{name}"] = labels[:, j]
        study[f"unc::{name}"] = uncertain[:, j]
    pat = study.groupby("subject_id", sort=True).sum()
    return pat


def build_features(pat):
    """Feature matrix F (patients x k), feature kinds, and names.

    'study' features are summed and divided by the subset's study count; 'patient'
    features are 0/1 per patient and divided by the subset's patient count.
    """
    names, kinds, cols = [], [], []
    for name in LABELS:
        names.append(f"pos::{name}"); kinds.append("study"); cols.append(pat[f"pos::{name}"].to_numpy())
    for name in LABELS:
        unc = pat[f"unc::{name}"].to_numpy()
        if unc.sum() == 0:
            continue
        names.append(f"unc::{name}"); kinds.append("study"); cols.append(unc)
    names.append("view::PA"); kinds.append("study"); cols.append(pat["pa"].to_numpy())
    names.append("has_lateral"); kinds.append("study"); cols.append(pat["lat"].to_numpy())
    for name in LABELS:
        names.append(f"patient_any::{name}"); kinds.append("patient")
        cols.append((pat[f"pos::{name}"].to_numpy() > 0).astype(int))
    # Studies-per-patient bins as patient-level shares, so that download-order prefixes do not
    # defer heavy-utiliser patients (swaps keep these exact for the full subset anyway).
    bins = m_bin(pat["m"].to_numpy())
    for k, label in enumerate(M_BIN_LABELS):
        names.append(f"studies_per_patient::{label}"); kinds.append("patient")
        cols.append((bins == k).astype(int))
    F = np.vstack(cols).T.astype(np.float64)
    return F, np.array(kinds), names


class Balancer:
    """Tracks subset sums and evaluates standardised prevalence deviations."""

    def __init__(self, F, kinds, m, fraction):
        self.F = F
        self.m = m.astype(np.float64)
        self.is_study = kinds == "study"
        self.P = np.where(self.is_study, F.sum(0) / self.m.sum(), F.sum(0) / len(m))
        n_study = fraction * self.m.sum()
        n_pat = fraction * len(m)
        n = np.where(self.is_study, n_study, n_pat)
        # SE of a prevalence from a without-replacement sample of this size (FPC included).
        self.se = np.sqrt(np.maximum(self.P * (1 - self.P), 1e-12) / n * (1 - fraction))

    def prevalence(self, sums, n_study, n_pat):
        return sums / np.where(self.is_study, n_study, n_pat)

    def z(self, sums, n_study, n_pat):
        return (self.prevalence(sums, n_study, n_pat) - self.P) / self.se

    def objective(self, sums, n_study, n_pat):
        z = self.z(sums, n_study, n_pat)
        return float((z ** 2).sum())


def rarest_label_key(pat, labels_order):
    """Index (in rarity order) of the rarest positive label a patient carries; len() if none."""
    pos = np.vstack([pat[f"pos::{name}"].to_numpy() > 0 for name in labels_order]).T
    has_any = pos.any(1)
    first = np.argmax(pos, axis=1)
    return np.where(has_any, first, len(labels_order))


def view_pattern(pat):
    return np.where(pat["ap"].to_numpy() == 0, 0, np.where(pat["pa"].to_numpy() == 0, 1, 2))


M_BIN_EDGES = [1, 2, 3, 4, 6, 9, 13, 20, 10 ** 9]
M_BIN_LABELS = ["1", "2", "3", "4-5", "6-8", "9-12", "13-19", "20+"]


def m_bin(m):
    edges = M_BIN_EDGES
    return np.searchsorted(edges, m, side="right") - 1


def select(pat, F, kinds, fraction, rng, swap_iters, cand_cap):
    m = pat["m"].to_numpy()
    n = len(m)
    total_studies = int(m.sum())
    target = int(round(fraction * total_studies))
    bal = Balancer(F, kinds, m, fraction)

    # Rarity order by study-level U-Zero prevalence (rarest first).
    study_prev = np.array([pat[f"pos::{name}"].sum() for name in LABELS]) / total_studies
    rarity_order = [LABELS[i] for i in np.argsort(study_prev, kind="stable")]
    rare_key = rarest_label_key(pat, rarity_order)
    vpat = view_pattern(pat)
    rand = rng.random(n)
    order = np.lexsort((rand, vpat, rare_key, m))  # last key is primary: m

    # Equal-probability systematic sample over the implicitly stratified list.
    u = rng.random()
    pos_in_list = np.arange(n)
    picks = np.floor((pos_in_list + 1) * fraction + u) - np.floor(pos_in_list * fraction + u)
    selected = np.zeros(n, dtype=bool)
    selected[order[picks > 0]] = True
    initial = {"patients": int(selected.sum()), "studies": int(m[selected].sum())}

    sums = F[selected].sum(0)
    n_s, n_p = float(m[selected].sum()), float(selected.sum())

    # Exact study total: add/remove one patient at a time, choosing the best-balancing one.
    while int(n_s) != target:
        diff = target - int(n_s)
        if diff > 0:
            cand = np.flatnonzero(~selected & (m <= diff))
            sign = 1.0
        else:
            cand = np.flatnonzero(selected & (m <= -diff))
            sign = -1.0
        if len(cand) > cand_cap:
            cand = rng.choice(cand, cand_cap, replace=False)
        new_sums = sums + sign * F[cand]
        new_ns = n_s + sign * m[cand]
        new_np = n_p + sign
        prev = new_sums / np.where(bal.is_study, new_ns[:, None], new_np)
        obj = (((prev - bal.P) / bal.se) ** 2).sum(1)
        best = cand[int(np.argmin(obj))]
        selected[best] = sign > 0
        sums = sums + sign * F[best]
        n_s += sign * m[best]
        n_p += sign
    obj_before = bal.objective(sums, n_s, n_p)
    z_before = bal.z(sums, n_s, n_p)

    # Same-size swap refinement.
    by_m = {}
    for size in np.unique(m):
        by_m[int(size)] = np.flatnonzero(m == size)
    accepted = 0
    obj = obj_before
    for _ in range(swap_iters):
        # Draw a selected patient uniformly (rejection sample).
        while True:
            b = int(rng.integers(n))
            if selected[b]:
                break
        pool = by_m[int(m[b])]
        out = pool[~selected[pool]]
        if len(out) == 0:
            continue
        if len(out) > cand_cap:
            out = rng.choice(out, cand_cap, replace=False)
        new_sums = sums - F[b] + F[out]
        prev = new_sums / np.where(bal.is_study, n_s, n_p)
        cand_obj = (((prev - bal.P) / bal.se) ** 2).sum(1)
        k = int(np.argmin(cand_obj))
        if cand_obj[k] < obj - 1e-12:
            a = int(out[k])
            selected[b] = False
            selected[a] = True
            sums = new_sums[k]
            obj = float(cand_obj[k])
            accepted += 1
    refinement = {
        "swap_iterations": swap_iters,
        "swaps_accepted": accepted,
        "candidate_cap": cand_cap,
        "objective_sum_z2_before_refinement": round(obj_before, 4),
        "max_abs_z_before_refinement": round(float(np.abs(z_before).max()), 4),
        "objective_sum_z2_after_refinement": round(obj, 4),
        "max_abs_z_after_refinement": round(float(np.abs(bal.z(sums, n_s, n_p)).max()), 4),
        "expected_sum_z2_for_simple_random_sample_approx": len(bal.P),
    }
    strata = {"rare_key": rare_key, "vpat": vpat, "rarity_order": rarity_order}
    return selected, bal, target, initial, refinement, strata


def order_patients(idx, pat_m, F, bal, strata_key, rng, window):
    """Order patients so that every prefix is approximately balanced.

    Step 1 (systematic interleaving): inside each stratum patients are shuffled; each gets a
    key = (studies before it in the stratum + m/2) / stratum studies. Sorting by the key
    interleaves strata in proportion to their study counts.
    Step 2 (greedy look-ahead): walking the interleaved list, the next patient is the one
    among the next `window` candidates that minimises the prefix's sum of squared
    standardised deviations (SE of the current prefix size).
    """
    idx = np.asarray(idx)
    keys = np.empty(len(idx))
    sk = strata_key[idx]
    for s in np.unique(sk):
        members = np.flatnonzero(sk == s)
        members = members[rng.permutation(len(members))]
        mm = pat_m[idx[members]].astype(float)
        cum = np.cumsum(mm) - mm / 2
        keys[members] = cum / mm.sum() + rng.random(len(members)) * 1e-9
    base = idx[np.argsort(keys, kind="stable")]

    if window <= 1:
        return base
    remaining = list(base)
    out = []
    sums = np.zeros(F.shape[1])
    n_s = 0.0
    n_p = 0.0
    var = np.maximum(bal.P * (1 - bal.P), 1e-12)
    while remaining:
        cand = np.array(remaining[:window])
        new_sums = sums + F[cand]
        new_ns = n_s + pat_m[cand]
        new_np = n_p + 1
        denom = np.where(bal.is_study, new_ns[:, None], new_np)
        prev = new_sums / denom
        obj = ((prev - bal.P) ** 2 / (var / denom)).sum(1)
        k = int(np.argmin(obj))
        chosen = remaining.pop(k)
        out.append(chosen)
        sums = new_sums[k]
        n_s = float(new_ns[k])
        n_p = new_np
    return np.array(out)


def compare_table(pat, F, names, kinds, sel_mask):
    m = pat["m"].to_numpy()
    rows = []
    for j, name in enumerate(names):
        if kinds[j] == "study":
            full_n, sub_n = m.sum(), m[sel_mask].sum()
        else:
            full_n, sub_n = len(m), sel_mask.sum()
        full_c, sub_c = F[:, j].sum(), F[sel_mask, j].sum()
        p_full, p_sub = full_c / full_n, sub_c / sub_n
        rows.append({
            "feature": name,
            "denominator": "studies" if kinds[j] == "study" else "patients",
            "full_count": int(full_c),
            "full_prevalence": p_full,
            "subset_count": int(sub_c),
            "subset_prevalence": p_sub,
            "abs_deviation": p_sub - p_full,
            "rel_deviation": (p_sub - p_full) / p_full if p_full > 0 else np.nan,
            "subset_share_of_full_count": sub_c / full_c if full_c > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def prefix_checks(order, pat, F, names, kinds, checkpoints):
    m = pat["m"].to_numpy()
    cum = np.cumsum(m[order])
    total = cum[-1]
    full = compare_table(pat, F, names, kinds, np.ones(len(m), bool))
    results = []
    for frac in checkpoints:
        k = int(np.searchsorted(cum, frac * total, side="left")) + 1
        k = min(k, len(order))
        mask = np.zeros(len(m), bool)
        mask[order[:k]] = True
        tab = compare_table(pat, F, names, kinds, mask)
        pos = tab["feature"].str.startswith("pos::")
        results.append({
            "fraction_of_subset_studies": frac,
            "patients": int(k),
            "studies": int(cum[k - 1]),
            "max_abs_prevalence_deviation_pos_labels": float(tab.loc[pos, "abs_deviation"].abs().max()),
            "max_rel_prevalence_deviation_pos_labels": float(tab.loc[pos, "rel_deviation"].abs().max()),
            "worst_label_rel": tab.loc[pos].iloc[int(tab.loc[pos, "rel_deviation"].abs().argmax())]["feature"],
            "max_abs_deviation_all_features": float(tab["abs_deviation"].abs().max()),
            "pa_share": float(tab.loc[tab["feature"] == "view::PA", "subset_prevalence"].iloc[0]),
            "mean_studies_per_patient": float(cum[k - 1] / k),
        })
    del full
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    ap.add_argument("--chexpert", type=Path, default=DEFAULT_CHEXPERT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fraction", type=float, default=DEFAULT_FRACTION,
                    help="fraction of eligible train studies to keep (default 0.4625)")
    ap.add_argument("--target-total-fraction", type=float, default=None,
                    help="alternatively: fraction of ALL selected images (train+val+test) to end up "
                         "with; val/test are always complete, so the train fraction is derived")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--swap-iters", type=int, default=30000)
    ap.add_argument("--candidate-cap", type=int, default=3000)
    ap.add_argument("--order-window", type=int, default=1024)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    train, labels, uncertain, n_all, n_nontrain = load_train(args.plan, args.chexpert)
    n_train = len(train)
    if args.target_total_fraction is not None:
        fraction = (args.target_total_fraction * n_all - n_nontrain) / n_train
    else:
        fraction = args.fraction
    if not 0 < fraction <= 1:
        raise SystemExit(f"train fraction {fraction} out of range")

    pat = patient_profiles(train, labels, uncertain)
    F, kinds, names = build_features(pat)
    selected, bal, target, initial, refinement, strata = select(
        pat, F, kinds, fraction, rng, args.swap_iters, args.candidate_cap)

    m = pat["m"].to_numpy()
    strata_key = (m_bin(m) * 100 + strata["rare_key"] * 3 + strata["vpat"]).astype(np.int64)
    sel_idx = np.flatnonzero(selected)
    rem_idx = np.flatnonzero(~selected)
    sub_order = order_patients(sel_idx, m, F, bal, strata_key, rng, args.order_window)
    rem_bal = Balancer(F, kinds, m, 1 - fraction) if fraction < 1 else bal
    rem_order = order_patients(rem_idx, m, F, rem_bal, strata_key, rng, args.order_window) if len(rem_idx) else rem_idx

    subjects = pat.index.to_numpy()
    def rows_for(order, start_rank=1):
        rank = pd.DataFrame({"subject_id": subjects[order], "patient_rank": np.arange(1, len(order) + 1),
                             "stratum": strata_key[order]})
        df = train.merge(rank, on="subject_id", how="inner")
        # within a patient, studies in study_id order (contiguous per patient)
        df = df.sort_values(["patient_rank", "study_id"], kind="stable").reset_index(drop=True)
        df.insert(0, "download_rank", np.arange(start_rank, start_rank + len(df)))
        return df

    sub_df = rows_for(sub_order)
    rem_df = rows_for(rem_order)
    assert len(sub_df) == target, (len(sub_df), target)
    assert set(sub_df["subject_id"]).isdisjoint(set(rem_df["subject_id"]))
    assert len(sub_df) + len(rem_df) == n_train

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    paths_txt = out / "train_subset_paths.txt"
    manifest_csv = out / "train_subset_manifest.csv"
    remainder_txt = out / "train_remainder_paths.txt"
    prevalence_csv = out / "train_subset_prevalence.csv"
    summary_json = out / "train_subset_summary.json"
    checksums = out / "train_subset_checksums.sha256"

    paths_txt.write_text("\n".join(sub_df["relative_image_path"]) + "\n", encoding="utf-8")
    remainder_txt.write_text("\n".join(rem_df["relative_image_path"]) + "\n", encoding="utf-8")
    sub_df[["download_rank", "patient_rank", "subject_id", "study_id", "dicom_id", "relative_image_path",
            "view_position", "stratum"]].to_csv(manifest_csv, index=False)

    table = compare_table(pat, F, names, kinds, selected)
    table.to_csv(prevalence_csv, index=False, float_format="%.6g")

    pos = table[table["feature"].str.startswith("pos::")].copy()
    pos["label"] = pos["feature"].str[5:]
    # studies-per-patient distribution
    def spp(mask):
        vals = m[mask]
        q = np.percentile(vals, [25, 50, 75, 90, 99])
        return {"mean": round(float(vals.mean()), 4), "p25": float(q[0]), "median": float(q[1]),
                "p75": float(q[2]), "p90": float(q[3]), "p99": float(q[4]), "max": int(vals.max())}
    hist_full = pd.Series(m).value_counts().sort_index()
    hist_sub = pd.Series(m[selected]).value_counts().reindex(hist_full.index, fill_value=0)
    ratio = (hist_sub / hist_full)
    views_full = train["view_position"].value_counts().to_dict()
    views_sub = sub_df["view_position"].value_counts().to_dict()
    rare = ["Pleural Other", "Fracture", "Lung Lesion", "Enlarged Cardiomediastinum", "Pneumothorax"]

    summary = {
        "script": "scripts/make_train_subset.py",
        "seed": args.seed,
        "inputs": {
            "plan": str(args.plan.relative_to(ROOT)) if args.plan.is_relative_to(ROOT) else str(args.plan),
            "plan_sha256": sha256_file(args.plan),
            "chexpert": str(args.chexpert.relative_to(ROOT)) if args.chexpert.is_relative_to(ROOT) else str(args.chexpert),
            "chexpert_sha256": sha256_file(args.chexpert),
        },
        "label_policy": "U-Zero (1 -> 1; 0, -1, blank -> 0); uncertain (-1) counts balanced and reported for U-Ones",
        "target_arithmetic": {
            "all_selected_images_condition_B": n_all,
            "val_plus_test_images_always_downloaded": n_nontrain,
            "eligible_train_studies": n_train,
            "eligible_train_patients": int(len(pat)),
            "train_fraction_used": fraction,
            "train_target_studies": target,
            "train_target_rule": "round(train_fraction * eligible_train_studies)",
            "total_images_to_download": n_nontrain + target,
            "total_fraction_of_all_selected": (n_nontrain + target) / n_all,
            "exact_half_reference": {
                "half_of_all_images": n_all / 2,
                "train_studies_needed_for_exact_half": n_all / 2 - n_nontrain,
                "train_fraction_for_exact_half": (n_all / 2 - n_nontrain) / n_train,
                "note": "use --target-total-fraction 0.5 to hit exactly half",
            },
        },
        "method": {
            "unit": "patient (all studies of a selected patient are kept; no patient is split)",
            "initial_sample": "equal-probability systematic sample over patients sorted by (studies per patient, "
                              "rarest positive label, view pattern, seeded random key)",
            "initial_sample_counts": initial,
            "exact_total": "add/remove single patients choosing the one that minimises the balance objective",
            "refinement": "same-studies-per-patient swaps accepted when they lower sum of squared standardised "
                          "prevalence deviations (SE = sqrt(p(1-p)/n * (1-f)))",
            "balanced_features": names,
            **refinement,
        },
        "subset": {
            "patients": int(selected.sum()),
            "studies": int(m[selected].sum()),
            "images": int(len(sub_df)),
            "patient_fraction": float(selected.mean()),
            "study_fraction": float(m[selected].sum() / m.sum()),
        },
        "views": {
            "full": {k: int(v) for k, v in views_full.items()},
            "subset": {k: int(v) for k, v in views_sub.items()},
            "pa_ap_ratio_full": views_full.get("PA", 0) / (views_full.get("AP", 0) + views_full.get("AP AXIAL", 0)),
            "pa_ap_ratio_subset": views_sub.get("PA", 0) / (views_sub.get("AP", 0) + views_sub.get("AP AXIAL", 0)),
        },
        "studies_per_patient": {
            "full": spp(np.ones(len(m), bool)),
            "subset": spp(selected),
            "per_size_selection_ratio_min": float(ratio[hist_full >= 50].min()),
            "per_size_selection_ratio_max": float(ratio[hist_full >= 50].max()),
            "note": "ratio = selected patients / all patients with that many studies (sizes with >=50 patients)",
        },
        "label_prevalence_u_zero": [
            {"label": r.label, "full_positives": r.full_count, "full_prevalence": round(r.full_prevalence, 6),
             "subset_positives": r.subset_count, "subset_prevalence": round(r.subset_prevalence, 6),
             "abs_deviation": round(r.abs_deviation, 6), "rel_deviation": round(r.rel_deviation, 6),
             "subset_share_of_full_positives": round(r.subset_share_of_full_count, 6)}
            for r in pos.itertuples()
        ],
        "max_abs_prevalence_deviation_u_zero": float(pos["abs_deviation"].abs().max()),
        "max_rel_prevalence_deviation_u_zero": float(pos["rel_deviation"].abs().max()),
        "max_abs_deviation_all_balanced_features": float(table["abs_deviation"].abs().max()),
        "max_rel_deviation_all_balanced_features": float(table["rel_deviation"].abs().max()),
        "rare_label_check": {
            r.label: {"full_positives": r.full_count, "subset_positives": r.subset_count,
                      "subset_share_of_full_positives": round(r.subset_share_of_full_count, 4),
                      "expected_share": round(fraction, 4)}
            for r in pos.itertuples() if r.label in rare
        },
        "labels_with_fewer_than_1000_subset_positives": [r.label for r in pos.itertuples() if r.subset_count < 1000],
        "download_order": {
            "file": "train_subset_paths.txt (and train_subset_manifest.csv download_rank)",
            "rule": "strata = (studies-per-patient bin, rarest positive label, view pattern); patients shuffled "
                    "inside strata, interleaved by cumulative-study key, then greedy look-ahead window "
                    f"({args.order_window}) to keep every prefix balanced; studies of one patient are contiguous",
            "prefix_checks": prefix_checks(sub_order, pat, F, names, kinds, PREFIX_CHECKPOINTS),
            "remainder_file": "train_remainder_paths.txt (ordered the same way; downloading it after the subset "
                              "yields the full train split)",
            "remainder_patients": int(len(rem_idx)),
            "remainder_studies": int(len(rem_df)),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")

    lines = [f"{sha256_file(p)}  {p.name}" for p in
             (paths_txt, manifest_csv, remainder_txt, prevalence_csv, summary_json)]
    lines.append(f"{summary['inputs']['plan_sha256']}  input:{summary['inputs']['plan']}")
    lines.append(f"{summary['inputs']['chexpert_sha256']}  input:{summary['inputs']['chexpert']}")
    checksums.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({k: summary[k] for k in ("target_arithmetic", "subset", "views",
                                                "max_abs_prevalence_deviation_u_zero",
                                                "max_rel_prevalence_deviation_u_zero",
                                                "labels_with_fewer_than_1000_subset_positives")},
                     indent=2, default=float))
    print(json.dumps(summary["method"] | {"balanced_features": len(names)}, indent=2, default=float))
    print(json.dumps(summary["download_order"]["prefix_checks"], indent=2, default=float))


if __name__ == "__main__":
    main()
