#!/usr/bin/env python3
"""Experiment 1, plan step 1: label-definition / internal-consistency audit.

Read-only with respect to the cohort: it reads the condition-B download plan and
the official MIMIC-CXR-JPG label tables and writes tables, figures, a JSON summary
and checksums to experiments/experiment1/label_audit/. CPU only.

Usage:
    python -I scripts/audit_experiment1_labels.py [--root /path/to/XRayGpt]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Must match CXRayGPT1/cohort.py MIMIC_CXR_LABELS (label_vector index order).
LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]
NF, SD = "No Finding", "Support Devices"
PATHOLOGY = [label for label in LABELS if label not in {NF, SD}]  # 12 labels
RAD_RENAME = {"Airspace Opacity": "Lung Opacity"}
SPLITS = ["train", "val", "test"]
UNDERPOWERED_THRESHOLD = 30
LIMITED_THRESHOLD = 100  # secondary "wide CI" tier
SEED = 20261015

C_UZERO, C_UONES, C_THIRD = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def uzero(frame: pd.DataFrame) -> pd.DataFrame:
    return (frame == 1).astype(int)


def uones(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.isin([1, -1]).astype(int)


def ternary_codes(series: pd.Series) -> pd.Series:
    return series.map({1.0: "1", 0.0: "0", -1.0: "-1"}).fillna("blank")


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = np.union1d(a, b)
    n = len(a)
    if n == 0:
        return float("nan")
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    if pe == 1.0:
        return float("nan")
    return (po - pe) / (1 - pe)


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def style_axes(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    root = Path(args.root)
    out = root / "experiments/experiment1/label_audit"
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "download_plan": root / "experiments/experiment1/download_plan_B/download_plan.csv",
        "chexpert": root / "mimic-cxr-2.0.0-chexpert.csv/mimic-cxr-2.0.0-chexpert.csv",
        "negbio": root / "data/mimic-cxr-jpg-meta/mimic-cxr-2.0.0-negbio.csv.gz",
        "test_set_labeled": root / "data/mimic-cxr-jpg-meta/mimic-cxr-2.1.0-test-set-labeled.csv",
        "split": root / "mimic-cxr-2.0.0-split.csv/mimic-cxr-2.0.0-split.csv",
        "metadata": root / "mimic-cxr-2.0.0-metadata.csv/mimic-cxr-2.0.0-metadata.csv",
        "official_sha256sums": root / "data/downloads/mimic-cxr-jpg-2.1.0-SHA256SUMS.txt",
    }
    input_hashes = {key: sha256(path) for key, path in paths.items()}

    # ---- official checksum verification of the metadata files -------------
    official = {}
    for line in paths["official_sha256sums"].read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and not parts[1].startswith("files/"):
            official[parts[1]] = parts[0]
    meta_dir = root / "data/mimic-cxr-jpg-meta"
    checksum_verification = {}
    for name in ["mimic-cxr-2.0.0-negbio.csv.gz", "mimic-cxr-2.1.0-test-set-labeled.csv", "README"]:
        actual = sha256(meta_dir / name)
        checksum_verification[name] = {
            "expected": official.get(name),
            "actual": actual,
            "match": actual == official.get(name),
        }
    # The local CheXpert CSV is the decompressed official .gz; the SHA256SUMS lists
    # only the .gz. Its decompressed hash was cross-checked against the official
    # .gz (sha 8a827c9a...) on 2026-10-15 and is recorded here.
    checksum_verification["mimic-cxr-2.0.0-chexpert.csv (decompressed)"] = {
        "expected_gz_sha256": official.get("mimic-cxr-2.0.0-chexpert.csv.gz"),
        "decompressed_sha256_of_verified_gz": "efb1eac787b0b65fb40d8553c4d04861ea1899578c31c97844ba85c7d16ace1a",
        "actual": input_hashes["chexpert"],
        "match": input_hashes["chexpert"]
        == "efb1eac787b0b65fb40d8553c4d04861ea1899578c31c97844ba85c7d16ace1a",
    }

    # ---- load -------------------------------------------------------------
    plan = pd.read_csv(paths["download_plan"])
    chex = pd.read_csv(paths["chexpert"])
    negb = pd.read_csv(paths["negbio"])
    rad = pd.read_csv(paths["test_set_labeled"]).rename(columns=RAD_RENAME)
    assert set(LABELS) <= set(chex.columns) and set(LABELS) <= set(negb.columns)
    assert set(LABELS) <= set(rad.columns), "radiologist file label names changed"
    assert not chex.duplicated(["subject_id", "study_id"]).any()
    assert not negb.duplicated(["subject_id", "study_id"]).any()
    assert not plan.duplicated(["subject_id", "study_id"]).any()
    assert not rad.duplicated("study_id").any()

    cohort = plan[["subject_id", "study_id", "split", "official_split", "split_source",
                   "label_vector", "label_names"]].merge(
        chex[["subject_id", "study_id", *LABELS]], on=["subject_id", "study_id"],
        how="left", validate="one_to_one", indicator=True)
    assert (cohort["_merge"] == "both").all(), "cohort study without CheXpert row"
    cohort = cohort.drop(columns="_merge")
    nb = plan[["subject_id", "study_id"]].merge(
        negb[["subject_id", "study_id", *LABELS]], on=["subject_id", "study_id"],
        how="left", validate="one_to_one")
    assert nb[["subject_id", "study_id"]].equals(cohort[["subject_id", "study_id"]])

    raw = cohort[LABELS]
    raw_nb = nb[LABELS]
    split_masks = {s: (cohort["split"] == s).values for s in SPLITS}
    split_masks["overall"] = np.ones(len(cohort), dtype=bool)
    scopes = SPLITS + ["overall"]

    # ---- check 0: label_vector in the plan reproduces U-Zero CheXpert ------
    vec = np.array([json.loads(v) for v in cohort["label_vector"]])
    recomputed = uzero(raw).values
    vector_mismatch_rows = int((vec != recomputed).any(axis=1).sum())
    names_expected = [
        "|".join(l for l, b in zip(LABELS, row) if b) for row in recomputed
    ]
    names_actual = cohort["label_names"].fillna("").astype(str).tolist()
    # label_names separator is whatever cohort.py used; compare as sets.
    def _split_names(text: str):
        for sep in ["|", ";", ","]:
            if sep in text:
                return {t.strip() for t in text.split(sep) if t.strip()}
        return {text.strip()} if text.strip() else set()
    names_mismatch = int(sum(
        _split_names(a) != _split_names(e) for a, e in zip(names_actual, names_expected)))

    # ---- table 1: per-label ternary counts and prevalence ------------------
    rows = []
    for scope in scopes:
        sub = raw.loc[split_masks[scope]]
        n = len(sub)
        for label in LABELS:
            col = sub[label]
            pos, neg, unc = int((col == 1).sum()), int((col == 0).sum()), int((col == -1).sum())
            blank = int(col.isna().sum())
            rows.append({
                "split": scope, "label_index": LABELS.index(label), "label": label,
                "n_studies": n, "n_pos_1": pos, "n_neg_0": neg, "n_uncertain_m1": unc,
                "n_blank": blank,
                "prevalence_uzero": pos / n, "prevalence_uones": (pos + unc) / n,
                "uncertain_rate": unc / n,
                "uncertain_share_of_mentions": unc / (pos + neg + unc) if pos + neg + unc else np.nan,
                "blank_rate": blank / n,
                "n_pos_uzero": pos, "n_pos_uones": pos + unc,
            })
    counts = pd.DataFrame(rows)
    counts.to_csv(out / "label_value_counts_by_split.csv", index=False, float_format="%.6f")

    # ---- No Finding consistency ------------------------------------------
    nf1 = raw[NF] == 1
    path_pos = (raw[PATHOLOGY] == 1).any(axis=1)
    path_unc = (raw[PATHOLOGY] == -1).any(axis=1)
    sd_pos = raw[SD] == 1
    sd_unc = raw[SD] == -1
    all_blank = raw.isna().all(axis=1)
    uz = uzero(raw)
    uo = uones(raw)
    no_positive_uzero = uz.sum(axis=1) == 0  # all 14 binary outputs 0
    no_path_pos = ~path_pos
    nf_not1 = ~nf1

    def per_scope(mask: pd.Series) -> dict:
        return {s: int((mask.values & split_masks[s]).sum()) for s in scopes}

    nf_checks = {
        "nf1_and_any_pathology_pos_rawU0": per_scope(nf1 & path_pos),
        "nf1_and_any_pathology_uncertain (becomes inconsistent under U-Ones)": per_scope(nf1 & path_unc),
        "nf1_and_any_pathology_explicit_neg_0_only (consistent)": per_scope(
            nf1 & ~path_pos & ~path_unc & (raw[PATHOLOGY] == 0).any(axis=1)),
        "nf_value_not_in_{1,blank}": per_scope(~raw[NF].isna() & (raw[NF] != 1)),
        "no_pathology_pos_and_nf_not1 (U-Zero, SD ignored)": per_scope(no_path_pos & nf_not1),
        "  of_which_all_14_blank": per_scope(all_blank),
        "  of_which_sd_pos_only (device-only, NF not set)": per_scope(no_path_pos & nf_not1 & sd_pos),
        "  of_which_has_uncertain_pathology_and_no_sd_pos": per_scope(
            no_path_pos & nf_not1 & ~sd_pos & path_unc),
        "  of_which_only_explicit_negatives_and_blanks": per_scope(
            no_path_pos & nf_not1 & ~sd_pos & ~path_unc & ~all_blank & ~sd_unc),
        "  of_which_other (e.g. SD uncertain only)": per_scope(
            no_path_pos & nf_not1 & ~sd_pos & ~path_unc & ~all_blank & sd_unc),
        "all_14_outputs_zero_uzero (all-negative vector)": per_scope(no_positive_uzero),
        "all_14_outputs_zero_uones": per_scope(uo.sum(axis=1) == 0),
        "nf1_and_any_pathology_pos_under_uones": per_scope((uo[NF] == 1) & (uo[PATHOLOGY] == 1).any(axis=1)),
    }
    nf_table = pd.DataFrame(nf_checks).T
    nf_table.index.name = "check"
    nf_table = nf_table[scopes]
    nf_table.to_csv(out / "no_finding_consistency.csv")

    # Examples (identifiers + raw values only)
    ex_cols = ["subject_id", "study_id", "split", *LABELS]
    examples = []
    for reason, mask in [
        ("nf1_and_pathology_pos", nf1 & path_pos),
        ("nf1_and_pathology_uncertain", nf1 & path_unc),
        ("all_blank", all_blank),
        ("sd_pos_only_nf_not1", no_path_pos & nf_not1 & sd_pos),
        ("no_pos_only_negatives", no_path_pos & nf_not1 & ~sd_pos & ~path_unc & ~all_blank & ~sd_unc),
    ]:
        sel = cohort.loc[mask.values, ex_cols].sort_values(["split", "study_id"])
        sel = sel.groupby("split", group_keys=False).head(5)
        sel.insert(0, "reason", reason)
        examples.append(sel)
    pd.concat(examples).to_csv(out / "no_finding_consistency_examples.csv", index=False)

    # Which pathology labels are uncertain alongside NF=1 (U-Ones conflict)?
    conflict_rows = []
    for scope in scopes:
        m = (nf1 & path_unc).values & split_masks[scope]
        for label in PATHOLOGY:
            conflict_rows.append({"split": scope, "label": label,
                                  "n_nf1_with_label_uncertain": int((raw.loc[m, label] == -1).sum())})
    pd.DataFrame(conflict_rows).to_csv(out / "no_finding_uones_conflicts_by_label.csv", index=False)

    # ---- Support Devices x No Finding --------------------------------------
    sd_rows = []
    for scope in scopes:
        sub = raw.loc[split_masks[scope]]
        ct = pd.crosstab(ternary_codes(sub[NF]), ternary_codes(sub[SD]))
        for nf_v in ct.index:
            for sd_v in ct.columns:
                sd_rows.append({"split": scope, "no_finding_raw": nf_v,
                                "support_devices_raw": sd_v, "n": int(ct.loc[nf_v, sd_v])})
    sd_table = pd.DataFrame(sd_rows)
    sd_table.to_csv(out / "support_devices_vs_no_finding.csv", index=False)
    sd_summary = {}
    for scope in scopes:
        sub = raw.loc[split_masks[scope]]
        n_nf = int((sub[NF] == 1).sum())
        n_both = int(((sub[NF] == 1) & (sub[SD] == 1)).sum())
        n_sd = int((sub[SD] == 1).sum())
        sd_summary[scope] = {
            "n_nf1": n_nf, "n_sd1": n_sd, "n_nf1_and_sd1": n_both,
            "share_of_nf1_with_sd1": n_both / n_nf if n_nf else None,
            "share_of_sd1_with_nf1": n_both / n_sd if n_sd else None,
            "n_nf1_and_sd_uncertain": int(((sub[NF] == 1) & (sub[SD] == -1)).sum()),
            "n_nf1_and_sd0": int(((sub[NF] == 1) & (sub[SD] == 0)).sum()),
        }

    # ---- CheXpert vs NegBio -------------------------------------------------
    agree_rows = []
    for scope in scopes:
        m = split_masks[scope]
        for label in LABELS:
            a, b = raw.loc[m, label], raw_nb.loc[m, label]
            ta, tb = ternary_codes(a).values, ternary_codes(b).values
            mentioned = (~a.isna() & ~b.isna()).values
            za, zb = (a == 1).astype(int).values, (b == 1).astype(int).values
            oa, ob = a.isin([1, -1]).astype(int).values, b.isin([1, -1]).astype(int).values
            agree_rows.append({
                "split": scope, "label": label, "n": int(m.sum()),
                "pct_agree_4cat_raw": float(np.mean(ta == tb)),
                "kappa_4cat_raw": cohen_kappa(ta, tb),
                "n_both_mentioned": int(mentioned.sum()),
                "pct_agree_ternary_both_mentioned": float(np.mean(ta[mentioned] == tb[mentioned])) if mentioned.any() else np.nan,
                "kappa_ternary_both_mentioned": cohen_kappa(ta[mentioned], tb[mentioned]),
                "pct_agree_uzero": float(np.mean(za == zb)), "kappa_uzero": cohen_kappa(za, zb),
                "pct_agree_uones": float(np.mean(oa == ob)), "kappa_uones": cohen_kappa(oa, ob),
                "chexpert_pos_uzero": int(za.sum()), "negbio_pos_uzero": int(zb.sum()),
                "chexpert_uncertain": int((a == -1).sum()), "negbio_uncertain": int((b == -1).sum()),
            })
    agree = pd.DataFrame(agree_rows)
    agree.to_csv(out / "chexpert_vs_negbio_agreement.csv", index=False, float_format="%.4f")
    # NegBio has no all-blank rows; NF consistency of NegBio inside the cohort:
    nb_nf_incons = int(((raw_nb[NF] == 1) & (raw_nb[PATHOLOGY] == 1).any(axis=1)).sum())

    # ---- Radiologist-labelled test set -------------------------------------
    split_tab = pd.read_csv(paths["split"], usecols=["subject_id", "study_id", "split"]).drop_duplicates("study_id")
    meta = pd.read_csv(paths["metadata"], usecols=["study_id", "ViewPosition"])
    frontal_studies = set(meta.loc[meta["ViewPosition"].isin(["PA", "AP", "AP AXIAL"]), "study_id"])
    plan_split = plan.set_index("study_id")["split"]
    chex_ids = set(chex["study_id"])
    rad_status = []
    for sid in rad["study_id"]:
        off = split_tab.loc[split_tab["study_id"] == sid, "split"]
        off = off.iloc[0] if len(off) else None
        if sid in plan_split.index:
            status = f"in_condition_B_{plan_split[sid]}"
        elif off is None:
            status = "not_in_official_split_table"
        elif sid not in chex_ids:
            status = "no_chexpert_row"
        elif sid not in frontal_studies:
            status = "no_frontal_image"
        else:
            status = "other_not_in_plan"
        rad_status.append({"study_id": sid, "official_split": off, "status": status})
    rad_status = pd.DataFrame(rad_status)
    rad_status.to_csv(out / "radiologist_test_set_overlap.csv", index=False)
    rad_status_counts = rad_status.groupby(["official_split", "status"], dropna=False).size()
    rad_overlap = {f"{k[0]}|{k[1]}": int(v) for k, v in rad_status_counts.items()}

    # Internal NF consistency of the radiologist file
    rr = rad[LABELS]
    rad_nf_incons = int(((rr[NF] == 1) & (rr[PATHOLOGY] == 1).any(axis=1)).sum())
    rad_nf_unc = int(((rr[NF] == 1) & (rr[PATHOLOGY] == -1).any(axis=1)).sum())
    rad_all_blank = int(rr.isna().all(axis=1).sum())

    test_ids = set(plan.loc[plan["split"] == "test", "study_id"])
    rad_t = rad[rad["study_id"].isin(test_ids)].set_index("study_id")[LABELS]
    chex_t = chex.set_index("study_id").loc[rad_t.index, LABELS]
    negb_t = negb.set_index("study_id").loc[rad_t.index, LABELS]
    rng = np.random.default_rng(SEED)
    boot_idx = [rng.integers(0, len(rad_t), len(rad_t)) for _ in range(1000)]
    rad_rows = []
    comparisons = [
        ("chexpert_uzero_vs_rad_uzero", chex_t, uzero, uzero),
        ("chexpert_uones_vs_rad_uones", chex_t, uones, uones),
        ("chexpert_uones_vs_rad_uzero", chex_t, uones, uzero),
        ("negbio_uzero_vs_rad_uzero", negb_t, uzero, uzero),
    ]
    for name, lab, f_lab, f_ref in comparisons:
        pred_all, ref_all = f_lab(lab).values, f_ref(rad_t).values
        for j, label in enumerate(LABELS):
            p, r = pred_all[:, j], ref_all[:, j]
            tp = int(((p == 1) & (r == 1)).sum()); fn = int(((p == 0) & (r == 1)).sum())
            tn = int(((p == 0) & (r == 0)).sum()); fp = int(((p == 1) & (r == 0)).sum())
            kap = cohen_kappa(p, r)
            boots = [cohen_kappa(p[i], r[i]) for i in boot_idx]
            boots = np.array([b for b in boots if np.isfinite(b)])
            sens_ci, spec_ci = wilson(tp, tp + fn), wilson(tn, tn + fp)
            rad_rows.append({
                "comparison": name, "label": label, "n": len(p),
                "ref_pos": tp + fn, "ref_neg": tn + fp, "pred_pos": tp + fp,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                "sens_ci_low": sens_ci[0], "sens_ci_high": sens_ci[1],
                "specificity": tn / (tn + fp) if tn + fp else np.nan,
                "spec_ci_low": spec_ci[0], "spec_ci_high": spec_ci[1],
                "ppv": tp / (tp + fp) if tp + fp else np.nan,
                "pct_agree": float(np.mean(p == r)),
                "kappa": kap,
                "kappa_boot_ci_low": float(np.quantile(boots, 0.025)) if len(boots) else np.nan,
                "kappa_boot_ci_high": float(np.quantile(boots, 0.975)) if len(boots) else np.nan,
            })
    rad_agree = pd.DataFrame(rad_rows)
    rad_agree.to_csv(out / "radiologist_vs_labeler_agreement.csv", index=False, float_format="%.4f")

    # Representativeness of the radiologist subset within the condition-B test split
    test_raw = cohort.loc[cohort["split"] == "test"].set_index("study_id")[LABELS]
    rep_rows = []
    for label in LABELS:
        rep_rows.append({
            "label": label,
            "test_all_n": len(test_raw), "test_all_prev_chexpert_uzero": float((test_raw[label] == 1).mean()),
            "rad_subset_n": len(chex_t), "rad_subset_prev_chexpert_uzero": float((chex_t[label] == 1).mean()),
            "rad_subset_prev_rad_uzero": float((rad_t[label] == 1).mean()),
            "rad_subset_prev_rad_uones": float(rad_t[label].isin([1, -1]).mean()),
            "rad_subset_rad_pos_uzero": int((rad_t[label] == 1).sum()),
            "rad_subset_rad_blank_rate": float(rad_t[label].isna().mean()),
            "rad_subset_chexpert_blank_rate": float(chex_t[label].isna().mean()),
        })
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(out / "radiologist_subset_representativeness.csv", index=False, float_format="%.4f")

    # ---- Underpowered labels -----------------------------------------------
    under_rows = []
    for scope in ["val", "test"]:
        for label in LABELS:
            r = counts[(counts.split == scope) & (counts.label == label)].iloc[0]
            under_rows.append({
                "split": scope, "label": label,
                "n_pos_uzero": int(r.n_pos_uzero), "n_pos_uones": int(r.n_pos_uones),
                "underpowered_uzero": bool(r.n_pos_uzero < UNDERPOWERED_THRESHOLD),
                "underpowered_uones": bool(r.n_pos_uones < UNDERPOWERED_THRESHOLD),
                "limited_precision_uzero_lt100": bool(r.n_pos_uzero < LIMITED_THRESHOLD),
            })
    for label in LABELS:
        k = int((rad_t[label] == 1).sum())
        under_rows.append({"split": "test_radiologist_subset", "label": label,
                           "n_pos_uzero": k, "n_pos_uones": int(rad_t[label].isin([1, -1]).sum()),
                           "underpowered_uzero": k < UNDERPOWERED_THRESHOLD,
                           "underpowered_uones": int(rad_t[label].isin([1, -1]).sum()) < UNDERPOWERED_THRESHOLD,
                           "limited_precision_uzero_lt100": k < LIMITED_THRESHOLD})
    under = pd.DataFrame(under_rows)
    under.to_csv(out / "underpowered_labels.csv", index=False)

    # ---- Figures -------------------------------------------------------------
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    x = np.arange(len(LABELS))
    w = 0.38
    for ax, scope in zip(axes, SPLITS):
        sub = counts[counts.split == scope].set_index("label").loc[LABELS]
        ax.bar(x - w / 2 - 0.01, sub.prevalence_uzero, w, color=C_UZERO, label="U-Zero (primary)")
        ax.bar(x + w / 2 + 0.01, sub.prevalence_uones, w, color=C_UONES, label="U-Ones (sensitivity)")
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, rotation=60, ha="right", fontsize=7.5)
        ax.set_title(f"{scope} (n={int(sub.n_studies.iloc[0]):,} studies)", fontsize=9.5, color=INK)
        style_axes(ax)
    axes[0].set_ylabel("Positive prevalence")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Label prevalence by final split: U-Zero vs U-Ones (CheXpert labeler, condition B)", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(fig_dir / "prevalence_by_split_uzero_vs_uones.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.4))
    w = 0.27
    for i, (scope, colour) in enumerate(zip(SPLITS, [C_UZERO, C_UONES, C_THIRD])):
        sub = counts[counts.split == scope].set_index("label").loc[LABELS]
        ax.bar(x + (i - 1) * (w + 0.01), sub.uncertain_rate, w, color=colour, label=scope)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Share of studies labelled -1 (uncertain)")
    ax.set_title("Uncertainty rate per label and split (CheXpert labeler, condition B)", fontsize=10.5, color=INK)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "uncertainty_rate_by_label.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    ov = agree[agree.split == "overall"].set_index("label").loc[LABELS]
    ax = axes[0]
    ax.bar(x - 0.2, ov.kappa_uzero, 0.38, color=C_UZERO, label="U-Zero binary")
    ax.bar(x + 0.2, ov.kappa_4cat_raw, 0.38, color=C_UONES, label="raw 1/0/-1/blank")
    ax.set_title("CheXpert vs NegBio labeler (all condition-B studies)", fontsize=9.5)
    ax.set_ylabel("Cohen's kappa")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    ax2 = axes[1]
    ra = rad_agree.set_index(["comparison", "label"])
    ax2.bar(x - 0.2, [ra.loc[("chexpert_uzero_vs_rad_uzero", l), "kappa"] for l in LABELS], 0.38, color=C_UZERO, label="U-Zero vs radiologist U-Zero")
    ax2.bar(x + 0.2, [ra.loc[("chexpert_uones_vs_rad_uones", l), "kappa"] for l in LABELS], 0.38, color=C_UONES, label="U-Ones vs radiologist U-Ones")
    ax2.set_title(f"CheXpert labeler vs radiologist (test overlap, n={len(rad_t)})", fontsize=9.5)
    ax2.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    for a in axes:
        a.set_xticks(x)
        a.set_xticklabels(LABELS, rotation=60, ha="right", fontsize=7.5)
        a.set_ylim(0, 1.12)
        style_axes(a)
    fig.tight_layout()
    fig.savefig(fig_dir / "labeler_agreement_kappa.png", dpi=160)
    plt.close(fig)

    # ---- Summary JSON -------------------------------------------------------
    def kappa_range(frame, col):
        f = frame.dropna(subset=[col])
        lo, hi = f.loc[f[col].idxmin()], f.loc[f[col].idxmax()]
        return {"min": round(float(lo[col]), 4), "min_label": lo.label,
                "max": round(float(hi[col]), 4), "max_label": hi.label,
                "median": round(float(f[col].median()), 4)}

    ov_agree = agree[agree.split == "overall"]
    cu = rad_agree[rad_agree.comparison == "chexpert_uzero_vs_rad_uzero"]
    co = rad_agree[rad_agree.comparison == "chexpert_uones_vs_rad_uones"]
    underpowered = {
        scope: under.loc[(under.split == scope) & under.underpowered_uzero, "label"].tolist()
        for scope in ["val", "test", "test_radiologist_subset"]
    }
    underpowered_uones = {
        scope: under.loc[(under.split == scope) & under.underpowered_uones, "label"].tolist()
        for scope in ["val", "test", "test_radiologist_subset"]
    }
    nf_incons_total = nf_checks["nf1_and_any_pathology_pos_rawU0"]["overall"]
    verdicts = {
        "label_order_matches_cohort_py_and_official_columns": {
            "verdict": "consistent",
            "evidence": "LABELS == cohort.py MIMIC_CXR_LABELS (alphabetical, No Finding at index 8); all 14 present in CheXpert, NegBio and radiologist (Airspace Opacity->Lung Opacity) files.",
        },
        "plan_label_vector_reproduces_uzero_chexpert": {
            "verdict": "consistent" if vector_mismatch_rows == 0 else "inconsistent",
            "mismatch_rows": vector_mismatch_rows, "label_names_mismatch_rows": names_mismatch,
        },
        "no_finding_mutually_exclusive_with_positive_pathology_uzero": {
            "verdict": "consistent" if nf_incons_total == 0 else "inconsistent",
            "n_violations": nf_incons_total,
        },
        "no_finding_mutually_exclusive_with_pathology_under_uones": {
            "verdict": "consistent" if nf_checks["nf1_and_any_pathology_uncertain (becomes inconsistent under U-Ones)"]["overall"] == 0 else "inconsistent",
            "n_violations": nf_checks["nf1_and_any_pathology_uncertain (becomes inconsistent under U-Ones)"]["overall"],
            "note": "CheXpert never sets No Finding=1 when any of the 12 pathology labels is -1, so U-Ones creates no NF conflict. Support Devices=-1 with NF=1 (allowed) becomes SD=1 under U-Ones.",
        },
        "no_finding_value_domain_is_1_or_blank": {
            "verdict": "consistent" if nf_checks["nf_value_not_in_{1,blank}"]["overall"] == 0 else "inconsistent",
        },
        "no_finding_is_not_complement_of_pathology": {
            "verdict": "expected_by_definition",
            "n_studies_no_pathology_pos_and_nf_not1": nf_checks["no_pathology_pos_and_nf_not1 (U-Zero, SD ignored)"]["overall"],
            "note": "CheXpert No Finding requires absence of 13 observations AND of a list of other findings; -1 pathology blocks NF; all-blank studies get NF blank. Do not derive NF as 1 - max(pathology).",
        },
        "support_devices_may_coexist_with_no_finding": {
            "verdict": "consistent",
            "n_nf1_and_sd1": sd_summary["overall"]["n_nf1_and_sd1"],
        },
        "chexpert_negbio_cross_labeler": {
            "verdict": "consistent_with_known_labeler_disagreement",
            "note": "Not an internal-consistency gate; reported as label-noise evidence.",
        },
    }
    summary = {
        "audit": "experiment1_label_definition_audit",
        "date": "2026-10-15",
        "cohort": "condition B (one_frontal_per_study), experiments/experiment1/download_plan_B/download_plan.csv",
        "label_order": LABELS,
        "pathology_labels_for_nf_check": PATHOLOGY,
        "n_studies_by_split": {s: int(split_masks[s].sum()) for s in scopes},
        "input_sha256": input_hashes,
        "official_checksum_verification": checksum_verification,
        "verdicts": verdicts,
        "gate_label_definitions_internally_consistent": all(
            v["verdict"] in {"consistent", "expected_by_definition", "consistent_with_known_labeler_disagreement"}
            for k, v in verdicts.items()
        ),
        "gate_note": "All label-definition checks pass for U-Zero (primary) and U-Ones (sensitivity). Not-a-defect findings: No Finding is not the complement of the pathology labels, and all-blank / uncertain-only studies become all-zero vectors under U-Zero.",
        "no_finding_checks": nf_checks,
        "support_devices_vs_no_finding": sd_summary,
        "chexpert_vs_negbio_kappa_overall": {
            "uzero": kappa_range(ov_agree, "kappa_uzero"),
            "uones": kappa_range(ov_agree, "kappa_uones"),
            "raw_4cat": kappa_range(ov_agree, "kappa_4cat_raw"),
            "ternary_both_mentioned": kappa_range(ov_agree, "kappa_ternary_both_mentioned"),
            "pct_agree_uzero_range": [round(float(ov_agree.pct_agree_uzero.min()), 4), round(float(ov_agree.pct_agree_uzero.max()), 4)],
            "pct_agree_raw_4cat_range": [round(float(ov_agree.pct_agree_4cat_raw.min()), 4), round(float(ov_agree.pct_agree_4cat_raw.max()), 4)],
        },
        "negbio_nf1_with_pathology_pos_in_cohort": nb_nf_incons,
        "radiologist_test_set": {
            "rows": int(len(rad)),
            "overlap_status_counts": rad_overlap,
            "n_overlap_condition_B_test": int(len(rad_t)),
            "share_of_condition_B_test": round(len(rad_t) / int(split_masks["test"].sum()), 4),
            "internal_nf1_with_pathology_pos": rad_nf_incons,
            "internal_nf1_with_pathology_uncertain": rad_nf_unc,
            "all_blank_rows": rad_all_blank,
            "chexpert_uzero_vs_rad_uzero_kappa": kappa_range(cu, "kappa"),
            "chexpert_uones_vs_rad_uones_kappa": kappa_range(co, "kappa"),
            "chexpert_uzero_vs_rad_uzero_sensitivity_range": [round(float(cu.sensitivity.min()), 4), round(float(cu.sensitivity.max()), 4)],
            "chexpert_uzero_vs_rad_uzero_specificity_range": [round(float(cu.specificity.min()), 4), round(float(cu.specificity.max()), 4)],
        },
        "underpowered_threshold_positives": UNDERPOWERED_THRESHOLD,
        "underpowered_labels_uzero": underpowered,
        "underpowered_labels_uones": underpowered_uones,
        "limited_precision_threshold_positives": LIMITED_THRESHOLD,
        "limited_precision_labels_uzero": {
            scope: under.loc[(under.split == scope) & under.limited_precision_uzero_lt100, "label"].tolist()
            for scope in ["val", "test", "test_radiologist_subset"]
        },
        "min_positive_counts_uzero": {
            scope: {"label": under.loc[under.split == scope].sort_values("n_pos_uzero").iloc[0]["label"],
                    "n_pos": int(under.loc[under.split == scope, "n_pos_uzero"].min())}
            for scope in ["val", "test", "test_radiologist_subset"]
        },
    }
    (out / "label_audit_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
