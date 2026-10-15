#!/usr/bin/env python3
"""Power / precision analysis for Experiment 1 (condition B, one frontal per study, U-Zero).

Computes, for the natural-prevalence val and test splits:
  * per-label positives / negatives;
  * Hanley-McNeil (1982) 95% CI half-width of AUROC at AUROC 0.80 and 0.90 (i.i.d. studies);
  * patient-clustering design effect from the one-way ANOVA intra-patient correlation (ICC)
    of each label, deff = 1 + (m* - 1) * ICC with m* = sum(m_i^2) / sum(m_i), effective
    sample size N / deff, and the clustered AUROC half-width (Hanley-McNeil with effective
    n1, n0);
  * a cluster-bootstrap simulation that measures the AUROC variance inflation directly
    (synthetic binormal scores with a patient random effect; labels and patient structure
    are the real ones);
  * Wilson 95% CI half-width of sensitivity (and specificity) at an operating point of 0.80;
  * Monte-Carlo SD of AUPRC (average precision) under a binormal score model;
  * paired minimum detectable AUROC difference (assumed inter-model correlation);
and, for train, positives in the full split vs the prevalence-preserving subset.

Writes experiments/experiment1/power_analysis.json, power_analysis_tables.md (tables used in
POWER_ANALYSIS.md) and two PNG figures in experiments/experiment1/figures/.
CPU only; deterministic (seed 20261015).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/experiment1"
PLAN = EXP / "download_plan_B/download_plan.csv"
SUBSET = EXP / "download_plan_B/train_subset_manifest.csv"
OUT_JSON = EXP / "power_analysis.json"
OUT_TABLES = EXP / "power_analysis_tables.md"
FIG_DIR = EXP / "figures"
SEED = 20261015
Z = stats.norm.ppf(0.975)
LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum",
    "Fracture", "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion",
    "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices",
]
AUCS = (0.80, 0.90)
SIM_AUC = 0.85
SIM_TAU2 = (0.0, 0.3, 0.6)   # share of score-noise variance that is patient-level
N_BOOT = 400
N_MC_AP = 400
PAIRED_R = 0.7               # assumed correlation of two models' AUROC estimates
TRAIN_POS_FLAG = 1000


def hanley_mcneil_se(auc, n1, n0):
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0)
    return float(np.sqrt(var))


def wilson_half_width(p, n):
    if n <= 0:
        return float("nan")
    denom = 1 + Z ** 2 / n
    return float(Z * np.sqrt(p * (1 - p) / n + Z ** 2 / (4 * n ** 2)) / denom)


def icc_anova(y, groups):
    """One-way ANOVA ICC estimator for unequal cluster sizes (can be slightly negative)."""
    df = pd.DataFrame({"y": y.astype(float), "g": groups})
    g = df.groupby("g")["y"]
    m = g.size().to_numpy().astype(float)
    means = g.mean().to_numpy()
    k, n = len(m), m.sum()
    grand = df["y"].mean()
    ssb = (m * (means - grand) ** 2).sum()
    ssw = ((df["y"] - g.transform("mean")) ** 2).sum()
    if k < 2 or n - k < 1:
        return float("nan")
    msb, msw = ssb / (k - 1), ssw / (n - k)
    m0 = (n - (m ** 2).sum() / n) / (k - 1)
    denom = msb + (m0 - 1) * msw
    return float((msb - msw) / denom) if denom > 0 else float("nan")


def icc_pairwise(y, patient_idx):
    """Pooled within-patient pairwise correlation (pairs weighted equally).

    This is the ICC for which deff = 1 + (m* - 1) * ICC, m* = sum m_i^2 / sum m_i, equals
    exactly the ratio Var_cluster(prevalence) / Var_binomial(prevalence):
    sum_i (s_i - m_i p)^2 = N p (1-p) + p(1-p) ICC sum_i m_i (m_i - 1).
    """
    y = y.astype(float)
    m = np.bincount(patient_idx).astype(float)
    s = np.bincount(patient_idx, weights=y)
    p = y.mean()
    pairs = (m * (m - 1)).sum()
    if pairs == 0 or p in (0.0, 1.0):
        return float("nan")
    return float(((s * (s - 1)).sum() / pairs - p ** 2) / (p * (1 - p)))


def auroc(scores, y):
    r = stats.rankdata(scores)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def average_precision(scores, y):
    order = np.argsort(-scores, kind="stable")
    ys = y[order]
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    return float((precision * ys).sum() / ys.sum())


def binormal_scores(y, auc, rng, patient_idx=None, tau2=0.0):
    """Scores with unit noise variance; patient random effect takes share tau2 of it."""
    d = np.sqrt(2) * stats.norm.ppf(auc)
    noise = rng.standard_normal(len(y)) * np.sqrt(1 - tau2)
    if patient_idx is not None and tau2 > 0:
        noise = noise + rng.standard_normal(patient_idx.max() + 1)[patient_idx] * np.sqrt(tau2)
    return d * y + noise


def cluster_bootstrap_ratio(y, patient_idx, rng, tau2):
    """Var(AUROC) under patient-cluster bootstrap / under study bootstrap, one synthetic draw."""
    s = binormal_scores(y, SIM_AUC, rng, patient_idx, tau2)
    n = len(y)
    members = pd.Series(np.arange(n)).groupby(patient_idx).apply(np.array).to_list()
    k = len(members)
    study_vals, clus_vals = [], []
    for _ in range(N_BOOT):
        ix = rng.integers(0, n, n)
        if 0 < y[ix].sum() < n:
            study_vals.append(auroc(s[ix], y[ix]))
        pick = rng.integers(0, k, k)
        cx = np.concatenate([members[p] for p in pick])
        if 0 < y[cx].sum() < len(cx):
            clus_vals.append(auroc(s[cx], y[cx]))
    sd_study = float(np.std(study_vals, ddof=1))
    sd_clus = float(np.std(clus_vals, ddof=1))
    return {"tau2": tau2, "auc_point": float(auroc(s, y)), "sd_study_bootstrap": sd_study,
            "sd_patient_cluster_bootstrap": sd_clus, "variance_ratio": (sd_clus / sd_study) ** 2,
            "half_width_patient_cluster_bootstrap": Z * sd_clus}


def ap_mc(y, auc, rng):
    vals = [average_precision(binormal_scores(y, auc, rng), y) for _ in range(N_MC_AP)]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def split_analysis(df, labels, rng, name):
    subj = df["subject_id"].to_numpy()
    _, patient_idx = np.unique(subj, return_inverse=True)
    m = np.bincount(patient_idx).astype(float)
    m_star = float((m ** 2).sum() / m.sum())
    res = {"split": name, "studies": int(len(df)), "patients": int(len(m)),
           "mean_studies_per_patient": float(m.mean()), "size_weighted_cluster_size_m_star": m_star,
           "max_studies_per_patient": int(m.max()), "labels": {}}
    for j, lab in enumerate(LABELS):
        y = labels[:, j].astype(int)
        n1, n0 = int(y.sum()), int(len(y) - y.sum())
        pat_pos = int(np.bincount(patient_idx, weights=y).astype(bool).sum())
        icc = icc_pairwise(y, patient_idx)
        icc_anova_est = icc_anova(y, patient_idx)
        deff = 1 + (m_star - 1) * max(icc, 0.0)
        entry = {"positives": n1, "negatives": n0, "prevalence": n1 / len(y),
                 "patients_with_positive": pat_pos, "icc_label": icc,
                 "icc_label_anova_estimator_for_reference": icc_anova_est, "design_effect": deff,
                 "effective_n": len(y) / deff, "effective_positives": n1 / deff,
                 "effective_negatives": n0 / deff, "auroc": {}}
        for a in AUCS:
            se = hanley_mcneil_se(a, n1, n0)
            se_c = hanley_mcneil_se(a, max(n1 / deff, 1.0), max(n0 / deff, 1.0))
            mean_ap, sd_ap = ap_mc(y, a, rng)
            entry["auroc"][f"{a:.2f}"] = {
                "hm_se_iid": se, "hm_half_width_iid": Z * se,
                "hm_half_width_clustered": Z * se_c,
                "paired_mdd_iid_r0.7": (Z + stats.norm.ppf(0.8)) * np.sqrt(2 * se ** 2 * (1 - PAIRED_R)),
                "paired_mdd_clustered_r0.7": (Z + stats.norm.ppf(0.8)) * np.sqrt(2 * se_c ** 2 * (1 - PAIRED_R)),
                "auprc_expected_binormal": mean_ap, "auprc_sd_iid": sd_ap,
                "auprc_half_width_iid": Z * sd_ap,
                "auprc_half_width_clustered": Z * sd_ap * np.sqrt(deff),
            }
        entry["sensitivity_at_0.80"] = {"half_width_iid": wilson_half_width(0.8, n1),
                                        "half_width_clustered": wilson_half_width(0.8, n1 / deff)}
        entry["specificity_at_0.80"] = {"half_width_iid": wilson_half_width(0.8, n0),
                                        "half_width_clustered": wilson_half_width(0.8, n0 / deff)}
        entry["cluster_bootstrap_simulation"] = [cluster_bootstrap_ratio(y, patient_idx, rng, t)
                                                 for t in SIM_TAU2]
        res["labels"][lab] = entry
        print(f"{name:5s} {lab:28s} n1={n1:6d} icc={icc:.3f} deff={deff:.2f}", flush=True)
    return res


def parse_labels(series):
    return np.array([json.loads(v) for v in series], dtype=np.int8)


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


def make_tables(out, train_tab):
    lines = []
    for split in ("test", "val"):
        r = out["splits"][split]
        lines.append(f"### {split} ({r['studies']:,} studies, {r['patients']:,} patients, "
                     f"mean {r['mean_studies_per_patient']:.2f} studies/patient, m* = "
                     f"{r['size_weighted_cluster_size_m_star']:.1f})\n")
        lines.append("| Label | Pos | Neg | Prev | Pts w/ pos | ICC | Deff | Eff. N | Eff. pos | "
                     "HW AUROC .80 iid | HW .80 clustered | HW AUROC .90 iid | HW .90 clustered | "
                     "HW AUPRC .80 iid (clustered) | HW Sens@.80 iid (clustered) |")
        lines.append("|" + "---|" * 15)
        for lab in LABELS:
            e = r["labels"][lab]
            a8, a9 = e["auroc"]["0.80"], e["auroc"]["0.90"]
            lines.append(
                f"| {lab} | {e['positives']:,} | {e['negatives']:,} | {e['prevalence']:.3f} | "
                f"{e['patients_with_positive']:,} | "
                f"{e['icc_label']:.3f} | {e['design_effect']:.2f} | {e['effective_n']:,.0f} | "
                f"{e['effective_positives']:,.0f} | {fmt(a8['hm_half_width_iid'])} | "
                f"{fmt(a8['hm_half_width_clustered'])} | {fmt(a9['hm_half_width_iid'])} | "
                f"{fmt(a9['hm_half_width_clustered'])} | {fmt(a8['auprc_half_width_iid'])} "
                f"({fmt(a8['auprc_half_width_clustered'])}) | "
                f"{fmt(e['sensitivity_at_0.80']['half_width_iid'])} "
                f"({fmt(e['sensitivity_at_0.80']['half_width_clustered'])}) |")
        lines.append("")
        lines.append(f"Cluster-bootstrap simulation ({split}, synthetic AUROC {SIM_AUC}): variance ratio "
                     "patient-bootstrap / study-bootstrap, by share of score noise that is patient-level (tau2)\n")
        lines.append("| Label | " + " | ".join(f"tau2={t}" for t in SIM_TAU2) +
                     " | HW patient-bootstrap (tau2=0.3) |")
        lines.append("|" + "---|" * (len(SIM_TAU2) + 2))
        for lab in LABELS:
            sims = r["labels"][lab]["cluster_bootstrap_simulation"]
            lines.append(f"| {lab} | " + " | ".join(f"{s['variance_ratio']:.2f}" for s in sims) +
                         f" | {sims[1]['half_width_patient_cluster_bootstrap']:.3f} |")
        lines.append("")
    lines.append("### train: full eligible vs prevalence-preserving subset (U-Zero positives)\n")
    lines.append("| Label | Full pos | Full prev | Subset pos | Subset prev | Rel. dev. | Val pos | Flag (<1,000 subset pos) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in train_tab:
        lines.append(f"| {row['label']} | {row['full_positives']:,} | {row['full_prevalence']:.4f} | "
                     f"{row['subset_positives']:,} | {row['subset_prevalence']:.4f} | "
                     f"{row['rel_deviation']:+.2e} | {row['val_positives']:,} | "
                     f"{'YES' if row['subset_positives'] < TRAIN_POS_FLAG else ''} |")
    lines.append("")
    OUT_TABLES.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figures(out, train_tab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange = "#2a78d6", "#eb6834"
    ink, ink2, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fcfcfb",
                         "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: prevalence, full train vs subset.
    tab = sorted(train_tab, key=lambda r: r["full_prevalence"])
    labs = [r["label"] for r in tab]
    y = np.arange(len(labs))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.barh(y + h / 2, [r["full_prevalence"] for r in tab], h * 0.92, color=blue, label="Full train (203,164 studies)")
    ax.barh(y - h / 2, [r["subset_prevalence"] for r in tab], h * 0.92, color=orange, label="Subset (93,963 studies)")
    for i, r in enumerate(tab):
        ax.text(max(r["full_prevalence"], r["subset_prevalence"]) + 0.004, i,
                f"{r['subset_positives']:,} pos | rel. dev. {r['rel_deviation'] * 100:+.3f}%",
                va="center", fontsize=7, color=ink2)
    ax.set_yticks(y, labs)
    ax.set_xlim(0, 0.52)
    ax.set_xlabel("Study-level prevalence (U-Zero)")
    ax.xaxis.grid(True, color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Train label prevalence: full eligible split vs patient-level subset", loc="left", color=ink)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "train_subset_prevalence.png", dpi=160)
    plt.close(fig)

    # Figure 2: AUROC CI half-width per label, test vs val (i.i.d. and clustered).
    labs = sorted(LABELS, key=lambda l: out["splits"]["test"]["labels"][l]["prevalence"])
    y = np.arange(len(labs))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 5.0), sharey=True)
    for ax, a in zip(axes, ("0.80", "0.90")):
        for split, color, off in (("test", orange, h / 2), ("val", blue, -h / 2)):
            iid = [out["splits"][split]["labels"][l]["auroc"][a]["hm_half_width_iid"] for l in labs]
            clu = [out["splits"][split]["labels"][l]["auroc"][a]["hm_half_width_clustered"] for l in labs]
            ax.hlines(y + off, iid, clu, color=color, linewidth=2, alpha=0.55)
            ax.plot(iid, y + off, "o", ms=5, color=color, mec="#fcfcfb", mew=1,
                    label=f"{split}: i.i.d. Hanley-McNeil")
            ax.plot(clu, y + off, "D", ms=5, color=color, mfc="#fcfcfb", mew=1.5,
                    label=f"{split}: clustered (design effect)")
        ax.axvline(0.05, color="#898781", linewidth=0.8, linestyle=":")
        ax.set_xlim(0, None)
        ax.xaxis.grid(True, color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("95% CI half-width of AUROC")
        ax.set_title(f"AUROC = {a}", loc="left", color=ink)
    axes[0].set_yticks(y, labs)
    axes[1].legend(loc="upper right", frameon=False, fontsize=7)
    fig.suptitle("Expected AUROC precision per label, natural prevalence (dotted line: +/-0.05)",
                 x=0.01, ha="left", color=ink)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "auroc_ci_halfwidth_test_vs_val.png", dpi=160)
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    plan = pd.read_csv(PLAN, usecols=["subject_id", "study_id", "split", "label_vector"])
    out = {"seed": SEED, "label_policy": "U-Zero", "input_condition": "one_frontal_per_study",
           "methods": {
               "auroc_ci": "Hanley & McNeil (1982) SE, 95% half-width = 1.96 SE",
               "design_effect": "deff = 1 + (m* - 1) * max(ICC, 0); m* = sum m_i^2 / sum m_i; "
                                "ICC = pooled within-patient pairwise correlation of the binary label "
                                "(the estimator consistent with m*; equals the cluster-robust variance "
                                "ratio of the prevalence). One-way ANOVA ICC also stored for reference.",
               "clustered_auroc": "Hanley-McNeil with n1/deff and n0/deff (approximation)",
               "cluster_bootstrap_sim": f"binormal scores, AUROC {SIM_AUC}, patient random effect with share "
                                        f"tau2 of noise variance; {N_BOOT} study- and patient-level bootstrap "
                                        "resamples; ratio of variances",
               "auprc": f"binormal Monte Carlo ({N_MC_AP} draws) with the real labels; clustered = x sqrt(deff)",
               "sensitivity": "Wilson 95% half-width at p = 0.80 with n1 (clustered: n1/deff)",
               "paired_mdd": f"(z_.975 + z_.80) * sqrt(2 SE^2 (1 - r)), r = {PAIRED_R} assumed, 80% power",
           },
           "splits": {}}
    for split in ("test", "val"):
        df = plan[plan["split"] == split].reset_index(drop=True)
        out["splits"][split] = split_analysis(df, parse_labels(df["label_vector"]), rng, split)

    train = plan[plan["split"] == "train"]
    sub_ids = set(pd.read_csv(SUBSET, usecols=["study_id"])["study_id"])
    lab_train = parse_labels(train["label_vector"])
    in_sub = train["study_id"].isin(sub_ids).to_numpy()
    val_pos = {l: out["splits"]["val"]["labels"][l]["positives"] for l in LABELS}
    train_tab = []
    for j, lab in enumerate(LABELS):
        fp, sp = int(lab_train[:, j].sum()), int(lab_train[in_sub, j].sum())
        fprev, sprev = fp / len(train), sp / in_sub.sum()
        train_tab.append({"label": lab, "full_positives": fp, "full_prevalence": fprev,
                          "subset_positives": sp, "subset_prevalence": sprev,
                          "rel_deviation": (sprev - fprev) / fprev, "val_positives": val_pos[lab]})
    out["train"] = {"full_studies": int(len(train)), "subset_studies": int(in_sub.sum()),
                    "labels": train_tab,
                    "labels_below_1000_subset_positives": [r["label"] for r in train_tab
                                                           if r["subset_positives"] < TRAIN_POS_FLAG],
                    "labels_below_1000_full_positives": [r["label"] for r in train_tab
                                                         if r["full_positives"] < TRAIN_POS_FLAG]}
    OUT_JSON.write_text(json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8")
    make_tables(out, train_tab)
    make_figures(out, train_tab)
    print("wrote", OUT_JSON, OUT_TABLES, FIG_DIR)


if __name__ == "__main__":
    main()
