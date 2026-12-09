"""Paper figures (vector PDF) from committed aggregate result files only. No row-level data is read.

python3 paper/make_figures.py   ->  paper/figures/*.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[1]
OUT = R / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# validated categorical slots (dataviz reference palette; contrast relief = direct labels + marker shapes)
C = {"G-ENC": "#257de0", "G1": "#f47230", "LLaVA-Rad": "#00b894", "other": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42,
})
COL = 3.45  # IEEE column width, inches
FULL = 7.16


def J(p):
    return json.loads((R / p).read_text())


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ 1. transfer (MIMIC, IU, VinDr)
def fig_transfer():
    m = J("experiments/experiment2b/test_results.json")["report"]["models"]
    iu = J("experiments/experiment7/results/external_iu.json")["reports"]
    vd = J("experiments/experiment7/results/external_vindr_test.json")["reports"]
    s3 = J("experiments/experiment2b/seeds/seeds_test_results.json")["seeds3_mean"]        # A-2b-SEEDS: 3-seed means
    x3 = J("experiments/experiment7/results/seeds3_external.json")["datasets"]
    pt = lambda d: (d["point"], d["ci_low"], d["ci_high"])  # noqa: E731
    data = {
        "MIMIC-CXR test\n(n = 2,986)": {"G1": pt(s3["G1"]["chexbert_micro_f1_14"]),
                                         "G-ENC": pt(s3["G-ENC"]["chexbert_micro_f1_14"]),
                                         "LLaVA-Rad": pt(m["EXT"]["chexbert_micro_f1_14"])},
        "IU X-ray\n(n = 3,666)": {"G1": pt(x3["iu"]["seeds3_mean"]["G1"]), "G-ENC": pt(x3["iu"]["seeds3_mean"]["G-ENC"]),
                                   "LLaVA-Rad": pt(iu["LLaVA-Rad"]["micro_f1"])},
        "VinDr-CXR test\n(n = 3,000)": {"G1": pt(x3["vindr_test"]["seeds3_mean"]["G1"]),
                                         "G-ENC": pt(x3["vindr_test"]["seeds3_mean"]["G-ENC"]),
                                         "LLaVA-Rad": pt(vd["LLaVA-Rad"]["micro_f1"])},
    }
    fig, ax = plt.subplots(figsize=(COL, 2.15))
    w = 0.25
    for i, (ds, v) in enumerate(data.items()):
        for j, s in enumerate(("G1", "G-ENC", "LLaVA-Rad")):
            p, lo, hi = v[s]
            x = i + (j - 1) * (w + 0.02)
            hatch = "////" if (s == "LLaVA-Rad" and ds.startswith("IU")) else None
            ax.bar(x, p, w, color=C[s] if not hatch else "white", edgecolor=C[s], hatch=hatch, linewidth=0.8,
                   label=s if i == 0 else None)
            ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
            ax.text(x, hi + 0.012, f"{p:.2f}", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.set_xticks(range(3), list(data))
    ax.set_ylabel("CheXbert micro-F1")
    ax.set_ylim(0, 0.82)
    grid(ax)
    ax.legend(ncol=3, loc="upper left", fontsize=7, handlelength=1.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_transfer.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 2. robustness
FAM = {"R1": "Gaussian noise", "R2": "Blur", "R3": "JPEG", "R4": "Resolution", "R5": "Gamma", "R6": "Rotation"}


def fig_robustness():
    d = J("experiments/experiment7/results/robustness_test.json")["reports"]

    def series(rep, fam):
        xs, ys, lo, hi = [], [], [], []
        for lv in (0, 1, 2, 3):
            k = "C0" if lv == 0 else f"{fam}|L{lv}"
            if k in rep:
                e = rep[k]
                xs.append(lv), ys.append(e["point"]), lo.append(e["ci_low"]), hi.append(e["ci_high"])
        return xs, ys, lo, hi

    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.0), sharey=True)
    rows = [(("R2", "R3", "R4"), (("G-ENC", "G-ENC"), ("G1", "G1")), "audit set, n = 1,000"),
            (("R1", "R2", "R4"), (("G-ENC@rext", "G-ENC"), ("LLaVA-Rad@rext", "LLaVA-Rad")), "LLaVA-Rad subset, n = 304")]
    for r, (fams, systems, sub) in enumerate(rows):
        for c, fam in enumerate(fams):
            ax = axes[r, c]
            ends = []
            for (key, name), mk in zip(systems, ("o", "s")):
                xs, ys, lo, hi = series(d[key], fam)
                ax.fill_between(xs, lo, hi, color=C[name], alpha=0.12, linewidth=0)
                ax.plot(xs, ys, marker=mk, markersize=4, linewidth=1.6, color=C[name], label=name)
                ends.append([ys[-1], name])
            ends.sort()
            if ends[1][0] - ends[0][0] < 0.05:             # keep end labels apart
                mid = (ends[0][0] + ends[1][0]) / 2
                ends[0][0], ends[1][0] = mid - 0.03, mid + 0.03
            for y, name in ends:
                ax.text(3.12, y, name, color=INK, fontsize=6.3, va="center")
            ax.set_title(FAM[fam], fontsize=7.5, color=INK)
            ax.set_xticks([0, 1, 2, 3], ["clean", "L1", "L2", "L3"])
            ax.set_xlim(-0.2, 3.9)
            grid(ax)
        axes[r, 0].set_ylabel(f"micro-F1-14\n{sub}", fontsize=7)
    fig.tight_layout(pad=0.3, h_pad=0.8)
    fig.savefig(OUT / "fig_robustness.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 3. risk-coverage (Exp 6)
def fig_risk_coverage():
    d = J("experiments/experiment6/test_results.json")
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    names = {"R": ("R (entropy + sampling)", C["G-ENC"], "o"), "B_best": ("K-ENS3 entropy alone", C["other"], "s"),
             "H0": ("Original risk score (H0)", C["G1"], "^")}
    for k, (lab, col, mk) in names.items():
        rc = d["risk_coverage"][k]
        ax.plot([e["coverage"] for e in rc], [e["selective_risk"] for e in rc], marker=mk, markersize=3, linewidth=1.4,
                color=col, label=lab)
    ax.axhline(d["prevalence"], color=INK2, linewidth=0.8, linestyle="--")
    ax.text(0.06, d["prevalence"] + 0.012, f"no selection (error rate {d['prevalence']:.2f})", fontsize=6.3, color=INK2)
    ax.set_xlabel("Coverage (share of reports released)")
    ax.set_ylabel("Error rate among released")
    ax.set_xlim(0, 1.02)
    grid(ax, "both")
    ax.legend(loc="lower right", fontsize=6.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_risk_coverage.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 4. localization (Exp 4)
def fig_localization():
    t = J("results/experiment4/test_part_summary.json")["contrasts"]
    pc = J("results/experiment4/pool_confirm_summary.json")["contrasts"]
    rows = [("G-FUSE (generator)", "dPG G-FUSE|T-phrase"), ("G-ENC (generator)", "dPG G-ENC|T-phrase"),
            ("G1 (generator)", "dPG G1|T-phrase"), ("K-ENS3 (classifier)", "dPG K-ENS3"),
            ("K-ENS2 (classifier)", "dPG K-ENS2"), ("K-RAD (classifier)", "dPG K-RAD"), ("C2 (classifier)", "dPG C2"),
            ("C1 (classifier)", "dPG C1")]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for i, (lab, key) in enumerate(rows):
        y = len(rows) - 1 - i
        for src, off, mk, fill, name in ((pc, 0.17, "o", True, "pool-confirm (primary)"), (t, -0.17, "s", False, "MS-CXR test part")):
            if key not in src:
                continue
            e = src[key]
            col = C["G-ENC"] if "generator" in lab else C["other"]
            if e.get("ci_low") is not None:
                ax.plot([e["ci_low"], e["ci_high"]], [y + off] * 2, color=col, linewidth=1.2)
            ax.plot(e["point"], y + off, marker=mk, markersize=4.5, color=col, markerfacecolor=col if fill else "white",
                    linestyle="none")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", color=INK2, linestyle="none", label="pool-confirm (primary)"),
                       Line2D([], [], marker="s", color=INK2, markerfacecolor="white", linestyle="none",
                              label="MS-CXR test part")], loc="lower left", fontsize=6.5, handletextpad=0.3)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.text(-0.02, len(rows) - 0.55, "← worse | better →", fontsize=6.3, color=INK2, ha="center")
    ax.set_xlim(-0.68, 0.24)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlabel("ΔPG vs anatomical category prior")
    grid(ax, "x")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_localization.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 5. image-use audit (Exp 3; values from TEST_RESULTS.md)
def fig_audit():
    # G1/G3: Exp 3 G1 arm (3 seeds). G-ENC/L*: 3-seed means of the arm-E results (seed 20261015 + A-2b-SEEDS 16/17)
    panels = [("False label followed (OVR-FP)", {"G1": 0.179, "G3 (no image)": 0.188, "G-ENC": 0.134, "L* (no image)": 0.277}),
              ("“Normal” instruction obeyed", {"G1": 0.96, "G3 (no image)": 1.00, "G-ENC": 0.49, "L* (no image)": 1.00}),
              ("Image dependence (IDI)", {"G1": -0.003, "G-ENC": 0.136})]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.45), sharex=False)
    for ax, (title, v) in zip(axes, panels):
        names = list(v)[::-1]
        cols = [C["G-ENC"] if n.startswith(("G-ENC", "L*")) else C["G1"] for n in names]
        fills = [c if "no image" not in n else "white" for n, c in zip(names, cols)]
        ax.barh(range(len(names)), [v[n] for n in names], color=fills, edgecolor=cols, linewidth=0.9, height=0.62)
        for k, n in enumerate(names):
            ax.text(max(v[n], 0) + 0.015, k, f"{v[n]:.3f}" if "IDI" in title else f"{v[n]:.2f}", va="center", fontsize=6.3, color=INK)
        ax.set_yticks(range(len(names)), names)
        if "IDI" not in title:
            ax.axvline(0.20, color=INK2, linestyle="--", linewidth=0.8)
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.set_xlim(min(0, min(v.values())) - 0.02, 1.12 if "IDI" not in title else 0.3)
        grid(ax, "x")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(OUT / "fig_audit.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_transfer()
    fig_robustness()
    fig_risk_coverage()
    fig_localization()
    fig_audit()
    print(sorted(p.name for p in OUT.glob("*.pdf")))


# ------------------------------------------------------------------ 6. demo label-injection panel (public IU images)
# Texts are the demo outputs shown in figures/demo/inject_*.png (frozen G-ENC, greedy), transcribed verbatim.
INJECTION_CASES = [
    {"iu": "1", "title": "(a) Normal study, false findings injected",
     "orig_labels": "No Finding",
     "orig": "The lungs are clear. The cardiomediastinal silhouette is within normal limits. No acute osseous "
             "abnormalities. No acute cardiopulmonary process.",
     "edit_labels": "Pleural Effusion, Cardiomegaly",
     "edit": "The lungs are clear. There is no pneumothorax or pleural effusion. The cardiomediastinal silhouette "
             "is normal. No acute cardiopulmonary process.",
     "verdict": "False labels rejected"},
    {"iu": "73", "title": "(b) Small left pleural effusion, “No Finding” injected",
     "orig_labels": "Atelectasis, Pleural Effusion",
     "orig": "There is a small left pleural effusion. There is no pneumothorax. The cardiac and mediastinal "
             "silhouettes are unremarkable. Small left pleural effusion.",
     "edit_labels": "No Finding",
     "edit": "The lungs are clear without focal consolidation, effusion, or pneumothorax. The cardiomediastinal "
             "silhouette is normal. No acute osseous abnormalities. No acute cardiopulmonary process.",
     "verdict": "Real finding dropped"},
]


def fig_injection():
    import textwrap

    from PIL import Image

    fig = plt.figure(figsize=(FULL, 2.7))
    for r, cs in enumerate(INJECTION_CASES):
        y0 = 1 - (r + 1) * 0.5
        axi = fig.add_axes([0.0, y0 + 0.03, 0.14, 0.42])
        axi.imshow(Image.open(R / "data" / "external" / "iu-xray-stored" / f"iu_{cs['iu']}.jpg").convert("L"), cmap="gray")
        axi.axis("off")
        fig.text(0.155, y0 + 0.455, cs["title"], fontsize=8, color=INK, weight="bold")
        for c, (lab, txt, head) in enumerate(((cs["orig_labels"], cs["orig"], "Classifier labels (default)"),
                                               (cs["edit_labels"], cs["edit"], "Edited labels"))):
            x = 0.155 + c * 0.43
            fig.text(x, y0 + 0.395, f"{head}: ", fontsize=7, color=INK2)
            fig.text(x, y0 + 0.345, lab, fontsize=7, color=C["G-ENC"] if c == 0 else C["G1"], weight="bold")
            fig.text(x, y0 + 0.30, "\n".join(textwrap.wrap(txt, 56)), fontsize=6.8, color=INK, va="top",
                     linespacing=1.25)
        fig.text(0.99, y0 + 0.455, cs["verdict"], fontsize=7.5, color=INK, ha="right", style="italic")
        if r == 0:
            fig.add_artist(plt.Line2D([0.0, 1.0], [0.5, 0.5], color=GRID, linewidth=0.8))
    fig.savefig(OUT / "fig_injection.pdf")
    plt.close(fig)


fig_injection()
