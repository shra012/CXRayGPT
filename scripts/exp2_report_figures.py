"""Experiment 2 figures from the aggregate summary JSON only.

Usage: python scripts/exp2_report_figures.py experiments/experiment2/experiment2_results_summary.json experiments/experiment2/figures
"""
import json, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})


def fmt_p(p):
    return "p_Holm<=0.0005" if p is not None and p <= 0.00051 else (f"p_Holm={p:.3f}" if p is not None else "")


# ---------------- forest plot
def forest_rows_cls():
    P = S["primary"]["P-cls"]; F = S["families"]["classification"]["contrasts"]
    rows = [("P-cls  G1-cls - C1 (co-primary)", P["delta"], P["ci95"], P["ci975"], "primary", None, P["decision"]),
            ("  sens.: G1-cls - C1-40 (data-matched)", P["data_matched_sensitivity_G1cls_minus_C1_40"]["delta"],
             P["data_matched_sensitivity_G1cls_minus_C1_40"]["ci95"], None, "sens", None, "")]
    lab = {"G1-cls - C2": "G1-cls - C2 (vs ConvNeXt-T)", "G4-cls - C4": "G4-cls - C4 (LM supervision of proj)",
           "G1-cls - G4-cls": "G1-cls - G4-cls (LoRA, indirect)", "C4 - C3": "C4 - C3 (projection training)",
           "C5 - C4": "C5 - C4 (Q-Former trainable)", "C4 - C1-40": "C4 - C1-40 (frozen features vs CNN)"}
    for cid, c in F.items():
        rows.append((lab[cid], c["delta"], c["ci95"], None, "family", c["p_holm"], c["credit"]["status"]))
    return rows


def forest_rows_rep():
    P = S["primary"]["P-rep"]; F = S["families"]["report"]["contrasts"]; X = S["families"]["external"]["contrasts"]
    rows = [("P-rep  G1 - G0b (co-primary)", P["delta"], P["ci95"], P["ci975"], "primary", None, P["decision"])]
    lab = {"G1 - G2": "G1 - G2 (label injection)", "G1 - G3": "G1 - G3 (image tokens)", "G1 - G4": "G1 - G4 (LoRA)",
           "G5 - G1": "G5 - G1 (RAG added)", "G2+inj - G2": "G2+inj - G2 (zero-shot injection)"}
    for cid, c in F.items():
        rows.append((lab[cid], c["delta"], c["ci95"], None, "family", c["p_holm"], c["credit"]["status"]))
    for cid, c in X.items():
        rows.append((cid + " (external ref.)", c["delta"], c["ci95"], None, "external", c["p_holm"], "credits no component"))
    return rows


def short_status(kind, st):
    if kind == "primary":
        return st
    if kind == "sens":
        return "sensitivity"
    if kind == "external":
        return "reference only"
    return {"credited": "credited", "not credited": "not credited (seed sign)",
            "not credited: significant decrease": "sig. decrease",
            "not detectable at this sample size": "not detectable"}.get(st, st)


fig, axes = plt.subplots(2, 1, figsize=(11.5, 9.6), gridspec_kw={"hspace": 0.38, "height_ratios": [8, 8]})
for ax, rows, xlab, title in [
        (axes[0], forest_rows_cls(), "Delta macro-AUROC-9 (test, seed-averaged)", "Classification (macro-AUROC-9)"),
        (axes[1], forest_rows_rep(), "Delta CheXbert micro-F1-14 (test, seed-averaged)", "Report (CheXbert micro-F1-14)")]:
    n = len(rows)
    for i, (name, d, ci, ci975, kind, ph, st) in enumerate(rows):
        y = n - 1 - i
        col = {"primary": INK, "sens": INK2, "family": BLUE if ax is axes[0] else ORANGE, "external": AQUA}[kind]
        if ci975:
            ax.plot(ci975, [y, y], color=col, lw=1.2, alpha=0.6)
            ax.plot([ci975[0]] * 2, [y - 0.15, y + 0.15], color=col, lw=1.2, alpha=0.6)
            ax.plot([ci975[1]] * 2, [y - 0.15, y + 0.15], color=col, lw=1.2, alpha=0.6)
        ax.plot(ci, [y, y], color=col, lw=2.6, solid_capstyle="round")
        filled = (st == "credited")
        mk = "D" if kind == "primary" else "o"
        ax.plot([d], [y], marker=mk, ms=7, color=col, mfc=col if (filled or kind == "primary") else "white",
                mew=1.6, zorder=3)
        lbl = f"{d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
        if kind == "family" or kind == "external":
            lbl += f"  {fmt_p(ph)}"
        lbl += f"  {short_status(kind, st)}"
        ax.text(1.02, y, lbl, transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8, ls="--")
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.2, color=INK)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel(xlab); ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.text(0.01, 0.015,
         "Thick bar: 95% CI (paired patient cluster bootstrap, B = 2000, 289 test patients / 2,986 studies). Thin bar with caps: 97.5% decision "
         "interval (co-primaries, alpha = 0.025).\nFilled circle: credited under the rule (Holm p < 0.05, 95% CI excludes 0 in the benefit direction, "
         "same sign in all 3 seeds); open circle: not credited. Holm within family (classification m = 6, report m = 5, external m = 2).",
         fontsize=7.2, color=INK2)
fig.subplots_adjust(left=0.25, right=0.62, top=0.96, bottom=0.11)
p1 = os.path.join(OUT, "ablation_forest_plot.png")
fig.savefig(p1, dpi=200); plt.close(fig)

# ---------------- parameter / latency vs performance
E = S["efficiency"]; RC = S["rows_test"]["classification"]; RR = S["rows_test"]["report"]
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
cls_models = ["C1", "C1-40", "C2", "C3", "C4", "C5", "G4-cls", "G1-cls"]
rep_models = ["G0b", "G1", "G2", "G2+inj", "G3", "G4", "G5", "G0a", "EXT"]


def ccol(m):
    return BLUE if m in ("C1", "C1-40", "C2") else ORANGE


def rcol(m):
    return AQUA if m in ("G0a", "EXT") else ORANGE


OFF = {
    "cls_tp": {"C1": (6, 3), "C1-40": (6, -9)},
    "cls_thr": {"G1-cls": (8, 3), "G4-cls": (8, -11), "C1": (6, 4), "C1-40": (6, -10), "C2": (-20, 6)},
    "rep_tp": {"G1": (7, 3), "G2+inj": (-46, -3), "G3": (-22, 5), "G2": (-22, 4), "G5": (7, -3), "G4": (7, 0), "G0b": (7, 0)},
    "rep_lat": {"G1": (-6, 9), "G2+inj": (-46, -2), "G3": (8, 3), "G4": (8, -3), "G2": (-26, -9), "G0b": (8, -2),
                "G5": (8, 0), "G0a": (-34, 2), "EXT": (-30, 4)},
}
def place(ax, x, y, m, col, ci, key=None):
    ax.errorbar([x], [y], yerr=[[y - ci[0]], [ci[1] - y]], fmt="o", ms=7, color=col, mfc=col, mec="white",
                mew=1.2, elinewidth=1.4, capsize=0, zorder=3)
    dx, dy = OFF.get(key, {}).get(m, (6, 3))
    ax.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK)

ax = axes[0, 0]
for m in cls_models:
    v = RC[m]["macro_auroc_9"]; x = max(E[m]["trainable_parameters"], 1)
    place(ax, x, v["point"], m, ccol(m), v["ci95"], "cls_tp")
ax.set_xscale("log"); ax.set_xlabel("Trainable parameters (log)"); ax.set_ylabel("Test macro-AUROC-9 (95% CI)")
ax.set_title("Classification: trainable parameters vs AUROC", loc="left", fontsize=10)

ax = axes[0, 1]
for m in cls_models:
    v = RC[m]["macro_auroc_9"]; x = E[m]["classifier_studies_per_s_end_to_end"]
    place(ax, x, v["point"], m, ccol(m), v["ci95"], "cls_thr")
ax.set_xlim(25, 700)
ax.set_xscale("log"); ax.set_xlabel("Classifier throughput, studies/s end to end (log; RTX 3080 Ti Laptop)")
ax.set_ylabel("Test macro-AUROC-9 (95% CI)")
ax.set_title("Classification: throughput vs AUROC", loc="left", fontsize=10)

ax = axes[1, 0]
for m in rep_models:
    v = RR[m]["chexbert_micro_f1_14"]; x = max(E[m].get("trainable_parameters") or 0, 1)
    if m in ("G0a", "EXT"):
        continue
    x = x * {"G5": 1.06, "G2+inj": 0.94}.get(m, 1.0)
    place(ax, x, v["point"], m, rcol(m), v["ci95"], "rep_tp")
ax.set_xscale("log"); ax.set_xlabel("Trainable parameters in this study (log)")
ax.set_ylabel("Test CheXbert micro-F1-14 (95% CI)")
ax.set_title("Report: trainable parameters vs micro-F1 (locally trained)", loc="left", fontsize=10)

ax = axes[1, 1]
for m in rep_models:
    v = RR[m]["chexbert_micro_f1_14"]; x = E[m]["generation_s_per_study_mean"]
    place(ax, x, v["point"], m, rcol(m), v["ci95"], "rep_lat")
ax.set_xlim(0.5, 11)
ax.set_xscale("log"); ax.set_xlabel("Generation time, s/study amortised (log; batch 40, G5 8, G0a/EXT 1)")
ax.set_ylabel("Test CheXbert micro-F1-14 (95% CI)")
ax.set_title("Report: generation time vs micro-F1", loc="left", fontsize=10)

for a in axes.flat:
    a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=BLUE, label="image-only CNN (full image path trained)"),
     Line2D([], [], marker="o", ls="", color=ORANGE, label="XRayGPT-architecture variant (local, 3 seeds)"),
     Line2D([], [], marker="o", ls="", color=AQUA, label="external model (inference only, trained on official train)")]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=8.5)
fig.text(0.01, 0.008,
         "Points: 3-seed means on the 2,986-study test set (external models: single checkpoint). Throughput includes the EVA ViT-g + Q-Former "
         "feature pass for cached-feature models and JPEG decoding for CNNs.\nGeneration time is amortised wall time (trained generators: continuous "
         "greedy loop, batch 40; G5 batch 8; G0a/EXT HF loop batch 1, fp16); not a single-study p50/p95 latency.\nG2+inj and G5 reuse G2/G1 weights (43.2 M trainable) and are offset horizontally in the lower-left panel for legibility.",
         fontsize=7.2, color=INK2)
fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.125, hspace=0.35, wspace=0.22)
p2 = os.path.join(OUT, "params_latency_vs_performance.png")
fig.savefig(p2, dpi=200); plt.close(fig)
print(p1, p2)
