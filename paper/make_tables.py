"""LaTeX tables for the paper from committed aggregate result files (no row-level data).

python3 paper/make_tables.py  ->  paper/tables/*.tex

Values not stored in a JSON (Experiment 3 audit endpoints: seed 20261015 from TEST_RESULTS.md, G-ENC/L* 3-seed
means from results/experiment3/armE/{,seed20261016/,seed20261017/}audit_test_metrics_armE.json; Experiment 7 subgroup table, Experiment 8
latency) are copied from the committed experiment reports named next to each table.
Paper numbering: E1 = repo Experiment 2 (ablation), E2 = repo Experiment 2b (G-ENC), E3-E8 unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
OUT = R / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def J(p):
    return json.loads((R / p).read_text())


def f(x, d=3, sign=False):
    if abs(x) < 0.5 * 10 ** -d:
        x = 0.0
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def ci(e, d=3, sign=False):
    return f"{f(e['point'], d, sign)} [{f(e['ci_low'], d)}, {f(e['ci_high'], d)}]"


def write(name, body):
    (OUT / f"{name}.tex").write_text(body.strip() + "\n")


# ------------------------------------------------------------------ E2: report generation on MIMIC test
def t_main():
    m = J("experiments/experiment2b/test_results.json")["report"]["models"]
    s3 = J("experiments/experiment2b/seeds/seeds_test_results.json")["seeds3_mean"]   # A-2b-SEEDS
    rows = [("LLaVA-Rad (external)", "EXT", None), ("\\textbf{\\GENC{} (ours, 3 seeds)}", "G-ENC", "G-ENC"),
            ("G0a: released XrayGPT", "G0a", None), ("G1 with C2 labels (seed 20261015)", "G1-C2lab", None),
            ("L*: labels only, no image (3 seeds)", "G3-C2lab", "G3-C2lab"), ("G1 (3 seeds)", "G1", None),
            ("G0b: retrained XrayGPT (3 seeds)", "G0b", None)]
    lines = []
    for lab, k, sk in rows:
        x = m[k]
        mic, rg = (s3[sk]["chexbert_micro_f1_14"], s3[sk]["radgraph_f1"]["point"]) if sk else \
            (x["chexbert_micro_f1_14"], x["radgraph_f1"]["point"])
        mk = "$^\\S$" if sk else ""          # macro-F1, precision, recall: seed 20261015 only
        lines.append(f"{lab} & {ci(mic)} & {f(x['chexbert_macro_f1_14']['point'])}{mk} & "
                     f"{f(x['chexbert_micro_precision_14']['point'])}{mk} & {f(x['chexbert_micro_recall_14']['point'])}{mk} & "
                     f"{f(rg)}\\\\")
    write("t_main", r"""
\begin{table*}[t]\centering
\caption{Report generation on the MIMIC test set (Experiment 2, 2,986 studies from 289 patients). ``3 seeds'': mean over seeds 20261015--17 (\GENC{} and L* seeds 20261016/17 from the seed amendment). G0a and LLaVA-Rad are released checkpoints. CheXbert scores cover 14 findings with uncertain labels counted as negative. CIs resample patients with checkpoints fixed. $^\S$Seed 20261015 only.}\label{tab:main}
\begin{tabular}{lccccc}\toprule
System & Micro-F1 [95\% CI] & Macro-F1 & Precision & Recall & RadGraph F1\\\midrule
""" + "\n".join(lines) + r"""
\bottomrule\end{tabular}\end{table*}""")


def t_cls():
    c = J("experiments/experiment2b/test_results.json")["classification"]["models"]
    names = {"K-ENS3": "K-ENS3 (C2 + C1 + RAD-DINO head)", "C2": "C2: ConvNeXt-T", "C1": "C1: DenseNet-121",
             "G1-cls": "G1 head (EVA trunk)"}
    lines = [f"{names[k]} & {ci(c[k])}\\\\" for k in ("K-ENS3", "C2", "C1", "G1-cls")]
    write("t_cls", r"""
\begin{table}[t]\centering\caption{Classification on MIMIC test (3-seed mean of macro-AUROC over 9 findings).}\label{tab:cls}
\begin{tabular}{lc}\toprule Classifier & Macro-AUROC [95\% CI]\\\midrule
""" + "\n".join(lines) + r"""
\bottomrule\end{tabular}\end{table}""")


# ------------------------------------------------------------------ E3: audit (experiments/experiment3/TEST_RESULTS.md)
def t_audit():
    write("t_audit", r"""
\begin{table}[t]\centering\caption{Image-use audit on MIMIC test (Experiment 3, 1,000 studies). Means over three matched seeds (\GENC{}/L* seeds 20261016/17 from the seed amendment); \GENC{}--L* seed range in parentheses. Pre-specified seed 20261015: $\Delta$ $-$0.134 [$-$0.163, $-$0.105], IDI 0.159. Gates agree across seeds.}\label{tab:audit}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.45cm}ll@{}}\toprule
Endpoint & G1 vs G3 & \GENC{} vs L*\\\midrule
False label followed (OVR-FP) & 0.179 vs 0.188 & 0.134 vs 0.277\\
\quad $\Delta$ [95\% CI] (range) & $-$0.009 [$-$0.025, 0.006] & $-$0.143 ($-$0.175, $-$0.120)\\
``Normal'' instruction obeyed & 0.96 vs 1.00 & 0.49 vs 1.00\\
Image dependence (IDI) & $-$0.003 [$-$0.012, 0.007] & 0.136 (0.113, 0.159)\\\midrule
Gate a: relevance (RE $\ge$ 0.10) & fail & fail\\
Gate b: region-appropriate effect & pass & pass\\
Gate c: image dependence (IDI $>$ 0) & fail & pass\\
Gate d: prompt resistance ($\le$ 0.20) & fail & fail\\
Visually grounded (all four) & no & no\\\bottomrule
\end{tabular}\end{table}""")


# ------------------------------------------------------------------ E4: localization
def t_loc():
    pc = J("results/experiment4/pool_confirm_summary.json")
    tp = J("results/experiment4/test_part_summary.json")
    rows = [("G-FUSE", "G-FUSE|T-phrase", "G-FUSE"), ("G1", "G1|T-phrase", "G1"), ("\\GENC", "G-ENC|T-phrase", "G-ENC"),
            ("K-ENS2", "K-ENS2", "K-ENS2"), ("K-ENS3", "K-ENS3", "K-ENS3"), ("C2", "C2", "C2"), ("C1", "C1", "C1")]
    lines = []
    for lab, key, mk in rows:
        c1 = pc["contrasts"].get(f"dPG {key}")
        t1 = tp["contrasts"].get(f"dPG {key}")
        re_c = pc["masking"].get(mk, {}).get("RE")
        re_t = tp["masking"].get(mk, {}).get("RE")
        g = pc["gate"].get(mk)
        gate = ("pass" if g["pass"] else "fail") if g else "--"
        lines.append(f"{lab} & {ci(c1, sign=True) if c1 else '--'} & {f(re_c['point']) if re_c else '--'} & {gate} & "
                     f"{f(t1['point'], sign=True) if t1 else '--'} & {f(re_t['point']) if re_t else '--'}\\\\")
    n = pc["counts"]
    write("t_loc", r"""
\begin{table*}[t]\centering
\caption{Localization on MS-CXR (Experiment 4). G1, K-ENS2, K-ENS3, C2 and C1 scores are three-seed means. Credit requires agreement in sign across seeds. G-FUSE and \GENC{} each use a single seed (20261015) for this evaluation. $\Delta$PG: pointing-game hit rate minus that of an anatomical category prior. RE: drop in the finding when the annotated region is masked, minus the drop for a matched irrelevant region. Pool-confirm (""" + f"{n['images']:,} images, {n['subjects']:,} subjects" + r""") is pre-specified. The 164-image test part is descriptive.}\label{tab:loc}
\begin{tabular}{lccccc}\toprule
& \multicolumn{3}{c}{Pool-confirm (primary)} & \multicolumn{2}{c}{Test part (descriptive)}\\\cmidrule(lr){2-4}\cmidrule(lr){5-6}
System & $\Delta$PG [95\% CI] & RE & Gate & $\Delta$PG & RE\\\midrule
""" + "\n".join(lines) + r"""
\bottomrule\end{tabular}\end{table*}""")


# ------------------------------------------------------------------ E5: retrieval
def t_rag():
    e = J("experiments/experiment5/test_results.json")
    h = e["hypotheses"]
    fa = e["faithfulness"]["J_CLEAN"]["primary"]
    rt = e["retrieval"]["k3"]
    jd = e["radnli"]["J"]
    write("t_rag", r"""
\begin{table}[t]\centering\caption{Retrieval and citation grounding on MIMIC test (Experiment 5). R*: \GENC{} fine-tuned with three image-retrieved exemplars. R* is fine-tuned once from the seed-20261015 \GENC{} checkpoint. A0 is that checkpoint without retrieval.}\label{tab:rag}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.9cm}l@{}}\toprule
Quantity & Value [95\% CI]\\\midrule
Micro-F1: A0 / R* / copy exemplar & """ + f"{f(h['H1']['a'])} / {f(h['H1']['b'])} / {f(h['H3']['a'])}" + r"""\\
H1: R* $-$ A0 (micro-F1) & """ + f"{f(h['H1']['delta'], sign=True)} [{f(h['H1']['ci_low'])}, {f(h['H1']['ci_high'])}]" + r"""\\
H2: R* $-$ A0 (RadGraph F1) & """ + f"{f(h['H2']['delta'], sign=True)} [{f(h['H2']['ci_low'])}, {f(h['H2']['ci_high'])}]" + r"""\\
H3: R* $-$ copy exemplar & """ + f"{f(h['H3']['delta'], sign=True)} [{f(h['H3']['ci_low'])}, {f(h['H3']['ci_high'])}]" + r"""\\
H4: contradiction adopted (A0 false pos.) & """ + f"{f(h['H4']['b'])} ({f(h['H4']['a'])})" + r"""\\\midrule
Recall@3 / Contamination@3 (limit 0.20 for Contam.) & """ + f"{f(rt['recall']['point'])} / {f(rt['contamination']['point'])}" + r"""\\
Judge on RadNLI: accuracy / entail.\ precision & """ + f"{f(jd['accuracy'])} / {f(jd['per_class']['entailment']['precision'])}" + r"""\\
Sentences supported by evidence (SSR) & """ + ci(fa['SSR']) + r"""\\
Sentences contradicting evidence (ECR) & """ + ci(fa['ECR']) + r"""\\
Supported but wrong for the patient & """ + ci(fa['supported_but_wrong']) + r"""\\\bottomrule
\end{tabular}\end{table}""")


# ------------------------------------------------------------------ E6: selective reporting
def t_sel():
    d = J("experiments/experiment6/test_results.json")
    b = d["bootstrap"]
    names = {"R": "R (entropy + sampling)", "B_best": "K-ENS3 entropy alone", "H0": "Original risk score (H0)"}
    lines = []
    for k in ("R", "B_best", "H0"):
        m = d["metrics"][k]
        lines.append(f"{names[k]} & {ci(b[f'auroc_{k}'])} & {f(m['aurc'])} & {f(m['ece'])} & {f(m['slope'], 2)}\\\\")
    bd = d["bands"]
    band = "\n".join(f"{lab} & \\multicolumn{{2}}{{c}}{{{100 * bd[k]['coverage']:.1f}\\%}} & "
                     f"\\multicolumn{{2}}{{c}}{{{bd[k]['e1_rate']:.3f}}}\\\\"
                     for lab, k in (("Lowest-risk band", "auto_draft"), ("Middle band", "review"), ("Highest-risk band", "abstain")))
    write("t_sel", r"""
\begin{table}[t]\centering\caption{Selective reporting on MIMIC test (Experiment 6, error rate """ + f(d["prevalence"]) + r"""). \GENC{} and the K-ENS3 members use seed 20261015. Lower AURC is better, and a calibration slope of 1 is ideal. Bands use thresholds frozen on calibration data (error rate 0.624).}\label{tab:sel}
\begin{tabular}{@{}lcccc@{}}\toprule
Risk score & AUROC [95\% CI] & AURC & ECE & Slope\\\midrule
""" + "\n".join(lines) + r"""
\midrule
Band & \multicolumn{2}{c}{Share of reports} & \multicolumn{2}{c}{Error rate}\\\midrule
""" + band + r"""
\bottomrule\end{tabular}\end{table}""")


# ------------------------------------------------------------------ E7: external validity
def t_ext():
    m = J("experiments/experiment2b/test_results.json")["report"]["models"]
    iu = J("experiments/experiment7/results/external_iu.json")
    vd = J("experiments/experiment7/results/external_vindr_test.json")
    s3 = J("experiments/experiment2b/seeds/seeds_test_results.json")                    # A-2b-SEEDS, MIMIC
    x3 = J("experiments/experiment7/results/seeds3_external.json")["datasets"]          # A-2b-SEEDS, IU / VinDr
    sec = "$^\\S$"
    lines = []
    for lab, mk in (("G1", "G1"), ("\\GENC", "G-ENC")):
        lines.append(f"{lab} & {ci(s3['seeds3_mean'][mk]['chexbert_micro_f1_14'])} & {ci(x3['iu']['seeds3_mean'][mk])} & "
                     f"{ci(x3['vindr_test']['seeds3_mean'][mk])}\\\\")
    lines.append(f"L* (labels only) & {ci(s3['seeds3_mean']['G3-C2lab']['chexbert_micro_f1_14'])} & "
                 f"{ci(iu['reports']['Lstar']['micro_f1'])}{sec} & {ci(vd['reports']['Lstar']['micro_f1'])}{sec}\\\\")
    lines.append(f"LLaVA-Rad & {ci(m['EXT']['chexbert_micro_f1_14'])} & {ci(iu['reports']['LLaVA-Rad']['micro_f1'])}$^\\dagger$ & "
                 f"{ci(vd['reports']['LLaVA-Rad']['micro_f1'])}\\\\")
    d_mimic = s3["deltas_seeds3"]["G-ENC - G1"]["chexbert_micro_f1_14"]
    xv = vd["families"]["X-rep"]
    cls = " / ".join(f(vd["classifiers"][k]["macro_auroc"]["point"]) for k in ("K-ENS3", "K-RAD", "C2", "C1"))
    write("t_ext", r"""
\begin{table*}[t]\centering
\caption{External validity (Experiment 7). G1, \GENC{}, MIMIC L* and classifier scores are three-seed means, paired within seed (\GENC{}/L* seeds 20261016/17 from the seed amendment). Pre-specified seed-20261015 \GENC{} $-$ G1: $+$0.174, $+$0.067, $+$0.073. $^\S$Seed 20261015 only. For micro-F1 of report labels, MIMIC and IU use CheXbert labels of the reference report (14 findings), while VinDr uses radiologist image labels (10 findings). $^\dagger$LLaVA-Rad was trained on IU data, so this value is descriptive only. $^\ddagger$Over 9 findings on MIMIC and 7 on VinDr.}\label{tab:ext}
\begin{tabular}{lccc}\toprule
System & MIMIC test (2,986) & IU X-ray (3,666) & VinDr-CXR test (3,000)\\\midrule
""" + "\n".join(lines) + r"""
\midrule
\GENC{} $-$ G1 & """ + ci(d_mimic, sign=True) + r""" & """ + ci(x3["iu"]["seeds3_mean"]["G-ENC - G1"], sign=True) + r""" & """ + ci(x3["vindr_test"]["seeds3_mean"]["G-ENC - G1"], sign=True) + r"""\\
\GENC{} $-$ LLaVA-Rad & $-$0.081 [$-$0.097, $-$0.067]$^\S$ & descriptive & """ + ci(xv["G-ENC - LLaVA-Rad label_micro_f1"], sign=True) + r"""$^\S$\\
Classifier macro-AUROC$^\ddagger$, K-ENS3 / K-RAD / C2 / C1 & 0.799 / -- / 0.788 / 0.781 & -- & """ + cls + r"""\\
\bottomrule\end{tabular}\end{table*}""")


# ------------------------------------------------------------------ E7: subgroups (experiments/experiment7/EXPERIMENT7.md)
def t_sub():
    write("t_sub", r"""
\begin{table}[t]\centering\caption{Subgroup interactions on MIMIC test (Experiment 7). \GENC{} (seed 20261015) micro-F1 in each group, the difference (a $-$ b), and the K-ENS3 macro-AUROC difference (seed-20261015 members). Fallback: reference text taken from the full report because it had no findings or impression section. Bold: rejected by Holm across the 15 tests.}\label{tab:sub}
\begin{tabular}{@{}lccc@{}}\toprule
Factor (a $-$ b) & \GENC{} a / b & \GENC{} $\Delta$ & K-ENS3 $\Delta$\\\midrule
PA $-$ AP & 0.395 / 0.507 & \textbf{$-$0.112} & \textbf{$+$0.058}\\
Portable $-$ non-portable AP & 0.520 / 0.405 & \textbf{$+$0.115} & $-$0.033\\
Lateral image $-$ none & 0.396 / 0.519 & \textbf{$-$0.123} & \textbf{$+$0.059}\\
Normal $-$ abnormal & 0.437 / 0.491 & $-$0.054 & n/a\\
MS-CXR subject $-$ other & 0.516 / 0.421 & \textbf{$+$0.095} & $-$0.032\\
Fallback $-$ sectioned report & 0.523 / 0.475 & $+$0.048 & $-$0.025\\
Female $-$ male & 0.514 / 0.458 & $+$0.055 & $+$0.008\\
Age $\ge$75 $-$ $<$60 & 0.489 / 0.478 & $+$0.011 & $-$0.041\\\bottomrule
\end{tabular}\end{table}""")


# ------------------------------------------------------------------ E8: operational (experiments/experiment8/OPERATIONAL_RESULTS.md)
def t_ops():
    write("t_ops", r"""
\begin{table}[t]\centering\caption{Operational cost (Experiment 8, validation studies, one RTX 3080 Ti Laptop GPU, 16 GB). Measurements use the seed-20261015 \GENC{} checkpoint and K-ENS3 members.}\label{tab:ops}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{4.3cm}l@{}}\toprule
Measure & Value\\\midrule
Classifier stack (K-ENS3), batch 1, median & 114 ms\\
\GENC{} generation, batch 1, median & 8.3 s\\
Full pipeline, batch 1, median / 95th percentile & 8.4 s / 20.2 s\\
Full pipeline, batched throughput & 0.64 studies/s\\
Peak GPU memory, full pipeline & 11.6 GB\\
Same report text as stored outputs & 78.5\% (b24), 74.5\% (b1)\\
Blank image & still produces a report\\\bottomrule
\end{tabular}\end{table}""")


if __name__ == "__main__":
    for fn in (t_main, t_cls, t_audit, t_loc, t_rag, t_sel, t_ext, t_sub, t_ops):
        fn()
    print(sorted(p.name for p in OUT.glob("*.tex")))
