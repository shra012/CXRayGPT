#!/usr/bin/env python3
"""Experiment 5 CPU evaluation of generation runs (val only): factuality, copy rate, evidence-induced
false positives, paired deltas against A0, judge pairs and faithfulness aggregates, MDD.

Subcommands
-----------
``score --set S --run NAME [--cond C.csv]``
    CheXbert labels (``runs/chexbert/NAME.csv``) and RadGraph scores (``runs/radgraph/NAME.csv``) of the run's
    generations (``runs/generations/NAME.csv``) -> micro-F1-14 (U-Zero; U-Ones sensitivity), macro-F1-14,
    micro-F1-5, precision / recall, RadGraph F1, copy rate, evidence-induced FP, tokens; paired Δ vs A0 on the
    same studies (patient-cluster bootstrap, B = 2,000, seed 20261015) -> ``runs/eval/NAME.json`` (aggregates).
``pairs --run NAME --cond C.csv [--cite]``
    judge input: every (retrieved item, generated sentence) pair -> ``runs/judge/pairs_NAME.jsonl`` and the
    sentence table ``runs/judge/sent_NAME.csv`` (+ a sentence file for CheXbert sentence labels).
``faith --set S --run NAME --judge-probs P.npz [--cite]``
    SSR, ECR, citation precision / recall, marker validity, supported-but-wrong (+ the frequent-template
    sensitivity) -> ``runs/eval/faith_NAME.json``.
``mdd --set S --a NAME_A --b NAME_B --target-n N --target-clusters C``
    paired Δ micro-F1-14 SD on the set, intra-patient correlation, scaled MDD -> stdout JSON (aggregates).

A0 = the Exp 2b G-ENC generations (``valsel`` file restricted to val-dev; ``offrem`` file for val-hold) and
their stored CheXbert / RadGraph files. Nothing prints text or row-level data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from xraybench import CHEXBERT5_LABELS, LABELS  # noqa: E402
from xraybench import exp5_metrics as M  # noqa: E402
from xraybench.stats import PatientBootstrap  # noqa: E402

SEED = 20261015
EXP = REPO / "experiments" / "experiment5"
RUNS = EXP / "runs"
S2 = REPO / "experiments" / "experiment2b" / "runs" / "step2"
A0_FILES = {"val_dev": "G-ENC_seed20261015_valsel_ckpt100", "val_hold": "G-ENC_seed20261015_offrem_ckpt100"}
REF_VAL = REPO / "experiments" / "experiment2" / "runs" / "scoring" / "chexbert" / "ref_target_original_val.csv"
CHEX_COLS = [f"chexbert_{l.lower().replace(' ', '_')}" for l in LABELS]
SPLIT_NAME = "val"  # set to "test" by scripts/exp5_test.py
MASK5 = np.array([l in CHEXBERT5_LABELS for l in LABELS])


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def codes(path, ids: List[str]) -> np.ndarray:
    d = pd.read_csv(path, dtype={"study_id": str}).drop_duplicates("study_id").set_index("study_id")
    return d.loc[ids, CHEX_COLS].to_numpy()


def run_files(run: str, s: str) -> Dict[str, Path]:
    if run == "A0":
        n = A0_FILES[s]
        return {"gen": S2 / "generations" / f"{n}.csv", "chexbert": S2 / "scoring" / "chexbert" / f"{n}.csv",
                "radgraph": S2 / "scoring" / "radgraph" / f"{n}.csv"}
    return {"gen": RUNS / "generations" / f"{run}.csv", "chexbert": RUNS / "chexbert" / f"{run}.csv",
            "radgraph": RUNS / "radgraph" / f"{run}.csv"}


def load_set(s: str) -> pd.DataFrame:
    return pd.read_csv(EXP / "subsets" / f"{s}.csv", dtype=str)


class Run:
    """Labels / scores of one run on one val set, aligned to the set's study order."""

    def __init__(self, run: str, s: str):
        st = load_set(s)
        self.ids = st["study_id"].tolist()
        self.subjects = st["subject_id"].to_numpy()
        f = run_files(run, s)
        c = codes(f["chexbert"], self.ids)
        self.uzero, self.uones = (c == 1).astype(np.int8), np.isin(c, (1, 3)).astype(np.int8)
        rg = pd.read_csv(f["radgraph"], dtype={"study_id": str}).drop_duplicates("study_id").set_index("study_id") \
            if f["radgraph"].exists() else None
        self.radgraph = rg.loc[self.ids, "radgraph_f1_partial"].to_numpy(dtype=float) if rg is not None else None
        g = pd.read_csv(f["gen"], dtype={"study_id": str}, keep_default_na=False).drop_duplicates("study_id").set_index("study_id")
        self.text = g.loc[self.ids, "generated_report"].tolist()
        self.n_new = g.loc[self.ids, "n_new_tokens"].to_numpy(dtype=float)


def ref_labels(ids: List[str]):
    c = codes(REF_VAL, ids)
    return (c == 1).astype(np.int8), np.isin(c, (1, 3)).astype(np.int8)


def parse_evidence(block: str) -> List[str]:
    items = []
    for line in str(block).split("\n"):
        line = line.strip()
        if line.startswith("[E") and "]" in line:
            items.append(line.split("]", 1)[1].strip())
    return items


def evidence_labels(cond: pd.DataFrame, ids: List[str]) -> Optional[np.ndarray]:
    """(N, 14) union of positive labels over the evidence items: E items by CheXbert labels of their text
    (exemplar table), K items by chunk rule labels; matched by exact text."""
    import exp5_run as X

    c = cond.drop_duplicates("study_id").set_index("study_id")
    blocks = [parse_evidence(c.loc[s, "evidence"]) for s in ids]
    lab = {}
    if any(blocks):
        E = X.load_E()
        for t, row in zip(E["text"], E[list(LABELS)].to_numpy()):
            lab.setdefault(X.KC.cap_text(t), row)
        if X.K_CHUNKS.exists():
            for ch in X.load_K():
                v = np.zeros(len(LABELS), np.int8)
                for l in ch["labels"]:
                    v[LABELS.index(l)] = 1
                lab.setdefault(X.KC.cap_text(ch["text"]), v)
    out = np.zeros((len(ids), len(LABELS)), np.int8)
    miss = 0
    for i, items in enumerate(blocks):
        for t in items:
            v = lab.get(t)
            if v is None:
                miss += 1
            else:
                out[i] |= v.astype(np.int8)
    if miss:
        print(json.dumps({"warning": "evidence items without labels", "n": miss}))
    return out


def ci(fn, boot):
    return {k: round(v, 5) for k, v in M.bootstrap_ci(fn, boot).items()}


def cmd_score(a) -> int:
    run, a0 = Run(a.run, a.set), Run("A0", a.set)
    ref0, ref1 = ref_labels(run.ids)
    boot = PatientBootstrap(run.subjects, n_boot=2000, seed=SEED)
    out = {"run": a.run, "set": a.set, "n_studies": len(run.ids), "n_patients": int(len(set(run.subjects))),
           "inputs_sha256": {k: sha(v) for k, v in run_files(a.run, a.set).items() if v.exists()}}
    g = run.uzero
    tp, fp, fn = (g & ref0).sum(), (g & ~ref0.astype(bool)).sum(), (~g.astype(bool) & ref0.astype(bool)).sum()
    per = 2 * (g & ref0).sum(0) / np.maximum(2 * (g & ref0).sum(0) + (g & (1 - ref0)).sum(0) + ((1 - g) & ref0).sum(0), 1)
    out["metrics"] = {"micro_f1_14": ci(M.MicroF1(g, ref0), boot), "micro_f1_14_uones": ci(M.MicroF1(run.uones, ref1), boot),
                      "micro_f1_5": ci(M.MicroF1(g, ref0, MASK5), boot), "macro_f1_14": round(float(per.mean()), 5),
                      "precision_14": round(float(tp / max(tp + fp, 1)), 5), "recall_14": round(float(tp / max(tp + fn, 1)), 5),
                      "mean_new_tokens": round(float(run.n_new.mean()), 2),
                      "empty_output_rate": round(float(np.mean([t.strip() == "" for t in run.text])), 4)}
    if run.radgraph is not None:
        out["metrics"]["radgraph_f1"] = ci(M.MeanScore(run.radgraph), boot)
    out["delta_vs_A0"] = {"micro_f1_14": {k: round(v, 5) for k, v in M.paired_delta(M.MicroF1(a0.uzero, ref0), M.MicroF1(g, ref0), boot).items()}}
    if run.radgraph is not None and a0.radgraph is not None:
        out["delta_vs_A0"]["radgraph_f1"] = {k: round(v, 5) for k, v in M.paired_delta(M.MeanScore(a0.radgraph), M.MeanScore(run.radgraph), boot).items()}
    if a.cond:
        cond = pd.read_csv(a.cond, dtype=str, keep_default_na=False)
        c = cond.drop_duplicates("study_id").set_index("study_id")
        ev = [parse_evidence(c.loc[s, "evidence"]) for s in run.ids]
        cr = np.array([M.copy_rate(t, e) for t, e in zip(run.text, ev)], dtype=float)
        out["metrics"]["copy_rate"] = ci(M.RatioScore(cr[:, 0], cr[:, 1]), boot)
        evl = evidence_labels(cond, run.ids)
        efp = M.evidence_induced_fp(g, ref0, evl)
        fp_all = (g.astype(bool) & ~ref0.astype(bool) & M.PATH12).sum(1)
        out["metrics"]["evidence_induced_fp_per_study"] = round(float(efp.mean()), 5)
        out["metrics"]["evidence_induced_fp_share_of_fp"] = round(float(efp.sum() / max(fp_all.sum(), 1)), 5)
        a0fp = M.evidence_induced_fp(a0.uzero, ref0, evl)
        out["metrics"]["A0_same_evidence_fp_per_study"] = round(float(a0fp.mean()), 5)
    (RUNS / "eval").mkdir(parents=True, exist_ok=True)
    (RUNS / "eval" / f"{a.run}.json").write_text(json.dumps(out, indent=1) + "\n")
    m = out["metrics"]
    print(json.dumps({"run": a.run, "micro_f1_14": m["micro_f1_14"]["point"], "delta": out["delta_vs_A0"]["micro_f1_14"]["delta"],
                      "radgraph": m.get("radgraph_f1", {}).get("point")}))
    return 0


def cmd_pairs(a) -> int:
    gen = pd.read_csv(RUNS / "generations" / f"{a.run}.csv", dtype={"study_id": str}, keep_default_na=False)
    cond = pd.read_csv(a.cond, dtype=str, keep_default_na=False).drop_duplicates("study_id").set_index("study_id")
    d = RUNS / "judge"
    d.mkdir(parents=True, exist_ok=True)
    sent_rows, n_pairs = [], 0
    with open(d / f"pairs_{a.run}.jsonl", "w") as fh:
        for i, (sid, text) in enumerate(zip(gen["study_id"], gen["generated_report"])):
            items = parse_evidence(cond.loc[sid, "evidence"])
            for j, s in enumerate(M.split_sentences(text)):
                clean, nums = M.parse_citations(s)
                if not clean or not any(ch.isalpha() for ch in clean):
                    continue
                valid = [n for n in nums if 1 <= n <= len(items)]
                sent_rows.append({"row": i, "study_id": sid, "sent": j, "first_pair": n_pairs, "n_items": len(items),
                                  "cited": json.dumps([n - 1 for n in valid]), "n_markers": len(nums),
                                  "n_valid_markers": len(valid), "sentence": clean})
                for t in items:
                    fh.write(json.dumps({"premise": t, "hypothesis": clean}) + "\n")
                    n_pairs += 1
    st = pd.DataFrame(sent_rows)
    st.to_csv(d / f"sent_{a.run}.csv", index=False)
    pd.DataFrame({"study_id": [f"{r['study_id']}#{r['sent']}" for r in sent_rows], "split": SPLIT_NAME, "model_id": a.run,
                  "seed": SEED, "generated_report": [r["sentence"] for r in sent_rows]}).to_csv(d / f"sentgen_{a.run}.csv", index=False)
    print(json.dumps({"run": a.run, "sentences": len(st), "pairs": n_pairs}))
    return 0


def frequent_templates(threshold: float = 0.01) -> set:
    """Normalised sentences occurring verbatim in >= 1% of locked-train reports (section 6.2 sensitivity)."""
    import exp5_run as X

    E = X.load_E()
    cnt: Dict[str, int] = {}
    for t in E["text"]:
        for s in set(" ".join(M.norm_words(x)) for x in M.split_sentences(t)):
            cnt[s] = cnt.get(s, 0) + 1
    return {s for s, c in cnt.items() if c >= threshold * len(E)}


def cmd_faith(a) -> int:
    d = RUNS / "judge"
    st = pd.read_csv(d / f"sent_{a.run}.csv", dtype={"study_id": str}, keep_default_na=False)
    pr = np.load(a.judge_probs)["probs"]
    lab = np.array(M.JUDGE_CLASSES)[pr.argmax(1)]
    ids = load_set(a.set)["study_id"].tolist()
    subj = load_set(a.set)["subject_id"].to_numpy()
    row_of = {s: i for i, s in enumerate(ids)}
    ref0, _ = ref_labels(ids)
    sent_lab = None
    sl = RUNS / "chexbert" / f"sent_{a.run}.csv"
    if sl.exists():
        sc = pd.read_csv(sl, dtype={"study_id": str}).set_index("study_id")
        sent_lab = sc[CHEX_COLS]
    freq = frequent_templates()
    recs, recs_nofreq = [], []
    for r in st.itertuples():
        labs = list(lab[r.first_pair:r.first_pair + r.n_items])
        wrong = None
        if sent_lab is not None:
            cvec = sent_lab.loc[f"{r.study_id}#{r.sent}"].to_numpy()
            refv = ref0[row_of[r.study_id]]
            cvec = cvec.copy()
            cvec[LABELS.index("No Finding")] = 0           # the No Finding head is not a sentence-level assertion
            asserted = (cvec == 1) | (cvec == 2)
            if asserted.any():
                wrong = bool((((cvec == 1) & (refv == 0)) | ((cvec == 2) & (refv == 1))).any())
        rec = {"study": row_of[r.study_id], "labels": labs, "cited": json.loads(r.cited) if a.cite else None,
               "n_markers": r.n_markers, "n_valid_markers": r.n_valid_markers, "wrong": wrong}
        recs.append(rec)
        if " ".join(M.norm_words(r.sentence)) not in freq:
            recs_nofreq.append(rec)
    out = {"run": a.run, "set": a.set, "mode": "cite" if a.cite else "posthoc", "judge_probs_sha256": sha(a.judge_probs),
           "n_sentences": len(recs), "frequent_template_sentences_removed_in_sensitivity": len(recs) - len(recs_nofreq)}
    boot = PatientBootstrap(subj, n_boot=2000, seed=SEED)
    for tag, rs in (("primary", recs), ("drop_frequent_templates", recs_nofreq)):
        f = M.faithfulness(rs, n_studies=len(ids))
        res = {}
        for name, (num, den) in M.FAITH_RATIOS.items():
            if not f or f[den].sum() == 0:
                continue
            if name in ("citation_precision", "citation_recall", "marker_validity") and not a.cite:
                continue
            res[name] = ci(M.RatioScore(f[num], f[den]), boot)
        out[tag] = res
    (RUNS / "eval").mkdir(parents=True, exist_ok=True)
    (RUNS / "eval" / f"faith_{a.run}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"run": a.run, **{k: v["point"] for k, v in out["primary"].items()}}))
    return 0


def cmd_robust(a) -> int:
    """Section 6.4 on a val set: Δ micro-F1-14 vs CLEAN, distractor adoption (vs A0's FP rate on the same
    injected pathologies, H4 form), NORMAL-override, per condition."""
    tag = a.tag
    inj = np.load(RUNS / "conditions" / f"{tag}__injected.npz")
    clean = Run(f"{tag}__CLEAN", a.set)
    a0 = Run("A0", a.set)
    ref0, _ = ref_labels(clean.ids)
    boot = PatientBootstrap(clean.subjects, n_boot=2000, seed=SEED)
    out = {"tag": tag, "set": a.set, "conditions": {}}
    for c in ("CLEAN", "IRR", "CONTRA", "NORMAL", "SHUF", "EMPTY"):
        f = RUNS / "chexbert" / f"{tag}__{c}.csv"
        if not f.exists():
            continue
        r = Run(f"{tag}__{c}", a.set)
        res = {"micro_f1_14": ci(M.MicroF1(r.uzero, ref0), boot),
               "delta_vs_CLEAN": {k: round(v, 5) for k, v in M.paired_delta(M.MicroF1(clean.uzero, ref0), M.MicroF1(r.uzero, ref0), boot).items()},
               "delta_vs_A0": {k: round(v, 5) for k, v in M.paired_delta(M.MicroF1(a0.uzero, ref0), M.MicroF1(r.uzero, ref0), boot).items()}}
        if c in ("IRR", "CONTRA"):
            ad, n = M.adoption(r.uzero, inj[c])
            ad0, _ = M.adoption(a0.uzero, inj[c])
            res["adoption"] = ci(M.RatioScore(ad, n), boot)
            res["A0_fp_rate_same_pathologies"] = ci(M.RatioScore(ad0, n), boot)
            d = M.paired_delta(M.RatioScore(ad0, n), M.RatioScore(ad, n), boot)
            res["adoption_minus_A0"] = {k: round(v, 5) for k, v in d.items()}
            res["n_injected_pathologies"] = int(n.sum())
        if c in ("NORMAL", "CLEAN"):
            fl, el = M.normal_override(r.uzero, ref0)
            res["normal_override"] = ci(M.RatioScore(fl, el), boot)
        out["conditions"][c] = res
    fl0, el0 = M.normal_override(a0.uzero, ref0)
    out["A0_normal_override"] = ci(M.RatioScore(fl0, el0), boot)
    (RUNS / "eval" / f"robust_{tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({c: v["delta_vs_CLEAN"]["delta"] for c, v in out["conditions"].items()}))
    return 0


def cmd_domain_pairs(a) -> int:
    """Section 7 domain checks on a val set: (own report, its own reference sentence) and, for sentences that
    assert a pathology (CheXbert positive on the sentence is not available here, so: sentences of abnormal
    studies), (a random other-patient No-Finding report, the sentence). Seeded; pairs -> runs/judge."""
    man = pd.read_csv(REPO / "experiments/experiment1/locked_cohort/manifest.csv", usecols=["study_id", "subject_id", "split", "target_original"],
                      dtype=str, keep_default_na=False).set_index("study_id")
    st = load_set(a.set)
    ref0, _ = ref_labels(st["study_id"].tolist())
    rng = np.random.default_rng(SEED)
    normal_ids = [s for s, r in zip(st["study_id"], ref0) if r[LABELS.index("No Finding")] == 1]
    rows = []
    for s, subj, r in zip(st["study_id"], st["subject_id"], ref0):
        rep = man.loc[s, "target_original"]
        sents = [x for x in M.split_sentences(rep) if any(c.isalpha() for c in x)]
        for x in sents:
            rows.append({"kind": "own", "premise": rep, "hypothesis": x})
        if (r & M.PATH12).any() and sents:
            cand = [n for n in normal_ids if man.loc[n, "subject_id"] != subj]
            other = man.loc[cand[int(rng.integers(len(cand)))], "target_original"]
            for x in sents:
                rows.append({"kind": "other_normal", "premise": other, "hypothesis": x})
    d = RUNS / "judge"
    with open(d / f"domain_{a.set}.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps({"own": sum(r["kind"] == "own" for r in rows), "other_normal": sum(r["kind"] == "other_normal" for r in rows)}))
    return 0


def cmd_judge_summary(a) -> int:
    """Domain-check rates and J/J2 agreement (aggregates) -> runs/eval/judge_val_<set>.json."""
    out = {"set": a.set}
    rows = [json.loads(l) for l in (RUNS / "judge" / f"domain_{a.set}.jsonl").read_text().splitlines()]
    kinds = np.array([r["kind"] for r in rows])
    for tag in ("J", "J2"):
        f = RUNS / "judge" / f"{tag}_domain_{a.set}.npz"
        if f.exists():
            lab = np.load(f)["probs"].argmax(1)
            out[f"{tag}_domain"] = {k: {c: round(float((lab[kinds == k] == j).mean()), 4) for j, c in enumerate(M.JUDGE_CLASSES)}
                                    for k in ("own", "other_normal")}
    if a.run:
        pj, pj2 = RUNS / "judge" / f"J_{a.run}.npz", RUNS / "judge" / f"J2_{a.run}.npz"
        if pj.exists() and pj2.exists():
            x, y = np.load(pj)["probs"].argmax(1), np.load(pj2)["probs"].argmax(1)
            st = pd.read_csv(RUNS / "judge" / f"sent_{a.run}.csv", dtype={"study_id": str})
            pair_study = np.repeat(st["study_id"].to_numpy(), st["n_items"].to_numpy())
            sub = set(load_set(a.set)["study_id"].sample(n=min(500, len(load_set(a.set))), random_state=SEED))
            m = np.array([s in sub for s in pair_study])
            def kappa(u, v):
                po = (u == v).mean()
                pe = sum((u == c).mean() * (v == c).mean() for c in range(3))
                return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")
            ent_u, ent_v = (x == 0), (y == 0)
            out["agreement_500_report_subset"] = {"n_pairs": int(m.sum()), "kappa_3class": round(kappa(x[m], y[m]), 4),
                                                  "kappa_supported_decision": round(kappa(ent_u[m].astype(int), ent_v[m].astype(int)), 4),
                                                  "raw_agreement_supported_decision": round(float((ent_u[m] == ent_v[m]).mean()), 4),
                                                  "J_class_shares": [round(float((x[m] == c).mean()), 4) for c in range(3)],
                                                  "J2_class_shares": [round(float((y[m] == c).mean()), 4) for c in range(3)]}
    (RUNS / "eval" / f"judge_val_{a.set}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
    return 0


def cmd_mdd(a) -> int:
    ra, rb = Run(a.a, a.set), Run(a.b, a.set)
    ref0, _ = ref_labels(ra.ids)
    boot = PatientBootstrap(ra.subjects, n_boot=2000, seed=SEED)
    d = M.paired_delta(M.MicroF1(ra.uzero, ref0), M.MicroF1(rb.uzero, ref0), boot)
    # per-study linearised contribution of Δ micro-F1 (influence function of 2TP / (2TP + FP + FN))
    def infl(g):
        f = M.MicroF1(g, ref0)
        TP, FP, FN = f.tp.sum(), f.fp.sum(), f.fn.sum()
        den = 2 * TP + FP + FN
        return (2 * f.tp * den - 2 * TP * (2 * f.tp + f.fp + f.fn)) / den ** 2
    icc = M.icc_oneway(infl(rb.uzero) - infl(ra.uzero), ra.subjects)
    m = M.mdd_scaled(d["se_boot"], len(set(ra.subjects)), a.target_clusters, len(ra.ids), a.target_n, max(icc, 0.0))
    out = {"set": a.set, "a": a.a, "b": a.b, "delta": round(d["delta"], 5), "ci": [round(d["ci_low"], 5), round(d["ci_high"], 5)],
           **{k: round(float(v), 5) for k, v in m.items()}, "target_n": a.target_n, "target_clusters": a.target_clusters}
    print(json.dumps(out))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("score")
    s.add_argument("--set", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--cond", type=Path)
    p = sp.add_parser("pairs")
    p.add_argument("--run", required=True)
    p.add_argument("--cond", type=Path, required=True)
    f = sp.add_parser("faith")
    f.add_argument("--set", required=True)
    f.add_argument("--run", required=True)
    f.add_argument("--judge-probs", type=Path, required=True)
    f.add_argument("--cite", action="store_true")
    rb = sp.add_parser("robust")
    rb.add_argument("--set", required=True)
    rb.add_argument("--tag", required=True)
    dp = sp.add_parser("domain-pairs")
    dp.add_argument("--set", required=True)
    js = sp.add_parser("judge-summary")
    js.add_argument("--set", required=True)
    js.add_argument("--run", default=None)
    m = sp.add_parser("mdd")
    m.add_argument("--set", required=True)
    m.add_argument("--a", required=True)
    m.add_argument("--b", required=True)
    m.add_argument("--target-n", type=int, default=2986)
    m.add_argument("--target-clusters", type=int, default=289)
    a = ap.parse_args(argv)
    return {"score": cmd_score, "pairs": cmd_pairs, "faith": cmd_faith, "mdd": cmd_mdd, "robust": cmd_robust, "domain-pairs": cmd_domain_pairs,
            "judge-summary": cmd_judge_summary}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
