#!/usr/bin/env python3
"""Experiment 1, Task D: automated label-preservation check of prior-reference cleaning.

CheXbert (scripts/chexbert_label.py) labels four target variants of every row of
``targets_v1.csv.gz``:

* ``target_original``  FINDINGS/IMPRESSION (lateral-view sentences removed)
* ``target_regex``     original minus COMPARISON_RE sentences (cohort.py)
* ``target_gilbert``   GILBERT token removal (CXR-PRO)
* ``target_combo``     target_gilbert minus COMPARISON_RE sentences (sentences split
                       with cohort.SENTENCE_SPLIT_RE)

For each cleaned variant vs original it reports per-label rates of positive ->
not-positive ("lost"), not-positive -> positive ("spurious"), uncertain changes,
negative -> not-negative, and the % of reports with any label change, overall, by
split and by report_target_source. Lost positives are cross-classified by whether
the removed / modified span contained temporal terms (core lexicon) and, more
specifically, resolution/improvement/removal terms ("candidate legitimate"
change-only statements, e.g. "pneumothorax has resolved").

Sanity check: CheXbert(target_original) and CheXbert(impression section) vs the
official MIMIC-CXR CheXpert labels (positive-vs-not agreement, Cohen's kappa).

PhysioNet DUA: the console and the summary JSON contain aggregates only. Row-level
text goes only to local, git-ignored files under report_targets/.

Outputs (experiments/experiment1/report_targets/):
  label_preservation_summary.json, label_preservation_flags.csv,
  label_preservation_labels.csv.gz (study-level CheXbert labels, no text),
  chexbert_cache.npz (sha1(text) -> labels, no text), label_preservation_vram_log.csv,
  figures/label_preservation_loss_by_label.png

Usage:
    HF_HUB_OFFLINE=1 python -I scripts/label_preservation_check.py
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from CXRayGPT1.cohort import COMPARISON_RE, SENTENCE_SPLIT_RE  # noqa: E402
from chexbert_label import (  # noqa: E402
    BLANK, CONDITIONS, NEGATIVE, POSITIVE, UNCERTAIN, CheXbertLabeler,
)
from remove_priors_gilbert import (  # noqa: E402
    TEMPORAL_CORE_ANY_RE, TEMPORAL_LEXICON_CORE, VramMonitor,
)

SEED = 20261015
VARIANTS = ["target_regex", "target_gilbert", "target_combo"]
ALL_TEXTS = ["target_original"] + VARIANTS
PATHOLOGY = CONDITIONS[:13]  # incl. Support Devices; No Finding reported separately
# Change-only vocabulary under which losing a current-finding label can be legitimate.
RESOLUTION_RE = re.compile(
    r"\b(resolv\w*|resolution|no\s+longer|improv\w*|decreas\w*|clear(?:ed|ing|ance)\b|"
    r"remov(?:ed|al)|withdrawn|extubat\w*|interval\s+(?:removal|resolution|clearing)|"
    r"(?:has|have)\s+been\s+(?:removed|withdrawn)|less\b|smaller|diminish\w*|"
    r"near(?:ly)?[-\s]+(?:complete|total)(?:ly)?\s+resol\w*)",
    re.IGNORECASE,
)
OFFICIAL_MAP = {1.0: POSITIVE, 0.0: NEGATIVE, -1.0: UNCERTAIN}
# A sentence left ending in a function word (e.g. "The cardiomediastinal silhouette is.")
# after token removal: an incomplete fragment the labeler may misread.
DANGLING_RE = re.compile(
    r"\b(?:is|are|was|were|has|have|had|been|be|of|the|a|an|with|to|and|or|in|on|at|"
    r"from|than|as|by|for|which|that)\s*[.!?]?\s*$", re.IGNORECASE)


def has_dangling(text: str) -> bool:
    return any(DANGLING_RE.search(s) for s in split_sentences(text))


# A predicate-less fragment, e.g. "The cardiomediastinal silhouette is unchanged." ->
# "The cardiomediastinal silhouette." after token removal.
PREDICATE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|has|have|had|seen|noted|demonstrat\w*|show\w*|appear\w*|"
    r"remain\w*|identified|present|visualized|projects?|terminates?|lies|ends?|courses?|"
    r"extends?|suggest\w*|consistent|likely|may|could|can|no|not|without)\b|\w+ed\b", re.IGNORECASE)


def has_new_verbless_fragment(original: str, variant: str) -> bool:
    """Variant has a new sentence (not in original) of <=6 words with no predicate."""
    if original == variant:
        return False
    orig = set(split_sentences(original))
    return any(s not in orig and len(s.split()) <= 6 and not PREDICATE_RE.search(s)
               for s in split_sentences(variant))


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(str(text or "")) if s.strip()]


def make_combo(gilbert: str) -> str:
    return " ".join(s for s in split_sentences(gilbert) if not COMPARISON_RE.search(s)).strip()


WORD_RE = re.compile(r"\S+")


def removed_span(original: str, variant: str) -> Dict[str, str]:
    """Original sentences not present verbatim in the variant + removed words."""
    if original == variant:
        return {"affected": "", "removed_words": ""}
    kept = set(split_sentences(variant))
    affected = [s for s in split_sentences(original) if s not in kept]
    a, b = WORD_RE.findall(original), WORD_RE.findall(variant)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    removed = [w for tag, i1, i2, _, _ in sm.get_opcodes() if tag in ("delete", "replace")
               for w in a[i1:i2]]
    return {"affected": " ".join(affected), "removed_words": " ".join(removed)}


def kappa(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    a, b = a.astype(bool), b.astype(bool)
    n = len(a)
    if n == 0:
        return None
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe >= 1 else round((po - pe) / (1 - pe), 4)


def agreement_table(pred: np.ndarray, official: np.ndarray) -> Dict[str, object]:
    out = {}
    for j, name in enumerate(CONDITIONS):
        p, o = pred[:, j], official[:, j]
        pp, op = p == POSITIVE, o == POSITIVE
        tp = int((pp & op).sum())
        out[name] = {
            "n": int(len(p)),
            "official_positive": int(op.sum()),
            "chexbert_positive": int(pp.sum()),
            "pos_vs_not_agreement_pct": round(100 * float((pp == op).mean()), 2),
            "pos_vs_not_kappa": kappa(pp, op),
            "sensitivity_vs_official": round(tp / op.sum(), 4) if op.sum() else None,
            "ppv_vs_official": round(tp / pp.sum(), 4) if pp.sum() else None,
            "four_class_exact_agreement_pct": round(100 * float((p == o).mean()), 2),
        }
    kap = [v["pos_vs_not_kappa"] for k, v in out.items() if v["pos_vs_not_kappa"] is not None]
    return {"per_label": out,
            "mean_pos_vs_not_kappa_14": round(float(np.mean(kap)), 4),
            "median_pos_vs_not_kappa_14": round(float(np.median(kap)), 4),
            "mean_pos_vs_not_agreement_pct_14": round(float(np.mean(
                [v["pos_vs_not_agreement_pct"] for v in out.values()])), 2)}


def change_stats(orig: np.ndarray, var: np.ndarray, temporal: np.ndarray,
                 resolution: np.ndarray, dangling: np.ndarray,
                 verbless: np.ndarray) -> Dict[str, object]:
    """Per-label transition rates for one subset (rows aligned)."""
    n = len(orig)
    res = {"rows": int(n)}
    if n == 0:
        return res
    per = {}
    lost_any = np.zeros(n, bool)
    spur_any = np.zeros(n, bool)
    for j, name in enumerate(CONDITIONS):
        o, v = orig[:, j], var[:, j]
        op, vp = o == POSITIVE, v == POSITIVE
        lost = op & ~vp
        spur = ~op & vp
        if name != "No Finding":
            lost_any |= lost
            spur_any |= spur
        ou, vu = o == UNCERTAIN, v == UNCERTAIN
        on, vn = o == NEGATIVE, v == NEGATIVE
        per[name] = {
            "orig_positive": int(op.sum()),
            "lost_positive": int(lost.sum()),
            "lost_positive_rate_pct": round(100 * lost.sum() / op.sum(), 3) if op.sum() else None,
            "lost_positive_to": {"blank": int((op & (v == BLANK)).sum()),
                                 "negative": int((op & vn).sum()),
                                 "uncertain": int((op & vu).sum())},
            "lost_positive_removed_span_core_temporal_pct":
                round(100 * (lost & temporal).sum() / lost.sum(), 1) if lost.sum() else None,
            "lost_positive_removed_span_resolution_terms_pct":
                round(100 * (lost & resolution).sum() / lost.sum(), 1) if lost.sum() else None,
            "spurious_positive": int(spur.sum()),
            "spurious_positive_with_dangling_fragment_pct":
                round(100 * (spur & dangling).sum() / spur.sum(), 1) if spur.sum() else None,
            "spurious_positive_with_new_verbless_fragment_pct":
                round(100 * (spur & verbless).sum() / spur.sum(), 1) if spur.sum() else None,
            "spurious_positive_rate_pct": round(100 * spur.sum() / (~op).sum(), 3) if (~op).sum() else None,
            "spurious_positive_per_1000_reports": round(1000 * spur.sum() / n, 3),
            "orig_uncertain": int(ou.sum()),
            "uncertain_to_other": int((ou & ~vu).sum()),
            "uncertain_to_other_rate_pct": round(100 * (ou & ~vu).sum() / ou.sum(), 3) if ou.sum() else None,
            "other_to_uncertain": int((~ou & vu).sum()),
            "positive_to_uncertain": int((op & vu).sum()),
            "orig_negative": int(on.sum()),
            "lost_negative_rate_pct": round(100 * (on & ~vn).sum() / on.sum(), 3) if on.sum() else None,
            "any_change": int((o != v).sum()),
        }
    tot_pos = sum(per[c]["orig_positive"] for c in PATHOLOGY)
    tot_lost = sum(per[c]["lost_positive"] for c in PATHOLOGY)
    tot_spur = sum(per[c]["spurious_positive"] for c in PATHOLOGY)
    lost_rates = [per[c]["lost_positive_rate_pct"] for c in PATHOLOGY
                  if per[c]["lost_positive_rate_pct"] is not None]
    res.update({
        "reports_any_label_change_pct": round(100 * float((orig != var).any(1).mean()), 3),
        "reports_any_lost_positive_pct": round(100 * float(lost_any.mean()), 3),
        "reports_any_lost_positive_removed_span_no_resolution_terms_pct":
            round(100 * float((lost_any & ~resolution).mean()), 3),
        "reports_any_lost_positive_removed_span_no_core_temporal_pct":
            round(100 * float((lost_any & ~temporal).mean()), 3),
        "reports_any_spurious_positive_pct": round(100 * float(spur_any.mean()), 3),
        "reports_any_spurious_positive_with_dangling_fragment_pct":
            round(100 * float((spur_any & dangling).mean()), 3),
        "reports_with_dangling_fragment_pct": round(100 * float(dangling.mean()), 3),
        "reports_any_spurious_positive_with_new_verbless_fragment_pct":
            round(100 * float((spur_any & verbless).mean()), 3),
        "spurious_positive_reports_with_new_verbless_fragment_pct":
            round(100 * float((spur_any & verbless).sum() / spur_any.sum()), 1) if spur_any.sum() else None,
        "reports_with_new_verbless_fragment_pct": round(100 * float(verbless.mean()), 3),
        "reports_any_uncertain_change_pct": round(100 * float(
            ((orig == UNCERTAIN) != (var == UNCERTAIN)).any(1).mean()), 3),
        "pooled_lost_positive_rate_pct_13": round(100 * tot_lost / tot_pos, 3) if tot_pos else None,
        "pooled_spurious_positive_per_1000_reports_13": round(1000 * tot_spur / n, 3),
        "macro_lost_positive_rate_pct_13": round(float(np.mean(lost_rates)), 3) if lost_rates else None,
        "per_label": per,
    })
    return res


def temporal_rate(texts: pd.Series) -> float:
    return round(100 * float(texts.fillna("").map(lambda t: bool(TEMPORAL_CORE_ANY_RE.search(t))).mean()), 2)


def make_figure(summary: Dict[str, object], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"target_regex": "#2a78d6", "target_gilbert": "#eb6834", "target_combo": "#1baf7a"}
    names = {"target_regex": "regex (sentence drop)", "target_gilbert": "GILBERT (token drop)",
             "target_combo": "combo (GILBERT + regex)"}
    labels = CONDITIONS
    x = np.arange(len(labels))
    width = 0.27
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=150)
    for k, variant in enumerate(VARIANTS):
        per = summary["changes"][variant]["overall"]["per_label"]
        vals = [per[c]["lost_positive_rate_pct"] or 0 for c in labels]
        ax.bar(x + (k - 1) * width, vals, width - 0.03, color=colors[variant],
               label=names[variant], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9, color="#333")
    ax.set_ylabel("lost positive labels (% of originally positive)", color="#333")
    ax.set_title("CheXbert label preservation: positive -> not-positive after prior-reference "
                 f"removal (n={summary['rows']:,} reports)", fontsize=11, color="#111", loc="left")
    ax.grid(axis="y", color="#e4e4e0", zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#999")
    ax.spines["bottom"].set_color("#999")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--limit", type=int, default=0, help="debug: first N rows only")
    parser.add_argument("--max-batch-tokens", type=int, default=8192)
    args = parser.parse_args(argv)
    t0 = time.time()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    root = Path(args.root)
    out_dir = root / "experiments/experiment1/report_targets"
    frame = pd.read_csv(out_dir / "targets_v1.csv.gz",
                        usecols=["subject_id", "study_id", "split", "report_target_source",
                                 "target_original", "target_regex", "target_gilbert",
                                 "impression_original"])
    if args.limit:
        frame = frame.head(args.limit).copy()
    for col in ["target_original", "target_regex", "target_gilbert"]:
        frame[col] = frame[col].fillna("")
    frame["target_combo"] = frame["target_gilbert"].map(make_combo)
    print(f"rows {len(frame):,}; empty combo {int((frame.target_combo == '').sum())}", flush=True)

    # ---- CheXbert labelling (GPU)
    vram = VramMonitor(out_dir / "label_preservation_vram_log.csv", interval=20.0)
    vram.start()
    t_inf = time.time()
    labeler = CheXbertLabeler(max_batch_tokens=args.max_batch_tokens,
                              cache_path=out_dir / "chexbert_cache.npz")
    labeler.torch.cuda.reset_peak_memory_stats()
    impression = frame["impression_original"].fillna("")
    has_imp = impression.str.strip() != ""
    texts = pd.concat([frame[c] for c in ALL_TEXTS] + [impression[has_imp]]).tolist()
    uniq = list(dict.fromkeys(texts))
    print(f"unique texts to label {len(uniq):,}", flush=True)
    labeler.label(uniq, progress_every=50000)
    labels = {c: labeler.label(frame[c].tolist()) for c in ALL_TEXTS}
    imp_labels = labeler.label(impression[has_imp].tolist())

    # determinism / batch-composition invariance on a random sample
    rng = np.random.default_rng(SEED)
    sample_idx = rng.choice(len(uniq), size=min(3000, len(uniq)), replace=False)
    sample = [uniq[i] for i in sample_idx]
    ref = labeler.label(sample)
    again_sorted = labeler.label_uncached(sample)
    unsorted_small = []
    saved = labeler.max_batch_size
    labeler.max_batch_size = 7
    unsorted_small = labeler.label_uncached(sample, sort_by_length=False)
    labeler.max_batch_size = saved
    # tokenizer equivalence: fast vs CheXbert's slow tokenize()+encode_plus()
    from transformers import BertTokenizer
    slow = BertTokenizer.from_pretrained("bert-base-uncased")
    fast_ids = labeler.encode(sample)
    slow_ids = []
    for t in sample:
        toks = slow.tokenize(t)
        ids = slow.encode_plus(toks)["input_ids"] if toks else [slow.cls_token_id, slow.sep_token_id]
        if len(ids) > 512:
            ids = ids[:511] + [slow.sep_token_id]
        slow_ids.append(ids)
    determinism = {
        "sample_texts": len(sample),
        "rerun_same_batches_identical_pct": round(100 * float((ref == again_sorted).all(1).mean()), 3),
        "unsorted_batch7_vs_sorted_identical_pct": round(100 * float((ref == unsorted_small).all(1).mean()), 3),
        "fast_vs_slow_tokenizer_ids_identical_pct": round(100 * float(np.mean(
            [a == b for a, b in zip(fast_ids, slow_ids)])), 3),
    }
    torch_peak = {"max_memory_allocated_mib": round(labeler.torch.cuda.max_memory_allocated() / 2**20, 1),
                  "max_memory_reserved_mib": round(labeler.torch.cuda.max_memory_reserved() / 2**20, 1)}
    inference_s = round(time.time() - t_inf, 1)
    vram.stop()
    print(f"inference done {inference_s}s; determinism {determinism}", flush=True)

    # ---- sanity vs official CheXpert labels
    chexpert = pd.read_csv(root / "mimic-cxr-2.0.0-chexpert.csv/mimic-cxr-2.0.0-chexpert.csv")
    merged = frame[["subject_id", "study_id"]].reset_index().merge(
        chexpert, on=["subject_id", "study_id"], how="left", validate="one_to_one")
    merged = merged.set_index("index").loc[frame.index]
    in_official = merged[CONDITIONS].notna().any(axis=1).to_numpy()
    present = frame[["subject_id", "study_id"]].merge(
        chexpert[["subject_id", "study_id"]], how="left", indicator=True)["_merge"].eq("both").to_numpy()
    official = np.stack([merged[c].map(OFFICIAL_MAP).fillna(BLANK).astype(int).to_numpy()
                         for c in CONDITIONS], axis=1)
    sel = present & in_official
    imp_rows = has_imp.to_numpy()
    imp_full = np.zeros_like(labels["target_original"])
    imp_full[imp_rows] = imp_labels
    sel_imp = sel & imp_rows
    sanity = {
        "rows_in_official_chexpert_csv": int(present.sum()),
        "rows_with_any_official_label": int(sel.sum()),
        "rows_all_official_labels_blank": int((present & ~in_official).sum()),
        "note": ("Official MIMIC-CXR labels come from the CheXpert rule-based labeler run on the "
                 "impression section (else findings / last paragraph); target_original is "
                 "FINDINGS+IMPRESSION, so some disagreement is expected from the text "
                 "difference alone. Rows whose 14 official labels are all blank are excluded."),
        "chexbert_on_target_original": agreement_table(labels["target_original"][sel], official[sel]),
        "chexbert_on_impression_section": agreement_table(imp_full[sel_imp], official[sel_imp]),
    }
    print("sanity mean kappa (target_original) "
          f"{sanity['chexbert_on_target_original']['mean_pos_vs_not_kappa_14']}; "
          f"(impression) {sanity['chexbert_on_impression_section']['mean_pos_vs_not_kappa_14']}",
          flush=True)

    # ---- removed spans + temporal flags
    t_span = time.time()
    spans = {}
    for v in VARIANTS:
        rows = [removed_span(o, t) for o, t in zip(frame["target_original"], frame[v])]
        affected = pd.Series([r["affected"] for r in rows], index=frame.index)
        removed = pd.Series([r["removed_words"] for r in rows], index=frame.index)
        both = affected + " || " + removed
        spans[v] = {
            "affected": affected, "removed": removed,
            "temporal": both.map(lambda t: bool(TEMPORAL_CORE_ANY_RE.search(t))).to_numpy(),
            "resolution": affected.map(lambda t: bool(RESOLUTION_RE.search(t))).to_numpy(),
            "dangling": frame[v].map(has_dangling).to_numpy(),
            "verbless": np.array([has_new_verbless_fragment(o, t) for o, t in
                                  zip(frame["target_original"], frame[v])]),
        }
    orig_dangling = frame["target_original"].map(has_dangling).to_numpy()
    print(f"spans {time.time() - t_span:.0f}s", flush=True)

    # ---- change statistics
    groups = {"overall": np.ones(len(frame), bool)}
    for s in ["train", "val", "test"]:
        groups[f"split={s}"] = (frame["split"] == s).to_numpy()
    for src in sorted(frame["report_target_source"].unique()):
        groups[f"source={src}"] = (frame["report_target_source"] == src).to_numpy()
    for src in sorted(frame["report_target_source"].unique()):
        groups[f"test&source={src}"] = ((frame["split"] == "test") &
                                        (frame["report_target_source"] == src)).to_numpy()
    changes = {}
    for v in VARIANTS:
        changes[v] = {}
        for g, m in groups.items():
            changes[v][g] = change_stats(labels["target_original"][m], labels[v][m],
                                         spans[v]["temporal"][m], spans[v]["resolution"][m],
                                         spans[v]["dangling"][m], spans[v]["verbless"][m])

    # ---- residual temporal-term rates
    residual = {}
    for s, m in [("all", np.ones(len(frame), bool))] + [
            (s, (frame["split"] == s).to_numpy()) for s in ["train", "val", "test"]]:
        residual[s] = {c: temporal_rate(frame.loc[m, c]) for c in ALL_TEXTS}
    residual["combo_per_term_all_pct"] = {
        name: round(100 * float(frame["target_combo"].str.contains(pat, case=False, regex=True).mean()), 2)
        for name, pat in TEMPORAL_LEXICON_CORE.items()}

    # ---- trade-off table
    tradeoff = {}
    for v in VARIANTS:
        tradeoff[v] = {}
        for s, g in [("all", "overall"), ("test", "split=test")]:
            c = changes[v][g]
            tradeoff[v][s] = {
                "residual_core_temporal_rows_pct": residual[s][v],
                "reports_any_lost_positive_pct": c["reports_any_lost_positive_pct"],
                "reports_any_lost_positive_no_resolution_terms_pct":
                    c["reports_any_lost_positive_removed_span_no_resolution_terms_pct"],
                "pooled_lost_positive_rate_pct_13": c["pooled_lost_positive_rate_pct_13"],
                "reports_any_spurious_positive_pct": c["reports_any_spurious_positive_pct"],
                "reports_any_label_change_pct": c["reports_any_label_change_pct"],
            }
    tradeoff["target_original"] = {s: {"residual_core_temporal_rows_pct": residual[s]["target_original"]}
                                   for s in ["all", "test"]}

    # ---- flagged rows (local only)
    flag_rows = []
    for v in VARIANTS:
        o, t = labels["target_original"], labels[v]
        lost = (o == POSITIVE) & (t != POSITIVE)
        spur = (o != POSITIVE) & (t == POSITIVE)
        idx = np.where(lost[:, :13].any(1) | spur[:, :13].any(1))[0]
        for i in idx:
            r = frame.iloc[i]
            flag_rows.append({
                "subject_id": r.subject_id, "study_id": r.study_id, "split": r.split,
                "report_target_source": r.report_target_source, "variant": v,
                "flag_type": "lost_positive" if lost[i, :13].any() else "spurious_positive_only",
                "lost_labels": "|".join(CONDITIONS[j] for j in np.where(lost[i, :13])[0]),
                "lost_to": "|".join(f"{CONDITIONS[j]}:{['blank','pos','neg','unc'][t[i, j]]}"
                                    for j in np.where(lost[i, :13])[0]),
                "spurious_labels": "|".join(CONDITIONS[j] for j in np.where(spur[i])[0]),
                "removed_span_core_temporal": bool(spans[v]["temporal"][i]),
                "removed_span_resolution_terms": bool(spans[v]["resolution"][i]),
                "variant_has_dangling_fragment": bool(spans[v]["dangling"][i]),
                "variant_has_new_verbless_fragment": bool(spans[v]["verbless"][i]),
                "target_original": r.target_original, "target_variant": r[v],
                "affected_original_sentences": spans[v]["affected"].iloc[i],
                "removed_words": spans[v]["removed"].iloc[i],
            })
    flags = pd.DataFrame(flag_rows)
    flags.to_csv(out_dir / "label_preservation_flags.csv", index=False)

    # study-level labels (no text)
    lab_frame = frame[["subject_id", "study_id", "split", "report_target_source"]].copy()
    for c in ALL_TEXTS:
        for j, name in enumerate(CONDITIONS):
            lab_frame[f"{c}::{name}"] = labels[c][:, j]
    lab_frame.to_csv(out_dir / "label_preservation_labels.csv.gz", index=False)

    summary = {
        "status": "automated_label_preservation_check",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rows": int(len(frame)),
        "chexbert": labeler.info(),
        "class_encoding": "0 blank, 1 positive, 2 negative, 3 uncertain (No Finding: 0/1)",
        "determinism": determinism,
        "truncated_texts_over_512_tokens": labeler.n_truncated,
        "unique_texts_labelled": len(uniq),
        "variants": {
            "target_regex": "target_original minus COMPARISON_RE sentences",
            "target_gilbert": "GILBERT token removal (targets_v1)",
            "target_combo": "target_gilbert minus COMPARISON_RE sentences (cohort SENTENCE_SPLIT_RE)",
        },
        "combo_empty_rows": int((frame["target_combo"] == "").sum()),
        "combo_empty_rows_by_split": frame.loc[frame["target_combo"] == ""].groupby("split").size().to_dict(),
        "definitions": {
            "lost_positive": "CheXbert positive on target_original, not positive on the variant; rate = % of originally positive",
            "spurious_positive": "not positive on original, positive on variant; rate = % of originally not-positive",
            "reports_any_lost_positive_pct": "% of reports losing >=1 positive among the 13 non-'No Finding' labels",
            "removed_span": "original sentences not present verbatim in the variant (affected) plus words deleted by a word diff",
            "removed_span_core_temporal": "removed span matches the core temporal lexicon (targets_v1_summary.json)",
            "removed_span_resolution_terms": "affected original sentences match RESOLUTION_RE (resolved / improved / decreased / cleared / removed / less / smaller ...): candidate legitimate change-only statements",
            "resolution_re": RESOLUTION_RE.pattern,
            "residual_core_temporal_rows_pct": "% of rows whose text matches the core temporal lexicon",
            "dangling_fragment": "a sentence of the text ends in a function word (DANGLING_RE), e.g. a copula left after token removal",
            "dangling_re": DANGLING_RE.pattern,
            "new_verbless_fragment": "variant contains a sentence absent from the original, <=6 words, matching no PREDICATE_RE term (e.g. a noun phrase left after 'is unchanged' was removed)",
            "predicate_re": PREDICATE_RE.pattern,
        },
        "sanity_vs_official_chexpert": sanity,
        "changes": changes,
        "residual_temporal": residual,
        "tradeoff": tradeoff,
        "flags_file_rows": int(len(flags)),
        "flags_file_rows_by_variant_and_type": (
            {f"{a}|{b}": int(n) for (a, b), n in flags.groupby(["variant", "flag_type"]).size().items()}
            if len(flags) else {}),
        "dangling_fragment_rows_pct": {
            "target_original": round(100 * float(orig_dangling.mean()), 3),
            **{v: round(100 * float(spans[v]["dangling"].mean()), 3) for v in VARIANTS}},
        "vram": {"nvidia_smi": vram.peak(), "torch": torch_peak,
                 "note": "nvidia-smi values are whole-GPU (include display/other processes)"},
        "runtime_s": {"inference": inference_s, "total": round(time.time() - t0, 1)},
    }
    previous = out_dir / "label_preservation_summary.json"
    if labeler.n_forward_texts < len(uniq) and previous.exists():
        with open(previous) as handle:
            prev = json.load(handle)
        summary["full_inference_run"] = prev.get("full_inference_run") or {
            "created": prev.get("created"), "vram": prev.get("vram"), "runtime_s": prev.get("runtime_s"),
            "note": "labels for this run were served from chexbert_cache.npz; GPU figures are from the run that labelled all texts"}
    summary["n_texts_forwarded_this_run"] = labeler.n_forward_texts
    make_figure(summary, out_dir / "figures" / "label_preservation_loss_by_label.png")
    with open(out_dir / "label_preservation_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print(json.dumps({"tradeoff": tradeoff, "runtime_s": summary["runtime_s"],
                      "vram": summary["vram"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
