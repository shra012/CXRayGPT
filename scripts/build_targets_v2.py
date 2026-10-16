#!/usr/bin/env python3
"""Experiment 1: build and evaluate the candidate target ``target_gilbert_v2``.

v2 = GILBERT (targets_v1) + Rule 1 (fragment repair with sentence-level CheXbert
label preservation) + Rule 2 (phrase-level residual temporal removal). Rules are
specified in experiments/experiment1/report_targets/TARGET_RULES_v2.md and
implemented in scripts/target_v2_rules.py.

Pipeline:
1. Re-run GILBERT (pinned rajpurkarlab/gilbert, fp32, production word-level policy)
   per original sentence so every v1 output sentence is tied to its source sentence;
   the per-row reconstruction is checked against targets_v1 ``target_gilbert``.
2. Per unique original sentence s: g = GILBERT(s); c = phrase_clean(g);
   t = phrase_clean(s); CheXbert sentence labels for s, c, t (hash cache); decision
   by ``choose_sentence``.
3. Assemble rows; lateral-view sentences removed afterwards (as in v1); empty-row
   fallback chain.
4. Evaluation identical to Task D (scripts/label_preservation_check.py) for v2,
   alongside gilbert and combo; CheXbert vs official CheXpert (U-Zero,
   positive-vs-not) kappa for all variants.

PhysioNet DUA: aggregates only on console/summary; row-level text only in local
git-ignored files (targets_v2.csv.gz, label_preservation_flags_v2.csv).

Outputs (experiments/experiment1/report_targets/):
  targets_v2.csv.gz, checksums.sha256 (lines updated), targets_v2_vram_log.csv,
  label_preservation_flags_v2.csv, label_preservation_summary.json (new key
  ``v2``; earlier keys untouched), figures/label_preservation_v2.png,
  gilbert_sentence_cache.csv.gz (local GILBERT output per sentence, reused on rerun),
  v2_iterations/<tag>.json (aggregates of rule iterations, --iteration-tag)

Usage:
    HF_HUB_OFFLINE=1 python -I scripts/build_targets_v2.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from chexbert_label import CONDITIONS, POSITIVE, CheXbertLabeler  # noqa: E402
from label_preservation_check import (  # noqa: E402
    BLANK, OFFICIAL_MAP, RESOLUTION_RE, agreement_table, change_stats, has_dangling,
    has_new_verbless_fragment, make_combo, removed_span, split_sentences, temporal_rate,
)
from remove_priors_gilbert import (  # noqa: E402
    TEMPORAL_CORE_ANY_RE, TEMPORAL_LEXICON_CORE, GilbertTagger, VramMonitor, apply_sentence,
    load_model, remove_lateral_sentences, sha256_file, strip_terminal_period,
)
from target_v2_rules import (  # noqa: E402
    PHRASE_RULES, SAFE_RULES, choose_sentence, is_verbless_fragment, labels_ok, phrase_clean,
    rule_singletons,
)

SEED = 20261015
COMPARE = ["target_regex", "target_gilbert", "target_combo", "target_gilbert_v2"]


def _candidates(pair):
    s, g = pair
    c, applied_c = phrase_clean(g) if g else ("", [])
    return c, phrase_clean(s)[0], phrase_clean(s, only=SAFE_RULES)[0], applied_c


def _span_flags(pair):
    o, t = pair
    r = removed_span(o, t)
    both = r["affected"] + " || " + r["removed_words"]
    return (r["affected"], bool(TEMPORAL_CORE_ANY_RE.search(both)),
            bool(RESOLUTION_RE.search(r["affected"])), has_dangling(t),
            has_new_verbless_fragment(o, t), new_robust_fragment(o, t))


def new_robust_fragment(original: str, variant: str) -> bool:
    if original == variant:
        return False
    orig = set(split_sentences(original))
    return any(s not in orig and is_verbless_fragment(s) for s in split_sentences(variant))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gilbert-batch-tokens", type=int, default=16000)
    parser.add_argument("--policy", choices=["conservative", "positive_only"], default="conservative")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--report-repair-rounds", type=int, default=4,
                        help="Rule 3: max greedy single-sentence revert rounds per row (0 = off)")
    parser.add_argument("--repair-partial", type=int, default=1,
                        help="Rule 3 may use partially cleaned alternatives, not only the original")
    parser.add_argument("--iteration-tag", default="",
                        help="rule iteration: write aggregates only to v2_iterations/<tag>.json; "
                             "targets_v2.csv.gz / summary / checksums are not touched")
    parser.add_argument("--output-variant", default="",
                        help="final outputs under a suffix: targets_v2_<suffix>.csv.gz with column "
                             "target_gilbert_v2_<suffix>, summary key v2_<suffix> (e.g. valsel)")
    parser.add_argument("--splits", default="", help="replay: comma list of splits to keep (e.g. val,test)")
    parser.add_argument("--train-sample-frac", type=float, default=1.0,
                        help="replay: seeded subject-level sample of train rows")
    parser.add_argument("--rules-module", default="",
                        help="replay: path of an alternative rules module (earlier iteration)")
    parser.add_argument("--per-rule-fallback", type=int, default=1, help="Rule 1 step 7b on/off (iter0 = 0)")
    args = parser.parse_args(argv)
    rules_path = Path(args.rules_module) if args.rules_module else PROJECT_ROOT / "scripts/target_v2_rules.py"
    if args.rules_module:
        import importlib.util
        spec = importlib.util.spec_from_file_location("target_v2_rules_replay", rules_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        g = globals()
        for name in ["PHRASE_RULES", "SAFE_RULES", "choose_sentence", "is_verbless_fragment", "labels_ok",
                     "phrase_clean"]:
            g[name] = getattr(mod, name)
        g["rule_singletons"] = getattr(mod, "rule_singletons", None)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    t0 = time.time()
    timings: Dict[str, float] = {}
    root = Path(args.root)
    out_dir = root / "experiments/experiment1/report_targets"
    frame = pd.read_csv(out_dir / "targets_v1.csv.gz",
                        usecols=["subject_id", "study_id", "split", "report_target_source",
                                 "target_original", "target_regex", "target_gilbert"])
    if args.limit:
        frame = frame.head(args.limit).copy()
    if args.splits:
        keep = frame["split"].isin(args.splits.split(","))
        if args.train_sample_frac < 1.0:
            subj = np.sort(frame.loc[frame["split"] == "train", "subject_id"].unique())
            rng = np.random.default_rng(SEED)
            chosen = set(rng.choice(subj, size=int(round(args.train_sample_frac * len(subj))), replace=False))
            keep &= (frame["split"] != "train") | frame["subject_id"].isin(chosen)
        frame = frame[keep].copy()
    for col in ["target_original", "target_regex", "target_gilbert"]:
        frame[col] = frame[col].fillna("")
    frame["target_combo"] = frame["target_gilbert"].map(make_combo)
    row_sents = [split_sentences(t) for t in frame["target_original"]]
    unique: Dict[str, int] = {}
    for sents in row_sents:
        for s in sents:
            unique.setdefault(s, len(unique))
    sentences = list(unique)
    print(f"rows {len(frame):,}; unique original sentences {len(sentences):,}", flush=True)

    vram_path = (out_dir / "v2_iterations" / f"{args.iteration_tag}_vram_log.csv" if args.iteration_tag
                 else out_dir / f"targets_v2{('_' + args.output_variant) if args.output_variant else ''}_vram_log.csv")
    vram_path.parent.mkdir(exist_ok=True)
    vram = VramMonitor(vram_path, interval=5.0)
    vram.start()

    # ---- 1. GILBERT per sentence (local row-level cache: sentence -> output)
    t1 = time.time()
    g_cache_path = out_dir / "gilbert_sentence_cache.csv.gz"
    g_meta_path = out_dir / "gilbert_sentence_cache_meta.json"
    g_map: Dict[str, str] = {}
    meta = {"file_sha256": {}}
    if g_cache_path.exists() and g_meta_path.exists():
        meta = json.loads(g_meta_path.read_text())
        gc_frame = pd.read_csv(g_cache_path, keep_default_na=False, dtype=str)
        g_map = dict(zip(gc_frame["sentence"], gc_frame["gilbert"]))
        del gc_frame
    todo_g = [s for s in sentences if s not in g_map]
    if todo_g:
        tokenizer, model, meta = load_model(dtype="fp32")
        tagger = GilbertTagger(tokenizer, model, max_batch_tokens=args.gilbert_batch_tokens,
                               max_batch_size=256)
        tags = tagger.tag([strip_terminal_period(s)[0] for s in todo_g], progress_every=1)
        for s, t in zip(todo_g, tags):
            g_map[s] = apply_sentence(s, t)["output"]
        del tags, tagger, model
        gc.collect()
        torch.cuda.empty_cache()
        pd.DataFrame({"sentence": list(g_map), "gilbert": list(g_map.values())}).to_csv(
            g_cache_path, index=False)
        g_meta_path.write_text(json.dumps({"file_sha256": meta["file_sha256"], "dtype": "fp32",
                                           "n": len(g_map)}, indent=1))
    g_out = [g_map[s] for s in sentences]
    timings["gilbert_s"] = round(time.time() - t1, 1)
    timings["gilbert_sentences_forwarded"] = len(todo_g)
    recon = [remove_lateral_sentences(" ".join(g_out[unique[s]] for s in sents if g_out[unique[s]]))[0]
             for sents in row_sents]
    recon_match = float(np.mean([a == b for a, b in zip(recon, frame["target_gilbert"])]))
    print(f"gilbert {timings['gilbert_s']}s; v1 reconstruction match {100 * recon_match:.3f}%", flush=True)

    # ---- 2. candidates per unique sentence
    t2 = time.time()
    from multiprocessing import get_context
    with get_context("fork").Pool(args.workers) as pool:
        cand = pool.map(_candidates, zip(sentences, g_out), chunksize=2000)
    cleaned = [x[0] for x in cand]
    template = [x[1] for x in cand]
    safe = [x[2] for x in cand]
    rules_hit = Counter()
    for x in cand:
        rules_hit.update(x[3])
    del cand
    need = set()
    for s, c, tt, sf in zip(sentences, cleaned, template, safe):
        if c != s:
            need.add(s)
            for text in (c, tt, sf, g_out[unique[s]]):
                if text and text != s:
                    need.add(text)
    need_list = sorted(need)
    print(f"candidates {time.time() - t2:.0f}s; sentence texts to label {len(need_list):,}", flush=True)

    t3 = time.time()
    labeler = CheXbertLabeler(cache_path=out_dir / "chexbert_cache.npz")
    torch.cuda.reset_peak_memory_stats()
    sent_labels = labeler.label(need_list, progress_every=100000)
    lab = dict(zip(need_list, sent_labels))
    timings["chexbert_sentences_s"] = round(time.time() - t3, 1)

    decisions = [choose_sentence(s, g, c, tt, lab, TEMPORAL_CORE_ANY_RE, sf, policy=args.policy)
                 for s, g, c, tt, sf in zip(sentences, g_out, cleaned, template, safe)]

    def label_into(texts):
        new = sorted({t for t in texts if t and t not in lab})
        if new:
            for t, row in zip(new, labeler.label(new, progress_every=100000)):
                lab[t] = row
        return len(new)

    def n_temp(text):
        return len(TEMPORAL_CORE_ANY_RE.findall(text))

    # [iter1] per-rule fallback: sentences kept verbatim / partially cleaned because the
    # full phrase-clean changed their labels get the largest label-preserving subset of
    # individually label-preserving rules (TARGET_RULES_v2.md, Rule 1 step 7b).
    refine = [i for i, (txt, a) in enumerate(decisions)
              if a.startswith(("reverted_to_original", "partial_")) and TEMPORAL_CORE_ANY_RE.search(txt)
              ] if args.per_rule_fallback else []
    singles = {i: rule_singletons(sentences[i]) for i in refine}
    n_single = label_into(t for v in singles.values() for _, t in v)
    accepted = {}
    for i in refine:
        s0 = sentences[i]
        accepted[i] = [(nm, t) for nm, t in singles[i]
                       if labels_ok(lab[s0], lab[t], t) and n_temp(t) < n_temp(s0)
                       and not is_verbless_fragment(t)]
    combos = {i: phrase_clean(sentences[i], only={nm for nm, _ in acc})[0]
              for i, acc in accepted.items() if len(acc) > 1}
    n_combo = label_into(combos.values())
    refined = Counter()
    for i, acc in accepted.items():
        if not acc:
            continue
        s0 = sentences[i]
        options = ([(combos[i], "partial_rule_subset")] if i in combos else []) + \
            [(t, "partial_single_rule") for _, t in acc]
        valid = [(t, a) for t, a in options if t and t != s0 and labels_ok(lab[s0], lab[t], t)
                 and not is_verbless_fragment(t) and n_temp(t) < n_temp(s0)]
        if not valid:
            continue
        best = min(valid, key=lambda x: n_temp(x[0]))
        if n_temp(best[0]) < n_temp(decisions[i][0]):
            prev = decisions[i][1]
            decisions[i] = (best[0], best[1] + prev[prev.index(":"):] if ":" in prev else best[1])
            refined[prev.split(":")[0]] += 1
    timings["refine_candidates_labelled"] = n_single + n_combo
    action_unique = Counter(a for _, a in decisions)

    # ---- 3. assemble rows
    v2, flags = [], []
    for i, sents in enumerate(row_sents):
        outs, actions = [], Counter()
        for s in sents:
            text, action = decisions[unique[s]]
            actions[action.split(":")[0]] += 1
            if text:
                outs.append(text)
        joined, lateral_post = remove_lateral_sentences(" ".join(outs))
        fallback = ""
        if not joined and frame["target_original"].iat[i]:
            alt = " ".join(cleaned[unique[s]] for s in sents if cleaned[unique[s]])
            joined, _ = remove_lateral_sentences(alt)
            fallback = "phrase_cleaned_gilbert"
            if not joined:
                joined, fallback = frame["target_gilbert"].iat[i], "target_gilbert"
            if not joined:
                joined, fallback = frame["target_original"].iat[i], "target_original"
        v2.append(joined)
        flags.append({
            "v2_sentences_unchanged": actions["unchanged"],
            "v2_sentences_edited_label_preserved": actions["edited_label_preserved"],
            "v2_sentences_gilbert_without_phrase_rules": actions["gilbert_without_phrase_rules"],
            "v2_sentences_reverted_to_original": actions["reverted_to_original"],
            "v2_sentences_partial_fallback": sum(n for k, n in actions.items() if k.startswith("partial_")),
            "v2_sentences_repaired_from_original": actions["fragment_repaired_from_original"]
            + actions["label_changed_repaired_from_original"] + actions["restored_from_original"],
            "v2_sentences_fragment_kept": actions["fragment_kept_label_preserved"],
            "v2_sentences_fragment_dropped": actions["fragment_dropped"],
            "v2_sentences_dropped_temporal_only": actions["dropped_temporal_only"],
            "v2_lateral_removed_post": lateral_post,
            "v2_empty_fallback": fallback,
        })
    frame["target_gilbert_v2"] = v2
    flag_frame = pd.DataFrame(flags, index=frame.index)

    # ---- 3b. [iter2] Rule 3: report-level label repair (greedy single-sentence reverts)
    row_outs = [[decisions[unique[s]][0] for s in sents] for sents in row_sents]
    repair_reverts = np.zeros(len(frame), int)
    repair_status = [""] * len(frame)
    repair_stats: Dict[str, object] = {"rounds": args.report_repair_rounds}
    if args.report_repair_rounds:
        t3b = time.time()

        def assemble(outs):
            return remove_lateral_sentences(" ".join(o for o in outs if o))[0]

        def mismatch(o, c):
            o, c = o[:13], c[:13]
            return int(((o == POSITIVE) & (c != POSITIVE)).sum() + ((o != POSITIVE) & (c == POSITIVE)).sum())

        repair_kind = Counter()

        def repair_alternatives(s, current):
            """Replacements for one changed sentence: less aggressive cleanings first
            considered by temporal count, the original sentence always included."""
            u = unique[s]
            pool = [s, safe[u], template[u], g_out[u]] + (
                [t for _, t in rule_singletons(s)] if rule_singletons else [])
            if not args.repair_partial:
                pool = [s]
            out = []
            for t in pool:
                if t and t != current and t not in out and (t == s or not is_verbless_fragment(t)):
                    out.append(t)
            return out

        orig_lab = labeler.label(frame["target_original"].tolist(), progress_every=100000)
        cur_lab = labeler.label(v2, progress_every=100000)
        fb = flag_frame["v2_empty_fallback"].to_numpy()
        cur = {i: mismatch(orig_lab[i], cur_lab[i]) for i in range(len(frame)) if not fb[i]}
        active = [i for i, sc in cur.items() if sc > 0]
        repair_stats["rows_needing_repair"] = len(active)
        per_round = []
        for _ in range(args.report_repair_rounds):
            cands = []
            for i in active:
                for k, s in enumerate(row_sents[i]):
                    if row_outs[i][k] == s:
                        continue
                    for alt in repair_alternatives(s, row_outs[i][k]):
                        cands.append((i, k, alt, assemble(row_outs[i][:k] + [alt] + row_outs[i][k + 1:])))
            if not cands:
                break
            cand_lab = labeler.label([c[3] for c in cands], progress_every=100000)
            best = {}
            for (i, k, alt, text), lab_c in zip(cands, cand_lab):
                key = (mismatch(orig_lab[i], lab_c), n_temp(text), k)
                if i not in best or key < best[i][0]:
                    best[i] = (key, k, alt, text)
            nxt = []
            for i, (key, k, alt, text) in best.items():
                if key[0] < cur[i]:
                    repair_kind["original" if alt == row_sents[i][k] else "partial"] += 1
                    row_outs[i][k] = alt
                    v2[i] = text
                    cur[i] = key[0]
                    repair_reverts[i] += 1
                    if key[0] > 0:
                        nxt.append(i)
            per_round.append({"rows": len(active), "candidates": len(cands),
                              "improved": int(sum(1 for i, b in best.items() if b[0][0] < 999 and repair_reverts[i]))})
            active = nxt
        for i in range(len(frame)):
            if repair_reverts[i] or (i in cur and cur[i] > 0):
                repair_status[i] = "resolved" if cur.get(i, 0) == 0 else "unresolved"
        frame["target_gilbert_v2"] = v2
        repair_stats.update({"per_round": per_round, "replacement_kind": dict(repair_kind),
                             "partial_alternatives": bool(args.repair_partial),
                             "rows_reverted_any": int((repair_reverts > 0).sum()),
                             "sentences_reverted": int(repair_reverts.sum()),
                             "rows_resolved": int(sum(1 for x in repair_status if x == "resolved")),
                             "rows_unresolved": int(sum(1 for x in repair_status if x == "unresolved"))})
        timings["report_repair_s"] = round(time.time() - t3b, 1)
    flag_frame["v2_report_repair_reverts"] = repair_reverts
    flag_frame["v2_report_repair"] = repair_status

    # ---- 4. report-level CheXbert
    t4 = time.time()
    texts = pd.concat([frame[c] for c in ["target_original"] + COMPARE]).tolist()
    labeler.label(list(dict.fromkeys(texts)), progress_every=50000)
    labels = {c: labeler.label(frame[c].tolist()) for c in ["target_original"] + COMPARE}
    timings["chexbert_reports_s"] = round(time.time() - t4, 1)
    torch_peak = {"max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                  "max_memory_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1)}
    vram.stop()

    # ---- 5. evaluation (identical to Task D)
    t5 = time.time()
    spans = {}
    from multiprocessing import get_context
    with get_context("fork").Pool(args.workers) as pool:
        for v in COMPARE:
            rows = pool.map(_span_flags, zip(frame["target_original"], frame[v]), chunksize=1000)
            spans[v] = {
                "affected": pd.Series([r[0] for r in rows], index=frame.index),
                "temporal": np.array([r[1] for r in rows]),
                "resolution": np.array([r[2] for r in rows]),
                "dangling": np.array([r[3] for r in rows]),
                "verbless": np.array([r[4] for r in rows]),
                "verbless_robust": np.array([r[5] for r in rows]),
            }
    timings["spans_s"] = round(time.time() - t5, 1)
    groups = {"overall": np.ones(len(frame), bool)}
    for s in ["train", "val", "test"]:
        groups[f"split={s}"] = (frame["split"] == s).to_numpy()
    for src in sorted(frame["report_target_source"].unique()):
        groups[f"source={src}"] = (frame["report_target_source"] == src).to_numpy()
        groups[f"test&source={src}"] = ((frame["split"] == "test") &
                                        (frame["report_target_source"] == src)).to_numpy()
    changes = {v: {g: change_stats(labels["target_original"][m], labels[v][m], spans[v]["temporal"][m],
                                   spans[v]["resolution"][m], spans[v]["dangling"][m],
                                   spans[v]["verbless"][m])
                   for g, m in groups.items()} for v in COMPARE}
    for v in COMPARE:
        o_all, v_all = labels["target_original"][:, :13], labels[v][:, :13]
        spur_bn = ((o_all == BLANK) | (o_all == 2)) & (v_all == POSITIVE)
        upgrade = (o_all == 3) & (v_all == POSITIVE)
        for g, m in groups.items():
            changes[v][g]["reports_with_new_verbless_fragment_robust_pct"] = round(
                100 * float(spans[v]["verbless_robust"][m].mean()), 3)
            changes[v][g]["reports_any_spurious_from_blank_or_negative_pct"] = round(
                100 * float(spur_bn[m].any(1).mean()), 3)
            changes[v][g]["reports_any_uncertain_to_positive_pct"] = round(
                100 * float(upgrade[m].any(1).mean()), 3)
    split_masks = [("all", np.ones(len(frame), bool))] + [
        (s, (frame["split"] == s).to_numpy()) for s in ["train", "val", "test"]]
    residual = {s: {c: temporal_rate(frame.loc[m, c]) for c in ["target_original"] + COMPARE}
                for s, m in split_masks}
    residual["per_term_pct"] = {
        split: {c: {name: round(100 * float(frame.loc[m, c].str.contains(
            pat, case=False, regex=True).mean()), 2) for name, pat in TEMPORAL_LEXICON_CORE.items()}
            for c in ["target_original"] + COMPARE}
        for split, m in split_masks}
    comparison_terms = ["stable", "unchanged", "again", "redemonstrat*", "persist*", "interval",
                        "previous*", "prior", "compar*", "since"]
    change_terms = ["improv*", "worsen*", "decreas*", "increas*", "resolv*", "no longer", "new"]
    import re as _re
    cmp_re = _re.compile("|".join(TEMPORAL_LEXICON_CORE[t] for t in comparison_terms), _re.I)
    chg_re = _re.compile("|".join(TEMPORAL_LEXICON_CORE[t] for t in change_terms), _re.I)
    residual["by_term_group"] = {
        "comparison_terms": comparison_terms, "change_direction_terms": change_terms,
        **{split: {c: {"any_comparison_term_pct": round(100 * float(frame.loc[m, c].map(
            lambda x: bool(cmp_re.search(x))).mean()), 2),
            "only_change_direction_terms_pct": round(100 * float(frame.loc[m, c].map(
                lambda x: bool(chg_re.search(x)) and not cmp_re.search(x)).mean()), 2)}
            for c in ["target_original"] + COMPARE} for split, m in split_masks}}
    empties = {v: {s: int((frame.loc[m, v].str.strip() == "").sum()) for s, m in split_masks}
               for v in ["target_original"] + COMPARE}

    # official CheXpert (U-Zero: uncertain and blank -> not positive)
    chexpert = pd.read_csv(root / "mimic-cxr-2.0.0-chexpert.csv/mimic-cxr-2.0.0-chexpert.csv")
    merged = frame[["subject_id", "study_id"]].merge(chexpert, on=["subject_id", "study_id"],
                                                     how="left", validate="one_to_one")
    official = np.stack([merged[c].map(OFFICIAL_MAP).fillna(BLANK).astype(int).to_numpy()
                         for c in CONDITIONS], axis=1)
    sel = merged[CONDITIONS].notna().any(axis=1).to_numpy()
    sel_test = sel & (frame["split"] == "test").to_numpy()
    official_kappa = {}
    for v in ["target_original"] + COMPARE:
        full = agreement_table(labels[v][sel], official[sel])
        test = agreement_table(labels[v][sel_test], official[sel_test])
        official_kappa[v] = {
            "all": {"rows": int(sel.sum()), "mean_kappa_14": full["mean_pos_vs_not_kappa_14"],
                    "median_kappa_14": full["median_pos_vs_not_kappa_14"],
                    "mean_agreement_pct_14": full["mean_pos_vs_not_agreement_pct_14"],
                    "per_label_kappa": {k: x["pos_vs_not_kappa"] for k, x in full["per_label"].items()}},
            "test": {"rows": int(sel_test.sum()), "mean_kappa_14": test["mean_pos_vs_not_kappa_14"],
                     "median_kappa_14": test["median_pos_vs_not_kappa_14"]},
        }

    tradeoff = {}
    for v in COMPARE:
        tradeoff[v] = {}
        for s, g in [("all", "overall"), ("train", "split=train"), ("val", "split=val"), ("test", "split=test")]:
            if changes[v][g]["rows"] == 0:
                continue
            c = changes[v][g]
            tradeoff[v][s] = {
                "residual_core_temporal_rows_pct": residual[s][v],
                "residual_comparison_term_rows_pct": residual["by_term_group"][s][v]["any_comparison_term_pct"],
                "reports_any_lost_positive_pct": c["reports_any_lost_positive_pct"],
                "reports_any_lost_positive_no_resolution_terms_pct":
                    c["reports_any_lost_positive_removed_span_no_resolution_terms_pct"],
                "pooled_lost_positive_rate_pct_13": c["pooled_lost_positive_rate_pct_13"],
                "reports_any_spurious_positive_pct": c["reports_any_spurious_positive_pct"],
                "reports_any_spurious_from_blank_or_negative_pct": c["reports_any_spurious_from_blank_or_negative_pct"],
                "reports_any_uncertain_to_positive_pct": c["reports_any_uncertain_to_positive_pct"],
                "reports_any_uncertain_change_pct": c["reports_any_uncertain_change_pct"],
                "reports_any_label_change_pct": c["reports_any_label_change_pct"],
                "reports_with_new_verbless_fragment_pct": c["reports_with_new_verbless_fragment_pct"],
                "reports_with_new_verbless_fragment_robust_pct":
                    c["reports_with_new_verbless_fragment_robust_pct"],
                "empty_rows": empties[v][s],
            }
    acceptance_by_split = {
        sp: {"residual_temporal_le_25": x["residual_core_temporal_rows_pct"] <= 25.0,
             "lost_positive_reports_le_6": x["reports_any_lost_positive_pct"] <= 6.0,
             "spurious_reports_le_8": x["reports_any_spurious_positive_pct"] <= 8.0,
             "empties_zero": x["empty_rows"] == 0}
        for sp, x in tradeoff["target_gilbert_v2"].items()}
    acceptance = ({"residual_temporal_test_le_25": acceptance_by_split["test"]["residual_temporal_le_25"],
                   "lost_positive_reports_test_le_6": acceptance_by_split["test"]["lost_positive_reports_le_6"],
                   "spurious_reports_test_le_8": acceptance_by_split["test"]["spurious_reports_le_8"],
                   "empties_zero": empties["target_gilbert_v2"]["all"] == 0}
                  if "test" in acceptance_by_split else {})

    # ---- 6. local outputs (row-level text: local, git-ignored files only)
    v2_has_temporal = frame["target_gilbert_v2"].map(lambda t: bool(TEMPORAL_CORE_ANY_RE.search(t)))
    out = frame[["subject_id", "study_id", "split", "report_target_source", "target_gilbert_v2"]].copy()
    out = pd.concat([out, flag_frame], axis=1)
    out["v2_has_core_temporal"] = v2_has_temporal.to_numpy()
    out["v2_new_verbless_fragment"] = spans["target_gilbert_v2"]["verbless_robust"]
    out["v2_empty"] = out["target_gilbert_v2"].str.strip() == ""
    o, t = labels["target_original"], labels["target_gilbert_v2"]
    lost = (o == POSITIVE) & (t != POSITIVE)
    spur = (o != POSITIVE) & (t == POSITIVE)
    out["v2_lost_positive_labels"] = ["|".join(CONDITIONS[j] for j in np.where(r[:13])[0]) for r in lost]
    out["v2_spurious_positive_labels"] = ["|".join(CONDITIONS[j] for j in np.where(r[:13])[0]) for r in spur]
    flagged = out[(out["v2_lost_positive_labels"] != "") | (out["v2_spurious_positive_labels"] != "")].copy()
    flagged.insert(4, "target_original", frame.loc[flagged.index, "target_original"])
    flagged["affected_original_sentences"] = spans["target_gilbert_v2"]["affected"][flagged.index]
    if args.iteration_tag:
        it_dir = out_dir / "v2_iterations"
        it_dir.mkdir(exist_ok=True)
        flagged.to_csv(it_dir / f"{args.iteration_tag}_flags.csv", index=False)
        pd.DataFrame({"sentence": sentences, "gilbert": g_out, "cleaned": cleaned, "template": template,
                      "output": [d[0] for d in decisions], "action": [d[1] for d in decisions]}).to_csv(
            it_dir / f"{args.iteration_tag}_decisions.csv.gz", index=False)
        targets_path = None
    else:
        sfx = ("_" + args.output_variant) if args.output_variant else ""
        targets_path = out_dir / f"targets_v2{sfx}.csv.gz"
        out.rename(columns={"target_gilbert_v2": f"target_gilbert_v2{sfx}"}).to_csv(targets_path, index=False)
        flagged.to_csv(out_dir / f"label_preservation_flags_v2{sfx}.csv", index=False)

    block = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rows": int(len(frame)),
        "rules_doc": "experiments/experiment1/report_targets/TARGET_RULES_v2.md",
        "rules_module": "scripts/target_v2_rules.py",
        "rules_module_sha256": sha256_file(rules_path),
        "replay": {"splits": args.splits, "train_sample_frac": args.train_sample_frac,
                   "rules_module": str(rules_path.name), "per_rule_fallback": args.per_rule_fallback,
                   "report_repair_rounds": args.report_repair_rounds, "repair_partial": args.repair_partial},
        "phrase_rules_order": [n for n, _, _ in PHRASE_RULES],
        "gilbert": {"model": "rajpurkarlab/gilbert", "file_sha256": meta["file_sha256"].get("pytorch_model.bin"),
                    "dtype": "fp32", "v1_reconstruction_match_pct": round(100 * recon_match, 4)},
        "chexbert_sha256": labeler.weights_sha256,
        "unique_original_sentences": len(sentences),
        "sentence_texts_labelled": len(need_list),
        "policy": args.policy,
        "phrase_rule_hits_unique_sentences": dict(rules_hit.most_common()),
        "sentence_actions_unique": dict(action_unique.most_common()),
        "per_rule_fallback_refined_from": dict(refined),
        "report_repair": repair_stats,
        "sentence_actions_rows_total": {k: int(flag_frame[k].sum()) for k in flag_frame.columns
                                        if k.startswith("v2_sentences") or k == "v2_lateral_removed_post"},
        "rows_with_any": {k: int((flag_frame[k] > 0).sum()) for k in flag_frame.columns
                          if k.startswith("v2_sentences_") and k != "v2_sentences_unchanged"},
        "empty_fallback_rows": {k: int(v) for k, v in flag_frame["v2_empty_fallback"].value_counts().items() if k},
        "empty_rows": empties,
        "tradeoff": tradeoff,
        "acceptance_targets": {"targets": {"residual_temporal_test_pct": "<= ~25", "lost_positive_reports_test_pct": "<= ~6",
                                           "spurious_reports_test_pct": "<= ~8", "empties": "~0"},
                               "met": acceptance},
        "residual_temporal": residual,
        "official_chexpert_uzero_kappa": official_kappa,
        "changes": changes,
        "vram": {"nvidia_smi_5s": vram.peak(), "torch": torch_peak,
                 "note": "nvidia-smi values are whole-GPU (include display/other processes)"},
        "runtime_s": {**timings, "total": round(time.time() - t0, 1)},
        "outputs_sha256": {targets_path.name: sha256_file(targets_path)} if targets_path else {},
        "output_variant": args.output_variant,
    }
    if args.limit or args.iteration_tag:
        brief = {"tag": args.iteration_tag, "limit": args.limit, "created": block["created"],
                 "rules_module_sha256": block["rules_module_sha256"], "tradeoff": tradeoff,
                 "acceptance": acceptance, "actions": block["sentence_actions_unique"],
                 "phrase_rule_hits": block["phrase_rule_hits_unique_sentences"],
                 "report_repair": repair_stats, "refined_from": dict(refined),
                 "acceptance_by_split": acceptance_by_split, "replay": block["replay"],
                 "per_term_by_split": {sp: residual["per_term_pct"][sp]["target_gilbert_v2"]
                                       for sp in tradeoff["target_gilbert_v2"]},
                 "per_label_by_split": {sp: {k: {m: x[m] for m in ("lost_positive", "lost_positive_rate_pct",
                                                                   "spurious_positive")}
                                             for k, x in changes["target_gilbert_v2"][g]["per_label"].items()}
                                        for sp, g in [("train", "split=train"), ("val", "split=val"),
                                                      ("test", "split=test")]
                                        if changes["target_gilbert_v2"][g]["rows"]},
                 "per_term_test": residual["per_term_pct"]["test"]["target_gilbert_v2"]
                 if "test" in tradeoff["target_gilbert_v2"] else None,
                 "per_label_test": None if "test" not in tradeoff["target_gilbert_v2"] else {k: {m: x[m] for m in ("lost_positive", "lost_positive_rate_pct",
                                                          "spurious_positive")}
                                    for k, x in changes["target_gilbert_v2"]["split=test"]["per_label"].items()},
                 "runtime_s": block["runtime_s"], "vram": block["vram"]}
        if args.iteration_tag:
            (out_dir / "v2_iterations" / f"{args.iteration_tag}.json").write_text(json.dumps(brief, indent=1))
        print(json.dumps({"acceptance_by_split": acceptance_by_split}, indent=1))
        return 0
    summary_path = out_dir / "label_preservation_summary.json"
    with open(summary_path) as handle:
        summary = json.load(handle)
    summary.pop("target_gilbert_v2", None)
    summary["v2" + sfx] = block
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    make_figure(block, out_dir / "figures" / f"label_preservation_v2{sfx}.png")
    update_checksums(out_dir / "checksums.sha256", root, out_dir,
                     [f"targets_v2{sfx}.csv.gz", "label_preservation_summary.json", f"targets_v2{sfx}_vram_log.csv",
                      "TARGET_RULES_v2.md", f"figures/label_preservation_v2{sfx}.png"],
                     ["scripts/target_v2_rules.py", "scripts/build_targets_v2.py", "scripts/chexbert_label.py"])
    print(json.dumps({"tradeoff": tradeoff, "acceptance": acceptance,
                      "actions": block["sentence_actions_unique"],
                      "recon_match_pct": block["gilbert"]["v1_reconstruction_match_pct"],
                      "official_kappa_mean": {k: v["all"]["mean_kappa_14"] for k, v in official_kappa.items()},
                      "runtime_s": block["runtime_s"], "vram": block["vram"]}, indent=1))
    return 0


def update_checksums(path: Path, root: Path, out_dir: Path, local: List[str], repo: List[str]):
    """Append/replace lines '<sha256>  <name>' in checksums.sha256 (other lines kept)."""
    lines = path.read_text().splitlines() if path.exists() else []
    entries = {**{n: out_dir / n for n in local}, **{"../../../" + r: root / r for r in repo}}
    keep = [ln for ln in lines if ln.split("  ", 1)[-1] not in entries]
    for name, p in entries.items():
        if p.exists():
            keep.append(f"{sha256_file(p)}  {name}")
    path.write_text("\n".join(keep) + "\n")

def make_figure(block: Dict[str, object], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"target_regex": "#8c8c8c", "target_gilbert": "#eb6834", "target_combo": "#1baf7a",
              "target_gilbert_v2": "#2a78d6"}
    names = {"target_regex": "regex", "target_gilbert": "GILBERT (v1)", "target_combo": "combo",
             "target_gilbert_v2": "GILBERT v2"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    x = np.arange(len(CONDITIONS))
    w = 0.2
    for ax, key, title in [(axes[0], "lost_positive_rate_pct", "lost positives (% of originally positive)"),
                           (axes[1], "spurious_positive_per_1000_reports", "spurious positives per 1,000 reports")]:
        for k, v in enumerate(COMPARE):
            per = block["changes"][v]["overall"]["per_label"]
            ax.bar(x + (k - 1.5) * w, [per[c][key] or 0 for c in CONDITIONS], w - 0.03,
                   color=colors[v], label=names[v], zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(CONDITIONS, rotation=40, ha="right", fontsize=8, color="#333")
        ax.set_title(title, fontsize=10, loc="left", color="#111")
        ax.grid(axis="y", color="#e4e4e0", zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"CheXbert label preservation vs target_original (n={block['rows']:,})", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
