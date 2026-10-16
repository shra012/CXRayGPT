#!/usr/bin/env python3
"""Experiment 1, Task C: characterise studies whose 14 official CheXpert labels are all blank.

Population: rows of report_targets/targets_v1.csv.gz whose (subject_id, study_id)
row in mimic-cxr-2.0.0-chexpert.csv has all 14 labels blank (NaN). Rows absent
from the CheXpert csv are counted separately.

Each report is classified with a transparent regex lexicon (see the *_RULES /
*_RE constants) using the extracted target and the FULL original report (all
sections; INDICATION/HISTORY/COMPARISON/EXAMINATION bodies are excluded from the
normal/technical search so clinical questions such as "eval for pneumonia" or
outside-hospital history do not count). Categories, in priority order:

  c_nondiagnostic  strong non-diagnostic/administrative statement anywhere outside
                   INDICATION/HISTORY ("see separate report", outside films, wrong body
                   part, no report, uninterpretable, ...)
  a_normal         explicit normal statement in the target (negation/exception guarded)
  b_devices_only   every target sentence is a device/line/tube statement or filler
                   (view description, notification), with >=1 device sentence
  a_normal         explicit normal statement elsewhere in the report (rule prefixed
                   "full_report:")
  c_technical      every target sentence is a technical-limitation / device / filler
                   statement, with >=1 technical sentence
  d_other          anything else; sub-rule names the first matching non-CheXpert
                   observation keyword (low lung volumes, degenerative, ...) or
                   "unclassified"

Negation scope: a normal-statement match is rejected if, within the same sentence,
the preceding text contains a negator/hedge (not, cannot, unable, difficult,
without, question, rule out, evaluate, if, whether, '?') or the remainder contains
an exception clause (except, other than, aside from, apart from, but, however,
although, save for).

CheXbert (scripts/chexbert_label.py) is run on the full report text (whitespace
normalised, truncated at 512 tokens as CheXbert does) and on target_original.

PhysioNet DUA: console/summary = aggregates only; row-level text goes only to
local git-ignored CSVs under experiments/experiment1/label_audit/.

Outputs (experiments/experiment1/label_audit/):
  all_blank_characterisation.csv, all_blank_summary.json,
  all_blank_examples_for_user.csv, all_blank_vram_log.csv

Usage:
    HF_HUB_OFFLINE=1 python -I scripts/characterise_all_blank.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from CXRayGPT1.cohort import SENTENCE_SPLIT_RE, _read_original_report  # noqa: E402
from chexbert_label import (  # noqa: E402
    CONDITIONS, NEGATIVE, POSITIVE, UNCERTAIN, CheXbertLabeler, normalise,
)
from remove_priors_gilbert import VramMonitor, section_bodies  # noqa: E402

SEED = 20261015
EXCLUDED_FOR_NORMAL = {"indication", "history", "comparison", "examination"}
EXCLUDED_FOR_NONDIAG = {"indication", "history"}

_I = re.IGNORECASE
_MODS = (r"(?:acute|active|significant|definite|focal|major|gross|obvious|other|"
         r"radiographic(?:ally)?|evident|appreciable|visible|superimposed|detectable|"
         r"convincing|apparent|discrete|acute\s+or\s+chronic)")
_ORGAN = (r"(?:cardio-?pulmonary|intra-?thoracic|thoracic|chest|pulmonary|lung|cardiac|"
          r"osseous|parenchymal|pleural|mediastinal)")
NORMAL_RULES: List[Tuple[str, re.Pattern]] = [
    ("no_acute_process", re.compile(
        r"\bno\b(?:\s+(?:evidence|signs?|radiographic\s+evidence|findings?)\s+(?:of|for|to\s+suggest))?"
        r"(?:\s+(?:an?|any))?(?:\s+" + _MODS + r")*(?:\s+" + _ORGAN + r")?"
        r"(?:\s+or\s+" + _ORGAN + r")?\s+(?:process(?:es)?|abnormalit(?:y|ies)|disease|pathology)\b", _I)),
    ("no_acute_findings", re.compile(
        r"\bno\b(?:\s+(?:an?|any))?(?:\s+" + _MODS + r")+(?:\s+" + _ORGAN + r")?"
        r"\s+(?:findings?|changes?|complications?|injur(?:y|ies)|issues?)\b"
        r"|\bno\s+" + _ORGAN + r"\s+(?:findings?|complications?|injur(?:y|ies))\b"
        r"|\bnothing\s+acute\b", _I)),
    ("lungs_clear", re.compile(
        r"\b(?:lungs?|lung\s+fields?|lung\s+parenchyma|lung\s+bases)\b[^.;:]{0,40}?"
        r"\b(?:clear|normal|unremarkable|well[-\s]aerated)\b|\bclear\s+lungs?\b", _I)),
    ("normal_study", re.compile(
        r"\b(?:normal|unremarkable|negative)\s+(?:\w+\s+){0,2}?(?:chest|study|radiographs?|"
        r"x-?rays?|exam(?:ination)?|films?|cxr|radiography|frontal\s+view)\b"
        r"|\b(?:chest|study|radiographs?|exam(?:ination)?|films?|cxr|x-?rays?)\s+"
        r"(?:is|was|are|appears?|looks?|remains?)?\s*(?:essentially\s+|otherwise\s+|entirely\s+|"
        r"completely\s+|grossly\s+)?(?:normal|unremarkable|negative|within\s+normal\s+limits)\b"
        r"|\bwithin\s+normal\s+limits\b"
        r"|^\W*(?:essentially\s+)?(?:normal|unremarkable|negative)(?:\s+(?:study|exam|chest))?\W*$", _I)),
    ("normal_structures", re.compile(
        r"\b(?:heart|cardiac|cardiomediastinal|mediastinal|hilar|mediastinum)\b[^.;:]{0,40}?"
        r"\b(?:normal|unremarkable|within\s+normal\s+limits)\b", _I)),
]
# NORMAL_RULES are tried in order (global statements first; normal_structures is an
# organ-level statement such as "heart size is normal" and is the weakest rule).
NEG_GUARD_RE = re.compile(
    r"\b(?:not|cannot|can\s*not|can't|unable|difficult|without|nor|question(?:able)?|"
    r"r/o|rule\s+out|evaluate|eval|assess(?:ment)?\s+for|if|whether|limited\s+assessment)\b|\?", _I)
EXCEPTION_RE = re.compile(
    r"\b(?:except|other\s+than|aside\s+from|apart\s+from|but|however|although|save\s+for)\b", _I)

DEVICE_RE = re.compile(
    r"\b(?:(?:endo)?tracheal\s+tube|et\s+tube|ett|tracheostomy|trach|(?:naso|oro)gastric|"
    r"ng\s*tube|og\s*tube|ngt|ogt|enteric\s+tube|feeding\s+tube|dobhoff|picc|"
    r"central\s+(?:venous\s+)?(?:line|catheter)|catheters?|lines?|port-?a-?cath|port|"
    r"pacemaker|pacer|icd|aicd|defibrillator|leads?|pacing\s+wires?|wires?|electrodes?|"
    r"swan(?:-ganz)?|chest\s+tubes?|pigtail|drains?|stents?|clips?|staples?|sutures?|"
    r"sternotomy|cabg|valve\s+(?:replacement|prosthesis)|prosthe\w+|hardware|screws?|"
    r"plates?|rods?|coils?|filter|lvad|iabp|intra-?aortic\s+balloon|balloon\s+pump|impella|"
    r"ecmo|cannula\w*|tubes?|devices?|monitoring|loop\s+recorder|esophageal\s+(?:probe|"
    r"temperature\s+probe)|tip)\b", _I)
FILLER_WORD_RE = re.compile(
    r"^(?:portable|single|frontal|upright|semi-?upright|erect|supine|semi-?erect|ap|pa|"
    r"lateral|views?|chest|radiographs?|images?|of|the|and|was|were|is|are|obtained|"
    r"provided|submitted|performed|at|bedside|a|an|one|two|film|study|exam|examination|"
    r"x-?ray|cxr|with|patient|in|position|sitting|time|hours?|am|pm|on|_+|\d+|[^\w]+)$", _I)
NOTIFY_RE = re.compile(
    r"\b(?:notified|discussed|communicated|telephone(?:d)?|paged|called|informed|conveyed|"
    r"relayed|e-?mailed|findings\s+were|by\s+dr|dr\.?|nurse|rn|as\s+above|see\s+above|"
    r"none|n/a)\b", _I)
TECHNICAL_RE = re.compile(
    r"\b(?:rotat(?:ed|ion)|limited|suboptimal|sub-?optimal|under-?penetrat\w*|"
    r"over-?penetrat\w*|under-?exposed|over-?exposed|motion|blur\w*|"
    r"poor(?:ly)?\s+(?:inspirat\w*|penetrat\w*|position\w*|inspiratory|quality|technique)|"
    r"inspiratory\s+effort|lordotic|positioning|oblique(?:ly)?|cut\s+off|excluded\s+from|"
    r"not\s+(?:included|imaged|visualized)|partially\s+(?:imaged|visualized|excluded)|"
    r"obscur\w*|overlying\s+(?:soft\s+tissue|arm|chin|hand|material)|artifacts?|"
    r"technically|incomplete|degraded)\b", _I)
NONDIAG_RE = re.compile(
    r"\b(?:see\s+(?:the\s+)?(?:separate|dedicated|subsequent|accompanying|attached|official|"
    r"full|ct|chest\s+ct|cta|report)|please\s+(?:see|refer)|refer\s+to\s+(?:the\s+)?"
    r"(?:separate|dedicated|full|official|ct|report|attending|final)|reported\s+separately|"
    r"dictated\s+(?:separately|under|elsewhere)|separate(?:ly)?\s+(?:dictated|reported)|"
    r"(?:no|without)\s+(?:dictated\s+|formal\s+|radiology\s+)?report|report\s+(?:to\s+follow|"
    r"not\s+available|pending)|wrong\s+(?:patient|study|exam\w*|body\s+part|side)|"
    r"not\s+(?:a\s+)?chest|(?:outside|external|foreign|osh)\s+(?:hospital\s+)?(?:films?|"
    r"stud(?:y|ies)|images?|exam\w*|institution)|uninterpretable|non-?interpretable|"
    r"non-?diagnostic|in\s+error|erroneous(?:ly)?|duplicate|cancel+ed|no\s+images?|"
    r"images?\s+(?:not|un)available|(?:abdom\w+|kub|pelvi\w+|spine|knee|hip|hand|wrist|ankle|"
    r"foot|shoulder|skull|sinus)\s+(?:radiograph|films?|x-?rays?|views?|series|study|exam\w*)|"
    r"(?:radiograph|films?|x-?rays?|views?|series|study|exam\w*)\s+of\s+the\s+(?:abdomen|pelvis|"
    r"spine|knee|hip|hand|wrist|ankle|foot|shoulder|skull)|teaching\s+file|for\s+(?:the\s+)?record)\b",
    _I)
OTHER_OBS_RULES: List[Tuple[str, re.Pattern]] = [
    ("low_lung_volumes", re.compile(r"\blow\s+(?:lung\s+)?volumes?\b|\bpoor\s+inspiration\b", _I)),
    ("hyperinflation_copd", re.compile(r"\bhyper-?(?:inflat|expan)\w*|\bemphysema\w*|\bcopd\b|\bflattened\s+diaphragm", _I)),
    ("degenerative_skeletal", re.compile(r"\bdegenerative|\bspondyl\w*|\bscoliosis|\bkyphos\w*|\bosteopen\w*|\bosteophyt\w*|\bspine\b|\bvertebra\w*|\bdish\b|\barthrit\w*", _I)),
    ("calcification_granuloma", re.compile(r"\bcalcifi\w*|\bgranulom\w*", _I)),
    ("aorta_vascular", re.compile(r"\baort\w*|\btortu\w*|\bvascular\b|\bhila\w*|\bpulmonary\s+arter\w*", _I)),
    ("diaphragm", re.compile(r"\bhemidiaphragm|\bdiaphragm\w*", _I)),
    ("scarring_chronic", re.compile(r"\bscar\w*|\bfibros\w*|\bfibrotic|\bchronic\b|\bbronchiectas\w*|\binterstitial", _I)),
    ("hernia_abdomen", re.compile(r"\bhernia\w*|\bbowel\b|\bgas\b|\bfree\s+air|\bsubdiaphragm\w*|\bstomach|\bcolon", _I)),
    ("nodule_mass", re.compile(r"\bnodul\w*|\bmass\w*|\bopacit\w*|\blesion", _I)),
    ("postsurgical", re.compile(r"\bpost-?(?:surgical|operative)|\bsurgical|\bresect\w*|\blobectomy|\bpneumonectomy|\bmastectomy", _I)),
    ("soft_tissue_other", re.compile(r"\bsoft\s+tissue|\bbreast|\bthyroid|\bgoiter|\bskin\s+fold", _I)),
]


NONDIAG_GROUPS: List[Tuple[str, re.Pattern]] = [
    ("refer_elsewhere", re.compile(r"see|refer|separate|dictated|reported\s+separately", _I)),
    ("no_report", re.compile(r"report", _I)),
    ("outside_study", re.compile(r"outside|external|foreign|osh", _I)),
    ("wrong_patient_or_body_part", re.compile(r"wrong|not\s+(?:a\s+)?chest|abdom|kub|pelvi|spine|knee|hip|hand|"
                                              r"wrist|ankle|foot|shoulder|skull|sinus", _I)),
    ("uninterpretable_or_nondiagnostic", re.compile(r"interpretable|diagnostic", _I)),
    ("error_duplicate_cancelled", re.compile(r"error|erroneous|duplicate|cancel", _I)),
    ("no_images", re.compile(r"images?", _I)),
]


def nondiag_group(phrase: str) -> str:
    for name, rx in NONDIAG_GROUPS:
        if rx.search(phrase):
            return name
    return "other"


RECOMMEND_RE = re.compile(r"\b(?:recommend\w*|follow-?up|ct\b|consider\w*|correlat\w*)", _I)


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(str(text or "")) if s.strip()]


def normal_match(text: str) -> Optional[str]:
    """First NORMAL_RULES rule (in rule priority order) with an unguarded match."""
    sentences = split_sentences(text)
    for name, rx in NORMAL_RULES:
        for sentence in sentences:
            for m in rx.finditer(sentence):
                before = sentence[max(0, m.start() - 60): m.start()]
                after = sentence[m.end():]
                if NEG_GUARD_RE.search(before) or EXCEPTION_RE.search(after):
                    continue
                return name
    return None


def is_filler(sentence: str) -> bool:
    words = re.findall(r"[A-Za-z0-9_\-/]+", sentence)
    return (not words or all(FILLER_WORD_RE.match(w) for w in words)
            or bool(NOTIFY_RE.search(sentence)))


def section_texts(report: str) -> Tuple[str, str]:
    """(interpretive text for normal/technical search, context text for non-diagnostic search)."""
    bodies = section_bodies(report)
    if not bodies:
        whole = re.sub(r"\s+", " ", report).strip()
        return whole, whole
    interp = " ".join(b for n, b in bodies.items() if n not in EXCLUDED_FOR_NORMAL)
    context = " ".join(b for n, b in bodies.items() if n not in EXCLUDED_FOR_NONDIAG)
    return interp, context


def classify(target: str, report: str) -> Dict[str, object]:
    interp, context = section_texts(report)
    sentences = split_sentences(target)
    dev = [bool(DEVICE_RE.search(s)) for s in sentences]
    tech = [bool(TECHNICAL_RE.search(s)) for s in sentences]
    fill = [is_filler(s) for s in sentences]
    nondiag_t, nondiag_r = NONDIAG_RE.search(target), NONDIAG_RE.search(context)
    normal_t, normal_r = normal_match(target), normal_match(interp)
    flags = {
        "has_nondiagnostic": bool(nondiag_t or nondiag_r),
        "has_normal_target": normal_t is not None,
        "has_normal_full_report": normal_r is not None,
        "has_device_sentence": any(dev),
        "has_technical": bool(any(tech) or TECHNICAL_RE.search(interp)),
        "n_target_sentences": len(sentences),
    }
    devices_only = bool(sentences) and any(dev) and all(d or f for d, f in zip(dev, fill))
    technical_only = (bool(sentences) and any(tech)
                      and all(t or d or f for t, d, f in zip(tech, dev, fill)))
    if flags["has_nondiagnostic"]:
        m = nondiag_t or nondiag_r
        cat, rule = "c_nondiagnostic", "nondiagnostic:" + nondiag_group(m.group(0)) \
            + (":target" if nondiag_t else ":full_report")
    elif normal_t:
        cat, rule = "a_normal", normal_t
    elif devices_only:
        cat, rule = "b_devices_only", "devices_only"
    elif normal_r:
        cat, rule = "a_normal", "full_report:" + normal_r
    elif technical_only:
        cat, rule = "c_technical", "technical_only"
    else:
        cat, rule = "d_other", "unclassified"
        for name, rx in OTHER_OBS_RULES:
            if rx.search(target):
                rule = "other_obs:" + name
                break
    return {"category": cat, "matched_rule": rule, **flags}


def chexbert_outcomes(labels: np.ndarray) -> Dict[str, np.ndarray]:
    lab13 = labels[:, :13]
    pathology12 = np.delete(lab13, CONDITIONS.index("Support Devices"), axis=1)
    return {
        "any_positive_13": (lab13 == POSITIVE).any(1),
        "any_negative_13": (lab13 == NEGATIVE).any(1),
        "any_uncertain_13": (lab13 == UNCERTAIN).any(1),
        "any_pos_or_neg_13": ((lab13 == POSITIVE) | (lab13 == NEGATIVE)).any(1),
        "any_nonblank_13": (lab13 != 0).any(1),
        "support_devices_positive": lab13[:, CONDITIONS.index("Support Devices")] == POSITIVE,
        "no_finding_head_positive": labels[:, 13] == POSITIVE,
        "no_finding_by_rule": ~((pathology12 == POSITIVE) | (pathology12 == UNCERTAIN)).any(1),
        "all_14_blank": (labels == 0).all(1),
    }


def summarise_outcomes(out: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, object]:
    n = int(mask.sum())
    res = {"rows": n}
    for k, v in out.items():
        res[k] = int(v[mask].sum())
        res[k + "_pct"] = round(100 * float(v[mask].mean()), 2) if n else None
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    args = parser.parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    t0 = time.time()
    root = Path(args.root)
    out_dir = root / "experiments/experiment1/label_audit"
    frame = pd.read_csv(root / "experiments/experiment1/report_targets/targets_v1.csv.gz",
                        usecols=["subject_id", "study_id", "split", "report_target_source",
                                 "target_original", "impression_original"])
    chexpert = pd.read_csv(root / "mimic-cxr-2.0.0-chexpert.csv/mimic-cxr-2.0.0-chexpert.csv")
    merged = frame.merge(chexpert, on=["subject_id", "study_id"], how="left",
                         validate="one_to_one", indicator=True)
    in_csv = merged["_merge"] == "both"
    all_blank = in_csv & merged[CONDITIONS].isna().all(axis=1)
    pop = merged.loc[all_blank, ["subject_id", "study_id", "split", "report_target_source",
                                 "target_original", "impression_original"]].reset_index(drop=True)
    pop["impression_original"] = pop["impression_original"].fillna("")
    print(f"targets rows {len(frame):,}; in chexpert csv {int(in_csv.sum()):,}; "
          f"all-blank {len(pop):,}", flush=True)

    reports_root = root / "data/mimic-cxr-reports"
    pop["report_text"] = [_read_original_report(reports_root, str(s), str(t))
                          for s, t in zip(pop.subject_id, pop.study_id)]
    missing_reports = int((pop["report_text"].str.strip() == "").sum())
    pop["target_original"] = pop["target_original"].fillna("")

    cls = pd.DataFrame([classify(t, r) for t, r in zip(pop.target_original, pop.report_text)])
    pop = pd.concat([pop, cls], axis=1)

    # ---- CheXbert
    vram = VramMonitor(out_dir / "all_blank_vram_log.csv", interval=10.0)
    vram.start()
    t_inf = time.time()
    labeler = CheXbertLabeler(cache_path=root / "experiments/experiment1/report_targets/chexbert_cache.npz")
    labeler.torch.cuda.reset_peak_memory_stats()
    before_trunc = labeler.n_truncated
    full_labels = labeler.label(pop["report_text"].tolist())
    full_truncated = labeler.n_truncated - before_trunc
    target_labels = labeler.label(pop["target_original"].tolist())
    has_imp = (pop["impression_original"].str.strip() != "").to_numpy()
    imp_labels = labeler.label(pop.loc[has_imp, "impression_original"].tolist())
    torch_peak = {"max_memory_allocated_mib": round(labeler.torch.cuda.max_memory_allocated() / 2**20, 1),
                  "max_memory_reserved_mib": round(labeler.torch.cuda.max_memory_reserved() / 2**20, 1)}
    inference_s = round(time.time() - t_inf, 1)
    vram.stop()
    full_out, tgt_out = chexbert_outcomes(full_labels), chexbert_outcomes(target_labels)
    for name, out in [("full", full_out), ("target", tgt_out)]:
        for k in ["any_pos_or_neg_13", "any_positive_13", "no_finding_head_positive"]:
            pop[f"chexbert_{name}_{k}"] = out[k]
    for j, c in enumerate(CONDITIONS):
        pop[f"chexbert_full::{c}"] = full_labels[:, j]
        pop[f"chexbert_target::{c}"] = target_labels[:, j]

    # ---- summaries
    cats = ["a_normal", "b_devices_only", "c_nondiagnostic", "c_technical", "d_other"]
    splits = ["train", "val", "test"]
    counts = {cat: {s: int(((pop.category == cat) & (pop.split == s)).sum()) for s in splits}
              for cat in cats}
    for cat in cats:
        counts[cat]["all"] = int((pop.category == cat).sum())
        counts[cat]["all_pct"] = round(100 * counts[cat]["all"] / max(len(pop), 1), 2)
    counts["total"] = {s: int((pop.split == s).sum()) for s in splits}
    counts["total"]["all"] = int(len(pop))
    rule_counts = pop.groupby(["category", "matched_rule"]).size()
    rules = {}
    for (cat, rule), n in rule_counts.items():
        rules.setdefault(cat, {})[rule] = int(n)
    for cat in rules:
        rules[cat] = dict(sorted(rules[cat].items(), key=lambda kv: -kv[1])[:30])
    overlap = {k: int(pop[k].sum()) for k in
               ["has_nondiagnostic", "has_normal_target", "has_normal_full_report",
                "has_device_sentence", "has_technical"]}
    by_source = pop.groupby(["report_target_source", "category"]).size().unstack(fill_value=0)

    chexbert_summary = {}
    for name, out in [("full_report", full_out), ("target_original", tgt_out)]:
        chexbert_summary[name] = {
            "overall": summarise_outcomes(out, np.ones(len(pop), bool)),
            "by_split": {s: summarise_outcomes(out, (pop.split == s).to_numpy()) for s in splits},
            "by_category": {c: summarise_outcomes(out, (pop.category == c).to_numpy()) for c in cats},
            "per_label_class_counts": {
                c: {cls_name: int(((full_labels if name == "full_report" else target_labels)[:, j] == k).sum())
                    for k, cls_name in [(1, "positive"), (2, "negative"), (3, "uncertain")]}
                for j, c in enumerate(CONDITIONS)},
        }

    # ---- impression section (the text the official labels were derived from)
    imp_rule = pop["impression_original"].map(normal_match)
    content = {}
    rows_other = 0
    for text in pop["impression_original"]:
        other = [x for x in split_sentences(text) if normal_match(x) is None]
        rows_other += bool(other)
        hits = set()
        for sentence in other:
            hits.update(n for n, rx in OTHER_OBS_RULES if rx.search(sentence))
            if DEVICE_RE.search(sentence):
                hits.add("device")
            if NOTIFY_RE.search(sentence):
                hits.add("notification")
            if RECOMMEND_RE.search(sentence):
                hits.add("recommendation_or_correlation")
        if other and not hits:
            hits.add("no_lexicon_hit")
        for h in hits:
            content[h] = content.get(h, 0) + 1
    imp_out = chexbert_outcomes(imp_labels)
    impression_analysis = {
        "rows_with_impression_section": int(has_imp.sum()),
        "impression_sentences_distribution": {
            str(k): int(v) for k, v in pop.loc[has_imp, "impression_original"].map(
                lambda t: len(split_sentences(t))).value_counts().sort_index().items()},
        "normal_rule_matched_in_impression": {k: int(v) for k, v in
                                              imp_rule.fillna("none").value_counts().items()},
        "rows_with_non_normal_impression_sentence": int(rows_other),
        "non_normal_impression_sentence_content_rows": dict(sorted(content.items(), key=lambda kv: -kv[1])),
        "chexbert_on_impression": summarise_outcomes(imp_out, np.ones(int(has_imp.sum()), bool)),
        "note": "OTHER_OBS/DEVICE/NOTIFY/RECOMMEND lexicon hits in impression sentences without a "
                "normal-statement match; a row can hit several",
    }

    # ---- local row-level outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = ["subject_id", "study_id", "split", "report_target_source", "category", "matched_rule",
            "has_nondiagnostic", "has_normal_target", "has_normal_full_report",
            "has_device_sentence", "has_technical", "n_target_sentences"] + \
        [c for c in pop.columns if c.startswith("chexbert_")]
    pop[keep].to_csv(out_dir / "all_blank_characterisation.csv", index=False)
    examples = []
    for cat in cats:
        sub = pop[pop.category == cat]
        if len(sub):
            examples.append(sub.sample(n=min(10, len(sub)), random_state=SEED)[
                ["study_id", "category", "matched_rule", "target_original", "report_text"]])
    pd.concat(examples).to_csv(out_dir / "all_blank_examples_for_user.csv", index=False)

    summary = {
        "status": "all_blank_characterisation",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "population": {
            "targets_v1_rows": int(len(frame)),
            "rows_in_official_chexpert_csv": int(in_csv.sum()),
            "rows_absent_from_chexpert_csv": int((~in_csv).sum()),
            "rows_all_14_official_labels_blank": int(len(pop)),
            "all_blank_by_split": counts["total"],
            "all_blank_pct_of_split": {
                s: round(100 * counts["total"][s] / max(int((frame.split == s).sum()), 1), 3)
                for s in splits},
            "missing_report_files": missing_reports,
        },
        "category_definitions": {
            "a_normal": "explicit normal statement (NORMAL_RULES) in target, or elsewhere in the "
                        "report outside INDICATION/HISTORY/COMPARISON/EXAMINATION (rule prefix full_report:)",
            "b_devices_only": "every target sentence is a device/line/tube statement (DEVICE_RE) or filler",
            "c_nondiagnostic": "NONDIAG_RE anywhere outside INDICATION/HISTORY (refer elsewhere, outside "
                               "films, wrong body part, no report, uninterpretable, ...)",
            "c_technical": "every target sentence is technical-limitation (TECHNICAL_RE), device or filler",
            "d_other": "anything else (sub-rule = first OTHER_OBS keyword in target, else unclassified)",
            "priority": "c_nondiagnostic > a_normal(target) > b_devices_only > a_normal(full report) > "
                        "c_technical > d_other",
            "negation_scope": "normal match rejected if preceding 60 chars of the same sentence match "
                              "NEG_GUARD_RE or the rest of the sentence matches EXCEPTION_RE",
        },
        "lexicon": {
            "normal_rules": {n: rx.pattern for n, rx in NORMAL_RULES},
            "neg_guard": NEG_GUARD_RE.pattern, "exception": EXCEPTION_RE.pattern,
            "device": DEVICE_RE.pattern, "technical": TECHNICAL_RE.pattern,
            "nondiagnostic": NONDIAG_RE.pattern,
            "other_observations": {n: rx.pattern for n, rx in OTHER_OBS_RULES},
        },
        "category_counts": counts,
        "category_by_report_target_source": {k: {c: int(v) for c, v in row.items()}
                                             for k, row in by_source.iterrows()},
        "flag_overlap_counts": overlap,
        "matched_rule_counts_top30": rules,
        "impression_section_analysis": impression_analysis,
        "chexbert": {
            "weights_sha256": labeler.weights_sha256,
            "full_report_texts_truncated_at_512_tokens": int(full_truncated),
            "definitions": {
                "any_pos_or_neg_13": ">=1 of the 13 non-'No Finding' labels positive or negative",
                "no_finding_head_positive": "CheXbert No Finding head predicts positive",
                "no_finding_by_rule": "CheXpert rule: no positive/uncertain among the 12 pathologies "
                                      "(Support Devices ignored)",
            },
            **chexbert_summary,
        },
        "vram": {"nvidia_smi": vram.peak(), "torch": torch_peak},
        "runtime_s": {"inference": inference_s, "total": round(time.time() - t0, 1)},
    }
    with open(out_dir / "all_blank_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps({"population": summary["population"], "category_counts": counts,
                      "flag_overlap_counts": overlap,
                      "chexbert_overall": {k: v["overall"] for k, v in chexbert_summary.items()},
                      "impression_section_analysis": impression_analysis,
                      "runtime_s": summary["runtime_s"], "vram": summary["vram"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
