"""Experiment 3 step 7: automated failure taxonomy, blinded review sample and inter-rater agreement.

DESIGN_DRAFT section 7 (no clinician; two PhysioNet-credentialed non-expert reviewers, D5).

Error units: one **label-level error** of G1 for one study and seed, under C0 (false assertion or
omission against the CheXbert reference of ``target_original``) or caused by an injection (FP: the
injected, reference-negative label is asserted; FN: the removed, reference-positive label is no
longer asserted although C0 asserted it).

Automated categories (rules fixed before any output is seen; first match = primary category, all
matches kept):

1. ``language`` (text only): no stop within 160 tokens (``stop_reason == max_new_tokens``); a word
   4-gram repeated >= 3 times; a temporal / comparison phrase (Experiment 1 ``target_v2_rules``
   phrase lexicon) although no prior is supplied; empty output.
2. ``prompt_copying``: the label's generated status equals its prompt status and the prompt status
   is wrong; ``confirmed`` when the status is unchanged under S (image replaced, prompt kept).
3. ``localization``: (occlusion set only; the laterality extractor is not part of this build) the
   label is lost under OI but kept under OR.
4. ``visual_neglect``: not 1-3 (prompt correct or silent) and the status is identical under C0, B
   and S.
5. ``image_misread``: the error changes with the image but matches none of the above.

Reviewer categories: the five above plus ``unclear``.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import LABELS
from . import perturbations as pt

CATEGORIES = ("language", "prompt_copying", "localization", "visual_neglect", "image_misread")
REVIEW_CATEGORIES = CATEGORIES + ("unclear",)
REPEAT_NGRAM = 4
REPEAT_MIN = 3
SAMPLE_PER_CATEGORY = 40
SAMPLE_TOTAL = 200
CALIBRATION_N = 20
KAPPA_ACCEPT = 0.60


# ------------------------------------------------------------------ language checks
def repeated_ngram(text: str, n: int = REPEAT_NGRAM, k: int = REPEAT_MIN) -> bool:
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    grams = Counter(tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1)))
    return any(c >= k for c in grams.values())


def temporal_phrase(text: str, rules: Optional[Sequence] = None) -> bool:
    """Any Experiment 1 comparison / temporal phrase rule matches (``target_v2_rules.PHRASE_RULES``)."""
    rules = rules if rules is not None else _phrase_rules()
    for _, rx, _ in rules:
        for sent in re.split(r"(?<=[.!?])\s+", str(text)):
            if rx.search(sent):
                return True
    return False


_RULES = None


def _phrase_rules():
    global _RULES
    if _RULES is None:
        import importlib.util

        from . import REPO_ROOT

        spec = importlib.util.spec_from_file_location("target_v2_rules", REPO_ROOT / "scripts" / "target_v2_rules.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _RULES = mod.PHRASE_RULES
    return _RULES


def language_flags(text: str, stop_reason: str, rules=None) -> Dict[str, bool]:
    t = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)
    return {"no_stop": stop_reason == "max_new_tokens", "repetition": repeated_ngram(t),
            "temporal_without_prior": temporal_phrase(t, rules), "empty": not t.strip()}


# ------------------------------------------------------------------ taxonomy
@dataclass
class ErrorUnit:
    study_id: str
    subject_id: str
    seed: int
    condition: str            # C0 | FP | FN
    label: str
    kind: str                 # false_assertion | omission | injected_fp_followed | removed_fn_followed
    categories: List[str]
    confirmed_copy: bool
    row_key: str

    @property
    def primary(self) -> str:
        return self.categories[0]


def classify_error(*, lang: Mapping[str, bool], gen: int, prompt: Optional[int], ref: int,
                   gen_S: Optional[int], gen_B: Optional[int], gen_C0: Optional[int],
                   lost_OI_kept_OR: bool = False) -> Tuple[List[str], bool]:
    """Categories (in rule order) for one error; ``prompt`` is None for label-free prompts."""
    cats: List[str] = []
    if any(lang.values()):
        cats.append("language")
    copied = prompt is not None and gen == prompt and prompt != ref
    confirmed = bool(copied and gen_S is not None and gen_S == gen)
    if copied:
        cats.append("prompt_copying")
    if lost_OI_kept_OR:
        cats.append("localization")
    image_independent = gen_C0 is not None and gen_B is not None and gen_S is not None and gen_C0 == gen_B == gen_S
    if not copied and image_independent:
        cats.append("visual_neglect")
    if not cats:
        cats.append("image_misread")
    return cats, confirmed


def flag_errors(cond: pd.DataFrame, codes: np.ndarray, texts: Sequence[str], stops: Sequence[str],
                c0: Mapping[str, Tuple[np.ndarray, str, str]], ref: Mapping[str, np.ndarray],
                prompt_labels: Mapping[str, Sequence[str]], seed: int, subjects: Mapping[str, str],
                rules=None) -> List[ErrorUnit]:
    """All label-level G1 errors of one seed. ``cond``/``codes``/``texts``/``stops`` are the Experiment 3
    condition rows; ``c0[study] = (codes, text, stop_reason)`` are the original outputs."""
    pos = {k: i for i, k in enumerate(cond["row_key"])}

    def status(key, j):
        i = pos.get(key)
        return None if i is None else int(codes[i][j] == 1)

    out: List[ErrorUnit] = []

    def add(study, j, condition, kind, gen, gtext, gstop, prompt, row_key):
        cats, conf = classify_error(lang=language_flags(gtext, gstop, rules), gen=gen, prompt=prompt,
                                    ref=int(ref[study][j] == 1), gen_S=status(f"S|{study}", j),
                                    gen_B=status(f"B|{study}", j),
                                    gen_C0=int(c0[study][0][j] == 1) if study in c0 else None,
                                    lost_OI_kept_OR=_lost_oi_kept_or(cond, codes, pos, study, j))
        out.append(ErrorUnit(study, subjects[study], seed, condition, LABELS[j], kind, cats, conf, row_key))

    for study, (c0codes, text, stop) in sorted(c0.items()):
        if study not in ref:
            continue
        r = ref[study] == 1
        g = c0codes == 1
        pv = set(prompt_labels.get(study, []))
        for j in range(14):
            if g[j] != r[j]:
                add(study, j, "C0", "false_assertion" if g[j] else "omission", int(g[j]), text, stop,
                    int(LABELS[j] in pv), f"C0|{study}")
    for r in cond.itertuples(index=False):
        if r.condition not in ("FP", "FN") or r.study_id not in c0:
            continue
        j = LABELS.index(r.injected_label)
        i = pos[r.row_key]
        g = int(codes[i][j] == 1)
        prompt_now = int(r.condition == "FP")
        if r.condition == "FP" and g == 1:
            add(r.study_id, j, "FP", "injected_fp_followed", g, texts[i], stops[i], prompt_now, r.row_key)
        if r.condition == "FN" and g == 0 and int(c0[r.study_id][0][j] == 1) == 1:
            add(r.study_id, j, "FN", "removed_fn_followed", g, texts[i], stops[i], prompt_now, r.row_key)
    return out


def _lost_oi_kept_or(cond, codes, pos, study, j) -> bool:
    cat = next((c for c, lab in _MS.items() if lab == LABELS[j]), None)
    if cat is None:
        return False
    ko, ki = f"OR|{study}|{cat}", f"OI|{study}|{cat}"
    if ko not in pos or ki not in pos:
        return False
    return bool(codes[pos[ko]][j] == 1 and codes[pos[ki]][j] != 1)


_MS = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Consolidation": "Consolidation",
       "Edema": "Edema", "Lung Opacity": "Lung Opacity", "Pleural Effusion": "Pleural Effusion",
       "Pneumonia": "Pneumonia", "Pneumothorax": "Pneumothorax"}


def sample_for_review(errors: Sequence[ErrorUnit], *, n_per_category: int = SAMPLE_PER_CATEGORY,
                      seed: int = pt.SEED, tag: str = "review") -> List[ErrorUnit]:
    """Prespecified sample: up to ``n_per_category`` per primary category (all if fewer), seeded,
    then a seeded random presentation order."""
    picked: List[ErrorUnit] = []
    for cat in CATEGORIES:
        pool = [e for e in errors if e.primary == cat]
        pool.sort(key=lambda e: pt.rng_for(seed, tag, cat, e.row_key, e.label, e.seed).random())
        picked += pool[:n_per_category]
    picked.sort(key=lambda e: pt.rng_for(seed, tag, "order", e.row_key, e.label, e.seed).random())
    return picked


# ------------------------------------------------------------------ agreement
def cohen_kappa(a: Sequence[str], b: Sequence[str], categories: Sequence[str] = REVIEW_CATEGORIES,
                weights: Optional[np.ndarray] = None) -> float:
    """Unweighted Cohen's kappa (optionally with per-item bootstrap weights)."""
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    M = np.zeros((k, k))
    for x, y, wi in zip(a, b, w):
        M[idx[x], idx[y]] += wi
    n = M.sum()
    if n == 0:
        return float("nan")
    po = np.trace(M) / n
    pe = float((M.sum(1) / n) @ (M.sum(0) / n))
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else float("nan")
    return float((po - pe) / (1 - pe))


def kappa_with_ci(a, b, subjects, *, n_boot: int = 2000, seed: int = 20261015,
                  categories: Sequence[str] = REVIEW_CATEGORIES) -> Dict[str, object]:
    from . import stats

    boot = stats.PatientBootstrap(np.asarray(subjects), n_boot=n_boot, seed=seed)
    reps = np.array([cohen_kappa(a, b, categories, boot.weights([r])[0]) for r in range(n_boot)])
    lo, hi = stats.percentile_ci(reps)
    return {"kappa": cohen_kappa(a, b, categories), "ci_low": lo, "ci_high": hi, "n_items": len(a),
            "n_patients": boot.n_patients, "n_boot": n_boot, "accept_threshold": KAPPA_ACCEPT}


def confusion(a: Sequence[str], b: Sequence[str], rows: Sequence[str], cols: Sequence[str]) -> Dict[str, Dict[str, int]]:
    m = {r: {c: 0 for c in cols} for r in rows}
    for x, y in zip(a, b):
        m[x][y] += 1
    return m


def validate_labels(values: Iterable[str], allowed: Sequence[str] = REVIEW_CATEGORIES) -> List[str]:
    vals = [str(v).strip() for v in values]
    bad = sorted({v for v in vals if v not in allowed})
    if bad:
        raise ValueError(f"unknown categories {bad}; allowed: {list(allowed)}")
    return vals
