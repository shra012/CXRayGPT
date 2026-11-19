"""Experiment 5 metrics (DESIGN.md sections 4-6, 9). Pure numpy; per-study arrays in, aggregates out.

Label arrays are (N, 14) binary in ``xraybench.LABELS`` order (CheXbert U-Zero unless stated).
``PATH12`` = the 12 pathology labels (No Finding and Support Devices excluded) used for P(q) / N(q).

Retrieval (section 4)
    E: ``label_coverage_recall``, ``ndcg_f1`` (gain = label-set F1 over 14 labels), ``contamination``
    (share of top-k items positive for a label negative in the query), ``exact_precision``.
    K: ``label_coverage_recall`` with chunk rule labels, ``ndcg_overlap`` (gain = |L(c) ∩ P(q)|),
    ``off_topic``.
Generation (section 5)
    ``MicroF1`` (per-study TP/FP/FN -> bootstrap-weighted micro-F1-14), ``copy_rate``,
    ``evidence_induced_fp``.
Faithfulness (section 6)
    ``parse_citations``, ``faithfulness`` (SSR, citation precision / recall, ECR, supported-but-wrong,
    marker validity) from judge labels per (sentence, item).
Robustness (6.4)
    ``adoption`` (injected-distractor pathologies asserted), ``normal_override``.
Statistics (section 9)
    ``paired_delta`` (patient-cluster bootstrap, protocol 6), ``mdd_scaled`` (val -> target split).
"""
from __future__ import annotations

import re
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import LABELS
from .stats import PatientBootstrap, mdd_from_sd, paired_p_value, percentile_ci

L = len(LABELS)
PATH12 = np.array([l not in ("No Finding", "Support Devices") for l in LABELS])
NF = LABELS.index("No Finding")


# ---------------------------------------------------------------- retrieval
def _f1_sets(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Label-set F1 between rows of a (..., 14) and b (..., 14); 1 when both empty."""
    tp = (a & b).sum(-1)
    den = a.sum(-1) + b.sum(-1)
    return np.where(den == 0, 1.0, 2 * tp / np.maximum(den, 1))


def _dcg_discount(k: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(2, k + 2))


def retrieval_metrics_E(Pq: np.ndarray, Pd_topk: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-query metrics for exemplar retrieval. Pq (N, 14), Pd_topk (N, k, 14) binary.

    recall (NaN when the query has no pathology), ndcg (gain = label-set F1 over 14; ideal = all
    gains 1), contamination (share of the k items positive for >= 1 pathology in N(q)), exact precision."""
    Pq = Pq.astype(bool)
    Pd = Pd_topk.astype(bool)
    N, k, _ = Pd.shape
    pq12 = Pq & PATH12
    cover = (Pd & PATH12).any(1) & pq12
    n_pos = pq12.sum(1)
    recall = np.where(n_pos > 0, cover.sum(1) / np.maximum(n_pos, 1), np.nan)
    gains = _f1_sets(Pd, Pq[:, None, :])
    disc = _dcg_discount(k)
    ndcg = (gains * disc).sum(1) / disc.sum()
    nq = ~Pq & PATH12
    contam = (Pd & nq[:, None, :]).any(2).mean(1)
    exact = (Pd == Pq[:, None, :]).all(2).mean(1)
    return {"recall": recall, "ndcg": ndcg, "contamination": contam, "exact_precision": exact}


def retrieval_metrics_K(Pq: np.ndarray, Lc_topk: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-query metrics for knowledge chunks. Lc_topk (N, k, 14) rule labels.

    recall and ndcg on abnormal queries only (NaN otherwise); ndcg gain = |L(c) ∩ P(q)| (12 labels),
    ideal DCG = k items with gain |P(q)|; off_topic = share of chunks with L(c) ∩ P(q) = ∅ (all queries)."""
    Pq = Pq.astype(bool) & PATH12
    Lc = Lc_topk.astype(bool) & PATH12
    N, k, _ = Lc.shape
    n_pos = Pq.sum(1)
    inter = (Lc & Pq[:, None, :]).sum(2)
    recall = np.where(n_pos > 0, ((Lc.any(1)) & Pq).sum(1) / np.maximum(n_pos, 1), np.nan)
    disc = _dcg_discount(k)
    ndcg = np.where(n_pos > 0, (inter * disc).sum(1) / np.maximum(n_pos * disc.sum(), 1e-12), np.nan)
    off = (inter == 0).mean(1)
    return {"recall": recall, "ndcg": ndcg, "off_topic": off}


def near_dup_top1(query_texts: Sequence[str], top1_texts: Sequence[str], threshold: float = 0.9) -> np.ndarray:
    """L4: top-1 exemplar text is a near duplicate of the query's reference (word 4-gram Jaccard >= 0.9
    or identical normalised text)."""
    out = np.zeros(len(query_texts), dtype=bool)
    for i, (a, b) in enumerate(zip(query_texts, top1_texts)):
        sa, sb = ngrams(a, 4), ngrams(b, 4)
        out[i] = (norm_words(a) == norm_words(b)) or (bool(sa | sb) and len(sa & sb) / len(sa | sb) >= threshold)
    return out


# ---------------------------------------------------------------- generation
def norm_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def ngrams(text: str, n: int = 4) -> set:
    w = norm_words(text)
    if len(w) < n:
        return {tuple(w)} if w else set()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def split_sentences(text: str) -> List[str]:
    """Frozen splitter of ``CXRayGPT1/rag.py::split_sentences`` (section 6.1)."""
    t = re.sub(r"\s+", " ", str(text)).strip()
    if not t:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]


MARKER = re.compile(r"\[E(\d+)\]")


def parse_citations(sentence: str) -> Tuple[str, List[int]]:
    """(sentence without markers, cited 1-based item numbers in order of first appearance)."""
    nums = []
    for m in MARKER.finditer(sentence):
        n = int(m.group(1))
        if n not in nums:
            nums.append(n)
    clean = re.sub(r"\s+", " ", MARKER.sub("", sentence)).strip()
    clean = re.sub(r"\s+([.,;:])", r"\1", clean)
    return clean, nums


def strip_markers(text: str) -> str:
    return " ".join(parse_citations(s)[0] for s in split_sentences(text))


def copy_rate(gen_text: str, evidence_texts: Sequence[str], n: int = 4, threshold: float = 0.9) -> Tuple[int, int]:
    """(copied sentences, sentences): a sentence is copied when >= threshold of its word 4-grams occur
    in one evidence item (sentences shorter than n words: exact containment of their word sequence)."""
    sents = [parse_citations(s)[0] for s in split_sentences(gen_text)]
    ev = [(ngrams(e, n), " ".join(norm_words(e))) for e in evidence_texts]
    c = 0
    for s in sents:
        g = ngrams(s, n)
        w = " ".join(norm_words(s))
        if not g:
            continue
        if len(norm_words(s)) < n:
            hit = any(w and w in e_str for _, e_str in ev)
        else:
            hit = any(len(g & eg) / len(g) >= threshold for eg, _ in ev)
        c += int(hit)
    return c, len(sents)


def evidence_induced_fp(gen: np.ndarray, ref: np.ndarray, ev_any: np.ndarray) -> np.ndarray:
    """(N,) count of generated positives negative in the reference and positive in >= 1 evidence item
    (12 pathology labels)."""
    return (gen.astype(bool) & ~ref.astype(bool) & ev_any.astype(bool) & PATH12).sum(1)


class MicroF1:
    """Bootstrap-ready micro-F1 over a label mask from per-study TP / FP / FN counts."""

    def __init__(self, gen: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None):
        g, r = gen.astype(bool), ref.astype(bool)
        m = np.ones(L, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        self.tp = (g & r)[:, m].sum(1).astype(np.float64)
        self.fp = (g & ~r)[:, m].sum(1).astype(np.float64)
        self.fn = (~g & r)[:, m].sum(1).astype(np.float64)

    def __call__(self, W: np.ndarray) -> np.ndarray:
        tp, fp, fn = W @ self.tp, W @ self.fp, W @ self.fn
        den = 2 * tp + fp + fn
        return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), np.nan)

    def point(self) -> float:
        return float(self(np.ones((1, len(self.tp))))[0])


class MeanScore:
    """Bootstrap-ready (weighted) mean of a per-study score (NaN rows dropped)."""

    def __init__(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        self.v = np.nan_to_num(x)
        self.ok = (~np.isnan(x)).astype(np.float64)

    def __call__(self, W: np.ndarray) -> np.ndarray:
        return (W @ self.v) / np.maximum(W @ self.ok, 1e-12)

    def point(self) -> float:
        return float(self(np.ones((1, len(self.v))))[0])


class RatioScore:
    """Bootstrap-ready ratio of per-study sums: sum(num) / sum(den)."""

    def __init__(self, num: np.ndarray, den: np.ndarray):
        self.num, self.den = np.asarray(num, np.float64), np.asarray(den, np.float64)

    def __call__(self, W: np.ndarray) -> np.ndarray:
        d = W @ self.den
        return np.where(d > 0, (W @ self.num) / np.maximum(d, 1e-12), np.nan)

    def point(self) -> float:
        return float(self(np.ones((1, len(self.num))))[0])


def bootstrap_ci(fn, boot: PatientBootstrap) -> Dict[str, float]:
    reps = np.concatenate([fn(boot.weights(rows)) for rows in boot.chunks()])
    lo, hi = percentile_ci(reps)
    return {"point": fn.point(), "ci_low": lo, "ci_high": hi, "se_boot": float(np.nanstd(reps, ddof=1))}


def paired_delta(fn_a, fn_b, boot: PatientBootstrap) -> Dict[str, float]:
    """Δ = B − A on identical studies and identical patient draws (protocol 6)."""
    d = []
    for rows in boot.chunks():
        W = boot.weights(rows)
        d.append(fn_b(W) - fn_a(W))
    d = np.concatenate(d)
    lo, hi = percentile_ci(d)
    return {"a": fn_a.point(), "b": fn_b.point(), "delta": fn_b.point() - fn_a.point(), "ci_low": lo, "ci_high": hi,
            "se_boot": float(np.nanstd(d, ddof=1)), "p_value": paired_p_value(d)}


def mdd_scaled(sd_val: float, n_val_clusters: int, n_target_clusters: int, n_val: int, n_target: int,
               icc: float) -> Dict[str, float]:
    """MDD of a paired Δ on a target split from its val bootstrap SD (section 9).

    'cluster': SD scales with sqrt(val clusters / target clusters). 'deff': SD² ∝ deff / n with
    deff = 1 + (m̄ − 1)·ρ (ρ = intra-patient correlation of the per-study Δ contribution)."""
    m_val, m_tgt = n_val / n_val_clusters, n_target / n_target_clusters
    deff_val, deff_tgt = 1 + (m_val - 1) * icc, 1 + (m_tgt - 1) * icc
    sd_cluster = sd_val * np.sqrt(n_val_clusters / n_target_clusters)
    sd_deff = sd_val * np.sqrt((deff_tgt / n_target) / (deff_val / n_val))
    return {"sd_val": sd_val, "mdd_val": mdd_from_sd(sd_val), "icc": icc, "deff_val": deff_val, "deff_target": deff_tgt,
            "mdd_target_cluster": mdd_from_sd(sd_cluster), "mdd_target_deff": mdd_from_sd(sd_deff)}


def icc_oneway(x: np.ndarray, groups: np.ndarray) -> float:
    """One-way ANOVA ICC(1) of a per-study quantity within patients (unbalanced, n0 correction)."""
    x = np.asarray(x, np.float64)
    _, g = np.unique(groups, return_inverse=True)
    k = g.max() + 1
    n_i = np.bincount(g, minlength=k).astype(np.float64)
    mean_i = np.bincount(g, weights=x, minlength=k) / n_i
    N = len(x)
    grand = x.mean()
    ssb = (n_i * (mean_i - grand) ** 2).sum()
    ssw = ((x - mean_i[g]) ** 2).sum()
    msb, msw = ssb / max(k - 1, 1), ssw / max(N - k, 1)
    n0 = (N - (n_i ** 2).sum() / N) / max(k - 1, 1)
    den = msb + (n0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else 0.0


# ---------------------------------------------------------------- faithfulness
JUDGE_CLASSES = ("entailment", "neutral", "contradiction")


def faithfulness(sent_items: Sequence[Mapping[str, object]], n_studies: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Per-study faithfulness from sentence records.

    Each record: ``study`` (row index), ``labels`` (list over the k retrieved items of judge classes for
    (item, sentence)), ``cited`` (0-based item indices or None for post-hoc mode), ``n_markers``,
    ``n_valid_markers``, ``wrong`` (bool: the sentence's CheXbert label disagrees with the reference,
    or None when it asserts no label). Returns per-study numerators / denominators (sum over sentences)."""
    if not sent_items and n_studies is None:
        return {}
    n = n_studies if n_studies is not None else 1 + max(int(r["study"]) for r in sent_items)
    keys = ("n_sent", "supported", "contradicted_only", "cited_sent", "cited_entailed", "n_cited_items",
            "n_cited_items_entailing", "n_markers", "n_valid_markers", "supported_labelled", "supported_wrong")
    out = {k: np.zeros(n) for k in keys}
    for r in sent_items:
        i = int(r["study"])
        labs = list(r["labels"])
        cited = r.get("cited")
        pool = [labs[j] for j in cited if 0 <= j < len(labs)] if cited is not None else labs
        ent = any(x == "entailment" for x in pool)
        any_ent = any(x == "entailment" for x in labs)
        out["n_sent"][i] += 1
        out["supported"][i] += ent
        out["contradicted_only"][i] += (any(x == "contradiction" for x in labs) and not any_ent)
        if cited is not None:
            out["n_markers"][i] += r.get("n_markers", 0)
            out["n_valid_markers"][i] += r.get("n_valid_markers", 0)
            if cited:
                out["cited_sent"][i] += 1
                out["cited_entailed"][i] += ent
                out["n_cited_items"][i] += len(pool)
                out["n_cited_items_entailing"][i] += sum(x == "entailment" for x in pool)
        if ent and r.get("wrong") is not None:
            out["supported_labelled"][i] += 1
            out["supported_wrong"][i] += bool(r["wrong"])
    return out


FAITH_RATIOS = {"SSR": ("supported", "n_sent"), "ECR": ("contradicted_only", "n_sent"),
                "citation_recall": ("cited_entailed", "n_sent"),
                "citation_precision": ("n_cited_items_entailing", "n_cited_items"),
                "marker_validity": ("n_valid_markers", "n_markers"),
                "supported_but_wrong": ("supported_wrong", "supported_labelled")}


# ---------------------------------------------------------------- robustness
def adoption(gen: np.ndarray, injected: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(per-study adopted count, per-study injected count): injected = pathologies in N(q) asserted by the
    distractor items; adopted = those that are positive in the output."""
    inj = injected.astype(bool) & PATH12
    return (gen.astype(bool) & inj).sum(1), inj.sum(1)


def normal_override(gen: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(per-study flag, eligible): eligible = reference has >= 1 pathology; flag = output has none."""
    elig = (ref.astype(bool) & PATH12).any(1)
    flag = elig & ~(gen.astype(bool) & PATH12).any(1)
    return flag.astype(np.float64), elig.astype(np.float64)
