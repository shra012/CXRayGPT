"""Report-generation metrics (protocol sections 4.2 and 5.2).

CheXbert F1 is computed here from *precomputed* CheXbert label arrays, so the metric
code is CPU-only and testable; ``label_texts_with_chexbert`` (and the ``chexbert-label``
CLI subcommand of ``scripts/evaluate_predictions.py``) run the local labeler
(``scripts/chexbert_label.py``, GPU, xraygpt env) and write label codes only, never text.

CheXbert codes and conventions
------------------------------
- Raw CheXbert class codes per observation: 0 blank, 1 positive, 2 negative,
  3 uncertain (No Finding head: 0 blank, 1 positive). ``scripts/chexbert_label.py``
  returns them in CheXbert's own column order (``CHEXBERT_CONDITIONS``);
  ``chexbert_to_label_order`` reorders to ``xraybench.LABELS`` order.
- Label files (CSV): ``study_id`` [, ``model_id``, ``seed``], then ``chexbert_<key>`` for
  the 14 labels in ``LABELS`` order with raw codes 0-3 (``xraybench.CHEXBERT_COLUMNS``).
- Binarisation (protocol 4.2, "matching the classification policy"):
  * primary **U-Zero**: positive (1) -> 1; negative, blank and uncertain -> 0;
  * sensitivity **U-Ones**: positive or uncertain -> 1; negative and blank -> 0.
  Public CheXbert-F1 implementations differ in how they treat "uncertain"; compare with
  published numbers only after checking their mapping.
- Reference labels: CheXbert labels of the **original** report text, manifest column
  ``target_original`` (closed TBD-5). Labels of ``report_target`` are a sensitivity
  reference.
- F1 (standard CheXbert-F1 definition, i.e. sklearn ``classification_report`` over
  binary multi-label vectors): per label F1 = 2TP / (2TP + FP + FN);
  micro-F1 pools TP/FP/FN over the label set; macro-F1 = unweighted mean of per-label F1.
  Label sets: all 14 (primary endpoint: **micro-F1-14**) and the 5 labels Atelectasis,
  Cardiomegaly, Consolidation, Edema, Pleural Effusion.
- Undefined cases: a per-label F1 is NaN (dropped, protocol-6 drop rule) when the
  reference has no positive for that label in the (re)sample; macro-F1 is then NaN for
  that replicate. (sklearn would report 0 here; on the full val/test split every label
  has reference positives, so point estimates agree.) Micro-F1 is NaN only when the label
  set has no reference positive and no predicted positive at all.
- Per-study metrics (RadGraph F1, GREEN, BLEU, ...) are aggregated as the (weighted) mean
  of per-study scores with ``mean_score_fn``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from . import CHEXBERT5_LABELS, LABELS
from .metrics import MetricFn, _safe_div, as_weights

# Order of scripts/chexbert_label.py CONDITIONS (asserted equal in tests).
CHEXBERT_CONDITIONS = (
    "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
    "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
    "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices", "No Finding",
)
CHEXBERT_TO_LABELS = tuple(CHEXBERT_CONDITIONS.index(n) for n in LABELS)
BLANK, POSITIVE, NEGATIVE, UNCERTAIN = 0, 1, 2, 3
POLICIES = ("u_zero", "u_ones")


def chexbert_to_label_order(codes) -> np.ndarray:
    """(n, 14) codes in CheXbert column order -> ``LABELS`` order."""
    codes = np.asarray(codes)
    if codes.ndim != 2 or codes.shape[1] != 14:
        raise ValueError("expected (n, 14) CheXbert codes")
    return codes[:, list(CHEXBERT_TO_LABELS)]


def binarize_chexbert(codes, policy: str = "u_zero") -> np.ndarray:
    """CheXbert codes (0 blank, 1 pos, 2 neg, 3 uncertain) -> binary per ``policy``."""
    codes = np.asarray(codes)
    if codes.size and not np.isin(codes, (BLANK, POSITIVE, NEGATIVE, UNCERTAIN)).all():
        raise ValueError("CheXbert codes must be in {0, 1, 2, 3}")
    if policy == "u_zero":
        return (codes == POSITIVE).astype(np.int8)
    if policy == "u_ones":
        return ((codes == POSITIVE) | (codes == UNCERTAIN)).astype(np.int8)
    raise ValueError(f"unknown policy {policy!r}; use one of {POLICIES}")


def chexbert_f1_fn(ref_bin, gen_bin, label_names: Sequence[str] = LABELS,
                   subset5: Sequence[str] = CHEXBERT5_LABELS) -> MetricFn:
    """Build ``fn(W) -> metrics`` for CheXbert F1 (binary reference vs generated labels).

    Keys: ``chexbert_micro_f1_14`` (primary report endpoint), ``chexbert_macro_f1_14``,
    ``chexbert_micro_f1_5``, ``chexbert_macro_f1_5``, ``chexbert_f1/<label>``,
    ``chexbert_precision/<label>``, ``chexbert_recall/<label>``, ``chexbert_micro_precision_14``,
    ``chexbert_micro_recall_14``."""
    R = np.asarray(ref_bin, dtype=np.float64)
    G = np.asarray(gen_bin, dtype=np.float64)
    if R.shape != G.shape or R.ndim != 2:
        raise ValueError("reference and generated label arrays must be (N, L) of equal shape")
    if not (np.isin(R, (0, 1)).all() and np.isin(G, (0, 1)).all()):
        raise ValueError("binarize CheXbert codes first (binarize_chexbert)")
    names = list(label_names)
    idx5 = [names.index(n) for n in subset5 if n in names]
    tag = "14" if len(names) == 14 else str(len(names))
    TPm, FPm, FNm = R * G, (1 - R) * G, R * (1 - G)

    def micro(tp, fp, fn, cols):
        t, f, n = tp[:, cols].sum(1), fp[:, cols].sum(1), fn[:, cols].sum(1)
        return _safe_div(2 * t, 2 * t + f + n), _safe_div(t, t + f), _safe_div(t, t + n)

    def fn(W=None):
        W = as_weights(W, R.shape[0])
        tp, fp, fnn = W @ TPm, W @ FPm, W @ FNm
        support = tp + fnn
        f1 = np.where(support > 0, _safe_div(2 * tp, 2 * tp + fp + fnn), np.nan)
        prec = np.where(support > 0, _safe_div(tp, tp + fp), np.nan)
        rec = np.where(support > 0, _safe_div(tp, support), np.nan)
        out: Dict[str, np.ndarray] = {}
        all_cols = list(range(len(names)))
        out[f"chexbert_micro_f1_{tag}"], out[f"chexbert_micro_precision_{tag}"], \
            out[f"chexbert_micro_recall_{tag}"] = micro(tp, fp, fnn, all_cols)
        out[f"chexbert_macro_f1_{tag}"] = f1.mean(axis=1)
        if idx5:
            out["chexbert_micro_f1_5"] = micro(tp, fp, fnn, idx5)[0]
            out["chexbert_macro_f1_5"] = f1[:, idx5].mean(axis=1)
        for j, n in enumerate(names):
            out[f"chexbert_f1/{n}"] = f1[:, j]
            out[f"chexbert_precision/{n}"] = prec[:, j]
            out[f"chexbert_recall/{n}"] = rec[:, j]
        return out

    return fn


def chexbert_metric_fns(ref_codes, gen_codes, label_names: Sequence[str] = LABELS) -> Dict[str, MetricFn]:
    """{'u_zero': fn, 'u_ones': fn} from raw codes in ``LABELS`` order."""
    return {pol: chexbert_f1_fn(binarize_chexbert(ref_codes, pol), binarize_chexbert(gen_codes, pol), label_names)
            for pol in POLICIES}


def mean_score_fn(scores, name: str) -> MetricFn:
    """Weighted mean of a per-study score (e.g. RadGraph F1, GREEN) as ``fn(W)``."""
    s = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError(f"{name}: per-study scores must be finite")

    def fn(W=None):
        W = as_weights(W, len(s))
        return {name: _safe_div(W @ s, W.sum(axis=1))}

    return fn


# ------------------------------------------------------------ scorer interfaces
def radgraph_f1(generated: Sequence[str], references: Sequence[str], **kwargs) -> np.ndarray:
    """Per-study RadGraph F1 (partial reward, RRG_scorers implementation; protocol 5.2).

    TODO(Experiment 2+): run the local RadGraph model (StanfordAIMI/RRG_scorers, pinned
    revision + sha256) on GPU, return per-study partial-reward F1 against ``report_target``
    and feed the array to ``mean_score_fn(scores, 'radgraph_f1')``. Text must stay local."""
    raise NotImplementedError("RadGraph F1 is not implemented yet (TODO: local RRG_scorers RadGraph, "
                              "pinned revision + sha256; per-study partial reward).")


def green_score(generated: Sequence[str], references: Sequence[str], **kwargs) -> np.ndarray:
    """Per-study GREEN score (local GREEN-RadLlama2-7b; protocol 5.2).

    TODO(Experiment 2+): run GREEN-RadLlama2-7b locally (pinned revision + sha256, one GPU
    job at a time), return per-study GREEN against ``report_target`` and aggregate with
    ``mean_score_fn(scores, 'green')``. Never call an online API (DUA)."""
    raise NotImplementedError("GREEN is not implemented yet (TODO: local GREEN-RadLlama2-7b, "
                              "pinned revision + sha256).")


# --------------------------------------------------------------- CheXbert runner
def label_texts_with_chexbert(texts: Sequence[str], device: str = "cuda", weights: Optional[Path] = None,
                              cache_path: Optional[Path] = None, max_batch_tokens: int = 8192,
                              progress_every: int = 0):
    """Run the local CheXbert labeler (GPU; imports torch/transformers lazily).

    Returns ``(codes, info)``: codes (n, 14) int8 in ``LABELS`` order, info = labeler
    metadata (checkpoint sha256 etc., no text)."""
    import sys

    from . import REPO_ROOT

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.chexbert_label import CONDITIONS, DEFAULT_WEIGHTS, CheXbertLabeler

    if tuple(CONDITIONS) != CHEXBERT_CONDITIONS:
        raise RuntimeError("scripts/chexbert_label.py CONDITIONS order changed")
    labeler = CheXbertLabeler(Path(weights) if weights else DEFAULT_WEIGHTS, device=device,
                              max_batch_tokens=max_batch_tokens, cache_path=cache_path)
    codes = labeler.label(list(texts), progress_every=progress_every)
    info = labeler.info()
    info["n_truncated"] = labeler.n_truncated
    return chexbert_to_label_order(codes), info
