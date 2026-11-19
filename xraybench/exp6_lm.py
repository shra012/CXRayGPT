"""Experiment 6, signal U4: teacher-forced rescoring of stored generated reports (DESIGN_DRAFT 4).

One forward pass per study of the *same* model, prompt and image tokens as at generation, with the
stored report text as the continuation. Nothing is generated and the frozen generations are not
altered. Per study (aggregates of the per-token values; no token or text is returned):

* ``tok_n``: number of scored report tokens (the stop tokens ``###`` that ended the stored report are
  scored separately as ``stop_nll`` and excluded from the report statistics);
* ``tok_nll_mean`` / ``tok_nll_max`` / ``tok_nll_sum``: negative log-likelihood (nats) of the report tokens;
* ``tok_ent_mean`` / ``tok_ent_max``: predictive entropy (nats) of the next-token distribution at those
  positions;
* ``tok_nll_mean_find`` (exploratory): mean NLL over tokens of *finding* sentences, i.e. sentences
  without a negation / normality cue (:data:`NEGATION_CUES`); NaN when the report has none.

The stored text is post-processed (cut at ``###``, stripped), so its re-tokenisation can differ
from the generated ids at the boundary; that is inherent to rescoring stored text and is the same
for every system and split.

Pure helpers (sentence spans, token-to-sentence mapping, per-row statistics) are torch-free so the
tests can check them without a model.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

NEGATION_CUES = ("no ", "not ", "without", "negative", "normal", "unremarkable", "clear", "resolved",
                 "absent", "free of")
STAT_COLUMNS = ("tok_n", "tok_nll_mean", "tok_nll_max", "tok_nll_sum", "tok_ent_mean", "tok_ent_max",
                "tok_nll_mean_find", "stop_nll")
_SENT = re.compile(r"[^.!?\n]+[.!?]?")


def sentence_spans(text: str) -> List[Tuple[int, int, bool]]:
    """(start, end, is_finding) character spans of the sentences of ``text``."""
    out = []
    for m in _SENT.finditer(text):
        s = m.group(0)
        if not s.strip():
            continue
        low = " " + s.lower().strip() + " "
        finding = not any(c in low for c in NEGATION_CUES)
        out.append((m.start(), m.end(), finding))
    return out


def token_char_ends(tokenizer, ids: Sequence[int]) -> List[int]:
    """Character length of ``decode(ids[:i+1])`` for every i (maps tokens to text positions).

    Fast path for SentencePiece tokenizers: cumulative lengths of the pieces (``▁`` = space), used only when
    the joined pieces reproduce ``decode(ids)`` exactly (up to a leading space); otherwise the exact
    prefix-decoding path."""
    conv = getattr(tokenizer, "convert_ids_to_tokens", None)
    if conv is not None:
        pieces = [str(t).replace("\u2581", " ") for t in conv(list(ids))]
        joined = "".join(pieces)
        full = tokenizer.decode(list(ids), skip_special_tokens=True)
        if joined.lstrip(" ") == full.lstrip(" ") and not any(p.startswith("<0x") for p in pieces):
            lead = len(joined) - len(joined.lstrip(" ")) - (len(full) - len(full.lstrip(" ")))
            out, c = [], 0
            for piece in pieces:
                c += len(piece)
                out.append(max(c - lead, 0))
            return out
    ends = []
    for i in range(len(ids)):
        ends.append(len(tokenizer.decode(list(ids[: i + 1]), skip_special_tokens=True)))
    return ends


def finding_mask(text: str, tokenizer, ids: Sequence[int]) -> np.ndarray:
    """Boolean per token: the token ends inside a finding sentence."""
    spans = sentence_spans(text)
    ends = token_char_ends(tokenizer, ids)
    decoded = tokenizer.decode(list(ids), skip_special_tokens=True)
    # the decoded text may carry a leading space the stored text does not have: align by offset
    off = len(decoded) - len(decoded.lstrip()) - (len(text) - len(text.lstrip()))
    mask = np.zeros(len(ids), dtype=bool)
    for i, e in enumerate(ends):
        pos = max(e - off - 1, 0)
        for a, b, f in spans:
            if a <= pos < b:
                mask[i] = f
                break
    return mask


def row_stats(nll: np.ndarray, ent: np.ndarray, n_report: int, find: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Statistics of one row: ``nll``/``ent`` over all scored target tokens (report tokens first, then the
    stop tokens); ``n_report`` = number of report tokens."""
    r_nll, r_ent = nll[:n_report], ent[:n_report]
    stop = nll[n_report:]
    out = {"tok_n": int(n_report),
           "tok_nll_mean": float(r_nll.mean()) if n_report else math.nan,
           "tok_nll_max": float(r_nll.max()) if n_report else math.nan,
           "tok_nll_sum": float(r_nll.sum()) if n_report else 0.0,
           "tok_ent_mean": float(r_ent.mean()) if n_report else math.nan,
           "tok_ent_max": float(r_ent.max()) if n_report else math.nan,
           "stop_nll": float(stop.sum()) if len(stop) else math.nan}
    if find is not None and n_report and find[:n_report].any():
        out["tok_nll_mean_find"] = float(r_nll[find[:n_report]].mean())
    else:
        out["tok_nll_mean_find"] = math.nan
    return out


def rescore_batch(model, prompts, visual, texts: Sequence[str], *, with_findings: bool = True) -> List[Dict[str, float]]:
    """Teacher-forced statistics for one batch (``model``: an ``XRayGenerator`` / ``MultiSourceGenerator``).

    The sequence is built by the model's own ``build_sequences`` (right padding, training layout:
    BOS, prompt halves, projected image tokens, report tokens + the stop ids), so the scored
    positions are exactly the positions the generator was trained on."""
    import torch

    img = model.project(visual) if (model.variant.use_image and visual is not None) else None
    embeds, mask, labels, _ = model.build_sequences(prompts, img, list(texts), pad_side="right")
    out = model.llm(inputs_embeds=embeds, attention_mask=mask, return_dict=True, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    tgt = labels[:, 1:]
    logp = torch.log_softmax(logits, dim=-1)
    valid = tgt != -100
    nll = -logp.gather(-1, tgt.clamp(min=0)[..., None]).squeeze(-1)
    ent = -(logp.exp() * logp).sum(-1)
    n_end = len(model.end_ids)
    res = []
    for i, text in enumerate(texts):
        v = valid[i]
        a = nll[i][v].cpu().numpy().astype(np.float64)
        e = ent[i][v].cpu().numpy().astype(np.float64)
        n_rep = len(a) - n_end
        find = None
        if with_findings and n_rep > 0:
            ids = model.target_ids(text)[:n_rep]
            find = finding_mask(str(text).strip(), model.tokenizer, ids)
        res.append(row_stats(a, e, n_rep, find))
    return res
