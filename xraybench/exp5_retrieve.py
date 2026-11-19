"""Experiment 5 retrievers, queries and evidence blocks (DESIGN.md sections 3-4).

* ``BM25``: Okapi BM25 (k1 = 0.9, b = 0.4; Lucene idf ``log(1 + (N - df + 0.5) / (df + 0.5))``) over
  lower-cased alphanumeric tokens without stemming, a short English stop list removed.
* ``cosine_topk``: exact cosine top-k of L2-normalised dense vectors (MedCPT text, RAD-DINO image).
* ``MedCPT``: query encoder (max 64 tokens) / article encoder (``[title, text]``, max 512 tokens),
  CLS vector, L2-normalised (torch imported lazily).
* ``raddino_pooled``: mean of the 145 RAD-DINO tokens (CLS + 12 x 12 pool) of the Exp 2b cache.
* Queries: ``label_query`` (K arms: positive labels + the RadLex preferred names of their frozen
  RIDs; 'normal chest radiograph' when no pathology / device is predicted) and ``label_sentence``
  (A-EX-TXT: one sentence naming the predicted labels).
* ``evidence_block``: ``[E1] text`` lines in rank order, each item capped at 1,200 characters.
* ``ens3_binarise``: K-ENS3 query labels = seed-mean probability >= per-label val F1-max threshold
  (amendment A-E5-1; thresholds fitted on val minus val-hold).

No test data is read here; callers pass arrays.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import LABELS
from .exp5_corpus import EVIDENCE_ITEM_CAP, RADLEX_RIDS, cap_text

BM25_K1, BM25_B = 0.9, 0.4
STOP = frozenset("a an and are as at be by for from has have in is it its of on or that the this to was were with "
                 "which there their these those been not no but can may also into than such".split())
NORMAL_QUERY = "normal chest radiograph"
# RadLex preferred names of the frozen RIDs (RadLex 4.3), used in K queries
RADLEX_NAMES: Dict[str, Tuple[str, ...]] = {
    "Atelectasis": ("atelectasis",), "Cardiomegaly": (), "Consolidation": ("consolidation",),
    "Edema": ("pulmonary edema",), "Enlarged Cardiomediastinum": (), "Fracture": ("fracture",),
    "Lung Lesion": ("pulmonary nodule",), "Lung Opacity": ("opacity", "ground-glass opacity"), "No Finding": (),
    "Pleural Effusion": ("pleural effusion",), "Pleural Other": ("pleural plaque",), "Pneumonia": ("pneumonia",),
    "Pneumothorax": ("pneumothorax",),
    "Support Devices": ("central venous catheter", "endotracheal tube", "nasogastric tube", "pacemaker"),
}
assert set(RADLEX_NAMES) == set(RADLEX_RIDS)


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: Sequence[str], k1: float = BM25_K1, b: float = BM25_B):
        from scipy import sparse

        self.k1, self.b = k1, b
        toks = [tokenize(d) for d in docs]
        vocab: Dict[str, int] = {}
        rows, cols, vals = [], [], []
        for i, ts in enumerate(toks):
            for w, c in Counter(ts).items():
                j = vocab.setdefault(w, len(vocab))
                rows.append(i)
                cols.append(j)
                vals.append(c)
        self.vocab = vocab
        n = len(docs)
        tf = sparse.csr_matrix((np.asarray(vals, dtype=np.float64), (rows, cols)), shape=(n, len(vocab)))
        dl = np.asarray([len(t) for t in toks], dtype=np.float64)
        avg = dl.mean() if n else 1.0
        df = np.bincount(np.asarray(cols, dtype=np.int64), minlength=len(vocab)).astype(np.float64)
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5))
        tf = tf.tocoo()
        norm = k1 * (1 - b + b * dl[tf.row] / avg)
        w = tf.data * (k1 + 1) / (tf.data + norm) * self.idf[tf.col]
        self.W = sparse.csc_matrix((w, (tf.row, tf.col)), shape=(n, len(vocab)))
        self.n = n

    def scores(self, query: str) -> np.ndarray:
        idx = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        # each query term counted once (query term frequency is not used)
        if not idx:
            return np.zeros(self.n)
        return np.asarray(self.W[:, idx].sum(axis=1)).ravel()

    def topk(self, query: str, k: int) -> Tuple[np.ndarray, np.ndarray]:
        s = self.scores(query)
        order = np.lexsort((np.arange(self.n), -s))[:k]        # ties -> lower index
        return order, s[order]


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cosine_topk(Q: np.ndarray, D: np.ndarray, k: int, batch: int = 1024,
                exclude: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Exact top-k by cosine (inputs need not be normalised). ``exclude`` (len(D) bool) removes items."""
    Qn, Dn = l2norm(Q), l2norm(D)
    idx = np.zeros((len(Qn), k), dtype=np.int64)
    sim = np.zeros((len(Qn), k), dtype=np.float32)
    for lo in range(0, len(Qn), batch):
        S = Qn[lo:lo + batch] @ Dn.T
        if exclude is not None:
            S[:, exclude] = -np.inf
        part = np.argpartition(-S, kth=min(k, S.shape[1] - 1), axis=1)[:, :k + 8]
        ps = np.take_along_axis(S, part, axis=1)
        o = np.lexsort((part, -ps), axis=1)[:, :k]          # by score desc, then index asc
        idx[lo:lo + batch] = np.take_along_axis(part, o, axis=1)
        sim[lo:lo + batch] = np.take_along_axis(ps, o, axis=1)
    return idx, sim


def raddino_pooled(tokens: np.ndarray) -> np.ndarray:
    """(N, 145, 768) -> (N, 768) mean over tokens, float32."""
    return np.asarray(tokens, dtype=np.float32).mean(axis=1)


# ---------------------------------------------------------------- queries
def label_query(labels: Sequence[str]) -> str:
    labs = [l for l in LABELS if l in set(labels) and l != "No Finding"]
    if not labs:
        return NORMAL_QUERY
    parts = []
    for l in labs:
        parts.append(l.lower())
        parts += [n for n in RADLEX_NAMES[l] if n != l.lower()]
    return " ".join(parts)


def label_sentence(labels: Sequence[str]) -> str:
    labs = [l.lower() for l in LABELS if l in set(labels) and l != "No Finding"]
    if not labs:
        return "Chest radiograph with no acute cardiopulmonary abnormality."
    return "Chest radiograph showing " + ", ".join(labs) + "."


def evidence_block(texts: Sequence[str], cap: int = EVIDENCE_ITEM_CAP) -> str:
    return "\n".join(f"[E{i + 1}] {cap_text(t, cap)}" for i, t in enumerate(texts))


# ---------------------------------------------------------------- K-ENS3 query labels (A-E5-1)
def f1max_thresholds(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Per-label threshold maximising F1 (protocol 5.1 rule of ``metrics.f1_optimal_threshold``)."""
    from .metrics import f1_optimal_threshold

    return np.array([f1_optimal_threshold(Y[:, j], P[:, j])["threshold"] for j in range(Y.shape[1])])


def ens3_binarise(P: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return (np.asarray(P) >= np.asarray(thresholds)[None, :]).astype(np.int8)


def positives(row: np.ndarray) -> List[str]:
    return [l for l, v in zip(LABELS, row) if int(v) == 1]


# ---------------------------------------------------------------- MedCPT (GPU / CPU; lazy torch)
class MedCPT:
    def __init__(self, query_dir, article_dir, device: str = "cuda", fp16: bool = True):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch, self.device = torch, device
        dt = torch.float16 if (fp16 and device.startswith("cuda")) else torch.float32
        self.qt, self.at = AutoTokenizer.from_pretrained(query_dir), AutoTokenizer.from_pretrained(article_dir)
        self.qm = AutoModel.from_pretrained(query_dir, torch_dtype=dt).to(device).eval()
        self.am = AutoModel.from_pretrained(article_dir, torch_dtype=dt).to(device).eval()

    def _enc(self, model, enc_inputs) -> np.ndarray:
        with self.torch.no_grad():
            enc_inputs = {k: v.to(self.device) for k, v in enc_inputs.items()}
            return model(**enc_inputs).last_hidden_state[:, 0, :].float().cpu().numpy()

    def queries(self, texts: Sequence[str], batch: int = 256) -> np.ndarray:
        out = [self._enc(self.qm, self.qt(list(texts[i:i + batch]), truncation=True, padding=True, max_length=64,
                                          return_tensors="pt")) for i in range(0, len(texts), batch)]
        return l2norm(np.concatenate(out)) if out else np.zeros((0, 768), np.float32)

    def articles(self, titles: Sequence[str], texts: Sequence[str], batch: int = 64) -> np.ndarray:
        pairs = [[a, b] for a, b in zip(titles, texts)]
        order = np.argsort([len(b) for b in texts])         # length-sorted batches (padding), restored below
        out = np.zeros((len(pairs), 768), np.float32)
        for i in range(0, len(order), batch):
            ix = order[i:i + batch]
            enc = self.at([pairs[j] for j in ix], truncation=True, padding=True, max_length=512, return_tensors="pt")
            out[ix] = self._enc(self.am, enc)
        return l2norm(out)
