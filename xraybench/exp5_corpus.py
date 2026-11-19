"""Experiment 5 corpora: knowledge corpus K (public, licensed text) and exemplar corpus E (MIMIC train).

DESIGN.md section 2. Pure Python / numpy (no torch), so every rule here is unit-tested on the CPU.

Corpus K (section 2.1, D1 default): PMC Open Access articles with a CC BY / CC0 licence (Europe PMC
REST API, a frozen query per CheXbert label, top ``PMC_PER_LABEL`` by citation count), Wikipedia
articles (frozen titles per label concept, current revision at fetch time; the revision id is the
snapshot) and RadLex 4.3 term definitions (frozen RIDs and their direct children). Every chunk record
carries ``CHUNK_FIELDS``.

Construction rules (fixed before any retrieval run):

* text is whitespace-normalised (``normalise``); chunks follow the legacy ``sentence`` strategy at
  600 characters (``CXRayGPT1/rag.py::chunk_text``, the Exp 2 val choice), with character offsets into
  the normalised source text;
* exact duplicates (same normalised lower-case text) and near duplicates (word 5-gram shingle
  Jaccard >= ``NEAR_DUP_JACCARD``, MinHash candidates verified exactly) are removed, keeping the
  first chunk in ``chunk_id`` order;
* chunk ``labels`` come from ``LabelLexicon`` (``label_rule_version``): the CheXpert-labeler mention
  phrases (MIT, pinned commit) plus the RadLex preferred names and synonyms of ``RADLEX_RIDS`` and
  their direct children; never by hand, never from a MIMIC label. "No Finding" is not assigned to
  K chunks (the K metrics use the 12 pathology labels only).

Corpus E (section 2.2): locked-train studies only (assertion L1, ``assert_train_only``).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import LABELS, REPO_ROOT

LABEL_RULE_VERSION = "exp5-lexicon-v1 (chexpert-labeler mention phrases + RadLex 4.3 RIDs and direct children)"
CHUNK_CHARS = 600
EVIDENCE_ITEM_CAP = 1200
NEAR_DUP_JACCARD = 0.8
SHINGLE = 5
PMC_PER_LABEL = 15
PATHOLOGY_LABELS = tuple(l for l in LABELS if l not in ("No Finding", "Support Devices"))   # 12
CHUNK_FIELDS = ("chunk_id", "source", "source_id", "url", "licence", "retrieved_utc", "source_version",
                "sha256_of_source_text", "char_start", "char_end", "labels", "label_rule_version", "title", "text")

CHEXPERT_PHRASES_DIR = REPO_ROOT / "data" / "external" / "chexpert-labeler-phrases" / "mention"
RADLEX_CSV = REPO_ROOT / "data" / "external" / "radlex-4.3" / "Radlex.csv"

# ---------------------------------------------------------------- frozen source definitions
CHEST_TERMS = ("chest radiograph", "chest x-ray", "chest radiography", "chest film")
PMC_TERMS: Dict[str, Tuple[str, ...]] = {
    "Atelectasis": ("atelectasis", "lung collapse"),
    "Cardiomegaly": ("cardiomegaly", "cardiac enlargement", "cardiothoracic ratio"),
    "Consolidation": ("consolidation",),
    "Edema": ("pulmonary edema", "pulmonary oedema", "pulmonary congestion"),
    "Enlarged Cardiomediastinum": ("widened mediastinum", "mediastinal widening", "cardiomediastinal"),
    "Fracture": ("rib fracture", "rib fractures", "fracture"),
    "Lung Lesion": ("pulmonary nodule", "lung nodule", "lung mass", "lung cancer"),
    "Lung Opacity": ("opacity", "opacities", "infiltrate"),
    "No Finding": ("normal chest radiograph", "normal chest x-ray", "interpretation"),
    "Pleural Effusion": ("pleural effusion",),
    "Pleural Other": ("pleural thickening", "pleural plaque", "pleural plaques"),
    "Pneumonia": ("pneumonia",),
    "Pneumothorax": ("pneumothorax",),
    "Support Devices": ("central venous catheter", "endotracheal tube", "nasogastric tube", "pacemaker",
                        "chest tube", "catheter position", "tube position"),
}
WIKI_TITLES: Dict[str, Tuple[str, ...]] = {
    "Atelectasis": ("Atelectasis",),
    "Cardiomegaly": ("Cardiomegaly",),
    "Consolidation": ("Pulmonary consolidation",),
    "Edema": ("Pulmonary edema",),
    "Enlarged Cardiomediastinum": ("Mediastinum",),
    "Fracture": ("Rib fracture",),
    "Lung Lesion": ("Lung nodule",),
    "Lung Opacity": ("Ground-glass opacity", "Pulmonary infiltrate"),
    "No Finding": ("Chest radiograph",),
    "Pleural Effusion": ("Pleural effusion",),
    "Pleural Other": ("Pleural thickening",),
    "Pneumonia": ("Pneumonia",),
    "Pneumothorax": ("Pneumothorax",),
    "Support Devices": ("Central venous catheter", "Tracheal intubation", "Nasogastric intubation",
                        "Artificial cardiac pacemaker", "Chest tube"),
}
RADLEX_RIDS: Dict[str, Tuple[str, ...]] = {
    "Atelectasis": ("RID28493",),
    "Cardiomegaly": (),
    "Consolidation": ("RID43255",),
    "Edema": ("RID4866",),
    "Enlarged Cardiomediastinum": (),
    "Fracture": ("RID4650",),
    "Lung Lesion": ("RID50149",),
    "Lung Opacity": ("RID28530", "RID28531"),
    "No Finding": (),
    "Pleural Effusion": ("RID34539",),
    "Pleural Other": ("RID43269",),
    "Pneumonia": ("RID5350",),
    "Pneumothorax": ("RID5352",),
    "Support Devices": ("RID5578", "RID5557", "RID5566", "RID5436"),
}
LICENCES = {"pmc_oa": {"cc by": "CC-BY-4.0", "cc0": "CC0-1.0"}, "wikipedia": "CC-BY-SA-4.0",
            "radlex": "LicenseRef-RadLex-2.1"}


def pmc_query(label: str) -> str:
    """Frozen Europe PMC query for one label (sorted by citation count at fetch time)."""
    terms = " OR ".join(f'TITLE_ABS:"{t}"' for t in PMC_TERMS[label])
    chest = " OR ".join(f'TITLE_ABS:"{t}"' for t in CHEST_TERMS)
    return f'({terms}) AND ({chest}) AND OPEN_ACCESS:y AND IN_EPMC:y AND HAS_FT:y AND (LICENSE:"cc by" OR LICENSE:"cc0")'


def source_definitions() -> Dict[str, object]:
    """Everything that defines K, hashed into the manifest."""
    return {"pmc_terms": PMC_TERMS, "chest_terms": CHEST_TERMS, "pmc_per_label": PMC_PER_LABEL,
            "pmc_sort": "CITED desc", "pmc_queries": {l: pmc_query(l) for l in LABELS}, "wiki_titles": WIKI_TITLES,
            "radlex_rids": RADLEX_RIDS, "chunk_chars": CHUNK_CHARS, "near_dup_jaccard": NEAR_DUP_JACCARD,
            "shingle": SHINGLE, "label_rule_version": LABEL_RULE_VERSION}


def definitions_sha256() -> str:
    return hashlib.sha256(json.dumps(source_definitions(), sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- text and chunks
def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sentence_chunks(text: str, max_chars: int = CHUNK_CHARS) -> List[Tuple[int, int]]:
    """(start, end) offsets into ``normalise(text)``; same chunks as legacy ``chunk_text(strategy='sentence')``."""
    t = normalise(text)
    if not t:
        return []
    if len(t) <= max_chars:
        return [(0, len(t))]
    spans, pos = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+", t):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(t)))
    spans = [(a, b) for a, b in spans if b > a]
    out: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = None
    for a, b in spans:
        if cur is None:
            cur = (a, b)
        elif b - cur[0] <= max_chars:            # "current + ' ' + sent" has length b - cur_start
            cur = (cur[0], b)
        else:
            out.append(cur)
            cur = (a, b)
    if cur is not None:
        out.append(cur)
    return out or [(0, min(len(t), max_chars))]


def cap_text(text: str, cap: int = EVIDENCE_ITEM_CAP) -> str:
    """Evidence item cap (section 3): whole sentences up to ``cap`` characters, else a hard cut."""
    t = normalise(text)
    if len(t) <= cap:
        return t
    spans = sentence_chunks(t, cap)
    a, b = spans[0]
    return t[a:b] if b - a <= cap else t[:cap]


# ---------------------------------------------------------------- labels
@dataclass
class LabelLexicon:
    """Frozen label rule: label -> phrases. CheXpert phrases are substring patterns (``_`` = space,
    as in the CheXpert labeler); RadLex names are whole-word patterns."""

    substr: Dict[str, Tuple[str, ...]]
    words: Dict[str, Tuple[str, ...]]

    @classmethod
    def build(cls, chexpert_dir: Path = CHEXPERT_PHRASES_DIR, radlex_csv: Optional[Path] = RADLEX_CSV) -> "LabelLexicon":
        substr: Dict[str, Tuple[str, ...]] = {}
        for lab in LABELS:
            if lab == "No Finding":           # no_finding.txt lists *other* findings, not a No Finding mention
                substr[lab] = ()
                continue
            f = Path(chexpert_dir) / (lab.lower().replace(" ", "_") + ".txt")
            ph = [p.strip().lower().replace("_", " ") for p in f.read_text().splitlines() if p.strip()]
            substr[lab] = tuple(sorted(set(ph)))
        words = {lab: tuple(sorted(radlex_terms(RADLEX_RIDS[lab], radlex_csv))) if radlex_csv else ()
                 for lab in LABELS}
        return cls(substr, words)

    def labels(self, text: str) -> List[str]:
        t = " " + normalise(text).lower() + " "
        out = []
        for lab in LABELS:
            if lab == "No Finding":
                continue
            hit = any(p in t for p in self.substr.get(lab, ()))
            if not hit:
                hit = any(re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", t) for w in self.words.get(lab, ()))
            if hit:
                out.append(lab)
        return out

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps({"substr": self.substr, "words": self.words}, sort_keys=True).encode()).hexdigest()


def _radlex_table(radlex_csv: Path):
    import pandas as pd

    d = pd.read_csv(radlex_csv, usecols=["Class ID", "Preferred Label", "Synonyms", "Definitions", "Obsolete", "Parents"],
                    dtype=str, keep_default_na=False)
    d["rid"] = d["Class ID"].str.rsplit("/", n=1).str[-1]
    d["parent_rids"] = d["Parents"].apply(lambda s: [p.rsplit("/", 1)[-1] for p in s.split("|") if p])
    return d[d["Obsolete"].str.upper() != "TRUE"]


def radlex_rows(rids: Iterable[str], radlex_csv: Path = RADLEX_CSV):
    """Rows of the given RIDs and of their direct children."""
    rids = set(rids)
    if not rids:
        return []
    d = _radlex_table(radlex_csv)
    sel = d[d["rid"].isin(rids) | d["parent_rids"].apply(lambda ps: bool(rids & set(ps)))]
    return sel.sort_values("rid").to_dict("records")


def radlex_terms(rids: Iterable[str], radlex_csv: Path = RADLEX_CSV) -> List[str]:
    out = set()
    for r in radlex_rows(rids, radlex_csv):
        for i, t in enumerate([r["Preferred Label"], *r["Synonyms"].split("|")]):
            t = normalise(t).lower()
            # drop empty / 1-3 character abbreviations; single-word synonyms (e.g. 'pneumo') only as preferred names
            if len(t) >= 4 and re.search(r"[a-z]", t) and (i == 0 or " " in t or "-" in t):
                out.add(t)
    return sorted(out)


# ---------------------------------------------------------------- de-duplication
def _shingles(text: str, n: int = SHINGLE) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    if len(w) < n:
        return {" ".join(w)} if w else set()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def dedup_keep(texts: Sequence[str], threshold: float = NEAR_DUP_JACCARD, n_perm: int = 64, bands: int = 16,
               seed: int = 20261015) -> Tuple[np.ndarray, Dict[str, int]]:
    """Keep mask (first occurrence wins): exact duplicates of the lower-cased normalised text, then near
    duplicates (shingle Jaccard >= threshold; MinHash LSH candidates, verified exactly)."""
    n = len(texts)
    keep = np.ones(n, dtype=bool)
    seen: Dict[str, int] = {}
    n_exact = 0
    for i, t in enumerate(texts):
        h = sha256_text(normalise(t).lower())
        if h in seen:
            keep[i] = False
            n_exact += 1
        else:
            seen[h] = i
    sh = [_shingles(t) for t in texts]
    rng = np.random.default_rng(seed)
    p = (1 << 61) - 1
    a = rng.integers(1, p, size=n_perm, dtype=np.int64).astype(object)
    b = rng.integers(0, p, size=n_perm, dtype=np.int64).astype(object)
    rows = n_perm // bands
    buckets: Dict[Tuple[int, bytes], List[int]] = {}
    n_near = 0
    for i in range(n):
        if not keep[i] or not sh[i]:
            continue
        hs = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") for s in sh[i]]
        sig = [min((int(a[k]) * h + int(b[k])) % p for h in hs) for k in range(n_perm)]
        cands = set()
        keys = []
        for bd in range(bands):
            key = (bd, hashlib.blake2b(repr(sig[bd * rows:(bd + 1) * rows]).encode(), digest_size=8).digest())
            keys.append(key)
            cands.update(buckets.get(key, ()))
        if any(jaccard(sh[i], sh[j]) >= threshold for j in sorted(cands)):
            keep[i] = False
            n_near += 1
            continue
        for key in keys:
            buckets.setdefault(key, []).append(i)
    return keep, {"n_in": n, "exact_removed": n_exact, "near_removed": n_near, "n_kept": int(keep.sum())}


# ---------------------------------------------------------------- chunk records
def make_chunks(doc: Mapping[str, object], lexicon: LabelLexicon, start_index: int = 0) -> List[Dict[str, object]]:
    """Chunk one source document (``source, source_id, url, licence, retrieved_utc, source_version, title,
    text``) into records with ``CHUNK_FIELDS``."""
    t = normalise(doc["text"])
    src_sha = sha256_text(t)
    out = []
    for j, (a, b) in enumerate(sentence_chunks(t)):
        text = t[a:b]
        out.append({"chunk_id": f"K{start_index + j:06d}", "source": doc["source"], "source_id": doc["source_id"],
                    "url": doc["url"], "licence": doc["licence"], "retrieved_utc": doc["retrieved_utc"],
                    "source_version": doc["source_version"], "sha256_of_source_text": src_sha, "char_start": a,
                    "char_end": b, "labels": lexicon.labels(text), "label_rule_version": LABEL_RULE_VERSION,
                    "title": doc.get("title", ""), "text": text})
    return out


def corpus_manifest(chunks: Sequence[Mapping[str, object]], docs: Sequence[Mapping[str, object]],
                    dedup_stats: Mapping[str, int], lexicon: LabelLexicon, chunks_sha256: str) -> Dict[str, object]:
    """Aggregates only (no chunk text): counts by source / licence / label, hashes."""
    from collections import Counter

    by_src = Counter(c["source"] for c in chunks)
    by_lic = Counter(c["licence"] for c in chunks)
    docs_by_src = Counter(d["source"] for d in docs)
    lab = Counter(l for c in chunks for l in c["labels"])
    n_unlab = sum(1 for c in chunks if not c["labels"])
    lens = np.array([len(c["text"]) for c in chunks]) if chunks else np.zeros(1)
    return {"definitions_sha256": definitions_sha256(), "definitions": source_definitions(),
            "lexicon_sha256": lexicon.sha256(), "label_rule_version": LABEL_RULE_VERSION,
            "n_documents": len(docs), "documents_by_source": dict(docs_by_src), "n_chunks": len(chunks),
            "chunks_by_source": dict(by_src), "chunks_by_licence": dict(by_lic), "chunks_by_label": dict(lab),
            "chunks_without_label": n_unlab, "chunk_chars": {"mean": float(lens.mean()), "max": int(lens.max())},
            "dedup": dict(dedup_stats), "chunks_sha256": chunks_sha256,
            "documents": [{k: d[k] for k in ("source", "source_id", "url", "licence", "retrieved_utc", "source_version",
                                              "sha256_of_source_text", "label_query")} for d in docs]}


# ---------------------------------------------------------------- corpus E
class LeakageError(RuntimeError):
    """An exemplar corpus contains a non-train study or patient (L1)."""


def assert_train_only(e_study_ids: Sequence[str], e_subject_ids: Sequence[str], manifest_split: Mapping[str, str],
                      manifest_subject: Mapping[str, str], heldout_subjects: Iterable[str] = ()) -> None:
    """L1: every exemplar is a locked-train study; no exemplar patient appears in val / test or a held-out set."""
    bad = [s for s in e_study_ids if manifest_split.get(str(s)) != "train"]
    if bad:
        raise LeakageError(f"{len(bad)} exemplar studies are not locked-train")
    non_train_subj = {str(manifest_subject[s]) for s, sp in manifest_split.items() if sp != "train"}
    held = {str(x) for x in heldout_subjects}
    clash = {str(x) for x in e_subject_ids} & (non_train_subj | held)
    if clash:
        raise LeakageError(f"{len(clash)} exemplar patients also appear outside locked train")


def exclude_same_patient(neighbours: np.ndarray, e_subjects: np.ndarray, query_subjects: np.ndarray) -> np.ndarray:
    """L2 (training-time retrieval): mask (True = allowed) dropping exemplars of the query's own patient."""
    return e_subjects[neighbours] != query_subjects[:, None]
