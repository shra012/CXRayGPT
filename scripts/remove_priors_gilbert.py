#!/usr/bin/env python3
"""Experiment 1: candidate report targets with GILBERT prior-reference removal.

Implements the CXR-PRO / CXR-ReDonE token-classification approach (Ramesh, Chi,
Rajpurkar, ML4H 2022, arXiv 2210.06340): the BioBERT token classifier
``rajpurkarlab/gilbert`` labels each wordpiece KEEP/REMOVE and REMOVE tokens
(references to prior studies) are dropped.

Upstream reference (github.com/rajpurkarlab/CXR-ReDonE, remove_prior_refs.py)::

    for sentence in report.split("."):
        p = pipe(sentence)                     # aggregation_strategy="simple"
        string = " ".join(item["word"] for item in p if item["entity_group"] == "KEEP")
        ret += string.replace("redemonstrate", "demonstrate").capitalize() + ". "

Differences of the production output (``target_gilbert``) from upstream, all of
which leave the model's KEEP/REMOVE decisions unchanged:

* Sentences come from ``CXRayGPT1.cohort.SENTENCE_SPLIT_RE`` instead of
  ``str.split(".")`` so decimals ("1.5 cm") and list numbers ("1.") are not cut.
  The terminal "." is stripped before inference (upstream never shows the model
  the period) and re-attached afterwards.
* Detokenization: KEEP text is copied from the original sentence via the fast
  tokenizer's character offsets (runs of consecutive KEEP tokens become one
  verbatim span) instead of joining ``item['word']`` strings, which inserts
  spaces around punctuation/hyphens and can emit "##" pieces.
* Word-level decisions: GILBERT often labels wordpieces of one word differently
  ("worsened" -> R,K would leave "ened"; upstream emits "##ened"). Production uses
  HF ``aggregation_strategy="average"`` semantics (mean KEEP probability over the
  word's pieces). The faithful comparison below keeps token-level decisions.
* Original casing is kept (upstream ``str.capitalize()`` lowercases everything
  after the first character); only the first character is upper-cased.
  ``redemonstrat*`` -> ``demonstrat*`` is applied case-insensitively.
* Sentences with no KEEP alphanumeric content are dropped instead of leaving
  an empty ". " fragment.

A faithful re-implementation of the upstream function (HF pipeline, CPU, fp32)
is run on a sample and compared with the offset-based reconstruction on the
same "."-split inputs (``faithful_vs_offset_sample.csv``).

Outputs (experiments/experiment1/report_targets/):
  targets_v1.csv.gz, targets_v1_summary.json, fp16_vs_fp32_sample.csv,
  faithful_vs_offset_sample.csv, audit_sample_200.csv, vram_log.csv,
  checksums.sha256

Usage:
    python -I scripts/remove_priors_gilbert.py [--root /path/to/XRayGpt]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CXRayGPT1.cohort import (  # noqa: E402
    FINAL_REPORT_RE,
    SECTION_HEADER_RE,
    SENTENCE_SPLIT_RE,
    _canonical_section,
    _read_original_report,
    clean_report_target,
    extract_report_sections,
    is_lateral_view_sentence,
)

MODEL_ID = "rajpurkarlab/gilbert"
# HF commit of rajpurkarlab/gilbert (last modified 2022-11-14); pinned for reproducibility.
MODEL_REVISION = "1f2165b5dc1b4a3b6d22b97cebbeee6edbcd199c"
# LFS sha256 of pytorch_model.bin at MODEL_REVISION (from the HF API); verified on load.
WEIGHTS_SHA256 = "da2b38762ed6c31f929accce794aab5d489802786fb938d7f0e5d8ddd46d5030"
SEED = 20261015
MAX_TOKENS = 512

# Temporal / prior-study lexicon. CORE terms are the reporting lexicon; EXTENDED
# terms are reported separately (more ambiguous, e.g. "remains", "change").
TEMPORAL_LEXICON_CORE = {
    "improv*": r"\bimprov\w*",
    "worsen*": r"\bworsen\w*",
    "decreas*": r"\bdecreas\w*",
    "increas*": r"\bincreas\w*",
    "stable": r"\bstable\b",
    "unchanged": r"\bunchanged\b",
    "again": r"\bagain\b",
    "redemonstrat*": r"\bre-?demonstrat\w*",
    "persist*": r"\bpersist\w*",
    "resolv*": r"\bresolv\w*",
    "interval": r"\binterval\w*",
    "previous*": r"\bprevious\w*",
    "prior": r"\bpriors?\b",
    "compar*": r"\bcompar\w*",
    "since": r"\bsince\b",
    "no longer": r"\bno\s+longer\b",
    "new": r"\bnew(?:ly)?\b",
}
TEMPORAL_LEXICON_EXTENDED = {
    "chang*": r"\bchang\w*",
    "remain*": r"\bremain\w*",
    "progress*": r"\bprogress\w*",
    "recurr*": r"\brecurr\w*",
    "resolution": r"\bresolution\b",
    "stabl*(other)": r"\bstabl(?!e\b)\w*",
}
TEMPORAL_RES = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in {**TEMPORAL_LEXICON_CORE, **TEMPORAL_LEXICON_EXTENDED}.items()
}
TEMPORAL_CORE_ANY_RE = re.compile("|".join(TEMPORAL_LEXICON_CORE.values()), re.IGNORECASE)

REDEMONSTRATE_RE = re.compile(r"\b(r)(e)-?(demonstrat)", re.IGNORECASE)
WORD_RE = re.compile(r"[A-Za-z0-9]+")
_EDGE_JUNK_LEAD = re.compile(r"^[\s,;:/\-)\]]+")
_EDGE_JUNK_TRAIL = re.compile(r"[\s,;:/\-(\[]+$")


# --------------------------------------------------------------------------- utils
def sha256_file(path: Path, block: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_sentences(text: str) -> List[str]:
    return [part.strip() for part in SENTENCE_SPLIT_RE.split(str(text or "")) if part.strip()]


def remove_lateral_sentences(text: str) -> Tuple[str, int]:
    sentences = split_sentences(text)
    kept = [s for s in sentences if not is_lateral_view_sentence(s)]
    return " ".join(kept).strip(), len(sentences) - len(kept)


def temporal_hits(text: str) -> Dict[str, bool]:
    return {name: bool(rx.search(text or "")) for name, rx in TEMPORAL_RES.items()}


def has_core_temporal(text: str) -> bool:
    return bool(TEMPORAL_CORE_ANY_RE.search(text or ""))


def content_words(text: str) -> List[str]:
    """Lower-cased alphanumeric word sequence (punctuation/spacing/'##' ignored)."""
    return WORD_RE.findall(str(text or "").replace("##", "").lower())


def section_bodies(text: str) -> Dict[str, str]:
    """Canonical section name -> concatenated body text (cohort.py header rules)."""
    source = str(text or "")
    boundaries = []
    for match in SECTION_HEADER_RE.finditer(source):
        name = match.group("name")
        line_start = source.rfind("\n", 0, match.start()) + 1
        at_line_start = not source[line_start : match.start()].strip()
        if not (name.isupper() or (at_line_start and name[:1].isupper())):
            continue
        boundaries.append((match.start(), match.end(), _canonical_section(name)))
    marker = FINAL_REPORT_RE.search(source)
    if marker:
        boundaries.append((marker.start(), marker.end(), "preamble"))
    boundaries.sort()
    bodies: Dict[str, List[str]] = {}
    for index, (_, end, canonical) in enumerate(boundaries):
        stop = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(source)
        body = re.sub(r"\s+", " ", source[end:stop]).strip()
        if body:
            bodies.setdefault(canonical, []).append(body)
    return {name: " ".join(parts) for name, parts in bodies.items()}


def impression_section(text: str) -> str:
    """IMPRESSION/CONCLUSION (or FINDINGS AND IMPRESSION) body, for CXR-PRO comparison."""
    bodies = section_bodies(text)
    return " ".join(b for b in (bodies.get("findings_impression"), bodies.get("impression")) if b)


# ----------------------------------------------------------------- reconstruction
def strip_terminal_period(sentence: str) -> Tuple[str, str]:
    """Return (model_input, terminal) where terminal is the stripped '.' (or '')."""
    stripped = sentence.rstrip()
    if stripped.endswith(".") and not stripped.endswith(".."):
        return stripped[:-1].rstrip(), "."
    return stripped, ""


def reconstruct_from_offsets(
    text: str, offsets: Sequence[Tuple[int, int]], keep: Sequence[bool]
) -> Tuple[str, int]:
    """Verbatim KEEP spans from character offsets.

    ``offsets``/``keep`` cover the real (non-special) tokens in order. Runs of
    consecutive KEEP tokens are copied as one span ``text[start_first:end_last]``
    (so original spacing and punctuation attachment are preserved); separate runs
    are joined with one space. Returns (kept_text, n_partial_word_cuts) where a
    partial cut is a span boundary falling inside a word.
    """
    keep = list(keep)
    # De-identification placeholders ("___") tokenize as one "_" per character; keep a
    # contiguous run only if every piece is KEEP so no stray "_" fragments remain.
    index = 0
    while index < len(offsets):
        if text[offsets[index][0]:offsets[index][1]] == "_":
            stop = index
            while (stop + 1 < len(offsets) and text[offsets[stop + 1][0]:offsets[stop + 1][1]] == "_"
                   and offsets[stop + 1][0] == offsets[stop][1]):
                stop += 1
            whole = all(keep[index:stop + 1])
            keep[index:stop + 1] = [whole] * (stop + 1 - index)
            index = stop + 1
        else:
            index += 1
    spans: List[Tuple[int, int]] = []
    run_start: Optional[int] = None
    run_end = 0
    for (start, end), is_keep in zip(offsets, keep):
        if start == end:
            continue
        if is_keep:
            if run_start is None:
                run_start = start
            run_end = end
        elif run_start is not None:
            spans.append((run_start, run_end))
            run_start = None
    if run_start is not None:
        spans.append((run_start, run_end))
    cuts = 0
    for start, end in spans:
        if start > 0 and text[start - 1].isalnum() and text[start].isalnum():
            cuts += 1
        if end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
            cuts += 1
    out = ""
    for start, end in spans:
        piece = text[start:end].strip()
        if not piece:
            continue
        if not out:
            out = piece
            continue
        if piece[0] in ",;:.)":
            # punctuation left behind by a removed run attaches to the previous span
            if out[-1] in ",;:.":
                piece = piece.lstrip(",;:.").lstrip()
                if not piece:
                    continue
            if piece[0] in ",;:.)":
                out += piece
                continue
        out += " " + piece
    return out.strip(), cuts


def finalize_sentence(kept: str, terminal: str) -> str:
    """Post-process one kept fragment: tidy edges, redemonstrate fix, capitalize."""
    kept = re.sub(r"\s+", " ", kept)
    kept = _EDGE_JUNK_TRAIL.sub("", _EDGE_JUNK_LEAD.sub("", kept)).strip()
    if not WORD_RE.search(kept):
        return ""
    kept = REDEMONSTRATE_RE.sub(lambda m: m.group(3) if m.group(1).islower() else m.group(3).capitalize(), kept)
    kept = kept[0].upper() + kept[1:]
    if kept[-1] in ".?!":
        return kept
    return kept + (terminal or ".")


# ------------------------------------------------------------------------- model
def load_model(revision: str = MODEL_REVISION, device: str = "cuda", dtype: str = "fp16"):
    """Load GILBERT at a pinned revision.

    The repo ships only ``pytorch_model.bin`` (pickle). Its sha256 is checked against
    the LFS hash of the pinned revision before loading; the state dict is read with
    ``weights_only=True`` where torch supports it and loaded into a model built from
    the repo config (transformers >= 4.50 refuses ``.bin`` loading on torch < 2.6).
    """
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

    try:
        path = Path(snapshot_download(MODEL_ID, revision=revision, local_files_only=True))
    except Exception:
        path = Path(snapshot_download(MODEL_ID, revision=revision))
    files = {p.name: sha256_file(p) for p in sorted(path.iterdir()) if p.is_file()}
    if revision == MODEL_REVISION and files.get("pytorch_model.bin") != WEIGHTS_SHA256:
        raise RuntimeError("pytorch_model.bin sha256 does not match the pinned revision")
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    config = AutoConfig.from_pretrained(path)
    model = AutoModelForTokenClassification.from_config(config)
    try:  # torch >= 1.13: tensors only
        state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    except TypeError:  # older torch; file integrity checked against the pinned sha256 above
        state = torch.load(path / "pytorch_model.bin", map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith("position_ids")]
    unexpected = [k for k in unexpected if not k.endswith("position_ids")]
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={missing} unexpected={unexpected}")
    model.eval()
    if dtype == "fp16":
        model = model.half()
    model = model.to(device)
    return tokenizer, model, {"path": str(path), "file_sha256": files, "id2label": config.id2label}


class GilbertTagger:
    """Batched KEEP/REMOVE tagging of single sentences (no pipeline; exact offsets)."""

    def __init__(self, tokenizer, model, device: str = "cuda", max_batch_tokens: int = 48000,
                 max_batch_size: int = 512, chunk_size: int = 50000):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.max_batch_tokens = max_batch_tokens
        self.max_batch_size = max_batch_size
        self.chunk_size = chunk_size
        id2label = {int(k): v for k, v in model.config.id2label.items()}
        keep_ids = [i for i, label in id2label.items() if label.upper().endswith("KEEP")]
        if len(keep_ids) != 1 or len(id2label) != 2:
            raise RuntimeError(f"unexpected label map {id2label}")
        self.keep_id = keep_ids[0]

    def tag(self, texts: List[str], progress_every: int = 0) -> List[Dict[str, object]]:
        """Per text: real-token ``offsets`` (n,2), ``word_ids`` (n,), ``keep`` (token argmax,
        bool), ``p_keep`` (softmax KEEP probability), ``n_tokens``, ``truncated``.

        Texts are processed in fixed chunks (input order); inside a chunk jobs are sorted
        by length and packed into batches, so results are deterministic for a given input
        list. Inputs longer than 510 wordpieces are split into consecutive windows.
        """
        results: List[Dict[str, object]] = []
        start_time = time.time()
        for chunk_start in range(0, len(texts), self.chunk_size):
            results.extend(self._tag_chunk(texts[chunk_start:chunk_start + self.chunk_size]))
            if progress_every:
                print(f"  tagged {min(chunk_start + self.chunk_size, len(texts))}/{len(texts)} "
                      f"sentences ({time.time() - start_time:.0f}s)", flush=True)
        return results

    def _tag_chunk(self, texts: List[str]) -> List[Dict[str, object]]:
        import numpy as np
        import torch

        enc = self.tokenizer(texts, add_special_tokens=True, return_offsets_mapping=True,
                             return_attention_mask=False, truncation=False, verbose=False)
        cls_id, sep_id = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        window = MAX_TOKENS - 2
        results: List[Dict[str, object]] = []
        jobs: List[Tuple[int, int, List[int]]] = []  # (text index, token start, ids)
        for index, (ids, offs) in enumerate(zip(enc["input_ids"], enc["offset_mapping"])):
            real_ids = ids[1:-1]
            word_ids = [w if w is not None else -1 for w in enc.word_ids(index)[1:-1]]
            n = len(real_ids)
            results.append({
                "offsets": np.asarray(offs[1:-1], dtype=np.int32).reshape(-1, 2),
                "word_ids": np.asarray(word_ids, dtype=np.int32),
                "keep": np.zeros(n, dtype=bool), "p_keep": np.zeros(n, dtype=np.float32),
                "n_tokens": n, "truncated": n > window,
            })
            for tok_start in range(0, n, window):
                jobs.append((index, tok_start, [cls_id] + real_ids[tok_start:tok_start + window] + [sep_id]))
        order = sorted(range(len(jobs)), key=lambda j: (len(jobs[j][2]), j))
        batches, current, current_max = [], [], 0
        for j in order:
            length = len(jobs[j][2])
            if current and (max(current_max, length) * (len(current) + 1) > self.max_batch_tokens
                            or len(current) >= self.max_batch_size):
                batches.append(current)
                current, current_max = [], 0
            current.append(j)
            current_max = max(current_max, length)
        if current:
            batches.append(current)
        pad_id = self.tokenizer.pad_token_id
        with torch.inference_mode():
            for batch in batches:
                width = max(len(jobs[j][2]) for j in batch)
                input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
                mask = torch.zeros((len(batch), width), dtype=torch.long)
                for row, j in enumerate(batch):
                    ids = jobs[j][2]
                    input_ids[row, : len(ids)] = torch.tensor(ids)
                    mask[row, : len(ids)] = 1
                logits = self.model(
                    input_ids=input_ids.to(self.device), attention_mask=mask.to(self.device),
                    token_type_ids=torch.zeros_like(input_ids).to(self.device),
                ).logits.float()
                pred = (logits.argmax(-1) == self.keep_id).cpu().numpy()
                prob = torch.softmax(logits, -1)[..., self.keep_id].cpu().numpy()
                for row, j in enumerate(batch):
                    index, tok_start, ids = jobs[j]
                    n = len(ids) - 2
                    results[index]["keep"][tok_start:tok_start + n] = pred[row, 1 : n + 1]
                    results[index]["p_keep"][tok_start:tok_start + n] = prob[row, 1 : n + 1]
        return results


def word_level_keep(tag: Dict[str, object]):
    """HF ``aggregation_strategy='average'`` semantics: mean KEEP probability over the
    wordpieces of each pre-tokenizer word (BERT: whitespace/punctuation split), then
    argmax, applied to every piece of the word. Prevents fragments such as
    "worsened" -> "ened" when GILBERT labels sub-pieces of one word differently."""
    import numpy as np

    word_ids, p_keep = tag["word_ids"], tag["p_keep"]
    keep = np.array(tag["keep"], dtype=bool)
    if len(word_ids) == 0:
        return keep
    _, inverse = np.unique(word_ids, return_inverse=True)
    sums = np.bincount(inverse, weights=p_keep)
    counts = np.bincount(inverse)
    word_keep = (sums / counts) >= 0.5
    return word_keep[inverse]


def apply_sentence(sentence: str, tag: Dict[str, object], word_level: bool = True) -> Dict[str, object]:
    """Offset-based GILBERT output for one sentence (production: word-level 'average')."""
    model_input, terminal = strip_terminal_period(sentence)
    token_keep = tag["keep"]
    keep = word_level_keep(tag) if word_level else token_keep
    kept, cuts = reconstruct_from_offsets(model_input, tag["offsets"], keep)
    _, token_cuts = reconstruct_from_offsets(model_input, tag["offsets"], token_keep)
    out = finalize_sentence(kept, terminal)
    return {
        "output": out,
        "removed_tokens": int((~keep).sum()),
        "n_tokens": tag["n_tokens"],
        "removed_words": max(len(content_words(model_input)) - len(content_words(out)), 0),
        "partial_cuts": cuts,
        "token_level_partial_cuts": token_cuts,
        "word_policy_changed": bool((keep != token_keep).any()),
        "truncated": tag["truncated"],
    }


# ------------------------------------------------------------- faithful upstream
def upstream_remove_priors(pipe, report: str) -> str:
    """Verbatim copy of CXR-ReDonE remove_prior_refs.remove_priors."""
    ret = ""
    for sentence in report.split("."):
        if sentence and not sentence.isspace():
            p = pipe(sentence)
            string = ""
            for item in p:
                if item['entity_group'] == 'KEEP':
                    string += item['word'] + " "
            ret += string.strip().replace("redemonstrate", "demonstrate").capitalize() + ". "
    return ret.strip()


def offset_dot_split(tagger: GilbertTagger, report: str) -> str:
    """Offset-based reconstruction on upstream's report.split('.') inputs."""
    pieces = [s for s in report.split(".") if s and not s.isspace()]
    if not pieces:
        return ""
    tags = tagger.tag(pieces)
    outs = []
    for piece, tag in zip(pieces, tags):
        kept, _ = reconstruct_from_offsets(piece, tag["offsets"], tag["keep"])  # token-level
        outs.append(finalize_sentence(kept, "."))
    return " ".join(o for o in outs if o)


# ------------------------------------------------------------------- VRAM monitor
class VramMonitor:
    QUERY = ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"]

    def __init__(self, log_path: Path, interval: float = 60.0):
        self.log_path = log_path
        self.interval = interval
        self.samples: List[Dict[str, object]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        log_path.write_text("timestamp,phase,memory_used_mib,memory_total_mib,utilization_gpu_pct\n")

    def sample(self, phase: str) -> Optional[Dict[str, object]]:
        try:
            out = subprocess.run(self.QUERY, capture_output=True, text=True, timeout=30).stdout
            used, total, util = [int(float(x)) for x in out.strip().splitlines()[0].split(",")]
        except Exception as exc:  # pragma: no cover - monitoring must never kill the job
            print(f"nvidia-smi failed: {exc}", flush=True)
            return None
        row = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "phase": phase,
               "memory_used_mib": used, "memory_total_mib": total, "utilization_gpu_pct": util}
        self.samples.append(row)
        with open(self.log_path, "a") as handle:
            handle.write(",".join(str(row[k]) for k in row) + "\n")
        return row

    def _run(self):
        while not self._stop.wait(self.interval):
            self.sample("during")

    def start(self):
        self.sample("before")
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        self.sample("after")

    def peak(self) -> Dict[str, object]:
        if not self.samples:
            return {}
        best = max(self.samples, key=lambda r: r["memory_used_mib"])
        return {"peak_memory_used_mib": best["memory_used_mib"], "at": best["timestamp"],
                "phase": best["phase"], "memory_total_mib": best["memory_total_mib"],
                "baseline_before_mib": self.samples[0]["memory_used_mib"],
                "max_utilization_gpu_pct": max(r["utilization_gpu_pct"] for r in self.samples),
                "n_samples": len(self.samples)}


# ---------------------------------------------------------------------- pipeline
def build_row_texts(report: str) -> Dict[str, object]:
    sections = extract_report_sections(report)
    original_sentences = split_sentences(sections["target_text"])
    original_kept = [s for s in original_sentences if not is_lateral_view_sentence(s)]
    regex = clean_report_target(report, remove_lateral_view=True)
    impression = impression_section(report)
    return {
        "target_original": " ".join(original_kept).strip(),
        "original_sentences": original_kept,
        "n_sentences_extracted": len(original_sentences),
        "lateral_removed_original": len(original_sentences) - len(original_kept),
        "target_regex": regex["target"],
        "regex_removed_sentences": len(regex["removed"]),
        "regex_removed_comparison": sum("comparison" in r["reasons"] for r in regex["removed"]),
        "impression_original": impression,
        "impression_sentences": split_sentences(impression),
    }


def stratified_audit_sample(frame, n: int = 200, seed: int = SEED):
    """Even allocation over (split, report_target_source) cells, capped by availability."""
    import numpy as np

    cells = frame.groupby(["split", "report_target_source"]).size().sort_index()
    alloc = {cell: 0 for cell in cells.index}
    remaining = n
    open_cells = [c for c in cells.index if cells[c] > 0]
    while remaining > 0 and open_cells:
        share = max(remaining // len(open_cells), 1)
        for cell in list(open_cells):
            if remaining == 0:
                break
            add = min(share, cells[cell] - alloc[cell], remaining)
            alloc[cell] += add
            remaining -= add
            if alloc[cell] >= cells[cell]:
                open_cells.remove(cell)
    rng = np.random.default_rng(seed)
    parts = []
    for cell in cells.index:
        if alloc[cell] == 0:
            continue
        members = frame[(frame["split"] == cell[0]) & (frame["report_target_source"] == cell[1])]
        members = members.sort_values("study_id")
        chosen = rng.choice(len(members), size=alloc[cell], replace=False)
        part = members.iloc[np.sort(chosen)].copy()
        part["sampling_weight"] = len(members) / alloc[cell]
        parts.append(part)
    import pandas as pd

    sample = pd.concat(parts)
    return sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def split_summary(frame) -> Dict[str, object]:
    import pandas as pd

    columns = ["target_original", "target_regex", "target_gilbert"]
    hits = {}
    for col in columns:
        text = frame[col].fillna("")
        table = {name: text.str.contains(rx) for name, rx in TEMPORAL_RES.items()}
        table["_any_core"] = text.str.contains(TEMPORAL_CORE_ANY_RE)
        hits[col] = pd.DataFrame(table)
    out: Dict[str, object] = {}
    for split in ["train", "val", "test", "all"]:
        mask = pd.Series(True, index=frame.index) if split == "all" else frame["split"] == split
        part = frame[mask]
        entry: Dict[str, object] = {"rows": int(len(part))}
        for col in columns:
            text = part[col].fillna("")
            h = hits[col][mask]
            entry[col] = {
                "empty": int((text.str.len() == 0).sum()),
                "mean_chars": round(float(text.str.len().mean()), 2),
                "mean_words": round(float(text.str.split().str.len().mean()), 2),
                "rows_with_any_core_temporal_term_pct": round(100 * float(h["_any_core"].mean()), 2),
                "temporal_term_row_pct": {
                    name: round(100 * float(h[name].mean()), 2) for name in TEMPORAL_RES
                },
            }
        for col in ["target_regex", "target_gilbert"]:
            entry[col]["rows_changed_vs_original_pct"] = round(
                100 * float((part[col].fillna("") != part["target_original"].fillna("")).mean()), 2)
        g = entry["target_gilbert"]
        g["rows_with_removed_tokens_pct"] = round(100 * float((part["gilbert_removed_tokens"] > 0).mean()), 2)
        g["mean_removed_words"] = round(float(part["gilbert_removed_words"].mean()), 3)
        g["sentences_dropped_total"] = int(part["gilbert_sentences_dropped"].sum())
        g["rows_where_word_policy_changed_pct"] = round(
            100 * float((part["gilbert_sentences_word_policy_changed"] > 0).mean()), 3)
        entry["empty_by_target_source"] = {
            col: part[part[col].fillna("").str.len() == 0]["report_target_source"].value_counts().to_dict()
            for col in columns
        }
        out[split] = entry
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--reports-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dtype", choices=["fp16", "fp32"], default="fp32",
                        help="production dtype (fp32 default: fp16 did not reproduce fp32 exactly)")
    parser.add_argument("--limit", type=int, default=0, help="debug: first N rows only")
    parser.add_argument("--fp-check-sentences", type=int, default=500)
    parser.add_argument("--faithful-sample", type=int, default=200)
    parser.add_argument("--vram-interval", type=float, default=60.0)
    parser.add_argument("--io-workers", type=int, default=8)
    args = parser.parse_args(argv)

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # nvidia-smi is fork+exec'd by the monitor thread; keep Rust tokenizer threads on.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    import numpy as np
    import pandas as pd
    import torch
    import transformers

    root = args.root.resolve()
    plan_path = args.plan or root / "experiments/experiment1/download_plan_B_reports/download_plan.csv"
    reports_root = args.reports_root or root / "data/mimic-cxr-reports"
    out_dir = args.out_dir or root / "experiments/experiment1/report_targets"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    t0 = time.time()
    timings: Dict[str, float] = {}

    # ---- 1. targets (CPU)
    plan = pd.read_csv(plan_path, usecols=["subject_id", "study_id", "split", "report_target_source",
                                           "report_target_sections", "comparison_sentence_count",
                                           "lateral_view_sentence_count"], dtype=str)
    if args.limit:
        plan = plan.iloc[: args.limit].copy()
    print(f"plan rows: {len(plan)}", flush=True)

    def read_one(pair):
        return _read_original_report(reports_root, pair[0], pair[1])

    with ThreadPoolExecutor(args.io_workers) as pool:
        reports = list(pool.map(read_one, zip(plan["subject_id"], plan["study_id"]), chunksize=256))
    missing_reports = sum(1 for r in reports if not r)
    built = [build_row_texts(r) for r in reports]
    timings["read_and_extract_s"] = round(time.time() - t0, 1)
    print(f"extracted targets in {timings['read_and_extract_s']}s (missing reports: {missing_reports})",
          flush=True)
    # consistency with the plan built by cohort.py
    regex_cmp = np.array([b["regex_removed_comparison"] for b in built])
    plan_cmp = plan["comparison_sentence_count"].astype(int).to_numpy()
    plan_consistency = {
        "comparison_sentence_count_match_pct": round(100 * float((regex_cmp == plan_cmp).mean()), 4),
        "lateral_view_sentence_count_match_pct": round(100 * float(
            (np.array([b["lateral_removed_original"] for b in built])
             == plan["lateral_view_sentence_count"].astype(int).to_numpy()).mean()), 4),
    }
    print("plan consistency:", plan_consistency, flush=True)

    # ---- 2. model
    monitor = VramMonitor(out_dir / "vram_log.csv", interval=args.vram_interval)
    monitor.start()
    t1 = time.time()
    tokenizer, model, model_meta = load_model(dtype=args.dtype)
    tagger = GilbertTagger(tokenizer, model)
    torch.cuda.reset_peak_memory_stats()

    unique: Dict[str, int] = {}
    for b in built:
        for s in b["original_sentences"] + b["impression_sentences"]:
            unique.setdefault(s, len(unique))
    sentences = list(unique)
    model_inputs = [strip_terminal_period(s)[0] for s in sentences]
    print(f"unique sentences: {len(sentences)}", flush=True)
    tags = tagger.tag(model_inputs, progress_every=1)
    timings["gilbert_inference_s"] = round(time.time() - t1, 1)
    torch.cuda.synchronize()
    torch_peak = {"max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                  "max_memory_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1)}
    print(f"inference done in {timings['gilbert_inference_s']}s; {torch_peak}", flush=True)
    sent_out = [apply_sentence(s, t) for s, t in zip(sentences, tags)]

    # token-level decisions that would split a word (avoided by the word-level policy)
    mixed_words = int(sum(r["token_level_partial_cuts"] for r in sent_out))
    word_policy_changed = int(sum(r["word_policy_changed"] for r in sent_out))

    # ---- 3. fp16 vs fp32 agreement & determinism
    rng = np.random.default_rng(SEED)
    pick_random = sorted(rng.choice(len(sentences), size=min(args.fp_check_sentences, len(sentences)),
                                    replace=False).tolist())
    temporal_idx = [i for i, s in enumerate(sentences) if has_core_temporal(s)]
    pick_temporal = sorted(rng.choice(len(temporal_idx), size=min(args.fp_check_sentences, len(temporal_idx)),
                                      replace=False).tolist())
    pick_temporal = [temporal_idx[i] for i in pick_temporal]
    fp_report: Dict[str, object] = {}
    fp_rows = []
    rerun_a = tagger.tag([model_inputs[i] for i in pick_random])
    rerun_b = tagger.tag([model_inputs[i] for i in pick_random])
    fp_report["determinism_same_batches_identical_pct"] = round(
        100 * float(np.mean([np.array_equal(a["keep"], b["keep"]) for a, b in zip(rerun_a, rerun_b)])), 2)
    fp_report["batch_composition_invariance_pct"] = round(
        100 * float(np.mean([np.array_equal(a["keep"], tags[i]["keep"]) for a, i in zip(rerun_a, pick_random)])), 2)
    other_dtype = "fp32" if args.dtype == "fp16" else "fp16"
    other_model = model.float() if other_dtype == "fp32" else model.half()
    other_tagger = GilbertTagger(tokenizer, other_model)
    for name, picks in [("random", pick_random), ("temporal_lexicon", pick_temporal)]:
        other = other_tagger.tag([model_inputs[i] for i in picks])
        tok_total = tok_agree = sent_same = out_same = 0
        for i, o in zip(picks, other):
            a, b = tags[i]["keep"], o["keep"]
            tok_total += len(a)
            tok_agree += int((a == b).sum())
            sent_same += bool(np.array_equal(a, b))
            other_out = apply_sentence(sentences[i], o)["output"]
            out_same += other_out == sent_out[i]["output"]
            fp_rows.append({"sample": name, "sentence": sentences[i],
                            f"output_{args.dtype}": sent_out[i]["output"],
                            f"output_{other_dtype}": other_out, "identical": other_out == sent_out[i]["output"]})
        fp_report[name] = {"sentences": len(picks), "token_label_agreement_pct": round(100 * tok_agree / max(tok_total, 1), 4),
                           "sentence_labels_identical_pct": round(100 * sent_same / max(len(picks), 1), 2),
                           "output_identical_pct": round(100 * out_same / max(len(picks), 1), 2)}
    fp_report["compared"] = f"{args.dtype} (production) vs {other_dtype}, same GPU"
    print("fp agreement:", fp_report, flush=True)
    pd.DataFrame(fp_rows).to_csv(out_dir / "fp16_vs_fp32_sample.csv", index=False)
    model = other_model.half() if args.dtype == "fp16" else other_model.float()
    tagger = GilbertTagger(tokenizer, model)

    # ---- 4. assemble rows
    rows = []
    for b in built:
        outs, dropped, modified = [], 0, 0
        removed_tokens = removed_words = cuts = truncated = policy = 0
        for s in b["original_sentences"]:
            r = sent_out[unique[s]]
            removed_tokens += r["removed_tokens"]
            removed_words += r["removed_words"]
            cuts += r["token_level_partial_cuts"]
            policy += r["word_policy_changed"]
            truncated += r["truncated"]
            if not r["output"]:
                dropped += 1
            else:
                outs.append(r["output"])
                modified += r["output"] != s
        gilbert_raw = " ".join(outs)
        gilbert, lateral_post = remove_lateral_sentences(gilbert_raw)
        imp_outs = [sent_out[unique[s]]["output"] for s in b["impression_sentences"]]
        rows.append({
            "target_original": b["target_original"],
            "target_regex": b["target_regex"],
            "target_gilbert": gilbert,
            "impression_original": b["impression_original"],
            "impression_gilbert": " ".join(o for o in imp_outs if o),
            "n_sentences_extracted": b["n_sentences_extracted"],
            "n_sentences_original": len(b["original_sentences"]),
            "lateral_removed_original": b["lateral_removed_original"],
            "regex_removed_sentences": b["regex_removed_sentences"],
            "regex_removed_comparison": b["regex_removed_comparison"],
            "gilbert_removed_tokens": removed_tokens,
            "gilbert_removed_words": removed_words,
            "gilbert_sentences_dropped": dropped,
            "gilbert_sentences_modified": modified,
            "gilbert_lateral_removed_post": lateral_post,
            "gilbert_token_level_word_splits": cuts,
            "gilbert_sentences_word_policy_changed": policy,
            "gilbert_truncated_sentences": truncated,
        })
    out = pd.concat([plan[["subject_id", "study_id", "split", "report_target_source",
                           "report_target_sections"]].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    for col, name in [("target_original", "empty_original"), ("target_regex", "empty_regex"),
                      ("target_gilbert", "empty_gilbert")]:
        out[name] = out[col].str.len() == 0
    out["report_missing"] = [not r for r in reports]

    # ---- 5. faithful upstream reproduction sample (HF pipeline, CPU, fp32)
    t2 = time.time()
    from transformers import pipeline as hf_pipeline

    _, cpu_model, _ = load_model(device="cpu", dtype="fp32")
    pipe = hf_pipeline(task="token-classification", model=cpu_model, tokenizer=tokenizer,
                       aggregation_strategy="simple", device=-1)
    cpu_tagger = GilbertTagger(tokenizer, cpu_model, device="cpu", max_batch_tokens=8000)
    candidates = out.index[out["target_original"].str.len() > 0].to_numpy()
    rng = np.random.default_rng(SEED + 1)
    faithful_idx = np.sort(rng.choice(candidates, size=min(args.faithful_sample, len(candidates)), replace=False))
    faithful_rows = []
    for i in faithful_idx:
        text = out.at[i, "target_original"]
        upstream = upstream_remove_priors(pipe, text)
        offset = offset_dot_split(cpu_tagger, text)
        faithful_rows.append({
            "study_id": out.at[i, "study_id"], "split": out.at[i, "split"],
            "target_original": text, "upstream_faithful": upstream,
            "offset_dot_split": offset, "target_gilbert": out.at[i, "target_gilbert"],
            "content_equal_upstream_vs_offset": content_words(upstream) == content_words(offset),
            "content_equal_offset_vs_production": content_words(offset) == content_words(out.at[i, "target_gilbert"]),
            "upstream_has_wordpiece_or_spacing_artifact": bool(re.search(r"##| [,;:)\-/] |\( | -|- ", upstream)),
        })
    faithful = pd.DataFrame(faithful_rows)
    faithful.to_csv(out_dir / "faithful_vs_offset_sample.csv", index=False)
    faithful_report = {
        "rows": int(len(faithful)),
        "content_equal_upstream_vs_offset_pct": round(100 * float(faithful["content_equal_upstream_vs_offset"].mean()), 2),
        "content_equal_offset_vs_production_pct": round(100 * float(faithful["content_equal_offset_vs_production"].mean()), 2),
        "upstream_rows_with_detokenization_artifacts_pct": round(
            100 * float(faithful["upstream_has_wordpiece_or_spacing_artifact"].mean()), 2),
        "note": "content = lower-cased alphanumeric word sequence; upstream_faithful is the verbatim "
                "CXR-ReDonE remove_priors() with the HF pipeline (CPU fp32, aggregation_strategy=simple); "
                "offset_dot_split uses the same '.'-split inputs with offset-based reconstruction; "
                "target_gilbert is production (cohort sentence splitter, GPU, lateral removal).",
        "runtime_s": round(time.time() - t2, 1),
    }
    print("faithful check:", faithful_report, flush=True)
    del cpu_model, pipe, cpu_tagger

    monitor.stop()
    vram = monitor.peak()

    # ---- 6. write outputs
    targets_path = out_dir / "targets_v1.csv.gz"
    out.to_csv(targets_path, index=False, compression={"method": "gzip", "mtime": 0})
    audit = stratified_audit_sample(out, 200, SEED)
    audit_out = audit[["study_id", "split", "report_target_source", "target_original",
                       "target_gilbert", "target_regex", "sampling_weight"]].copy()
    for col in ["gilbert_correct_y_n", "lost_current_finding_y_n", "residual_prior_ref_y_n", "notes"]:
        audit_out[col] = ""
    audit_out.to_csv(out_dir / "audit_sample_200.csv", index=False)

    summary = {
        "status": "candidate_targets_not_locked",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "method": "GILBERT (CXR-PRO, arXiv 2210.06340) token removal applied to target_original "
                  "(FINDINGS/IMPRESSION or fallback, lateral-view sentences removed, no comparison "
                  "removal), then lateral-view sentence removal",
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION, **model_meta,
                  "dtype": args.dtype, "device": torch.cuda.get_device_name(0)},
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "transformers": transformers.__version__,
                     "tokenizers": __import__("tokenizers").__version__},
        "inputs": {"plan": str(plan_path), "plan_sha256": sha256_file(plan_path),
                   "reports_root": str(reports_root), "rows": int(len(out)),
                   "missing_reports": int(missing_reports)},
        "plan_consistency": plan_consistency,
        "unique_sentences": len(sentences),
        "sentences_over_max_tokens": int(sum(t["truncated"] for t in tags)),
        "word_policy": "word-level average of KEEP probability over wordpieces (HF 'average'); "
                       "token-level argmax would split words (counts below)",
        "token_level_word_splits_total": mixed_words,
        "unique_sentences_where_word_policy_changed_output": word_policy_changed,
        "fp_agreement": fp_report,
        "faithful_reproduction": faithful_report,
        "runtime_s": {**timings, "total": round(time.time() - t0, 1)},
        "vram": {"nvidia_smi": vram, "torch": torch_peak,
                 "note": "nvidia-smi values are whole-GPU (include other processes / display)"},
        "temporal_lexicon": {"core": TEMPORAL_LEXICON_CORE, "extended": TEMPORAL_LEXICON_EXTENDED,
                             "rate_definition": "% of rows whose text matches the term (case-insensitive)"},
        "per_split": split_summary(out),
        "audit_sample": {"rows": int(len(audit_out)), "seed": SEED,
                         "cells": {f"{a}|{b}": int(n) for (a, b), n in
                                   audit.groupby(["split", "report_target_source"]).size().items()}},
    }
    data_names = ["targets_v1.csv.gz", "audit_sample_200.csv", "fp16_vs_fp32_sample.csv",
                  "faithful_vs_offset_sample.csv"]
    summary["output_sha256"] = {n: sha256_file(out_dir / n) for n in data_names}
    (out_dir / "targets_v1_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    names = data_names + ["targets_v1_summary.json", "vram_log.csv"]
    (out_dir / "checksums.sha256").write_text(
        "".join(f"{sha256_file(out_dir / n)}  {n}\n" for n in names))
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
