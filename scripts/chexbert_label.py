#!/usr/bin/env python3
"""CheXbert report labeler (Smit et al., EMNLP 2020, arXiv 2004.09167).

Re-implementation of the inference path of github.com/stanfordmlgroup/CheXbert
(``src/models/bert_labeler.py``, ``src/label.py``, ``src/bert_tokenizer.py``),
identical to the ``f1chexbert`` package:

* model: ``BertModel`` (bert-base-uncased architecture) -> [CLS] hidden state ->
  dropout (inactive in eval) -> 14 linear heads; heads 0-12 have 4 classes
  (0 blank, 1 positive, 2 negative, 3 uncertain); head 13 (No Finding) has 2
  classes (0 blank, 1 positive).
* text preprocessing: ``str.strip()``, newlines -> space, whitespace runs -> one
  space, strip; bert-base-uncased WordPiece; [CLS] ... [SEP]; sequences longer
  than 512 are cut to the first 511 ids + [SEP]; empty text -> [CLS][SEP].
* prediction: argmax per head.

Weights: ``chexbert.pth`` from the Hugging Face repo ``StanfordAIMI/RRG_scorers``
(the file the ``f1chexbert`` package downloads), pinned to a commit and verified
by sha256. The checkpoint pickle is loaded with a restricted unpickler that only
admits tensor-rebuild functions and plain containers.

Inference is deterministic: eval mode, fp32, fixed length-sorted batches
(``max_batch_tokens`` budget), no sampling. A sha1-of-normalised-text cache
(``.npz`` with hashes and int8 labels only, no text) can be used so repeated
calls across analyses never relabel the same string.

Library use::

    from scripts.chexbert_label import CheXbertLabeler
    labels = CheXbertLabeler().label(texts)   # (n, 14) int8, columns = CONDITIONS

CLI (labels a text column of a CSV; writes study-level labels, no text)::

    python -I scripts/chexbert_label.py --input X.csv --column text --id-cols study_id --out Y.csv
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

CONDITIONS = [
    "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
    "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
    "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices", "No Finding",
]
CLASS_NAMES = {0: "blank", 1: "positive", 2: "negative", 3: "uncertain"}
BLANK, POSITIVE, NEGATIVE, UNCERTAIN = 0, 1, 2, 3

HF_REPO = "StanfordAIMI/RRG_scorers"
HF_REVISION = "6646433b3ad83a10f6e141db76d0ece44312b236"  # repo commit, lastModified 2025-06-18
HF_FILE = "chexbert.pth"
WEIGHTS_URL = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{HF_FILE}"
WEIGHTS_SHA256 = "6550703c92d640e1e04d8105a7a185d76ece0f25fcbf033d292785bf22c0fde1"  # HF LFS oid
WEIGHTS_SIZE = 1314414442
DEFAULT_WEIGHTS = Path.home() / ".cache" / "chexbert" / "StanfordAIMI_RRG_scorers_6646433b" / HF_FILE
TOKENIZER_ID = "bert-base-uncased"
MAX_LEN = 512

_WS_RE = re.compile(r"\s+")


def normalise(text: object) -> str:
    """CheXbert preprocessing (src/utils.py get_impressions_from_csv)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        text = ""
    text = str(text).strip().replace("\n", " ")
    return _WS_RE.sub(" ", text).strip()


def text_key(text: str) -> str:
    return hashlib.sha1(normalise(text).encode("utf-8")).hexdigest()


def sha256_file(path: Path, block: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------- restricted unpickle
_ALLOWED_GLOBALS = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "Size"),
    ("torch", "device"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):  # noqa: D401
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"global '{module}.{name}' is not allowed")


class _RestrictedPickleModule:
    Unpickler = _RestrictedUnpickler
    __name__ = "restricted_pickle"

    @staticmethod
    def load(file, **kwargs):
        return _RestrictedUnpickler(file, **kwargs).load()


def load_state_dict(path: Path):
    import torch

    checkpoint = torch.load(str(path), map_location="cpu", pickle_module=_RestrictedPickleModule)
    state = checkpoint.get("model_state_dict", checkpoint)
    return collections.OrderedDict(
        (key[len("module."):] if key.startswith("module.") else key, value)
        for key, value in state.items()
    ), sorted(k for k in checkpoint.keys() if k != "model_state_dict")


# ------------------------------------------------------------------------ model
def _build_model(state):
    import torch
    from torch import nn
    from transformers import BertConfig, BertModel

    class BertLabeler(nn.Module):
        def __init__(self):
            super().__init__()
            config = BertConfig.from_pretrained(TOKENIZER_ID)
            self.bert = BertModel(config)
            self.dropout = nn.Dropout(0.1)
            hidden = self.bert.pooler.dense.in_features
            self.linear_heads = nn.ModuleList([nn.Linear(hidden, 4) for _ in range(13)])
            self.linear_heads.append(nn.Linear(hidden, 2))

        def forward(self, ids, mask):
            cls = self.bert(ids, attention_mask=mask)[0][:, 0, :]
            cls = self.dropout(cls)
            return [head(cls) for head in self.linear_heads]

    model = BertLabeler()
    result = model.load_state_dict(state, strict=False)
    # position_ids is a non-learned buffer whose persistence differs across
    # transformers versions; anything else missing/unexpected is an error.
    missing = [k for k in result.missing_keys if not k.endswith("position_ids")]
    unexpected = [k for k in result.unexpected_keys if not k.endswith("position_ids")]
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model, {"missing_keys": list(result.missing_keys), "unexpected_keys": list(result.unexpected_keys)}


class CheXbertLabeler:
    def __init__(self, weights: Path = DEFAULT_WEIGHTS, device: str = "cuda",
                 max_batch_tokens: int = 8192, max_batch_size: int = 128,
                 reserved_cap_mib: int = 6144,
                 verify_sha256: bool = True, cache_path: Optional[Path] = None):
        import torch
        from transformers import BertTokenizerFast

        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(f"{weights} missing; download {WEIGHTS_URL}")
        self.weights_sha256 = sha256_file(weights) if verify_sha256 else None
        if verify_sha256 and self.weights_sha256 != WEIGHTS_SHA256:
            raise RuntimeError(f"sha256 mismatch for {weights}: {self.weights_sha256}")
        state, extra_keys = load_state_dict(weights)
        self.model, self.load_report = _build_model(state)
        self.load_report["checkpoint_other_keys"] = extra_keys
        self.model.eval().to(device)
        self.device = device
        self.tokenizer = BertTokenizerFast.from_pretrained(TOKENIZER_ID)
        # VRAM safety (2026-10-16): the 16384-token default reached 16.2 GB whole-GPU
        # (torch reserved 21 GB, WSL spill) on report-length texts. Peak *allocated*
        # memory was only ~1.5 GB; the growth was caching-allocator fragmentation across
        # many batch shapes. Defaults are now 8192 tokens per batch and the CUDA cache
        # is emptied whenever reserved memory exceeds ``reserved_cap_mib``. Labels are
        # batch-composition invariant, so this does not change outputs.
        self.max_batch_tokens = max_batch_tokens
        self.max_batch_size = max_batch_size
        self.reserved_cap_mib = reserved_cap_mib
        self.n_truncated = 0
        self.n_forward_texts = 0
        self.torch = torch
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: Dict[str, np.ndarray] = {}
        if self.cache_path and self.cache_path.exists():
            data = np.load(self.cache_path)
            self.cache = dict(zip(data["keys"].tolist(), data["labels"]))

    def info(self) -> Dict[str, object]:
        return {
            "paper": "Smit et al. 2020, CheXbert (arXiv 2004.09167)",
            "hf_repo": HF_REPO, "hf_revision": HF_REVISION, "file": HF_FILE,
            "url": WEIGHTS_URL, "sha256": self.weights_sha256, "size_bytes": WEIGHTS_SIZE,
            "tokenizer": TOKENIZER_ID, "max_len": MAX_LEN, "dtype": "fp32",
            "load_report": self.load_report, "conditions": CONDITIONS,
            "classes": CLASS_NAMES,
        }

    def encode(self, texts: Sequence[str]) -> List[List[int]]:
        tok = self.tokenizer
        enc = tok([normalise(t) for t in texts], add_special_tokens=True,
                  truncation=False, return_attention_mask=False,
                  return_token_type_ids=False)["input_ids"]
        out = []
        for ids in enc:
            if len(ids) > MAX_LEN:
                ids = ids[: MAX_LEN - 1] + [tok.sep_token_id]
                self.n_truncated += 1
            out.append(ids)
        return out

    def _forward(self, encoded: List[List[int]]) -> np.ndarray:
        torch = self.torch
        width = max(len(x) for x in encoded)
        ids = torch.zeros((len(encoded), width), dtype=torch.long)
        mask = torch.zeros((len(encoded), width), dtype=torch.long)
        for i, row in enumerate(encoded):
            ids[i, : len(row)] = torch.tensor(row)
            mask[i, : len(row)] = 1
        with torch.no_grad():
            outs = self.model(ids.to(self.device), mask.to(self.device))
        return torch.stack([o.argmax(dim=1) for o in outs], dim=1).cpu().numpy().astype(np.int8)

    def label_uncached(self, texts: Sequence[str], progress_every: int = 0,
                       sort_by_length: bool = True) -> np.ndarray:
        encoded = self.encode(texts)
        order = (sorted(range(len(encoded)), key=lambda i: (len(encoded[i]), i))
                 if sort_by_length else list(range(len(encoded))))
        result = np.zeros((len(texts), len(CONDITIONS)), dtype=np.int8)
        batch: List[int] = []
        done = last = 0
        start = time.time()

        def flush():
            nonlocal batch, done, last
            if not batch:
                return
            result[batch] = self._forward([encoded[i] for i in batch])
            if (self.reserved_cap_mib and self.torch.cuda.is_available()
                    and self.torch.cuda.memory_reserved() > self.reserved_cap_mib * 2**20):
                self.torch.cuda.empty_cache()
            done += len(batch)
            self.n_forward_texts += len(batch)
            batch = []
            if progress_every and done - last >= progress_every:
                last = done
                print(f"  chexbert {done:,}/{len(texts):,} ({time.time() - start:.0f}s)", flush=True)
                self.torch.cuda.empty_cache()

        for i in order:
            width = max([len(encoded[j]) for j in batch] + [len(encoded[i])])
            if batch and (width * (len(batch) + 1) > self.max_batch_tokens
                          or len(batch) >= self.max_batch_size):
                flush()
            batch.append(i)
        flush()
        self.torch.cuda.empty_cache()
        return result

    def label(self, texts: Sequence[str], progress_every: int = 0,
              checkpoint_every: int = 50000) -> np.ndarray:
        """Labels for ``texts`` (n, 14) int8; uses/extends the hash cache.

        Uncached texts are labelled in chunks of ``checkpoint_every`` (globally
        length-sorted, so chunks are contiguous length bands); the cache is saved
        and the CUDA cache emptied after every chunk, so an interrupted run resumes
        from the last checkpoint. Outputs are batch-composition invariant (verified
        in label_preservation_summary.json ``determinism``), so chunking does not
        change labels."""
        keys = [text_key(t) for t in texts]
        todo: Dict[str, str] = {}
        for key, text in zip(keys, texts):
            if key not in self.cache and key not in todo:
                todo[key] = normalise(text)
        if todo:
            todo_keys = list(todo)
            if checkpoint_every and len(todo_keys) > checkpoint_every:
                lengths = [len(t) for t in todo.values()]
                todo_keys = [todo_keys[i] for i in sorted(range(len(todo_keys)),
                                                          key=lambda i: (lengths[i], i))]
            step = checkpoint_every or len(todo_keys)
            start = time.time()
            for lo in range(0, len(todo_keys), step):
                chunk = todo_keys[lo: lo + step]
                labels = self.label_uncached([todo[k] for k in chunk], 0)
                for key, row in zip(chunk, labels):
                    self.cache[key] = row
                self.save_cache()
                self.torch.cuda.empty_cache()
                if progress_every:
                    print(f"  chexbert {lo + len(chunk):,}/{len(todo_keys):,} labelled+checkpointed "
                          f"({time.time() - start:.0f}s; cache {len(self.cache):,})", flush=True)
        return np.stack([self.cache[k] for k in keys]) if keys else np.zeros((0, 14), np.int8)

    def save_cache(self):
        if not self.cache_path:
            return
        keys = np.array(list(self.cache.keys()))
        labels = np.stack(list(self.cache.values()))
        tmp = self.cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, keys=keys, labels=labels)
        tmp.replace(self.cache_path)


def labels_to_frame(labels: np.ndarray, prefix: str = ""):
    import pandas as pd

    return pd.DataFrame(labels, columns=[prefix + c for c in CONDITIONS])


def main(argv: Optional[Sequence[str]] = None) -> int:
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True)
    parser.add_argument("--column", required=True)
    parser.add_argument("--id-cols", default="study_id")
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--max-batch-tokens", type=int, default=8192)
    args = parser.parse_args(argv)
    frame = pd.read_csv(args.input)
    labeler = CheXbertLabeler(Path(args.weights), max_batch_tokens=args.max_batch_tokens)
    labels = labeler.label(frame[args.column].fillna("").tolist(), progress_every=20000)
    ids = frame[[c for c in args.id_cols.split(",") if c]].reset_index(drop=True)
    pd.concat([ids, labels_to_frame(labels)], axis=1).to_csv(args.out, index=False)
    print(json.dumps({"rows": len(frame), "truncated": labeler.n_truncated,
                      "sha256": labeler.weights_sha256}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
