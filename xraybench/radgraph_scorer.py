"""RadGraph F1 for report generation (protocol 5.2 key secondary; DESIGN.md section 3).

Definition (fixed here, before any val or test scoring)
--------------------------------------------------------
RadGraph F1 is the per-study reward of Delbrouck et al. 2022 ("Improving the factual
correctness of radiology report generation with semantic rewards", Findings of EMNLP),
as implemented by ``F1RadGraph`` in the Stanford AIMI ``radgraph`` package (PyPI
``radgraph==0.1.18``, MIT). The model archives are the files that package downloads from
the Hugging Face repo ``StanfordAIMI/RRG_scorers`` (the "RRG_scorers implementation" named
by the protocol), pinned to commit ``6646433b`` and verified by SHA-256.

* **Primary: model ``radgraph`` (the original RadGraph DyGIE++ model of Jain et al. 2021),
  reward level ``partial``.** This is the variant used by Delbrouck et al. 2022 and by the
  LLaVA-Rad evaluation code (``llava/eval/rrg_eval``: ``F1RadGraph(reward_level="partial")``
  on ``radgraph==0.0.9``, whose only model is ``radgraph``), i.e. the RadGraph F1 most
  report-generation papers quote. Metric key ``radgraph_f1``.
* Also reported from the same annotations (no extra model run): ``simple`` (entity
  match) and ``complete`` (entity + relation match) as ``radgraph_f1_simple`` /
  ``radgraph_f1_complete``. ``radgraph-xl`` / ``modern-radgraph-xl`` (the package default
  is ``radgraph-xl``) are supported as an optional sensitivity scorer only.
* Reference text: the manifest column ``report_target`` (protocol 4.2); other targets are
  sensitivity analyses.

Reward levels (ported verbatim from ``radgraph/rewards.py``; ``tests/test_exp2_radgraph.py``
checks equality with the package when it is importable). Each report is annotated into
entities (tokens, label in {ANAT-DP, OBS-DP, OBS-U, OBS-DA}) and relations
(suggestive_of, located_at, modify). For one report the candidate set is

* simple:   {(entity tokens, label)} for every entity;
* partial:  {(tokens, label)} for entities without relations and
            {(tokens, label, True)} for entities with at least one relation;
* complete: {(tokens, label)} for entities without relations and, for every relation of an
            entity, {(tokens.lower(), label, relation type, target tokens.lower())}.

Per study, P = |H ∩ R| / |H|, R = |H ∩ R| / |R| (0 if the set is empty), F1 = 2PR / (P + R)
(0 if P + R = 0). The study scores 0 when either report has no entity, and 0 when either
text is empty. Deviation from the package, crash-avoidance only: a whitespace-only text is
treated as empty (the package would pass it to the model as a zero-token document). The
aggregate is the mean over studies (``report_metrics.mean_score_fn``), seed-averaged and
patient-bootstrapped like every other report metric.

Inference
---------
``radgraph.RadGraph`` runs each document separately (its data loader has batch size 1), so
annotations do not depend on batch composition; they are cached per text (SHA-1 of the
model type and the exact text) in a local, git-ignored ``.json.gz`` file. The cache holds
entity tokens, so it is MIMIC-derived and must stay on this machine. The model is built on
the CPU with ``torch.load(weights_only=True)`` and then moved to the requested device
(``cpu`` for tests, ``cuda`` for Phase 6/7 scoring). Imports of torch / radgraph are lazy;
reward code is pure Python. Environment: ``/home/shravan/venvs/xrb-radgraph`` (a venv on
top of ``xrb-llm`` with ``radgraph==0.1.18`` and its small extra dependencies; see
``experiments/experiment2/SCORERS.md``).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import tarfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import REPO_ROOT

PACKAGE = "radgraph"
PACKAGE_VERSION = "0.1.18"
HF_REPO = "StanfordAIMI/RRG_scorers"
HF_REVISION = "6646433b3ad83a10f6e141db76d0ece44312b236"
ARCHIVES = {   # model type -> (file in RRG_scorers, HF LFS sha256)
    "radgraph": ("radgraph.tar.gz", "7808499d3dc6c37859d3283a4258be0364104420224aeae7395f2f0f9c28bbb9"),
    "radgraph-xl": ("radgraph-xl.tar.gz", "fadb5a3454e8996714b609e3105a07e447fa61aa88fffe966b650959475117b6"),
    "modern-radgraph-xl": ("modern-radgraph-xl.tar.gz",
                           "dfc715608d0f1bfc15168f80cd1953ea63bd7960a5506401848858f8dbdea5ff"),
}
DEFAULT_MODEL_ROOT = REPO_ROOT / "models_external" / "RRG_scorers_6646433b"
DEFAULT_CACHE_DIR = REPO_ROOT / "experiments" / "experiment2" / "scorer_cache"
PRIMARY_MODEL = "radgraph"
PRIMARY_REWARD = "partial"
REWARD_LEVELS = ("simple", "partial", "complete")
SCORE_COLUMNS = tuple(f"radgraph_f1_{lvl}" for lvl in REWARD_LEVELS)
METRIC_KEYS = {"partial": "radgraph_f1", "simple": "radgraph_f1_simple", "complete": "radgraph_f1_complete"}
DEFINITION = (f"F1RadGraph (Delbrouck et al. 2022) via {PACKAGE}=={PACKAGE_VERSION}; model {PRIMARY_MODEL} "
              f"({HF_REPO}@{HF_REVISION[:8]}); primary reward {PRIMARY_REWARD}; per-study F1, 0 if either "
              "text is empty/whitespace or either report has no entity; mean over studies")


# ----------------------------------------------------------------- rewards
def _candidates(annotation: Mapping, level: str) -> set:
    out = []
    ents = annotation["entities"]
    for ent in ents.values():
        rels = ent["relations"]
        if level == "simple":
            out.append((ent["tokens"], ent["label"]))
        elif level == "partial":
            out.append((ent["tokens"], ent["label"], True) if rels else (ent["tokens"], ent["label"]))
        elif level == "complete":
            if not rels:
                out.append((ent["tokens"], ent["label"]))
            else:
                out.extend((ent["tokens"].lower(), ent["label"], r[0], ents[r[1]]["tokens"].lower()) for r in rels)
        else:
            raise ValueError(f"unknown reward level {level!r}")
    return set(out)


def _f1(h: set, r: set) -> float:
    p = sum(1 for x in h if x in r) / len(h) if h else 0.0
    rc = sum(1 for x in r if x in h) / len(r) if r else 0.0
    return 2 * p * rc / (p + rc) if (p + rc) > 0 else 0.0


def reward(hyp_annotation: Mapping, ref_annotation: Mapping, level: str = PRIMARY_REWARD) -> float:
    """``radgraph.rewards.compute_reward`` for one level ('simple', 'partial', 'complete')."""
    if level not in REWARD_LEVELS:
        raise ValueError(f"unknown reward level {level!r}")
    if not hyp_annotation["entities"] or not ref_annotation["entities"]:
        return 0.0
    return _f1(_candidates(hyp_annotation, level), _candidates(ref_annotation, level))


def rewards_all(hyp_annotation: Mapping, ref_annotation: Mapping) -> Dict[str, float]:
    return {lvl: reward(hyp_annotation, ref_annotation, lvl) for lvl in REWARD_LEVELS}


def is_empty(text) -> bool:
    return text is None or (isinstance(text, float) and text != text) or str(text).strip() == ""


def slim(annotation: Mapping) -> Dict[str, object]:
    """Keep only what the rewards use (entities: tokens, label, relations)."""
    return {"entities": {k: {"tokens": e["tokens"], "label": e["label"],
                             "relations": [list(r) for r in e["relations"]]}
                         for k, e in annotation["entities"].items()}}


def text_key(model_type: str, text: str) -> str:
    return hashlib.sha1(f"{model_type}\x00{text}".encode("utf-8")).hexdigest()


def sha256_file(path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------- cache
class AnnotationCache:
    """text key -> slim annotation, stored as gzip JSON (local, git-ignored; MIMIC-derived)."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self.data: Dict[str, dict] = {}
        if self.path and self.path.exists():
            with gzip.open(self.path, "rt", encoding="utf-8") as f:
                payload = json.load(f)
            self.data = payload["annotations"]
            self.meta = payload.get("meta", {})
        else:
            self.meta = {}

    def __contains__(self, key):
        return key in self.data

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def __len__(self):
        return len(self.data)

    def save(self, meta: Optional[Mapping] = None):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if meta:
            self.meta = dict(meta)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump({"meta": self.meta, "annotations": self.data}, f)
        os.replace(tmp, self.path)


# --------------------------------------------------------------- model files
def ensure_model_dir(model_type: str = PRIMARY_MODEL, model_root: Path = DEFAULT_MODEL_ROOT,
                     verify_sha256: bool = True) -> Dict[str, object]:
    """Verify the pinned archive and extract it to ``model_root/<model_type>/`` (the layout
    ``radgraph.RadGraph(model_cache_dir=model_root)`` reads). Returns file provenance."""
    if model_type not in ARCHIVES:
        raise ValueError(f"unknown RadGraph model {model_type!r}; one of {sorted(ARCHIVES)}")
    fname, want = ARCHIVES[model_type]
    model_root = Path(model_root)
    archive = model_root / fname
    target = model_root / model_type
    info: Dict[str, object] = {"model_type": model_type, "hf_repo": HF_REPO, "hf_revision": HF_REVISION,
                               "archive": fname, "archive_sha256_expected": want}
    if not archive.exists():
        raise FileNotFoundError(f"{archive} missing: download {fname} from {HF_REPO}@{HF_REVISION} "
                                "(see experiments/experiment2/SCORERS.md)")
    if verify_sha256:
        got = sha256_file(archive)
        if got != want:
            raise RuntimeError(f"sha256 mismatch for {archive}: {got}")
        info["archive_sha256"] = got
    if not (target / "config.json").exists() or not (target / "weights.th").exists():
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tar:
            root = target.resolve()
            for m in tar.getmembers():
                dest = (target / m.name).resolve()
                if not (dest == root or root in dest.parents) or m.issym() or m.islnk() or m.isdev():
                    raise RuntimeError(f"unsafe member in {fname}: {m.name}")
            tar.extractall(path=target, filter="data")
    cfg = json.loads((target / "config.json").read_text())
    info["weights_sha256"] = sha256_file(target / "weights.th") if verify_sha256 else None
    info["config_sha256"] = sha256_file(target / "config.json")
    try:
        info["base_transformer"] = cfg["dataset_reader"]["token_indexers"]["bert"]["model_name"]
        info["max_span_width"] = cfg["dataset_reader"]["max_span_width"]
    except KeyError:
        pass
    return info


def _hf_cached_revision(model_name: str) -> Optional[str]:
    """Commit of ``model_name`` in the local HF cache (refs/main), if present."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except Exception:  # pragma: no cover
        return None
    ref = Path(HF_HUB_CACHE) / f"models--{model_name.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


# --------------------------------------------------------------- annotator
class RadGraphAnnotator:
    """Cached RadGraph annotations. ``backend`` (tests) is a callable ``list[str] -> dict``
    with the ``radgraph.RadGraph.__call__`` output format ({"0": {"entities": ...}, ...})."""

    def __init__(self, model_type: str = PRIMARY_MODEL, model_root: Path = DEFAULT_MODEL_ROOT,
                 device: str = "cpu", cache_path: Optional[Path] = None, verify_sha256: bool = True,
                 backend: Optional[Callable[[List[str]], Mapping]] = None, chunk_size: int = 256):
        self.model_type = model_type
        self.device = device
        self.chunk_size = int(chunk_size)
        self.cache = AnnotationCache(cache_path)
        self.n_annotated = 0
        if backend is not None:
            self.backend = backend
            self.provenance = {"model_type": model_type, "backend": "injected (tests)"}
            return
        self.provenance = ensure_model_dir(model_type, model_root, verify_sha256)
        import torch
        import transformers
        import radgraph
        from importlib.metadata import version

        pkg_version = version(PACKAGE)
        if pkg_version != PACKAGE_VERSION:
            raise RuntimeError(f"radgraph {pkg_version} installed; pinned {PACKAGE_VERSION}")
        # cuda=-1: build and load on the CPU (weights_only=True in the package), then move.
        rg = radgraph.RadGraph(model_type=model_type, model_cache_dir=str(Path(model_root)), cuda=-1)
        if device != "cpu":
            rg.device = torch.device(device)
            rg.model = rg.model.to(rg.device)
        self.backend = rg
        base = self.provenance.get("base_transformer")
        self.provenance.update({"package": f"{PACKAGE}=={pkg_version}", "device": device,
                                "torch": torch.__version__, "transformers": transformers.__version__,
                                "base_transformer_hf_revision": _hf_cached_revision(base) if base else None,
                                "inference_batch_size": 1, "dtype": "fp32"})

    def info(self) -> Dict[str, object]:
        return {**self.provenance, "definition": DEFINITION, "n_cached": len(self.cache),
                "n_annotated_this_run": self.n_annotated}

    def annotate(self, texts: Sequence[str], progress_every: int = 0) -> List[dict]:
        """Slim annotation per text (empty texts must be filtered by the caller)."""
        keys = [text_key(self.model_type, t) for t in texts]
        todo: Dict[str, str] = {}
        for k, t in zip(keys, texts):
            if k not in self.cache and k not in todo:
                todo[k] = t
        t0, done = time.time(), 0
        items = list(todo.items())
        for lo in range(0, len(items), self.chunk_size):
            chunk = items[lo: lo + self.chunk_size]
            out = self.backend([t for _, t in chunk])
            for i, (k, _) in enumerate(chunk):
                if str(i) not in out:
                    raise RuntimeError("RadGraph returned no annotation for a document of the chunk")
                self.cache[k] = slim(out[str(i)])
            done += len(chunk)
            self.n_annotated += len(chunk)
            self.cache.save({"model_type": self.model_type, "hf_revision": HF_REVISION})
            if progress_every and (done % progress_every < self.chunk_size or done == len(items)):
                print(f"  radgraph {done:,}/{len(items):,} new texts ({time.time() - t0:.0f}s)", flush=True)
        return [self.cache[k] for k in keys]


def score_pairs(hyps: Sequence[str], refs: Sequence[str], annotator: RadGraphAnnotator,
                progress_every: int = 0) -> Dict[str, np.ndarray]:
    """Per-study F1 for every reward level: {'radgraph_f1_simple': (n,), ...partial, ...complete}."""
    if len(hyps) != len(refs):
        raise ValueError("hyps and refs must have equal length")
    hyps = ["" if is_empty(h) else str(h) for h in hyps]
    refs = ["" if is_empty(r) else str(r) for r in refs]
    nonempty = [i for i in range(len(hyps)) if hyps[i] and refs[i]]
    texts = [hyps[i] for i in nonempty] + [refs[i] for i in nonempty]
    ann = annotator.annotate(texts, progress_every)
    m = len(nonempty)
    out = {c: np.zeros(len(hyps), dtype=np.float64) for c in SCORE_COLUMNS}
    for j, i in enumerate(nonempty):
        r = rewards_all(ann[j], ann[m + j])
        for lvl in REWARD_LEVELS:
            out[f"radgraph_f1_{lvl}"][i] = r[lvl]
    return out
