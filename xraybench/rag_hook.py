"""G5 retrieval hook: the legacy lexical retriever on the frozen non-MIMIC evidence corpus.

Reuses ``CXRayGPT1/rag.py`` unchanged (``chunk_text``, ``load_evidence_corpus``,
``HybridRetriever`` = 0.7 x word-TF-IDF(1-2) + 0.3 x char-TF-IDF(3-5) cosine,
``build_retrieval_query``, ``format_evidence_block``). ``rag.py`` imports
``CXRayGPT1.core`` at module level, which needs packages (nltk, the legacy ``xraygpt`` path)
that the evaluation environments do not carry, so the file is loaded here with a stub for
``.core``; the retrieval functions used do not reference anything from ``core``.

Corpus: ``data/evidence_{guideline,pubmed,ontology}.json`` (512 legacy documents; no MIMIC
text). The grid (DESIGN.md section 2, G5): top-k {3, 5} x chunking {sentence-600, char-400};
chosen on the val selection subset with seed 20261015, then frozen. The index hash
(sha256 of the chunked documents) goes into the freeze record (section 9.1).

Query: predicted labels only (the legacy query also used generated findings and a draft
summary; G5 is single-pass with the C4-lab labels; see the open-question note in the report).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from . import REPO_ROOT

LEGACY_RAG = REPO_ROOT / "CXRayGPT1" / "rag.py"
CORPUS_FILES = {
    "guideline": REPO_ROOT / "data" / "evidence_guideline.json",
    "pubmed": REPO_ROOT / "data" / "evidence_pubmed.json",
    "ontology": REPO_ROOT / "data" / "evidence_ontology.json",
}
CHUNKINGS = {"sentence600": {"strategy": "sentence", "chunk_chars": 600, "overlap": 60},
             "char400": {"strategy": "char", "chunk_chars": 400, "overlap": 60}}
TOP_K_GRID = (3, 5)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_legacy_rag():
    """Import ``CXRayGPT1/rag.py`` with a stub ``CXRayGPT1.core`` (only module-level names)."""
    name = "_xraybench_legacy_rag"
    if name in sys.modules:
        return sys.modules[name]
    pkg = types.ModuleType("_xraybench_legacy_pkg")
    pkg.__path__ = [str(LEGACY_RAG.parent)]
    core = types.ModuleType("_xraybench_legacy_pkg.core")

    def _unavailable(*_a, **_k):
        raise RuntimeError("legacy core function not available in the RAG hook")

    core.CLASSES = ["normal", "pneumonia", "covid"]
    for fn in ("compute_hallucination_score", "compute_text_metrics", "generate_structured_prediction",
               "safe_float", "tokenize_text"):
        setattr(core, fn, _unavailable)
    saved = {k: sys.modules.get(k) for k in ("_xraybench_legacy_pkg", "_xraybench_legacy_pkg.core")}
    sys.modules["_xraybench_legacy_pkg"] = pkg
    sys.modules["_xraybench_legacy_pkg.core"] = core
    try:
        spec = importlib.util.spec_from_file_location("_xraybench_legacy_pkg.rag", LEGACY_RAG)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
    sys.modules[name] = mod
    return mod


@dataclass
class RagConfig:
    top_k: int
    chunking: str

    def __post_init__(self):
        if self.top_k not in TOP_K_GRID or self.chunking not in CHUNKINGS:
            raise ValueError(f"RAG config outside the prespecified grid: top_k {self.top_k}, chunking {self.chunking}")

    @property
    def name(self) -> str:
        return f"top{self.top_k}_{self.chunking}"


class EvidenceRetriever:
    """Callable ``labels -> evidence block`` for ``PromptBuilder(evidence_fn=...)``."""

    def __init__(self, cfg: RagConfig, corpus_files: Dict[str, Path] = CORPUS_FILES):
        rag = load_legacy_rag()
        ch = CHUNKINGS[cfg.chunking]
        for f in corpus_files.values():
            if not Path(f).exists():
                raise FileNotFoundError(f"evidence corpus file missing: {f}")
        self.docs = rag.load_evidence_corpus(corpus_files["guideline"], corpus_files["pubmed"], corpus_files["ontology"],
                                             chunk_chars=ch["chunk_chars"], overlap=ch["overlap"],
                                             chunk_strategy=ch["strategy"])
        self.retriever = rag.HybridRetriever(self.docs)
        self._rag, self.cfg = rag, cfg
        self.record = {
            "config": {"top_k": cfg.top_k, "chunking": cfg.chunking, **ch},
            "legacy_rag_py_sha256": _sha256(LEGACY_RAG),
            "corpus_sha256": {k: _sha256(v) for k, v in corpus_files.items()},
            "n_chunks": len(self.docs),
            "index_sha256": hashlib.sha256(json.dumps(self.docs, sort_keys=True).encode()).hexdigest(),
            "query": "build_retrieval_query(predicted_labels=labels, predicted_findings=labels, short_summary='')",
        }

    def query(self, labels: Sequence[str]) -> str:
        return self._rag.build_retrieval_query({"predicted_labels": list(labels), "predicted_findings": list(labels),
                                                "short_summary": ""})

    def retrieve(self, labels: Sequence[str]) -> List[Dict[str, object]]:
        return self.retriever.retrieve(self.query(labels), top_k=self.cfg.top_k)

    def __call__(self, labels: Sequence[str]) -> str:
        return self._rag.format_evidence_block(self.retrieve(labels))
