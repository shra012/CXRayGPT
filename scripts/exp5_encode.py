#!/usr/bin/env python3
"""Experiment 5 [GPU]: MedCPT embeddings of corpus K chunks, corpus E texts and every val query string.

MedCPT (``models_external/exp5``, pinned revisions in ``PROVENANCE.json``): article encoder on
``[title, text]`` (K: chunk title = source title; E: empty title), query encoder on the K-arm label
queries and the A-EX-TXT label sentences of val-dev / val-hold (K-ENS3 and oracle labels). fp16, CLS,
L2-normalised. Outputs (git-ignored) in ``data/exp5/index/``. Run through ``scripts/gpu_lock.sh``
(env xrb-llm). Local model only; no text is printed.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from xraybench import exp5_retrieve as R  # noqa: E402

MODELS = REPO / "models_external" / "exp5"


def main() -> int:
    import exp5_run as X
    import torch

    torch.cuda.set_per_process_memory_fraction(min(1.0, 12288 / (torch.cuda.get_device_properties(0).total_memory / 2**20)))
    t0 = time.time()
    med = R.MedCPT(MODELS / "ncbi__MedCPT-Query-Encoder", MODELS / "ncbi__MedCPT-Article-Encoder", device="cuda")
    X.IDX.mkdir(parents=True, exist_ok=True)
    chunks = X.load_K()
    np.save(X.IDX / "K_medcpt.npy", med.articles([c["title"] for c in chunks], [c["text"] for c in chunks]))
    E = X.load_E()
    np.save(X.IDX / "E_medcpt.npy", med.articles([""] * len(E), E["text"].tolist(), batch=128))
    qs = set()
    for s in X.SETS:
        ids = X.load_set(s)["study_id"].tolist()
        for kind in ("ens3", "oracle"):
            for r in X.query_labels(ids, kind):
                p = R.positives(r)
                qs.add(R.label_query(p))
                qs.add(R.label_sentence(p))
    qs = sorted(qs)
    np.save(X.IDX / "query_medcpt.npy", med.queries(qs))
    (X.IDX / "query_medcpt.json").write_text(json.dumps({q: i for i, q in enumerate(qs)}))
    rec = {"K": len(chunks), "E": len(E), "queries": len(qs), "seconds": round(time.time() - t0, 1),
           "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
    (X.IDX / "encode_record.json").write_text(json.dumps(rec))
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
