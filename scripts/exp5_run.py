#!/usr/bin/env python3
"""Experiment 5 CPU pipeline: corpus E, pooled image vectors, retrieval, retrieval metrics, condition
manifests and R-COPY outputs (val only; no test file is opened by any subcommand here).

Subcommands
-----------
``build-E``        corpus E = locked-train studies, ``target_original`` text, CheXbert U-Zero labels of that
                   text (``runs/E/ref_target_original_train.csv``); assertion L1; aggregate manifest
                   ``corpus_E_manifest.json`` (committed). Row-level table -> ``data/exp5/corpus_E/`` (ignored).
``pool``           RAD-DINO pooled vectors (mean of 145 tokens) for E (Exp 2b 40% cache + Exp 5 complement
                   cache) and for the val-dev / val-hold queries (Exp 2b val cache) -> ``data/exp5/index/``.
``retrieve``       top-``K_MAX`` items for every arm, val set and query kind (``ens3`` = K-ENS3 labels, ``oracle``
                   = reference labels; the image arm has no label query) -> ``data/exp5/retrieval/``.
``retrieval-metrics``  section 4 metrics (patient-cluster bootstrap CIs) -> ``retrieval_val.json`` (committed).
``conditions``     a G-ENC condition manifest for ``--set`` / ``--arm`` / ``--k`` / ``--template`` (or
                   ``--distractor``) -> ``runs/conditions/`` (ignored).
``rcopy``          R-COPY outputs (top-1 A-EX exemplar text) in the generation-file format.

Aggregates only on stdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import LABELS  # noqa: E402
from xraybench import exp5_corpus as KC  # noqa: E402
from xraybench import exp5_metrics as M  # noqa: E402
from xraybench import exp5_retrieve as R  # noqa: E402

SEED = 20261015
EXP = REPO / "experiments" / "experiment5"
RUNS = EXP / "runs"
DATA = REPO / "data" / "exp5"
IDX = DATA / "index"
RET = DATA / "retrieval"
MANIFEST = REPO / "experiments" / "experiment1" / "locked_cohort" / "manifest.csv"
REF_VAL = REPO / "experiments" / "experiment2" / "runs" / "scoring" / "chexbert" / "ref_target_original_val.csv"
REF_TRAIN = RUNS / "E" / "ref_target_original_train.csv"
C2LAB_VAL = REPO / "experiments" / "experiment2b" / "runs" / "c2lab_labels_seed20261015" / "val_labels.csv"
GENC_RUN = REPO / "experiments" / "experiment2b" / "runs" / "step2" / "G-ENC_seed20261015"
K_CHUNKS = DATA / "corpus_K" / "chunks.jsonl"
E_TABLE = DATA / "corpus_E" / "E.csv.gz"
SETS = ("val_dev", "val_hold")
SPLIT_NAME = "val"  # split label written into manifests; the Exp 5 test driver (exp5_test.py) sets "test"
ARMS = ("A-BM25", "A-DENSE", "A-EX", "A-EX-TXT")
ARM_CORPUS = {"A-BM25": "K", "A-DENSE": "K", "A-EX": "E", "A-EX-TXT": "E"}
K_MAX = 5
CHEX_COLS = [f"chexbert_{l.lower().replace(' ', '_')}" for l in LABELS]


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def uzero(path) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"study_id": str})
    return pd.DataFrame((d[CHEX_COLS].to_numpy() == 1).astype(np.int8), index=d["study_id"], columns=LABELS)


def load_set(name: str) -> pd.DataFrame:
    return pd.read_csv(EXP / "subsets" / f"{name}.csv", dtype=str)


def load_K() -> List[dict]:
    return [json.loads(l) for l in K_CHUNKS.read_text().splitlines() if l.strip()]


def load_E() -> pd.DataFrame:
    return pd.read_csv(E_TABLE, dtype={"study_id": str, "subject_id": str}, keep_default_na=False)


def k_label_matrix(chunks: List[dict]) -> np.ndarray:
    Lc = np.zeros((len(chunks), len(LABELS)), dtype=np.int8)
    for i, c in enumerate(chunks):
        for l in c["labels"]:
            Lc[i, LABELS.index(l)] = 1
    return Lc


def query_labels(set_ids: List[str], kind: str) -> np.ndarray:
    if kind == "oracle":
        return uzero(REF_VAL).loc[set_ids].to_numpy()
    q = pd.read_csv(RUNS / "kens3_val_labels.csv", dtype={"study_id": str}).set_index("study_id")
    return q.loc[set_ids, list(LABELS)].to_numpy().astype(np.int8)


# ---------------------------------------------------------------- build-E
def cmd_build_E(_a) -> int:
    man = pd.read_csv(MANIFEST, usecols=["study_id", "subject_id", "split", "target_original"], dtype=str,
                      keep_default_na=False)
    tr = man[man["split"] == "train"].copy()
    ref = uzero(REF_TRAIN)
    if set(ref.index) != set(tr["study_id"]):
        raise SystemExit("train CheXbert labels do not cover exactly the locked-train studies")
    KC.assert_train_only(tr["study_id"].tolist(), tr["subject_id"].tolist(), dict(zip(man["study_id"], man["split"])),
                         dict(zip(man["study_id"], man["subject_id"])))
    E = tr[["study_id", "subject_id", "target_original"]].rename(columns={"target_original": "text"}).reset_index(drop=True)
    E["text"] = E["text"].map(KC.normalise)
    lab = ref.loc[E["study_id"]].to_numpy()
    raw = pd.read_csv(REF_TRAIN, dtype={"study_id": str}).set_index("study_id").loc[E["study_id"], CHEX_COLS].to_numpy()
    for j, l in enumerate(LABELS):
        E[l] = lab[:, j]
    for j, l in enumerate(LABELS):
        E[f"mention__{l}"] = (raw[:, j] != 0).astype(np.int8)          # any CheXbert mention (pos / neg / uncertain)
    E_TABLE.parent.mkdir(parents=True, exist_ok=True)
    E.to_csv(E_TABLE, index=False, compression={"method": "gzip", "mtime": 0})
    lens = E["text"].str.len()
    rec = {"rule": "E = locked-train studies (Exp 1 manifest), text = target_original (normalised whitespace), labels = "
                   "CheXbert U-Zero of target_original; L1 asserted in code (xraybench.exp5_corpus.assert_train_only)",
           "n_studies": int(len(E)), "n_patients": int(E["subject_id"].nunique()),
           "label_prevalence": {l: round(float(E[l].mean()), 4) for l in LABELS},
           "text_chars": {"mean": round(float(lens.mean()), 1), "median": float(lens.median()), "max": int(lens.max()),
                          "share_over_1200": round(float((lens > KC.EVIDENCE_ITEM_CAP).mean()), 4)},
           "inputs_sha256": {"manifest": sha(MANIFEST), "ref_train_labels": sha(REF_TRAIN)},
           "table_sha256": sha(E_TABLE), "L1_assertion": "passed"}
    (EXP / "corpus_E_manifest.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"n": rec["n_studies"], "patients": rec["n_patients"]}))
    return 0


# ---------------------------------------------------------------- pool
def cmd_pool(_a) -> int:
    from xraybench import feature_cache_2b as fc

    man_sha = sha(MANIFEST)
    tag = fc.cache_tag(man_sha, fc.transform_tag_for("raddino"), "fp16")
    E = load_E()
    caches = [fc.ArrayCache(fc.split_dir(fc.DEFAULT_CACHE_ROOT, tag, "train", "generator_train_40pct"), split="train"),
              fc.ArrayCache(fc.split_dir(REPO / "data" / "cache" / "exp5_visual", tag, "train", "c2comp_train_complement"),
                            split="train")]
    vec = np.zeros((len(E), 768), np.float32)
    done = np.zeros(len(E), bool)
    for c in caches:
        arr = c.array("raddino")
        rows = [(i, c.row_of[s]) for i, s in enumerate(E["study_id"]) if s in c.row_of and not done[i]]
        for lo in range(0, len(rows), 2048):
            part = rows[lo:lo + 2048]
            ii = np.array([p[0] for p in part])
            rr_ = np.array([p[1] for p in part])
            o = np.argsort(rr_)
            vec[ii[o]] = R.raddino_pooled(arr[rr_[o]])
            done[ii] = True
    if not done.all():
        raise SystemExit(f"{int((~done).sum())} train studies have no RAD-DINO tokens")
    IDX.mkdir(parents=True, exist_ok=True)
    np.save(IDX / "E_raddino_pooled.npy", vec)
    val = fc.ArrayCache(fc.split_dir(fc.DEFAULT_CACHE_ROOT, tag, "val", None), split="val")
    for s in SETS:
        ids = load_set(s)["study_id"].tolist()
        rows = np.array([val.row_of[i] for i in ids])
        o = np.argsort(rows)
        q = np.zeros((len(ids), 768), np.float32)
        q[o] = R.raddino_pooled(val.array("raddino")[rows[o]])
        np.save(IDX / f"{s}_raddino_pooled.npy", q)
    print(json.dumps({"E": int(len(E)), "sets": list(SETS)}))
    return 0


# ---------------------------------------------------------------- retrieve
def cmd_retrieve(_a) -> int:
    chunks = load_K()
    bm = R.BM25([f"{c['title']} {c['text']}" for c in chunks])
    K_med = np.load(IDX / "K_medcpt.npy")
    E_med = np.load(IDX / "E_medcpt.npy")
    E_img = np.load(IDX / "E_raddino_pooled.npy")
    qcache = json.loads((IDX / "query_medcpt.json").read_text())
    qvec = np.load(IDX / "query_medcpt.npy")
    qv = lambda t: qvec[qcache[t]]  # noqa: E731
    RET.mkdir(parents=True, exist_ok=True)
    for s in SETS:
        ids = load_set(s)["study_id"].tolist()
        for kind in ("ens3", "oracle"):
            labs = query_labels(ids, kind)
            lq = [R.label_query(R.positives(r)) for r in labs]
            ls = [R.label_sentence(R.positives(r)) for r in labs]
            out = {}
            out["A-BM25"] = np.stack([bm.topk(q, K_MAX)[0] for q in lq])
            out["A-DENSE"] = R.cosine_topk(np.stack([qv(q) for q in lq]), K_med, K_MAX)[0]
            out["A-EX-TXT"] = R.cosine_topk(np.stack([qv(q) for q in ls]), E_med, K_MAX)[0]
            if kind == "ens3":
                out["A-EX"] = R.cosine_topk(np.load(IDX / f"{s}_raddino_pooled.npy"), E_img, K_MAX)[0]
            np.savez(RET / f"{s}_{kind}.npz", study_ids=np.array(ids), **out)
    print(json.dumps({"sets": list(SETS), "k_max": K_MAX}))
    return 0


def load_ret(s: str, kind: str = "ens3") -> Dict[str, np.ndarray]:
    z = np.load(RET / f"{s}_{kind}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- retrieval metrics
def cmd_retrieval_metrics(_a) -> int:
    from xraybench.stats import PatientBootstrap

    chunks = load_K()
    Lc = k_label_matrix(chunks)
    E = load_E()
    Pd = E[list(LABELS)].to_numpy().astype(np.int8)
    out = {"definition": "DESIGN.md section 4; P(q) = CheXbert U-Zero labels of the query's target_original; "
                         "cluster bootstrap B = 2,000, seed 20261015", "sets": {}}
    for s in SETS:
        st = load_set(s)
        ids = st["study_id"].tolist()
        Pq = uzero(REF_VAL).loc[ids].to_numpy()
        boot = PatientBootstrap(st["subject_id"].to_numpy(), n_boot=2000, seed=SEED)
        res = {}
        for kind in ("ens3", "oracle"):
            ret = load_ret(s, kind)
            for arm in ARMS:
                if arm not in ret:
                    continue
                for k in (1, 3, 5):
                    top = ret[arm][:, :k]
                    m = (M.retrieval_metrics_E(Pq, Pd[top]) if ARM_CORPUS[arm] == "E" else M.retrieval_metrics_K(Pq, Lc[top]))
                    row = {}
                    for name, v in m.items():
                        row[name] = {kk: round(vv, 4) for kk, vv in M.bootstrap_ci(M.MeanScore(v), boot).items()}
                        row[name]["n"] = int((~np.isnan(v)).sum())
                    res[f"{arm}|{kind}|k{k}"] = row
        if True:  # L4: top-1 exemplar near-duplicate of the query's own reference text
            man = pd.read_csv(MANIFEST, usecols=["study_id", "target_original"], dtype=str, keep_default_na=False)
            ref_txt = man.set_index("study_id").loc[ids, "target_original"].tolist()
            top1 = E["text"].to_numpy()[load_ret(s, "ens3")["A-EX"][:, 0]]
            nd = M.near_dup_top1(ref_txt, top1)
            res["L4_A-EX_top1_near_duplicate_rate"] = round(float(nd.mean()), 4)
            top1t = E["text"].to_numpy()[load_ret(s, "ens3")["A-EX-TXT"][:, 0]]
            res["L4_A-EX-TXT_top1_near_duplicate_rate"] = round(float(M.near_dup_top1(ref_txt, top1t).mean()), 4)
        out["sets"][s] = {"n_studies": len(ids), "n_patients": int(st["subject_id"].nunique()), "metrics": res}
    (EXP / "retrieval_val.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({s: len(v["metrics"]) for s, v in out["sets"].items()}))
    return 0


# ---------------------------------------------------------------- conditions
def _c2lab_val() -> Dict[str, List[str]]:
    d = pd.read_csv(C2LAB_VAL, dtype={"study_id": str})
    cols = [f"pred_{l.lower().replace(' ', '_')}" for l in LABELS]
    return {s: [l for l, v in zip(LABELS, row) if int(v) == 1] for s, row in zip(d["study_id"], d[cols].to_numpy())}


def evidence_texts(arm: str, idx: np.ndarray, chunks=None, E=None) -> List[str]:
    if ARM_CORPUS[arm] == "K":
        return [chunks[i]["text"] for i in idx]
    return [E["text"].iat[i] for i in idx]


def write_conditions(path: Path, st: pd.DataFrame, template: str, evidence: List[str], condition: str) -> Dict[str, object]:
    c2 = _c2lab_val()
    ids = st["study_id"].tolist()
    df = pd.DataFrame({"row_key": [f"{condition}|{s}" for s in ids], "condition": condition, "study_id": ids,
                       "subject_id": st["subject_id"].tolist(), "split": SPLIT_NAME, "model": "G-ENC", "seed": str(SEED),
                       "template": template, "labels_json": [json.dumps(c2[s]) for s in ids],
                       "image_source": [f"orig:{s}" for s in ids], "evidence": evidence})
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return {"path": str(path.relative_to(REPO)), "sha256": sha(path), "rows": len(df),
            "evidence_chars_mean": float(np.mean([len(e) for e in evidence]))}


def cmd_conditions(a) -> int:
    st = load_set(a.set)
    ret = load_ret(a.set, "ens3")
    chunks = load_K() if ARM_CORPUS[a.arm] == "K" else None
    E = load_E() if ARM_CORPUS[a.arm] == "E" else None
    ev = [R.evidence_block(evidence_texts(a.arm, row[:a.k], chunks, E)) for row in ret[a.arm]]
    name = f"{a.set}__{a.arm}__k{a.k}__{a.template}"
    info = write_conditions(RUNS / "conditions" / f"{name}.csv", st, a.template, ev, name)
    print(json.dumps({"name": name, "rows": info["rows"], "evidence_chars_mean": round(info["evidence_chars_mean"], 1)}))
    return 0


DISTRACTORS = ("CLEAN", "IRR", "CONTRA", "NORMAL", "SHUF", "EMPTY")


def distractor_pools(arm: str, chunks=None, E=None):
    """Candidate item sets (section 6.4), frozen rules:
    E: IRR candidates = exemplars without any positive pathology (12 labels); per query additionally no CheXbert
       mention of the query's positive labels. CONTRA = exemplars positive for >= 1 pathology of N(q) and for none
       of P(q). NORMAL = exemplars positive for No Finding.
    K: IRR = chunks whose rule labels contain no pathology; CONTRA = chunks labelled with >= 1 pathology of N(q) and
       none of P(q); NORMAL = pathology-free chunks of the documents fetched for 'No Finding'."""
    if ARM_CORPUS[arm] == "E":
        lab = E[list(LABELS)].to_numpy().astype(bool)
        men = E[[f"mention__{l}" for l in LABELS]].to_numpy().astype(bool)
        normal = lab[:, LABELS.index("No Finding")]
        return lab, men, normal
    lab = k_label_matrix(chunks).astype(bool)
    normal = np.array([c.get("source_id") is not None and not lab[i][M.PATH12].any() and _nf_doc(c) for i, c in enumerate(chunks)])
    return lab, lab.copy(), normal


_NF_DOCS = None


def _nf_doc(c) -> bool:
    global _NF_DOCS
    if _NF_DOCS is None:
        docs = [json.loads(l) for l in (DATA / "corpus_K" / "docs.jsonl").read_text().splitlines() if l.strip()]
        _NF_DOCS = {d["source_id"] for d in docs if d.get("label_query") == "No Finding"}
    return c["source_id"] in _NF_DOCS


def cmd_distractors(a) -> int:
    """Condition manifests of the six robustness conditions for R* (val set) + injected-label arrays."""
    st = load_set(a.set)
    ids = st["study_id"].tolist()
    ret = load_ret(a.set, "ens3")[a.arm][:, :a.k]
    chunks = load_K() if ARM_CORPUS[a.arm] == "K" else None
    E = load_E() if ARM_CORPUS[a.arm] == "E" else None
    lab, men, normal = distractor_pools(a.arm, chunks, E)
    path = M.PATH12
    Pq = uzero(REF_VAL).loc[ids].to_numpy().astype(bool)
    m = int(np.ceil(a.k / 2))
    no_path = ~(lab & path).any(1)
    normal_idx = np.flatnonzero(normal)
    out, info = {c: [] for c in DISTRACTORS}, {}
    injected = {c: np.zeros((len(ids), len(LABELS)), np.int8) for c in DISTRACTORS}
    n_fallback = {c: 0 for c in ("IRR", "CONTRA", "NORMAL")}
    for i, sid in enumerate(ids):
        rng = np.random.default_rng([SEED, i])
        own = list(ret[i])
        pq, nq = Pq[i] & path, ~Pq[i] & path
        texts = lambda idx: evidence_texts(a.arm, idx, chunks, E)  # noqa: E731
        out["CLEAN"].append(R.evidence_block(texts(own)))
        out["SHUF"].append(R.evidence_block(texts(own[::-1])))
        out["EMPTY"].append("")
        irr_ok = no_path & ~(men[:, pq].any(1) if pq.any() else np.zeros(len(no_path), bool))
        con_ok = (lab[:, nq].any(1)) & ~(lab[:, pq].any(1) if pq.any() else np.zeros(len(no_path), bool))
        for cond, ok in (("IRR", irr_ok), ("CONTRA", con_ok)):
            cand = np.setdiff1d(np.flatnonzero(ok), own)
            if len(cand) < m:
                n_fallback[cond] += 1
                out[cond].append(R.evidence_block(texts(own)))
                continue
            pick = rng.choice(cand, size=m, replace=False)
            new = own[:a.k - m] + list(pick)
            out[cond].append(R.evidence_block(texts(new)))
            injected[cond][i] = (lab[pick] & nq).any(0)
        if pq.any() and len(normal_idx) >= a.k:
            pick = rng.choice(np.setdiff1d(normal_idx, own), size=a.k, replace=False)
            out["NORMAL"].append(R.evidence_block(texts(list(pick))))
        else:
            n_fallback["NORMAL"] += int(pq.any())
            out["NORMAL"].append(R.evidence_block(texts(own)))
    tag = f"{a.set}__{a.arm}__k{a.k}__{a.template}"
    for c in DISTRACTORS:
        name = f"{tag}__{c}"
        tpl = "rag_injected" if c == "EMPTY" else a.template
        info[c] = write_conditions(RUNS / "conditions" / f"{name}.csv", st, tpl, out[c], name)
    np.savez(RUNS / "conditions" / f"{tag}__injected.npz", **injected)
    rec = {"rule": distractor_pools.__doc__, "seed": SEED, "m_replaced": m, "positions_replaced": "last m ranks",
           "no_candidate_fallback_rows": n_fallback, "manifests": info}
    (RUNS / "conditions" / f"{tag}__distractors.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"tag": tag, "fallback": n_fallback}))
    return 0


def cmd_rcopy(a) -> int:
    st = load_set(a.set)
    ret = load_ret(a.set, "ens3")
    E = load_E()
    txt = E["text"].to_numpy()[ret["A-EX"][:, 0]]
    out = RUNS / "generations" / f"{a.set}__R-COPY.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"study_id": st["study_id"], "subject_id": st["subject_id"], "split": SPLIT_NAME, "model_id": "R-COPY",
                  "seed": SEED, "generated_report": txt, "n_new_tokens": 0, "stop_reason": "copy",
                  "row_key": [f"R-COPY|{s}" for s in st["study_id"]], "condition": "R-COPY"}).to_csv(out, index=False)
    print(json.dumps({"rows": len(st)}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("build-E", "pool", "retrieve", "retrieval-metrics"):
        sp.add_parser(n)
    c = sp.add_parser("conditions")
    c.add_argument("--set", choices=SETS, required=True)
    c.add_argument("--arm", choices=ARMS, required=True)
    c.add_argument("--k", type=int, choices=(1, 3, 5), required=True)
    c.add_argument("--template", choices=("rag_injected", "rag_cite"), required=True)
    d = sp.add_parser("distractors")
    d.add_argument("--set", choices=SETS, required=True)
    d.add_argument("--arm", choices=ARMS, required=True)
    d.add_argument("--k", type=int, choices=(1, 3, 5), required=True)
    d.add_argument("--template", choices=("rag_injected", "rag_cite"), required=True)
    r = sp.add_parser("rcopy")
    r.add_argument("--set", choices=SETS, required=True)
    a = ap.parse_args(argv)
    return {"build-E": cmd_build_E, "pool": cmd_pool, "retrieve": cmd_retrieve, "retrieval-metrics": cmd_retrieval_metrics,
            "conditions": cmd_conditions, "rcopy": cmd_rcopy, "distractors": cmd_distractors}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
