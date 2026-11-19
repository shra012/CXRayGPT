"""Experiment 5: corpus rules, retrievers, metrics and the generation wrapper (synthetic data only)."""
import json
import random

import numpy as np
import pandas as pd
import pytest

from xraybench import LABELS
from xraybench import exp5_corpus as K
from xraybench import exp5_metrics as M
from xraybench import exp5_retrieve as R


# ---------------------------------------------------------------- corpus
def test_sentence_chunks_match_legacy_chunker():
    from xraybench.rag_hook import load_legacy_rag

    rag = load_legacy_rag()
    rng = random.Random(1)
    words = "the lung is clear. no effusion! a b c d e f. pneumothorax is seen? opacity x y z. word".split()
    for _ in range(200):
        t = " ".join(rng.choice(words) for _ in range(rng.randint(1, 500)))
        n = K.normalise(t)
        assert [n[a:b] for a, b in K.sentence_chunks(t)] == rag.chunk_text(t, max_chars=600, overlap=60, strategy="sentence")


def test_cap_text():
    t = "First sentence here. " * 100
    c = K.cap_text(t, 1200)
    assert len(c) <= 1200 and c.endswith(".")
    assert K.cap_text("x" * 2000, 1200) == "x" * 1200


def test_lexicon_labels_and_no_finding_never_assigned():
    lex = K.LabelLexicon(substr={l: () for l in LABELS}, words={l: () for l in LABELS})
    lex.substr["Pleural Effusion"] = ("effusion",)
    lex.substr["Support Devices"] = ("tube",)
    lex.words["Pneumothorax"] = ("pneumothorax",)
    lex.substr["No Finding"] = ("normal",)
    assert lex.labels("Small effusion; NG tube. No pneumothorax.") == ["Pleural Effusion", "Pneumothorax", "Support Devices"]
    assert lex.labels("hydropneumothoraxes") == []                 # whole-word rule for RadLex names
    assert "No Finding" not in lex.labels("normal study")


def test_dedup_exact_and_near():
    base = " ".join(f"word{i}" for i in range(200))
    near = base.replace("word100 ", "other ", 1)
    texts = [base, base.upper(), near, "completely different text about pleural effusion and drainage tubes in icu"]
    keep, st = K.dedup_keep(texts)
    assert keep.tolist() == [True, False, False, True]
    assert st["exact_removed"] == 1 and st["near_removed"] == 1


def test_make_chunks_offsets():
    lex = K.LabelLexicon(substr={l: () for l in LABELS}, words={l: () for l in LABELS})
    doc = {"source": "wikipedia", "source_id": "x", "url": "u", "licence": "CC-BY-SA-4.0", "retrieved_utc": "t",
           "source_version": "v", "title": "T", "text": ("Sentence number one is here.  " * 60)}
    ch = K.make_chunks(doc, lex)
    t = K.normalise(doc["text"])
    assert all(t[c["char_start"]:c["char_end"]] == c["text"] for c in ch)
    assert set(K.CHUNK_FIELDS) <= set(ch[0])


def test_assert_train_only():
    split = {"s1": "train", "s2": "train", "s3": "val"}
    subj = {"s1": "p1", "s2": "p2", "s3": "p3"}
    K.assert_train_only(["s1", "s2"], ["p1", "p2"], split, subj)
    with pytest.raises(K.LeakageError):
        K.assert_train_only(["s1", "s3"], ["p1", "p3"], split, subj)
    with pytest.raises(K.LeakageError):
        K.assert_train_only(["s1"], ["p3"], split, subj)                 # a val patient
    with pytest.raises(K.LeakageError):
        K.assert_train_only(["s1"], ["p1"], split, subj, heldout_subjects=["p1"])
    nb = np.array([[0, 1], [1, 0]])
    allowed = K.exclude_same_patient(nb, np.array(["p1", "p2"]), np.array(["p1", "p9"]))
    assert allowed.tolist() == [[False, True], [True, True]]


# ---------------------------------------------------------------- retrieval
def test_bm25_ranks_matching_doc_first():
    docs = ["pleural effusion is fluid in the pleural space", "pneumothorax is air", "cardiomegaly heart size"]
    bm = R.BM25(docs)
    idx, s = bm.topk("pleural effusion", 3)
    assert idx[0] == 0 and s[0] > s[1]
    assert np.all(bm.scores("zzz") == 0)


def test_cosine_topk_and_exclude():
    D = np.eye(4, dtype=np.float32)
    Q = np.array([[1, 0.1, 0, 0], [0, 0, 0, 1]], dtype=np.float32)
    idx, _ = R.cosine_topk(Q, D, 2)
    assert idx[0, 0] == 0 and idx[1, 0] == 3
    idx, _ = R.cosine_topk(Q, D, 1, exclude=np.array([True, False, False, False]))
    assert idx[0, 0] == 1


def test_queries_and_evidence_block():
    assert R.label_query([]) == R.NORMAL_QUERY
    assert R.label_query(["No Finding"]) == R.NORMAL_QUERY
    assert R.label_query(["Edema", "Atelectasis"]) == "atelectasis edema pulmonary edema"
    assert R.label_sentence(["Pleural Effusion"]).startswith("Chest radiograph showing pleural effusion")
    b = R.evidence_block(["a.", "b " * 1000])
    assert b.startswith("[E1] a.\n[E2] ") and len(b.split("\n")[1]) <= 1200 + 5


# ---------------------------------------------------------------- metrics
def _lab(*names):
    v = np.zeros(14, dtype=np.int8)
    for n in names:
        v[LABELS.index(n)] = 1
    return v


def test_retrieval_metrics_E():
    q = np.stack([_lab("Edema", "Pleural Effusion"), _lab("No Finding")])
    d = np.stack([np.stack([_lab("Edema"), _lab("Pneumothorax")]), np.stack([_lab("No Finding"), _lab("Edema")])])
    m = M.retrieval_metrics_E(q, d)
    assert m["recall"][0] == 0.5 and np.isnan(m["recall"][1])
    assert m["contamination"].tolist() == [0.5, 0.5]
    assert m["exact_precision"].tolist() == [0.0, 0.5]
    assert 0 < m["ndcg"][0] < 1 and m["ndcg"][1] == pytest.approx(1 / (1 + 1 / np.log2(3)))


def test_retrieval_metrics_K():
    q = np.stack([_lab("Edema"), _lab()])
    c = np.stack([np.stack([_lab("Edema", "Pneumonia"), _lab()]), np.stack([_lab("Edema"), _lab()])])
    m = M.retrieval_metrics_K(q, c)
    assert m["recall"][0] == 1 and np.isnan(m["recall"][1])
    assert m["off_topic"].tolist() == [0.5, 1.0]


def test_micro_f1_and_paired_delta():
    from xraybench.stats import PatientBootstrap

    rng = np.random.default_rng(0)
    ref = rng.integers(0, 2, (60, 14))
    a = ref.copy()
    a[:30, 0] = 1 - a[:30, 0]
    fa, fb = M.MicroF1(a, ref), M.MicroF1(ref, ref)
    assert fb.point() == 1.0 and fa.point() < 1
    boot = PatientBootstrap(np.repeat(np.arange(20), 3), n_boot=200, seed=1)
    d = M.paired_delta(fa, fb, boot)
    assert d["delta"] > 0 and d["ci_low"] > 0


def test_copy_rate_and_citations():
    ev = ["There is a small left pleural effusion. Heart size is normal."]
    c, n = M.copy_rate("There is a small left pleural effusion [E1]. Lungs are clear.", ev)
    assert (c, n) == (1, 2)
    s, nums = M.parse_citations("Small effusion [E2][E1] [E2].")
    assert nums == [2, 1] and s == "Small effusion."


def test_faithfulness_counts():
    recs = [{"study": 0, "labels": ["entailment", "neutral"], "cited": [0], "n_markers": 1, "n_valid_markers": 1, "wrong": False},
            {"study": 0, "labels": ["contradiction", "neutral"], "cited": [1], "n_markers": 1, "n_valid_markers": 1, "wrong": None},
            {"study": 1, "labels": ["neutral", "entailment"], "cited": [0], "n_markers": 2, "n_valid_markers": 1, "wrong": True}]
    f = M.faithfulness(recs)
    assert f["n_sent"].tolist() == [2, 1] and f["supported"].tolist() == [1, 0]
    assert f["contradicted_only"].tolist() == [1, 0]
    assert f["n_cited_items_entailing"].tolist() == [1, 0] and f["n_markers"].tolist() == [2, 2]


def test_adoption_and_override():
    gen = np.stack([_lab("Edema"), _lab()])
    inj = np.stack([_lab("Edema", "Pneumothorax"), _lab("Edema")])
    a, n = M.adoption(gen, inj)
    assert a.tolist() == [1, 0] and n.tolist() == [2, 1]
    f, e = M.normal_override(gen, np.stack([_lab("Edema"), _lab("Atelectasis")]))
    assert f.tolist() == [0, 1] and e.tolist() == [1, 1]


def test_icc_and_mdd():
    x = np.repeat([0.0, 1.0, 2.0, 3.0], 5)
    assert M.icc_oneway(x, np.repeat(np.arange(4), 5)) == pytest.approx(1.0)
    m = M.mdd_scaled(0.01, 380, 289, 1230, 2986, 0.2)
    assert m["mdd_val"] == pytest.approx(0.028016, abs=1e-5) and m["mdd_target_deff"] > 0


# ---------------------------------------------------------------- generation wrapper (prompt equivalence)
def test_wrapper_renders_original_templates_identically():
    pytest.importorskip("torch")
    import importlib.util
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_t_exp5_generate", repo / "scripts" / "exp5_generate.py")
    G = importlib.util.module_from_spec(spec)
    sys.modules["_t_exp5_generate"] = G
    spec.loader.exec_module(G)
    eng = G.load_engine()
    orig_cls = eng.ConditionRows if not getattr(eng, "_exp5_installed", False) else eng.ConditionRows.__mro__[1]
    cond = pd.DataFrame({"row_key": ["a", "b", "c"], "condition": ["own"] * 3, "study_id": ["1", "2", "3"],
                         "subject_id": ["p"] * 3, "split": ["val"] * 3, "model": ["G-ENC"] * 3, "seed": ["20261015"] * 3,
                         "template": ["label_injected", "label_injected", "label_free"],
                         "labels_json": [json.dumps(["Edema"]), json.dumps([]), ""],
                         "image_source": ["orig:1", "orig:2", "orig:3"]})
    before = orig_cls(cond, None, []).prompts
    G.install()
    after = eng.ConditionRows(cond, None, []).prompts
    assert [p.text for p in before] == [p.text for p in after]
    assert "rag_cite" in eng.ALLOWED_TEMPLATES and "label_injected" in eng.ALLOWED_TEMPLATES
    cond2 = cond.assign(template=["rag_injected", "rag_cite", "rag_injected"], labels_json=[json.dumps(["Edema"])] * 3,
                        evidence=["[E1] x.", "[E1] y.\n[E2] z.", ""])
    rows = eng.ConditionRows(cond2, None, []).prompts
    assert "Evidence:\n[E1] x.\nWrite" in rows[0].text and "[E2] z.\nWrite" in rows[1].text and "cite" in rows[1].text
    assert "Evidence:\n\nWrite" in rows[2].text
    rag_text = (repo / "experiments/experiment2/prompts/rag_injected.txt").read_text()
    cite_text = (repo / "experiments/experiment5/prompts/rag_cite.txt").read_text()
    assert cite_text.replace(" After each sentence, cite the evidence items that support it as [E1], [E2], and so on.", "") == rag_text
