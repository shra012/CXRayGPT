"""RadGraph F1 (xraybench.radgraph_scorer): CPU tests on made-up sentences only (no MIMIC text).

* Reward port: hand-computed cases, and equality with ``radgraph/rewards.py`` of the pinned
  package when it is importable (xrb-radgraph venv).
* Annotation cache, empty-text rule, chunking, safe archive extraction: injected backends.
* Real model (skipped unless the ``radgraph`` package and the pinned archive are present):
  per-study F1 equals the package's own ``F1RadGraph(reward_level="all")``; the
  ``radgraph-score`` CLI writes the score file the harness reads.

Run: ``CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONPATH=.:tests /home/shravan/venvs/xrb-radgraph/bin/python -m unittest discover -s tests -p test_exp2_radgraph.py``
"""
import importlib.util
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from xraybench import radgraph_scorer as RG  # noqa: E402

# Made-up sentences (not from any dataset).
HYPS = ["Mild enlargement of the cardiac silhouette with a small left pleural effusion.",
        "No focal consolidation. The lungs are clear.",
        "Right lower lobe opacity concerning for pneumonia.",
        "Endotracheal tube tip 4 cm above the carina.",
        "",
        "Stable mild pulmonary edema."]
REFS = ["The heart is mildly enlarged. Small left effusion is present.",
        "Lungs are clear without consolidation or effusion.",
        "Opacity in the right lower lobe, likely atelectasis.",
        "Endotracheal tube terminates 4 cm above the carina.",
        "Normal chest radiograph.",
        "   "]


def ann(*entities):
    """entities: (tokens, label, [(rel, target_id), ...]) -> annotation dict with ids '1'.."""
    return {"entities": {str(i + 1): {"tokens": t, "label": lab, "relations": [list(r) for r in rels]}
                         for i, (t, lab, rels) in enumerate(entities)}}


H = ann(("effusion", "OBS-DP", [("located_at", "2")]), ("pleural", "ANAT-DP", []), ("Heart", "ANAT-DP", []))
R_ = ann(("effusion", "OBS-DP", [("located_at", "2")]), ("Pleural", "ANAT-DP", []), ("edema", "OBS-DP", []))


def _rewards_module():
    spec = importlib.util.find_spec("radgraph")
    if spec is None or not spec.submodule_search_locations:
        return None
    path = Path(list(spec.submodule_search_locations)[0]) / "rewards.py"
    s = importlib.util.spec_from_file_location("radgraph_rewards_upstream", path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


def _real_model_available():
    if importlib.util.find_spec("radgraph") is None:
        return False
    return (RG.DEFAULT_MODEL_ROOT / RG.ARCHIVES["radgraph"][0]).exists()


class TestRewards(unittest.TestCase):
    def test_hand_computed(self):
        # simple: H {(effusion,OBS-DP),(pleural,ANAT-DP),(Heart,ANAT-DP)} vs
        #         R {(effusion,OBS-DP),(Pleural,ANAT-DP),(edema,OBS-DP)}: 1 common of 3/3 -> F1 1/3
        self.assertAlmostEqual(RG.reward(H, R_, "simple"), 1 / 3)
        # partial: (effusion,OBS-DP,True) common; others differ by case/label -> 1/3
        self.assertAlmostEqual(RG.reward(H, R_, "partial"), 1 / 3)
        # complete: relation tuple lowercases both ends -> ('effusion','OBS-DP','located_at','pleural') common
        self.assertAlmostEqual(RG.reward(H, R_, "complete"), 1 / 3)
        self.assertEqual(RG.reward(H, H, "partial"), 1.0)
        self.assertEqual(RG.reward(ann(), R_, "partial"), 0.0)
        self.assertEqual(RG.reward(H, ann(), "complete"), 0.0)
        with self.assertRaises(ValueError):
            RG.reward(H, R_, "all")
        # partial ignores the relation target, complete does not
        h2 = ann(("effusion", "OBS-DP", [("located_at", "2")]), ("left", "ANAT-DP", []))
        r2 = ann(("effusion", "OBS-DP", [("located_at", "2")]), ("right", "ANAT-DP", []))
        self.assertAlmostEqual(RG.reward(h2, r2, "partial"), 0.5)
        self.assertAlmostEqual(RG.reward(h2, r2, "complete"), 0.0)

    def test_matches_upstream_rewards(self):
        up = _rewards_module()
        if up is None:
            self.skipTest("radgraph package not importable (run in the xrb-radgraph venv)")
        rng = np.random.default_rng(0)
        vocab = ["effusion", "Effusion", "pleural", "left", "right", "edema", "heart", "lobe", "opacity"]
        labels = ["OBS-DP", "OBS-U", "OBS-DA", "ANAT-DP"]
        rels = ["located_at", "modify", "suggestive_of"]
        for _ in range(300):
            def rand_ann():
                n = int(rng.integers(0, 6))
                ents = []
                for _i in range(n):
                    r = [(rels[int(rng.integers(0, 3))], str(int(rng.integers(1, n + 1))))
                         for _j in range(int(rng.integers(0, 3)))]
                    ents.append((" ".join(rng.choice(vocab, size=int(rng.integers(1, 3)))),
                                 labels[int(rng.integers(0, 4))], r))
                return ann(*ents)
            a, b = rand_ann(), rand_ann()
            want = up.compute_reward(a, b, "all")
            got = tuple(RG.reward(a, b, lvl) for lvl in RG.REWARD_LEVELS)
            self.assertEqual(got, tuple(want))


def _toy_backend(calls):
    """Deterministic fake RadGraph: entities = lower-cased alphabetic words (OBS-DP);
    every word relates to the next one."""
    def backend(texts):
        calls.append(len(texts))
        out = {}
        for i, t in enumerate(texts):
            words = [w.strip(".,").lower() for w in t.split() if w.strip(".,").isalpha()]
            ents = {str(j + 1): {"tokens": w, "label": "OBS-DP",
                                 "relations": [["modify", str(j + 2)]] if j + 1 < len(words) else []}
                    for j, w in enumerate(words)}
            out[str(i)] = {"text": t, "entities": ents, "data_source": None}
        return out
    return backend


class TestAnnotatorAndScores(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_empty_rule_cache_and_chunks(self):
        calls = []
        cache = self.tmp / "c.json.gz"
        a = RG.RadGraphAnnotator(backend=_toy_backend(calls), cache_path=cache, chunk_size=3)
        s = RG.score_pairs(HYPS, REFS, a)
        self.assertEqual(sorted(s), sorted(RG.SCORE_COLUMNS))
        for c in RG.SCORE_COLUMNS:
            self.assertEqual(s[c].shape, (len(HYPS),))
            self.assertEqual(s[c][4], 0.0)      # empty hypothesis
            self.assertEqual(s[c][5], 0.0)      # whitespace-only reference
            self.assertTrue(((s[c] >= 0) & (s[c] <= 1)).all())
        self.assertEqual(sum(calls), 8)         # 4 non-empty pairs x 2 texts, all distinct
        self.assertTrue(all(n <= 3 for n in calls))
        self.assertTrue(cache.exists())
        calls2 = []
        b = RG.RadGraphAnnotator(backend=_toy_backend(calls2), cache_path=cache)
        s2 = RG.score_pairs(HYPS, REFS, b)
        self.assertEqual(calls2, [])            # everything cached
        for c in RG.SCORE_COLUMNS:
            np.testing.assert_array_equal(s[c], s2[c])
        # identical texts are annotated once; keys depend on model type
        calls3 = []
        c3 = RG.RadGraphAnnotator(model_type="radgraph-xl", backend=_toy_backend(calls3), cache_path=cache)
        RG.score_pairs(["Left effusion.", "Left effusion."], ["Left effusion.", "Edema."], c3)
        self.assertEqual(sum(calls3), 2)
        self.assertEqual(RG.score_pairs(["Left effusion."], ["Left effusion."], c3)["radgraph_f1_partial"][0], 1.0)

    def test_cache_holds_no_extra_fields(self):
        a = RG.RadGraphAnnotator(backend=_toy_backend([]))
        out = a.annotate(["Small effusion."])
        self.assertEqual(set(out[0]), {"entities"})
        self.assertEqual(set(out[0]["entities"]["1"]), {"tokens", "label", "relations"})

    def test_backend_missing_document_raises(self):
        a = RG.RadGraphAnnotator(backend=lambda texts: {})
        with self.assertRaises(RuntimeError):
            a.annotate(["Effusion."])

    def _tar(self, name, members):
        path = self.tmp / name
        with tarfile.open(path, "w:gz") as tar:
            for mname, data in members:
                info = tarfile.TarInfo(mname)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return path

    def test_archive_verification_and_safe_extract(self):
        cfg = json.dumps({"dataset_reader": {"token_indexers": {"bert": {"model_name": "toy/bert"}},
                                             "max_span_width": 7}}).encode()
        good = self._tar("radgraph.tar.gz", [("config.json", cfg), ("weights.th", b"w"), ("vocabulary/x.txt", b"v")])
        saved = dict(RG.ARCHIVES)
        try:
            RG.ARCHIVES["radgraph"] = ("radgraph.tar.gz", RG.sha256_file(good))
            info = RG.ensure_model_dir("radgraph", self.tmp)
            self.assertEqual(info["base_transformer"], "toy/bert")
            self.assertEqual(info["max_span_width"], 7)
            self.assertTrue((self.tmp / "radgraph" / "vocabulary" / "x.txt").exists())
            RG.ARCHIVES["radgraph"] = ("radgraph.tar.gz", "0" * 64)
            with self.assertRaisesRegex(RuntimeError, "sha256 mismatch"):
                RG.ensure_model_dir("radgraph", self.tmp)
            bad_root = self.tmp / "bad"
            bad_root.mkdir()
            evil = self._tar("bad/radgraph-xl.tar.gz", [("../escape.txt", b"x"), ("config.json", cfg)])
            RG.ARCHIVES["radgraph-xl"] = ("radgraph-xl.tar.gz", RG.sha256_file(evil))
            with self.assertRaisesRegex(RuntimeError, "unsafe member"):
                RG.ensure_model_dir("radgraph-xl", bad_root)
            self.assertFalse((self.tmp / "escape.txt").exists())
        finally:
            RG.ARCHIVES.clear()
            RG.ARCHIVES.update(saved)
        with self.assertRaises(FileNotFoundError):
            RG.ensure_model_dir("radgraph", self.tmp / "nowhere")
        with self.assertRaises(ValueError):
            RG.ensure_model_dir("echograph", self.tmp)


@unittest.skipUnless(_real_model_available(), "radgraph package or pinned radgraph.tar.gz not available")
class TestRealModelCPU(unittest.TestCase):
    """Real RadGraph model on the CPU (made-up sentences)."""

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.annotator = RG.RadGraphAnnotator("radgraph", device="cpu", cache_path=cls.tmp / "cache.json.gz")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_equals_package_f1radgraph(self):
        from radgraph import F1RadGraph

        ours = RG.score_pairs(HYPS, REFS, self.annotator)
        f1 = F1RadGraph(reward_level="all", model_type="radgraph", model_cache_dir=str(RG.DEFAULT_MODEL_ROOT), cuda=-1)
        # the package crashes on whitespace-only text; compare on the pairs it accepts
        keep = [i for i in range(len(HYPS)) if not (REFS[i].strip() == "" and REFS[i] != "")]
        _, rewards, _, _ = f1(hyps=[HYPS[i] for i in keep], refs=[REFS[i] for i in keep])
        for lvl_i, lvl in enumerate(RG.REWARD_LEVELS):
            np.testing.assert_allclose(ours[f"radgraph_f1_{lvl}"][keep], np.asarray(rewards[lvl_i]), atol=0)
        self.assertGreater(ours["radgraph_f1_partial"][3], 0.0)   # near-identical tube sentences
        info = self.annotator.info()
        self.assertEqual(info["archive_sha256"], RG.ARCHIVES["radgraph"][1])
        self.assertEqual(info["package"], "radgraph==0.1.18")

    def test_cli_and_harness(self):
        from test_xraybench_stats import _labels_file, _synthetic_manifest
        from xraybench import evaluate as E

        df, manifest = _synthetic_manifest(self.tmp)
        rng = np.random.default_rng(1)
        df["report_target"] = [REFS[i % 4] for i in range(len(df))]
        df.to_csv(manifest, index=False)
        val = df[df.split == "val"]
        gen = pd.DataFrame({"study_id": np.tile(val.study_id.to_numpy(), 2), "split": "val", "model_id": "toyG",
                            "seed": np.repeat([1, 2], len(val)),
                            "generated_report": [HYPS[int(i)] for i in rng.integers(0, 4, 2 * len(val))]})
        gpath = self.tmp / "gen.csv"
        gen.to_csv(gpath, index=False)
        out = self.tmp / "rg.csv"
        E.main(["radgraph-score", "--predictions", str(gpath), "--split", "val", "--manifest", str(manifest),
                "--allow-manifest-mismatch", "--out", str(out), "--cache", str(self.tmp / "cache.json.gz")])
        sc = pd.read_csv(out)
        self.assertEqual(len(sc), len(gen))
        self.assertEqual(set(sc.radgraph_model), {"radgraph"})
        side = json.loads(Path(str(out) + ".json").read_text())
        self.assertEqual(side["rows"], len(gen))
        self.assertNotIn("generated_report", sc.columns)
        ref = _labels_file(df, "val", self.tmp, "ref")
        lab = _labels_file(df, "val", self.tmp, "genlab", model="toyG", seeds=(1, 2), noise=0.2)
        res_path = self.tmp / "res.json"
        E.main(["evaluate", "--split", "val", "--gen-labels", str(lab), "--ref-labels", str(ref),
                "--radgraph-scores", str(out), "--manifest", str(manifest), "--allow-manifest-mismatch",
                "--n-boot", "50", "--out", str(res_path), "--runs-jsonl", str(self.tmp / "runs.jsonl"),
                "--test-access-log", str(self.tmp / "log.csv")])
        m = json.loads(res_path.read_text())["report"]["primary"]["u_zero"]["metrics"]
        self.assertAlmostEqual(m["radgraph_f1"]["point"], sc.groupby("seed").radgraph_f1_partial.mean().mean())


if __name__ == "__main__":
    unittest.main()
