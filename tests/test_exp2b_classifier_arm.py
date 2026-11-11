"""Experiment 2b classifier arm (CLASSIFIER_DESIGN_DRAFT.md): head model, ensembles, selection rule, CLI.

Synthetic data only (``tests/exp2_fixtures`` cohort, random feature caches, random prediction
files), CPU only, base env::

  CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/test_exp2b_classifier_arm.py
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import exp2_fixtures as fx
from xraybench import PROB_COLUMNS
from xraybench import feature_cache_2b as fc

REPO = Path(__file__).resolve().parents[1]
SEEDS = (20261015, 20261016, 20261017)


def load_script(name):
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                       # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(mod)
    return mod


K = load_script("exp2b_classifier_arm")


def write_array_cache(root, frame, manifest_sha, source, split, *, checkpoint_sha=None, seed=0):
    rng = np.random.default_rng(seed)
    rows = frame[frame["split"] == split]
    tag = fc.cache_tag(manifest_sha, fc.transform_tag_for(source, checkpoint_sha), "fp16")
    d = fc.split_dir(root, tag, split, None)
    cfg = {"split": split, "subset": None, "source": source, "precision": "fp16", "manifest_sha256": manifest_sha}
    w = fc.ArrayCacheWriter(d, rows["study_id"].astype(str).tolist(), rows["subject_id"].astype(str).tolist(),
                            shapes={source: fc.source_shape(source)}, config=cfg)
    n = len(rows)
    w.write(np.arange(n), {source: rng.standard_normal((n, *fc.source_shape(source))).astype(np.float16)})
    w.commit(np.arange(n))
    w.finalize()


def write_preds(path, frame, model_id, seeds=SEEDS, split="val", seed0=0, signal=None):
    rng = np.random.default_rng(seed0)
    rows = frame[frame["split"] == split]
    out = []
    for s in seeds:
        p = rng.uniform(0.02, 0.98, size=(len(rows), 14))
        if signal is not None:                      # make the model informative
            y = rows[[c.replace("prob_", "label_") for c in PROB_COLUMNS]].to_numpy(dtype=float)
            p = np.clip((1 - signal) * p + signal * y, 0.01, 0.99)
        df = pd.DataFrame(p, columns=list(PROB_COLUMNS))
        df.insert(0, "seed", s)
        df.insert(0, "model_id", model_id)
        df.insert(0, "split", split)
        df.insert(0, "subject_id", rows["subject_id"].astype(str).to_numpy())
        df.insert(0, "study_id", rows["study_id"].astype(str).to_numpy())
        out.append(df)
    pd.concat(out).to_csv(path, index=False)
    return path


# ====================================================================== model
class TestTokenMeanClassifier(unittest.TestCase):
    def test_shortcut_equals_literal_path(self):
        torch.manual_seed(0)
        for arm, blocks in K.HEAD_ARMS.items():
            init = {"weight": torch.randn(64, 768) * 0.02, "bias": torch.zeros(64)}
            m = K.TokenMeanClassifier(blocks, seed=1, hidden=64, proj_init=init).eval()
            v = {b.source: torch.randn(3, b.n_tokens, b.in_dim) for b in blocks}
            torch.testing.assert_close(m(v), m.forward_tokens(v), rtol=1e-4, atol=1e-5)
            self.assertEqual(tuple(m(v).shape), (3, 14))
            if arm == "K-FUSE":
                torch.testing.assert_close(m.projectors["eva"].weight, init["weight"])

    def test_shapes_init_and_guards(self):
        blocks = K.HEAD_ARMS["K-RAD"]
        a = K.TokenMeanClassifier(blocks, seed=5, hidden=4096)
        b = K.TokenMeanClassifier(blocks, seed=5, hidden=4096)
        self.assertEqual(sum(p.numel() for p in a.projectors.parameters()), 19_931_136)     # G-ENC projector size
        for (n1, p1), (_, p2) in zip(a.state_dict().items(), b.state_dict().items()):
            torch.testing.assert_close(p1, p2, msg=n1)                                      # seeded init
        with self.assertRaises(ValueError):
            a({"raddino": torch.randn(2, 144, 768)})
        with self.assertRaises(ValueError):
            K.TokenMeanClassifier(K.HEAD_ARMS["K-FUSE"], seed=1, hidden=64)                # needs MiniGPT-4 init


# ====================================================================== rule
def arm_res(point, lo_c2, lo_g1=0.05, pt_c2=None):
    return {"point": point, "vs_C2": {"point": pt_c2 if pt_c2 is not None else lo_c2 + 0.01, "ci_low": lo_c2},
            "vs_G1-cls": {"point": 0.08, "ci_low": lo_g1}}


class TestDecide(unittest.TestCase):
    def test_status_and_choice(self):
        prim = {"K-RAD": arm_res(0.830, -0.020), "K-ENS2": arm_res(0.848, -0.004), "K-ENS3": arm_res(0.852, 0.001)}
        d = K.decide(prim, prim)
        self.assertEqual(d["arms"]["K-RAD"]["status_vs_C2"], "BELOW")
        self.assertEqual(d["arms"]["K-ENS2"]["status_vs_C2"], "MATCHES")
        self.assertEqual(d["k_star"], "K-ENS3")                      # only EXCEEDS arm
        self.assertTrue(d["final"])

    def test_tie_prefers_fewer_models(self):
        prim = {"K-RAD": arm_res(0.8465, 0.001), "K-ENS2": arm_res(0.847, 0.002), "K-ENS3": arm_res(0.849, 0.003)}
        self.assertEqual(K.decide(prim, prim)["k_star"], "K-RAD")    # within 0.003 of the best
        prim["K-RAD"] = arm_res(0.8465, -0.002)                       # MATCHES only -> loses on status
        self.assertEqual(K.decide(prim, prim)["k_star"], "K-ENS2")

    def test_no_go_and_flags(self):
        prim = {"K-RAD": arm_res(0.75, -0.08, lo_g1=-0.001)}
        d = K.decide(prim, prim)
        self.assertIsNone(d["k_star"])
        self.assertFalse(d["final"])
        self.assertEqual(sorted(d["missing_arms"]), ["K-ENS2", "K-ENS3"])
        prim = {"K-RAD": arm_res(0.84, -0.005, pt_c2=0.002)}
        full = {"K-RAD": arm_res(0.84, -0.005, pt_c2=-0.003)}
        carve = {"K-RAD": arm_res(0.86, 0.02, pt_c2=0.03)}
        flags = K.decide(prim, full, carve)["arms"]["K-RAD"]["flags"]
        self.assertEqual(len(flags), 2)


class TestLogitMean(unittest.TestCase):
    def test_logit_mean(self):
        p = np.array([[0.2, 0.9]])
        np.testing.assert_allclose(K.logit_mean([p, p]), p)
        np.testing.assert_allclose(K.logit_mean([np.array([[0.2]]), np.array([[0.8]])]), [[0.5]])
        self.assertTrue(np.isfinite(K.logit_mean([np.array([[0.0, 1.0]])])).all())


# ====================================================================== CLI end to end
class TestCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.c = fx.make_cohort(cls.root / "cohort", n_train_patients=14, n_gen_patients=10, n_val_patients=12,
                               studies_per_patient=3)
        cls.f = cls.c["frame"]
        cls.common = ["--manifest", str(cls.c["manifest"]), "--manifest-sha256", cls.c["manifest_sha"]]
        cls.runs = cls.root / "runs"
        cls.preds = cls.root / "preds"
        cls.preds.mkdir()
        for name, s0 in (("C1", 1), ("C2", 2), ("G1-cls", 3)):
            write_preds(cls.preds / f"{name}.csv", cls.f, name, seed0=s0, signal=0.3 if name != "G1-cls" else 0.05)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def train_args(self, arm, seed, cache2b, extra=()):
        return ["train", "--arm", arm, "--seed", str(seed), "--smoke", "--epochs", "1", "--max-steps", "2",
                "--threads", "1", "--generator-csv", str(self.c["generator_csv"]), "--checksums", str(self.c["checksums"]),
                "--cache-root-2b", str(cache2b), "--runs-dir", str(self.runs), *self.common, *extra]

    def test_full_pipeline(self):
        c2b = self.root / "cache2b"
        for split in ("train", "val"):
            write_array_cache(c2b, self.f, self.c["manifest_sha"], "raddino", split, seed=7)
        for s in SEEDS:
            self.assertEqual(K.main(self.train_args("K-RAD", s, c2b, ["--hidden", "32"])), 0)
        rec = json.loads((self.runs / f"K-RAD_seed{SEEDS[0]}" / "run_record.json").read_text())
        self.assertFalse(rec["test_split_read"])
        self.assertIn("finished_utc", rec)
        self.assertEqual(rec["train"]["n"], len(pd.read_csv(self.c["generator_csv"])))
        self.assertEqual(K.main(self.train_args("K-RAD", SEEDS[0], c2b, ["--hidden", "32"])), 0)     # skip if done
        with self.assertRaises(SystemExit):
            K.main(["pool", "--arm", "K-RAD", "--runs-dir", str(self.runs)])                       # smoke refused
        self.assertEqual(K.main(["pool", "--arm", "K-RAD", "--runs-dir", str(self.runs), "--allow-smoke"]), 0)
        krad = self.runs / "K-RAD_val_seeds3.csv"
        self.assertEqual(sorted(pd.read_csv(krad)["seed"].unique()), list(SEEDS))
        members = ["--member", f"C1={self.preds / 'C1.csv'}", "--member", f"C2={self.preds / 'C2.csv'}"]
        self.assertEqual(K.main(["ensemble", "--name", "K-ENS2", "--runs-dir", str(self.runs), *members]), 0)
        self.assertEqual(K.main(["ensemble", "--name", "K-ENS3", "--runs-dir", str(self.runs), *members,
                                 "--member", f"K-RAD={krad}"]), 0)
        e3 = pd.read_csv(self.runs / "K-ENS3_val_seeds3.csv", dtype={"study_id": str})
        c1 = pd.read_csv(self.preds / "C1.csv", dtype={"study_id": str})
        c2 = pd.read_csv(self.preds / "C2.csv", dtype={"study_id": str})
        kr = pd.read_csv(krad, dtype={"study_id": str})
        key = ["seed", "study_id"]
        m = e3.merge(c1, on=key, suffixes=("", "_c1")).merge(c2, on=key, suffixes=("", "_c2")).merge(kr, on=key, suffixes=("", "_kr"))
        col = PROB_COLUMNS[0]
        exp = K.logit_mean([m[[f"{col}_c1"]].to_numpy(), m[[f"{col}_c2"]].to_numpy(), m[[f"{col}_kr"]].to_numpy()])
        np.testing.assert_allclose(m[[col]].to_numpy(), exp, rtol=1e-4)
        with self.assertRaises(SystemExit):                                                       # members are fixed
            K.main(["ensemble", "--name", "K-ENS2", "--runs-dir", str(self.runs), "--member", f"K-RAD={krad}"])
        out = self.root / "sel.json"
        comps = ["--comparator", f"C1={self.preds / 'C1.csv'}", "--comparator", f"C2={self.preds / 'C2.csv'}",
                 "--comparator", f"G1-cls={self.preds / 'G1-cls.csv'}"]
        arms = ["--arm", f"K-RAD={krad}", "--arm", f"K-ENS2={self.runs / 'K-ENS2_val_seeds3.csv'}",
                "--arm", f"K-ENS3={self.runs / 'K-ENS3_val_seeds3.csv'}"]
        self.assertEqual(K.main(["select", *self.common, "--n-boot", "40", "--out", str(out), *comps, *arms]), 0)
        res = json.loads(out.read_text())
        self.assertFalse(res["test_split_read"])
        self.assertTrue(res["decision"]["final"])
        self.assertAlmostEqual(res["ci_level"], 1 - 0.05 / 3)
        ov = res["results"]["official_validate"]
        self.assertEqual(ov["n_studies"], int(((self.f["split"] == "val") & (self.f["split_source"] == "official")).sum()))
        self.assertEqual(set(ov["arms"]), {"K-RAD", "K-ENS2", "K-ENS3"})
        for a in ov["arms"].values():
            self.assertEqual(set(a), {"point", "vs_C2", "vs_C1", "vs_G1-cls"})
        self.assertNotIn("study_id", json.dumps(res))                       # aggregates only
        # deterministic bootstrap
        out2 = self.root / "sel2.json"
        K.main(["select", *self.common, "--n-boot", "40", "--out", str(out2), *comps, *arms])
        self.assertEqual(json.loads(out2.read_text())["results"], res["results"])

    def test_k_fuse_smoke(self):
        e2 = self.root / "cache_e2"
        fx.make_feature_caches(e2, self.f, self.c["manifest_sha"])
        c2b = self.root / "cache2b_fuse"
        sha = "e" * 64
        for split in ("train", "val"):
            write_array_cache(c2b, self.f, self.c["manifest_sha"], "c2comp", split, checkpoint_sha=sha, seed=4)
        init = self.root / "minigpt4.pth"
        torch.save({"model": {"llama_proj.weight": torch.randn(4096, 768) * 0.01, "llama_proj.bias": torch.zeros(4096)}}, init)
        rc = K.main(self.train_args("K-FUSE", 1, c2b, ["--cache-root", str(e2), "--c2comp-sha256", sha, "--proj-init",
                                                       str(init), "--no-verify-weights", "--max-steps", "1"]))
        self.assertEqual(rc, 0)
        p = pd.read_csv(self.runs / "K-FUSE_seed1" / "val_probs.csv")
        self.assertEqual(len(p), int((self.f["split"] == "val").sum()))
        with self.assertRaises(SystemExit):                                         # c2comp checkpoint required
            K.main(self.train_args("K-FUSE", 2, c2b, ["--cache-root", str(e2), "--proj-init", str(init),
                                                      "--no-verify-weights"]))

    def test_guards(self):
        with self.assertRaises(SystemExit):
            K.main(["train", "--arm", "K-RAD", "--seed", "1", "--split", "test"])        # no test choice
        with self.assertRaises(SystemExit):
            K.main(["train", "--arm", "K-RAD", "--seed", "1", "--hidden", "32"])          # recipe fixed
        with self.assertRaises(SystemExit):
            K.main(["train", "--arm", "K-RAD", "--seed", "1", "--device", "cuda"])        # GPU needs --allow-gpu
        bad = write_preds(self.root / "bad.csv", self.f, "C1", split="test")
        with self.assertRaises(SystemExit):
            K.read_val_predictions(bad)
        odd = write_preds(self.root / "odd.csv", self.f, "C2", seeds=(1, 2), seed0=5)
        with self.assertRaises(SystemExit):
            K.main(["ensemble", "--name", "K-ENS2", "--runs-dir", str(self.root / "r"), "--member",
                    f"C1={self.preds / 'C1.csv'}", "--member", f"C2={odd}"])


if __name__ == "__main__":
    unittest.main()
