"""generate_reports.py on the test split (Phase 7): the model is loaded and verified before the access
is logged, exactly one access row per invocation with the real model id and seed. Tiny random LLaMA,
synthetic cohort, CPU fp32 (xrb-llm env)."""
import contextlib
import csv
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import exp2_fixtures as fx

REPO = Path(__file__).resolve().parents[1]

try:
    import peft  # noqa: F401
    import torch  # noqa: F401
    import transformers

    LLM_STACK = transformers.__version__.startswith("4.")
except Exception:  # noqa: BLE001
    LLM_STACK = False
REASON = "needs transformers 4.x + peft (xrb-llm env) and the local Vicuna_Radiology tokenizer"
ENABLED = LLM_STACK and fx.have_tokenizer()


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(ENABLED, REASON)
class TestPhase7Generation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from xraybench.cached_classifiers import PRED_COLUMNS, label_frame

        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.llm_path = fx.make_tiny_llm(cls.root)
        cls.c = fx.make_cohort(cls.root / "cohort")
        cls.cache_root = cls.root / "cache"
        fx.make_feature_caches(cls.cache_root, cls.c["frame"], cls.c["manifest_sha"], splits=("train", "val", "test"))
        gen = pd.read_csv(cls.c["generator_csv"], dtype={"study_id": str, "subject_id": str})
        cls.labels_dir = fx.write_label_set(cls.root / "labels", cls.c["frame"], gen, seed=20261015)
        # Phase 7 layout: the test labels live in their own directory with their own manifest
        cls.test_labels = cls.root / "labels_test"
        cls.test_labels.mkdir()
        ids = cls.c["frame"].loc[cls.c["frame"]["split"] == "test", "study_id"].astype(str).tolist()
        rng = np.random.default_rng(2)
        label_frame(ids, (rng.random((len(ids), len(PRED_COLUMNS))) < 0.3).astype(int)).to_csv(
            cls.test_labels / "test_labels.csv", index=False)
        (cls.test_labels / "label_manifest.json").write_text(json.dumps(
            {"seed": 20261015, "files": {"test": {"path": "test_labels.csv",
                                                  "sha256": fx.sha256(cls.test_labels / "test_labels.csv")}}}))
        cls.n_test = len(ids)
        cls.gen_mod = _load_script("generate_reports")
        train_mod = _load_script("train_generator")
        runs = cls.root / "runs"
        with contextlib.redirect_stdout(io.StringIO()):
            assert train_mod.main(["--variant", "G1", "--seed", "20261015", *cls.common(), "--generator-csv",
                                   str(cls.c["generator_csv"]), "--proj-init", "random", "--micro-batch", "2",
                                   "--effective-batch", "4", "--smoke", "--checkpoint-fracs", "0.5", "1.0",
                                   "--runs-dir", str(runs), "--run-id", "G1_p7", "--precision", "fp32",
                                   "--log-every", "1", "--labels-dir", str(cls.labels_dir)]) == 0
        cls.run_dir = runs / "G1_p7"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def common(cls):
        c = cls.c
        return ["--manifest", str(c["manifest"]), "--manifest-sha256", c["manifest_sha"],
                "--cache-root", str(cls.cache_root), "--llm-path", str(cls.llm_path), "--no-4bit",
                "--device", "cpu", "--checksums", str(c["checksums"])]

    def args(self, log, extra=(), ckpt="ckpt100"):
        return ["--source", "trained", "--run-dir", str(self.run_dir), "--checkpoint", ckpt, *self.common(),
                "--out-dir", str(self.root / "gen"), "--max-new-tokens", "6", "--smoke", "--nonquant-dtype", "fp32",
                "--batch-size", "3", "--labels-dir", str(self.test_labels), "--split", "test", "--full-split",
                "--test-access-log", str(log), *extra]

    def test_guard_after_load_and_one_row(self):
        from xraybench.evaluate import TestAccessError

        log = self.root / "log.csv"
        with self.assertRaises(TestAccessError):                          # no --test-run: nothing logged
            self.gen_mod.main(self.args(log, ["--name", "a"]))
        with self.assertRaises(TestAccessError):                          # no reason
            self.gen_mod.main(self.args(log, ["--name", "a", "--test-run"]))
        with self.assertRaises(SystemExit):                               # unknown checkpoint: refused at load
            self.gen_mod.main(self.args(log, ["--name", "a", "--test-run", "--reason", "x"], ckpt="ckpt7"))
        self.assertFalse(log.exists())
        with contextlib.redirect_stdout(io.StringIO()):
            rc = self.gen_mod.main(self.args(log, ["--name", "t", "--test-run", "--reason",
                                                   "Exp2 Phase 7 planned access 29/53: generation G1 seed 20261015"]))
        self.assertEqual(rc, 0)
        with open(log, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["analysis"], rows[0]["model_id"], rows[0]["seeds"], rows[0]["experiment"]),
                         ("generation", "G1", "20261015", "experiment2"))
        rec = json.loads((self.root / "gen" / "t.json").read_text())
        self.assertEqual(rec["test_access_id"], rows[0]["access_id"])
        self.assertEqual(rec["population"]["n_studies"], self.n_test)
        out = pd.read_csv(self.root / "gen" / "t.csv")
        self.assertEqual(set(out["split"]), {"test"})
        self.assertEqual(len(out), self.n_test)


if __name__ == "__main__":
    unittest.main()
