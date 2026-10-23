"""C3/C4/C4-lab/C5 on cached features, cross-fitting and the G-LAB label files (CPU, synthetic)."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from xraybench import LABELS
from xraybench import cached_classifiers as cc

import exp2_fixtures as fx

REPO = Path(__file__).resolve().parents[1]

try:  # the vendored Q-Former needs the transformers 4.x BERT helpers (xrb-llm env)
    from xraybench.visual_backbone import QFormerEncoder, qformer_bert_config  # noqa: F401
    import xraybench.third_party.xraygpt.qformer  # noqa: F401

    HAVE_QFORMER = True
except Exception:  # noqa: BLE001
    HAVE_QFORMER = False


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestCrossFit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        subjects = [f"p{i:03d}" for i in range(40)]
        rows = []
        for s in subjects:
            for j in range(int(rng.integers(1, 4))):
                rows.append({"study_id": f"{s}_s{j}", "subject_id": s})
        self.train = pd.DataFrame(rows)
        gen_subjects = subjects[:30]
        gen = self.train[self.train["subject_id"].isin(gen_subjects)].copy()
        gen["cv_fold"] = gen["subject_id"].map({s: 1 + i % 5 for i, s in enumerate(gen_subjects)})
        self.gen = gen

    def test_partitions_are_patient_disjoint(self):
        parts = cc.crossfit_partitions(self.train, self.gen)
        self.assertEqual(sorted(parts), [1, 2, 3, 4, 5])
        all_pred = []
        for k, p in parts.items():
            fold_patients = set(self.gen.loc[self.gen["cv_fold"] == k, "subject_id"])
            train_patients = set(self.train.loc[self.train["study_id"].isin(p["train_study_ids"]), "subject_id"])
            self.assertFalse(train_patients & fold_patients)
            self.assertFalse(set(p["train_study_ids"]) & set(p["predict_study_ids"]))
            # everything else of locked train (incl. non-generator patients) is in the training set
            self.assertEqual(len(p["train_study_ids"]) + int((self.train["subject_id"].isin(fold_patients)).sum()),
                             len(self.train))
            all_pred += p["predict_study_ids"]
        self.assertEqual(sorted(all_pred), sorted(self.gen["study_id"]))
        self.assertEqual(len(all_pred), len(set(all_pred)))

    def test_bad_folds_rejected(self):
        bad = self.gen.copy()
        bad.loc[bad.index[0], "cv_fold"] = 1 + bad.loc[bad.index[0], "cv_fold"] % 5   # split a patient
        if bad.groupby("subject_id")["cv_fold"].nunique().max() > 1:
            with self.assertRaises(cc.CrossFitError):
                cc.crossfit_partitions(self.train, bad)
        outside = self.gen.copy()
        outside.loc[outside.index[0], "study_id"] = "not_in_train"
        with self.assertRaises(cc.CrossFitError):
            cc.crossfit_partitions(self.train, outside)

    def test_oof_assembly(self):
        parts = cc.crossfit_partitions(self.train, self.gen)
        fold_labels = {k: cc.label_frame(p["predict_study_ids"], np.zeros((len(p["predict_study_ids"]), 14), int))
                       for k, p in parts.items()}
        oof = cc.assemble_crossfit_labels(fold_labels, self.gen)
        self.assertEqual(len(oof), len(self.gen))
        self.assertTrue((oof["source_fold_model"] == oof["cv_fold"]).all())
        swapped = dict(fold_labels)
        swapped[1], swapped[2] = fold_labels[2], fold_labels[1]
        with self.assertRaises(cc.CrossFitError):
            cc.assemble_crossfit_labels(swapped, self.gen)
        missing = {k: v for k, v in fold_labels.items() if k != 3}
        with self.assertRaises(cc.CrossFitError):
            cc.assemble_crossfit_labels(missing, self.gen)


class TestModels(unittest.TestCase):
    def test_trainable_matrix(self):
        self.assertEqual(cc.TRAINABLE_MATRIX["C3"], {"head"})
        self.assertEqual(cc.TRAINABLE_MATRIX["C4"], {"proj", "head"})
        self.assertEqual(cc.TRAINABLE_MATRIX["C4-lab"], {"proj", "head"})
        self.assertEqual(cc.TRAINABLE_MATRIX["C5"], {"qformer", "proj", "head"})
        self.assertEqual((cc.VARIANTS["C3"].max_epochs, cc.VARIANTS["C5"].max_epochs), (20, 10))
        for name in ("C3", "C4", "C4-lab"):
            m = cc.build_model(name)
            self.assertEqual(cc.trainable_groups(m), cc.TRAINABLE_MATRIX[name])
            x = torch.randn(3, 32, 768)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), torch.ones(3, 14))
            loss.backward()
            for g, ps in m.groups().items():
                has = any(p.grad is not None and p.grad.abs().sum() > 0 for p in ps)
                self.assertEqual(has, g in cc.TRAINABLE_MATRIX[name], (name, g))

    def test_pooled_fast_path_is_exact(self):
        torch.manual_seed(0)
        m = cc.build_model("C4").eval()
        x = torch.randn(5, 32, 768, dtype=torch.float64)
        m = m.double()
        full = m(x)
        fast = m.forward_pooled(x.mean(dim=1))
        self.assertTrue(torch.allclose(full, fast, atol=1e-10))

    def test_proj_init_and_frozen_eval_mode(self):
        init = {"weight": torch.randn(4096, 768), "bias": torch.randn(4096)}
        m = cc.build_model("C3", proj_init=init)
        self.assertTrue(torch.equal(m.llama_proj.weight, init["weight"]))
        m.train()
        self.assertFalse(m.llama_proj.training)       # frozen module stays in eval mode
        self.assertTrue(m.classifier.training)

    @unittest.skipUnless(HAVE_QFORMER, "vendored Q-Former needs transformers 4.x (xrb-llm env)")
    def test_c5_qformer_trainable(self):
        cfg = qformer_bert_config(num_query_token=32, vision_width=48, num_hidden_layers=2, hidden_size=768,
                                  num_attention_heads=12, intermediate_size=256)
        q = QFormerEncoder(bert_config=cfg)
        m = cc.build_model("C5", qformer=q)
        self.assertEqual(cc.trainable_groups(m), cc.TRAINABLE_MATRIX["C5"])
        out = m(torch.randn(2, 257, 48))
        self.assertEqual(tuple(out.shape), (2, 14))
        out.sum().backward()
        self.assertTrue(any(p.grad is not None for p in q.parameters()))
        self.assertIsNotNone(q.query_tokens.grad)
        with self.assertRaises(RuntimeError):
            m.forward_pooled(torch.randn(2, 768))

    def test_training_and_selection(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((400, 768)).astype(np.float32)
        Y = (X[:, :14] > 0).astype(np.float32)
        m = cc.build_model("C4")
        cfg = cc.TrainConfig(seed=1, max_epochs=3, batch_size=16, patience=3, lr=1e-3)
        res = cc.train_classifier(m, cc.FeatureSource(X[:300], pooled=True), Y[:300],
                                  cc.FeatureSource(X[300:], pooled=True), Y[300:], cfg, log=lambda s: None)
        self.assertEqual(len(res["history"]), 3)
        best = max(range(3), key=lambda e: res["history"][e]["val_macro_auroc_9"])
        self.assertEqual(res["best_epoch"], best)
        self.assertGreater(res["best_val_macro_auroc_9"], 0.6)
        P = cc.predict_probs(m, cc.FeatureSource(X[300:], pooled=True), cfg)
        np.testing.assert_allclose(P, res["val_probs"], atol=1e-6)   # best state restored

    def test_feature_source_row_order(self):
        data = np.arange(10 * 2 * 3, dtype=np.float16).reshape(10, 2, 3)
        src = cc.FeatureSource(data, rows=np.array([7, 2, 5]), pooled=False)
        got = src.batch(np.array([2, 0, 1])).numpy()
        np.testing.assert_array_equal(got, data[[5, 7, 2]].astype(np.float32))
        means = cc.pooled_qformer_means(data, np.array([7, 2, 5]), chunk=2)
        np.testing.assert_allclose(means, data[[7, 2, 5]].astype(np.float32).mean(axis=1))


class TestBinarize(unittest.TestCase):
    def test_thresholds_after_temperature(self):
        rng = np.random.default_rng(0)
        Y = (rng.random((300, 14)) < 0.3).astype(int)
        P = np.clip(0.25 * Y + 0.75 * rng.random((300, 14)), 1e-4, 1 - 1e-4)
        params = cc.fit_label_params(Y, P, 7)
        entry = params["seeds"]["7"]
        self.assertEqual(entry["calibration"]["method"], "temperature")
        B = cc.binarize_with_params(P, params, 7)
        from xraybench.metrics import CalibrationMap

        Pc = CalibrationMap.from_dict(entry["calibration"]).apply(P)
        for j, n in enumerate(LABELS):
            t = entry["thresholds_calibrated"]["f1"][n]["threshold"]
            np.testing.assert_array_equal(B[:, j], (Pc[:, j] >= t).astype(int))
        # monotone map: the same binary decisions as F1-max on the raw scores
        for j, n in enumerate(LABELS):
            t_raw = entry["thresholds_uncalibrated"]["f1"][n]["threshold"]
            np.testing.assert_array_equal(B[:, j], (P[:, j] >= t_raw).astype(int))
        Y0 = Y.copy()
        Y0[:, 3] = 0                                   # no val positives -> never positive
        params0 = cc.fit_label_params(Y0, P, 7)
        self.assertEqual(cc.binarize_with_params(P, params0, 7)[:, 3].sum(), 0)


class TestGLabPipeline(unittest.TestCase):
    """End to end: scripts/train_cached_classifier.py crossfit on a synthetic cohort + fake caches."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.c = fx.make_cohort(cls.root, n_train_patients=14, n_gen_patients=10)
        cls.cache_root = cls.root / "cache"
        fx.make_feature_caches(cls.cache_root, cls.c["frame"], cls.c["manifest_sha"])
        cls.mod = load_script("train_cached_classifier")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def common(self, runs):
        c = self.c
        return ["--seed", "20261015", "--manifest", str(c["manifest"]), "--manifest-sha256", c["manifest_sha"],
                "--generator-csv", str(c["generator_csv"]), "--checksums", str(c["checksums"]),
                "--cache-root", str(self.cache_root), "--device", "cpu", "--epochs", "2", "--batch-size", "8",
                "--proj-init", str(REPO / "prerained_minigpt4_7b_weights.pth"), "--runs-dir", str(runs)]

    @unittest.skipUnless((REPO / "prerained_minigpt4_7b_weights.pth").exists(), "MiniGPT-4 projection not present")
    def test_crossfit_and_label_manifest(self):
        runs = self.root / "runs_cf"
        labels_dir = runs / "labels"
        self.mod.main(["crossfit", *self.common(runs), "--labels-dir", str(labels_dir)])
        man = cc.verify_label_manifest(labels_dir)
        self.assertEqual(man["seed"], 20261015)
        self.assertIn("params_fold3", man["files"])
        oof = pd.read_csv(labels_dir / "crossfit_train_labels.csv", dtype={"study_id": str})
        gen = pd.read_csv(self.c["generator_csv"], dtype={"study_id": str})
        self.assertEqual(sorted(oof["study_id"]), sorted(gen["study_id"]))
        self.assertTrue((oof["source_fold_model"] == oof["cv_fold"]).all())
        val = pd.read_csv(labels_dir / "val_labels.csv", dtype={"study_id": str})
        frame = self.c["frame"]
        self.assertEqual(sorted(val["study_id"]), sorted(frame.loc[frame["split"] == "val", "study_id"]))
        self.assertNotIn("source_fold_model", val.columns)
        # fold-k run records: trained on locked train minus fold-k patients only
        recs = [json.loads(p.read_text()) for p in runs.glob("C4-lab-fold*/run_record.json")]
        self.assertEqual(len(recs), 5)
        for r in recs:
            self.assertEqual(r["subset"]["type"], "locked_train_minus_fold")
            self.assertTrue(r["test_inference"] is False)
            self.assertEqual(r["model"]["trainable_groups"], ["head", "proj"])
        from xraybench import generator_prompts as gp

        lab = gp.InjectedLabels.from_labels_dir(labels_dir, "crossfit_train", seed=20261015)
        gp.check_training_labels(lab, gen, gp.VARIANTS["G1"])
        # tampering is detected (gate G-LAB)
        with open(labels_dir / "crossfit_train_labels.csv", "a") as fh:
            fh.write("\n")
        with self.assertRaises(cc.CrossFitError):
            cc.verify_label_manifest(labels_dir)

    @unittest.skipUnless((REPO / "prerained_minigpt4_7b_weights.pth").exists(), "MiniGPT-4 projection not present")
    def test_c3_run_record_and_predictions(self):
        runs = self.root / "runs_c3"
        d = self.mod.run_train(self.mod.parse_args(["train", "--variant", "C3", *self.common(runs)]), variant="C3")
        rec = json.loads((d / "run_record.json").read_text())
        self.assertEqual(rec["model"]["trainable_groups"], ["head"])
        self.assertEqual(rec["subset"]["type"], "study_list")
        self.assertEqual(len(rec["history"]), 2)
        pred = pd.read_csv(d / "val_predictions.csv")
        self.assertEqual(list(pred.columns[:5]), ["study_id", "subject_id", "split", "model_id", "seed"])
        self.assertEqual(set(pred["split"]), {"val"})
        self.assertTrue(((pred.filter(like="prob_") >= 0) & (pred.filter(like="prob_") <= 1)).all().all())

    def test_test_labels_need_guard(self):
        # The full guard path (load and verify first, then one logged access, frozen label set untouched)
        # is covered in tests/test_exp2_phase7.py; here: a broken run is refused and nothing is logged.
        log = self.root / "guard_log.csv"
        args = self.mod.parse_args(["predict-labels", "--run", str(self.root), "--labels-dir", str(self.root / "x"),
                                    "--out-dir", str(self.root / "y"), "--test-access-log", str(log)])
        (self.root / "run_record.json").write_text(json.dumps({"variant": "C4-lab", "fold": None, "seed": 1,
                                                               "checkpoint": {"sha256": ""}}))
        with self.assertRaises((FileNotFoundError, SystemExit)):
            self.mod.run_predict_labels(args)
        self.assertFalse(log.exists())
        self.assertFalse((self.root / "y").exists())


if __name__ == "__main__":
    unittest.main()
