"""Experiment 2b step 1 (G1-C2lab): C2-lab cross-fit labels, diagnostics, queue rules.

Synthetic data only (tests/exp2_fixtures.make_cohort: random JPEGs, synthetic labels), CPU only.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from xraybench import CHEXBERT_COLUMNS, LABELS
from xraybench import cached_classifiers as cc
from xraybench import generator_prompts as gp
from xraybench import run_records as rr

import exp2_fixtures as fx

REPO = Path(__file__).resolve().parents[1]
SEED = 20261015


def load_script(name):
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X = load_script("exp2b_cnn_crossfit")


def fake_full_c2_run(root: Path, frame: pd.DataFrame, seed: int = SEED, rng_seed: int = 3) -> Path:
    """A finished 'full C2' run dir in the Exp 2 format: val predictions + P1 params_val.json."""
    d = Path(root) / f"c2_convnext_tiny_224_seed{seed}"
    d.mkdir(parents=True)
    val = frame[frame["split"] == "val"]
    rng = np.random.default_rng(rng_seed)
    P = rng.random((len(val), len(LABELS)))
    rr.write_prob_predictions(d / "val_predictions.csv", val["study_id"].astype(str).tolist(),
                              val["subject_id"].astype(str).tolist(), "val", P, "convnext_tiny_224", seed)
    vp_sha = rr.sha256_file(d / "val_predictions.csv")
    Y = val[list(fx_label_columns())].to_numpy()
    params = cc.fit_label_params(Y, P, seed)
    params.update(model_id="convnext_tiny_224", val_predictions_sha256=vp_sha)
    (d / "params_val.json").write_text(json.dumps(params, default=str))
    (d / "best.pt").write_bytes(b"weights")
    rec = {"run_id": d.name, "model_id": "convnext_tiny_224", "seed": seed, "subset": {"type": "full_locked_train"},
           "best": {"epoch": 3, "val_macro_auroc_9": 0.84}, "val_predictions": {"sha256": vp_sha},
           "checkpoint": {"sha256": rr.sha256_file(d / "best.pt")}, "finished_utc": "x"}
    (d / "run_record.json").write_text(json.dumps(rec))
    return d


def fx_label_columns():
    from xraybench import LABEL_COLUMNS

    return LABEL_COLUMNS


class TestFoldTrainingAndLabelSet(unittest.TestCase):
    """train-fold x 5 (tiny CPU runs, random init) -> assemble-labels -> generator leakage guard."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.c = fx.make_cohort(cls.root, n_train_patients=14, n_gen_patients=10, n_val_patients=4)
        cls.runs = cls.root / "runs"
        cls.fold_runs = {}
        for k in range(1, 6):
            cls.fold_runs[k] = X.run_train_fold(X.parse_args(cls.fold_argv(k)))
        cls.full = fake_full_c2_run(cls.root / "e2runs", cls.c["frame"])

    @classmethod
    def fold_argv(cls, k, run_id=None, epochs=2):
        c = cls.c
        return ["train-fold", "--fold", str(k), "--seed", str(SEED), "--device", "cpu", "--precision", "fp32",
                "--no-pretrained", "--workers", "0", "--batch-size", "4", "--image-size", "32",
                "--fixed-epochs", str(epochs), "--schedule-epochs", "3", "--max-train-steps", "2",
                "--manifest", str(c["manifest"]), "--manifest-sha256", c["manifest_sha"],
                "--image-root", str(c["image_root"]), "--generator-csv", str(c["generator_csv"]),
                "--checksums", str(c["checksums"]), "--runs-dir", str(cls.runs),
                "--run-id", run_id or f"c2lab_seed{SEED}_fold{k}"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def assemble(self, out, fold_runs=None, fixed_epochs=2):
        c = self.c
        return X.assemble_labels(SEED, fold_runs or self.fold_runs, self.full, out, manifest=c["manifest"],
                                 manifest_sha256=c["manifest_sha"], generator_csv=c["generator_csv"],
                                 checksums=c["checksums"], fixed_epochs=fixed_epochs)

    def test_fold_records_are_out_of_fold_and_fixed_epoch(self):
        gen = pd.read_csv(self.c["generator_csv"], dtype={"study_id": str, "subject_id": str})
        frame = self.c["frame"].astype({"study_id": str, "subject_id": str})
        for k, d in self.fold_runs.items():
            rec = json.loads((d / "run_record.json").read_text())
            self.assertEqual((rec["variant"], rec["fold"], rec["seed"]), ("C2-lab", k, SEED))
            self.assertEqual(rec["subset"]["type"], "locked_train_minus_fold")
            self.assertEqual(len(rec["history"]), 2)
            self.assertEqual(rec["selection"]["fixed_epochs"], 2)
            self.assertEqual(rec["schedule"]["horizon_epochs"], 3)
            self.assertFalse(rec["test_inference"])
            self.assertTrue(rec["finished_utc"])
            fold_pat = set(gen.loc[gen["cv_fold"] == k, "subject_id"])
            fl = pd.read_csv(d / "fold_labels.csv", dtype={"study_id": str})
            self.assertEqual(sorted(fl["study_id"]), sorted(gen.loc[gen["cv_fold"] == k, "study_id"]))
            n_train = len(frame[(frame["split"] == "train") & ~frame["subject_id"].isin(fold_pat)])
            self.assertEqual(rec["subset"]["n_train_studies"], n_train)
            vp = pd.read_csv(d / "val_predictions.csv", dtype={"study_id": str})
            self.assertEqual(sorted(vp["study_id"]), sorted(frame.loc[frame["split"] == "val", "study_id"]))
            self.assertTrue(set(vp["split"]) == {"val"})

    def test_assembled_label_set_passes_generator_guards(self):
        out = self.root / "labels_ok"
        self.assemble(out)
        man = cc.verify_label_manifest(out)
        self.assertEqual(man["seed"], SEED)
        self.assertEqual(man["checks"]["fold_epochs"], 2)
        for f in ("params_fold1", "params_fold5", "params_full"):
            self.assertIn(f, man["files"])
        gen = pd.read_csv(self.c["generator_csv"], dtype={"study_id": str})
        lab = gp.InjectedLabels.from_labels_dir(out, "crossfit_train", seed=SEED)
        gp.check_training_labels(lab, gen, gp.VARIANTS["G1"])
        val = gp.InjectedLabels.from_labels_dir(out, "val", seed=SEED)
        frame = self.c["frame"]
        self.assertEqual(sorted(val.table), sorted(frame.loc[frame["split"] == "val", "study_id"].astype(str)))
        with self.assertRaises(gp.LabelLeakageError):          # seed-matched labels only
            gp.InjectedLabels.from_labels_dir(out, "val", seed=SEED + 1)
        # val labels = full C2 val predictions binarised with its frozen params
        vp = pd.read_csv(self.full / "val_predictions.csv", dtype={"study_id": str}).set_index("study_id")
        params = json.loads((self.full / "params_val.json").read_text())
        v = pd.read_csv(out / "val_labels.csv", dtype={"study_id": str}).set_index("study_id")
        P = vp.loc[v.index, [f"prob_{c[5:]}" for c in cc.PRED_COLUMNS]].to_numpy()
        np.testing.assert_array_equal(cc.binarize_with_params(P, params, SEED), v[list(cc.PRED_COLUMNS)].to_numpy())
        with self.assertRaises(SystemExit):                    # never overwritten
            self.assemble(out)

    def test_assembly_refuses_bad_fold_runs(self):
        with self.assertRaises(X.LabelSetError):               # wrong epoch count
            self.assemble(self.root / "labels_bad_epochs", fixed_epochs=4)
        swapped = dict(self.fold_runs)
        swapped[1], swapped[2] = self.fold_runs[2], self.fold_runs[1]
        with self.assertRaises(X.LabelSetError):               # fold-2 model offered as fold 1
            self.assemble(self.root / "labels_swapped", fold_runs=swapped)
        self.assertFalse((self.root / "labels_swapped").exists())

    def test_assembly_detects_tampered_fold_labels(self):
        import shutil

        runs = {k: Path(shutil.copytree(d, self.root / "tamper" / d.name)) for k, d in self.fold_runs.items()}
        with open(runs[3] / "fold_labels.csv", "a") as fh:
            fh.write("\n")
        with self.assertRaises(X.LabelSetError):
            self.assemble(self.root / "labels_tampered", fold_runs=runs)

    def test_full_run_checks(self):
        frame = self.c["frame"]
        val_ids = frame.loc[frame["split"] == "val", "study_id"].astype(str).tolist()
        with self.assertRaises(X.LabelSetError):
            X.full_c2_val_labels(self.full, SEED + 1, val_ids)
        with self.assertRaises(X.LabelSetError):
            X.full_c2_val_labels(self.full, SEED, val_ids[:-1])

    def test_existing_run_dir_refused(self):
        with self.assertRaises(SystemExit):
            X.run_train_fold(X.parse_args(self.fold_argv(1)))

    def test_label_quality_two_sources(self):
        a = self.root / "lq_a"
        self.assemble(a)
        b = fx.write_label_set(self.root / "lq_b", self.c["frame"],
                               pd.read_csv(self.c["generator_csv"], dtype={"study_id": str, "subject_id": str}), SEED)
        res = X.label_quality({"C2-lab": (a, self.runs), "other": (b, None)}, self.c["manifest"], self.c["manifest_sha"])
        s = res["sources"]["C2-lab"]
        self.assertIn("oof_train_auroc", s)
        self.assertEqual(s["oof_train_binary"]["n"], len(pd.read_csv(self.c["generator_csv"])))
        self.assertNotIn("oof_train_auroc", res["sources"]["other"])
        self.assertEqual(res["agreement"]["pair"], ["C2-lab", "other"])
        self.assertTrue(0 <= res["agreement"]["val"]["cell_agreement"] <= 1)


class TestMetrics(unittest.TestCase):
    def test_binary_quality_known_values(self):
        Y = np.zeros((4, 14), dtype=int)
        B = np.zeros((4, 14), dtype=int)
        Y[0, 0] = Y[1, 0] = 1
        B[0, 0] = B[2, 0] = 1                       # label 0: TP 1, FP 1, FN 1 -> F1 0.5
        Y[3, 1] = B[3, 1] = 1                       # label 1: TP 1 -> F1 1
        q = X.binary_quality(Y, B)
        self.assertAlmostEqual(q["per_label"][LABELS[0]]["f1"], 0.5)
        self.assertAlmostEqual(q["per_label"][LABELS[1]]["f1"], 1.0)
        self.assertAlmostEqual(q["micro_f1_14"], 2 * 2 / (2 * 2 + 1 + 1))
        self.assertAlmostEqual(q["exact_match_rate"], 0.5)
        self.assertTrue(np.isnan(q["per_label"][LABELS[2]]["f1"]))

    def test_kappa(self):
        a = np.array([1, 0, 1, 0])
        self.assertAlmostEqual(X.cohen_kappa(a, a), 1.0)
        self.assertAlmostEqual(X.cohen_kappa(a, 1 - a), -1.0)

    def test_copy_diagnostics(self):
        with tempfile.TemporaryDirectory() as t:
            c = fx.make_cohort(Path(t))
            gen = pd.read_csv(c["generator_csv"], dtype={"study_id": str, "subject_id": str})
            ldir = fx.write_label_set(Path(t) / "labels", c["frame"], gen, SEED)
            ids = pd.read_csv(c["val_subset_csv"], dtype={"study_id": str})["study_id"].tolist()
            inj = pd.read_csv(ldir / "val_labels.csv", dtype={"study_id": str}).set_index("study_id")
            I = inj.loc[ids, list(cc.PRED_COLUMNS)].to_numpy()
            codes = np.where(I == 1, 1, 2)          # copy every injected label exactly (negatives as 'negative')
            g = pd.DataFrame(codes, columns=list(CHEXBERT_COLUMNS))
            g.insert(0, "study_id", ids)
            g.insert(1, "model_id", "G1")
            g.to_csv(Path(t) / "gen.csv", index=False)
            res = X.copy_diagnostics(Path(t) / "gen.csv", ldir, c["val_subset_csv"], c["checksums"])
            self.assertEqual(res["n"], len(ids))
            self.assertAlmostEqual(res["pooled"]["copy_recall"], 1.0)
            self.assertAlmostEqual(res["pooled"]["copy_precision"], 1.0)
            self.assertAlmostEqual(res["pooled"]["exact_set_match_rate"], 1.0)
            g.iloc[:, 2:] = 2                        # generated report: nothing positive
            g.to_csv(Path(t) / "gen0.csv", index=False)
            res0 = X.copy_diagnostics(Path(t) / "gen0.csv", ldir, c["val_subset_csv"], c["checksums"])
            self.assertAlmostEqual(res0["pooled"]["copy_recall"], 0.0)
            self.assertAlmostEqual(res0["pooled"]["mean_positives_generated"], 0.0)


class TestQueue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Q = load_script("exp2b_step1")

    def test_decision_rule(self):
        d = self.Q.decide
        self.assertEqual(d(0.02, 0.001, 0.04, 0.0)["verdict"], "GO")
        self.assertEqual(d(0.0199, 0.001, 0.04, 0.01)["verdict"], "NO-GO")     # below +0.02
        self.assertEqual(d(0.03, 0.0, 0.06, 0.01)["verdict"], "NO-GO")        # CI touches 0
        self.assertEqual(d(0.03, -0.01, 0.06, 0.01)["verdict"], "NO-GO")
        self.assertEqual(d(0.05, 0.02, 0.08, -0.0001)["verdict"], "NO-GO")    # RadGraph worse

    def test_jobs_are_val_only_and_use_private_outputs(self):
        jobs = [j for _, fn in self.Q.STAGES[:5] for j in fn(None)]
        for j in jobs:
            cmd = " ".join(j.argv)
            self.assertNotIn("--test-run", cmd)
            self.assertNotIn("--split test", cmd)
            for o in j.outputs:
                self.assertIn("experiments/experiment2b", str(o))
        gen = [j for j in jobs if j.id.startswith("gen_")]
        self.assertEqual(len(gen), 2)
        for j in gen:
            self.assertIn("12288", j.argv)
            self.assertIn("--labels-dir", j.argv)
        tr = [j for j in jobs if j.id.startswith("train_")][0]
        self.assertEqual(tr.argv[tr.argv.index("--micro-batch") + 1], "8")
        self.assertEqual(tr.env_vars()["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
        cx = [j for j in jobs if j.id.startswith("chexbert_")][0]
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", cx.env_vars())          # torch 1.12 env (P12)

    def _runner(self, logs, mem):
        Q = self.Q
        return Q.Step1Runner("t", Q.P2.Ctx(runs={}, reductions=()), False, logs=logs, gpu_mem=mem,
                             phase4_busy=lambda: False, idle_wait_s=0, monitor_interval=0.05,
                             smi_line=lambda: "2026/11/10, 1200 MiB")

    def test_idle_threshold(self):
        with tempfile.TemporaryDirectory() as t:
            r = self._runner(Path(t), lambda: 2000)
            r.wait_gpu_idle()                                   # 2,000 MiB of other usage is fine
            r2 = self._runner(Path(t), lambda: 3000)
            with self.assertRaises(self.Q.P2.Stop):
                r2.wait_gpu_idle()
            self.assertIn("gpu_busy_3000MiB", (Path(t) / "t_queue.status").read_text())

    def test_unfinished_run_dir_moved_and_smi_logged(self):
        Q = self.Q
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            d = t / "run"
            d.mkdir()
            (d / "run_record.json").write_text(json.dumps({"run_id": "x"}))          # no finished_utc
            rec = d / "run_record.json"
            code = f"import json,pathlib; p=pathlib.Path({str(rec)!r}); p.parent.mkdir(exist_ok=True); " \
                   f"p.write_text(json.dumps({{'finished_utc': 'now'}})); import time; time.sleep(0.3)"
            job = Q.Job("j1", "gpu", "base", ["-c", code], [rec], "test", require_finished=True)
            job.clean_dir = d
            r = self._runner(t, lambda: 100)
            r.run_job(job)
            moved = [p for p in t.iterdir() if p.name.startswith("run.incomplete-")]
            self.assertEqual(len(moved), 1)
            self.assertTrue(job.done())
            self.assertIn("1200 MiB", (t / "gpu_monitor_step1_j1.log").read_text())
            self.assertIn("MOVED", (t / "t_queue.status").read_text())


if __name__ == "__main__":
    unittest.main()
