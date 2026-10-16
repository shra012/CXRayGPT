"""Synthetic tests for xraybench.stats and the xraybench.evaluate guard/CLI (CPU, no MIMIC data)."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import xraybench  # noqa: E402
from xraybench import evaluate as E  # noqa: E402
from xraybench import metrics as M  # noqa: E402
from xraybench import stats as S  # noqa: E402


def _clustered_data(n_pat=60, seed=0, L=1):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 8, n_pat)
    subj = np.repeat(1000 + np.arange(n_pat) * 7, sizes)
    n = len(subj)
    Y = (rng.random((n, L)) < 0.4).astype(int)
    Y[0, :], Y[1, :] = 1, 0
    Sa = Y * 0.8 + rng.normal(size=(n, L))
    Sb = Y * 1.2 + rng.normal(size=(n, L))
    return subj, Y, Sa, Sb


def _auroc_fn(y, s):
    def fn(W=None):
        return {"auroc": M.auroc(y, s, W)}
    return fn


class TestPatientBootstrap(unittest.TestCase):
    def test_reproducible_and_seed_dependent(self):
        subj, Y, Sa, _ = _clustered_data()
        b1 = S.PatientBootstrap(subj, n_boot=300, seed=20261015)
        b2 = S.PatientBootstrap(subj, n_boot=300, seed=20261015)
        b3 = S.PatientBootstrap(subj, n_boot=300, seed=1)
        np.testing.assert_array_equal(b1.draws, b2.draws)
        self.assertFalse(np.array_equal(b1.draws, b3.draws))
        r1 = S.bootstrap(_auroc_fn(Y[:, 0], Sa[:, 0]), b1)["auroc"]
        r2 = S.bootstrap(_auroc_fn(Y[:, 0], Sa[:, 0]), b2, chunk_size=7)["auroc"]   # chunking-invariant
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1["point"], roc_auc_score(Y[:, 0], Sa[:, 0]))
        self.assertLess(r1["ci_low"], r1["point"])
        self.assertGreater(r1["ci_high"], r1["point"])

    def test_draw_definition(self):
        subj, *_ = _clustered_data()
        b = S.PatientBootstrap(subj, n_boot=50, seed=20261015)
        ref = np.random.default_rng(20261015).integers(0, len(np.unique(subj)), size=(50, len(np.unique(subj))))
        np.testing.assert_array_equal(b.draws, ref)

    def test_resamples_patients_not_studies(self):
        subj, *_ = _clustered_data()
        b = S.PatientBootstrap(subj, n_boot=200, seed=3)
        counts = b.patient_counts(np.arange(200))
        W = b.weights(np.arange(200))
        np.testing.assert_array_equal(counts.sum(axis=1), np.full(200, b.n_patients))
        # every study of a patient carries that patient's draw count
        np.testing.assert_array_equal(W, counts[:, b.study_patient])
        for p in range(b.n_patients):
            cols = np.flatnonzero(b.study_patient == p)
            self.assertTrue((W[:, cols] == W[:, cols[:1]]).all())
        # direct per-row recount
        for r in range(5):
            np.testing.assert_array_equal(counts[r], np.bincount(b.draws[r], minlength=b.n_patients))

    def test_study_order_invariance(self):
        subj, Y, Sa, _ = _clustered_data()
        perm = np.random.default_rng(9).permutation(len(subj))
        r1 = S.bootstrap(_auroc_fn(Y[:, 0], Sa[:, 0]), S.PatientBootstrap(subj, 200))["auroc"]
        r2 = S.bootstrap(_auroc_fn(Y[perm, 0], Sa[perm, 0]), S.PatientBootstrap(subj[perm], 200))["auroc"]
        for k in ("point", "ci_low", "ci_high"):
            self.assertAlmostEqual(r1[k], r2[k], places=12)

    def test_drop_counting_and_flag(self):
        # positives only in one patient out of 10 -> replicate dropped when that patient is not drawn
        subj = np.repeat(np.arange(10), 3)
        y = np.zeros(30, int)
        y[:3] = 1
        s = np.random.default_rng(0).random(30)
        b = S.PatientBootstrap(subj, n_boot=500, seed=5)
        res = S.bootstrap(_auroc_fn(y, s), b)["auroc"]
        expected = int((~(b.draws == 0).any(axis=1)).sum())
        self.assertEqual(res["n_dropped"], expected)
        self.assertGreater(expected, 0)
        self.assertTrue(res["drop_flag"])
        self.assertAlmostEqual(res["drop_fraction"], expected / 500)


class TestPaired(unittest.TestCase):
    def test_p_value_formula(self):
        self.assertAlmostEqual(S.paired_p_value(np.array([1.0] * 99)), 1 / 100)
        d = np.array([-1.0] * 10 + [1.0] * 89 + [0.0])           # #<=0 = 11, #>=0 = 90
        self.assertAlmostEqual(S.paired_p_value(d), (2 * 11 + 1) / 101)
        self.assertEqual(S.paired_p_value(np.zeros(10)), 1.0)
        self.assertAlmostEqual(S.paired_p_value(np.array([1.0, np.nan, 2.0])), 1 / 3)

    def test_symmetric_and_identical(self):
        subj, Y, Sa, Sb = _clustered_data(n_pat=80)
        b = S.PatientBootstrap(subj, n_boot=400)
        fa, fb = _auroc_fn(Y[:, 0], Sa[:, 0]), _auroc_fn(Y[:, 0], Sb[:, 0])
        ab = S.paired_bootstrap(fa, fb, b)["auroc"]
        ba = S.paired_bootstrap(fb, fa, b)["auroc"]
        self.assertAlmostEqual(ab["delta"]["point"], -ba["delta"]["point"], places=12)
        self.assertAlmostEqual(ab["delta"]["ci_low"], -ba["delta"]["ci_high"], places=12)
        self.assertAlmostEqual(ab["delta"]["ci_high"], -ba["delta"]["ci_low"], places=12)
        self.assertEqual(ab["delta"]["p_value"], ba["delta"]["p_value"])
        self.assertEqual(ab["a"], ba["b"])
        same = S.paired_bootstrap(fa, fa, b)["auroc"]["delta"]
        self.assertEqual((same["point"], same["ci_low"], same["ci_high"], same["p_value"]), (0.0, 0.0, 0.0, 1.0))

    def test_paired_uses_same_draws_as_single(self):
        subj, Y, Sa, Sb = _clustered_data()
        b = S.PatientBootstrap(subj, n_boot=200)
        single = S.bootstrap(_auroc_fn(Y[:, 0], Sa[:, 0]), b)["auroc"]
        paired = S.paired_bootstrap(_auroc_fn(Y[:, 0], Sa[:, 0]), _auroc_fn(Y[:, 0], Sb[:, 0]), b)["auroc"]["a"]
        self.assertEqual(single, paired)


class TestHolmSeedsDeff(unittest.TestCase):
    def test_holm(self):
        adj, rej = S.holm([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02])
        np.testing.assert_array_equal(rej, [True, False, False, True])
        d = S.holm({"a": 0.2, "b": 0.01, "c": float("nan")})
        self.assertAlmostEqual(d["b"]["p_holm"], 0.02)
        self.assertAlmostEqual(d["a"]["p_holm"], 0.2)
        self.assertTrue(np.isnan(d["c"]["p_holm"]) and not d["c"]["reject"])
        adj, _ = S.holm([0.9, 0.8])
        np.testing.assert_allclose(adj, [1.0, 1.0])      # 2 x 0.8 capped at 1; monotone
        adj, _ = S.holm([0.04, 0.3])
        np.testing.assert_allclose(adj, [0.08, 0.3])

    def test_seed_average_and_spread(self):
        subj, Y, Sa, Sb = _clustered_data()
        fns = [_auroc_fn(Y[:, 0], Sa[:, 0]), _auroc_fn(Y[:, 0], Sb[:, 0])]
        avg = S.seed_average_fn(fns)
        W = S.PatientBootstrap(subj, 20).weights(np.arange(20))
        np.testing.assert_allclose(avg(W)["auroc"], (fns[0](W)["auroc"] + fns[1](W)["auroc"]) / 2)
        sp = S.seed_spread({1: {"m": 0.8}, 2: {"m": 0.9}, 3: {"m": 1.0}})["m"]
        self.assertAlmostEqual(sp["mean"], 0.9)
        self.assertAlmostEqual(sp["sd"], 0.1)
        self.assertAlmostEqual(sp["range"], 0.2)

    def test_design_effect_is_variance_ratio(self):
        subj, Y, _, _ = _clustered_data(n_pat=200, L=1)
        de = S.design_effect(Y, subj, ["x"])
        _, pidx = np.unique(subj, return_inverse=True)
        y = Y[:, 0].astype(float)
        p = y.mean()
        s = np.bincount(pidx, weights=y)
        m = np.bincount(pidx)
        ratio = ((s - m * p) ** 2).sum() / (len(y) * p * (1 - p))
        icc = de["labels"]["x"]["icc"]
        pairs = (m * (m - 1)).sum()
        self.assertAlmostEqual(icc, ((s * (s - 1)).sum() / pairs - p ** 2) / (p * (1 - p)), places=12)
        self.assertAlmostEqual(de["labels"]["x"]["deff"], 1 + (de["m_star"] - 1) * max(icc, 0), places=12)
        # deff approximates the cluster-robust / binomial variance ratio of the prevalence
        self.assertAlmostEqual(1 + (de["m_star"] - 1) * icc, ratio, delta=0.1)
        self.assertAlmostEqual(de["labels"]["x"]["effective_n"], len(y) / de["labels"]["x"]["deff"])

    def test_mdd(self):
        subj, Y, Sa, Sb = _clustered_data(n_pat=150, L=14, seed=2)
        res = S.mdd_paired_macro_auroc(Y, Sa, Sb, subj, n_boot=300, target_Y=Y, target_subject=subj)
        v = res["val"]
        self.assertAlmostEqual(v["mdd"], res["z_sum"] * v["sd_delta"])
        self.assertAlmostEqual(res["z_sum"], 1.959964 + 0.841621, places=5)
        self.assertGreater(v["sd_delta"], 0)
        self.assertTrue(-1 <= v["r_macro"] <= 1)
        # projecting onto the same structure leaves the SD unchanged
        for variant in ("iid", "deff"):
            self.assertAlmostEqual(res["target"]["projection"][variant]["sd_delta_macro"], v["sd_delta"], places=10)
        same = S.mdd_paired_macro_auroc(Y, Sa, Sa, subj, n_boot=100)
        self.assertEqual(same["val"]["sd_delta"], 0.0)
        multi = S.mdd_paired_macro_auroc(Y, [Sa, Sa + 0.1], [Sb, Sb], subj, n_boot=100)
        self.assertEqual(multi["n_seeds"], [2, 2])


# ------------------------------------------------------------------ guard / CLI
def _synthetic_manifest(tmp: Path, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    sid = 50000000
    for split, n_pat in (("train", 5), ("val", 70), ("test", 40)):
        for p in range(n_pat):
            subj = {"train": 10000000, "val": 11000000, "test": 12000000}[split] + p
            for _ in range(int(rng.integers(1, 5))):
                sid += 1
                raw = rng.choice([np.nan, 0.0, 1.0, -1.0], size=14, p=[0.5, 0.15, 0.25, 0.1])
                row = {"subject_id": subj, "study_id": sid, "split": split, "split_source": "official",
                       "view_position": rng.choice(["PA", "AP"]), "study_has_lateral": bool(rng.integers(0, 2)),
                       "report_target_source": "both"}
                for k, r in zip(xraybench.LABEL_KEYS, raw):
                    row[f"raw_label_{k}"] = r
                    row[f"label_{k}"] = int(r == 1.0)
                rows.append(row)
    df = pd.DataFrame(rows)
    path = tmp / "manifest.csv"
    df.to_csv(path, index=False)
    return df, path


def _predictions(df, split, model, seeds, tmp, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    pop = df[df.split == split]
    frames = []
    for s in seeds:
        Y = pop[list(xraybench.LABEL_COLUMNS)].to_numpy()
        z = (Y * (1.0 + shift)) + rng.normal(size=Y.shape)
        f = pd.DataFrame(1 / (1 + np.exp(-z)), columns=list(xraybench.PROB_COLUMNS))
        f.insert(0, "seed", s)
        f.insert(0, "model_id", model)
        f.insert(0, "split", split)
        f.insert(0, "study_id", pop.study_id.to_numpy())
        frames.append(f)
    path = tmp / f"{model}_{split}.csv"
    pd.concat(frames).to_csv(path, index=False)
    return path


def _labels_file(df, split, tmp, name, model=None, seeds=(0,), seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    pop = df[df.split == split]
    raw = pop[list(xraybench.RAW_LABEL_COLUMNS)].to_numpy()
    base = np.select([raw == 1, raw == 0, raw == -1], [1, 2, 3], 0)
    frames = []
    for s in seeds:
        codes = np.where(rng.random(base.shape) < noise, rng.integers(0, 4, base.shape), base)
        f = pd.DataFrame(codes, columns=list(xraybench.CHEXBERT_COLUMNS))
        f.insert(0, "study_id", pop.study_id.to_numpy())
        if model is not None:
            f.insert(1, "model_id", model)
            f.insert(2, "seed", s)
        frames.append(f)
    path = tmp / f"{name}.csv"
    pd.concat(frames).to_csv(path, index=False)
    return path


class TestGuardAndCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.log = self.tmp / "test_access_log.csv"
        self.df, self.manifest = _synthetic_manifest(self.tmp)
        self.common = ["--manifest", str(self.manifest), "--allow-manifest-mismatch", "--n-boot", "200",
                       "--test-access-log", str(self.log), "--runs-jsonl", str(self.tmp / "runs.jsonl")]

    def tearDown(self):
        self._tmp.cleanup()

    def test_guard_function(self):
        with self.assertRaises(E.TestAccessError):
            E.guard_split_access("test", log_path=self.log)
        with self.assertRaises(E.TestAccessError):
            E.guard_split_access("test", True, "   ", log_path=self.log)
        self.assertFalse(self.log.exists())
        self.assertIsNone(E.guard_split_access("val", log_path=self.log))
        self.assertFalse(self.log.exists())
        aid = E.guard_split_access("test", True, "unit test", model_id="m", experiment="exp", seeds=[1, 2],
                                   config_hash="abc", log_path=self.log)
        rows = list(csv.DictReader(open(self.log)))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["access_id"], aid)
        self.assertEqual((rows[0]["model_id"], rows[0]["reason"], rows[0]["seeds"]), ("m", "unit test", "1;2"))
        self.assertEqual(set(rows[0]), set(E.TEST_LOG_FIELDS))
        self.assertTrue(rows[0]["git_commit"])
        E.guard_split_access("test", True, "second", log_path=self.log)
        self.assertEqual(E.count_test_accesses(self.log), 2)

    def test_cli_end_to_end(self):
        seeds = [20261015, 20261016]
        val_a = _predictions(self.df, "val", "modelA", seeds, self.tmp, 0.0, seed=1)
        test_a = _predictions(self.df, "test", "modelA", seeds, self.tmp, 0.0, seed=2)
        val_b = _predictions(self.df, "val", "modelB", seeds, self.tmp, 1.0, seed=3)
        test_b = _predictions(self.df, "test", "modelB", seeds, self.tmp, 1.0, seed=4)
        params = self.tmp / "params_a.json"
        out_val = self.tmp / "val.json"
        rc = E.main(["evaluate", "--split", "val", "--predictions", str(val_a), "--calibration", "temperature",
                     "--params-out", str(params), "--out", str(out_val), *self.common])
        self.assertEqual(rc, 0)
        res = json.loads(out_val.read_text())
        cls = res["classification"]
        self.assertTrue(cls["thresholds_in_sample"])
        self.assertEqual(cls["variants"], ["uncalibrated", "calibrated"])
        m = cls["calibrated"]["metrics"]["macro_auroc_9"]
        self.assertTrue(m["ci_low"] <= m["point"] <= m["ci_high"])
        self.assertIsNotNone(cls["uncalibrated"]["seed_spread"]["macro_auroc_9"]["sd"])
        self.assertFalse(self.log.exists())
        rec = res["record"]
        for k in ("code", "data", "model_and_run_setup", "evaluation"):
            self.assertIn(k, rec)
        self.assertIn("manifest_sha256", rec["data"])
        # test without --test-run: refused, nothing logged
        out_test = self.tmp / "test.json"
        rc = E.main(["evaluate", "--split", "test", "--predictions", str(test_a), "--params", str(params),
                     "--out", str(out_test), *self.common])
        self.assertEqual(rc, 3)
        self.assertFalse(self.log.exists() or out_test.exists())
        # test without frozen params: refused (after logging the access attempt)
        with self.assertRaises(E.PredictionError):
            E.main(["evaluate", "--split", "test", "--predictions", str(test_a), "--test-run", "--reason", "x",
                    "--out", str(out_test), *self.common])
        rc = E.main(["evaluate", "--split", "test", "--predictions", str(test_a), "--params", str(params),
                     "--test-run", "--reason", "unit test primary", "--out", str(out_test), *self.common])
        self.assertEqual(rc, 0)
        res_t = json.loads(out_test.read_text())
        self.assertFalse(res_t["classification"]["thresholds_in_sample"])
        self.assertEqual(E.count_test_accesses(self.log), 2)
        self.assertIsNotNone(res_t["record"]["evaluation"]["test_access_id"])
        runs = [json.loads(l) for l in open(self.tmp / "runs.jsonl")]
        self.assertEqual(len(runs), 2)
        # wrong split in file
        with self.assertRaises(E.PredictionError):
            E.main(["evaluate", "--split", "val", "--predictions", str(test_a), *self.common,
                    "--out", str(self.tmp / "x.json")])
        # subgroup + U-Ones run on val
        rc = E.main(["evaluate", "--split", "val", "--predictions", str(val_a), "--where", "view_position=PA",
                     "--reference", "u_ones", "--out", str(self.tmp / "sub.json"), *self.common])
        self.assertEqual(rc, 0)
        sub = json.loads((self.tmp / "sub.json").read_text())
        self.assertEqual(sub["population"]["n_studies"], int(((self.df.split == "val") & (self.df.view_position == "PA")).sum()))
        # compare on val
        out_cmp = self.tmp / "cmp.json"
        rc = E.main(["compare", "--split", "val", "--a", str(val_a), "--b", str(val_b), "--out", str(out_cmp),
                     *self.common])
        self.assertEqual(rc, 0)
        cmp_ = json.loads(out_cmp.read_text())["classification"]
        self.assertGreater(cmp_["primary"]["delta"]["point"], 0)
        self.assertIn("per_label_auroc_9", cmp_["holm"])
        # compare on test needs the flag
        rc = E.main(["compare", "--split", "test", "--a", str(test_a), "--b", str(test_b),
                     "--out", str(self.tmp / "c2.json"), *self.common])
        self.assertEqual(rc, 3)
        # MDD (val only)
        out_mdd = self.tmp / "mdd.json"
        rc = E.main(["mdd", "--a", str(val_a), "--b", str(val_b), "--out", str(out_mdd), "--manifest",
                     str(self.manifest), "--allow-manifest-mismatch", "--n-boot", "200", "--test-access-log",
                     str(self.log), "--runs-jsonl", str(self.tmp / "runs.jsonl")])
        self.assertEqual(rc, 0)
        mdd = json.loads(out_mdd.read_text())
        self.assertGreater(mdd["val"]["mdd"], 0)
        self.assertIn("mdd_target_conservative", mdd["target"])
        self.assertEqual(mdd["test_accesses_logged_for_experiment_at_computation"], 2)

    def test_cli_report_metrics(self):
        ref = _labels_file(self.df, "val", self.tmp, "ref_val")
        gen = _labels_file(self.df, "val", self.tmp, "gen_val", model="gen", seeds=(1, 2, 3), seed=1, noise=0.3)
        gen_b = _labels_file(self.df, "val", self.tmp, "gen_b_val", model="genB", seeds=(1, 2, 3), seed=2, noise=0.1)
        out = self.tmp / "rep.json"
        rc = E.main(["evaluate", "--split", "val", "--gen-labels", str(gen), "--ref-labels", str(ref),
                     "--ref-labels-sensitivity", f"report_target={ref}", "--out", str(out), *self.common])
        self.assertEqual(rc, 0)
        rep = json.loads(out.read_text())["report"]
        m = rep["primary"]["u_zero"]["metrics"]["chexbert_micro_f1_14"]
        self.assertTrue(0 < m["point"] < 1 and m["ci_low"] <= m["point"] <= m["ci_high"])
        self.assertIn("u_ones", rep["primary"])
        self.assertIn("report_target", rep["sensitivity_references"])
        rc = E.main(["compare", "--split", "val", "--gen-labels-a", str(gen), "--gen-labels-b", str(gen_b),
                     "--ref-labels", str(ref), "--out", str(self.tmp / "rc.json"), *self.common])
        self.assertEqual(rc, 0)
        rc_ = json.loads((self.tmp / "rc.json").read_text())["report"]
        self.assertGreater(rc_["u_zero"]["primary"]["delta"]["point"], 0)

    def test_missing_study_rejected(self):
        val_a = _predictions(self.df, "val", "modelA", [1], self.tmp)
        d = pd.read_csv(val_a).iloc[1:]
        d.to_csv(val_a, index=False)
        with self.assertRaises(E.PredictionError):
            E.main(["evaluate", "--split", "val", "--predictions", str(val_a), "--out", str(self.tmp / "y.json"),
                    *self.common])

    def test_manifest_checksum_enforced(self):
        with self.assertRaises(RuntimeError):
            E.load_manifest(self.manifest)


if __name__ == "__main__":
    unittest.main()
