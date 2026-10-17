"""Synthetic tests for xraybench.metrics and xraybench.report_metrics (CPU, no MIMIC data)."""
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import xraybench  # noqa: E402
from xraybench import metrics as M  # noqa: E402
from xraybench import report_metrics as R  # noqa: E402


def _brute_threshold(y, s, rule):
    """Exact brute force over observed score values; ties -> lowest threshold."""
    best, best_t = None, None
    P, N = int(sum(y)), int(len(y) - sum(y))
    for t in sorted(set(s)):           # ascending; strict '>' keeps the lowest on ties
        pred = [si >= t for si in s]
        tp = sum(1 for p, yi in zip(pred, y) if p and yi)
        fp = sum(1 for p, yi in zip(pred, y) if p and not yi)
        val = Fraction(2 * tp, tp + fp + P) if rule == "f1" else Fraction(tp, P) - Fraction(fp, N)
        if best is None or val > best:
            best, best_t = val, t
    return best_t, best


class TestPackage(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(len(xraybench.LABELS), 14)
        self.assertEqual(xraybench.LABELS[8], "No Finding")
        self.assertEqual(list(xraybench.LABELS), sorted(xraybench.LABELS))
        self.assertEqual(set(xraybench.PRIMARY_LABELS),
                         {"Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Lung Opacity", "No Finding",
                          "Pleural Effusion", "Pneumonia", "Support Devices"})
        self.assertEqual(len(xraybench.DESCRIPTIVE_LABELS), 5)
        self.assertEqual(xraybench.PROB_COLUMNS[9], "prob_pleural_effusion")
        self.assertEqual(xraybench.N_BOOTSTRAP, 2000)
        self.assertEqual(xraybench.BOOTSTRAP_SEED, 20261015)

    def test_init_does_not_import_data(self):
        import subprocess
        code = "import sys, xraybench, xraybench.metrics, xraybench.stats, xraybench.report_metrics, " \
               "xraybench.evaluate; print('xraybench.data' in sys.modules, 'transformers' in sys.modules, " \
               "'torch' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.split()[-3:], ["False", "False", "False"])


class TestRanking(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_auroc_ap_match_sklearn_continuous_and_ties(self):
        for trial in range(30):
            n = int(self.rng.integers(5, 400))
            y = self.rng.integers(0, 2, n)
            if y.min() == y.max():
                y[0] = 1 - y[0]
            s = self.rng.normal(size=n) + y
            if trial % 2:
                s = np.round(s, 1)            # heavy ties
            if trial % 3 == 0:
                s = (s > 0.5).astype(float)    # binary scores
            self.assertAlmostEqual(float(M.auroc(y, s)[0]), roc_auc_score(y, s), places=12)
            self.assertAlmostEqual(float(M.average_precision(y, s)[0]), average_precision_score(y, s), places=12)

    def test_weighted_equals_sklearn_sample_weight_and_expansion(self):
        n = 200
        y = self.rng.integers(0, 2, n)
        s = np.round(self.rng.normal(size=n) + y, 1)
        w = self.rng.integers(0, 4, n).astype(float)
        au, ap, _, _ = M.ranking_metrics(y, s, w)
        self.assertAlmostEqual(au[0], roc_auc_score(y, s, sample_weight=w), places=12)
        self.assertAlmostEqual(ap[0], average_precision_score(y, s, sample_weight=w), places=12)
        idx = np.repeat(np.arange(n), w.astype(int))
        self.assertAlmostEqual(au[0], roc_auc_score(y[idx], s[idx]), places=12)
        self.assertAlmostEqual(ap[0], average_precision_score(y[idx], s[idx]), places=12)

    def test_multi_row_weights_and_drop(self):
        y = np.array([1, 0, 1, 0, 0])
        s = np.array([0.9, 0.1, 0.4, 0.5, 0.2])
        W = np.array([[1, 1, 1, 1, 1], [0, 1, 0, 1, 1], [1, 0, 1, 0, 0], [2, 1, 0, 1, 0]], float)
        au, ap, wp, wn = M.ranking_metrics(y, s, W)
        self.assertTrue(np.isnan(au[1]) and np.isnan(ap[1]))     # no positives
        self.assertTrue(np.isnan(au[2]) and np.isnan(ap[2]))     # no negatives
        self.assertAlmostEqual(au[0], roc_auc_score(y, s))
        self.assertAlmostEqual(au[3], roc_auc_score(y, s, sample_weight=W[3]))
        np.testing.assert_array_equal(wp, [2, 0, 2, 2])

    def test_rejects_non_binary_and_nonfinite(self):
        with self.assertRaises(ValueError):
            M.auroc(np.array([0, 2, 1]), np.array([0.1, 0.2, 0.3]))
        with self.assertRaises(ValueError):
            M.auroc(np.array([0, 1, 1]), np.array([0.1, np.nan, 0.3]))


class TestThresholds(unittest.TestCase):
    def test_f1_tie_goes_to_lowest_threshold(self):
        y = np.array([1, 0, 0, 1])
        s = np.array([0.9, 0.8, 0.7, 0.6])     # F1 = 2/3 at t=0.9 and t=0.6
        r = M.f1_optimal_threshold(y, s)
        self.assertEqual(r["threshold"], 0.6)
        self.assertAlmostEqual(r["f1"], 2 / 3)
        self.assertEqual(r["n_ties"], 2)

    def test_youden_tie_goes_to_lowest_threshold(self):
        y = np.array([1, 0, 1, 0])
        s = np.array([0.9, 0.8, 0.7, 0.6])     # J = 0.5 at t=0.9 and t=0.7
        r = M.youden_threshold(y, s)
        self.assertEqual(r["threshold"], 0.7)
        self.assertAlmostEqual(r["youden_j"], 0.5)

    def test_thresholds_match_brute_force(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            n = int(rng.integers(2, 30))
            y = rng.integers(0, 2, n)
            if y.min() == y.max():
                y[0] = 1 - y[0]
            s = np.round(rng.random(n), 1)
            for rule, fn in (("f1", M.f1_optimal_threshold), ("youden", M.youden_threshold)):
                t, val = _brute_threshold(list(y), list(s), rule)
                r = fn(y, s)
                self.assertEqual(r["threshold"], t)
                self.assertAlmostEqual(r["f1" if rule == "f1" else "youden_j"], float(val))

    def test_no_positive_gives_nan(self):
        self.assertTrue(np.isnan(M.f1_optimal_threshold(np.zeros(4, int), np.arange(4.0))["threshold"]))

    def test_threshold_metrics_counts(self):
        y = np.array([1, 1, 0, 0, 1, 0])
        s = np.array([0.8, 0.3, 0.6, 0.1, 0.5, 0.5])
        tm = M.threshold_metrics(y[:, None], s[:, None], [0.5])
        # pred = [1,0,1,0,1,1]: TP=2 FP=2 FN=1 TN=1
        self.assertAlmostEqual(tm["sensitivity"][0, 0], 2 / 3)
        self.assertAlmostEqual(tm["specificity"][0, 0], 1 / 3)
        self.assertAlmostEqual(tm["ppv"][0, 0], 0.5)
        self.assertAlmostEqual(tm["f1"][0, 0], f1_score(y, s >= 0.5))


class TestCalibrationMetrics(unittest.TestCase):
    def _ece_naive(self, y, p, bins=15):
        idx = np.minimum((p * bins).astype(int), bins - 1)
        tot = 0.0
        for b in range(bins):
            m = idx == b
            if m.any():
                tot += m.mean() * abs(y[m].mean() - p[m].mean())
        return tot

    def test_ece_known_cases(self):
        y = np.array([1, 0, 1, 0])
        self.assertAlmostEqual(M.ece(y, np.full(4, 0.5))[0, 0], 0.0)
        self.assertAlmostEqual(M.ece(np.ones(5), np.full(5, 0.9))[0, 0], 0.1)
        # two bins: p=0.2 (y 0,0 -> |0-0.2|), p=0.8 (y 1,0 -> |0.5-0.8|): 0.5*0.2 + 0.5*0.3
        self.assertAlmostEqual(M.ece(np.array([0, 0, 1, 0]), np.array([0.2, 0.2, 0.8, 0.8]))[0, 0], 0.25)
        # p = 1 goes into the last bin; perfectly calibrated extremes
        self.assertAlmostEqual(M.ece(np.array([1, 0]), np.array([1.0, 0.0]))[0, 0], 0.0)
        self.assertEqual(M.ece_bin_index(np.array([1 / 15, 1.0, 0.0, 14.999 / 15]))[0], 1)
        self.assertEqual(list(M.ece_bin_index(np.array([1.0, 0.0]))), [14, 0])

    def test_ece_matches_naive_and_weights(self):
        rng = np.random.default_rng(3)
        p = rng.random(500)
        y = (rng.random(500) < p ** 1.5).astype(int)
        self.assertAlmostEqual(M.ece(y, p)[0, 0], self._ece_naive(y, p), places=12)
        w = rng.integers(0, 3, 500)
        idx = np.repeat(np.arange(500), w)
        self.assertAlmostEqual(M.ece(y, p, w.astype(float))[0, 0], self._ece_naive(y[idx], p[idx]), places=12)

    def test_brier(self):
        self.assertAlmostEqual(M.brier(np.array([1, 0]), np.array([0.8, 0.4]))[0, 0], (0.04 + 0.16) / 2)

    def test_temperature_and_platt(self):
        rng = np.random.default_rng(4)
        n = 20000
        z = rng.normal(size=(n, 2)) * 1.5
        y = (rng.random((n, 2)) < 1 / (1 + np.exp(-z))).astype(int)
        p_over = 1 / (1 + np.exp(-3 * z))          # overconfident by T = 3
        cm = M.fit_calibration(y, p_over, "temperature", label_names=["a", "b"])
        for info in cm.fit_info:
            self.assertAlmostEqual(info["temperature"], 3.0, delta=0.15)
        pl = M.fit_calibration(y, p_over, "platt", label_names=["a", "b"])
        self.assertAlmostEqual(pl.a[0], 1 / 3, delta=0.03)
        self.assertAlmostEqual(pl.b[0], 0.0, delta=0.05)
        pc = cm.apply(p_over)
        self.assertLess(M.ece(y, pc)[0, 0], M.ece(y, p_over)[0, 0])
        self.assertAlmostEqual(M.auroc(y[:, 0], pc[:, 0])[0], M.auroc(y[:, 0], p_over[:, 0])[0], places=6)
        rt = M.CalibrationMap.from_dict(cm.to_dict())
        np.testing.assert_allclose(rt.apply(p_over), pc)
        np.testing.assert_array_equal(M.CalibrationMap.identity(["a", "b"]).apply(p_over), p_over)
        with self.assertRaises(ValueError):
            M.fit_calibration(y, p_over, "isotonic", label_names=["a", "b"])


class TestCompositeFn(unittest.TestCase):
    def test_keys_macro_and_drop(self):
        rng = np.random.default_rng(5)
        n = 300
        Y = (rng.random((n, 14)) < 0.3).astype(int)
        P = np.clip(Y * 0.3 + rng.random((n, 14)) * 0.7, 0, 1)
        thr = np.full(14, 0.5)
        fn = M.classification_metric_fn(Y, P, thr, thr)
        out = fn(None)
        per = np.array([out[f"auroc/{l}"][0] for l in xraybench.LABELS])
        for j, l in enumerate(xraybench.LABELS):
            self.assertAlmostEqual(per[j], roc_auc_score(Y[:, j], P[:, j]), places=12)
        self.assertAlmostEqual(out["macro_auroc_14"][0], per.mean(), places=12)
        self.assertAlmostEqual(out["macro_auroc_9"][0], per[list(xraybench.PRIMARY_IDX)].mean(), places=12)
        for k in ("macro_auprc_9", "macro_auprc_14", "macro_f1_9", "macro_f1_14", "macro_ece_9", "macro_brier_9",
                  "sensitivity@f1/Edema", "specificity@youden/Edema", "ppv@f1/Edema", "ece/Edema", "brier/Edema"):
            self.assertIn(k, out)
        # weight row with no positives for Edema (index 3): Edema metrics and macros dropped
        w = np.ones(n)
        w[Y[:, 3] == 1] = 0
        o2 = fn(w)
        self.assertTrue(np.isnan(o2["auroc/Edema"][0]) and np.isnan(o2["macro_auroc_9"][0]))
        self.assertTrue(np.isnan(o2["ece/Edema"][0]))
        self.assertFalse(np.isnan(o2["auroc/Fracture"][0]))

    def test_shared_rank_structures_and_cache(self):
        rng = np.random.default_rng(8)
        n = 200
        Y = (rng.random((n, 14)) < 0.3).astype(int)
        P = rng.random((n, 14))
        Pc = M.fit_calibration(Y, P, "platt").apply(P)
        st = M.make_rank_structures(Y, P)
        f_unc = M.classification_metric_fn(Y, P, rank_structures=st)
        f_cal = M.classification_metric_fn(Y, Pc, rank_structures=st)
        f_ref = M.classification_metric_fn(Y, Pc)
        for _ in range(3):                       # fresh W objects each round: cache must not go stale
            W = rng.integers(0, 3, (5, n)).astype(float)
            a, b, c = f_unc(W), f_cal(W), f_ref(W)
            for k in ("macro_auroc_14", "auprc/Edema", "auroc/Fracture"):
                np.testing.assert_allclose(a[k], b[k])
                np.testing.assert_allclose(b[k], c[k], rtol=1e-12)
            np.testing.assert_allclose(b["brier/Edema"], c["brier/Edema"])
            self.assertFalse(np.allclose(a["brier/Edema"], b["brier/Edema"]))

    def test_platt_slope_positive(self):
        rng = np.random.default_rng(9)
        y = rng.integers(0, 2, (500, 1))
        p = np.clip(1 - (0.3 + 0.4 * y) + rng.normal(0, 0.1, (500, 1)), 0.01, 0.99)   # anti-informative
        cm = M.fit_calibration(y, p, "platt", label_names=["x"])
        self.assertGreater(cm.a[0], 0)
        pc = cm.apply(p)
        self.assertAlmostEqual(M.auroc(y[:, 0], pc[:, 0])[0], M.auroc(y[:, 0], p[:, 0])[0], places=9)

    def test_prevalence_table(self):
        Y = np.array([[1], [0], [1], [1]])
        t = M.prevalence_table(Y, np.array([7, 7, 8, 8]), ["x"])
        self.assertEqual(t["x"], {"n": 4, "n_pos": 3, "prevalence": 0.75, "n_pos_patients": 2})


class TestReportMetrics(unittest.TestCase):
    def test_condition_order_matches_labeler(self):
        from scripts.chexbert_label import CONDITIONS
        self.assertEqual(tuple(CONDITIONS), R.CHEXBERT_CONDITIONS)
        codes = np.arange(14)[None, :] % 4
        reordered = R.chexbert_to_label_order(codes)
        for j, name in enumerate(xraybench.LABELS):
            self.assertEqual(reordered[0, j], codes[0, CONDITIONS.index(name)])

    def test_binarize(self):
        c = np.array([[0, 1, 2, 3]])
        np.testing.assert_array_equal(R.binarize_chexbert(c, "u_zero"), [[0, 1, 0, 0]])
        np.testing.assert_array_equal(R.binarize_chexbert(c, "u_ones"), [[0, 1, 0, 1]])
        with self.assertRaises(ValueError):
            R.binarize_chexbert(np.array([[4]]))

    def test_f1_matches_sklearn(self):
        rng = np.random.default_rng(6)
        ref = (rng.random((400, 14)) < 0.25).astype(int)
        gen = np.where(rng.random((400, 14)) < 0.8, ref, 1 - ref)
        out = R.chexbert_f1_fn(ref, gen)(None)
        self.assertAlmostEqual(out["chexbert_micro_f1_14"][0], f1_score(ref, gen, average="micro"), places=12)
        self.assertAlmostEqual(out["chexbert_macro_f1_14"][0], f1_score(ref, gen, average="macro"), places=12)
        i5 = list(xraybench.CHEXBERT5_IDX)
        self.assertAlmostEqual(out["chexbert_micro_f1_5"][0], f1_score(ref[:, i5], gen[:, i5], average="micro"),
                               places=12)
        self.assertAlmostEqual(out["chexbert_macro_f1_5"][0], f1_score(ref[:, i5], gen[:, i5], average="macro"),
                               places=12)
        self.assertAlmostEqual(out["chexbert_f1/Edema"][0], f1_score(ref[:, 3], gen[:, 3]), places=12)
        # weights == row expansion
        w = rng.integers(0, 3, 400)
        idx = np.repeat(np.arange(400), w)
        o = R.chexbert_f1_fn(ref, gen)(w.astype(float))
        self.assertAlmostEqual(o["chexbert_micro_f1_14"][0], f1_score(ref[idx], gen[idx], average="micro"), places=12)

    def test_zero_support_label_dropped(self):
        ref = np.zeros((10, 14), int)
        ref[:5, 0] = 1
        gen = ref.copy()
        out = R.chexbert_f1_fn(ref, gen)(None)
        self.assertEqual(out["chexbert_micro_f1_14"][0], 1.0)
        self.assertTrue(np.isnan(out["chexbert_macro_f1_14"][0]))
        self.assertTrue(np.isnan(out["chexbert_f1/Edema"][0]))

    def test_metric_fns_policies_and_mean_score(self):
        ref = np.array([[1] * 14, [3] * 14, [2] * 14])
        gen = np.array([[1] * 14, [1] * 14, [2] * 14])
        fns = R.chexbert_metric_fns(ref, gen)
        self.assertLess(fns["u_zero"](None)["chexbert_micro_f1_14"][0], 1.0)   # uncertain ref -> 0 -> FP
        self.assertEqual(fns["u_ones"](None)["chexbert_micro_f1_14"][0], 1.0)
        m = R.mean_score_fn(np.array([0.2, 0.4, 0.9]), "radgraph_f1")
        self.assertAlmostEqual(m(None)["radgraph_f1"][0], 0.5)
        self.assertAlmostEqual(m(np.array([2.0, 0, 0]))["radgraph_f1"][0], 0.2)

    def test_scorer_interfaces_with_injected_backends(self):
        # RadGraph: injected annotation backend (synthetic, made-up sentences); GREEN: a mock
        # scorer object. The real-model paths are tested in tests/test_exp2_radgraph.py /
        # tests/test_exp2_green.py.
        def backend(texts):
            return {str(i): {"entities": {"1": {"tokens": t.split()[0].lower(), "label": "OBS-DP",
                                                "relations": []}}} for i, t in enumerate(texts)}
        from xraybench import radgraph_scorer as RG
        ann = RG.RadGraphAnnotator(backend=backend)
        f = R.radgraph_f1(["Effusion present.", "Edema noted.", ""], ["Effusion small.", "Clear lungs.", "x"],
                          annotator=ann)
        self.assertEqual(f.tolist(), [1.0, 0.0, 0.0])
        allv = R.radgraph_f1(["Effusion present."], ["Effusion small."], annotator=ann, reward_level="all")
        self.assertEqual(sorted(allv), ["radgraph_f1_complete", "radgraph_f1_partial", "radgraph_f1_simple"])

        class Mock:
            def score(self, refs, hyps, progress_every=0):
                return [{"green": 0.5 if r == h else 0.0} for r, h in zip(refs, hyps)]
        g = R.green_score(["a b", "c"], ["a b", "d"], scorer=Mock())
        self.assertEqual(g.tolist(), [0.5, 0.0])

    def test_combine_and_influence(self):
        fn = R.combine_fns(R.mean_score_fn(np.array([0.0, 1.0]), "x"), R.mean_score_fn(np.array([1.0, 1.0]), "y"))
        self.assertEqual({k: float(v[0]) for k, v in fn(None).items()}, {"x": 0.5, "y": 1.0})
        with self.assertRaises(ValueError):
            R.combine_fns(R.mean_score_fn(np.array([0.0]), "x"), R.mean_score_fn(np.array([0.0]), "x"))(None)
        rng = np.random.default_rng(3)
        ref, gen = rng.integers(0, 2, (40, 14)), rng.integers(0, 2, (40, 14))
        f1 = lambda w: R.chexbert_f1_fn(ref, gen)(w[None, :])["chexbert_micro_f1_14"][0]  # noqa: E731
        infl = R.micro_f1_influence(ref, gen)
        eps, base = 1e-6, f1(np.ones(40))
        for i in (0, 7, 39):
            w = np.ones(40)
            w[i] += eps
            self.assertAlmostEqual((f1(w) - base) / eps * 40, infl[i], places=4)


if __name__ == "__main__":
    unittest.main()
