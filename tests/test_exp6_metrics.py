"""Experiment 6 metrics, signals, thresholds and the ReXVal gate on synthetic data (no MIMIC data)."""
import math
import unittest

import numpy as np
import pandas as pd

from xraybench import exp6_metrics as M
from xraybench import exp6_rexval as V
from xraybench import exp6_signals as S
from xraybench import exp6_tta as T


class TestMetrics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.n = 2000
        self.z = rng.normal(size=self.n)
        self.p = 1 / (1 + np.exp(-(self.z - 0.3)))
        self.y = (rng.random(self.n) < self.p).astype(int)

    def test_auroc_matches_sklearn(self):
        from sklearn.metrics import average_precision_score, roc_auc_score

        s = np.round(self.z, 1)                 # ties
        self.assertAlmostEqual(M.auroc(self.y, s), roc_auc_score(self.y, s), places=10)
        self.assertAlmostEqual(M.auprc(self.y, self.z), average_precision_score(self.y, self.z), places=10)
        self.assertTrue(math.isnan(M.auroc(np.zeros(5), np.arange(5))))

    def test_aurc_ties_constant_and_oracle(self):
        c = np.zeros(self.n)
        self.assertAlmostEqual(M.aurc(self.y, c), self.y.mean(), places=12)
        self.assertLessEqual(M.aurc_oracle(self.y), M.aurc(self.y, self.z) + 1e-12)
        self.assertGreater(M.e_aurc(self.y, self.z), 0)
        # informative score beats random, anti-informative is worse
        self.assertLess(M.aurc(self.y, self.z), self.y.mean())
        self.assertGreater(M.aurc(self.y, -self.z), self.y.mean())
        # oracle AURC closed form for binary loss with n0 zeros first
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(M.aurc_oracle(y), np.mean([0, 0, 1 / 3, 2 / 4]))

    def test_order_invariance_under_ties(self):
        s = np.round(self.z)
        perm = np.random.default_rng(1).permutation(self.n)
        self.assertAlmostEqual(M.aurc(self.y, s), M.aurc(self.y[perm], s[perm]), places=12)

    def test_coverage_and_monotonicity(self):
        self.assertAlmostEqual(M.risk_at_coverage(self.y, self.z, 1.0), self.y.mean())
        self.assertLess(M.risk_at_coverage(self.y, self.z, 0.5), self.y.mean())
        self.assertGreaterEqual(M.monotonicity_share(self.y, self.z), 0.8)
        self.assertEqual(M.monotonicity_share(np.r_[np.zeros(50), np.ones(50)], np.arange(100)), 1.0)

    def test_calibration(self):
        self.assertLess(M.ece_equal_mass(self.y, self.p), 0.05)
        cs = M.calibration_intercept_slope(self.y, self.p)
        self.assertAlmostEqual(cs["slope"], 1.0, delta=0.2)
        self.assertAlmostEqual(cs["intercept"], 0.0, delta=0.2)
        over = M.calibration_intercept_slope(self.y, 1 / (1 + np.exp(-2 * (self.z - 0.3))))
        self.assertLess(over["slope"], 0.7)
        pl = M.Platt.fit(self.z, self.y)
        self.assertAlmostEqual(pl.b, 1.0, delta=0.15)
        self.assertAlmostEqual(pl.a, -0.3, delta=0.15)
        iso = M.Isotonic.fit(self.z, self.y)
        self.assertTrue(np.all(np.diff(iso(np.sort(self.z))) >= -1e-12))
        self.assertAlmostEqual(M.brier(np.array([1, 0]), np.array([1.0, 0.0])), 0.0)

    def test_report_metrics_keys(self):
        r = M.report_metrics(self.y, self.p, count=self.y * 2)
        for k in ("auroc", "aurc", "e_aurc", "ece", "slope", "risk_at_90", "risk_at_80", "monotonicity_share",
                  "aurc_count", "risk_drop_80"):
            self.assertIn(k, r)
        self.assertGreater(r["risk_drop_80"], 0)

    def test_cluster_resampler(self):
        subj = np.repeat(np.arange(50), 4)
        rs = M.ClusterResampler(subj, n_boot=10, seed=1)
        for b in range(10):
            idx = rs.indices(b)
            self.assertEqual(len(idx), 200)              # every patient has 4 studies
            self.assertTrue(np.all(np.bincount(subj[idx], minlength=50) % 4 == 0))
        reps = M.bootstrap_metrics(lambda i: {"m": float(len(i))}, rs)
        self.assertTrue(np.all(reps["m"] == 200))

    def test_mdd(self):
        self.assertAlmostEqual(M.mdd_scaled(0.01, 100, 100), 2.8016 * 0.01, places=3)
        self.assertAlmostEqual(M.mdd_scaled(0.01, 400, 100), 2 * M.mdd_scaled(0.01, 100, 100), places=10)

    def test_kendall(self):
        self.assertAlmostEqual(M.kendall_tau_b([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(M.kendall_tau_b([1, 2, 3], [3, 2, 1]), -1.0)


class TestSignals(unittest.TestCase):
    def test_outcomes(self):
        g = np.zeros((3, 14), int)
        r = np.zeros((3, 14), int)
        g[0, 0] = 1                                          # FA atelectasis
        r[1, 6] = 1                                          # OM lung lesion (rare)
        g[2, 13] = 1                                         # support devices only: not a risk label
        o = S.outcomes(g, r)
        self.assertEqual(o["E1"].tolist(), [1, 1, 0])
        self.assertEqual(o["FA_count"].tolist(), [1, 0, 0])
        self.assertEqual(o["OM_count"].tolist(), [0, 1, 0])
        self.assertEqual(o["E_rare"].tolist(), [0, 1, 0])
        self.assertEqual(len(S.RISK_LABELS), 12)
        self.assertEqual(len(S.RARE_LABELS), 5)
        self.assertEqual(S.binarize_codes(np.array([[0, 1, 2, 3]])).tolist(), [[0, 1, 0, 0]])

    def test_patient_split(self):
        subj = np.repeat([f"p{i}" for i in range(101)], 3)
        m = S.patient_split(subj, 7)
        fit_p = set(subj[m])
        cal_p = set(subj[~m])
        self.assertFalse(fit_p & cal_p)
        self.assertEqual(len(fit_p), 50 + 1 if round(0.5 * 101) == 51 else 50)
        self.assertTrue(np.array_equal(m, S.patient_split(subj, 7)))
        folds = S.patient_folds(subj, 5, 7)
        for p in np.unique(subj):
            self.assertEqual(len(set(folds[subj == p])), 1)

    def test_classifier_signals(self):
        P = np.full((2, 14), 0.5)
        P[1] = 0.01
        self.assertAlmostEqual(S.u1_entropy(P)[0], 1.0)
        self.assertLess(S.u1_entropy(P)[1], 0.1)
        thr = np.full(14, 0.5)
        mn, near = S.u2_margin(P, thr)
        self.assertAlmostEqual(mn[0], 0.0)
        self.assertEqual(near[0], 12)
        self.assertLess(mn[1], -4)
        A = np.zeros((1, 14), int)
        B = A.copy()
        B[0, [0, 8, 13]] = 1                                 # No Finding / Support Devices ignored
        self.assertEqual(S.disagreement(A, B)[0], 1)
        self.assertAlmostEqual(S.u3c_spread([P, P, P])[0], 0.0)

    def test_u5(self):
        g = np.zeros((2, 14), int)
        s = np.zeros((5, 2, 14), int)
        s[:2, 1, 0] = 1                                      # 2 of 5 samples assert label 0 for study 1
        u = S.u5_self_consistency(s, g)
        self.assertEqual(u["U5_vote_ent"][0], 0.0)
        self.assertAlmostEqual(u["U5_vote_ent"][1], S.binary_entropy(0.4) / 12)
        self.assertAlmostEqual(u["U5_disagree"][1], 0.4)

    def test_mahalanobis(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 5))
        f = S.mahalanobis_fit(X)
        d = S.mahalanobis(np.vstack([np.zeros(5), np.full(5, 5.0)]), f)
        self.assertLess(d[0], d[1])

    def test_style_and_h0(self):
        st = S.style_signals(["a b c d a b c d a b c d", "fine"], [10, 160], ["stop_sequence", "max_new_tokens"])
        self.assertEqual(st["U7_repeat"].tolist(), [1.0, 0.0])
        self.assertEqual(st["U7_maxlen"].tolist(), [0.0, 1.0])

        class FakeCore:
            @staticmethod
            def compute_hallucination_score(p, text, predicted_classes=None):
                return {"hallucination_score": float(np.mean(p)) + len(text) / 100, "class_entropy": 0.0,
                        "class_meaning_gap": float(len(predicted_classes or []))}

        h = S.h0_scores(["ab", ""], np.array([[0.6] + [0.1] * 13, [0.1] * 14]), FakeCore)
        self.assertEqual(h["H0_meaning_gap"].tolist(), [1.0, 0.0])

    def test_forward_selection_and_style_guard(self):
        rng = np.random.default_rng(3)
        n = 1200
        subj = np.repeat(np.arange(n // 4), 4)
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        y = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * x1 + 0.8 * x2)))).astype(int)
        sig = {"a": x1, "b": x2, "noise": rng.normal(size=n), "U7_len": x2 + rng.normal(scale=0.01, size=n)}
        m = S.forward_select(sig, y, subj, pool=("a", "b", "noise", "U7_len"), c_grid=(1.0,), max_features=3)
        self.assertEqual(m.features[0], "a")
        self.assertTrue({"b", "U7_len"} & set(m.features))   # the second signal enters (style allowed: gain >= 0.01)
        self.assertNotIn("noise", m.features)
        # style guard: with an unreachable style gain a U7 feature never enters, the non-style copy does
        g = S.forward_select(sig, y, subj, pool=("a", "U7_len", "b"), c_grid=(1.0,), max_features=3, style_gain=1.0)
        self.assertNotIn("U7_len", g.features)
        self.assertIn("b", g.features)
        self.assertGreater(M.auroc(y, m.decision(sig)), 0.75)
        m2 = S.RiskModel.from_dict(m.to_dict())
        self.assertTrue(np.allclose(m2.decision(sig), m.decision(sig)))
        bb = S.best_single({"U1_kens3": x1, "U2_margin": -x1, "U3a": x2, "U3b": rng.normal(size=n),
                            "U3c": rng.normal(size=n)}, y)
        self.assertEqual(bb["name"], "U1_kens3")

    def test_band_thresholds(self):
        rng = np.random.default_rng(5)
        r = rng.random(1000)
        y = (rng.random(1000) < r).astype(int)
        th = S.band_thresholds(r, y)
        band = S.apply_bands(r, th)
        summ = S.band_summary(band, y)
        self.assertAlmostEqual(summ["abstain"]["coverage"], 0.1, delta=0.002)
        self.assertLessEqual(summ["auto_draft"]["e1_rate"], 0.5 * y.mean() + 1e-9)
        self.assertGreater(summ["auto_draft"]["coverage"], 0.3)
        th0 = S.band_thresholds(np.zeros(10), np.ones(10))     # nothing qualifies
        self.assertEqual(th0["tau_A"], -math.inf)

    def test_label_rows(self):
        N = 3
        X = S.label_rows(np.full((N, 14), 0.3), np.full(14, 0.5), np.zeros((N, 14)), np.zeros((N, 14)),
                         np.ones((N, 14)), np.zeros((N, 12)))
        self.assertEqual(X.shape, (N * 12, 5 + 12))
        self.assertTrue(np.all(X[:, 3] == 1))                  # u3b: generated != prompt everywhere
        self.assertTrue(np.all(X[:, 5:].sum(1) == 1))


class TestRexval(unittest.TestCase):
    def synth(self, informative=True, seed=0):
        rng = np.random.default_rng(seed)
        rows, pairs = [], []
        for s in range(50):
            for c in ("bleu", "bertscore", "chexbert", "radgraph"):
                true = rng.poisson(2.0)
                for r in range(6):
                    for cat in range(1, 7):
                        rows.append({"study_number": s, "candidate_type": c, "rater_index": r, "error_category": cat,
                                     "clinically_significant": 1, "num_errors": rng.binomial(true, 0.5) if cat <= 2 else 0})
                e1 = true + rng.poisson(0.5) if informative else rng.poisson(2.0)
                pairs.append({"study": s, "candidate": c, "e1_count": e1, "fa_count": e1 // 2, "om_count": e1 - e1 // 2,
                              "green_sig": rng.poisson(2.0), "radgraph_f1": rng.random(), "bleu2": rng.random()})
        return pd.DataFrame(rows), pd.DataFrame(pairs)

    def test_gate(self):
        ann, ours = self.synth(True)
        rad = V.radiologist_pairs(V.normalise_annotations(ann))
        self.assertEqual(len(rad), 200)
        self.assertTrue((rad["n_raters"] == 6).all())
        pairs = rad.merge(ours, on=["study", "candidate"])
        g = V.gate(pairs, n_boot=200)
        self.assertTrue(g["V1"]["pass"])
        self.assertEqual(g["decision"]["primary_outcome"], "E1")
        self.assertIn("V4", g)
        self.assertFalse(g["V4"]["pass"])
        ann2, ours2 = self.synth(False, seed=1)
        pairs2 = V.radiologist_pairs(V.normalise_annotations(ann2)).merge(ours2, on=["study", "candidate"])
        g2 = V.gate(pairs2, n_boot=200)
        self.assertFalse(g2["V1"]["pass"])
        self.assertIn("disagreement", g2["decision"]["wording"])

    def test_decide_and_columns(self):
        self.assertEqual(V.decide(False, True)["primary_outcome"], "E-GREEN")
        with self.assertRaises(ValueError):
            V.normalise_annotations(pd.DataFrame({"x": [1]}))
        self.assertGreater(V.bleu2("small left effusion", "small left effusion"), 0.99)


class TestTTA(unittest.TestCase):
    def test_apply(self):
        img = (np.arange(64 * 48) % 251).reshape(64, 48).astype(np.uint8)
        same = T.apply(img, {"scale": 1.0, "brightness": 1.0})
        self.assertTrue(np.array_equal(same, img))
        p = T.params_for("s1")
        self.assertEqual(p, T.params_for("s1"))
        self.assertNotEqual(p, T.params_for("s2"))
        self.assertTrue(0.95 <= p["scale"] <= 1.05 and 0.9 <= p["brightness"] <= 1.1)
        out = T.apply(img, p)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.uint8)
        real = T.realise(["a", "b"])
        self.assertEqual(real["key"].tolist(), ["tta|a", "tta|b"])


if __name__ == "__main__":
    unittest.main()
