"""Experiment 6 runner analysis on a synthetic signal table (no MIMIC data, CPU, base env)."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import exp6_run as R  # noqa: E402
from xraybench import exp6_signals as S  # noqa: E402


def synth(n_pat=300, per=3, seed=0):
    rng = np.random.default_rng(seed)
    n = n_pat * per
    subj = np.repeat([f"p{i}" for i in range(n_pat)], per)
    latent = rng.normal(size=n) + np.repeat(rng.normal(scale=0.5, size=n_pat), per)
    y = (rng.random(n) < 1 / (1 + np.exp(-(latent - 0.2)))).astype(int)
    tab = pd.DataFrame({"study_id": [f"s{i}" for i in range(n)], "subject_id": subj,
                        "dfit": S.patient_split(subj, 20261015).astype(int), "source": "valsel",
                        "split_source": np.where(rng.random(n) < 0.2, "official", "train_carveout"),
                        "view_position": np.where(rng.random(n) < 0.5, "AP", "PA")})
    tab["E1"] = y
    tab["E1_count"] = y * rng.integers(1, 4, size=n)
    tab["E1_uones"] = y
    tab["ref_normal"] = (rng.random(n) < 0.3).astype(int)
    for k in S.MODEL_POOL + ("U4_nll_find", "H0"):
        tab[k] = rng.normal(size=n)
    tab["U1_kens3"] = latent + rng.normal(scale=0.8, size=n)
    tab["U3a"] = np.round(latent + rng.normal(scale=1.5, size=n))
    tab["U5_vote_ent"] = latent + rng.normal(scale=1.0, size=n)
    tab.loc[::17, "U4_nll_find"] = np.nan
    tab["language_flag"] = 0
    P = rng.random((n, 14))
    err = (rng.random((n, 12)) < 0.1).astype(np.int8)
    err[y == 1, 0] = 1
    err[y == 0] = 0
    lab = {"err": err, "P_k": P, "thr_k": np.full(14, 0.5), "gen_bin": (P > 0.5).astype(np.int8),
           "k_bin": (P > 0.5).astype(np.int8), "prompt_bin": (rng.random((n, 14)) < 0.3).astype(np.int8),
           "ref_bin": (rng.random((n, 14)) < 0.3).astype(np.int8), "none_bin": np.zeros((n, 14), np.int8),
           "tta_bin": (P > 0.5).astype(np.int8), "vote_ent": rng.random((n, 12)), "fa": err, "om": err}
    return tab, lab


class TestAnalyze(unittest.TestCase):
    def test_analyze_and_frozen_reproduces(self):
        tab, lab = synth()
        test_struct = pd.Series(np.repeat(np.arange(30), 10).astype(str))
        res = R.analyze(tab, lab, n_boot=50, n_opt=5, test_structure=test_struct)
        objs = res.pop("_model_objects")
        self.assertIn("U1_kens3", res["R"]["features"])
        self.assertEqual(res["B_best"]["name"], "U1_kens3")
        self.assertLess(res["dcal_metrics"]["R"]["aurc"], res["dcal_metrics"]["R"]["aurc_random"])
        self.assertIn("d_aurc_R_B", res["mdd"])
        self.assertGreater(res["mdd"]["test_m_star"], 9)
        self.assertIn("label_level", res)
        self.assertIn("U4_nll_find", res["nan_fill_dfit_median"])
        json.dumps(R.write_json.__doc__)          # noqa (import check)
        frozen = {"R": objs["R"].to_dict(), "platt_R": objs["platt_R"].to_dict(), "platt_B_best": objs["platt_B"].to_dict(),
                  "B_best": res["B_best"]["name"], "platt_H0": objs["platt_H0"].to_dict(),
                  "isotonic_R": objs["iso_R"].to_dict(), "thresholds": res["thresholds"],
                  "nan_fill": res["nan_fill_dfit_median"],
                  "label_level": {k: res["label_level"][k] for k in ("C", "coef", "intercept", "scaler_mean", "scaler_sd",
                                                                    "platt", "features")}}
        cal = tab["dfit"].to_numpy() == 0
        ev = R.evaluate_frozen(tab[cal].reset_index(drop=True), {k: v[cal] for k, v in lab.items() if np.ndim(v) and len(v) == len(tab)}
                               | {"thr_k": lab["thr_k"]}, frozen, n_boot=30)
        for k in ("R", "B_best", "H0"):
            for m in ("auroc", "aurc", "ece", "slope"):
                self.assertAlmostEqual(ev["metrics"][k][m], res["dcal_metrics"][k][m], places=9)
        self.assertAlmostEqual(ev["label_level"]["macro_auroc_model"]["macro"],
                               res["label_level"]["macro_auroc_model"]["macro"], places=9)
        self.assertAlmostEqual(ev["bands"]["abstain"]["coverage"], res["bands_dcal"]["abstain"]["coverage"])
        self.assertIsNone(ev["gate"]["G6-V"])
        self.assertFalse(ev["gate"]["validated_risk_model"])
        self.assertIn("F3", ev["families"])

    def test_test_steps_refused_without_freeze(self):
        if R.FREEZE.exists():
            self.skipTest("analysis freeze exists")
        with self.assertRaises(SystemExit):
            R.main(["test", "T9", "--test-run", "--reason", "x"])
        with self.assertRaises(SystemExit):
            R.main(["test", "T3", "--test-run", "--reason", "x"])
        with self.assertRaises(SystemExit):
            R.main(["test", "T5", "--test-run", "--reason", "x"])
        self.assertEqual([t for t, _, _ in R.TEST_PLAN], [f"T{i}" for i in range(1, 10)])


class TestRexvalScript(unittest.TestCase):
    """scripts/exp6_rexval.py end to end on a synthetic ReXVal-shaped directory (no real ReXVal text)."""

    def setUp(self):
        import tempfile

        import exp6_rexval as X

        self.X = X
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        words = ["effusion", "edema", "atelectasis", "pneumothorax", "cardiomegaly"]
        samples, ann = [], []
        for i in range(50):
            gt = set(rng.choice(words, size=2, replace=False))
            row = {"study_id": f"syn{i}", "gt_report": " ".join(sorted(gt))}
            for c in X.CANDIDATES:
                cand = set(gt)
                k = int(rng.integers(0, 3))
                for w in rng.choice(words, size=k, replace=False):
                    cand ^= {w}
                row[c] = " ".join(sorted(cand))
                n_err = len(cand ^ gt)
                for r in range(6):
                    for cat in range(1, 7):
                        for sig in (True, False):
                            ann.append({"study_number": i, "candidate_type": c, "error_category": cat, "rater_index": r,
                                        "clinically_significant": sig,
                                        "num_errors": (n_err if (sig and cat == 1) else 0)})
            samples.append(row)
        self.data = root / "rexval"
        self.data.mkdir()
        pd.DataFrame(samples).to_csv(self.data / X.SAMPLES, index=False)
        pd.DataFrame(ann).to_csv(self.data / X.ANNOT, index=False)
        man = pd.DataFrame({"study_id": [f"syn{i}" for i in range(5)], "subject_id": ["1"] * 5, "split": ["test"] * 5})
        man.to_csv(root / "man.csv", index=False)
        self.common = ["--data-dir", str(self.data), "--out-dir", str(root / "out"), "--results", str(root / "res.json"),
                       "--manifest", str(root / "man.csv"), "--n-boot", "100"]
        self.log = root / "log.csv"
        from xraybench import LABELS

        def labeller(texts):
            codes = np.full((len(texts), 14), 0)
            m = {"effusion": "Pleural Effusion", "edema": "Edema", "atelectasis": "Atelectasis",
                 "pneumothorax": "Pneumothorax", "cardiomegaly": "Cardiomegaly"}
            for i, t in enumerate(texts):
                for w, n in m.items():
                    if w in t.split():
                        codes[i, LABELS.index(n)] = 1
            return codes

        self.labeller = labeller
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def test_guarded_pipeline(self):
        X = self.X
        with self.assertRaises(SystemExit):              # the real access needs --test-run --reason
            X.main(["label", *self.common, "--test-access-log", str(self.log)], labeller=self.labeller)
        self.assertFalse(self.log.exists())
        self.assertEqual(X.main(["label", *self.common, "--test-run", "--reason", "synthetic", "--test-access-log",
                                 str(self.log)], labeller=self.labeller), 0)
        rows = pd.read_csv(self.log)
        self.assertEqual(len(rows), 1)
        acc = rows["access_id"].iat[0]
        with self.assertRaises(SystemExit):
            X.main(["green", *self.common, "--test-access-log", str(self.log), "--continue-access", "bad"],
                   scorer=lambda r, c: [0] * len(r))
        cont = ["--test-access-log", str(self.log), "--continue-access", acc]
        self.assertEqual(X.main(["green", *self.common, *cont], scorer=lambda r, c: list(np.random.default_rng(1).poisson(2, len(r)))), 0)
        self.assertEqual(X.main(["radgraph", *self.common, *cont], scorer=lambda h, r: [0.5] * len(h)), 0)
        self.assertEqual(X.main(["gate", *self.common, *cont]), 0)
        self.assertEqual(len(pd.read_csv(self.log)), 1)  # still one logged access
        res = json.loads((self.root / "res.json").read_text())
        self.assertTrue(res["V1"]["pass"])
        self.assertEqual(res["decision"]["primary_outcome"], "E1")
        self.assertEqual(res["n_pairs"], 200)
        self.assertEqual(res["overlap_with_locked_cohort"]["in_test"], 5)
        self.assertEqual(res["test_access_id"], acc)

    def test_synthetic_flag_refused_on_real_dir(self):
        with self.assertRaises(SystemExit):
            self.X.main(["label", "--synthetic"], labeller=self.labeller)


class TestFreezeBranches(unittest.TestCase):
    """ANALYSIS_FREEZE construction for the design 3.2 fallback branches (synthetic gate results, no data)."""

    def rx(self, v1, v4):
        from xraybench import exp6_rexval as V

        t = lambda p: {"tau_b": 0.4 if p else 0.1, "ci_low": 0.2 if p else -0.05, "ci_high": 0.5, "n_pairs": 200,  # noqa
                       "n_clusters": 50, "n_dropped": 0, "pass": p}
        return {"rule": {"tau_min": 0.3, "n_boot": 2000}, "V1": t(v1), "V2": {"fa_vs_false_finding": t(True),
                "om_vs_omitted_finding": t(False)}, "V3": {"auroc_e1count_above_median": 0.7, "n_above": 90},
                "V4": t(v4), "anchors_negated": {"bleu2": t(True)}, "decision": V.decide(v1, v4), "n_pairs": 200,
                "n_studies": 50, "descriptive": {"rad_sig_mean": 1.2, "e1_count_mean": 0.8, "share_e1_ge1": 0.5},
                "overlap_with_locked_cohort": {"in_test": 40, "test_patients": 38, "in_val": 0, "in_train": 0,
                                               "not_in_cohort": 10}, "test_access_id": "abc"}

    def draft(self):
        d = json.loads(R.FREEZE_DRAFT.read_text()) if R.FREEZE_DRAFT.exists() else None
        if d is None:
            self.skipTest("no freeze draft")
        return d

    def test_branches(self):
        d = self.draft()
        appr = {"date": "2026-11-27", "by": "user", "record": "x"}
        for v1, v4, name, full, g6v in ((True, True, "E1", False, True), (False, True, "E-GREEN", True, False),
                                        (False, False, "E1", False, False)):
            fz = R.build_freeze(d, self.rx(v1, v4), appr, "deadbeef")
            self.assertEqual(fz["primary_outcome"]["name"], name)
            self.assertEqual(fz["primary_outcome"]["gate_G6V"], g6v)
            self.assertEqual("full test" in fz["primary_outcome"]["green_scope"], full)
            t7 = [a for a in fz["planned_test_accesses"] if a["id"] == "T7"][0]
            self.assertEqual("full test" in t7["what"], full)
            self.assertEqual([a for a in fz["planned_test_accesses"] if a["id"] == "ReXVal"][0]["done"], "abc")
            self.assertEqual(fz["planned_test_access_count"], 10)
            self.assertIn("experiments/experiment6/rexval_results.json", fz["files_sha256"])
            md = R.rexval_markdown(self.rx(v1, v4), fz["primary_outcome"])
            self.assertIn("V1", md)
            if not v1 and not v4:
                self.assertIn("label disagreement", md)
        with self.assertRaises(SystemExit):
            R.build_freeze(d, {**self.rx(True, True), "test_access_id": None}, appr, "x")

    def test_egreen_primary_evaluation(self):
        tab, lab = synth(n_pat=120)
        res = R.analyze(tab, lab, n_boot=20, n_opt=3, test_structure=pd.Series(np.repeat(np.arange(30), 10).astype(str)))
        objs = res.pop("_model_objects")
        frozen = {"R": objs["R"].to_dict(), "platt_R": objs["platt_R"].to_dict(), "platt_B_best": objs["platt_B"].to_dict(),
                  "B_best": res["B_best"]["name"], "platt_H0": objs["platt_H0"].to_dict(), "thresholds": res["thresholds"],
                  "nan_fill": res["nan_fill_dfit_median"]}
        t = tab.copy()
        rng = np.random.default_rng(3)
        t["E_GREEN"] = t["E1_count"] + rng.integers(0, 2, size=len(t))
        rex = {"decision": {"gate_G6V": False}}
        ev = R.evaluate_frozen(t, lab, frozen, n_boot=20, rexval=rex, primary="E-GREEN")
        self.assertEqual(ev["primary_outcome"], "E-GREEN")
        self.assertIn("F1_E_GREEN", ev["primary_E_GREEN"])
        self.assertFalse(ev["gate"]["validated_risk_model"])
        e1 = R.evaluate_frozen(t, lab, frozen, n_boot=20, rexval=rex)
        self.assertNotIn("primary_E_GREEN", e1)
        self.assertAlmostEqual(e1["metrics"]["R"]["aurc"], ev["metrics"]["R"]["aurc"], places=12)
        t.loc[0, "E_GREEN"] = np.nan
        with self.assertRaises(SystemExit):
            R.evaluate_frozen(t, lab, frozen, n_boot=5, rexval=rex, primary="E-GREEN")

    def test_t8_refused_without_freeze(self):
        if R.FREEZE.exists():
            self.skipTest("analysis freeze exists")
        with self.assertRaises(SystemExit):
            R.main(["test", "T8", "--test-run", "--reason", "x"])


if __name__ == "__main__":
    unittest.main()
