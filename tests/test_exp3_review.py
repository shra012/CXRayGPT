"""Experiment 3 failure review: taxonomy, sampling, kappa, export and scoring scripts (synthetic text only)."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from xraybench import LABELS
from xraybench import exp3_review as R

REPO = Path(__file__).resolve().parents[1]
J = LABELS.index("Edema")


def _load(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class LanguageTests(unittest.TestCase):
    def test_flags(self):
        self.assertTrue(R.repeated_ngram("no acute cardiopulmonary process. no acute cardiopulmonary process. no acute cardiopulmonary process."))
        self.assertFalse(R.repeated_ngram("the lungs are clear. no effusion."))
        self.assertTrue(R.temporal_phrase("Compared to the prior radiograph, the effusion is unchanged."))
        self.assertFalse(R.temporal_phrase("Small left pleural effusion."))
        f = R.language_flags("", "max_new_tokens")
        self.assertTrue(f["empty"] and f["no_stop"])
        self.assertFalse(any(R.language_flags("Mild edema.", "stop_sequence").values()))


class TaxonomyTests(unittest.TestCase):
    clean = {"no_stop": False, "repetition": False, "temporal_without_prior": False, "empty": False}

    def test_rule_order(self):
        cats, conf = R.classify_error(lang={**self.clean, "empty": True}, gen=1, prompt=1, ref=0, gen_S=1, gen_B=1,
                                      gen_C0=1)
        self.assertEqual(cats[0], "language")
        self.assertIn("prompt_copying", cats)
        self.assertTrue(conf)
        cats, conf = R.classify_error(lang=self.clean, gen=1, prompt=1, ref=0, gen_S=0, gen_B=1, gen_C0=1)
        self.assertEqual(cats, ["prompt_copying"])
        self.assertFalse(conf)
        cats, _ = R.classify_error(lang=self.clean, gen=1, prompt=0, ref=0, gen_S=1, gen_B=1, gen_C0=1)
        self.assertEqual(cats, ["visual_neglect"])
        cats, _ = R.classify_error(lang=self.clean, gen=1, prompt=0, ref=0, gen_S=0, gen_B=1, gen_C0=1)
        self.assertEqual(cats, ["image_misread"])
        cats, _ = R.classify_error(lang=self.clean, gen=0, prompt=None, ref=1, gen_S=1, gen_B=0, gen_C0=0,
                                   lost_OI_kept_OR=True)
        self.assertEqual(cats, ["localization"])


def synthetic_review_data(n=30, seed=0):
    rng = np.random.default_rng(seed)
    studies = [f"s{i:03d}" for i in range(n)]
    ref = {s: np.full(14, 2) for s in studies}
    for s in studies[::2]:
        ref[s][J] = 1
    runs, prompt_labels = {}, {}
    for sd in (20261015, 20261016, 20261017):
        rows, codes, texts, stops = [], [], [], []
        c0 = {}
        for s in studies:
            c = ref[s].copy()
            if rng.random() < 0.5:
                c[J] = 1 if c[J] != 1 else 2                      # an error on edema
            c0[s] = (c, f"Synthetic report {s} seed {sd}.", "stop_sequence")
            for cond in ("S", "B", "IO", "FP"):
                cc = c.copy()
                if cond == "FP":
                    cc[J] = 1 if rng.random() < 0.6 else 2
                rows.append({"row_key": f"{cond}|{s}", "condition": cond, "study_id": s,
                             "injected_label": "Edema" if cond == "FP" else "",
                             "labels_json": json.dumps(["Edema"]) if cond == "FP" else "null"})
                codes.append(cc)
                texts.append("Compared to prior, unchanged." if rng.random() < 0.1 else f"Synthetic {cond} text.")
                stops.append("stop_sequence")
        labs = {s: (["Edema"] if rng.random() < 0.5 else []) for s in studies}
        runs[sd] = {"cond": pd.DataFrame(rows), "codes": np.array(codes), "texts": texts, "stops": stops, "c0": c0,
                    "prompt_labels_c0": labs}
        prompt_labels[sd] = labs
    return {"ref": ref, "subjects": {s: f"p{i // 3}" for i, s in enumerate(studies)},
            "reference_text": {s: f"Synthetic reference {s}." for s in studies}, "runs": runs,
            "prompt_labels": prompt_labels}


class FlagAndSampleTests(unittest.TestCase):
    def test_flag_errors_and_sample(self):
        d = synthetic_review_data()
        run = d["runs"][20261015]
        errs = R.flag_errors(run["cond"], run["codes"], run["texts"], run["stops"], run["c0"], d["ref"],
                             d["prompt_labels"][20261015], 20261015, d["subjects"])
        self.assertTrue(errs)
        for e in errs:
            self.assertIn(e.primary, R.CATEGORIES)
            self.assertIn(e.condition, ("C0", "FP", "FN"))
        c0_err = [e for e in errs if e.condition == "C0"]
        n_expected = sum(int(run["c0"][s][0][J] != d["ref"][s][J]) for s in run["c0"])
        self.assertEqual(len(c0_err), n_expected)
        smp = R.sample_for_review(errs, n_per_category=3)
        for cat in R.CATEGORIES:
            self.assertLessEqual(sum(e.primary == cat for e in smp), 3)
        smp2 = R.sample_for_review(list(reversed(errs)), n_per_category=3)
        self.assertEqual([(e.row_key, e.label) for e in smp], [(e.row_key, e.label) for e in smp2])


class KappaTests(unittest.TestCase):
    def test_kappa_values(self):
        a = ["language", "prompt_copying", "visual_neglect", "image_misread"] * 5
        self.assertAlmostEqual(R.cohen_kappa(a, a), 1.0)
        b = ["language"] * 20
        self.assertAlmostEqual(R.cohen_kappa(a, b), 0.0)
        # textbook 2x2: po = 0.7, pe = 0.5 -> kappa 0.4
        x = ["language"] * 35 + ["unclear"] * 15 + ["language"] * 15 + ["unclear"] * 35
        y = ["language"] * 35 + ["language"] * 15 + ["unclear"] * 15 + ["unclear"] * 35
        self.assertAlmostEqual(R.cohen_kappa(x, y), 0.4)
        ci = R.kappa_with_ci(x, y, [f"p{i % 25}" for i in range(100)], n_boot=200)
        self.assertLessEqual(ci["ci_low"], 0.4)
        self.assertGreaterEqual(ci["ci_high"], 0.4)
        with self.assertRaises(ValueError):
            R.validate_labels(["language", "clinically wrong"])


class ScriptTests(unittest.TestCase):
    def test_export_then_score(self):
        exp = _load("export_exp3_review")
        sc = _load("score_exp3_review")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "review"
            self.assertEqual(exp.export(synthetic_review_data(60), out, n_per=40, n_total=200, seed=20261015,
                                        tag="review"), 0)
            for f in ("packet.html", "items.csv", "reviewer_A.csv", "reviewer_B.csv", "key.csv", "README_DUA.txt",
                      "export_summary.json"):
                self.assertTrue((out / f).exists(), f)
            items = pd.read_csv(out / "items.csv")
            key = pd.read_csv(out / "key.csv")
            self.assertLessEqual(len(items), 200)
            self.assertEqual(list(items["item_id"]), list(key["item_id"]))
            self.assertNotIn("model", items.columns)
            self.assertNotIn("automated_category", items.columns)
            self.assertNotIn("condition", items.columns)
            summ = (out / "export_summary.json").read_text()
            self.assertNotIn("Synthetic", summ)                      # aggregates only
            self.assertIn("PhysioNet", (out / "packet.html").read_text())
            # reviewers: A copies the automated category, B agrees on most items
            a = pd.DataFrame({"item_id": key["item_id"], "category": key["automated_category"]})
            b = a.copy()
            b.loc[b.index[::5], "category"] = "unclear"
            a.to_csv(out / "reviewer_A.csv", index=False)
            b.to_csv(out / "reviewer_B.csv", index=False)
            a.to_csv(out / "adjudicated.csv", index=False)
            res_path = Path(d) / "agreement.json"
            self.assertEqual(sc.main(["--reviewer-a", str(out / "reviewer_A.csv"), "--reviewer-b",
                                      str(out / "reviewer_B.csv"), "--key", str(out / "key.csv"), "--adjudicated",
                                      str(out / "adjudicated.csv"), "--n-boot", "200", "--out", str(res_path)]), 0)
            res = json.loads(res_path.read_text())
            self.assertGreater(res["reviewers"]["kappa"]["kappa"], 0.5)
            self.assertAlmostEqual(res["adjudicated"]["kappa_vs_automated"]["kappa"], 1.0)
            self.assertNotIn("s0", json.dumps(res))                    # no study IDs in the output
            bad = a.copy()
            bad.loc[bad.index[0], "category"] = ""
            bad.to_csv(out / "reviewer_bad.csv", index=False)
            with self.assertRaises(SystemExit):
                sc.main(["--reviewer-a", str(out / "reviewer_bad.csv"), "--reviewer-b", str(out / "reviewer_B.csv"),
                         "--key", str(out / "key.csv"), "--out", str(res_path)])


if __name__ == "__main__":
    unittest.main()
