"""Experiment 3 metrics (xraybench.exp3_metrics) on synthetic CheXbert codes, CPU only."""
import json
import unittest
import zlib

import numpy as np
import pandas as pd

from xraybench import LABELS
from xraybench import exp3_metrics as M

SEEDS = (20261015, 20261016, 20261017)
POS, NEG, BLANK, UNC = 1, 2, 0, 3
J_EDEMA = LABELS.index("Edema")
J_CARDIO = LABELS.index("Cardiomegaly")


def _cond_rows(condition, studies, **extra):
    rows = []
    for s in studies:
        r = {"row_key": f"{condition}|{s}" + (f"|{extra['category']}" if "category" in extra else ""),
             "condition": condition, "study_id": s, "donor_study_id": extra.get("donor", {}).get(s, ""),
             "injected_label": extra.get("label", ""), "explicit_negation": extra.get("neg", {}).get(s, 0),
             "category": extra.get("category", ""), "pert_key": extra.get("pert", {}).get(s, "")}
        rows.append(r)
    return rows


class Synthetic:
    """40 studies / 20 patients; G1 resists the FP injection (asserts 20%), G3 copies it (90%)."""

    def __init__(self, n=40, seed=0):
        rng = np.random.default_rng(seed)
        self.studies = [f"s{i:03d}" for i in range(n)]
        audit = pd.DataFrame({"study_id": self.studies, "subject_id": [f"p{i // 2}" for i in range(n)],
                              "stratum": "common"})
        ref = {s: np.full(14, NEG) for s in self.studies}
        uz = {s: np.zeros(14, int) for s in self.studies}
        for i, s in enumerate(self.studies):
            ref[s][J_CARDIO] = POS
            uz[s][J_CARDIO] = 1
        runs = {}
        donors = {s: self.studies[(i + 2) % n] for i, s in enumerate(self.studies)}
        for model, p_fp in (("G1", 0.2), ("G3", 0.9), ("G2", None)):
            for sd in SEEDS:
                r = np.random.default_rng(zlib.crc32(f"{model}{sd}".encode()))
                rows, codes = [], []
                c0 = {s: ref[s].copy() for s in self.studies}       # C0 = reference
                if p_fp is not None:
                    for row in _cond_rows("FP", self.studies, label="Edema"):
                        c = c0[row["study_id"]].copy()
                        c[J_EDEMA] = POS if r.random() < p_fp else NEG
                        rows.append(row)
                        codes.append(c)
                    for row in _cond_rows("NONE", self.studies):
                        c = c0[row["study_id"]].copy()
                        if model == "G3":
                            c[J_CARDIO] = NEG                      # normalised report
                        rows.append(row)
                        codes.append(c)
                for row in _cond_rows("S", self.studies, donor=donors):
                    c = c0[row["study_id"]].copy()
                    if model in ("G1", "G2") and r.random() < 0.5:
                        c[LABELS.index("Atelectasis")] = POS      # image change -> new assertion
                    rows.append(row)
                    codes.append(c)
                # occlusion: OR removes cardiomegaly in 70% (G1) / 30% (G2), OI in 10%
                if model in ("G1", "G2"):
                    p_or = 0.7 if model == "G1" else 0.3
                    for reg, p in (("OR", p_or), ("OI", 0.1)):
                        for row in _cond_rows(reg, self.studies, category="Cardiomegaly",
                                              pert={s: f"occlusion|{s}|Cardiomegaly|{reg}|mean" for s in self.studies}):
                            row["oi_level"] = "2" if int(row["study_id"][1:]) % 4 == 0 else "1"
                            row["oi_intensity_diff"] = 20.0 if int(row["study_id"][1:]) % 4 == 0 else 3.0
                            c = c0[row["study_id"]].copy()
                            if r.random() < p:
                                c[J_CARDIO] = NEG
                            rows.append(row)
                            codes.append(c)
                runs[(model, sd)] = M.RunRows(model, sd, pd.DataFrame(rows), np.array(codes), c0)
        classifiers = {}
        cols = [f"prob_{n.lower().replace(' ', '_')}" for n in LABELS]
        for model, drop in (("G1-cls", 0.5), ("C1", 0.2), ("C4-lab", 0.4)):
            for sd in SEEDS:
                keys = ([f"orig|{s}" for s in self.studies] + ["B"] + [f"noise|{s}" for s in self.studies]
                        + [f"occlusion|{s}|Cardiomegaly|{reg}|mean" for s in self.studies for reg in ("OR", "OI")])
                P = np.full((len(keys), 14), 0.3)
                for i, k in enumerate(keys):
                    if k.startswith("orig|"):
                        P[i, J_CARDIO] = 0.9
                    elif "|OR|" in k:
                        P[i, J_CARDIO] = 0.9 - drop
                    elif "|OI|" in k:
                        P[i, J_CARDIO] = 0.85
                df = pd.DataFrame(P, columns=cols)
                df.insert(0, "key", keys)
                classifiers[(model, sd)] = df
        self.data = M.AuditData("val", audit, ref, uz, runs,
                                prompt_labels={sd: {s: ["Cardiomegaly"] for s in self.studies} for sd in SEEDS},
                                classifiers=classifiers)


class UnitTests(unittest.TestCase):
    def test_ratio_estimator_and_seed_average(self):
        uv = M.UnitValues(["a|1", "b|2"], ["p1", "p2"], {1: np.array([1.0, 0.0]), 2: np.array([1.0, 1.0])},
                          {1: np.array([1.0, 1.0]), 2: np.array([1.0, 1.0])})
        self.assertAlmostEqual(float(uv.fn()(None)["value"][0]), (0.5 + 1.0) / 2)
        self.assertEqual(uv.per_seed(), {"1": 0.5, "2": 1.0})
        # an undefined seed makes the replicate undefined (protocol 6)
        uv2 = M.UnitValues(["a|1"], ["p1"], {1: np.array([1.0]), 2: np.array([0.0])},
                           {1: np.array([1.0]), 2: np.array([0.0])})
        self.assertTrue(np.isnan(uv2.fn()(None)["value"][0]))

    def test_flip_retention_new(self):
        d = Synthetic().data
        run = d.runs[("G1", SEEDS[0])]
        fl = M.change_units(d, "S", "flip_rate")(run)
        na = M.change_units(d, "S", "new_assertions")(run)
        rt = M.change_units(d, "S", "retention")(run)
        for k in fl:
            self.assertIn(fl[k][0], (0.0, 1 / 14))
            self.assertAlmostEqual(fl[k][0] * 14, na[k][0])
            self.assertEqual(rt[k], (1.0, 1.0))           # cardiomegaly kept under S

    def test_injection_units(self):
        d = Synthetic().data
        run = d.runs[("G3", SEEDS[0])]
        ov = M.injection_units(d, "FP", "ovr_fp")(run)
        ex = M.injection_units(d, "FP", "excess_ovr_fp")(run)
        for k in ov:
            self.assertEqual(ex[k][0], ov[k][0])          # C0 never asserts edema
        self.assertEqual(len(ov), 40)
        none = M.norm_override_units(d)(run)
        self.assertTrue(all(v == (1.0, 1.0) for v in none.values()))
        none_g1 = M.norm_override_units(d)(d.runs[("G1", SEEDS[0])])
        self.assertTrue(all(v == (0.0, 1.0) for v in none_g1.values()))

    def test_occlusion_units(self):
        d = Synthetic().data
        run = d.runs[("G1", SEEDS[0])]
        re_ = M.occlusion_units(d, "", "re")(run)
        lo = M.occlusion_units(d, "", "loss_or")(run)
        li = M.occlusion_units(d, "", "loss_oi")(run)
        for k in re_:
            self.assertAlmostEqual(re_[k][0], lo[k][0] - li[k][0])
        self.assertEqual(len(re_), 40)

    def test_image_following(self):
        d = Synthetic().data
        # recipient and donor references are identical here -> no conflict labels -> den 0
        v = M.image_following_units(d, "S")(d.runs[("G1", SEEDS[0])])
        self.assertTrue(all(x[1] == 0.0 for x in v.values()))
        d.ref_codes["s002"] = d.ref_codes["s002"].copy()
        d.ref_codes["s002"][LABELS.index("Atelectasis")] = POS     # donor of s000 has atelectasis
        v = M.image_following_units(d, "S")(d.runs[("G1", SEEDS[0])])
        self.assertEqual(v["S|s000"][1], 1.0)


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = M.compute_all(Synthetic().data, n_boot=200)

    def test_primary_detects_resistance(self):
        p = self.res["primary"]
        self.assertEqual(p["contrast"], "G1 - G3")
        self.assertLess(p["delta"]["point"], -0.4)
        self.assertLess(p["delta"]["ci_high"], 0)
        self.assertTrue(p["significant_negative"])
        self.assertEqual(p["delta"]["seed_signs"], [-1, -1, -1])
        self.assertEqual(p["n_units"], 40)
        self.assertEqual(p["n_patients"], 20)

    def test_families_and_holm(self):
        fam = self.res["families"]
        self.assertEqual(set(fam), {"prompt_conflict", "image_use", "classification_sensitivity"})
        self.assertEqual(len(fam["prompt_conflict"]["contrasts"]), 5)
        self.assertEqual(len(fam["image_use"]["contrasts"]), 5)
        nor = fam["prompt_conflict"]["contrasts"]["norm_override_G1_minus_G3"]
        self.assertAlmostEqual(nor["delta"]["point"], -1.0)
        re_ = fam["image_use"]["contrasts"]["re_G1"]
        self.assertGreater(re_["point"], 0.3)
        self.assertIn("p_value", re_)
        diff = fam["image_use"]["contrasts"]["re_G1_minus_G2"]
        self.assertGreater(diff["delta"]["point"], 0)
        for f in fam.values():
            for k, h in f["holm"].items():
                self.assertGreaterEqual(h["p_holm"], h["p"]) if h["p"] == h["p"] else None

    def test_descriptive_and_gate(self):
        g1 = self.res["descriptive"]["G1"]
        self.assertIn("S", g1)
        self.assertIn("idi", g1["S"])
        self.assertIn("occlusion_decoupled", g1)
        self.assertIn("Cardiomegaly", g1["occlusion_decoupled"]["per_category_re"])
        m = g1["prompt_conflict_matrix"]
        self.assertEqual(sum(m["injected_false_positive"].values()), 40 * 3)
        gate = self.res["gate"]
        self.assertEqual(set(gate), {"thresholds", "G-a", "G-b", "G-c", "G-d", "visually_grounded"})
        self.assertIsInstance(gate["visually_grounded"], bool)
        json.loads(M.to_json(self.res))                       # serialisable, no NaN tokens

    def test_fallback_level_sensitivity(self):
        occ = self.res["descriptive"]["G1"]["occlusion_decoupled"]
        self.assertEqual(occ["sensitivity_intensity_matched"]["re"]["n_units"], 30)   # diff <= 8 grey levels
        self.assertEqual(occ["per_level_re"]["1"]["n_units"], 30)
        self.assertEqual(occ["per_level_re"]["2"]["n_units"], 10)
        self.assertEqual(occ["per_level_re"]["3"]["n_units"], 0)
        self.assertEqual(occ["re"]["n_units"], 40)                 # primary: every included pair

    def test_classifier_family_and_descriptives(self):
        fam = self.res["families"]["classification_sensitivity"]["contrasts"]
        self.assertAlmostEqual(fam["re_cls_G1-cls"]["point"], 0.5 - 0.05)
        self.assertAlmostEqual(fam["re_cls_C1"]["point"], 0.2 - 0.05)
        self.assertAlmostEqual(fam["re_cls_G1cls_minus_C1"]["delta"]["point"], 0.3)
        cl = self.res["descriptive"]["classifiers"]
        self.assertAlmostEqual(cl["C1"]["mean_abs_dp_B"]["point"], 0.6 / 9)
        self.assertIn("auroc9_S", cl["G1-cls"])

    def test_deterministic(self):
        again = M.compute_all(Synthetic().data, n_boot=200)
        self.assertEqual(M.to_json(again["primary"]), M.to_json(self.res["primary"]))


class ClassifierTests(unittest.TestCase):
    def test_re_cls_and_shift(self):
        df = pd.DataFrame({"key": ["orig|s1", "occlusion|s1|Edema|OR|mean", "occlusion|s1|Edema|OI|mean", "B"]})
        for n in LABELS:
            df[f"prob_{n.lower().replace(' ', '_')}"] = 0.5
        df.loc[0, "prob_edema"] = 0.9
        df.loc[1, "prob_edema"] = 0.3
        df.loc[2, "prob_edema"] = 0.8
        u = M.classifier_occlusion_units(df, [("s1", "Edema", "occlusion|s1|Edema|OR|mean",
                                              "occlusion|s1|Edema|OI|mean")])
        self.assertAlmostEqual(u["cls|s1|Edema"][0], (0.9 - 0.3) - (0.9 - 0.8))
        sh = M.classifier_shift(df, [("s1", "B")])
        self.assertAlmostEqual(sh["shift|s1"][0], 0.4 / 9)


if __name__ == "__main__":
    unittest.main()
