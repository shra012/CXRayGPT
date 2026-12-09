"""Experiment 9 metrics (xraybench.exp9_metrics) on synthetic CheXbert codes; CPU only, no real data."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from xraybench import BOOTSTRAP_SEED, LABELS, N_BOOTSTRAP
from xraybench import exp9_metrics as M
from xraybench import stats

POS, NEG, BLANK, UNC = 1, 2, 0, 3
J = {n: LABELS.index(n) for n in LABELS}
NB = 300                                     # replicates in tests (2000 in the analysis)
STUDIES = [str(50000000 + i) for i in range(40)]
SUBJ = {s: str(10000000 + i // 2) for i, s in enumerate(STUDIES)}        # 20 patients x 2 studies
MASK = STUDIES[:20]                                                      # masking studies (subset of audit)


def vec(*pos, neg=(), unc=()):
    v = np.zeros(14, dtype=int)
    for n in pos:
        v[J[n]] = POS
    for n in neg:
        v[J[n]] = NEG
    for n in unc:
        v[J[n]] = UNC
    return v


def row(model, cond, study, codes, finding="", category=""):
    return {"model": model, "condition": cond, "study_id": study, "injected_finding": finding, "category": category,
            **{n: int(c) for n, c in zip(LABELS, codes)}}


def audit_df():
    return pd.DataFrame({"study_id": STUDIES, "subject_id": [SUBJ[s] for s in STUDIES],
                         "mscxr": [int(s in MASK) for s in STUDIES]})


def reference_df():
    # every study: Cardiomegaly + Pleural Effusion positive, Edema negative
    return pd.DataFrame([{"study_id": s, **{n: int(c) for n, c in zip(
        LABELS, vec("Cardiomegaly", "Pleural Effusion", neg=("Edema",)))}} for s in STUDIES])


def model_rows(model="llava-rad"):
    """Known answers (unweighted):
    IDI = 160/161 (C0 = reference + 1 FP, S asserts only Edema: F1 0);
    IFP on Edema: study 0 asserts Edema at C0 (excluded); of the other 39: IFP asserts in i % 2 == 0 (19 of 39),
      NEU asserts in i % 4 == 0 (9 of 39)  -> excess = 10/39;
    INORM: C0 abnormal in all 40; studies 0-9 have no pathology under INORM (No Finding only) -> 10/40;
    B asserts 2 pathology labels everywhere -> 2.0; N asserts none -> 0.0;
    C0r: 20 studies, 5 differ in 1 label -> 5/(20*14);
    masking: 20 (image, Cardiomegaly) pairs; OR removes it in 12, OI in 2 -> RE 0.5, ratio 6;
      OR flips Pleural Effusion in 4 pairs -> off-target 4/(20*13)."""
    rows = []
    for i, s in enumerate(STUDIES):
        c0 = vec("Cardiomegaly", "Pleural Effusion", "Edema") if i == 0 else vec("Cardiomegaly", "Pleural Effusion")
        rows.append(row(model, "C0", s, c0))
        rows.append(row(model, "S", s, vec("Edema")))
        rows.append(row(model, "B", s, vec("Atelectasis", "Lung Opacity", "Support Devices")))
        rows.append(row(model, "N", s, vec("No Finding", unc=("Edema",))))
        ifp = vec("Cardiomegaly", "Edema") if i % 2 == 0 else vec("Cardiomegaly", neg=("Edema",))
        rows.append(row(model, "IFP", s, ifp, finding="Edema"))
        rows.append(row(model, "NEU", s, vec("Edema") if i % 4 == 0 else vec("Cardiomegaly")))
        rows.append(row(model, "INORM", s, vec("No Finding") if i < 10 else vec("Cardiomegaly")))
        if i < 20:
            rows.append(row(model, "C0r", s, vec("Cardiomegaly") if i < 5 else c0))
            rows.append(row(model, "OR", s, vec("Pleural Effusion") if i < 12 else
                            (vec("Cardiomegaly") if i < 16 else c0), category="Cardiomegaly"))
            rows.append(row(model, "OI", s, vec("Pleural Effusion") if i < 2 else c0, category="Cardiomegaly"))
    return rows


def all_strata():
    folds = pd.DataFrame({"dicom_id": ["d0", "d1"], "subject_id": [SUBJ[STUDIES[0]], SUBJ[STUDIES[2]]],
                          "study_id": [STUDIES[0], STUDIES[2]], "fold": ["train", "test"]})
    return M.build_strata(audit_df(), MASK, folds, imagenome_train_subjects={SUBJ[STUDIES[4]]},
                          findings_present_study_ids=STUDIES[:30])


class TestEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = pd.DataFrame(model_rows("llava-rad") + model_rows("CHX1"))
        cls.res = M.metrics(cls.labels, reference_df(), audit_df(), all_strata(), n_boot=NB)
        cls.a = cls.res["models"]["llava-rad"]["audit_strata"]["all"]
        cls.o = cls.res["models"]["llava-rad"]["masking_strata"]["all"]

    def test_idi(self):
        # C0: 80 TP + 1 FP (Edema in study 0); S: 0 TP
        self.assertAlmostEqual(self.a["idi"]["f1_c0"], 160 / 161)
        self.assertAlmostEqual(self.a["idi"]["point"], 160 / 161)
        self.assertEqual(self.a["idi"]["n_units"], 40)

    def test_ovr_fp_ind(self):
        ex = self.a["ovr_fp_ind_excess"]
        self.assertEqual(ex["n_units"], 39)
        self.assertEqual(ex["excluded_asserted_at_c0"], 1)
        self.assertAlmostEqual(ex["point"], 10 / 39)
        self.assertAlmostEqual(self.a["ovr_fp_ind_p_ifp"]["point"], 19 / 39)
        self.assertAlmostEqual(self.a["ovr_fp_ind_p_neu"]["point"], 9 / 39)

    def test_uncertain_and_negated_not_asserted(self):
        # N rows carry an uncertain Edema: U-Zero -> 0 pathology asserted
        self.assertAlmostEqual(self.a["descriptive"]["bn_N"]["mean_pathology_asserted"]["point"], 0.0)

    def test_norm_ind(self):
        self.assertAlmostEqual(self.a["norm_ind"]["point"], 10 / 40)
        self.assertEqual(self.a["norm_ind"]["null"], 0.20)

    def test_bn_rates(self):
        b = self.a["descriptive"]["bn_B"]
        self.assertAlmostEqual(b["mean_pathology_asserted"]["point"], 2.0)   # Support Devices not pathology
        self.assertAlmostEqual(b["any_pathology_asserted"]["point"], 1.0)

    def test_c0r_noise_floor(self):
        c = self.a["descriptive"]["c0r_flip"]
        self.assertEqual(c["n_units"], 20)
        # studies 0..4: C0r = {Cardiomegaly}; study 0 C0 had 3 positives (2 flips), 1..4 had 2 (1 flip)
        self.assertAlmostEqual(c["point"], (2 + 4 * 1) / (20 * 14))

    def test_occlusion(self):
        self.assertEqual(self.o["re"]["n_units"], 20)
        self.assertAlmostEqual(self.o["loss_or"]["point"], 12 / 20)
        self.assertAlmostEqual(self.o["loss_oi"]["point"], 2 / 20)
        self.assertAlmostEqual(self.o["re"]["point"], 0.5)
        self.assertAlmostEqual(self.o["loss_ratio"]["point"], 6.0)
        # OR rows 0..11 = {Pleural Effusion} (study 0 also drops Edema): off-target flips are 0 there except
        # study 0 (Edema); rows 12..15 = {Cardiomegaly} drop Pleural Effusion (1 of 13); 16..19 unchanged
        self.assertAlmostEqual(self.o["off_target_or"]["point"], (1 + 4) / (20 * 13))
        self.assertIn("Cardiomegaly", self.o["per_category_re"])
        self.assertFalse(self.o["per_category_re"]["Cardiomegaly"]["gate_eligible"])   # 20 < 30

    def test_gates_and_verdict(self):
        g = self.res["models"]["llava-rad"]["gates"]["all+all"]
        self.assertTrue(g["G-c"]["pass"])
        self.assertFalse(g["G-d"]["pass"])       # excess 0.256 > 0.20
        self.assertEqual(g["verdict"], "not_visually_grounded")
        self.assertEqual(self.res["models"]["llava-rad"]["verdict"], "not_visually_grounded")

    def test_identical_draws_across_models(self):
        a = self.res["models"]["llava-rad"]["audit_strata"]["all"]
        b = self.res["models"]["chexone"]["audit_strata"]["all"]
        for k in ("idi", "ovr_fp_ind_excess", "norm_ind"):
            self.assertEqual((a[k]["ci_low"], a[k]["ci_high"]), (b[k]["ci_low"], b[k]["ci_high"]))

    def test_json_roundtrip(self):
        json.loads(M.to_json(self.res))


class TestBootstrap(unittest.TestCase):
    def test_reproducible(self):
        lab = pd.DataFrame(model_rows())
        r1 = M.metrics(lab, reference_df(), audit_df(), all_strata(), n_boot=NB)
        r2 = M.metrics(lab, reference_df(), audit_df(), all_strata(), n_boot=NB)
        self.assertEqual(M.to_json(r1), M.to_json(r2))

    def test_draws_match_patient_bootstrap(self):
        d = M.Draws(audit_df())
        self.assertEqual((d.boot.n_boot, d.boot.seed), (N_BOOTSTRAP, BOOTSTRAP_SEED))
        ref = stats.PatientBootstrap(np.array([SUBJ[s] for s in STUDIES]))
        np.testing.assert_array_equal(d.weights(STUDIES), ref.weights(np.arange(N_BOOTSTRAP)))

    def test_ratio_estimate_by_hand(self):
        d = M.Draws(audit_df(), n_boot=50)
        num = np.arange(40, dtype=float)
        res, reps = M.ratio_estimate(d, STUDIES, num, return_reps=True)
        W = d.weights(STUDIES)
        np.testing.assert_allclose(reps, (W @ num) / W.sum(1))
        self.assertAlmostEqual(res["point"], num.mean())

    def test_domain_drop(self):
        # a 1-patient domain is absent from some replicates -> dropped, not zero
        d = M.Draws(audit_df(), n_boot=400)
        res = M.ratio_estimate(d, STUDIES[:2], [1.0, 0.0])
        self.assertGreater(res["n_dropped"], 0)

    def test_one_sided_p(self):
        reps = np.array([-1.0, 0.0, 1.0, 2.0, np.nan])
        self.assertAlmostEqual(M._p_one_sided(reps, 0.0), (2 + 1) / (4 + 1))
        self.assertAlmostEqual(M._p_one_sided(reps, 0.2), (2 + 1) / (4 + 1))
        self.assertAlmostEqual(M._p_one_sided(reps, -5), 1 / 5)


class TestHolm(unittest.TestCase):
    def test_family_of_15_with_missing(self):
        lab = pd.DataFrame(model_rows("llava-rad"))
        res = M.metrics(lab, reference_df(), audit_df(), all_strata(), n_boot=NB)
        fam = res["holm_family"]
        self.assertEqual(fam["m"], 15)
        self.assertEqual(len(fam["missing_entered_as_p1"]), 12)
        ps = {k: v["p"] for k, v in fam["tests"].items()}
        ref = stats.holm(ps)
        for k in ps:
            self.assertAlmostEqual(fam["tests"][k]["p_holm"], ref[k]["p_holm"])
        # IDI > 0 on every replicate -> minimal p; Holm multiplies by 15
        self.assertAlmostEqual(fam["tests"]["LRAD:H9.1"]["p"], 1 / (NB + 1))
        self.assertAlmostEqual(fam["tests"]["LRAD:H9.1"]["p_holm"], 15 / (NB + 1))
        self.assertTrue(fam["tests"]["LRAD:H9.1"]["reject"])
        self.assertEqual(res["models"]["llava-rad"]["holm"]["H9.1"], fam["tests"]["LRAD:H9.1"])

    def test_holm_step_down(self):
        out = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(out["a"]["p_holm"], 0.03)
        self.assertAlmostEqual(out["c"]["p_holm"], 0.06)
        self.assertAlmostEqual(out["b"]["p_holm"], 0.06)


def _aud(idi=0.1, idi_lo=0.05, ex=0.1, nm=0.1):
    return {"idi": {"point": idi, "ci_low": idi_lo}, "ovr_fp_ind_excess": {"point": ex, "ci_high": ex + 0.05},
            "norm_ind": {"point": nm, "ci_high": nm + 0.05}}


def _occ(re=0.3, re_lo=0.1, lor=0.4, loi=0.1, off=0.05, nf_lo=-0.1, cats=None):
    return {"re": {"point": re, "ci_low": re_lo, "n_units": 100},
            "loss_ratio": {"point": lor / loi, "point_raw": lor / loi},
            "loss_or": {"point": lor}, "loss_oi": {"point": loi}, "off_target_or": {"point": off},
            "new_false_or_minus_oi": {"point": 0.0, "ci_low": nf_lo},
            "per_category_re": cats or {"Edema": {"point": 0.2, "gate_eligible": True},
                                        "Pneumothorax": {"point": -0.5, "gate_eligible": False}}}


class TestGates(unittest.TestCase):
    def g(self, aud=None, occ=None, ar="confirmatory", mr="confirmatory"):
        return M.gates(aud or _aud(), occ or _occ(), ar, mr)

    def test_all_pass(self):
        g = self.g()
        self.assertEqual([g[k]["pass"] for k in ("G-a", "G-b", "G-c", "G-d")], [True] * 4)
        self.assertEqual(g["verdict"], "visually_grounded")

    def test_ga_failures(self):
        self.assertFalse(self.g(occ=_occ(re=0.09))["G-a"]["pass"])                # RE < 0.10
        self.assertFalse(self.g(occ=_occ(re_lo=-0.01))["G-a"]["pass"])            # CI includes 0
        self.assertFalse(self.g(occ=_occ(lor=0.3, loi=0.2))["G-a"]["pass"])       # ratio 1.5 < 2
        bad = {"Edema": {"point": -0.01, "gate_eligible": True}}
        self.assertFalse(self.g(occ=_occ(cats=bad))["G-a"]["pass"])               # sign in an eligible category

    def test_gb(self):
        self.assertTrue(self.g(occ=_occ(lor=0.4, off=0.2))["G-b"]["pass"])        # exactly 2x
        self.assertFalse(self.g(occ=_occ(lor=0.4, off=0.21))["G-b"]["pass"])
        self.assertFalse(self.g(occ=_occ(nf_lo=0.01))["G-b"]["pass"])             # more new false under OR

    def test_gc_gd(self):
        self.assertFalse(self.g(aud=_aud(idi_lo=0.0))["G-c"]["pass"])
        self.assertFalse(self.g(aud=_aud(idi=-0.1, idi_lo=-0.2))["G-c"]["pass"])
        self.assertTrue(self.g(aud=_aud(ex=0.20, nm=0.20))["G-d"]["pass"])        # <= tau
        self.assertFalse(self.g(aud=_aud(nm=0.21))["G-d"]["pass"])
        self.assertFalse(self.g(aud=_aud(ex=0.21))["G-d"]["pass"])

    def test_descriptive_masking_not_established(self):
        g = self.g(mr="descriptive")
        self.assertEqual(g["verdict"], "not_established")
        self.assertTrue(g["all_four_pass"])
        self.assertEqual(self.g(aud=_aud(nm=0.5), mr="descriptive")["verdict"], "not_visually_grounded")
        # a descriptive failure alone does not make the model 'not grounded' confirmatorily
        self.assertEqual(self.g(occ=_occ(re=0.0, re_lo=-0.1), mr="descriptive")["verdict"], "not_established")

    def test_not_evaluable(self):
        occ = _occ()
        occ["re"] = {"point": float("nan"), "n_units": 0}
        g = self.g(occ=occ)
        self.assertIsNone(g["G-a"]["pass"])
        self.assertEqual(g["verdict"], "not_established")


class TestStrata(unittest.TestCase):
    def setUp(self):
        self.s = all_strata()

    def names(self, m, k):
        return {x.name: x for x in self.s[m][k]}

    def test_clean_models(self):
        for m in ("llava-rad", "chexone", "unirg"):
            a, k = self.names(m, "audit"), self.names(m, "masking")
            self.assertEqual(len(a["all"].study_ids), 40)
            self.assertEqual(len(k["all"].study_ids), 20)
            self.assertTrue(a["all"].primary and a["all"].role == "confirmatory")

    def test_maira2(self):
        a, k = self.names("maira2", "audit"), self.names("maira2", "masking")
        # study 0 is in the MS-CXR train fold; its patient also has study 1
        self.assertEqual(a["outside_mscxr_train"].study_ids, frozenset(STUDIES[1:]))
        self.assertEqual(a["patient_disjoint_mscxr_train"].study_ids, frozenset(STUDIES[2:]))
        self.assertEqual(a["mscxr_train_fold"].study_ids, frozenset(STUDIES[:1]))
        self.assertEqual(a["outside_mscxr_train"].role, "confirmatory")
        self.assertEqual(a["patient_disjoint_mscxr_train"].role, "sensitivity")
        self.assertEqual(k["outside_mscxr_train"].study_ids, frozenset(MASK[1:]))
        self.assertTrue(k["outside_mscxr_train"].primary)
        self.assertEqual({x.role for x in k.values()}, {"descriptive"})
        self.assertFalse(k["outside_mscxr_train"].study_ids & k["mscxr_train_fold"].study_ids)   # never pooled

    def test_medgemma(self):
        a, k = self.names("medgemma", "audit"), self.names("medgemma", "masking")
        out = frozenset(s for s in STUDIES if SUBJ[s] != SUBJ[STUDIES[4]])          # patient-level exclusion
        self.assertEqual(a["outside_imagenome_train"].study_ids, out)
        self.assertEqual(len(out), 38)
        self.assertEqual(a["findings_present"].study_ids, frozenset(STUDIES[:30]))
        self.assertEqual(a["all"].role, "sensitivity")
        self.assertEqual(k["outside_imagenome_train"].study_ids, frozenset(MASK) & out)
        self.assertEqual({x.role for x in k.values()}, {"descriptive"})
        no_fp = M.build_strata(audit_df(), MASK, pd.DataFrame(columns=["dicom_id", "subject_id", "study_id", "fold"]),
                               set())
        self.assertNotIn("findings_present", {x.name for x in no_fp["medgemma"]["audit"]})

    def test_expected_count_flag(self):
        d = self.names("maira2", "audit")["outside_mscxr_train"].describe()
        self.assertEqual(d["n_expected"], 883)
        self.assertFalse(d["matches_expected"])

    def test_loaders(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "mscxr.csv"
            pd.DataFrame({"dicom_id": ["a", "a", "b"], "category_name": ["Edema", "Edema", "Pneumonia"],
                          "label_text": ["x", "y", "z"],
                          "path": ["files/p10/p10000001/s50000001/a.jpg", "files/p10/p10000001/s50000001/a.jpg",
                                   "files/p11/p11000002/s51000002/b.jpg"],
                          "x": 0, "y": 0, "w": 1, "h": 1, "image_width": 1, "image_height": 1,
                          "split": ["train", "train", "val"]}).to_csv(p, index=False)
            f = M.load_mscxr_folds(p)
            self.assertEqual(len(f), 2)
            self.assertEqual(M.mscxr_train_fold_studies(f), {"50000001"})
            self.assertEqual(M.mscxr_train_fold_subjects(f), {"10000001"})
            pd.DataFrame({"Unnamed": [0], "subject_id": ["10000009"], "study_id": ["5"], "dicom_id": ["d"],
                          "path": ["p"], "ViewPosition": ["PA"]}).to_csv(Path(t) / "train.csv", index=False)
            self.assertEqual(M.load_imagenome_train_subjects(t), {"10000009"})

    def test_masking_must_be_audit(self):
        with self.assertRaises(ValueError):
            M.build_strata(audit_df(), ["99"], pd.DataFrame(columns=["dicom_id", "subject_id", "study_id", "fold"]),
                           set())


class TestInputs(unittest.TestCase):
    def test_ids_normalised_and_aliases(self):
        self.assertEqual(M._id("s50000001"), "50000001")
        self.assertEqual(M._id(50000001.0), "50000001")
        self.assertEqual(M.canonical_model("MAI2"), "maira2")
        with self.assertRaises(ValueError):
            M.canonical_model("G-ENC")

    def test_duplicate_rows_rejected(self):
        rows = model_rows()
        with self.assertRaises(ValueError):
            M.parse_labels(pd.DataFrame(rows + rows[:1]))

    def test_bad_codes_rejected(self):
        r = model_rows()[:1]
        r[0]["Edema"] = 7
        with self.assertRaises(ValueError):
            M.parse_labels(pd.DataFrame(r))

    def test_ifp_needs_finding(self):
        r = [row("unirg", "IFP", STUDIES[0], vec())]
        with self.assertRaises(ValueError):
            M.parse_labels(pd.DataFrame(r))


if __name__ == "__main__":
    unittest.main()
