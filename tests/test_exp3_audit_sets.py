"""Experiment 3 audit sets (xraybench.exp3_design sampling + scripts/make_experiment3_audit_sets.py).

Synthetic cohorts only (no MIMIC data), CPU."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from xraybench import LABEL_COLUMNS, LABELS
from xraybench import exp3_design as d3

REPO = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("make_exp3_audit", REPO / "scripts" / "make_experiment3_audit_sets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _vec(stratum, rng):
    y = np.zeros(14, int)
    rare = [LABELS.index(n) for n in ("Fracture", "Pneumothorax", "Lung Lesion")]
    common = [LABELS.index(n) for n in ("Edema", "Atelectasis", "Cardiomegaly", "Pleural Effusion", "Consolidation")]
    if stratum == "rare":
        y[rng.choice(rare)] = 1
    elif stratum == "multi":
        y[rng.choice(common, 3, replace=False)] = 1
    elif stratum == "common":
        y[rng.choice(common, int(rng.integers(1, 3)), replace=False)] = 1
    elif stratum == "normal":
        y[LABELS.index("No Finding")] = 1
    elif rng.random() < 0.5:
        y[LABELS.index("Support Devices")] = 1
    return y


def synthetic_manifest(n_val_pat=900, n_test_pat=450, per=4, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    k = 0
    probs = [0.2, 0.2, 0.25, 0.25, 0.1]
    for split, n in (("val", n_val_pat), ("test", n_test_pat), ("train", 5)):
        for p in range(n):
            subj = f"{split}{p:05d}"
            for _ in range(per):
                s = rng.choice(d3.STRATA, p=probs)
                r = {"subject_id": subj, "study_id": f"9{k:07d}", "dicom_id": f"d{k}", "split": split}
                r.update(dict(zip(LABEL_COLUMNS, _vec(s, rng))))
                rows.append(r)
                k += 1
    return pd.DataFrame(rows)


class StrataTests(unittest.TestCase):
    def test_rules_in_order(self):
        Y = np.zeros((6, 14), int)
        Y[0, LABELS.index("Fracture")] = 1
        Y[0, LABELS.index("Edema")] = 1                 # rare wins over common
        for n in ("Edema", "Atelectasis", "Consolidation"):
            Y[1, LABELS.index(n)] = 1                   # multi
        Y[2, LABELS.index("Edema")] = 1                 # common
        Y[2, LABELS.index("Support Devices")] = 1
        Y[3, LABELS.index("No Finding")] = 1            # normal
        Y[4, LABELS.index("Support Devices")] = 1       # other (support devices only)
        # row 5 all blank -> other
        self.assertEqual(list(d3.strata_of(Y)), ["rare", "multi", "common", "normal", "other", "other"])


class SamplingTests(unittest.TestCase):
    def setUp(self):
        f = synthetic_manifest()
        f["stratum"] = d3.strata_of(f[list(LABEL_COLUMNS)].to_numpy())
        self.f = f
        val = f[f["split"] == "val"]
        pats = sorted(val["subject_id"].unique())
        self.sub = val[val["subject_id"].isin(pats[:300])]
        self.rest = val[~val["subject_id"].isin(pats[:300])]

    def test_val_one_per_patient_and_quotas(self):
        a = d3.sample_val(self.sub, self.rest)
        self.assertEqual(len(a), 500)
        self.assertTrue(a["subject_id"].is_unique)
        self.assertEqual(a["stratum"].value_counts().to_dict(), d3.VAL_QUOTA)
        st = dict(zip(self.f["study_id"], self.f["stratum"]))
        self.assertTrue(all(st[s] == g for s, g in zip(a["study_id"], a["stratum"])))
        # 300 subset patients cannot cover 500 -> fill from the rest
        self.assertGreater(int((a["source"] == "val_fill").sum()), 0)
        self.assertTrue(a.loc[a["source"] == "val_fill", "subject_id"].isin(set(self.rest["subject_id"])).all())

    def test_val_deterministic_and_order_invariant(self):
        a = d3.sample_val(self.sub, self.rest).sort_values("study_id").reset_index(drop=True)
        b = d3.sample_val(self.sub.sample(frac=1, random_state=4), self.rest.sample(frac=1, random_state=5))
        pd.testing.assert_frame_equal(a, b.sort_values("study_id").reset_index(drop=True))
        c = d3.sample_val(self.sub, self.rest, seed=1)
        self.assertNotEqual(set(a["study_id"]), set(c["study_id"]))

    def test_val_short_raises(self):
        with self.assertRaises(ValueError):
            d3.sample_val(self.sub.iloc[:50], self.rest.iloc[:50])

    def test_test_includes_mscxr_and_spreads_over_patients(self):
        test = self.f[self.f["split"] == "test"]
        ms = test.groupby("stratum").head(10)["study_id"].tolist()
        a = d3.sample_test(test, ms)
        self.assertEqual(len(a), 1000)
        self.assertEqual(a["stratum"].value_counts().to_dict(), d3.TEST_QUOTA)
        self.assertTrue(set(ms) <= set(a["study_id"]))
        self.assertEqual(int(a["mscxr"].sum()), len(ms))
        self.assertTrue(a["study_id"].is_unique)
        # round rule: inside a stratum, picks per patient differ by at most 1 among patients that still had studies
        for s in d3.STRATA:
            per = a[a["stratum"] == s].groupby("subject_id").size()
            avail = test[test["stratum"] == s].groupby("subject_id").size()
            full = per[per < avail.loc[per.index]]
            if len(full):
                self.assertLessEqual(full.max() - full.min(), 1 + 1)   # MS-CXR picks may add one round
        b = d3.sample_test(test.sample(frac=1, random_state=2), list(reversed(ms)))
        self.assertEqual(set(a["study_id"]), set(b["study_id"]))

    def test_test_errors(self):
        test = self.f[self.f["split"] == "test"]
        with self.assertRaises(ValueError):
            d3.sample_test(test, ["not-a-test-study"])
        ms = test[test["stratum"] == "other"]["study_id"].tolist()
        with self.assertRaises(ValueError):          # more MS-CXR studies than the stratum quota
            d3.sample_test(test, ms, quotas={**d3.TEST_QUOTA, "other": 5})

    def test_nested_flag_proportional(self):
        a = d3.sample_val(self.sub, self.rest)
        flag = d3.nested_flag(a, 100, "c0r")
        self.assertEqual(int(flag.sum()), 100)
        got = a[flag == 1]["stratum"].value_counts().to_dict()
        self.assertEqual(got, {"rare": 25, "multi": 20, "common": 25, "normal": 20, "other": 10})
        self.assertEqual(d3.largest_remainder({"a": 1, "b": 1, "c": 1}, 2), {"a": 1, "b": 1, "c": 0})


class ScriptTests(unittest.TestCase):
    def test_cli_end_to_end(self):
        mod = _load_script()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            f = synthetic_manifest()
            man = d / "manifest.csv"
            f.to_csv(man, index=False)
            msha = hashlib.sha256(man.read_bytes()).hexdigest()
            val = f[f["split"] == "val"]
            pats = sorted(val["subject_id"].unique())[:700]
            sub = val[val["subject_id"].isin(pats)][["study_id", "subject_id"]]
            subp = d / "val_selection_subset.csv"
            sub.to_csv(subp, index=False)
            (d / "checksums.sha256").write_text(f"{hashlib.sha256(subp.read_bytes()).hexdigest()}  {subp.name}\n")
            test = f[f["split"] == "test"]
            ms = test.groupby("subject_id").head(1).iloc[:164]
            msp = d / "ms.csv"
            pd.DataFrame({"dicom_id": list(ms["dicom_id"]) + ["heldout1", "heldout2"], "category_name": "x",
                          "label_text": "synthetic phrase"}).to_csv(msp, index=False)
            out = d / "out"
            argv = ["--manifest", str(man), "--manifest-sha256", msha, "--val-subset", str(subp), "--subset-checksums",
                    str(d / "checksums.sha256"), "--mscxr-csv", str(msp), "--out-dir", str(out),
                    "--skip-design-count-check"]
            self.assertEqual(mod.main(argv), 0)
            av = pd.read_csv(out / "audit_val.csv", dtype=str)
            at = pd.read_csv(out / "audit_test.csv", dtype=str)
            self.assertEqual(len(av), 500)
            self.assertEqual(len(at), 1000)
            self.assertEqual(int(at["mscxr"].astype(int).sum()), 164)
            self.assertEqual(int(av["c0r"].astype(int).sum()), 100)
            self.assertEqual(int(at["c0r"].astype(int).sum()), 200)
            summ = json.loads((out / "audit_sets_summary.json").read_text())
            self.assertTrue(summ["checks"]["all_pass"])
            self.assertEqual(summ["inputs"]["mscxr_csv"]["columns_read"], ["dicom_id"])
            lines = dict(reversed(line.split("  ")) for line in (out / "checksums.sha256").read_text().splitlines())
            self.assertEqual(lines["audit_val.csv"], hashlib.sha256((out / "audit_val.csv").read_bytes()).hexdigest())
            # rerun reproduces byte-identical files; a changed seed refuses to overwrite
            before = (out / "audit_test.csv").read_bytes()
            self.assertEqual(mod.main(argv), 0)
            self.assertEqual((out / "audit_test.csv").read_bytes(), before)
            with self.assertRaises(SystemExit):
                mod.main(argv + ["--seed", "1"])


if __name__ == "__main__":
    unittest.main()
