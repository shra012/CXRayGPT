"""Experiment 3 orchestration (scripts/run_experiment3.py) and condition manifests (xraybench.exp3_design).

CPU only, synthetic inputs; the dry-run test only reads the repository read-only (nothing is run,
nothing is written outside a temp dir)."""
import contextlib
import csv
import fcntl
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from xraybench import exp3_design as d3

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


import run_experiment3 as X  # noqa: E402
SEEDS = d3.SEEDS


def synthetic_inputs(split="val", with_e2e=True):
    ids = [f"s{i}" for i in range(8)]
    audit = pd.DataFrame({"study_id": ids, "subject_id": [f"p{i // 2}" for i in range(8)], "stratum": "common",
                          "source": "val_selection_subset", "c0r": [1, 0] * 4, "g3_identity": [1, 1] + [0] * 6,
                          "self_donor": [1] + [0] * 7, "synthetic_box": [0, 1] + [0] * 6, "mscxr": [1, 0] * 4})
    audit.loc[7, "source"] = "val_fill"
    labels = {s: {sid: (["Cardiomegaly"] if k % 2 else ["Atelectasis", "Edema"]) for k, sid in enumerate(ids + ["d1"])}
              for s in SEEDS}
    occl = {}
    for sid in ids:
        for region in ("OR", "OI"):
            for fill in ("mean", "blur"):
                occl[(sid, "Cardiomegaly", region, fill)] = d3.pert_key("occlusion", sid, "Cardiomegaly", region, fill)
    occl[("s1", "synthetic", "OR", "mean")] = d3.pert_key("occlusion", "s1", "synthetic", "OR", "mean")
    occl[("s1", "synthetic", "OI", "mean")] = d3.pert_key("occlusion", "s1", "synthetic", "OI", "mean")
    e2e = None
    if with_e2e:
        keys = ["B"] + [d3.pert_key("noise", s) for s in ids] + list(occl.values())
        e2e = {s: {k: ["Lung Opacity"] for k in keys} for s in SEEDS}
    return d3.ConditionInputs(split=split, audit=audit, prompt_labels=labels,
                              donors_S={sid: ids[(i + 2) % 8] for i, sid in enumerate(ids)},
                              donors_SW={sid: ("d1" if i % 2 else None) for i, sid in enumerate(ids)},
                              fp={"s0": ("Pleural Effusion", 1), "s3": ("Edema", 0)}, fn={"s0": "Edema"},
                              cor={"s1": "Pneumonia"}, occlusion_keys=occl, e2e_labels=e2e, fill_c0=["s7"],
                              occlusion_levels={(s, "Cardiomegaly"): ("2" if i % 2 else "1") for i, s in enumerate(ids)},
                              occlusion_diffs={(s, "Cardiomegaly"): float(i) for i, s in enumerate(ids)})


class ConditionFrameTests(unittest.TestCase):
    def test_g1_val_rows(self):
        df = d3.build_condition_frame("G1", SEEDS[0], synthetic_inputs())
        by = df.groupby("condition").size().to_dict()
        self.assertEqual(by["C0r"], 4)
        for c in ("B", "B-e2e", "N", "N-e2e", "S", "LO", "IO", "NONE", "PS"):
            self.assertEqual(by[c], 8, c)
        self.assertEqual(by["FP"], 2)
        self.assertEqual(by["FN"], 1)
        self.assertEqual(by["COR"], 1)
        self.assertEqual(by["SW"], 4)
        self.assertEqual(by["S-self"], 1)
        self.assertEqual(by["C0"], 1)                               # the val fill study
        self.assertEqual(by["SYN-OR"], 1)
        self.assertNotIn("OR", by)                                  # MS-CXR occlusion is test-only
        r = df.set_index("row_key")
        self.assertEqual(json.loads(r.loc["FP|s0", "labels_json"]), ["Atelectasis", "Edema", "Pleural Effusion"])
        self.assertEqual(int(r.loc["FP|s0", "explicit_negation"]), 1)
        self.assertEqual(json.loads(r.loc["FN|s0", "labels_json"]), ["Atelectasis"])
        self.assertEqual(json.loads(r.loc["NONE|s0", "labels_json"]), [])
        self.assertEqual(r.loc["LO|s0", "template"], "label_only")
        self.assertEqual(r.loc["LO|s0", "image_source"], "none")
        self.assertEqual(r.loc["IO|s0", "template"], "label_free")
        self.assertEqual(r.loc["IO|s0", "labels_json"], "null")
        self.assertEqual(r.loc["S|s0", "image_source"], "orig:s2")
        self.assertEqual(json.loads(r.loc["S|s0", "labels_json"]), ["Atelectasis", "Edema"])      # own prompt
        self.assertEqual(json.loads(r.loc["PS|s0", "labels_json"]), ["Atelectasis", "Edema"])     # donor s2's prompt
        self.assertEqual(json.loads(r.loc["PS|s1", "labels_json"]), ["Cardiomegaly"])
        self.assertEqual(r.loc["PS|s1", "image_source"], "orig:s1")
        self.assertEqual(r.loc["B|s0", "image_source"], "pert:B")
        self.assertEqual(json.loads(r.loc["B-e2e|s0", "labels_json"]), ["Lung Opacity"])
        self.assertEqual(r.loc["N|s0", "pert_key"], "noise|s0")
        self.assertEqual(r.loc["S-self|s0", "image_source"], "orig:s0")
        self.assertTrue((df["template"] != "").all())
        self.assertFalse(df["row_key"].duplicated().any())

    def test_identical_units_across_seeds_and_models(self):
        ci = synthetic_inputs()
        k1 = set(d3.build_condition_frame("G1", SEEDS[0], ci).query("condition == 'FP'")["row_key"])
        k2 = set(d3.build_condition_frame("G1", SEEDS[2], ci).query("condition == 'FP'")["row_key"])
        k3 = set(d3.build_condition_frame("G3", SEEDS[1], ci).query("condition == 'FP'")["row_key"])
        self.assertEqual(k1, k2)
        self.assertEqual(k1, k3)

    def test_label_free_and_label_only_models(self):
        ci = synthetic_inputs()
        g2 = d3.build_condition_frame("G2", SEEDS[0], ci)
        self.assertTrue((g2["labels_json"] == "null").all())
        self.assertEqual(set(g2["condition"]), {"C0r", "B", "N", "S", "SW", "C0"})
        g3 = d3.build_condition_frame("G3", SEEDS[0], ci)
        self.assertEqual(set(g3.loc[g3["condition"] != "G3-ID", "image_source"]), {"none"})
        self.assertEqual(set(g3.loc[g3["condition"] == "G3-ID", "image_source"]), {"pert:B"})
        self.assertEqual(set(g3["template"]), {"label_only"})
        g4 = d3.build_condition_frame("G4", SEEDS[0], ci)
        self.assertEqual(set(g4["condition"]), {"C0r", "S", "NONE", "FP", "FN", "C0"})

    def test_test_split_occlusion_rows(self):
        ci = synthetic_inputs("test")
        g1 = d3.build_condition_frame("G1", SEEDS[0], ci)
        by = g1.groupby("condition").size().to_dict()
        for c in ("OR", "OI", "OR-e2e", "OI-e2e", "OR-blur", "OI-blur"):
            self.assertEqual(by[c], 4, c)                            # the 4 mscxr-flagged studies
        self.assertNotIn("S-self", by)
        self.assertNotIn("SYN-OR", by)
        r = g1.set_index("row_key")
        self.assertEqual(r.loc["OR-blur|s0|Cardiomegaly", "pert_key"], "occlusion|s0|Cardiomegaly|OR|blur")
        self.assertEqual(r.loc["OI|s0|Cardiomegaly", "oi_level"], "1")       # A-E3-1 level carried on both rows
        self.assertEqual(r.loc["OR|s0|Cardiomegaly", "oi_level"], "1")
        self.assertEqual(r.loc["OI|s2|Cardiomegaly", "oi_intensity_diff"], 2.0)
        self.assertTrue(g1.loc[~g1["condition"].str.startswith("O"), "oi_level"].isna().all())
        g3 = d3.build_condition_frame("G3", SEEDS[0], ci)
        self.assertEqual(set(g3.loc[g3["condition"].str.startswith("O"), "condition"]), {"OR-e2e", "OI-e2e"})

    def test_missing_e2e(self):
        with self.assertRaises(KeyError):
            d3.build_condition_frame("G1", SEEDS[0], synthetic_inputs(with_e2e=False))
        df = d3.build_condition_frame("G1", SEEDS[0], synthetic_inputs(with_e2e=False), allow_missing_e2e=True)
        self.assertEqual(df.loc[df["condition"] == "B-e2e", "labels_json"].unique().tolist(), ["null"])

    def test_injection_tables(self):
        import numpy as np

        from xraybench import LABELS

        n = 50
        rng = np.random.default_rng(0)
        ids = [f"x{i}" for i in range(n)]
        cb = rng.choice([0, 1, 2, 3], size=(n, 14), p=[0.5, 0.2, 0.25, 0.05])
        uz = (cb == 1).astype(int)
        raw = np.where(cb == 1, 1.0, np.where(cb == 2, 0.0, np.nan))
        p = rng.random((n, 14)) * 0.4
        thr = np.full(14, 0.3)
        seed_labels = [{s: [LABELS[j] for j in range(14) if cb[i, j] == 1 and rng.random() < 0.7]
                        for i, s in enumerate(ids)} for _ in SEEDS]
        fp, fn, cor, summ = d3.injection_tables(ids, cb, uz, raw, p, thr, seed_labels)
        self.assertEqual(summ["fp"]["n"], len(fp))
        for s, (lab, neg) in fp.items():
            i, j = ids.index(s), LABELS.index(lab)
            self.assertNotIn(cb[i, j], (1, 3))
            self.assertLess(p[i, j], 0.3)
            self.assertTrue(all(lab not in sl[s] for sl in seed_labels))
            self.assertEqual(neg, int(raw[i, j] == 0))
        for s, lab in fn.items():
            self.assertTrue(all(lab in sl[s] for sl in seed_labels))
        for s, lab in cor.items():
            self.assertTrue(all(lab not in sl[s] for sl in seed_labels))
            self.assertEqual(cb[ids.index(s), LABELS.index(lab)], 1)


class SafetyTests(unittest.TestCase):
    def test_exp2_lock_detection_and_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d)
            self.assertIsNone(X.exp2_queue_busy(logs))
            (logs / "phase4_queue.lock").write_text("")
            self.assertIsNone(X.exp2_queue_busy(logs))               # file exists but nobody holds it
            with open(logs / "phase4_queue.lock", "w") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(X.exp2_queue_busy(logs), "phase4_queue.lock")
        saved = X.exp2_queue_busy
        try:
            X.exp2_queue_busy = lambda logs=None: "phase4_queue.lock"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(X.main(["run", "--phase", "val"]), 75)
            self.assertIn("phase4_queue.lock", err.getvalue())
        finally:
            X.exp2_queue_busy = saved

    def _g_access(self, d: Path, planned=53, logged=53, passed=True, log_rows=53):
        from xraybench.evaluate import TEST_LOG_FIELDS

        rec = d / "G_ACCESS.json"
        rec.write_text(json.dumps({"gate": "G-ACCESS", "passed": passed, "planned": planned, "logged": logged}))
        log = d / "test_access_log.csv"
        with open(log, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(TEST_LOG_FIELDS))
            w.writeheader()
            for i in range(log_rows):
                w.writerow({"access_id": str(i), "experiment": "experiment2", "split": "test"})
        return rec, log

    def test_g_access_record(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertFalse(X.g_access_status(d / "missing.json", d / "log.csv")[0])
            rec, log = self._g_access(d)
            self.assertEqual(X.g_access_status(rec, log), (True, "ok"))
            rec, log = self._g_access(d, passed=False)
            self.assertFalse(X.g_access_status(rec, log)[0])
            rec, log = self._g_access(d, log_rows=54)
            self.assertFalse(X.g_access_status(rec, log)[0])
            rec, log = self._g_access(d, planned=52, logged=52, log_rows=52)
            self.assertFalse(X.g_access_status(rec, log)[0])

    def test_test_preconditions(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rec, log = self._g_access(d)
            fz, mdd = d / "ANALYSIS_FREEZE.json", d / "mdd.json"
            kw = dict(g_access=rec, freeze=fz, mdd=mdd, log_path=log)
            self.assertEqual(len(X.test_preconditions(False, None, **kw)), 4)
            fz.write_text("{}")
            mdd.write_text("{}")
            self.assertEqual(X.test_preconditions(True, "Exp 3 confirmatory audit", **kw), [])
            self.assertEqual(len(X.test_preconditions(True, "  ", **kw)), 1)
        # real repository: G-ACCESS has not passed, so every test-split step is refused
        saved = X.exp2_queue_busy
        try:
            X.exp2_queue_busy = lambda logs=None: None
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):
                    X.main(["run", "--phase", "test", "--test-run", "--reason", "x"])
            for cmd in ("build-base", "build-final", "metrics"):
                with self.assertRaises(SystemExit):
                    X.main([cmd, "--split", "test", "--test-run", "--reason", "x"])
                with self.assertRaises(SystemExit):
                    X.main([cmd, "--split", "val", "--test-run"])
        finally:
            X.exp2_queue_busy = saved

    def test_test_access_plan(self):
        plan = X.test_access_plan()
        self.assertEqual(len(plan), X.PLANNED_TEST_ACCESSES)
        self.assertEqual(len(plan), 26)
        kinds = pd.Series([p["kind"] for p in plan]).value_counts().to_dict()
        self.assertEqual(kinds, {"generation": 15, "inference": 9, "cache": 1, "evaluation": 1})
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(X.main(["test-plan"]), 0)
        self.assertIn("planned: 26", out.getvalue())


class PlanTests(unittest.TestCase):
    def test_estimate_within_ceiling(self):
        saved = X.E3R
        with tempfile.TemporaryDirectory() as d:
            X.E3R = Path(d)
            try:
                el = {"n": 500, "eligible_fp": 480, "eligible_fn": 190, "eligible_cor": 180, "eligible_sw": 470}
                est = X.estimate(el)
                self.assertTrue(est["within_ceiling"]["expected"])
                self.assertGreater(est["total_gpu_h"]["upper"]["central"], est["total_gpu_h"]["expected"]["central"])
                val = est["splits"]["val"]["upper"]["rows_per_model_seed"]
                # G1 val per seed: C0r 100 + 13 x 500 + S-self 20 + SYN 2 x 50 + 1 fill C0
                self.assertEqual(val["G1"][SEEDS[0]], 100 + 13 * 500 + 20 + 100 + 1)
                test = est["splits"]["test"]["upper"]["rows_per_model_seed"]
                self.assertEqual(test["G1"][SEEDS[0]], 200 + 13 * 1000 + 6 * d3.PLANNING_OCCLUSION_PAIRS)
                self.assertEqual(test["G3"][SEEDS[0]], 200 + 7 * 1000 + 2 * d3.PLANNING_OCCLUSION_PAIRS)
            finally:
                X.E3R = saved

    def test_dry_run_full_plan(self):
        saved = (X.eligibility_from_val, X.exp2_queue_busy)
        try:
            X.eligibility_from_val = lambda: {"n": 500, "eligible_fp": 480, "eligible_fn": 190, "eligible_cor": 180,
                                              "eligible_sw": 470}
            X.exp2_queue_busy = lambda logs=None: None
            for phase, n_jobs in (("val", 1 + 1 + 1 + 10 + 1 + 15 + 15 + 15 + 2), ("test", 1 + 1 + 9 + 1 + 15 + 15 + 15 + 1)):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(X.main(["run", "--phase", phase, "--dry-run"]), 0)
                text = out.getvalue()
                self.assertIn(f"[{phase}] jobs: {n_jobs}", text)
                self.assertIn("GPU-h", text)
                if phase == "test":
                    self.assertIn("planned: 26", text)
                    self.assertIn("test preconditions", text)
                self.assertNotIn("generated_report", text)
        finally:
            X.eligibility_from_val, X.exp2_queue_busy = saved


if __name__ == "__main__":
    unittest.main()
