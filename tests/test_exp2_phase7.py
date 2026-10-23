"""Experiment 2 Phase 7 executor: plan equality with the freeze, no-retry queue, the one-access analyses,
classifier test inference and C4-lab test labels. Synthetic data only (no MIMIC data, CPU)."""
import contextlib
import copy
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts", REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import exp2_pipeline as P  # noqa: E402
import xraybench  # noqa: E402
from xraybench import evaluate as E  # noqa: E402

try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False

LOG_FIELDS = E.TEST_LOG_FIELDS


def log_rows(path: Path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ======================================================================= plan equality
class PlanEqualityTests(unittest.TestCase):
    def setUp(self):
        self.ctx = P.Ctx({}, P.DEFAULT_REDUCTIONS)
        self.fz = P._freeze()
        self.jobs = P.phase7_all_jobs(self.ctx)

    def test_executor_equals_frozen_list(self):
        ex = P.executor_access_list(self.jobs)
        self.assertEqual(P.compare_access_lists(ex, self.fz["planned_test_accesses"]), [])
        self.assertEqual(len(ex), 53)
        self.assertEqual(P.kind_counts(ex), {"cache": 1, "labels": 3, "cls_inference": 24, "generation": 23,
                                             "evaluation": 2})
        self.assertEqual([int(a["n"]) for a in ex], list(range(1, 54)))

    def test_every_access_job_is_guarded_with_its_number(self):
        for j in self.jobs:
            if not j.access:
                self.assertNotIn("--test-run", j.argv, j.id)          # scoring / merge jobs never pass the guard
                continue
            self.assertIn("--test-run", j.argv)
            reason = j.argv[j.argv.index("--reason") + 1]
            self.assertTrue(reason.startswith(f"Exp2 Phase 7 planned access {j.access['n']}/53"), reason)
            self.assertIn("test", j.argv[j.argv.index("--split") + 1])

    def test_frozen_choices_are_used(self):
        by_id = {j.id: j for j in self.jobs}
        g5 = [j for j in self.jobs if j.id.startswith("p7_gen_G5")]
        self.assertEqual(len(g5), 3)
        for j in g5:
            a = j.argv
            self.assertEqual(a[a.index("--batch-size") + 1], "8")                      # P13
            self.assertEqual(a[a.index("--rag-top-k") + 1], str(self.fz["rag"]["top_k"]))
            self.assertEqual(a[a.index("--rag-chunking") + 1], self.fz["rag"]["chunking"])
        for v in P.GENERATORS:
            for s in P.SEEDS:
                e = self.fz["selected_checkpoints"]["generators"][v][str(s)]
                j = by_id[f"p7_gen_{v}_seed{s}_test_{e['chosen']}"]
                self.assertEqual(j.argv[j.argv.index("--run-dir") + 1], e["run_dir"])
                self.assertEqual("--labels-dir" in j.argv, v in P.INJECTED)
        for row in ("G1-cls", "G4-cls"):
            for s in P.SEEDS:
                e = self.fz["selected_checkpoints"]["classifiers"][row][str(s)]
                a = by_id[f"p7_cls_{row}_seed{s}"].argv
                self.assertEqual(a[a.index("--checkpoint") + 1], e["chosen"])
                self.assertEqual(a[a.index("--expect-checkpoint-sha256") + 1], e["checkpoint_sha256"])
        greens = [j for j in self.jobs if j.id.startswith("p7_green_")]
        self.assertEqual(len(greens), 6)                                                 # G1 and G0b x 3 seeds
        self.assertTrue(all(j.argv[j.argv.index("--precision") + 1] == "4bit" for j in greens))
        ext = by_id["p7_gen_EXT_test"].argv
        self.assertNotIn("--batch-size", ext)                                            # P5: batch 1 default
        self.assertEqual(sum(1 for j in self.jobs if j.id.startswith("p7_chexbert_")), 2 + 23)
        self.assertEqual(sum(1 for j in self.jobs if j.id.startswith("p7_radgraph_")), 1 + 23)

    def test_mutations_are_detected(self):
        frozen = self.fz["planned_test_accesses"]
        ex = P.executor_access_list(self.jobs)
        self.assertTrue(P.compare_access_lists(ex, frozen[:-1]))
        swapped = copy.deepcopy(frozen)
        swapped[4]["seed"], swapped[5]["seed"] = swapped[5]["seed"], swapped[4]["seed"]
        self.assertTrue(P.compare_access_lists(ex, swapped))
        renamed = copy.deepcopy(frozen)
        renamed[30]["model"] = "G9"
        self.assertTrue(P.compare_access_lists(ex, renamed))
        self.assertTrue(P.compare_access_lists(ex + [dict(ex[-1], n="54")], frozen))

    def test_precheck_refuses_a_changed_freeze(self):
        bad = copy.deepcopy(self.fz)
        bad["planned_test_accesses"] = bad["planned_test_accesses"][:-1]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(P, "_freeze", return_value=bad), \
                mock.patch.object(P, "P7_PRECHECK", Path(d) / "pre.json"):
            pre = P.phase7_precheck(self.ctx, require_preflight=False, log_path=Path(d) / "log.csv",
                                    hash_checkpoints=False)
            self.assertFalse(pre["passed"])
            self.assertFalse(pre["access_lists_equal"])
            args = SimpleNamespace(dry_run=False, resume_approved=None, rerun_access=[])
            err = io.StringIO()
            with contextlib.redirect_stderr(err), mock.patch.object(P, "phase7_precheck", return_value=pre):
                rc = P.run_phase7_test(self.ctx, args, logs=Path(d) / "logs", log_path=Path(d) / "log.csv")
            self.assertEqual(rc, 2)
            self.assertIn("REFUSED", err.getvalue())
            self.assertFalse((Path(d) / "logs" / "phase7_test_queue.status").exists())   # nothing started

    def test_precheck_refuses_a_nonempty_log(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "log.csv"
            E.guard_split_access("test", True, "earlier", experiment="experiment2", log_path=log)
            pre = P.phase7_precheck(self.ctx, require_preflight=False, log_path=log, hash_checkpoints=False)
            self.assertTrue(any("already holds 1 experiment2" in p for p in pre["problems"]))

    def test_specs_reference_frozen_values(self):
        cls, rep = P.build_specs("test", self.fz)
        self.assertEqual((cls["primary"]["a"], cls["primary"]["b"], cls["primary"]["alpha"]), ("C1", "G1-cls", 0.025))
        self.assertEqual((rep["primary"]["a"], rep["primary"]["b"], rep["primary"]["alpha"]), ("G0b", "G1", 0.025))
        self.assertEqual(len(cls["contrasts"]), 6)                                       # A17: C1-512 dropped
        self.assertEqual(len(rep["families"]["report"]), 5)
        self.assertEqual([c["id"] for c in rep["families"]["external"]], ["G1 - G0a", "G1 - EXT"])
        for row, r in cls["rows"].items():
            self.assertEqual(r["params_sha256"], self.fz["classifier_params"][row]["sha256"])
        self.assertTrue(all(c["mdd"] is not None for c in cls["contrasts"] + rep["families"]["report"]))
        self.assertEqual(set(rep["rows"]["G1"]), {"labels", "radgraph", "model_id", "seeds"})     # B2
        self.assertEqual(set(rep["green_subset"]["rows"]), {"G1", "G0b"})
        self.assertTrue(rep["green_subset"]["study_list"].endswith("green_test_subset.csv"))
        self.assertEqual(rep["rows"]["EXT"]["seeds"], [0])


# ======================================================================= no-retry queue
def _job(name, tmp, code, access_n=None):
    marker = tmp / f"{name}.done"
    argv = ["-c", f"import pathlib,sys\n{code}\npathlib.Path({str(marker)!r}).write_text('x')"]
    acc = {"n": str(access_n), "kind": "generation", "model": name, "seed": "1"} if access_n else None
    return P.Job(name, "cpu", "self", argv, [marker], name, access=acc), marker


class NoRetryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.logs = self.tmp / "logs"
        self.log = self.tmp / "access.csv"
        self.fail = self.tmp / "failure.json"
        self.ctx = P.Ctx({}, P.DEFAULT_REDUCTIONS)
        self.flag = self.tmp / "fail_now"
        self.flag.write_text("1")
        j1, self.m1 = _job("j1", self.tmp, "pass", access_n=1)
        # j2 logs its access like a real test job, then fails while the flag file exists
        j2, self.m2 = _job("j2", self.tmp,
                           f"import xraybench.evaluate as E\nE.guard_split_access('test', True, "
                           f"'Exp2 Phase 7 planned access 2/53: x', experiment='experiment2', "
                           f"log_path=pathlib.Path({str(self.log)!r}))\n"
                           f"sys.exit(1) if pathlib.Path({str(self.flag)!r}).exists() else None", access_n=2)
        j3, self.m3 = _job("j3", self.tmp, "pass", access_n=3)
        self.stages = [("s", lambda ctx: [j1, j2, j3])]

    def tearDown(self):
        self._tmp.cleanup()

    def runner(self, **kw):
        return P.Runner("phase7_test", self.ctx, False, logs=self.logs, gpu_mem=lambda: 0, phase4_busy=lambda: False,
                        no_retry=True, test_access_log=self.log, failure_path=self.fail, **kw)

    def run_quiet(self, r):
        with contextlib.redirect_stderr(io.StringIO()):
            return r.run(self.stages)

    def test_first_failure_stops_and_is_recorded(self):
        env = {"PYTHONPATH": str(REPO)}
        with mock.patch.dict("os.environ", env):
            rc = self.run_quiet(self.runner())
        self.assertEqual(rc, 1)
        self.assertTrue(self.m1.exists())
        self.assertFalse(self.m2.exists())
        self.assertFalse(self.m3.exists())                              # nothing after the failure ran
        rec = json.loads(self.fail.read_text())
        self.assertEqual((rec["job"], rec["access"]["n"], rec["access_logged_for_this_job"]), ("j2", "2", True))
        status = (self.logs / "phase7_test_queue.status").read_text()
        self.assertIn("STOPPED reason=j2_exit_1", status)
        self.assertEqual(len(log_rows(self.log)), 1)

        # a second start is refused (no automatic retry); nothing runs, nothing is logged
        self.flag.unlink()
        with mock.patch.dict("os.environ", env):
            self.assertEqual(self.run_quiet(self.runner()), 2)
        self.assertFalse(self.m2.exists())
        self.assertIn("REFUSED", (self.logs / "phase7_test_queue.status").read_text())
        self.assertEqual(len(log_rows(self.log)), 1)

        # an approved resume still never repeats the already-logged access 2 ...
        with mock.patch.dict("os.environ", env):
            self.assertEqual(self.run_quiet(self.runner(resume_approved="D-E2-test")), 1)
        self.assertFalse(self.m2.exists())
        self.assertIn("j2_access_2_already_logged", (self.logs / "phase7_test_queue.status").read_text())
        self.assertEqual(len(log_rows(self.log)), 1)
        # ... unless that access number is named explicitly; the done job j1 is skipped
        self.m1.unlink()
        self.m1.write_text("x")
        with mock.patch.dict("os.environ", env):
            self.assertEqual(self.run_quiet(self.runner(resume_approved="D-E2-test", rerun_access=[2])), 0)
        self.assertTrue(self.m2.exists() and self.m3.exists())
        self.assertEqual(len(log_rows(self.log)), 2)                     # the repeat is visible in the log
        self.assertEqual(P.logged_access_numbers(self.log), {2: 2})

    def test_cli_guards(self):
        with self.assertRaises(SystemExit):
            P.main(["run", "--phase", "phase6_scoring", "--dry-run", "--resume-approved", "x"])
        with self.assertRaises(SystemExit):
            P.main(["run", "--phase", "phase7_test", "--dry-run", "--rerun-access", "3"])


# ======================================================================= G-ACCESS reasons
class GAccessReasonTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.plan = P.test_access_plan(None)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, rows):
        log = self.d / "log.csv"
        with open(log, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in LOG_FIELDS})
        return log

    def rows(self):
        an = {"cache": "feature_cache", "labels": "inference", "cls_inference": "cls_inference",
              "generation": "generation", "evaluation": "evaluate"}
        return [{"access_id": f"a{i}", "experiment": "experiment2", "analysis": an[p["kind"]], "split": "test",
                 "reason": P._reason(p)} for i, p in enumerate(self.plan)]

    def test_exact_reasons_pass(self):
        self.assertTrue(P.verify_test_accesses(self.write(self.rows()), self.plan)["passed"])

    def test_repeated_or_missing_numbers_fail(self):
        rows = self.rows()
        rows[10]["reason"] = rows[9]["reason"]
        rec = P.verify_test_accesses(self.write(rows), self.plan)
        self.assertFalse(rec["passed"])
        self.assertTrue(any("more than once" in p for p in rec["problems"]))
        self.assertTrue(any("not logged" in p for p in rec["problems"]))
        rows = self.rows()
        rows[0]["analysis"] = "generation"
        rec = P.verify_test_accesses(self.write(rows), self.plan)
        self.assertTrue(any("does not match the planned kind" in p for p in rec["problems"]))


# ======================================================================= analyses (one access each)
def _synthetic(tmp: Path):
    from test_xraybench_stats import _labels_file, _predictions, _synthetic_manifest

    df, manifest = _synthetic_manifest(tmp)
    seeds = (20261015, 20261016, 20261017)
    common = ["--manifest", str(manifest), "--allow-manifest-mismatch", "--n-boot", "100",
              "--runs-jsonl", str(tmp / "runs.jsonl")]
    cls_rows = {}
    shifts = {"C1": 0.8, "C1-40": 0.6, "C2": 0.9, "C3": 0.1, "C4": 0.3, "C5": 0.5, "G1-cls": 0.4, "G4-cls": 0.35}
    for i, (row, sh) in enumerate(shifts.items()):
        val = _predictions(df, "val", row, seeds, tmp, shift=sh, seed=10 + i)
        test = _predictions(df, "test", row, seeds, tmp, shift=sh, seed=40 + i)
        par = tmp / f"{row}_params.json"
        with contextlib.redirect_stdout(io.StringIO()):
            assert E.main(["evaluate", "--split", "val", "--predictions", str(val), "--calibration", "temperature",
                           "--params-out", str(par), "--out", str(tmp / f"{row}_val.json"),
                           "--test-access-log", str(tmp / "unused.csv"), *common]) == 0
        cls_rows[row] = {"predictions": str(test), "params": str(par), "seeds": list(seeds)}
    test_ids = df.loc[df.split == "test", "study_id"].tolist()
    rad = pd.DataFrame({"study_id": test_ids[:60]})
    rng = np.random.default_rng(5)
    for n in xraybench.LABELS:
        rad["Airspace Opacity" if n == "Lung Opacity" else n] = rng.choice([np.nan, 0.0, 1.0, -1.0], size=60)
    rad["No Finding"] = np.nan
    rad.loc[0, "No Finding"], rad.loc[0, "Edema"] = 1.0, 1.0                     # one contradictory row
    rad.to_csv(tmp / "rad.csv", index=False)
    blank = df[df[list(xraybench.RAW_LABEL_COLUMNS)].isna().all(axis=1)]
    pd.DataFrame({"study_id": blank.study_id, "category": ["a_normal" if i % 2 else "d_other"
                                                           for i in range(len(blank))]}).to_csv(tmp / "ch.csv",
                                                                                                index=False)
    rep_rows = {}
    noise = {"G1": 0.2, "G0b": 0.4, "G2": 0.35, "G3": 0.25, "G4": 0.3, "G2+inj": 0.3, "G5": 0.4}
    from test_xraybench_report_scores import _score_file

    for i, (row, nz) in enumerate(noise.items()):
        mid = "G5_top3_sentence600" if row == "G5" else row
        tag = row.replace("+", "")
        r = {"labels": str(_labels_file(df, "test", tmp, f"lab_{tag}", model=mid, seeds=seeds, noise=nz, seed=i)),
             "radgraph": str(_score_file(df, "test", tmp, f"rg_{tag}", mid, seeds, "radgraph", seed=i)),
             "model_id": mid, "seeds": list(seeds)}
        rep_rows[row] = r
    for i, row in enumerate(("G0a", "EXT")):
        rep_rows[row] = {"labels": str(_labels_file(df, "test", tmp, f"lab_{row}", model=row, seeds=(0,), noise=0.6,
                                                    seed=30 + i)),
                         "radgraph": str(_score_file(df, "test", tmp, f"rg_{row}", row, (0,), "radgraph", seed=30 + i)),
                         "model_id": row, "seeds": [0]}
    ref = _labels_file(df, "test", tmp, "ref_test")
    ref2 = _labels_file(df, "test", tmp, "ref2_test", noise=0.1, seed=9)
    # B2: GREEN only on a patient-level subset of the test split
    pats, studies = P.green_subset_ids(df.astype({"subject_id": str, "study_id": str}), min_studies=40)
    sub = pd.DataFrame({"study_id": [int(x) for x in studies]})
    sub.to_csv(tmp / "green_sub.csv", index=False)
    import hashlib

    (tmp / "green_sub.sha256").write_text(f"{hashlib.sha256((tmp / 'green_sub.csv').read_bytes()).hexdigest()}  "
                                          "green_sub.csv\n")
    dsub = df[df.study_id.isin(sub.study_id)]
    green = {row: str(_score_file(dsub, "test", tmp, f"gr_{row}", row, seeds, "green", seed=20 + i))
             for i, row in enumerate(("G1", "G0b"))}
    green_subset = {"study_list": str(tmp / "green_sub.csv"), "checksums": str(tmp / "green_sub.sha256"),
                    "rows": green, "decision": "B2"}
    return df, manifest, common, cls_rows, rep_rows, ref, ref2, green_subset


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        (cls.df, cls.manifest, cls.common, cls.cls_rows, cls.rep_rows, cls.ref, cls.ref2,
         cls.green_subset) = _synthetic(cls.tmp)
        fz = P._freeze()
        cls_spec, rep_spec = P.build_specs("test", fz)
        cls_spec["rows"] = cls.cls_rows
        cls_spec["s1"]["radiologist_labels"] = str(cls.tmp / "rad.csv")
        cls_spec["s1"]["exclude_studies"] = [int(cls.df.loc[cls.df.split == "test", "study_id"].iloc[0])]
        cls_spec["s2b"]["characterisation"] = str(cls.tmp / "ch.csv")
        rep_spec["rows"] = cls.rep_rows
        rep_spec["ref_labels"] = str(cls.ref)
        rep_spec["ref_labels_sensitivity"] = {"report_target": str(cls.ref2)}
        rep_spec["green_subset"] = cls.green_subset
        cls.cls_out, cls.rep_out = cls.tmp / "cls_res.json", cls.tmp / "rep_res.json"
        rep_spec["joint_with"]["results"] = str(cls.cls_out)
        cls.cls_spec, cls.rep_spec = cls.tmp / "cls_spec.json", cls.tmp / "rep_spec.json"
        cls.cls_spec.write_text(json.dumps(cls_spec))
        cls.rep_spec.write_text(json.dumps(rep_spec))
        cls.log = cls.tmp / "access.csv"
        argv = ["analysis", "--split", "test", "--test-run", "--test-access-log", str(cls.log), *cls.common]
        with contextlib.redirect_stdout(io.StringIO()):
            cls.rc_cls = E.main([*argv, "--spec", str(cls.cls_spec), "--out", str(cls.cls_out), "--reason",
                                 "Exp2 Phase 7 planned access 52/53: evaluation P-cls + classification family"])
            cls.rc_rep = E.main([*argv, "--spec", str(cls.rep_spec), "--out", str(cls.rep_out), "--reason",
                                 "Exp2 Phase 7 planned access 53/53: evaluation P-rep + report + external families"])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_one_logged_access_per_analysis(self):
        self.assertEqual((self.rc_cls, self.rc_rep), (0, 0))
        rows = log_rows(self.log)
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["analysis"] for r in rows}, {"evaluate"})
        self.assertEqual([r["model_id"] for r in rows], list(P.ANALYSIS_IDS))
        self.assertEqual(sorted(P.logged_access_numbers(self.log)), [52, 53])

    def test_classification_results(self):
        res = json.loads(self.cls_out.read_text())
        r = res["results"]
        self.assertEqual(set(r["rows"]), set(self.cls_rows))
        prim = r["primary"]
        s = prim["summary"]
        di = s["decision_interval"]
        self.assertAlmostEqual(di["level"], 0.975)
        self.assertLessEqual(di["ci_low"], s["delta"]["ci_low"])                   # 97.5% interval is wider
        self.assertGreaterEqual(di["ci_high"], s["delta"]["ci_high"])
        self.assertIn(prim["decision"], ("superior", "inferior", "no significant difference",
                                         "not detectable at this sample size"))
        self.assertEqual(set(s["per_seed_delta"]), {"20261015", "20261016", "20261017"})
        self.assertEqual(set(prim["secondary_p_values"]), {"macro_auroc_14", "macro_auprc_9", "macro_f1_9",
                                                           "macro_ece_9", "macro_brier_9"})
        self.assertEqual(prim["per_label"]["auroc_9"]["m"], 9)
        fam = r["family"]
        self.assertEqual(fam["holm"]["m"], 6)
        for c in fam["contrasts"].values():
            self.assertIn(c["credit"]["status"], ("credited", "not detectable at this sample size", "not credited",
                                                  "not credited: significant decrease"))
            self.assertEqual(set(c["ablation_secondary_p_values"]), {"macro_auprc_9", "macro_ece_9"})
        self.assertIn("G1-cls - C1-40", r["primary_sensitivity_contrasts"])
        sens = r["sensitivity"]
        for k in ("youden", "u_ones", "s2a", "s2b", "s1"):
            self.assertNotIn("error", sens[k], k)
        self.assertTrue(sens["s1"]["excluded_listed_match"])
        self.assertEqual(sens["s1"]["n_studies"], 59)
        self.assertNotIn("replicates", json.dumps(res))
        # the seed-averaged primary delta equals the difference of the per-row seed-averaged points
        a = r["rows"]["C1"]["calibrated"]["metrics"]["macro_auroc_9"]["point"]
        b = r["rows"]["G1-cls"]["calibrated"]["metrics"]["macro_auroc_9"]["point"]
        self.assertAlmostEqual(s["delta"]["point"], b - a, places=10)

    def test_report_results_and_joint_families(self):
        res = json.loads(self.rep_out.read_text())
        r = res["results"]
        prim = r["primary"]
        self.assertEqual((prim["a"], prim["b"]), ("G0b", "G1"))
        self.assertEqual(prim["per_study_scores"], ["radgraph"])          # B2: GREEN only on the subset
        self.assertGreater(prim["summary"]["delta"]["point"], 0)                      # G1 has less label noise
        self.assertEqual(set(prim["secondary_p_values"]), {"chexbert_macro_f1_14", "chexbert_micro_f1_5",
                                                           "chexbert_macro_f1_5", "radgraph_f1", "green"})
        for k in ("u_ones", "reference_report_target"):
            self.assertNotIn("error", prim["sensitivity"][k])
        fams = r["families"]
        self.assertEqual(fams["report"]["holm"]["m"], 5)
        self.assertEqual(fams["external"]["holm"]["m"], 2)
        self.assertIsNone(fams["external"]["contrasts"]["G1 - EXT"]["summary"].get("per_seed_delta"))
        self.assertIn("credits no component", fams["external"]["contrasts"]["G1 - G0a"]["credit"]["status"])
        self.assertEqual(fams["report"]["contrasts"]["G1 - G2"]["per_study_scores"], ["radgraph"])
        gs = r["green_subset"]
        n_sub = len(pd.read_csv(self.green_subset["study_list"]))
        self.assertEqual(gs["population"]["n_studies"], n_sub)
        self.assertLess(n_sub, int((self.df.split == "test").sum()))
        self.assertEqual(prim["secondary_p_values"]["green"], gs["primary_pair"]["paired"]["green"]["delta"]["p_value"])
        g1 = pd.read_csv(self.green_subset["rows"]["G1"])
        self.assertAlmostEqual(gs["rows"]["G1"]["u_zero"]["metrics"]["green"]["point"],
                               g1.groupby("seed").green.mean().mean())
        self.assertEqual(set(gs["primary_pair"]["summary_green"]["per_seed_delta"]), {"20261015", "20261016", "20261017"})
        # every other metric stays on the full test set
        self.assertEqual(res["population"]["n_studies"], int((self.df.split == "test").sum()))
        jf = r["joint_families"]
        self.assertEqual(jf["secondary_primary_pairs"]["m"], 10)
        self.assertEqual(jf["secondary_ablation"]["m"], 6 * 2 + 5)
        self.assertEqual(set(r["rows"]), set(self.rep_rows))

    def test_refusals_log_nothing(self):
        log = self.tmp / "refused.csv"
        argv = ["analysis", "--split", "test", "--spec", str(self.cls_spec), "--out", str(self.tmp / "x.json"),
                "--test-access-log", str(log), *self.common]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(E.main(argv), 3)                                      # no --test-run
        self.assertFalse(log.exists())
        bad = json.loads(self.cls_spec.read_text())
        bad["rows"]["C2"]["seeds"] = [20261015, 20261016]                         # frozen seeds mismatch
        p = self.tmp / "bad_spec.json"
        p.write_text(json.dumps(bad))
        from xraybench.exp2_analysis import AnalysisSpecError

        with self.assertRaises(AnalysisSpecError):
            E.main(["analysis", "--split", "test", "--spec", str(p), "--out", str(self.tmp / "y.json"),
                    "--test-run", "--reason", "x", "--test-access-log", str(log), *self.common])
        bad = json.loads(self.cls_spec.read_text())
        bad["rows"]["C2"]["params_sha256"] = "0" * 64
        p.write_text(json.dumps(bad))
        with self.assertRaises(AnalysisSpecError):
            E.main(["analysis", "--split", "test", "--spec", str(p), "--out", str(self.tmp / "y.json"),
                    "--test-run", "--reason", "x", "--test-access-log", str(log), *self.common])
        self.assertFalse(log.exists())                                             # validated before the guard
        bad = json.loads(self.rep_spec.read_text())                               # GREEN file lacking subset rows
        gp_ = pd.read_csv(bad["green_subset"]["rows"]["G1"])
        gp_.iloc[1:].to_csv(self.tmp / "green_short.csv", index=False)
        bad["green_subset"]["rows"]["G1"] = str(self.tmp / "green_short.csv")
        p.write_text(json.dumps(bad))
        with self.assertRaises(AnalysisSpecError):
            E.main(["analysis", "--split", "test", "--spec", str(p), "--out", str(self.tmp / "y.json"),
                    "--test-run", "--reason", "x", "--test-access-log", str(log), *self.common])
        self.assertFalse(log.exists())


class GreenSubsetTests(unittest.TestCase):
    def test_whole_patients_seeded_and_at_least_n(self):
        rng = np.random.default_rng(0)
        rows = [{"subject_id": str(100 + p), "study_id": str(5000 + 10 * p + k), "split": "test"}
                for p in range(80) for k in range(int(rng.integers(1, 9)))]
        rows += [{"subject_id": "9", "study_id": "1", "split": "val"}]
        df = pd.DataFrame(rows)
        pats, studies = P.green_subset_ids(df, seed=20261015, min_studies=100)
        self.assertGreaterEqual(len(studies), 100)
        per = df[df.split == "test"].groupby("subject_id").size()
        self.assertEqual(len(studies), int(per.loc[pats].sum()))                 # whole patients only
        self.assertLess(len(studies) - int(per.loc[pats[-1]]), 100)              # stops at the first patient past N
        self.assertEqual((pats, studies), P.green_subset_ids(df.sample(frac=1, random_state=3), seed=20261015,
                                                               min_studies=100))   # order-independent
        self.assertNotIn("1", studies)
        self.assertNotEqual(pats, P.green_subset_ids(df, seed=1, min_studies=100)[0])

    def test_filter_rows_verifies_and_keeps_every_seed(self):
        import hashlib

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pd.DataFrame({"study_id": [11, 13]}).to_csv(d / "sub.csv", index=False)
            (d / "sub.sha256").write_text(hashlib.sha256((d / "sub.csv").read_bytes()).hexdigest() + "  sub.csv\n")
            gen = pd.DataFrame({"study_id": [11, 12, 13] * 2, "seed": [1] * 3 + [2] * 3, "model_id": "G1",
                                "generated_report": ["a", "", "c"] * 2})
            gen.to_csv(d / "gen.csv", index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(P.main(["filter-rows", "--study-list", str(d / "sub.csv"), "--checksums",
                                         str(d / "sub.sha256"), "--out", str(d / "o.csv"), str(d / "gen.csv")]), 0)
            o = pd.read_csv(d / "o.csv", keep_default_na=False)
            self.assertEqual(sorted(o.study_id.tolist()), [11, 11, 13, 13])
            (d / "sub.sha256").write_text("0" * 64 + "  sub.csv\n")
            with self.assertRaises(Exception):                                     # tampered list refused
                P.main(["filter-rows", "--study-list", str(d / "sub.csv"), "--checksums", str(d / "sub.sha256"),
                        "--out", str(d / "o2.csv"), str(d / "gen.csv")])

    def test_committed_subset_record(self):
        summ = json.loads(P.GREEN_SUBSET_SUMMARY.read_text())
        self.assertGreaterEqual(summ["n_studies"], 1000)
        self.assertEqual(summ["green_outputs_existing_at_creation"], [])
        self.assertEqual(P.GREEN_SUBSET_SHA.read_text().split()[0], summ["csv_sha256"])
        if P.GREEN_SUBSET_CSV.exists():
            self.assertEqual(E.sha256_file(P.GREEN_SUBSET_CSV), summ["csv_sha256"])

    def test_green_jobs_use_the_subset(self):
        jobs = P.phase7_all_jobs(P.Ctx({}, P.DEFAULT_REDUCTIONS))
        greens = [j for j in jobs if j.id.startswith("p7_green_")]
        inputs = {j.id for j in jobs if j.id.startswith("p7_greeninput_")}
        self.assertEqual(len(greens), 6)
        for j in greens:
            src = j.argv[j.argv.index("--predictions") + 1]
            self.assertTrue(src.endswith("_greensub.csv"))
            self.assertIn(j.id.replace("p7_green_", "p7_greeninput_"), inputs)
        ids = [j.id for j in jobs]
        for j in jobs:
            if j.id.startswith("p7_greeninput_"):
                self.assertLess(ids.index(j.id), ids.index(j.id.replace("p7_greeninput_", "p7_green_")))
                self.assertIn(str(P.rel(P.GREEN_SUBSET_SHA)), j.argv)


# ======================================================================= classifier inference / C4-lab labels
@unittest.skipUnless(HAVE_TORCH, "needs torch")
class ClassifierInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import exp2_fixtures as fx
        import torch

        from xraybench import cached_classifiers as cc
        from xraybench import run_records as rr

        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.c = fx.make_cohort(cls.root / "cohort")
        cls.cache_root = cls.root / "cache"
        fx.make_feature_caches(cls.cache_root, cls.c["frame"], cls.c["manifest_sha"], splits=("val", "test"))
        cls.mod = __import__("classifier_inference")
        cls.lab_mod = __import__("train_cached_classifier")
        torch.manual_seed(0)
        # a C4 run (proj + head)
        cls.c4_run = cls.root / "runs" / "c4_seed1"
        cls.c4_run.mkdir(parents=True)
        model = cc.build_model("C4")
        torch.save({"trainable_state": cc.state_dict_trainable(model), "variant": "C4"}, cls.c4_run / "best.pt")
        rec = {"variant": "C4", "fold": None, "seed": 1, "model_id": "C4", "precision": "fp32", "eval_batch_size": 7,
               "checkpoint": {"path": str(cls.c4_run / "best.pt"), "sha256": rr.sha256_file(cls.c4_run / "best.pt")},
               "finished_utc": "x"}
        (cls.c4_run / "run_record.json").write_text(json.dumps(rec))
        # a G1 run with a generator-format checkpoint (proj + head only are read)
        cls.grun = cls.root / "runs" / "G1_seed1"
        cls.grun.mkdir(parents=True)
        proj = torch.nn.Linear(768, 4096)
        head = cc.ClassifierHead(4096)
        torch.save({"trainable_state": {"proj": proj.state_dict(), "head": head.state_dict(), "lora": {}},
                    "variant": "G1", "seed": 1}, cls.grun / "ckpt100.pt")
        grec = {"seed": 1, "model_id": "G1", "precision": "fp32", "finished_utc": "x",
                "checkpoints": [{"tag": "ckpt100", "path": str(cls.grun / "ckpt100.pt"),
                                 "sha256": rr.sha256_file(cls.grun / "ckpt100.pt")}]}
        (cls.grun / "run_record.json").write_text(json.dumps(grec))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def common(self):
        return ["--manifest", str(self.c["manifest"]), "--manifest-sha256", self.c["manifest_sha"],
                "--cache-root", str(self.cache_root), "--device", "cpu"]

    def quiet(self, fn, *a):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*a)

    def test_cached_val_preflight_and_test_access(self):
        out1, out2 = self.root / "v1.csv", self.root / "v2.csv"
        base = ["--kind", "cached", "--model-id", "C4", "--run-dir", str(self.c4_run), *self.common()]
        self.assertEqual(self.quiet(self.mod.main, [*base, "--split", "val", "--out", str(out1)]), 0)
        self.assertEqual(self.quiet(self.mod.main, [*base, "--split", "val", "--out", str(out2), "--compare-to",
                                                    str(out1)]), 0)
        self.assertTrue(json.loads(Path(str(out2) + ".json").read_text())["compare_val"]["pass"])
        log = self.root / "log_cached.csv"
        from xraybench.evaluate import TestAccessError

        with self.assertRaises(TestAccessError):
            self.mod.main([*base, "--split", "test", "--out", str(self.root / "t.csv"), "--test-access-log", str(log)])
        with self.assertRaises(SystemExit):           # a wrong frozen sha256 is refused before any access
            self.mod.main([*base, "--split", "test", "--test-run", "--reason", "x", "--expect-checkpoint-sha256",
                           "0" * 64, "--out", str(self.root / "t.csv"), "--test-access-log", str(log)])
        self.assertFalse(log.exists())
        out = self.root / "t.csv"
        self.assertEqual(self.quiet(self.mod.main, [*base, "--split", "test", "--test-run", "--reason",
                                                    "Exp2 Phase 7 planned access 17/53", "--out", str(out),
                                                    "--test-access-log", str(log)]), 0)
        rows = log_rows(log)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["analysis"], rows[0]["model_id"], rows[0]["seeds"]), ("cls_inference", "C4", "1"))
        pred = pd.read_csv(out)
        self.assertEqual(set(pred["split"]), {"test"})
        self.assertEqual(set(pred["model_id"]), {"C4"})
        n_test = int((self.c["frame"]["split"] == "test").sum())
        self.assertEqual(len(pred), n_test)
        self.assertTrue(json.loads(Path(str(out) + ".json").read_text())["finished_utc"])

    def test_gcls_matches_generator_classify(self):
        import torch

        from xraybench import cached_classifiers as cc
        from xraybench import visual_features as vf

        out = self.root / "g.csv"
        argv = ["--kind", "gcls", "--model-id", "G1-cls", "--run-dir", str(self.grun), "--checkpoint", "ckpt100",
                "--split", "val", "--out", str(out), *self.common()]
        self.assertEqual(self.quiet(self.mod.main, argv), 0)
        st = torch.load(self.grun / "ckpt100.pt", weights_only=True)["trainable_state"]
        proj = torch.nn.Linear(768, 4096)
        proj.load_state_dict(st["proj"])
        head = cc.ClassifierHead(4096)
        head.load_state_dict(st["head"])
        head.eval()
        cache = vf.locate_cache("val", "qformer", [], manifest_sha=self.c["manifest_sha"], transform="blip2_eval_224",
                                precision="fp16", cache_root=self.cache_root, subset_names=(None,))
        pred = pd.read_csv(out, dtype={"study_id": str})
        with torch.no_grad():
            q = torch.from_numpy(np.asarray(cache.get(pred["study_id"].tolist()), dtype=np.float32))
            want = torch.sigmoid(head(proj(q).mean(1))).numpy()
        got = pred[[c for c in pred.columns if c.startswith("prob_")]].to_numpy()
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-6)
        with self.assertRaises(SystemExit):           # the row kind must match
            self.mod.main(["--kind", "cached", *argv[2:]])

    def test_c4lab_labels_val_and_test(self):
        import torch

        from xraybench import LABEL_COLUMNS
        from xraybench import cached_classifiers as cc
        from xraybench import run_records as rr
        from xraybench import visual_features as vf

        run = self.root / "runs" / "c4lab_seed5_full"
        run.mkdir(parents=True)
        model = cc.build_model("C4-lab")
        torch.save({"trainable_state": cc.state_dict_trainable(model)}, run / "best.pt")
        frame = self.c["frame"]
        val_ids = frame.loc[frame["split"] == "val", "study_id"].astype(str).tolist()
        cache = vf.locate_cache("val", "qformer", val_ids, manifest_sha=self.c["manifest_sha"],
                                transform="blip2_eval_224", precision="fp16", cache_root=self.cache_root,
                                subset_names=(None,))
        cfg = cc.TrainConfig(seed=5, max_epochs=1)
        model.eval()
        Pv = cc.predict_probs(model, cc.FeatureSource(cc.pooled_qformer_means(cache.array("qformer"),
                                                                                cache.rows_for(val_ids)), pooled=True), cfg)
        Y = frame.set_index("study_id").loc[val_ids, list(LABEL_COLUMNS)].to_numpy()
        params = cc.fit_label_params(Y, Pv, 5)
        (run / "params.json").write_text(json.dumps(params, default=str))
        subj = frame.set_index("study_id").loc[val_ids, "subject_id"].astype(str).tolist()
        rr.write_prob_predictions(run / "val_predictions.csv", val_ids, subj, "val", Pv, "C4-lab", 5)
        cc.label_frame(val_ids, cc.binarize_with_params(Pv, params, 5)).to_csv(run / "val_labels.csv", index=False)
        rec = {"variant": "C4-lab", "fold": None, "seed": 5, "run_id": "c4lab_seed5_full", "precision": "fp32",
               "checkpoint": {"sha256": rr.sha256_file(run / "best.pt")},
               "params": {"sha256": rr.sha256_file(run / "params.json")}}
        (run / "run_record.json").write_text(json.dumps(rec))
        frozen = self.root / "labels_seed5"
        frozen.mkdir()
        (frozen / "label_manifest.json").write_text(json.dumps({"seed": 5, "files": {}, "sources": {
            "full": {"run_id": "c4lab_seed5_full"}}}))
        msha = rr.sha256_file(frozen / "label_manifest.json")
        base = ["predict-labels", "--run", str(run), "--labels-dir", str(frozen), "--seed", "5",
                "--expect-manifest-sha256", msha, "--manifest", str(self.c["manifest"]), "--manifest-sha256",
                self.c["manifest_sha"], "--cache-root", str(self.cache_root), "--device", "cpu"]
        pf = self.root / "pf5"
        with contextlib.redirect_stdout(io.StringIO()):
            self.lab_mod.run_predict_labels(self.lab_mod.parse_args([*base, "--split", "val", "--out-dir", str(pf)]))
        self.assertTrue(json.loads((pf / "preflight_val.json").read_text())["pass"])
        log = self.root / "log_lab.csv"
        from xraybench.evaluate import TestAccessError

        out = self.root / "labels_seed5_test"
        with self.assertRaises(TestAccessError):
            self.lab_mod.run_predict_labels(self.lab_mod.parse_args([*base, "--out-dir", str(out),
                                                                     "--test-access-log", str(log)]))
        with self.assertRaises(SystemExit):           # the frozen directory is never written
            self.lab_mod.run_predict_labels(self.lab_mod.parse_args([*base, "--out-dir", str(frozen), "--test-run",
                                                                     "--reason", "x", "--test-access-log", str(log)]))
        self.assertFalse(log.exists())
        with contextlib.redirect_stdout(io.StringIO()):
            self.lab_mod.run_predict_labels(self.lab_mod.parse_args(
                [*base, "--out-dir", str(out), "--test-run", "--reason", "Exp2 Phase 7 planned access 2/53",
                 "--test-access-log", str(log)]))
        self.assertEqual(rr.sha256_file(frozen / "label_manifest.json"), msha)
        self.assertEqual(len(log_rows(log)), 1)
        from xraybench import generator_prompts as gp

        lab = gp.InjectedLabels.from_labels_dir(out, "test", seed=5)       # what generate_reports reads
        n_test = int((frame["split"] == "test").sum())
        self.assertEqual(len(lab.table), n_test)


if __name__ == "__main__":
    unittest.main()
