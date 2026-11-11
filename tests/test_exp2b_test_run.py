"""Experiment 2b test-run machinery (TEST_PROTOCOL_DRAFT.md): branches, planned accesses, job list,
guard / allowed-access list, G-ACCESS-2B, no-retry executor, workers and analyses.

Synthetic data only (temporary directories, a synthetic cohort from ``tests/exp2_fixtures``), CPU
only, temporary access logs: the real ``experiments/test_access_log.csv`` is never written and no
real run, generation or prediction file is read::

  CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/test_exp2b_test_run.py
"""
import csv
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

import exp2_fixtures as fx

REPO = Path(__file__).resolve().parents[1]
SEED = 20261015
SEEDS3 = (20261015, 20261016, 20261017)


def load_script(name):
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(f"_t_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = load_script("exp2b_test_run")
W = load_script("exp2b_test_workers")

ALL_BRANCHES = [(r, k) for r in T.R_ARMS for k in (*T.K_ARMS, T.K_NONE)]


def step2(forward=None, k_star=None, final=True, test_access="none"):
    return {"forward_arm": forward, "test_access": test_access,
            "classifier": {"decision": {"k_star": k_star, "final": final, "missing_arms": [] if final else ["K-RAD"],
                                        "status_vs_C2": "MATCHES" if k_star else None}}}


def log_rows(path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ====================================================================== branch + plan
class TestBranches(unittest.TestCase):
    def test_resolve_every_branch(self):
        for fwd in (None, "G-ENC", "G-FUSE"):
            for k in (None, *T.K_ARMS):
                b = T.resolve_branch(step2(fwd, k))
                self.assertEqual(b["R*"], fwd or "G1-C2lab")
                self.assertEqual(b["K*"], k or "G1-cls")
                self.assertEqual(b["include_Gstar"], fwd is not None)
                self.assertEqual(b["include_Lstar"], fwd is not None)        # default: L* iff an image arm
        self.assertTrue(T.resolve_branch(step2(None), include_lstar=True)["include_Lstar"])
        self.assertFalse(T.resolve_branch(step2("G-ENC"), include_lstar=False)["include_Lstar"])

    def test_resolve_refusals(self):
        with self.assertRaises(SystemExit):
            T.resolve_branch(step2("G-XYZ"))
        with self.assertRaises(SystemExit):
            T.resolve_branch(step2(None, "K-FUSE"))
        with self.assertRaises(SystemExit):                       # classifier decision not final
            T.resolve_branch(step2(None, "K-RAD", final=False))
        with self.assertRaises(SystemExit):                       # step 2 must have made no test access
            T.resolve_branch(step2(None, test_access="some"))
        with self.assertRaises(SystemExit):
            T.resolve_branch({"forward_arm": None, "test_access": "none"})

    def test_access_counts(self):
        want = {}
        for r, k in ALL_BRANCHES:
            b = T.branch_from_spec(f"R={r},K={k}")
            n = 1 + (r == "G-ENC" or k in ("K-RAD", "K-ENS3")) + (r == "G-FUSE")
            n += 1 if r == "G1-C2lab" else 3
            n += 3 * (k in ("K-RAD", "K-ENS3")) + (k in ("K-ENS2", "K-ENS3"))
            n += 1 + (k != "G1-cls")
            plan = T.access_plan(b)
            self.assertEqual(len(plan), n, (r, k))
            self.assertEqual([p["n"] for p in plan], [str(i) for i in range(1, n + 1)])
            self.assertEqual(plan[0]["kind"], "labels")
            self.assertEqual(plan[-1 - (k != "G1-cls")]["model"], "report families")
            want[(r, k)] = n
        self.assertEqual(want[("G1-C2lab", "G1-cls")], 3)          # smallest branch
        self.assertEqual(want[("G-ENC", "K-ENS3")], 11)            # largest branch

    def test_comparisons(self):
        c = T.comparisons(T.branch_from_spec("R=G-ENC,K=K-ENS3"))
        self.assertEqual(c["families"]["F1-primary-chexbert"]["pairs"], [["G1-s20261015", "G-ENC"], ["EXT", "G-ENC"]])
        self.assertEqual(c["families"]["F2-secondary-radgraph"]["pairs"], [["G1-s20261015", "G-ENC"], ["EXT", "G-ENC"]])
        fam_models = {m for f in c["families"].values() for pr in f["pairs"] for m in pr}
        self.assertNotIn("G1", fam_models)                          # U1: 3-seed G1 mean only descriptive
        self.assertIn(["G1", "G-ENC"], c["descriptive_pairs"])
        self.assertEqual(c["families"]["F3-image-path"]["pairs"], [["G1-C2lab", "G-ENC"], ["G3-C2lab", "G-ENC"]])
        self.assertIn("not an independent", c["classification"]["caveat"])
        c = T.comparisons(T.branch_from_spec("R=G1-C2lab,K=G1-cls"))
        self.assertNotIn("F3-image-path", c["families"])
        self.assertNotIn("classification", c)
        self.assertIsNone(T.comparisons(T.branch_from_spec("R=G-FUSE,K=K-RAD"))["classification"]["caveat"])

    def test_gpu_estimate_within_budget(self):
        for r, k in ALL_BRANCHES:
            est = T.gpu_estimate(T.branch_from_spec(f"R={r},K={k}"))
            self.assertLessEqual(est["total"], 5.0, (r, k))
        self.assertGreater(T.gpu_estimate(T.branch_from_spec("R=G-ENC,K=K-RAD,green=1"))["total"], 5.0)


class TestJobList(unittest.TestCase):
    def test_executor_equals_plan_every_branch(self):
        for r, k in ALL_BRANCHES:
            for lstar in ("0", "1"):
                fz = T.placeholder_freeze(T.branch_from_spec(f"R={r},K={k},lstar={lstar}"))
                stages = T.build_jobs(fz)
                ex = T.executor_access_list(stages)
                self.assertEqual(ex, fz["planned_test_accesses"])
                N = len(ex)
                for _, jobs in stages:
                    for j in jobs:
                        has_test_run = "--test-run" in j.argv
                        self.assertEqual(has_test_run, j.access is not None, j.id)
                        if j.access:
                            reason = j.argv[j.argv.index("--reason") + 1]
                            self.assertTrue(reason.startswith(f"{T.REASON_PREFIX} {j.access['n']}/{N}: "))
                            self.assertIn("--split", j.argv)
                        if j.id.startswith(("chexbert_", "radgraph_", "copy_")):
                            self.assertIsNone(j.access)              # scoring is not an access
                names = [j.id for _, jobs in stages for j in jobs]
                self.assertEqual(len(names), len(set(names)))
                self.assertEqual(stages[-2][0], "gaccess")

    def test_generation_argv(self):
        fz = T.placeholder_freeze(T.branch_from_spec("R=G-FUSE,K=G1-cls"))
        jobs = dict((j.id, j) for _, js in T.build_jobs(fz) for j in js)
        g = jobs["test_gen_G-FUSE"].argv
        gen = g[g.index("--") + 1:]
        self.assertIn("--full-split", gen)
        self.assertEqual(gen[gen.index("--split") + 1], "test")
        self.assertNotIn("--test-run", gen)                          # the worker owns the guard call
        self.assertIn("--c2comp-run", gen)
        self.assertEqual(gen[gen.index("--labels-dir") + 1], T.rel(T.LABELS_TEST))
        e = jobs["test_gen_G1-C2lab"].argv
        self.assertEqual(e[e.index("--engine") + 1], "exp2")

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            fz = T.placeholder_freeze(T.branch_from_spec("R=G-ENC,K=K-ENS3"))
            stages = T.build_preflight_jobs(fz) + T.build_jobs(fz)
            r = T.TestRunner(stages, dry_run=True, total=len(fz["planned_test_accesses"]), logs=Path(d),
                             log_path=Path(d) / "log.csv", failure_path=Path(d) / "f.json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(r.run(), 0)
            out = buf.getvalue()
            self.assertIn("[test access 11/11: evaluation classification family]", out)
            self.assertEqual(list(Path(d).iterdir()), [])
        pf = [j for _, js in T.build_preflight_jobs(fz) for j in js]
        self.assertTrue(all(j.access is None and "--test-run" not in j.argv for j in pf))
        self.assertTrue(all("test" not in j.argv[j.argv.index("--split") + 1] for j in pf if "--split" in j.argv))

    def test_scorer_code_unchanged_since_exp2_test(self):
        self.assertEqual(T.scorer_code_changes(), [])

    def test_plan_cli(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(T.main(["plan", "--branch", "R=G1-C2lab,K=K-ENS2", "--jobs"]), 0)
        self.assertIn("planned test accesses: 5", buf.getvalue())


# ====================================================================== guard / G-ACCESS
class TestGuardAndAccess(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "test_access_log.csv"

    def tearDown(self):
        self.tmp.cleanup()

    def ns(self, **kw):
        import argparse

        d = {"split": "test", "test_run": True, "reason": f"{T.REASON_PREFIX} 1/3: labels C2-lab", "test_access_log": self.log}
        d.update(kw)
        return argparse.Namespace(**d)

    def test_refusals_log_nothing(self):
        for kw in ({"test_run": False}, {"reason": None}, {"reason": "something else"}, {"reason": "  "}):
            with self.assertRaises(SystemExit):
                W.check_access_args(self.ns(**kw))
        with self.assertRaises(SystemExit):              # val with test flags
            W.check_access_args(self.ns(split="val"))
        from xraybench.evaluate import TestAccessError

        with self.assertRaises(TestAccessError):
            W.guard(self.ns(test_run=False), analysis="labels", model_id="x")
        self.assertFalse(self.log.exists())
        self.assertIsNone(W.guard(self.ns(split="val", test_run=False, reason=None), analysis="labels", model_id="x"))
        self.assertFalse(self.log.exists())

    def test_guard_logs_experiment2b(self):
        aid = W.guard(self.ns(), analysis="labels", model_id="C2-lab", seeds=[SEED])
        rows = log_rows(self.log)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["access_id"], aid)
        self.assertEqual(rows[0]["experiment"], "experiment2b")
        self.assertEqual(rows[0]["split"], "test")
        self.assertEqual(T.logged_access_numbers(self.log, 3), {1: 1})

    def fill(self, plan, skip=(), dup=(), wrong=()):
        from xraybench.evaluate import guard_split_access

        ana = {"labels": "labels", "cache": "feature_cache", "generation": "generation",
               "cls_inference": "cls_inference", "evaluation": "evaluate"}
        guard_split_access("test", True, "Exp2 Phase 7 planned access 1/53: other experiment", experiment="experiment2",
                           log_path=self.log)
        for p in plan:
            n = int(p["n"])
            if n in skip:
                continue
            for _ in range(2 if n in dup else 1):
                guard_split_access("test", True, f"{T.REASON_PREFIX} {n}/{len(plan)}: {p['kind']} {p['model']}",
                                   experiment="experiment2b", analysis="generation" if n in wrong else ana[p["kind"]],
                                   log_path=self.log)

    def test_g_access(self):
        plan = T.access_plan(T.branch_from_spec("R=G-ENC,K=K-ENS3"))
        self.fill(plan)
        rec = T.verify_access_log(self.log, plan)
        self.assertTrue(rec["passed"], rec["problems"])
        self.assertEqual(rec["logged"], 11)

    def test_g_access_failures(self):
        plan = T.access_plan(T.branch_from_spec("R=G-FUSE,K=K-ENS2"))
        for kw, frag in (({"skip": (3,)}, "not logged"), ({"dup": (2,)}, "more than once"),
                         ({"wrong": (1,)}, "does not match kind")):
            self.log.unlink(missing_ok=True)
            self.fill(plan, **kw)
            rec = T.verify_access_log(self.log, plan)
            self.assertFalse(rec["passed"])
            self.assertTrue(any(frag in p for p in rec["problems"]), rec["problems"])


# ====================================================================== executor (no retry)
class TestRunnerNoRetry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.log = self.d / "log.csv"

    def tearDown(self):
        self.tmp.cleanup()

    def job(self, name, code, access=None):
        out = self.d / f"{name}.out"
        return T.Job(name, "cpu", "self", ["-c", f"import pathlib,sys; {code}; pathlib.Path({str(out)!r}).write_text('x')"],
                     [out], name, access=access)

    def runner(self, stages, **kw):
        return T.TestRunner(stages, dry_run=False, total=2, logs=self.d, log_path=self.log,
                            failure_path=self.d / "failure.json", gpu_mem=lambda: 0, **kw)

    def test_failure_stops_and_no_automatic_restart(self):
        a1 = {"n": "1", "kind": "labels", "model": "C2-lab", "seed": str(SEED)}
        a2 = {"n": "2", "kind": "evaluation", "model": "report families", "seed": "all"}
        stages = [("s", [self.job("ok", "pass", a1), self.job("bad", "sys.exit(3)", a2), self.job("never", "pass")])]
        self.assertEqual(self.runner(stages).run(), 1)
        self.assertTrue((self.d / "ok.out").exists())
        self.assertFalse((self.d / "never.out").exists())
        fail = json.loads((self.d / "failure.json").read_text())
        self.assertEqual(fail["job"], "bad")
        self.assertEqual(fail["access"]["n"], "2")
        self.assertEqual(self.runner(stages).run(), 2)                  # refused without approval
        # approved resume: a logged access is never repeated unless named
        from xraybench.evaluate import guard_split_access

        guard_split_access("test", True, f"{T.REASON_PREFIX} 2/2: evaluation", experiment="experiment2b",
                           log_path=self.log)
        stages2 = [("s", [self.job("ok", "pass", a1), self.job("bad2", "pass", a2)])]
        self.assertEqual(self.runner(stages2, resume_approved="D-2b-X").run(), 1)
        self.assertIn("already_logged", json.loads((self.d / "failure.json").read_text())["reason"])
        self.assertEqual(self.runner(stages2, resume_approved="D-2b-X", rerun_access=[2]).run(), 0)
        self.assertTrue((self.d / "bad2.out").exists())
        status = (self.d / "test_queue.status").read_text()
        self.assertIn("SKIP ok complete", status)
        self.assertIn("QUEUE_DONE", status)

    def test_busy_gpu_stops(self):
        j = self.job("g", "pass")
        j.resource = "gpu"
        r = T.TestRunner([("s", [j])], dry_run=False, total=0, logs=self.d, log_path=self.log,
                         failure_path=self.d / "failure.json", gpu_mem=lambda: 9000, idle_wait_s=0)
        self.assertEqual(r.run(), 1)
        self.assertIn("gpu_busy", json.loads((self.d / "failure.json").read_text())["reason"])


# ====================================================================== workers + analyses (synthetic)
class SyntheticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.c = fx.make_cohort(cls.root / "cohort", n_test_patients=12, n_val_patients=4)
        cls.frame = cls.c["frame"].astype({"study_id": str, "subject_id": str})
        cls.test = cls.frame[cls.frame["split"] == "test"].reset_index(drop=True)
        cls.log = cls.root / "log.csv"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.log.unlink(missing_ok=True)

    def probs(self, model, seeds, rng, split="test"):
        from xraybench import PROB_COLUMNS

        rows = self.frame[self.frame["split"] == split]
        parts = []
        for s in seeds:
            df = pd.DataFrame({"study_id": rows["study_id"], "subject_id": rows["subject_id"], "split": split,
                               "model_id": model, "seed": s})
            df[list(PROB_COLUMNS)] = rng.uniform(0.01, 0.99, (len(rows), len(PROB_COLUMNS)))
            parts.append(df)
        return pd.concat(parts, ignore_index=True)

    def mf(self):
        return ["--manifest", str(self.c["manifest"]), "--manifest-sha256", self.c["manifest_sha"]]


class TestC2labLabels(SyntheticTest):
    def make_inputs(self):
        from xraybench import LABELS
        from xraybench.cached_classifiers import write_label_manifest
        from xraybench.metrics import CalibrationMap

        d = self.root / "c2run"
        d.mkdir(exist_ok=True)
        params = {"seeds": {str(SEED): {"calibration": CalibrationMap.identity().to_dict(), "thresholds_calibrated": {
            "f1": {n: {"threshold": 0.5} for n in LABELS}}}}}
        (d / "params_val.json").write_text(json.dumps(params))
        pred = self.root / "C2_test.csv"
        self.probs("C2", [SEED], np.random.default_rng(3)).to_csv(pred, index=False)
        ck = "ab" * 32
        Path(str(pred) + ".json").write_text(json.dumps({"model_id": "C2", "seed": SEED, "split": "test",
                                                         "checkpoint": {"sha256": ck},
                                                         "output": {"sha256": fx.sha256(pred)}}))
        s1 = self.root / "step1_labels"
        s1.mkdir(exist_ok=True)
        (s1 / "val_labels.csv").write_text("study_id\n")
        write_label_manifest(s1, seed=SEED, files={"val": s1 / "val_labels.csv"}, checks={},
                             sources={"full": {"params_sha256": fx.sha256(d / "params_val.json"), "checkpoint_sha256": ck}})
        return d, pred, s1

    def test_test_labels_one_access(self):
        d, pred, s1 = self.make_inputs()
        out = self.root / "labels_test"
        base = ["c2lab-labels", "--c2-run", str(d), "--predictions", str(pred), "--step1-labels-dir", str(s1),
                "--out-dir", str(out), *self.mf(), "--split", "test", "--test-access-log", str(self.log)]
        with self.assertRaises(SystemExit):                        # no --test-run: refused, nothing logged
            W.main(base + ["--reason", f"{T.REASON_PREFIX} 1/3: labels"])
        with self.assertRaises(SystemExit):                        # wrong frozen hash: refused before the guard
            W.main(base + ["--test-run", "--reason", f"{T.REASON_PREFIX} 1/3: labels",
                           "--expect-predictions-sha256", "0" * 64])
        self.assertEqual(log_rows(self.log), [])
        self.assertEqual(W.main(base + ["--test-run", "--reason", f"{T.REASON_PREFIX} 1/3: labels C2-lab seed {SEED}",
                                        "--expect-predictions-sha256", fx.sha256(pred)]), 0)
        rows = log_rows(self.log)
        self.assertEqual([(r["experiment"], r["analysis"]) for r in rows], [("experiment2b", "labels")])
        man = json.loads((out / "label_manifest.json").read_text())
        self.assertEqual(man["test_access_id"], rows[0]["access_id"])
        self.assertEqual(man["derived_from"]["labels_dir"], W.rr.repo_rel(s1))
        from xraybench import generator_prompts as gp

        lab = gp.InjectedLabels.from_labels_dir(out, "test", seed=SEED)
        self.assertIsNotNone(lab)
        df = pd.read_csv(out / "test_labels.csv", dtype={"study_id": str})
        self.assertEqual(sorted(df["study_id"]), sorted(self.test["study_id"]))
        with self.assertRaises(SystemExit):                        # never overwritten
            W.main(base + ["--test-run", "--reason", f"{T.REASON_PREFIX} 1/3: labels"])
        self.assertEqual(len(log_rows(self.log)), 1)


class TestEnsembleWorker(SyntheticTest):
    def test_logit_mean_and_access(self):
        rng = np.random.default_rng(5)
        c2, c1 = self.root / "c2.csv", self.root / "c1.csv"
        a, b = self.probs("C2", SEEDS3, rng), self.probs("C1", SEEDS3, rng)
        a.to_csv(c2, index=False)
        b.to_csv(c1, index=False)
        out = self.root / "ens.csv"
        args = ["ensemble", "--name", "K-ENS2", "--member", f"C2={c2}", "--member", f"C1={c1}", "--out", str(out),
                "--split", "test", "--test-run", "--reason", f"{T.REASON_PREFIX} 6/8: cls_inference K-ENS2",
                "--test-access-log", str(self.log)]
        with self.assertRaises(SystemExit):                         # members are fixed
            W.main(args[:5] + args[7:])
        self.assertEqual(log_rows(self.log), [])
        self.assertEqual(W.main(args), 0)
        self.assertEqual([r["analysis"] for r in log_rows(self.log)], ["cls_inference"])
        e = pd.read_csv(out, dtype={"study_id": str})
        self.assertEqual(set(e["split"]), {"test"})
        col = "prob_edema"
        x = a[(a["seed"] == SEED)].set_index("study_id")[col]
        y = b[(b["seed"] == SEED)].set_index("study_id")[col]
        z = e[e["seed"] == SEED].set_index("study_id")[col]
        sid = z.index[0]
        lx, ly = np.log(x[sid] / (1 - x[sid])), np.log(y[sid] / (1 - y[sid]))
        self.assertAlmostEqual(z[sid], 1 / (1 + np.exp(-(lx + ly) / 2)), places=5)


class TestAnalyses(SyntheticTest):
    def chexbert(self, model, seeds, rng, path):
        from xraybench import CHEXBERT_COLUMNS

        parts = []
        for s in seeds:
            df = pd.DataFrame({"study_id": self.test["study_id"].astype(int), "split": "test", "model_id": model, "seed": s})
            df[list(CHEXBERT_COLUMNS)] = rng.choice([0, 1, 2, 3], size=(len(df), 14), p=[.4, .3, .2, .1])
            parts.append(df)
        pd.concat(parts).to_csv(path, index=False)
        return path

    def radgraph(self, model, seeds, rng, path):
        from xraybench import radgraph_scorer as RGS

        parts = []
        for s in seeds:
            df = pd.DataFrame({"study_id": self.test["study_id"].astype(int), "split": "test", "model_id": model, "seed": s,
                               "radgraph_model": "radgraph", "radgraph_reference": "report_target"})
            for c in RGS.SCORE_COLUMNS:
                df[c] = rng.uniform(0, 0.5, len(df))
            parts.append(df)
        pd.concat(parts).to_csv(path, index=False)
        return path

    def report_paths(self, fz):
        rng = np.random.default_rng(11)
        d = self.root / "rep"
        d.mkdir(exist_ok=True)
        models = {}
        for m, spec in T.REUSE_REPORT.items():
            seeds = spec["seeds"] if spec["seeds"] else [0]
            base = m.split("-s")[0]
            lab = d / f"{base}_lab.csv"
            rg = d / f"{base}_rg.csv"
            if not lab.exists():
                self.chexbert(base, SEEDS3 if spec["seeds"] else [0], rng, lab)
                self.radgraph(base, SEEDS3 if spec["seeds"] else [0], rng, rg)
            models[m] = {"chexbert": [str(lab)], "radgraph": [str(rg)], "seeds": spec["seeds"]}
            del seeds
        for m in T.report_models_new(fz["branch"]):
            models[m] = {"chexbert": [str(self.chexbert(m, [SEED], rng, d / f"{m}_lab.csv"))],
                         "radgraph": [str(self.radgraph(m, [SEED], rng, d / f"{m}_rg.csv"))], "seeds": None}
        refs = {}
        for k in ("primary", "sensitivity"):
            p = self.chexbert("reference", [0], rng, d / f"ref_{k}.csv")
            df = pd.read_csv(p).drop(columns=["model_id", "seed"])
            df.to_csv(p, index=False)
            refs[k] = str(p)
        return {"models": models, "references": refs}

    def test_report_and_cls_analysis_with_guard(self):
        fz = T.placeholder_freeze(T.branch_from_spec("R=G-ENC,K=K-ENS2"))
        fz["comparisons"]["n_boot"] = 200
        fzp = self.root / "freeze.json"
        fzp.write_text(json.dumps(fz))
        paths = self.report_paths(fz)
        pp = self.root / "paths.json"
        pp.write_text(json.dumps(paths))
        out = self.root / "rep.json"
        base = ["analyze", "--kind", "report", "--freeze", str(fzp), "--out", str(out), "--paths", str(pp), *self.mf(),
                "--split", "test", "--test-access-log", str(self.log)]
        with self.assertRaises(SystemExit):
            T.main(base + ["--test-run", "--reason", "no prefix"])
        self.assertEqual(log_rows(self.log), [])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(T.main(base + ["--test-run", "--reason", f"{T.REASON_PREFIX} 7/8: evaluation report families"]), 0)
        self.assertEqual([r["analysis"] for r in log_rows(self.log)], ["evaluate"])
        res = json.loads(out.read_text())
        self.assertEqual(res["population"]["n_studies"], len(self.test))
        fam = res["families"]["F1-primary-chexbert"]
        self.assertEqual(sorted(fam["deltas"]), ["G-ENC - EXT", "G-ENC - G1-s20261015"])
        self.assertEqual(set(fam["holm"]), set(fam["deltas"]))
        self.assertIn("radgraph_f1", res["families"]["F2-secondary-radgraph"]["deltas"]["G-ENC - G1-s20261015"])
        self.assertEqual(sorted(res["families"]["F3-image-path"]["deltas"]), ["G-ENC - G1-C2lab", "G-ENC - G3-C2lab"])
        self.assertEqual(res["models"]["G1"]["seeds"], list(SEEDS3))
        self.assertEqual(res["models"]["G1-s20261015"]["seeds"], [SEED])
        self.assertIn("u_ones_chexbert_micro_f1_14", res["models"]["G-ENC"])
        self.assertIn("G-ENC - G1", res["descriptive"])
        self.assertEqual(sorted(res["sensitivity_report_target"]), ["G-ENC - EXT", "G-ENC - G1-s20261015"])
        text = out.read_text()
        self.assertNotIn("study_id", text)                         # aggregates only
        # classification family
        rng = np.random.default_rng(2)
        cp = {}
        for m in ("K-ENS2", "C2", "C1", "G1-cls"):
            p = self.root / f"{m}_cls.csv"
            self.probs(m, SEEDS3, rng).to_csv(p, index=False)
            cp[m] = [str(p)]
        cpp = self.root / "cls_paths.json"
        cpp.write_text(json.dumps(cp))
        cout = self.root / "cls.json"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(T.main(["analyze", "--kind", "cls", "--freeze", str(fzp), "--out", str(cout), "--paths",
                                     str(cpp), *self.mf(), "--split", "test", "--test-run", "--reason",
                                     f"{T.REASON_PREFIX} 8/8: evaluation classification family",
                                     "--test-access-log", str(self.log)]), 0)
        cres = json.loads(cout.read_text())
        self.assertEqual(sorted(cres["deltas"]), ["K-ENS2 - C1", "K-ENS2 - C2", "K-ENS2 - G1-cls"])
        self.assertIn(cres["status_vs_C2"], ("EXCEEDS", "MATCHES", "BELOW"))
        self.assertEqual(len(log_rows(self.log)), 2)
        # val mode: same code, no guard
        with redirect_stdout(io.StringIO()):
            vp = self.root / "cls_val.json"
            val_paths = {}
            for m in cp:
                p = self.root / f"{m}_cls_val.csv"
                self.probs(m, SEEDS3, rng, split="val").to_csv(p, index=False)
                val_paths[m] = [str(p)]
            vpp = self.root / "cls_val_paths.json"
            vpp.write_text(json.dumps(val_paths))
            self.assertEqual(T.main(["analyze", "--kind", "cls", "--freeze", str(fzp), "--out", str(vp), "--paths",
                                     str(vpp), *self.mf(), "--split", "val"]), 0)
        self.assertEqual(len(log_rows(self.log)), 2)


class TestCacheWriter(unittest.TestCase):
    def test_test_writer_records_test_split(self):
        from xraybench import feature_cache_2b as fc

        with tempfile.TemporaryDirectory() as d:
            cfg = {"split": "test", "source": "raddino", "precision": "fp16", "manifest_sha256": "m"}
            with self.assertRaises(fc.FeatureCacheError):            # the step-2 writer still refuses test
                fc.ArrayCacheWriter(Path(d) / "a", ["1"], ["9"], shapes={"raddino": (145, 768)}, config=cfg)
            Wc = W._test_writer_class()
            with self.assertRaises(fc.FeatureCacheError):
                Wc(Path(d) / "b", ["1"], ["9"], shapes={"raddino": (145, 768)}, config=dict(cfg, split="val"))
            w = Wc(Path(d) / "c", ["1", "2"], ["9", "9"], shapes={"raddino": (145, 768)}, config=cfg)
            w.write([0, 1], {"raddino": np.zeros((2, 145, 768), np.float32)})
            w.commit([0, 1])
            w.finalize()
            from xraybench.data import SplitAccessError

            with self.assertRaises(SplitAccessError):                # reader: test needs allow_test
                fc.ArrayCache(Path(d) / "c", split="test")
            c = fc.ArrayCache(Path(d) / "c", split="test", allow_test=True)
            self.assertEqual(c.meta["config"]["split"], "test")
            self.assertEqual(len(c), 2)


# ====================================================================== generation wrapper (xrb-llm)
try:
    import peft  # noqa: F401
    import transformers

    LLM_OK = transformers.__version__.startswith("4.") and fx.have_tokenizer()
except Exception:  # noqa: BLE001
    LLM_OK = False


@unittest.skipUnless(LLM_OK, "needs transformers 4.x + peft (xrb-llm env) and the local Vicuna_Radiology tokenizer")
class TestGenerateWrapper(unittest.TestCase):
    """G-ENC smoke run on a synthetic cohort; the worker's exp2b engine on test (one logged access,
    test caches / labels) and on val (identical text to the unwrapped step-2 script)."""

    @classmethod
    def setUpClass(cls):
        from xraybench import feature_cache_2b as fc
        from xraybench.cached_classifiers import PRED_COLUMNS, label_frame

        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        c = cls.c = fx.make_cohort(cls.root / "cohort", n_test_patients=3)
        f = c["frame"]
        cls.llm = fx.make_tiny_llm(cls.root)
        cls.c2b, cls.t2b = cls.root / "cache_2b", cls.root / "cache_2b_test"
        rng = np.random.default_rng(4)
        tag = fc.cache_tag(c["manifest_sha"], fc.transform_tag_for("raddino"), "fp16")
        for split in ("train", "val", "test"):
            rows = f[f["split"] == split]
            root = cls.t2b if split == "test" else cls.c2b
            cfg = {"split": split, "subset": None, "source": "raddino", "precision": "fp16",
                   "manifest_sha256": c["manifest_sha"]}
            Wc = W._test_writer_class() if split == "test" else fc.ArrayCacheWriter
            w = Wc(fc.split_dir(root, tag, split, None), rows["study_id"].astype(str).tolist(),
                   rows["subject_id"].astype(str).tolist(), shapes={"raddino": (145, 768)}, config=cfg)
            n = len(rows)
            w.write(np.arange(n), {"raddino": rng.standard_normal((n, 145, 768)).astype(np.float16)})
            w.commit(np.arange(n))
            w.finalize()
        gen = pd.read_csv(c["generator_csv"], dtype={"study_id": str, "subject_id": str})
        cls.labels = fx.write_label_set(cls.root / "labels", f, gen, seed=SEED)
        cls.Tr = load_script("exp2b_train_generator")
        runs = cls.root / "runs"
        args = ["--variant", "G-ENC", "--seed", str(SEED), *cls.common(), "--generator-csv", str(c["generator_csv"]),
                "--proj-init", "random", "--precision", "fp32", "--runs-dir", str(runs), "--run-id", "genc",
                "--labels-dir", str(cls.labels), "--smoke", "--no-align-init", "--micro-batch", "2",
                "--effective-batch", "4", "--checkpoint-fracs", "0.5", "1.0", "--resume-every", "0"]
        assert cls.Tr.main(args) == 0
        cls.run_dir = runs / "genc"
        rec = json.loads((cls.run_dir / "run_record.json").read_text())
        test_ids = f.loc[f["split"] == "test", "study_id"].astype(str).tolist()
        cls.tlab = cls.root / "labels_test"
        cls.tlab.mkdir()
        label_frame(test_ids, (rng.random((len(test_ids), len(PRED_COLUMNS))) < 0.3).astype(int)).to_csv(
            cls.tlab / "test_labels.csv", index=False)
        (cls.tlab / "label_manifest.json").write_text(json.dumps({
            "seed": SEED, "files": {"test": {"path": "test_labels.csv", "sha256": fx.sha256(cls.tlab / "test_labels.csv")}},
            "derived_from": {"labels_dir": rec["injected_labels"]["labels_dir"]}}))
        cls.log = cls.root / "log.csv"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def common(cls):
        c = cls.c
        return ["--manifest", str(c["manifest"]), "--manifest-sha256", c["manifest_sha"], "--cache-root-2b",
                str(cls.c2b), "--llm-path", str(cls.llm), "--no-4bit", "--device", "cpu", "--checksums", str(c["checksums"])]

    def gen_argv(self, split, labels, out, name, extra=()):
        common = [a if a != str(self.c2b) or split != "test" else str(self.t2b) for a in self.common()]
        return ["--run-dir", str(self.run_dir), "--checkpoint", "ckpt100", *common, "--labels-dir", str(labels),
                "--split", split, "--batch-size", "2", "--out-dir", str(out), "--name", name, "--max-new-tokens", "4",
                "--smoke", *extra]

    def test_test_generation_one_access(self):
        out = self.root / "gen_test"
        reason = f"{T.REASON_PREFIX} 3/6: generation G-ENC seed {SEED}"
        argv = self.gen_argv("test", self.tlab, out, "t", ["--full-split"])
        head = ["generate", "--engine", "exp2b", "--model-id", "G-ENC", "--allow-smoke", "--split", "test",
                "--test-access-log", str(self.log)]
        with self.assertRaises(SystemExit):                       # no --test-run
            W.main(head + ["--reason", reason, "--"] + argv)
        with self.assertRaises(SystemExit):                       # wrong frozen checkpoint
            W.main(head + ["--test-run", "--reason", reason, "--expect-checkpoint-sha256", "0" * 64, "--"] + argv)
        with self.assertRaises(SystemExit):                       # test needs the full split
            W.main(head + ["--test-run", "--reason", reason, "--"] + self.gen_argv("test", self.tlab, out, "t"))
        with self.assertRaises(SystemExit):                       # the val label set has no test file
            W.main(head + ["--test-run", "--reason", reason, "--"] + self.gen_argv("test", self.labels, out, "t",
                                                                                  ["--full-split"]))
        self.assertEqual(log_rows(self.log), [])
        self.assertEqual(W.main(head + ["--test-run", "--reason", reason, "--"] + argv), 0)
        rows = log_rows(self.log)
        self.assertEqual([(r["experiment"], r["analysis"]) for r in rows], [("experiment2b", "generation")])
        df = pd.read_csv(out / "t.csv", dtype={"study_id": str})
        f = self.c["frame"]
        self.assertEqual(sorted(df["study_id"]), sorted(f.loc[f["split"] == "test", "study_id"].astype(str)))
        self.assertEqual(set(df["split"]), {"test"})
        rec = json.loads((out / "t.json").read_text())
        self.assertEqual(rec["test_access_id"], rows[0]["access_id"])
        self.assertEqual(rec["experiment"], "experiment2b")
        self.assertEqual(rec["injected_labels"]["labels_dir"], W.rr.repo_rel(self.tlab))

    def test_val_mode_equals_unwrapped_script(self):
        out = self.root / "gen_val"
        n_log = len(log_rows(self.log))
        GR = load_script("exp2b_generate_reports")
        base = self.gen_argv("val", self.labels, out, "direct", ["--study-list", str(self.c["val_subset_csv"])])
        self.assertEqual(GR.main(base), 0)
        wr = self.gen_argv("val", self.labels, out, "worker", ["--study-list", str(self.c["val_subset_csv"])])
        self.assertEqual(W.main(["generate", "--engine", "exp2b", "--model-id", "G-ENC", "--split", "val", "--"] + wr), 0)
        a = pd.read_csv(out / "direct.csv", dtype=str)
        b = pd.read_csv(out / "worker.csv", dtype=str)
        self.assertTrue(a.equals(b))
        self.assertEqual(len(log_rows(self.log)), n_log)              # val: no access logged
        with self.assertRaises(SystemExit):                       # the unwrapped step-2 script still refuses test
            GR.main(self.gen_argv("test", self.tlab, out, "x", ["--full-split"]))

    def test_exp2_engine_patch_target(self):
        GR2 = load_script("generate_reports")
        self.assertTrue(callable(getattr(GR2, "_log_test_access", None)))


if __name__ == "__main__":
    unittest.main()
