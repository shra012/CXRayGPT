"""Phase 5-7 orchestration (scripts/exp2_pipeline.py): CPU tests with synthetic files only.

Covers run discovery, the A13 checkpoint rule (ties -> ckpt100), the G5 RAG rule, merging,
the job plans (counts, envs, reductions R1-R3), the queue runner (skip-if-done restart,
stop on failure, Phase 4 lock, VRAM limit; fake nvidia-smi) and the Phase 7 printed
test-access plan (53 entries). Nothing here runs a model or touches real run directories
(the wrappers are only exercised in --dry-run / print mode)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import exp2_pipeline as P  # noqa: E402


def _make_run(root: Path, name: str, finished=True, ckpt100=True):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    if ckpt100:
        (d / "ckpt100.pt").write_bytes(b"x")
    rec = {"checkpoints": [{"tag": "ckpt50", "path": f"{name}/ckpt50.pt", "sha256": "a" * 64},
                           {"tag": "ckpt100", "path": f"{name}/ckpt100.pt", "sha256": "b" * 64}]}
    if finished:
        rec["finished_utc"] = "20261017T000000Z"
    (d / "run_record.json").write_text(json.dumps(rec))
    return d


def _report_json(path: Path, value: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"report": {"primary": {"u_zero": {"metrics": {
        "chexbert_micro_f1_14": {"point": value}}}}}}))


def _cls_json(path: Path, value: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"classification": {"uncalibrated": {"metrics": {"macro_auroc_9": {"point": value}}}}}))


class _Patched(unittest.TestCase):
    """Redirect every output path of the module into a temp dir."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.saved = {}
        for name in ("RUNS", "GEN_DIR", "SCORING", "LAB_DIR", "RG_DIR", "EVAL_DIR", "SEL_DIR", "MERGED_DIR",
                     "PARAMS_DIR", "RESULTS", "SELECTION_JSON", "RAG_JSON", "PREDICTIONS", "LOGS"):
            self.saved[name] = getattr(P, name)
        P.RUNS = self.tmp / "runs"
        P.GEN_DIR = P.RUNS / "generations"
        P.SCORING = P.RUNS / "scoring"
        P.LAB_DIR, P.RG_DIR, P.EVAL_DIR = P.SCORING / "chexbert", P.SCORING / "radgraph", P.SCORING / "eval"
        P.SEL_DIR, P.MERGED_DIR, P.PARAMS_DIR = P.SCORING / "selection", P.SCORING / "merged", P.SCORING / "params"
        P.RESULTS, P.PREDICTIONS, P.LOGS = self.tmp / "results", self.tmp / "predictions", self.tmp / "logs"
        P.SELECTION_JSON, P.RAG_JSON = P.SEL_DIR / "sel.json", P.SEL_DIR / "rag.json"
        self.saved_py = dict(P.PY)
        for k in P.PY:
            P.PY[k] = sys.executable
        self.saved_discover = P.discover_runs

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(P, k, v)
        P.PY.clear()
        P.PY.update(self.saved_py)
        P.discover_runs = self.saved_discover
        self._tmp.cleanup()


class TestDiscoveryAndRules(_Patched):
    def test_discover_runs(self):
        root = self.tmp / "runs"
        _make_run(root, "G1_seed20261015_A")
        _make_run(root, "G1_seed20261015_B")                      # second complete dir: first one wins
        _make_run(root, "G1_seed20261016_A", ckpt100=False)
        _make_run(root, "G0b_seed20261015_A", finished=False)
        _make_run(root, "G2_seed20261015_A.incomplete-20261017T000000Z")
        _make_run(root, "G4_seed20261015_smoke")
        _make_run(root, "C1_seed20261015_A")
        found = P.discover_runs(root)
        self.assertEqual(list(found), [("G1", 20261015)])
        self.assertEqual(found[("G1", 20261015)].name, "G1_seed20261015_A")

    def test_choose_tie_rule(self):
        self.assertEqual(P.choose(0.40, 0.40), "ckpt100")
        self.assertEqual(P.choose(0.41, 0.40), "ckpt50")
        self.assertEqual(P.choose(0.39, 0.40), "ckpt100")

    def test_select_checkpoints(self):
        runs = {(v, s): _make_run(P.RUNS, f"{v}_seed{s}_X") for v in P.GENERATORS for s in P.SEEDS}
        P.discover_runs = lambda runs_dir=None: runs
        for v in P.GENERATORS:
            for s in P.SEEDS:
                _report_json(P.EVAL_DIR / f"{P.sel_name(v, s, 'ckpt50')}.json", 0.30 if s != 20261016 else 0.35)
                _report_json(P.EVAL_DIR / f"{P.sel_name(v, s, 'ckpt100')}.json", 0.30 if s != 20261017 else 0.25)
                if v in P.MULTITASK:
                    _cls_json(P.EVAL_DIR / f"{v}-cls_seed{s}_ckpt50.json", 0.80)
                    _cls_json(P.EVAL_DIR / f"{v}-cls_seed{s}_ckpt100.json", 0.79 if s == 20261015 else 0.80)
        out = self.tmp / "sel.json"
        self.assertEqual(P.main(["select-checkpoints", "--out", str(out)]), 0)
        sel = json.loads(out.read_text())
        self.assertTrue(sel["complete"])
        self.assertEqual(sel["generators"]["G1"]["20261015"]["chosen"], "ckpt100")     # tie
        self.assertEqual(sel["generators"]["G0b"]["20261016"]["chosen"], "ckpt50")
        self.assertEqual(sel["generators"]["G3"]["20261017"]["chosen"], "ckpt50")
        self.assertEqual(sel["generators"]["G2"]["20261015"]["checkpoint_sha256"], "b" * 64)
        self.assertEqual(sel["classifiers"]["G1-cls"]["20261015"]["chosen"], "ckpt50")
        self.assertEqual(sel["classifiers"]["G4-cls"]["20261016"]["chosen"], "ckpt100")  # tie
        os.remove(P.EVAL_DIR / f"{P.sel_name('G3', 20261017, 'ckpt50')}.json")
        self.assertEqual(P.main(["select-checkpoints", "--out", str(out)]), 2)
        self.assertEqual(P.main(["select-checkpoints", "--out", str(out), "--allow-partial"]), 0)
        self.assertEqual(json.loads(out.read_text())["missing"], ["G3 seed 20261017"])

    def test_select_rag(self):
        P.SEL_DIR.mkdir(parents=True)
        P.SELECTION_JSON.write_text(json.dumps({"generators": {"G1": {"20261015": {"chosen": "ckpt50"}}}}))
        grid = [(3, "sentence600"), (3, "char400"), (5, "sentence600"), (5, "char400")]
        for (k, c), v in zip(grid, (0.31, 0.33, 0.33, 0.30)):
            _report_json(P.EVAL_DIR / f"G5_top{k}_{c}_seed20261015_valsel_ckpt50.json", v)
        out = self.tmp / "rag.json"
        self.assertEqual(P.main(["select-rag", "--out", str(out), "--grid",
                                 ",".join(f"{k}:{c}" for k, c in grid)]), 0)
        self.assertEqual(json.loads(out.read_text())["chosen"], {"top_k": 3, "chunking": "char400"})   # tie -> earlier
        os.remove(P.EVAL_DIR / "G5_top5_char400_seed20261015_valsel_ckpt50.json")
        self.assertEqual(P.main(["select-rag", "--out", str(out), "--grid",
                                 ",".join(f"{k}:{c}" for k, c in grid)]), 2)

    def test_merge(self):
        import pandas as pd
        files = []
        for s in (1, 2, 3):
            f = self.tmp / f"l{s}.csv"
            pd.DataFrame({"study_id": [10, 11], "model_id": "G1", "seed": s, "v": [0, 1]}).to_csv(f, index=False)
            files.append(str(f))
        out = self.tmp / "m.csv"
        self.assertEqual(P.main(["merge", "--out", str(out), *files]), 0)
        self.assertEqual(len(pd.read_csv(out)), 6)
        with self.assertRaises(SystemExit):
            P.main(["merge", "--out", str(out), files[0], files[0]])        # same seed twice
        bad = self.tmp / "bad.csv"
        pd.DataFrame({"study_id": [10], "model_id": "G2", "seed": 9, "v": [0]}).to_csv(bad, index=False)
        with self.assertRaises(SystemExit):
            P.main(["merge", "--out", str(out), files[0], str(bad)])


class TestPlans(_Patched):
    def _ctx(self, reductions=P.REDUCTIONS):
        runs = {(v, s): _make_run(P.RUNS, f"{v}_seed{s}_X") for v in P.GENERATORS for s in P.SEEDS}
        return P.Ctx(runs, tuple(reductions))

    def test_phase5_selection_plan(self):
        jobs = P.stage_5sel_jobs(self._ctx())
        self.assertEqual(len(jobs), 2 + 5 * 3 * 2 * 3 + 2 * 3 * 2)
        self.assertEqual(len({j.id for j in jobs}), len(jobs))
        gens = [j for j in jobs if j.id.startswith("gen_")]
        self.assertEqual(len(gens), 30)
        for j in gens:
            v = j.id.split("_")[1]
            self.assertEqual("--labels-dir" in j.argv, v in P.INJECTED)
            self.assertEqual(j.resource, "gpu")
            self.assertEqual(j.env_vars()["CUDA_VISIBLE_DEVICES"], "0")
            self.assertNotIn("--split", j.argv)                     # default val subset, never test
            self.assertNotIn("--full-split", j.argv)
        for j in jobs:
            self.assertNotIn("test", [a for a in j.argv if a == "test"])
            if j.resource == "cpu":
                self.assertEqual(j.env_vars()["CUDA_VISIBLE_DEVICES"], "")
        evals = [j for j in jobs if j.id.startswith("eval_G") and "valsel" in j.id]
        self.assertTrue(all("--study-list" in j.argv for j in evals))
        self.assertIsNone(jobs[2].blocked)
        ctx = P.Ctx({}, P.REDUCTIONS)
        self.assertTrue(all(j.blocked for j in P.stage_5sel_jobs(ctx) if j.id.startswith(("gen_", "eval_G"))))
        self.assertEqual(len(set(ctx.missing)), 15)

    def test_phase5_fullval_reductions(self):
        P.SEL_DIR.mkdir(parents=True)
        P.SELECTION_JSON.write_text(json.dumps({"generators": {v: {str(s): {"chosen": "ckpt100"} for s in P.SEEDS}
                                                               for v in P.GENERATORS}}))
        jobs = P.stage_5full_jobs(self._ctx())
        ids = [j.id for j in jobs]
        self.assertFalse(any("valfull" in i for i in ids))                       # R1
        self.assertEqual(sum(i.startswith("gen_G5_") for i in ids), 2)            # R2
        ext = [j for j in jobs if j.id.startswith("gen_EXT")][0]
        self.assertEqual(ext.argv[ext.argv.index("--limit") + 1], "200")          # R3
        self.assertTrue(all(j.blocked is None for j in jobs))
        jobs2 = P.stage_5full_jobs(self._ctx(reductions=()))
        ids2 = [j.id for j in jobs2]
        self.assertEqual(sum(i.startswith("gen_") and "valfull" in i for i in ids2), 6)
        self.assertEqual(sum(i.startswith("gen_G5_") for i in ids2), 4)
        ext2 = [j for j in jobs2 if j.id.startswith("gen_EXT")][0]
        self.assertEqual(ext2.argv[ext2.argv.index("--limit") + 1], "500")
        g2inj = [j for j in jobs if j.id.startswith("gen_G2inj")][0]
        self.assertIn("G2+inj", g2inj.argv)
        self.assertIn("--labels-dir", g2inj.argv)
        self.assertEqual(P.parse_reductions(["R1"]), ("R2", "R3"))
        with self.assertRaises(SystemExit):
            P.parse_reductions(["R9"])

    def test_phase6_plan_blocked_without_selection(self):
        jobs = P.stage_6_merge_eval(self._ctx()) + P.stage_6_mdd(self._ctx())
        self.assertTrue(all(j.blocked for j in jobs if "cls_C" not in j.id))
        prep = [j for j in P.stage_6_mdd(self._ctx()) if j.id == "mdd_prep"][0]
        self.assertIn("--study-list", prep.argv)                                 # R1: val subset
        self.assertEqual(prep.argv[prep.argv.index("--alpha") + 1], "0.025")
        prep_full = [j for j in P.stage_6_mdd(self._ctx(reductions=())) if j.id == "mdd_prep"][0]
        self.assertNotIn("--study-list", prep_full.argv)
        planning = [j for j in P.stage_6_mdd(self._ctx()) if j.id.startswith("mdd_report_")]
        self.assertEqual(len(planning), 5)
        self.assertEqual(planning[0].argv[planning[0].argv.index("--alpha") + 1], "0.01")
        cls = [j for j in P.stage_6_mdd(self._ctx()) if j.id.startswith("mdd_cls_")]
        self.assertEqual(len(cls), 6)                                            # A17: C1-512 dropped

    def test_phase6_radgraph_reference_job(self):
        jobs = P.stage_6_radgraph(self._ctx())
        ref = jobs[0]
        self.assertEqual(ref.id, "radgraph_ref_report_target_val")
        self.assertEqual((ref.resource, ref.env), ("cpu", "xrb-radgraph"))
        self.assertEqual(ref.argv[ref.argv.index("--manifest-column") + 1], "report_target")   # P9 reference
        self.assertEqual(ref.argv[ref.argv.index("--device") + 1], "cpu")
        self.assertEqual(ref.env_vars()["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(ref.outputs, [P.RG_DIR / "ref_report_target_val.annotate.json"])
        self.assertFalse(ref.done())
        ref.outputs[0].parent.mkdir(parents=True, exist_ok=True)
        ref.outputs[0].write_text(json.dumps({"studies": 3}))                  # no finished_utc: not done
        self.assertFalse(ref.done())
        ref.outputs[0].write_text(json.dumps({"studies": 3, "finished_utc": "2026-10-18T00:00:00Z"}))
        self.assertTrue(ref.done())
        self.assertTrue(jobs[1].blocked)                                          # no generations yet
        P.GEN_DIR.mkdir(parents=True, exist_ok=True)
        (P.GEN_DIR / "G1_seed20261015_valsel_ckpt50.csv").write_text("x")
        jobs = P.stage_6_radgraph(self._ctx())
        self.assertEqual([j.id for j in jobs], ["radgraph_ref_report_target_val",
                                                "radgraph_G1_seed20261015_valsel_ckpt50"])

    def test_test_plan(self):
        plan = P.test_access_plan()
        self.assertEqual(len(plan), 53)
        self.assertEqual(P.planned_count(), 53)
        kinds = {}
        for p in plan:
            kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
        self.assertEqual(kinds, {"cache": 1, "labels": 3, "cls_inference": 24, "generation": 23, "evaluation": 2})
        self.assertFalse(any("C1-512" in p["model"] for p in plan))
        out = self.tmp / "plan.json"
        self.assertEqual(P.main(["test-plan", "--json", str(out)]), 0)
        self.assertEqual(json.loads(out.read_text())["count"], 53)


class TestRunner(_Patched):
    def _job(self, jid, code, out=None, resource="cpu"):
        return P.Job(jid, resource, "base", ["-c", code], [out] if out else [], jid)

    def _runner(self, stages, **kw):
        ctx = P.Ctx({}, P.REDUCTIONS)
        kw.setdefault("phase4_busy", lambda: False)
        kw.setdefault("gpu_mem", lambda: 100)
        r = P.Runner("testphase", ctx, False, logs=P.LOGS, monitor_interval=0.05, **kw)
        return r, r.run(stages)

    def _status(self):
        return [l.split()[0] for l in (P.LOGS / "testphase_queue.status").read_text().splitlines()]

    def test_run_skip_and_stop(self):
        out1 = self.tmp / "o1.txt"
        good = self._job("good", f"open({str(out1)!r}, 'w').write('x')", out1)
        _, rc = self._runner([("s", lambda ctx: [good])])
        self.assertEqual(rc, 0)
        self.assertTrue(out1.exists())
        self.assertEqual(self._status(), ["QUEUE_START", "STAGE", "START", "EXIT", "FINISH", "QUEUE_DONE"])
        _, rc = self._runner([("s", lambda ctx: [good])])                  # restart: skipped
        self.assertEqual(rc, 0)
        self.assertIn("SKIP", self._status()[6:])
        bad = self._job("bad", "import sys; sys.exit(3)", self.tmp / "o2.txt")
        never = self._job("never", f"open({str(self.tmp / 'o3.txt')!r}, 'w')", self.tmp / "o3.txt")
        _, rc = self._runner([("s", lambda ctx: [bad, never])])
        self.assertEqual(rc, 1)
        self.assertFalse((self.tmp / "o3.txt").exists())
        self.assertIn("STOPPED reason=bad_exit_3", (P.LOGS / "testphase_queue.status").read_text())
        noout = self._job("noout", "pass", self.tmp / "o4.txt")
        _, rc = self._runner([("s", lambda ctx: [noout])])
        self.assertEqual(rc, 1)
        self.assertIn("noout_exit_0_without_outputs", (P.LOGS / "testphase_queue.status").read_text())
        log = (P.LOGS / "testphase_good.log").read_text()
        self.assertTrue(log.startswith("# CUDA_VISIBLE_DEVICES=''"))

    def test_gpu_guards(self):
        out = self.tmp / "g.txt"
        gj = self._job("gpujob", f"import time; time.sleep(0.3); open({str(out)!r}, 'w')", out, "gpu")
        _, rc = self._runner([("s", lambda ctx: [gj])], phase4_busy=lambda: True)
        self.assertEqual(rc, 1)
        self.assertIn("phase4_queue_running", (P.LOGS / "testphase_queue.status").read_text())
        self.assertFalse(out.exists())
        _, rc = self._runner([("s", lambda ctx: [gj])], gpu_mem=lambda: None)
        self.assertIn("nvidia_smi_unavailable", (P.LOGS / "testphase_queue.status").read_text())
        _, rc = self._runner([("s", lambda ctx: [gj])], gpu_mem=lambda: 900)
        self.assertEqual(rc, 0)
        self.assertIn("peak_smi_mib=900", (P.LOGS / "testphase_queue.status").read_text())
        out.unlink()
        calls = {"n": 0}

        def mem():
            calls["n"] += 1
            return 100 if calls["n"] == 1 else 15000      # idle before the job, over the limit during it
        _, rc = self._runner([("s", lambda ctx: [gj])], gpu_mem=mem)
        self.assertEqual(rc, 1)
        self.assertIn("gpujob_peak_vram_15000MiB", (P.LOGS / "testphase_queue.status").read_text())

    def test_blocked_and_missing(self):
        j = self._job("b", "pass")
        j.blocked = "needs x"
        _, rc = self._runner([("s", lambda ctx: [j])])
        self.assertEqual(rc, 1)

        def stage(ctx):
            ctx.missing.append("G1 seed 1")
            return []
        _, rc = self._runner([("s", stage)])
        self.assertEqual(rc, 1)
        self.assertIn("incomplete_runs", (P.LOGS / "testphase_queue.status").read_text())

    def test_dry_run_writes_nothing(self):
        ctx = P.Ctx({}, P.REDUCTIONS)
        j = self._job("x", f"open({str(self.tmp / 'x.txt')!r}, 'w')", self.tmp / "x.txt", "gpu")
        rc = P.Runner("dry", ctx, True, logs=P.LOGS, phase4_busy=lambda: True).run([("s", lambda c: [j])])
        self.assertEqual(rc, 0)
        self.assertFalse(P.LOGS.exists())
        self.assertFalse((self.tmp / "x.txt").exists())


class TestWrappers(unittest.TestCase):
    def test_wrappers_print_only(self):
        env = {**os.environ, "XRB_BASE_PYTHON": sys.executable, "CUDA_VISIBLE_DEVICES": ""}
        out = subprocess.run(["bash", str(REPO / "scripts" / "run_phase7_test_plan.sh")], cwd=str(REPO), env=env,
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("planned accesses: 53", out.stdout)
        for w in ("run_phase5_selection.sh", "run_phase5_fullval.sh", "run_phase6_scoring.sh"):
            out = subprocess.run(["bash", str(REPO / "scripts" / w), "--dry-run"], cwd=str(REPO), env=env,
                                 capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr[-500:])
            self.assertIn("[dry-run status] QUEUE_DONE", out.stdout)
            self.assertNotIn("--split test", out.stdout)


class TestP10DefaultReductions(unittest.TestCase):
    def test_r1_not_applied_by_default(self):
        self.assertEqual(P.parse_reductions([]), ("R2", "R3"))
        self.assertEqual(P.parse_reductions(["R2"]), ("R3",))


class TestP12AllocatorEnv(unittest.TestCase):
    def test_expandable_segments_only_for_torch2_envs(self):
        self.assertIsNone(P.Job("a", "gpu", "xraygpt", ["x"], []).env_vars().get("PYTORCH_CUDA_ALLOC_CONF"))
        self.assertEqual(P.Job("b", "gpu", "xrb-llm", ["x"], []).env_vars()["PYTORCH_CUDA_ALLOC_CONF"],
                         "expandable_segments:True")


if __name__ == "__main__":
    unittest.main()
