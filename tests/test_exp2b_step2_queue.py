"""Experiment 2b step 2 queue (scripts/exp2b_step2.py): job list, guards, rules. CPU only, no data.

The stage functions are evaluated with every step-2 output path redirected to a temporary
directory, so the tests never depend on (or touch) real run outputs.
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]


def load_script(name):
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Q = load_script("exp2b_step2")


class Sandbox(unittest.TestCase):
    """Redirects the queue's step-2 output paths into a temp dir for each test."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        s2 = self.t / "step2"
        self.patches = [mock.patch.object(Q, k, v) for k, v in {
            "S2": s2, "C2COMP_RUN": s2 / "c2comp_seed20261015", "PROBE_DIR": s2 / "probes",
            "GATE_JSON": s2 / "probes" / "gate.json", "SMOKE_DIR": s2 / "smoke", "SEL_DIR": s2 / "sel",
            "GEN_DIR": s2 / "gen", "LAB_DIR": s2 / "lab", "RG_DIR": s2 / "rg", "EVAL_DIR": s2 / "eval",
            "CLS_DIR": self.t / "classifier", "RESULTS_JSON": self.t / "step2_results.json"}.items()]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def jobs(self, stages=None):
        return [j for name, fn in Q.STAGES if stages is None or name in stages for j in fn(None)]

    def write(self, path: Path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))


class TestJobList(Sandbox):
    def test_val_only_no_test_access(self):
        for j in self.jobs():
            cmd = " ".join(j.argv)
            self.assertNotIn("--test-run", cmd)
            self.assertNotIn("--split test", cmd)
            self.assertNotIn("test", [a.lower() for a in j.argv])
            for o in j.outputs:
                self.assertNotIn("/test", str(o))

    def test_stage_order_and_dry_run_shape(self):
        names = [s for s, _ in Q.STAGES]
        self.assertEqual(names, ["c2comp", "caches", "probe", "smoke", "train", "generate", "select", "extend",
                                 "score", "lstar", "classifier", "summary"])
        ids = [j.id for j in self.jobs()]
        for need in ("train_c2comp", "cache_raddino_train", "cache_raddino_val", "probe_eva", "probe_raddino", "gate",
                     "smoke_G-ENC", "smoke_G-FUSE", "train_G-ENC-align", "train_G-ENC", "train_G-FUSE-align",
                     "train_G-FUSE", "train_G3-C2lab", "krad_seed20261015", "krad_seed20261017", "ensemble_K-ENS2",
                     "ensemble_K-ENS3", "classifier_select", "summary"):
            self.assertIn(need, ids)
        self.assertLess(ids.index("train_G-ENC"), ids.index("train_G-FUSE-align"))
        self.assertLess(ids.index("train_G-FUSE"), ids.index("train_G3-C2lab"))
        self.assertLess(ids.index("train_G3-C2lab"), ids.index("krad_seed20261015"))
        self.assertEqual(len(set(ids)), len(ids))

    def test_jobs_blocked_until_their_inputs_exist(self):
        by = {j.id: j for j in self.jobs()}
        self.assertTrue(by["cache_c2comp_train"].blocked)          # needs the C2-comp checkpoint hash
        self.assertTrue(by["train_G-ENC"].blocked)                 # needs smoke settings
        self.assertTrue(by["gen_G-ENC_seed20261015_valsel_ckpt50"].blocked)
        self.assertIsNone(by["cache_raddino_train"].blocked)

    def test_train_jobs_resumable_capped_and_settings_applied(self):
        self.write(Q.SMOKE_DIR / "G-ENC_settings.json", {"micro_batch": 4, "gen_batch": 32, "finished_utc": "x"})
        by = {j.id: j for j in self.jobs(["train", "generate"])}
        tr = by["train_G-ENC"]
        self.assertIsNone(tr.blocked)
        a = tr.argv
        self.assertEqual(a[a.index("--micro-batch") + 1], "4")
        self.assertEqual(a[a.index("--effective-batch") + 1], "16")
        self.assertEqual(a[a.index("--vram-cap-mib") + 1], str(Q.TRAIN_VRAM_CAP_MIB))
        self.assertIn("--resume", a)
        self.assertEqual(a[a.index("--labels-dir") + 1], Q.rel(Q.LABELS))
        self.assertIn("c2lab_labels_seed20261015", a[a.index("--labels-dir") + 1])
        self.assertTrue(tr.resumable)
        self.assertEqual(tr.env_vars()["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
        al = by["train_G-ENC-align"].argv
        self.assertNotIn("--labels-dir", al)                       # stage 1 is label-free
        g = by["gen_G-ENC_seed20261015_valsel_ckpt50"].argv
        self.assertEqual(g[g.index("--batch-size") + 1], "32")
        self.assertEqual(g[g.index("--vram-cap-mib") + 1], "12288")
        cx = by["chexbert_G-ENC_seed20261015_valsel_ckpt50"]
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", cx.env_vars())  # torch 1.12 env (P12)
        self.assertTrue(by["train_G-FUSE"].blocked)                # its own smoke settings are missing
        self.assertIn("--c2comp-run", by["train_G-FUSE"].argv)

    def test_gate_drops_g_enc_and_sanity_holds_g_fuse(self):
        self.write(Q.GATE_JSON, {"g_enc_go": False, "delta_vs_eva": 0.01})
        arms, why = Q.active_arms()
        self.assertEqual(arms, ["G-FUSE"])
        self.assertIn("P-gate", why["G-ENC"])
        self.assertNotIn("smoke_G-ENC", [j.id for j in self.jobs(["smoke"])])
        self.write(Q.C2COMP_RUN / "run_record.json", {"finished_utc": "x", "checkpoint": {"sha256": "ab" * 32},
                                                      "sanity_check": {"passed": False, "value": 0.79}})
        arms, why = Q.active_arms()
        self.assertEqual(arms, [])
        self.assertIn("user decision", why["G-FUSE"])
        self.assertEqual([j.id for j in self.jobs(["train"])], [])
        self.assertEqual(Q.ci_level(len(arms)), 0.95)

    def test_extend_uses_selected_checkpoint(self):
        self.write(Q.SMOKE_DIR / "G-ENC_settings.json", {"micro_batch": 8, "gen_batch": 40, "finished_utc": "x"})
        self.write(Q.SEL_DIR / "selection_G-ENC.json", {"chosen": "ckpt50", "finished_utc": "x"})
        ids = [j.id for j in self.jobs(["extend"])]
        self.assertIn("gen_G-ENC_seed20261015_offrem_ckpt50", ids)
        self.assertIn("gen_G-ENC_seed20261015_valsel_ckpt50_swap", ids)
        self.assertIn("gen_G1-C2lab_seed20261015_offrem_ckpt100", ids)
        sw = {j.id: j for j in self.jobs(["extend"])}["gen_G-ENC_seed20261015_valsel_ckpt50_swap"]
        self.assertIn("--swap-images-seed", sw.argv)
        rem = {j.id: j for j in self.jobs(["extend"])}["gen_G-ENC_seed20261015_offrem_ckpt50"].argv
        self.assertIn("val_official_validate_remaining.csv", rem[rem.index("--study-list") + 1])
        self.assertIn("experiment2b/subsets/checksums.sha256", rem[rem.index("--checksums") + 1])


class TestRules(unittest.TestCase):
    def d(self, p, lo):
        return {"point": p, "ci_low": lo, "ci_high": p + 0.02}

    def test_decide_arm(self):
        f = Q.decide_arm
        self.assertEqual(f(self.d(0.03, 0.01), self.d(0.02, 0.001), 0.01, 0.01, 0.0, True)["verdict"], "GO")
        self.assertEqual(f(self.d(0.019, 0.01), self.d(0.03, 0.01), 0.01, 0.01, 0.0, True)["verdict"], "NO-GO")  # S1
        self.assertEqual(f(self.d(0.03, 0.0), self.d(0.03, 0.01), 0.01, 0.01, 0.0, True)["verdict"], "NO-GO")    # S1 CI
        self.assertEqual(f(self.d(0.03, 0.01), self.d(0.03, -0.001), 0.01, 0.01, 0.0, True)["verdict"], "NO-GO")  # S2
        self.assertEqual(f(self.d(0.03, 0.01), self.d(0.03, 0.01), 0.0, 0.01, 0.0, True)["verdict"], "NO-GO")    # S3
        self.assertEqual(f(self.d(0.03, 0.01), self.d(0.03, 0.01), 0.01, -0.01, 0.0, True)["verdict"], "NO-GO")  # S3
        self.assertEqual(f(self.d(0.03, 0.01), self.d(0.03, 0.01), 0.01, 0.01, -1e-4, True)["verdict"], "NO-GO")  # S4
        self.assertEqual(f(self.d(0.03, 0.01), self.d(0.03, 0.01), 0.01, 0.01, 0.0, False)["verdict"], "NO-GO")  # S5

    def test_choose_forward(self):
        go = {"decision": {"verdict": "GO"}}
        no = {"decision": {"verdict": "NO-GO"}}
        dl = lambda p: {"delta_vs_Lstar_subset": {"point": p}}  # noqa: E731
        self.assertIsNone(Q.choose_forward({"G-ENC": no, "G-FUSE": no}))
        self.assertEqual(Q.choose_forward({"G-ENC": go | dl(0.05), "G-FUSE": no}), "G-ENC")
        self.assertEqual(Q.choose_forward({"G-ENC": go | dl(0.05), "G-FUSE": go | dl(0.03)}), "G-ENC")
        self.assertEqual(Q.choose_forward({"G-ENC": go | dl(0.05), "G-FUSE": go | dl(0.041)}), "G-FUSE")  # within 0.01
        self.assertEqual(Q.choose_forward({"G-ENC": go | dl(0.03), "G-FUSE": go | dl(0.05)}), "G-FUSE")
        self.assertEqual(Q.ci_level(2), 0.975)

    def test_memory_setting_rules(self):
        self.assertEqual(Q.choose_micro_batch([{"micro_batch": 8, "rc": 0, "peak_reserved_mib": 11000}]), 8)
        self.assertIsNone(Q.choose_micro_batch([{"micro_batch": 8, "rc": 0, "peak_reserved_mib": 12000}]))
        self.assertIsNone(Q.choose_micro_batch([{"micro_batch": 8, "rc": 1, "peak_reserved_mib": None}]))
        self.assertEqual(Q.choose_gen_batch([{"batch": 40, "rc": 1}, {"batch": 32, "rc": 0}]), 32)
        self.assertEqual(Q.MICRO_BATCHES, (8, 4))
        self.assertEqual(Q.GEN_BATCHES, (40, 32, 24))


class TestRunnerAndFreeze(unittest.TestCase):
    def _runner(self, logs):
        return Q.Step2Runner("t", Q.P2.Ctx(runs={}, reductions=()), False, logs=logs, gpu_mem=lambda: 100,
                             phase4_busy=lambda: False, idle_wait_s=0, monitor_interval=0.05,
                             smi_line=lambda: "2026/11/11, 1300 MiB", monitor_prefix="step2")

    def _job(self, t: Path, d: Path):
        rec = d / "run_record.json"
        code = f"import json,pathlib; p=pathlib.Path({str(rec)!r}); p.parent.mkdir(exist_ok=True); " \
               f"p.write_text(json.dumps({{'finished_utc': 'now'}})); import time; time.sleep(0.2)"
        job = Q.Job("j1", "gpu", "base", ["-c", code], [rec], "test", require_finished=True)
        job.clean_dir, job.resumable = d, True
        return job

    def test_resumable_run_dir_is_kept(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            d = t / "run"
            d.mkdir()
            (d / "run_record.json").write_text(json.dumps({"run_id": "x"}))
            (d / "resume_state.pt").write_bytes(b"state")
            job = self._job(t, d)
            self._runner(t).run_job(job)
            self.assertEqual([p.name for p in t.iterdir() if p.name.startswith("run.incomplete-")], [])
            self.assertTrue(job.done())
            st = (t / "t_queue.status").read_text()
            self.assertIn("RESUME j1", st)
            self.assertIn("1300 MiB", (t / "gpu_monitor_step2_j1.log").read_text())

    def test_unresumable_run_dir_is_moved_aside(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            d = t / "run"
            d.mkdir()
            (d / "run_record.json").write_text(json.dumps({"run_id": "x"}))
            self._runner(t).run_job(self._job(t, d))
            self.assertEqual(len([p for p in t.iterdir() if p.name.startswith("run.incomplete-")]), 1)
            self.assertIn("MOVED", (t / "t_queue.status").read_text())

    def test_budget_ceiling_stops_before_gpu_job(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            r = self._runner(t)
            r.budget_gpu_h = 1.0
            (t / "t_queue.status").write_text("FINISH train_x peak_smi_mib=1 peak_torch_mib=1 wall_s=7200 x\n")
            with self.assertRaises(Q.P2.Stop):
                r.run_job(self._job(t, t / "run"))
            self.assertIn("gpu_budget_2.0h_over_1h", (t / "t_queue.status").read_text())

    def test_live_run_requires_committed_design(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            with self.assertRaises(SystemExit):
                Q.check_frozen_design(t / "STEP2_DESIGN.md")              # missing
            subprocess.run(["git", "init", "-q", str(t)], check=True)
            f = t / "STEP2_DESIGN.md"
            f.write_text("frozen\n")
            with mock.patch.object(Q, "REPO", t):
                with self.assertRaises(SystemExit):
                    Q.check_frozen_design(f)                               # not committed
                subprocess.run(["git", "-C", str(t), "add", f.name], check=True)
                subprocess.run(["git", "-C", str(t), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
                               check=True)
                self.assertEqual(len(Q.check_frozen_design(f)), 64)
                f.write_text("edited\n")
                with self.assertRaises(SystemExit):
                    Q.check_frozen_design(f)                               # edited after the commit

    def test_compute_summary_from_status(self):
        with tempfile.TemporaryDirectory() as t:
            st = Path(t) / "s.status"
            st.write_text("FINISH train_G-ENC peak_smi_mib=11000 peak_torch_mib=10000 wall_s=7200 x\n"
                          "FINISH gen_G-ENC_seed20261015_valsel_ckpt50 peak_smi_mib=12000 peak_torch_mib=11000 wall_s=3600 x\n"
                          "FINISH eval_x peak_smi_mib=0 peak_torch_mib=0 wall_s=5 x\n")
            c = Q.compute_summary(st)
            self.assertEqual(c["gpu_hours_total"], 3.0)
            self.assertEqual(c["gpu_hours_by_block"], {"train": 2.0, "gen": 1.0})
            self.assertEqual(c["max_peak_smi_mib"], 12000)


if __name__ == "__main__":
    unittest.main()
