"""Experiment 2 gate G-ACCESS writer (scripts/exp2_pipeline.py g-access) on synthetic access logs only."""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import exp2_pipeline as P  # noqa: E402

FIELDS = ("access_id", "timestamp_utc", "experiment", "analysis", "model_id", "seeds", "split", "reason",
          "git_commit", "git_dirty", "config_hash", "inputs_sha256")
ANALYSIS = {"cache": "feature_cache", "labels": "inference", "cls_inference": "inference",
            "generation": "generation", "evaluation": "evaluate"}


def write_log(path: Path, plan, *, drop=0, extra=(), other_experiment=3):
    rows = [{"access_id": f"a{i}", "experiment": "experiment2", "analysis": ANALYSIS[p["kind"]], "split": "test",
             "reason": P._reason(p), "model_id": p["model"]} for i, p in enumerate(plan[drop:])]
    rows += list(extra)
    rows += [{"access_id": f"x{i}", "experiment": "experiment3", "analysis": "generation", "split": "test",
              "reason": "Exp 3"} for i in range(other_experiment)]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


class GAccessTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.plan = P.test_access_plan(None)
        self.assertEqual(len(self.plan), 53)

    def tearDown(self):
        self._tmp.cleanup()

    def run_cmd(self, log, out):
        err, so = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(so):
            rc = P.main(["g-access", "--log", str(log), "--out", str(out)])
        return rc, err.getvalue()

    def test_passes_and_writes_record(self):
        log, out = self.d / "log.csv", self.d / "G_ACCESS.json"
        write_log(log, self.plan)
        self.assertEqual(self.run_cmd(log, out)[0], 0)
        rec = json.loads(out.read_text())
        self.assertEqual((rec["gate"], rec["passed"], rec["planned"], rec["logged"]), ("G-ACCESS", True, 53, 53))
        self.assertEqual(rec["logged_by_kind"], {"cache": 1, "inference": 27, "generation": 23, "evaluation": 2})
        # the Experiment 3 gate accepts it (record + log agree)
        import run_experiment3 as X

        self.assertEqual(X.g_access_status(out, log), (True, "ok"))
        # never overwritten
        self.assertEqual(self.run_cmd(log, out)[0], 3)

    def test_refuses_when_counts_differ(self):
        out = self.d / "G_ACCESS.json"
        cases = {
            "missing": dict(drop=1),
            "extra": dict(extra=[{"access_id": "z", "experiment": "experiment2", "analysis": "generation",
                                  "split": "test", "reason": "rerun"}]),
        }
        for name, kw in cases.items():
            log = self.d / f"{name}.csv"
            write_log(log, self.plan, **kw)
            rc, err = self.run_cmd(log, out)
            self.assertEqual(rc, 2, name)
            self.assertIn("logged", err)
            self.assertFalse(out.exists())

    def test_refuses_on_kind_mismatch_or_bad_rows(self):
        out = self.d / "G_ACCESS.json"
        log = self.d / "kind.csv"
        write_log(log, self.plan)
        rows = list(csv.DictReader(open(log)))
        rows[0]["analysis"] = "generation"            # a cache access logged as a generation
        rows[1]["reason"] = ""
        with open(log, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        rc, err = self.run_cmd(log, out)
        self.assertEqual(rc, 2)
        self.assertIn("per-kind", err)
        self.assertIn("no reason", err)
        self.assertFalse(out.exists())
        self.assertEqual(self.run_cmd(self.d / "no_log.csv", out)[0], 2)


if __name__ == "__main__":
    unittest.main()
