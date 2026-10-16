"""G-SMOKE helper logic (no GPU): re-costing rule, nvidia-smi log parsing, dry run."""

import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_script("smoke_qlora")

    def test_recost_matches_design_worked_example(self):
        base = self.mod.recost(500.0, 300.0)
        # DESIGN section 10: everything except generator training ~73 h at g = 300
        self.assertAlmostEqual(base["total_h"] - base["generator_training_h"], 73.2, places=1)
        self.assertAlmostEqual(base["generator_training_h"], 53.2, places=6)
        self.assertEqual(self.mod.recost(360.0, 300.0)["decision"], "go")
        self.assertEqual(self.mod.recost(330.0, 300.0)["decision"], "go_with_R1-R3")
        self.assertEqual(self.mod.recost(280.0, 300.0)["decision"], "stop_and_ask_user")
        slow_gen = self.mod.recost(500.0, 150.0)
        self.assertGreater(slow_gen["total_h"], base["total_h"])

    def test_parse_smi(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "smi.csv"
            p.write_text("2026/10/16 10:00:00.000, 9000, 16384, 95, 70, 120.5, 1500\n"
                         "2026/10/16 10:00:05.000, 14000, 16384, 97, 76, 130.0, 1400\n")
            s = self.mod.parse_smi(p)
            self.assertEqual(s["samples"], 2)
            self.assertEqual(s["peak_memory_used_mib"], 14000)
            self.assertEqual(s["max_temp_c"], 76)
            self.assertEqual(self.mod.parse_smi(Path(d) / "missing.csv"), {"samples": 0})

    def test_dry_run_prints_commands_only(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "smoke"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(self.mod.main(["--dry-run", "--out-dir", str(out), "--build-cache"]), 0)
            text = buf.getvalue()
            self.assertIn("train_generator.py --variant G1", text)
            self.assertIn("--max-minutes 35.0", text)
            self.assertIn("generate_reports.py --source trained", text)
            self.assertIn("--limit 200", text)
            self.assertIn("nvidia-smi", text)
            self.assertFalse(out.exists())
        with self.assertRaises(SystemExit):
            self.mod.main(["--dry-run", "--train-minutes", "10"])


if __name__ == "__main__":
    unittest.main()
