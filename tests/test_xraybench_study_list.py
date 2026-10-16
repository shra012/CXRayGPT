"""Synthetic tests for the P6(7) study-list filter of xraybench.evaluate (CPU, no MIMIC data)."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "tests") not in sys.path:
    sys.path.insert(0, str(REPO / "tests"))

from xraybench import evaluate as E  # noqa: E402
from test_xraybench_stats import _labels_file, _predictions, _synthetic_manifest  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestStudyList(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.log = self.tmp / "test_access_log.csv"
        self.runs = self.tmp / "runs.jsonl"
        self.df, self.manifest = _synthetic_manifest(self.tmp)
        self.checksums = self.tmp / "checksums.sha256"
        self.val_ids = self.df.loc[self.df.split == "val", "study_id"].to_numpy()
        self.test_ids = self.df.loc[self.df.split == "test", "study_id"].to_numpy()
        rng = np.random.default_rng(7)
        self.subset = np.sort(rng.choice(self.val_ids, size=len(self.val_ids) // 2, replace=False))
        self.list_path = self._write_list("val_subset.csv", rng.permutation(self.subset))
        self.common = ["--manifest", str(self.manifest), "--allow-manifest-mismatch", "--n-boot", "100",
                       "--test-access-log", str(self.log), "--runs-jsonl", str(self.runs)]
        self.sl = ["--study-list", str(self.list_path), "--study-list-checksums", str(self.checksums)]

    def tearDown(self):
        self._tmp.cleanup()

    def _write_list(self, name, ids, register=True, extra_cols=True):
        path = self.tmp / name
        frame = pd.DataFrame({"study_id": list(ids)})
        if extra_cols:
            frame["subject_id"] = 0
        frame.to_csv(path, index=False)
        if register:
            with open(self.checksums, "a") as f:
                f.write(f"{_sha(path)}  {name}\n")
        return path

    # ------------------------------------------------------------------ loader
    def test_load_verifies_checksum(self):
        ids, info = E.load_study_list(self.list_path, checksums_path=self.checksums)
        self.assertEqual(sorted(ids.tolist()), self.subset.tolist())
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(info["sha256"], _sha(self.list_path))
        self.assertEqual(info["n_listed"], len(self.subset))
        ids2, _ = E.load_study_list(self.list_path, checksums_path=None, expected_sha256=_sha(self.list_path))
        self.assertEqual(ids.tolist(), ids2.tolist())

    def test_load_refuses_unlisted_mismatch_and_bad_content(self):
        unlisted = self._write_list("unlisted.csv", self.subset, register=False)
        with self.assertRaisesRegex(E.StudyListError, "not listed"):
            E.load_study_list(unlisted, checksums_path=self.checksums)
        with self.assertRaises(E.StudyListError):
            E.load_study_list(unlisted, checksums_path=None)
        tampered = self._write_list("tampered.csv", self.subset)
        with open(tampered, "a") as f:
            f.write(f"{self.val_ids[0]},0\n")
        with self.assertRaisesRegex(E.StudyListError, "mismatch"):
            E.load_study_list(tampered, checksums_path=self.checksums)
        dup = self._write_list("dup.csv", [*self.subset[:3], self.subset[0]])
        with self.assertRaisesRegex(E.StudyListError, "duplicate"):
            E.load_study_list(dup, checksums_path=self.checksums)
        empty = self._write_list("empty.csv", [])
        with self.assertRaisesRegex(E.StudyListError, "empty"):
            E.load_study_list(empty, checksums_path=self.checksums)
        blank = self.tmp / "blank.csv"
        blank.write_text(f"study_id\n{self.subset[0]}\n\"\"\n")
        with open(self.checksums, "a") as f:
            f.write(f"{_sha(blank)}  blank.csv\n")
        with self.assertRaisesRegex(E.StudyListError, "blank"):
            E.load_study_list(blank, checksums_path=self.checksums)
        nocol = self.tmp / "nocol.csv"
        nocol.write_text("sid\n1\n")
        with open(self.checksums, "a") as f:
            f.write(f"{_sha(nocol)}  nocol.csv\n")
        with self.assertRaises(ValueError):
            E.load_study_list(nocol, checksums_path=self.checksums)

    def test_default_checksums_path(self):
        self.assertEqual(E.DEFAULT_STUDY_LIST_CHECKSUMS,
                         REPO / "experiments" / "experiment2" / "subsets" / "checksums.sha256")
        for sub in ("evaluate", "compare", "mdd"):
            argv = [sub, "--a", "a", "--b", "b"] if sub != "evaluate" else [sub]
            if sub != "mdd":
                argv += ["--split", "val"]
            args = E.build_parser().parse_args(argv)
            self.assertIsNone(args.study_list)
            self.assertEqual(args.study_list_checksums, str(E.DEFAULT_STUDY_LIST_CHECKSUMS))

    def test_select_population_restricts_and_refuses_absent(self):
        manifest = self.df
        pop, info = E.select_population(manifest, "val", study_ids=self.subset)
        self.assertEqual(pop["study_id"].tolist(), self.subset.tolist())
        self.assertTrue(info["study_list_applied"])
        self.assertEqual(info["n_studies"], len(self.subset))
        with self.assertRaisesRegex(E.StudyListError, "not in split"):
            E.select_population(manifest, "val", study_ids=[*self.subset, self.test_ids[0]])
        with self.assertRaisesRegex(E.StudyListError, "not in split"):
            E.select_population(manifest, "val", study_ids=[*self.subset, 1])
        _, info0 = E.select_population(manifest, "val")
        self.assertFalse(info0["study_list_applied"])

    # --------------------------------------------------------------------- CLI
    def test_evaluate_with_study_list(self):
        seeds = [1, 2]
        val_full = _predictions(self.df, "val", "modelA", seeds, self.tmp, 0.0, seed=1)
        params = self.tmp / "params.json"
        self.assertEqual(E.main(["evaluate", "--split", "val", "--predictions", str(val_full), "--params-out",
                                 str(params), "--out", str(self.tmp / "full.json"), *self.common]), 0)
        out = self.tmp / "sub.json"
        self.assertEqual(E.main(["evaluate", "--split", "val", "--predictions", str(val_full), "--params", str(params),
                                 "--out", str(out), *self.common, *self.sl]), 0)
        res = json.loads(out.read_text())
        self.assertEqual(res["population"]["n_studies"], len(self.subset))
        sl = res["population"]["study_list"]
        self.assertEqual((sl["path"], sl["sha256"]), (str(self.list_path), _sha(self.list_path)))
        self.assertEqual(res["record"]["data"]["study_list"]["sha256"], _sha(self.list_path))
        self.assertIn(str(self.list_path), res["record"]["evaluation"]["inputs_sha256"])
        runs = [json.loads(l) for l in open(self.runs)]
        self.assertIsNone(runs[0]["data"]["study_list"])
        self.assertEqual(runs[-1]["data"]["study_list"]["path"], str(self.list_path))
        self.assertEqual(runs[-1]["data"]["study_list"]["sha256"], _sha(self.list_path))
        for cov in res["classification"]["coverage"].values():
            self.assertEqual(cov["n_used"], len(self.subset))

        # predictions covering only the listed studies are complete for the filtered population
        d = pd.read_csv(val_full)
        sub_only = self.tmp / "modelA_sub.csv"
        d[d.study_id.isin(self.subset)].to_csv(sub_only, index=False)
        out2 = self.tmp / "sub2.json"
        self.assertEqual(E.main(["evaluate", "--split", "val", "--predictions", str(sub_only), "--params", str(params),
                                 "--out", str(out2), *self.common, *self.sl]), 0)
        res2 = json.loads(out2.read_text())
        self.assertEqual(res2["classification"]["uncalibrated"]["metrics"]["macro_auroc_9"]["point"],
                         res["classification"]["uncalibrated"]["metrics"]["macro_auroc_9"]["point"])
        # ... and still incomplete for the full split
        with self.assertRaises(E.PredictionError):
            E.main(["evaluate", "--split", "val", "--predictions", str(sub_only), "--params", str(params),
                    "--out", str(self.tmp / "bad.json"), *self.common])
        # a listed study missing for one seed is refused
        miss = self.tmp / "modelA_miss.csv"
        dd = d[d.study_id.isin(self.subset)]
        dd[~((dd.seed == 2) & (dd.study_id == self.subset[0]))].to_csv(miss, index=False)
        with self.assertRaisesRegex(E.PredictionError, "seed 2 lacks 1"):
            E.main(["evaluate", "--split", "val", "--predictions", str(miss), "--params", str(params),
                    "--out", str(self.tmp / "bad.json"), *self.common, *self.sl])
        # duplicate listed study for one seed is refused
        dupf = self.tmp / "modelA_dup.csv"
        pd.concat([dd, dd.iloc[:1]]).to_csv(dupf, index=False)
        with self.assertRaisesRegex(E.PredictionError, "duplicate"):
            E.main(["evaluate", "--split", "val", "--predictions", str(dupf), "--params", str(params),
                    "--out", str(self.tmp / "bad.json"), *self.common, *self.sl])
        # in-sample params are still fit on the full val split
        out3 = self.tmp / "sub3.json"
        self.assertEqual(E.main(["evaluate", "--split", "val", "--predictions", str(val_full), "--out", str(out3),
                                 *self.common, *self.sl]), 0)
        self.assertEqual(json.loads(out3.read_text())["classification"]["params"]["sha256"],
                         json.loads(params.read_text())["sha256"])

    def test_refusals(self):
        val_full = _predictions(self.df, "val", "modelA", [1], self.tmp, 0.0, seed=1)
        base = ["evaluate", "--split", "val", "--predictions", str(val_full), *self.common]
        unlisted = self._write_list("unlisted.csv", self.subset, register=False)
        with self.assertRaisesRegex(E.StudyListError, "not listed"):
            E.main([*base, "--out", str(self.tmp / "a.json"), "--study-list", str(unlisted),
                    "--study-list-checksums", str(self.checksums)])
        with open(self.list_path, "a") as f:
            f.write(f"{self.val_ids[0]},0\n")
        with self.assertRaisesRegex(E.StudyListError, "mismatch"):
            E.main([*base, "--out", str(self.tmp / "b.json"), *self.sl])
        absent = self._write_list("absent.csv", [*self.subset[:5], self.test_ids[0]])
        with self.assertRaisesRegex(E.StudyListError, "not in split"):
            E.main([*base, "--out", str(self.tmp / "c.json"), "--study-list", str(absent),
                    "--study-list-checksums", str(self.checksums)])
        self.assertFalse(any((self.tmp / n).exists() for n in ("a.json", "b.json", "c.json")))
        self.assertFalse(self.runs.exists())

    def test_test_split_guard_unchanged(self):
        seeds = [1]
        val_full = _predictions(self.df, "val", "modelA", seeds, self.tmp, 0.0, seed=1)
        test_full = _predictions(self.df, "test", "modelA", seeds, self.tmp, 0.0, seed=2)
        params = self.tmp / "params.json"
        E.main(["evaluate", "--split", "val", "--predictions", str(val_full), "--params-out", str(params),
                "--out", str(self.tmp / "v.json"), *self.common])
        test_list = self._write_list("test_subset.csv", self.test_ids[::2])
        tl = ["--study-list", str(test_list), "--study-list-checksums", str(self.checksums)]
        out = self.tmp / "t.json"
        # no --test-run: refused, nothing logged
        rc = E.main(["evaluate", "--split", "test", "--predictions", str(test_full), "--params", str(params),
                     "--out", str(out), *self.common, *tl])
        self.assertEqual(rc, 3)
        self.assertFalse(self.log.exists() or out.exists())
        # bad list checksum on test: refused before the access is logged
        bad = self._write_list("test_bad.csv", self.test_ids[::2], register=False)
        with self.assertRaises(E.StudyListError):
            E.main(["evaluate", "--split", "test", "--predictions", str(test_full), "--params", str(params),
                    "--test-run", "--reason", "unit", "--out", str(out), *self.common,
                    "--study-list", str(bad), "--study-list-checksums", str(self.checksums)])
        self.assertFalse(self.log.exists())
        rc = E.main(["evaluate", "--split", "test", "--predictions", str(test_full), "--params", str(params),
                     "--test-run", "--reason", "unit test subset", "--out", str(out), *self.common, *tl])
        self.assertEqual(rc, 0)
        rows = list(csv.DictReader(open(self.log)))
        self.assertEqual(len(rows), 1)
        res = json.loads(out.read_text())
        self.assertEqual(res["population"]["n_studies"], len(self.test_ids[::2]))
        self.assertEqual(res["record"]["evaluation"]["test_access_id"], rows[0]["access_id"])
        self.assertEqual(res["record"]["data"]["study_list"]["sha256"], _sha(test_list))
        # a val list on the test split: listed studies absent from the split
        with self.assertRaisesRegex(E.StudyListError, "not in split"):
            E.main(["evaluate", "--split", "test", "--predictions", str(test_full), "--params", str(params),
                    "--test-run", "--reason", "unit", "--out", str(self.tmp / "t2.json"), *self.common, *self.sl])

    def test_compare_and_mdd_with_study_list(self):
        seeds = [1, 2]
        val_a = _predictions(self.df, "val", "modelA", seeds, self.tmp, 0.0, seed=1)
        val_b = _predictions(self.df, "val", "modelB", seeds, self.tmp, 1.0, seed=3)
        out = self.tmp / "cmp.json"
        self.assertEqual(E.main(["compare", "--split", "val", "--a", str(val_a), "--b", str(val_b), "--out", str(out),
                                 *self.common, *self.sl]), 0)
        res = json.loads(out.read_text())
        self.assertEqual(res["population"]["n_studies"], len(self.subset))
        self.assertEqual(res["population"]["study_list"]["sha256"], _sha(self.list_path))
        self.assertEqual(res["record"]["data"]["study_list"]["path"], str(self.list_path))
        # report comparison on the subset with label files covering only the listed studies
        sub_df = self.df[~((self.df.split == "val") & ~self.df.study_id.isin(self.subset))]
        ref = _labels_file(sub_df, "val", self.tmp, "ref_sub")
        ga = _labels_file(sub_df, "val", self.tmp, "ga_sub", model="gA", seeds=(1, 2), seed=1, noise=0.4)
        gb = _labels_file(sub_df, "val", self.tmp, "gb_sub", model="gB", seeds=(1, 2), seed=2, noise=0.1)
        out_r = self.tmp / "rcmp.json"
        self.assertEqual(E.main(["compare", "--split", "val", "--gen-labels-a", str(ga), "--gen-labels-b", str(gb),
                                 "--ref-labels", str(ref), "--out", str(out_r), *self.common, *self.sl]), 0)
        self.assertGreater(json.loads(out_r.read_text())["report"]["u_zero"]["primary"]["delta"]["point"], 0)
        out_e = self.tmp / "rep.json"
        self.assertEqual(E.main(["evaluate", "--split", "val", "--gen-labels", str(ga), "--ref-labels", str(ref),
                                 "--out", str(out_e), *self.common, *self.sl]), 0)
        self.assertEqual(json.loads(out_e.read_text())["population"]["n_studies"], len(self.subset))
        with self.assertRaises(E.PredictionError):  # same files without the list: incomplete
            E.main(["evaluate", "--split", "val", "--gen-labels", str(ga), "--ref-labels", str(ref),
                    "--out", str(self.tmp / "bad.json"), *self.common])
        # MDD on the subset
        out_m = self.tmp / "mdd.json"
        self.assertEqual(E.main(["mdd", "--a", str(val_a), "--b", str(val_b), "--out", str(out_m), "--manifest",
                                 str(self.manifest), "--allow-manifest-mismatch", "--n-boot", "100",
                                 "--test-access-log", str(self.log), "--runs-jsonl", str(self.runs), *self.sl]), 0)
        mdd = json.loads(out_m.read_text())
        self.assertEqual(mdd["val_population"]["n_studies"], len(self.subset))
        self.assertEqual(mdd["val_population"]["study_list"]["sha256"], _sha(self.list_path))
        self.assertEqual(mdd["record"]["data"]["study_list"]["sha256"], _sha(self.list_path))
        runs = [json.loads(l) for l in open(self.runs)]
        self.assertTrue(all(r["data"]["study_list"]["sha256"] == _sha(self.list_path) for r in runs))
        self.assertFalse(self.log.exists())

    def test_cli_script_help_lists_option(self):
        out = subprocess.run([sys.executable, str(REPO / "scripts" / "evaluate_predictions.py"), "evaluate", "--help"],
                             cwd=str(REPO), capture_output=True, text=True, check=True,
                             env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        self.assertIn("--study-list", out.stdout)
        self.assertIn("--study-list-checksums", out.stdout)


if __name__ == "__main__":
    unittest.main()
