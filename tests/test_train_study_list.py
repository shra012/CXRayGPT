"""Offline tests for frozen study-list subsets (``--train-study-list``; synthetic data only)."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from xraybench import data as xd

from test_xraybench_data import make_synthetic_cohort

REPO = Path(__file__).resolve().parents[1]


def load_trainer():
    spec = importlib.util.spec_from_file_location("train_image_classifier", REPO / "scripts" / "train_image_classifier.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class StudyListBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.manifest, cls.image_root, cls.sha = make_synthetic_cohort(cls.root)
        frame = pd.read_csv(cls.manifest, dtype={"study_id": "string", "subject_id": "string"})
        cls.train_ids = frame.loc[frame["split"] == "train", "study_id"].tolist()
        cls.val_ids = frame.loc[frame["split"] == "val", "study_id"].tolist()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def write_list(self, name, ids, register=True, checksums="checksums.sha256"):
        path = self.root / name
        pd.DataFrame({"study_id": ids, "subject_id": ["x"] * len(ids), "patient_order_rank": range(len(ids))}).to_csv(
            path, index=False
        )
        ck = self.root / checksums
        if register:
            lines = [ln for ln in (ck.read_text().splitlines() if ck.exists() else []) if not ln.endswith(f"  {name}")]
            lines.append(f"{xd.sha256_file(path)}  {name}")
            ck.write_text("\n".join(lines) + "\n")
        return path, ck

    def ds(self, split="train", **kw):
        kw.setdefault("image_size", 32)
        kw.setdefault("expected_sha256", self.sha)
        return xd.LockedCohortDataset(split, manifest_path=self.manifest, image_root=self.image_root, **kw)


class TestLoadStudyList(StudyListBase):
    def test_verified_list_is_read(self):
        ids = self.train_ids[:4]
        path, ck = self.write_list("ok.csv", ids)
        got, sha = xd.load_study_list(path, checksums_path=ck)
        self.assertEqual(got, ids)
        self.assertEqual(sha, xd.sha256_file(path))

    def test_checksum_mismatch_refused(self):
        path, ck = self.write_list("tampered.csv", self.train_ids[:4])
        with open(path, "a") as fh:
            fh.write(f"{self.train_ids[5]},x,99\n")
        with self.assertRaisesRegex(xd.StudyListError, "mismatch"):
            xd.load_study_list(path, checksums_path=ck)

    def test_unlisted_file_refused(self):
        path, ck = self.write_list("unregistered.csv", self.train_ids[:2], register=False)
        if not ck.exists():
            ck.write_text("")
        with self.assertRaisesRegex(xd.StudyListError, "not listed"):
            xd.load_study_list(path, checksums_path=ck)

    def test_requires_a_hash_source(self):
        path, _ = self.write_list("nohash.csv", self.train_ids[:2], register=False)
        with self.assertRaises(xd.StudyListError):
            xd.load_study_list(path)

    def test_duplicates_refused(self):
        path, ck = self.write_list("dup.csv", [self.train_ids[0], self.train_ids[0]])
        with self.assertRaisesRegex(xd.StudyListError, "duplicate"):
            xd.load_study_list(path, checksums_path=ck)


class TestDatasetRestriction(StudyListBase):
    def test_restricts_rows_in_manifest_order(self):
        wanted = [self.train_ids[i] for i in (7, 1, 4)]  # list order must not matter
        ds = self.ds(subset_study_ids=wanted)
        self.assertEqual(len(ds), 3)
        self.assertEqual(ds.study_ids, [self.train_ids[i] for i in (1, 4, 7)])
        full = self.ds()
        for j, sid in enumerate(ds.study_ids):
            k = full.study_ids.index(sid)
            np.testing.assert_array_equal(ds.labels[j].numpy(), full.labels[k].numpy())
            np.testing.assert_array_equal(ds.load_base_image(j), full.load_base_image(k))

    def test_val_study_in_train_list_refused(self):
        with self.assertRaisesRegex(xd.StudyListError, "not in this split"):
            self.ds(subset_study_ids=[self.train_ids[0], self.val_ids[0]])

    def test_unknown_study_refused(self):
        with self.assertRaises(xd.StudyListError):
            self.ds(subset_study_ids=["99999999"])

    def test_exclusive_with_fraction(self):
        with self.assertRaises(ValueError):
            self.ds(subset_study_ids=self.train_ids[:2], subset_fraction=0.5, subset_seed=1)

    def test_cache_rows_follow_subset(self):
        cache = self.root / "cache"
        xd.build_image_cache("train", 32, manifest_path=self.manifest, image_root=self.image_root,
                             cache_dir=cache, workers=1, expected_sha256=self.sha)
        wanted = [self.train_ids[i] for i in (2, 9)]
        cached = self.ds(subset_study_ids=wanted, cache_dir=cache)
        plain = self.ds(subset_study_ids=wanted)
        self.assertTrue(cached.uses_cache)
        for j in range(len(wanted)):
            np.testing.assert_array_equal(cached.load_base_image(j), plain.load_base_image(j))


class TestTrainerOption(StudyListBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.trainer = load_trainer()

    def args(self, *extra):
        return self.trainer.parse_args(["--model", "densenet121", *extra])

    def test_default_is_full_train(self):
        args = self.args()
        self.assertIsNone(self.trainer.load_train_study_list(args))
        rec = self.trainer.subset_record(args, None, self.ds())
        self.assertEqual(rec["type"], "full_locked_train")

    def test_list_recorded_with_sha(self):
        path, ck = self.write_list("trainer_ok.csv", self.train_ids[:6])
        args = self.args("--train-study-list", str(path), "--study-list-checksums", str(ck))
        info = self.trainer.load_train_study_list(args)
        self.assertEqual(info["sha256"], xd.sha256_file(path))
        ds = self.ds(subset_study_ids=info["study_ids"])
        rec = self.trainer.subset_record(args, info, ds)
        self.assertEqual(rec["type"], "study_list")
        self.assertEqual(rec["sha256"], xd.sha256_file(path))
        self.assertEqual(rec["n_studies"], 6)
        self.assertEqual(rec["n_patients"], 3)
        self.assertNotIn("study_ids", rec)

    def test_bad_checksum_exits(self):
        path, ck = self.write_list("trainer_bad.csv", self.train_ids[:3])
        path.write_text(path.read_text() + f"{self.train_ids[4]},x,9\n")
        args = self.args("--train-study-list", str(path), "--study-list-checksums", str(ck))
        with self.assertRaises(SystemExit):
            self.trainer.load_train_study_list(args)

    def test_exclusive_with_train_fraction(self):
        path, ck = self.write_list("trainer_frac.csv", self.train_ids[:3])
        args = self.args("--train-study-list", str(path), "--study-list-checksums", str(ck), "--train-fraction", "0.5")
        with self.assertRaises(SystemExit):
            self.trainer.load_train_study_list(args)

    def test_frozen_subset_files_match_checksums(self):
        """The real subset CSVs (when present locally) must match the tracked checksums."""
        subsets = REPO / "experiments" / "experiment2" / "subsets"
        ck = subsets / "checksums.sha256"
        for name in ("generator_train_40pct.csv", "a6_train_prefix50.csv"):
            if not (subsets / name).exists():
                self.skipTest("subset CSVs are not available locally (gitignored)")
            self.assertEqual(xd.sha256_file(subsets / name), xd.checksum_for(ck, name))


if __name__ == "__main__":
    unittest.main()
