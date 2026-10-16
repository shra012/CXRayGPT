"""Offline tests for xraybench.data (synthetic images and manifest; no MIMIC data)."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from xraybench import data as xd

REPO = Path(__file__).resolve().parents[1]


def make_synthetic_cohort(root: Path, n_per_split=(12, 6, 4), seed=0) -> tuple[Path, Path, str]:
    """Write synthetic grayscale JPEGs + a manifest in the locked-cohort column layout."""
    rng = np.random.default_rng(seed)
    image_root = root / "images"
    rows = []
    k = 0
    for split, n in zip(xd.SPLITS, n_per_split):
        for i in range(n):
            subject = f"1{k // 2:07d}"  # two studies per patient
            study = f"5{k:07d}"
            rel = f"files/p10/p{subject}/s{study}/img{k}.jpg"
            path = image_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            h, w = (int(rng.integers(60, 100)), int(rng.integers(60, 100)))
            img = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
            cv2.imwrite(str(path), img)
            row = {
                "subject_id": subject, "study_id": study, "dicom_id": f"img{k}", "split": split,
                "relative_image_path": rel, "view_position": "PA" if k % 2 else "AP",
                "report_target": "SYNTHETIC",  # text column that must never be loaded
            }
            # one-hot on label (k mod 14) so the label order is checkable
            for j, col in enumerate(xd.LABEL_COLUMNS):
                row[col] = int(j == k % 14)
            rows.append(row)
            k += 1
    frame = pd.DataFrame(rows)
    # shuffle the label column order on disk: the loader must reorder by name
    cols = list(frame.columns)
    label_cols = [c for c in cols if c.startswith("label_")][::-1]
    frame = frame[[c for c in cols if not c.startswith("label_")] + label_cols]
    manifest = root / "manifest.csv"
    frame.to_csv(manifest, index=False)
    return manifest, image_root, xd.sha256_file(manifest)


class SyntheticBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.manifest, cls.image_root, cls.sha = make_synthetic_cohort(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def ds(self, split="train", **kw):
        kw.setdefault("image_size", 64)
        kw.setdefault("expected_sha256", self.sha)
        return xd.LockedCohortDataset(split, manifest_path=self.manifest, image_root=self.image_root, **kw)


class TestLabelOrder(SyntheticBase):
    def test_fixed_order_constants(self):
        self.assertEqual(len(xd.LABELS), 14)
        self.assertEqual(xd.LABELS[8], "No Finding")
        self.assertEqual(list(xd.LABELS), sorted(xd.LABELS))
        self.assertEqual(xd.LABEL_COLUMNS[9], "label_pleural_effusion")
        self.assertEqual(xd.PROB_COLUMNS[13], "prob_support_devices")
        self.assertEqual([xd.LABELS[i] for i in xd.PRIMARY_INDICES], list(xd.PRIMARY_LABELS))
        self.assertEqual(len(xd.PRIMARY_LABELS), 9)

    def test_matches_locked_protocol_json_if_present(self):
        proto = REPO / "experiments/experiment1/locked_cohort/protocol.json"
        if not proto.exists():
            self.skipTest("locked cohort not available")
        self.assertEqual(json.loads(proto.read_text())["label_order"], list(xd.LABELS))

    def test_dataset_label_tensor_order(self):
        ds = self.ds("train")
        for i in range(len(ds)):
            k = int(ds[i]["labels"].argmax())
            self.assertEqual(xd.LABELS[k], xd.LABELS[i % 14])  # train rows are k = 0..11
            self.assertEqual(ds[i]["labels"].shape, (14,))
            self.assertEqual(ds[i]["labels"].dtype, torch.float32)

    def test_report_text_not_loaded(self):
        frame, _ = xd.load_manifest(self.manifest, expected_sha256=self.sha)
        self.assertNotIn("report_target", frame.columns)


class TestSplitGuard(SyntheticBase):
    def test_test_split_refused_by_default(self):
        with self.assertRaises(xd.SplitAccessError):
            self.ds("test")
        with self.assertRaises(xd.SplitAccessError):
            xd.check_split_access("test", allow_test=1)  # only literal True unlocks

    def test_test_split_explicitly_allowed(self):
        self.assertEqual(len(self.ds("test", allow_test=True)), 4)

    def test_augmentation_only_on_train(self):
        with self.assertRaises(ValueError):
            self.ds("val", train=True)

    def test_cache_build_refuses_test(self):
        with self.assertRaises(xd.SplitAccessError):
            xd.build_image_cache("test", 32, manifest_path=self.manifest, image_root=self.image_root,
                                 cache_dir=self.root / "cache", expected_sha256=self.sha)

    def test_manifest_hash_mismatch(self):
        with self.assertRaises(xd.ManifestIntegrityError):
            self.ds("train", expected_sha256="0" * 64)

    def test_frozen_hash_sources_agree(self):
        if not (REPO / "experiments/experiment1/FREEZE.md").exists():
            self.skipTest("freeze record not available")
        self.assertEqual(xd.frozen_manifest_sha256(), xd.LOCKED_MANIFEST_SHA256)

    def test_hflip_forbidden(self):
        with self.assertRaises(ValueError):
            xd.AugmentConfig(hflip=True)


class TestDeterminism(SyntheticBase):
    def test_same_seed_epoch_index_same_image(self):
        a = self.ds("train", train=True, augment_seed=7, normalize=False)
        b = self.ds("train", train=True, augment_seed=7, normalize=False)
        for i in range(len(a)):
            self.assertTrue(torch.equal(a[(i, 3)]["image"], b[(i, 3)]["image"]))

    def test_augmentation_changes_with_epoch_and_seed(self):
        a = self.ds("train", train=True, augment_seed=7, normalize=False)
        c = self.ds("train", train=True, augment_seed=8, normalize=False)
        self.assertFalse(torch.equal(a[(0, 0)]["image"], a[(0, 1)]["image"]))
        self.assertFalse(torch.equal(a[(0, 0)]["image"], c[(0, 0)]["image"]))

    def test_eval_is_unaugmented(self):
        v = self.ds("val", normalize=False)
        self.assertTrue(torch.equal(v[(0, 0)]["image"], v[(0, 5)]["image"]))

    def _batches(self, workers):
        ds = self.ds("train", train=True, augment_seed=3, normalize=False)
        sampler = xd.EpochSampler(len(ds), shuffle=True, seed=11)
        sampler.set_epoch(2)
        loader = DataLoader(ds, batch_size=4, sampler=sampler, num_workers=workers,
                            worker_init_fn=xd.worker_init_fn, generator=xd.loader_generator(11))
        return [(b["index"].clone(), b["image"].clone()) for b in loader]

    def test_independent_of_worker_count(self):
        b0, b2 = self._batches(0), self._batches(2)
        self.assertEqual(len(b0), len(b2))
        for (i0, x0), (i2, x2) in zip(b0, b2):
            self.assertTrue(torch.equal(i0, i2))
            self.assertTrue(torch.equal(x0, x2))

    def test_sampler_shuffle_seeded_per_epoch(self):
        s = xd.EpochSampler(20, shuffle=True, seed=5)
        e0 = [i for i, _ in s]
        self.assertEqual(sorted(e0), list(range(20)))
        self.assertEqual(e0, [i for i, _ in xd.EpochSampler(20, shuffle=True, seed=5)])
        s.set_epoch(1)
        self.assertNotEqual(e0, [i for i, _ in s])
        self.assertEqual([i for i, _ in xd.EpochSampler(5, shuffle=False, seed=0)], list(range(5)))

    def test_patient_subset(self):
        frame, _ = xd.load_manifest(self.manifest, expected_sha256=self.sha)
        train = frame[frame.split == "train"]
        a = xd.patient_subset(train, 0.5, 1)
        self.assertTrue(a.equals(xd.patient_subset(train, 0.5, 1)))
        self.assertEqual(a.subject_id.nunique(), 3)
        full_counts = train.groupby("subject_id").size()
        for sid, n in a.groupby("subject_id").size().items():
            self.assertEqual(n, full_counts[sid])  # whole patients only


class TestTransforms(SyntheticBase):
    def test_shapes_and_dtypes(self):
        for size in (32, 64, 96):
            x = self.ds("train", image_size=size)[0]["image"]
            self.assertEqual(tuple(x.shape), (3, size, size))
            self.assertEqual(x.dtype, torch.float32)
            u = self.ds("train", image_size=size, train=True, normalize=False)[(0, 0)]["image"]
            self.assertEqual(tuple(u.shape), (1, size, size))
            self.assertEqual(u.dtype, torch.uint8)

    def test_gpu_style_normalisation_matches_cpu(self):
        u = self.ds("val", normalize=False)
        f = self.ds("val", normalize=True)
        batch = torch.stack([u[i]["image"] for i in range(3)])
        ref = torch.stack([f[i]["image"] for i in range(3)])
        self.assertTrue(torch.allclose(xd.normalize_batch(batch), ref, atol=1e-6))

    def test_letterbox_pads_symmetrically(self):
        img = np.full((40, 20), 200, dtype=np.uint8)
        out = xd.letterbox_resize(img, 40)
        self.assertEqual(out.shape, (40, 40))
        self.assertTrue((out[:, :10] == 0).all() and (out[:, 30:] == 0).all())
        self.assertTrue((out[:, 10:30] == 200).all())

    def test_return_ids(self):
        item = self.ds("val", return_ids=True)[0]
        self.assertIn("study_id", item)
        self.assertIn("subject_id", item)
        self.assertNotIn("study_id", self.ds("val")[0])

    def test_cache_matches_jpeg_path(self):
        cache = self.root / "cache"
        xd.build_image_cache("train", 48, manifest_path=self.manifest, image_root=self.image_root,
                             cache_dir=cache, workers=2, chunk=5, expected_sha256=self.sha)
        jpeg = self.ds("train", image_size=48, normalize=False)
        cached = self.ds("train", image_size=48, normalize=False, cache_dir=cache)
        self.assertTrue(cached.uses_cache and not jpeg.uses_cache)
        for i in range(len(jpeg)):
            self.assertTrue(torch.equal(jpeg[i]["image"], cached[i]["image"]))
        sub = self.ds("train", image_size=48, normalize=False, cache_dir=cache, subset_fraction=0.5, subset_seed=2)
        sub_j = self.ds("train", image_size=48, normalize=False, subset_fraction=0.5, subset_seed=2)
        for i in range(len(sub)):
            self.assertTrue(torch.equal(sub[i]["image"], sub_j[i]["image"]))
        # a cache for a different size is not picked up
        self.assertFalse(self.ds("train", image_size=64, cache_dir=cache).uses_cache)


if __name__ == "__main__":
    unittest.main()
