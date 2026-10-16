"""Visual feature cache: deterministic transform, resumable writes, index/sha manifest, test guard."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from xraybench import visual_backbone as vb
from xraybench import visual_features as vf
from xraybench.data import SplitAccessError

import exp2_fixtures as fx

REPO = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeEncoder:
    """Deterministic stand-in for VisualBackbone: features are functions of the pixels."""

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.w_q = torch.randn(3, 768, generator=g)
        self.w_v = torch.randn(3, 1408, generator=g)
        self.calls = 0

    def encode(self, images, want_vit=True):
        self.calls += 1
        m = images.mean(dim=(2, 3))                       # (B, 3)
        out = {"qformer": (m @ self.w_q)[:, None, :].expand(-1, 32, -1)}
        if want_vit:
            out["vit"] = (m @ self.w_v)[:, None, :].expand(-1, 257, -1)
        return out


class TestTransform(unittest.TestCase):
    def test_blip2_eval_is_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            c = fx.make_cohort(Path(d), n_train_patients=1, n_gen_patients=1, n_val_patients=1, n_test_patients=1)
            path = c["image_root"] / c["frame"]["relative_image_path"].iloc[0]
            for name in vb.TRANSFORMS:
                tf = vb.build_image_transform(name)
                a, b = tf(path), tf(path)
                self.assertEqual(tuple(a.shape), (3, 224, 224))
                self.assertTrue(torch.equal(a, b))
                self.assertTrue(torch.allclose(a[0] * vb.CLIP_STD[0] + vb.CLIP_MEAN[0],
                                               a[1] * vb.CLIP_STD[1] + vb.CLIP_MEAN[1], atol=1e-5))  # grey x3
            self.assertEqual(vb.DEFAULT_TRANSFORM, "blip2_eval_224")


class TestCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.c = fx.make_cohort(self.root)
        self.mod = load_script("cache_visual_features")

    def tearDown(self):
        self.tmp.cleanup()

    def writer(self, kinds=("qformer", "vit"), split="train"):
        rows = self.c["frame"][self.c["frame"]["split"] == split].reset_index(drop=True)
        d = vf.split_dir(self.root / "cache", vf.cache_tag(self.c["manifest_sha"], "blip2_eval_224", "fp32"), split,
                         with_vit="vit" in kinds)
        cfg = {"split": split, "subset": None, "transform": "blip2_eval_224", "precision": "fp32",
               "manifest_sha256": self.c["manifest_sha"]}
        return rows, vf.FeatureCacheWriter(d, rows["study_id"].tolist(), rows["subject_id"].tolist(), kinds=kinds,
                                           config=cfg), cfg, d

    def test_resume_index_and_checksums(self):
        rows, w, cfg, d = self.writer()
        enc = FakeEncoder()
        stats = self.mod.build_cache(w, rows["relative_image_path"].tolist(), self.c["image_root"], encoder=enc,
                                     transform="blip2_eval_224", batch_size=4, workers=0, max_batches=2)
        self.assertEqual(stats["written"], 8)
        self.assertEqual(len(w.pending_rows()), len(rows) - 8)
        with self.assertRaises(vf.FeatureCacheError):
            w.finalize()
        with self.assertRaises(vf.FeatureCacheError):                 # incomplete caches are unreadable
            vf.FeatureCache(d, split="train")
        del w
        # resume with the same configuration; a changed configuration is refused
        with self.assertRaises(vf.FeatureCacheError):
            vf.FeatureCacheWriter(d, rows["study_id"].tolist(), rows["subject_id"].tolist(), kinds=("qformer", "vit"),
                                  config=cfg | {"precision": "fp16"})
        w2 = vf.FeatureCacheWriter(d, rows["study_id"].tolist(), rows["subject_id"].tolist(), kinds=("qformer", "vit"),
                                   config=cfg)
        stats2 = self.mod.build_cache(w2, rows["relative_image_path"].tolist(), self.c["image_root"], encoder=enc,
                                      transform="blip2_eval_224", batch_size=4, workers=0)
        self.assertEqual(stats2["pending_at_start"], len(rows) - 8)
        meta = w2.finalize()
        self.assertTrue(meta["complete"])
        cache = vf.FeatureCache(d, split="train", verify_sha=True)
        self.assertEqual(cache.study_ids, rows["study_id"].tolist())        # manifest order
        idx = pd.read_csv(d / "index.csv", dtype=str)
        self.assertEqual(list(idx.columns), ["row", "study_id", "subject_id"])
        sums = (d / "checksums.sha256").read_text().split()
        self.assertIn("qformer.f16", sums)
        self.assertIn("vit.f16", sums)
        # the resumed cache equals a single-pass build
        tf = vb.build_image_transform("blip2_eval_224")
        x = torch.stack([tf(self.c["image_root"] / p) for p in rows["relative_image_path"]])
        ref = FakeEncoder().encode(x)["qformer"].numpy().astype(np.float16)
        np.testing.assert_array_equal(cache.get(rows["study_id"].tolist()), ref)
        self.assertEqual(cache.get([rows["study_id"][3]], "vit").shape, (1, 257, 1408))
        with self.assertRaises(vf.FeatureCacheError):
            cache.get(["no_such_study"])
        with self.assertRaises(vf.FeatureCacheError):
            vf.FeatureCache(d, split="val")                                   # split recorded in meta
        # tampering is caught by verify_sha
        arr = np.memmap(d / "qformer.f16", dtype=np.float16, mode="r+")
        arr[0] = arr[0] + 1
        arr.flush()
        del arr
        with self.assertRaises(vf.FeatureCacheError):
            vf.FeatureCache(d, split="train", verify_sha=True)
        with self.assertRaises(vf.FeatureCacheError):                         # completed caches are not rewritten
            vf.FeatureCacheWriter(d, rows["study_id"].tolist(), rows["subject_id"].tolist(), kinds=("qformer", "vit"),
                                  config=cfg)

    def test_locate_and_test_guard(self):
        fx.make_feature_caches(self.root / "cache2", self.c["frame"], self.c["manifest_sha"], splits=("train", "val", "test"))
        kw = dict(manifest_sha=self.c["manifest_sha"], transform="blip2_eval_224", precision="fp16",
                  cache_root=self.root / "cache2")
        ids = self.c["frame"].loc[self.c["frame"]["split"] == "val", "study_id"].tolist()
        self.assertEqual(len(vf.locate_cache("val", "qformer", ids, **kw)), len(ids))
        with self.assertRaises(vf.FeatureCacheError):
            vf.locate_cache("val", "vit", ids, **kw)
        # a ViT-token cache built later for the same split lands in its own directory (no collision)
        vit_dirs = fx.make_feature_caches(self.root / "cache2", self.c["frame"], self.c["manifest_sha"],
                                          splits=("val",), kinds=("vit",))
        self.assertTrue(vit_dirs["val"].name.endswith("__vit"))
        self.assertEqual(vf.locate_cache("val", "vit", ids, **kw).dir, vit_dirs["val"])
        self.assertEqual(vf.locate_cache("val", "qformer", ids, **kw).kinds, ["qformer"])
        gen_ids = pd.read_csv(self.c["generator_csv"], dtype=str)["study_id"].tolist()
        sub = fx.make_feature_caches(self.root / "cache2", self.c["frame"], self.c["manifest_sha"], splits=("train",),
                                     kinds=("vit",), subset_name="generator_train_40pct", study_ids=gen_ids)
        self.assertEqual(vf.locate_cache("train", "vit", gen_ids, **kw).dir, sub["train"])
        all_train = self.c["frame"].loc[self.c["frame"]["split"] == "train", "study_id"].tolist()
        with self.assertRaises(vf.FeatureCacheError):          # the subset cache lacks non-generator studies
            vf.locate_cache("train", "vit", all_train, **kw)
        with self.assertRaises(SplitAccessError):
            vf.locate_cache("test", "qformer", [], **kw)
        with self.assertRaises(SplitAccessError):
            vf.open_cache("test", **kw)
        test_ids = self.c["frame"].loc[self.c["frame"]["split"] == "test", "study_id"].tolist()
        self.assertEqual(len(vf.locate_cache("test", "qformer", test_ids, allow_test=True, **kw)), len(test_ids))
        self.assertEqual(vf.DEFAULT_TEST_CACHE_ROOT.name, "exp2_visual_test")
        self.assertNotEqual(vf.DEFAULT_TEST_CACHE_ROOT, vf.DEFAULT_CACHE_ROOT)

    def test_script_refuses_test_without_guard(self):
        from xraybench.evaluate import TestAccessError

        with self.assertRaises(TestAccessError):
            self.mod.main(["--split", "test", "--manifest", str(self.c["manifest"]),
                           "--manifest-sha256", self.c["manifest_sha"], "--device", "cpu", "--precision", "fp32",
                           "--cache-root", str(self.root / "c3")])
        with self.assertRaises(TestAccessError):           # --test-run without a reason is refused too
            self.mod.main(["--split", "test", "--test-run", "--manifest", str(self.c["manifest"]),
                           "--manifest-sha256", self.c["manifest_sha"], "--device", "cpu", "--precision", "fp32",
                           "--cache-root", str(self.root / "c3")])
        self.assertFalse((self.root / "c3").exists())


if __name__ == "__main__":
    unittest.main()
