"""Experiment 3 worker (scripts/exp3_worker.py): pixel stats, perturbed-feature cache, classifier sensitivity,
RadGraph pairs and the render check, on a synthetic cohort with a fake encoder (CPU, no MIMIC data)."""
import argparse
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))

try:
    import torch
    import torchvision  # noqa: F401
    import cv2  # noqa: F401
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

if HAVE:
    import exp2_fixtures as fx
    import exp3_worker as W
    from xraybench import perturbations as pt
    from xraybench import visual_features as vf


class FakeEncoder:
    """Deterministic stand-in for the frozen ViT/Q-Former: a function of the P6 tensor only."""

    def encode(self, images, want_vit=False):
        x = images.flatten(1)[:, :768].float()
        return {"qformer": x[:, None, :].expand(-1, 32, -1).contiguous()}


@unittest.skipUnless(HAVE, "torch / torchvision / cv2 not installed")
class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        c = fx.make_cohort(root / "cohort", n_val_patients=4)
        f = c["frame"].copy()
        hw = [cv2.imread(str(c["image_root"] / p), cv2.IMREAD_GRAYSCALE).shape for p in f["relative_image_path"]]
        f["ledger_height_stored"] = [h for h, _ in hw]
        f["ledger_width_stored"] = [w for _, w in hw]
        f.to_csv(c["manifest"], index=False)
        cls.c, cls.frame = c, f
        cls.sha = hashlib.sha256(Path(c["manifest"]).read_bytes()).hexdigest()
        cls.root = root
        cls.val = f[f["split"] == "val"].reset_index(drop=True)
        cls.cache_root = root / "cache"
        fx.make_feature_caches(cls.cache_root, f, cls.sha, splits=("val",))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def common(self, split="val"):
        return ["--split", split, "--manifest", str(self.c["manifest"]), "--manifest-sha256", self.sha,
                "--image-root", str(self.c["image_root"])]

    def _pert_manifest(self):
        rows = [{"key": "B", "kind": "blank", "study_id": "", "subject_id": "",
                 "params_json": json.dumps({"value": 120.0, "shape": [64, 64]})}]
        for r in self.val.iloc[:2].itertuples():
            rows.append({"key": f"noise|{r.study_id}", "kind": "noise", "study_id": r.study_id,
                         "subject_id": r.subject_id, "params_json": json.dumps({"mean": 120.0, "sd": 50.0, "seed": 1})})
        r = self.val.iloc[0]
        rel = [[20, 22, 32, 34]]
        excl = [[18, 20, 34, 36]]
        for region in ("OR", "OI"):
            rows.append({"key": f"occlusion|{r.study_id}|synthetic|{region}|mean", "kind": "occlusion",
                         "study_id": r.study_id, "subject_id": r.subject_id,
                         "params_json": json.dumps({"region": region, "fill": "mean", "relevant_rects": rel,
                                                    "exclusion_rects": excl, "seed": 20261015,
                                                    "match_key": f"{r.study_id}|synthetic"})})
        p = self.root / "perturbations.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        return p

    def _cache(self, out):
        args = W.parse_args(["cache-perturbed", *self.common(), "--perturbations", str(self._pert_manifest()),
                             "--out", str(out), "--device", "cpu", "--precision", "fp32", "--workers", "0",
                             "--batch-size", "2"])
        args.encoder_factory = FakeEncoder
        self.assertEqual(W.cmd_cache_perturbed(args), 0)

    def test_pixel_stats(self):
        out = self.root / "px.json"
        self.assertEqual(W.main(["pixel-stats", *self.common(), "--out", str(out), "--workers", "1"]), 0)
        rec = json.loads(out.read_text())
        allpx = np.concatenate([pt.load_stored_gray(self.c["image_root"] / p).ravel().astype(float)
                                for p in self.val["relative_image_path"]])
        self.assertAlmostEqual(rec["mean"], float(allpx.mean()), places=6)
        self.assertAlmostEqual(rec["sd"], float(allpx.std()), places=6)
        self.assertEqual(rec["n_images"], len(self.val))
        with self.assertRaises(SystemExit):
            W.main(["pixel-stats", *self.common("val")[:0], "--split", "test", "--out", str(out)])

    def test_cache_perturbed_matches_the_p6_path(self):
        out = self.root / "pcache" / "val"
        self._cache(out)
        meta = json.loads((out / "meta.json").read_text())
        self.assertTrue(meta["complete"])
        self.assertIn("finished_utc", meta)
        real = pd.read_csv(out.parent / "val.realised.csv", dtype=str, keep_default_na=False)
        self.assertEqual(set(real["ok"]), {"1"})
        cache = vf.FeatureCache(out, split="val")
        enc = FakeEncoder()
        paths = self.frame.set_index("study_id")
        for _, r in real.iterrows():
            img = W.perturbed_image(r, self.c["image_root"], paths)
            want = enc.encode(pt.p6_tensor(img)[None])["qformer"][0].numpy().astype(np.float16)
            np.testing.assert_array_equal(cache.get([r["key"]])[0], want)
        oi = real[real["key"].str.contains("\\|OI\\|")].iloc[0]
        rects = json.loads(oi["params_json"])["rects"]
        self.assertFalse(any(pt._intersects(tuple(rects[0]), (18, 20, 34, 36)) for _ in [0]))
        with self.assertRaises(Exception):          # a complete cache is never overwritten
            self._cache(out)

    def test_test_split_needs_the_guard(self):
        from xraybench.evaluate import TestAccessError

        args = W.parse_args(["cache-perturbed", *self.common("test"), "--perturbations", str(self._pert_manifest()),
                             "--out", str(self.root / "t"), "--device", "cpu"])
        with self.assertRaises(TestAccessError):
            W.cmd_cache_perturbed(args)

    def test_classify_c4lab_and_c1(self):
        from xraybench import cached_classifiers as cc
        from xraybench import models_cnn

        out = self.root / "pc2" / "val"
        self._cache(out)
        real = out.parent / "val.realised.csv"
        studies = self.root / "studies.csv"
        self.val[["study_id"]].to_csv(studies, index=False)
        run = self.root / "c4lab_run"
        run.mkdir()
        torch.manual_seed(0)
        m = cc.build_model("C4")
        torch.save({"trainable_state": cc.state_dict_trainable(m)}, run / "best.pt")
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, size=(40, 14))
        y[0], y[1] = 1, 0
        params = cc.fit_label_params(y, rng.random((40, 14)), 20261015)
        (run / "params.json").write_text(json.dumps(params, default=float))
        o = self.root / "cls" / "C4-lab.csv"
        self.assertEqual(W.main(["classify", *self.common(), "--model", "C4-lab", "--seed", "20261015",
                                 "--run-dir", str(run), "--realised", str(real), "--studies", str(studies),
                                 "--perturbed-cache", str(out), "--cache-root", str(self.cache_root),
                                 "--device", "cpu", "--out", str(o)]), 0)
        df = pd.read_csv(o)
        self.assertEqual(len(df), len(self.val) + 5)
        self.assertTrue(df["key"].str.startswith("orig|").sum() == len(self.val))
        self.assertIn("pred_edema", df.columns)
        self.assertTrue(((df["prob_edema"] >= 0) & (df["prob_edema"] <= 1)).all())
        rec = json.loads(Path(str(o) + ".json").read_text())
        self.assertIn("finished_utc", rec)
        c1 = self.root / "c1_run"
        c1.mkdir()
        net = models_cnn.build_model("densenet121", pretrained=False)
        torch.save({"model": net.state_dict()}, c1 / "best.pt")
        o1 = self.root / "cls" / "C1.csv"
        self.assertEqual(W.main(["classify", *self.common(), "--model", "C1", "--seed", "20261015", "--run-dir",
                                 str(c1), "--realised", str(real), "--studies", str(studies), "--device", "cpu",
                                 "--out", str(o1)]), 0)
        self.assertEqual(len(pd.read_csv(o1)), len(self.val) + 5)

    def test_radgraph_pairs(self):
        from test_exp2_radgraph import _toy_backend
        from xraybench import radgraph_scorer as RGS

        ids = self.val["study_id"].tolist()
        cond = pd.DataFrame({"row_key": [f"S|{ids[0]}", f"SW|{ids[0]}", f"FP|{ids[1]}"],
                             "condition": ["S", "SW", "FP"], "study_id": [ids[0], ids[0], ids[1]],
                             "donor_study_id": [ids[2], ids[3], ""]})
        gen = pd.DataFrame({"study_id": cond["study_id"], "row_key": cond["row_key"], "condition": cond["condition"],
                            "generated_report": ["Small left effusion.", "Clear lungs.", "Edema."]})
        c0 = pd.DataFrame({"study_id": ids, "generated_report": ["Mild cardiomegaly."] * len(ids)})
        paths = {}
        for n, df in (("cond", cond), ("gen", gen), ("c0", c0)):
            paths[n] = self.root / f"rg_{n}.csv"
            df.to_csv(paths[n], index=False)
        out = self.root / "rg_out.csv"
        args = W.parse_args(["radgraph-exp3", *self.common(), "--generations", str(paths["gen"]), "--conditions",
                             str(paths["cond"]), "--c0", str(paths["c0"]), "--device", "cpu", "--out", str(out)])
        args.annotator = RGS.RadGraphAnnotator(backend=_toy_backend([]), cache_path=self.root / "rgcache.json.gz")
        self.assertEqual(W.cmd_radgraph_exp3(args), 0)
        df = pd.read_csv(out)
        pairs = set(zip(df["row_key"], df["pair"]))
        self.assertIn((f"S|{ids[0]}", "donor_ref"), pairs)
        self.assertIn((f"SW|{ids[0]}", "c0"), pairs)
        self.assertIn((f"C0|{ids[0]}", "donor_ref_SW"), pairs)
        self.assertNotIn(f"FP|{ids[1]}", set(df["row_key"]))        # outside the RadGraph scope
        self.assertIn("radgraph_f1_partial", df.columns)
        self.assertNotIn("generated_report", df.columns)

    def test_realised_level_and_fallback_evaluation(self):
        out = self.root / "pc4" / "val"
        self._cache(out)
        real = pd.read_csv(out.parent / "val.realised.csv", dtype=str, keep_default_na=False)
        oi = real[real["key"].str.contains("\\|OI\\|")]
        self.assertTrue(set(oi["level"]) <= {"1", "2", "3"})
        self.assertTrue({float(x) for x in oi["matched"]} <= {0.0, 1.0})
        audit = self.root / "audit_val.csv"
        self.val[["study_id", "subject_id"]].to_csv(audit, index=False)
        res_path = self.root / "fallback.json"
        self.assertEqual(W.main(["evaluate-fallback", *self.common(), "--perturbations", str(self._pert_manifest()),
                                 "--audit", str(audit), "--n-mscxr-like", "6", "--out", str(res_path)]), 0)
        res = json.loads(res_path.read_text())
        self.assertEqual(res["pipeline_synthetic_boxes"]["n_pairs"], 1)
        self.assertEqual(res["mscxr_like_boxes"]["n_pairs"], 6)
        self.assertEqual(sum(res["mscxr_like_boxes"]["by_level"].values()), 6)
        self.assertEqual(set(res["mscxr_like_boxes"]["by_size_class"]), {"small", "medium", "large"})
        self.assertEqual(set(res["mscxr_like_boxes"]["by_level"]), {"1", "2", "3", "4"})
        self.assertLessEqual(res["mscxr_like_boxes"]["intensity_matched"], res["mscxr_like_boxes"]["included"])

    def test_render_check(self):
        out = self.root / "pc3" / "val"
        self._cache(out)
        d = self.root / "render"
        self.assertEqual(W.main(["render-check", *self.common(), "--realised", str(out.parent / "val.realised.csv"),
                                 "--n", "5", "--out-dir", str(d)]), 0)
        self.assertEqual(len(list(d.glob("check_*.png"))), 1)


if __name__ == "__main__":
    unittest.main()
