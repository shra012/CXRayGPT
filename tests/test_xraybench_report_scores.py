"""Harness wiring of per-study report scores (RadGraph F1, GREEN) and the report MDD.

Synthetic manifest, label and score files only (no text, no MIMIC data, no models)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from xraybench import evaluate as E  # noqa: E402
from xraybench import green_scorer as GRS  # noqa: E402
from xraybench import radgraph_scorer as RGS  # noqa: E402
from xraybench import report_metrics as R  # noqa: E402
from xraybench import stats as S  # noqa: E402
from test_xraybench_stats import _labels_file, _synthetic_manifest  # noqa: E402


def _score_file(df, split, tmp, name, model, seeds, kind, shift=0.0, seed=0, **meta):
    rng = np.random.default_rng(seed)
    pop = df[df.split == split]
    frames = []
    for s in seeds:
        f = pd.DataFrame({"study_id": pop.study_id.to_numpy(), "split": split, "model_id": model, "seed": s})
        cols = RGS.SCORE_COLUMNS if kind == "radgraph" else GRS.SCORE_COLUMNS
        for c in cols:
            f[c] = np.clip(rng.beta(2, 3, len(pop)) + shift, 0, 1) if not c.startswith("green_") else \
                rng.integers(0, 4, len(pop))
        if kind == "radgraph":
            f["radgraph_model"], f["radgraph_reference"] = meta.get("model", "radgraph"), "report_target"
        else:
            f["green_precision"], f["green_revision"], f["green_reference"] = "4bit", GRS.HF_REVISION, "report_target"
        frames.append(f)
    path = tmp / f"{name}.csv"
    pd.concat(frames).to_csv(path, index=False)
    return path


class TestReportScores(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.df, self.manifest = _synthetic_manifest(self.tmp)
        self.common = ["--manifest", str(self.manifest), "--allow-manifest-mismatch", "--n-boot", "200",
                       "--test-access-log", str(self.tmp / "log.csv"), "--runs-jsonl", str(self.tmp / "runs.jsonl")]
        self.ref = _labels_file(self.df, "val", self.tmp, "ref")
        self.seeds = (1, 2, 3)

    def tearDown(self):
        self._tmp.cleanup()

    def test_evaluate_with_radgraph_and_green(self):
        lab = _labels_file(self.df, "val", self.tmp, "genA", model="A", seeds=self.seeds, noise=0.3)
        rg = _score_file(self.df, "val", self.tmp, "rgA", "A", self.seeds, "radgraph")
        gr = _score_file(self.df, "val", self.tmp, "grA", "A", self.seeds, "green", seed=4)
        out = self.tmp / "res.json"
        self.assertEqual(E.main(["evaluate", "--split", "val", "--gen-labels", str(lab), "--ref-labels",
                                 str(self.ref), "--radgraph-scores", str(rg), "--green-scores", str(gr),
                                 "--out", str(out), *self.common]), 0)
        res = json.loads(out.read_text())
        m = res["report"]["primary"]["u_zero"]["metrics"]
        d = pd.read_csv(rg)
        self.assertAlmostEqual(m["radgraph_f1"]["point"], d.groupby("seed").radgraph_f1_partial.mean().mean())
        self.assertAlmostEqual(m["radgraph_f1_complete"]["point"], d.groupby("seed").radgraph_f1_complete.mean().mean())
        g = pd.read_csv(gr)
        self.assertAlmostEqual(m["green"]["point"], g.groupby("seed").green.mean().mean())
        for k in ("chexbert_micro_f1_14", "chexbert_macro_f1_14", "chexbert_micro_f1_5", "radgraph_f1", "green"):
            self.assertLessEqual(m[k]["ci_low"], m[k]["point"])
            self.assertLessEqual(m[k]["point"], m[k]["ci_high"])
        self.assertIn("radgraph_f1", res["report"]["primary"]["u_zero"]["seed_spread"])
        self.assertEqual(res["report"]["per_study_scores"]["radgraph"]["radgraph_model"], "radgraph")
        self.assertEqual(res["record"]["evaluation"]["scorers"]["radgraph"]["model"], "radgraph")
        self.assertIn(str(rg), res["record"]["evaluation"]["inputs_sha256"])

    def test_evaluate_refusals(self):
        lab = _labels_file(self.df, "val", self.tmp, "genA", model="A", seeds=self.seeds, noise=0.3)
        rg_b = _score_file(self.df, "val", self.tmp, "rgB", "B", self.seeds, "radgraph")
        with self.assertRaisesRegex(E.PredictionError, "not 'A'"):
            E.main(["evaluate", "--split", "val", "--gen-labels", str(lab), "--ref-labels", str(self.ref),
                    "--radgraph-scores", str(rg_b), "--out", str(self.tmp / "x.json"), *self.common])
        rg_2 = _score_file(self.df, "val", self.tmp, "rg2", "A", (1, 2), "radgraph")
        with self.assertRaisesRegex(E.PredictionError, "seeds"):
            E.main(["evaluate", "--split", "val", "--gen-labels", str(lab), "--ref-labels", str(self.ref),
                    "--radgraph-scores", str(rg_2), "--out", str(self.tmp / "x.json"), *self.common])
        with self.assertRaises(SystemExit):
            E.main(["evaluate", "--split", "val", "--predictions", str(lab), "--radgraph-scores", str(rg_2),
                    "--out", str(self.tmp / "x.json"), *self.common])
        bad = pd.read_csv(_score_file(self.df, "val", self.tmp, "rg3", "A", self.seeds, "radgraph"))
        bad.loc[0, "radgraph_model"] = "radgraph-xl"
        bad.to_csv(self.tmp / "rg3.csv", index=False)
        with self.assertRaisesRegex(E.PredictionError, "exactly one radgraph_model"):
            E.main(["evaluate", "--split", "val", "--gen-labels", str(lab), "--ref-labels", str(self.ref),
                    "--radgraph-scores", str(self.tmp / "rg3.csv"), "--out", str(self.tmp / "x.json"), *self.common])

    def test_compare_paired_with_scores(self):
        la = _labels_file(self.df, "val", self.tmp, "genA", model="A", seeds=self.seeds, noise=0.4, seed=1)
        lb = _labels_file(self.df, "val", self.tmp, "genB", model="B", seeds=self.seeds, noise=0.2, seed=2)
        ra = _score_file(self.df, "val", self.tmp, "rgA", "A", self.seeds, "radgraph", seed=1)
        rb = _score_file(self.df, "val", self.tmp, "rgB", "B", self.seeds, "radgraph", shift=0.1, seed=1)
        out = self.tmp / "cmp.json"
        self.assertEqual(E.main(["compare", "--split", "val", "--gen-labels-a", str(la), "--gen-labels-b", str(lb),
                                 "--radgraph-scores-a", str(ra), "--radgraph-scores-b", str(rb),
                                 "--ref-labels", str(self.ref), "--out", str(out), *self.common]), 0)
        res = json.loads(out.read_text())["report"]["u_zero"]
        d = res["paired"]["radgraph_f1"]["delta"]
        da, db = pd.read_csv(ra), pd.read_csv(rb)
        want = db.groupby("seed").radgraph_f1_partial.mean().mean() - da.groupby("seed").radgraph_f1_partial.mean().mean()
        self.assertAlmostEqual(d["point"], want)
        self.assertGreater(d["point"], 0)
        self.assertIn("radgraph_f1", res["holm"]["secondary_metrics"])
        self.assertNotIn("green", res["holm"]["secondary_metrics"])
        self.assertGreater(res["primary"]["delta"]["point"], 0)       # B has less label noise
        with self.assertRaises(SystemExit):   # score kinds must match for A and B
            E.main(["compare", "--split", "val", "--gen-labels-a", str(la), "--gen-labels-b", str(lb),
                    "--radgraph-scores-a", str(ra), "--ref-labels", str(self.ref), "--out", str(out), *self.common])

    def test_report_mdd(self):
        la = _labels_file(self.df, "val", self.tmp, "genA", model="A", seeds=self.seeds, noise=0.4, seed=1)
        lb = _labels_file(self.df, "val", self.tmp, "genB", model="B", seeds=self.seeds, noise=0.3, seed=2)
        out = self.tmp / "mdd.json"
        self.assertEqual(E.main(["mdd", "--endpoint", "chexbert_micro_f1_14", "--gen-labels-a", str(la),
                                 "--gen-labels-b", str(lb), "--ref-labels", str(self.ref), "--alpha", "0.025",
                                 "--out", str(out), "--manifest", str(self.manifest), "--allow-manifest-mismatch",
                                 "--n-boot", "200", "--runs-jsonl", str(self.tmp / "runs.jsonl"),
                                 "--test-access-log", str(self.tmp / "log.csv")]), 0)
        res = json.loads(out.read_text())
        self.assertAlmostEqual(res["z_sum"], 3.0829, places=3)
        self.assertAlmostEqual(res["val"]["mdd"], res["z_sum"] * res["val"]["sd_delta"])
        proj = res["target"]["projection"]
        self.assertEqual(set(proj), {"delta_influence", "label"})
        for p in proj.values():
            self.assertAlmostEqual(p["se_delta_target"], res["val"]["sd_delta"] * np.sqrt(p["n_eff_val"] / p["n_eff_target"]))
        self.assertEqual(res["target"]["mdd_target_conservative"], max(p["mdd"] for p in proj.values()))
        self.assertEqual(res["test_accesses_logged_for_experiment_at_computation"], 0)
        with self.assertRaises(SystemExit):
            E.main(["mdd", "--endpoint", "chexbert_micro_f1_14", "--gen-labels-a", str(la), "--out", str(out),
                    "--manifest", str(self.manifest), "--allow-manifest-mismatch"])

    def test_icc_continuous(self):
        rng = np.random.default_rng(0)
        pidx = np.repeat(np.arange(300), 4)
        x = np.repeat(rng.normal(size=300), 4) + 0.0 * rng.normal(size=1200)
        self.assertAlmostEqual(S.icc_continuous(x, pidx), 1.0, places=6)
        y = rng.normal(size=1200)
        self.assertLess(abs(S.icc_continuous(y, pidx)), 0.1)
        z = np.repeat(rng.normal(size=300), 4) + rng.normal(size=1200)   # true ICC 0.5
        self.assertAlmostEqual(S.icc_continuous(z, pidx), 0.5, delta=0.1)
        self.assertTrue(np.isnan(S.icc_continuous(y, np.arange(1200))))


class TestLabellingCLIs(unittest.TestCase):
    """chexbert-label provenance sidecar and radgraph-annotate (mocked models; made-up text)."""

    TEXTS = ["Small left pleural effusion.", "No acute process.", "", "   ", "Mild cardiomegaly. Small left effusion."]

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.df, self.manifest = _synthetic_manifest(self.tmp)
        n = len(self.df)
        self.df["target_original"] = [self.TEXTS[i % len(self.TEXTS)] for i in range(n)]
        self.df["report_target"] = [self.TEXTS[(i + 1) % len(self.TEXTS)] for i in range(n)]
        self.df.to_csv(self.manifest, index=False)
        self.n_val = int((self.df.split == "val").sum())

    def tearDown(self):
        self._tmp.cleanup()

    def test_chexbert_label_sidecar(self):
        seen = {}

        def fake_label(texts, device="cuda", weights=None, cache_path=None, progress_every=0):
            seen.update(n=len(texts), device=device, cache=cache_path)
            codes = np.array([[len(t) % 4] * 13 + [len(t) % 2] for t in texts], dtype=np.int8)
            return codes, {"sha256": "abc", "n_truncated": 0, "hf_revision": "rev", "dtype": "fp32"}

        saved = R.label_texts_with_chexbert
        R.label_texts_with_chexbert = fake_label
        try:
            out = self.tmp / "sub" / "ref_target_original_val.csv"
            cache = self.tmp / "sub" / "chexbert_cache.npz"
            E.main(["chexbert-label", "--manifest-column", "target_original", "--split", "val", "--manifest",
                    str(self.manifest), "--out", str(out), "--cache", str(cache), "--device", "cpu"])
        finally:
            R.label_texts_with_chexbert = saved
        self.assertEqual(seen, {"n": self.n_val, "device": "cpu", "cache": cache})
        lab = pd.read_csv(out)
        self.assertEqual(list(lab.columns), ["study_id", *E.CHEXBERT_COLUMNS])
        self.assertEqual(len(lab), self.n_val)
        self.assertTrue(lab.study_id.is_monotonic_increasing)
        side = json.loads(Path(str(out) + ".json").read_text())
        self.assertEqual(side["device"], "cpu")
        self.assertEqual(side["rows"], self.n_val)
        self.assertEqual(side["out_sha256"], E.sha256_file(out))
        self.assertEqual((side["manifest_column"], side["split"]), ("target_original", "val"))
        self.assertEqual(side["chexbert"]["sha256"], "abc")
        blob = json.dumps(side)
        self.assertFalse(any(t.strip() and t in blob for t in self.TEXTS))      # no text in the sidecar

    def test_radgraph_annotate_warms_reference_cache(self):
        from test_exp2_radgraph import _toy_backend

        calls = []
        saved = RGS.RadGraphAnnotator

        def annotator(model_type="radgraph", model_root=None, device="cpu", cache_path=None):
            return saved(model_type, backend=_toy_backend(calls), cache_path=cache_path)

        E.RGS.RadGraphAnnotator = annotator
        try:
            cache, summ = self.tmp / "rg.json.gz", self.tmp / "ref.annotate.json"
            E.main(["radgraph-annotate", "--manifest-column", "report_target", "--split", "val", "--manifest",
                    str(self.manifest), "--allow-manifest-mismatch", "--out", str(summ), "--cache", str(cache)])
            s = json.loads(summ.read_text())
            val = self.df[self.df.split == "val"]
            nonempty = [t for t in val.report_target if t.strip()]
            self.assertEqual(s["studies"], len(val))
            self.assertEqual(s["nonempty_texts"], len(nonempty))
            self.assertEqual(s["n_annotated_this_run"], len(set(nonempty)))
            self.assertEqual(s["n_cached_after"], len(set(nonempty)))
            self.assertTrue(s["finished_utc"])
            self.assertEqual(s["cache_sha256"], E.sha256_file(cache))
            # rerun: everything cached
            calls.clear()
            E.main(["radgraph-annotate", "--manifest-column", "report_target", "--split", "val", "--manifest",
                    str(self.manifest), "--allow-manifest-mismatch", "--out", str(summ), "--cache", str(cache)])
            self.assertEqual(calls, [])
            self.assertEqual(json.loads(summ.read_text())["n_annotated_this_run"], 0)
            # radgraph-score with hypotheses identical to texts already seen -> no new model calls
            gen = pd.DataFrame({"study_id": val.study_id.to_numpy(), "split": "val", "model_id": "toyG", "seed": 1,
                                "generated_report": val.report_target.to_numpy()[::-1]})
            gpath = self.tmp / "gen.csv"
            gen.to_csv(gpath, index=False)
            E.main(["radgraph-score", "--predictions", str(gpath), "--split", "val", "--manifest", str(self.manifest),
                    "--allow-manifest-mismatch", "--out", str(self.tmp / "rg.csv"), "--cache", str(cache)])
            self.assertEqual(calls, [])
        finally:
            E.RGS.RadGraphAnnotator = saved


if __name__ == "__main__":
    unittest.main()
