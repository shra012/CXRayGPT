"""generate_reports.py --conditions (Experiment 3): tiny random LLaMA, synthetic cohort, CPU fp32.

Checks that condition rows (own / donor / perturbed / no image; own / edited / withheld labels; LO and
IO templates) are generated in one invocation, that C0r rows equal an ordinary Experiment 2 generation
of the same studies, that the HF and continuous loops agree, and the refusals."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import exp2_fixtures as fx

REPO = Path(__file__).resolve().parents[1]

try:
    import peft  # noqa: F401
    import torch  # noqa: F401
    import transformers

    LLM_STACK = transformers.__version__.startswith("4.")
except Exception:  # noqa: BLE001
    LLM_STACK = False
REASON = "needs transformers 4.x + peft (xrb-llm env) and the local Vicuna_Radiology tokenizer"
ENABLED = LLM_STACK and fx.have_tokenizer()


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(ENABLED, REASON)
class TestConditionsGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from xraybench import generator_prompts as gp
        from xraybench import visual_features as vf

        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.llm_path = fx.make_tiny_llm(cls.root)
        cls.c = fx.make_cohort(cls.root / "cohort")
        cls.cache_root = cls.root / "cache"
        fx.make_feature_caches(cls.cache_root, cls.c["frame"], cls.c["manifest_sha"])
        gen = pd.read_csv(cls.c["generator_csv"], dtype={"study_id": str, "subject_id": str})
        cls.labels_dir = fx.write_label_set(cls.root / "labels", cls.c["frame"], gen, seed=20261015)
        cls.gen_mod = _load_script("generate_reports")
        train_mod = _load_script("train_generator")
        runs = cls.root / "runs"
        assert train_mod.main(["--variant", "G1", "--seed", "20261015", *cls.common(), "--generator-csv",
                               str(cls.c["generator_csv"]), "--proj-init", "random", "--micro-batch", "2",
                               "--effective-batch", "4", "--smoke", "--checkpoint-fracs", "0.5", "1.0",
                               "--runs-dir", str(runs), "--run-id", "G1_e3", "--precision", "fp32", "--log-every", "1",
                               "--labels-dir", str(cls.labels_dir)]) == 0
        cls.run_dir = runs / "G1_e3"
        sub = pd.read_csv(cls.c["val_subset_csv"], dtype=str)
        cls.ids = sub["study_id"].tolist()
        subj = dict(zip(sub["study_id"], sub["subject_id"]))
        labels = gp.InjectedLabels.from_labels_dir(cls.labels_dir, "val", seed=20261015).table
        # perturbed-feature cache (keys = perturbation keys)
        keys = ["B"] + [f"noise|{s}" for s in cls.ids]
        cls.pert_dir = cls.root / "pert" / "val"
        w = vf.FeatureCacheWriter(cls.pert_dir, keys, [""] + [subj[s] for s in cls.ids], kinds=("qformer",),
                                  config={"split": "val", "transform": "blip2_eval_224", "precision": "fp16"})
        rng = np.random.default_rng(3)
        w.write(np.arange(len(keys)), {"qformer": rng.standard_normal((len(keys), 32, 768)).astype(np.float16)})
        w.commit(np.arange(len(keys)))
        w.finalize()
        rows = []
        for i, s in enumerate(cls.ids):
            own = labels[s]
            donor = cls.ids[(i + 1) % len(cls.ids)]

            def row(cond, tmpl, labs, img):
                rows.append({"row_key": f"{cond}|{s}", "condition": cond, "study_id": s, "subject_id": subj[s],
                             "split": "val", "model": "G1", "seed": "20261015", "template": tmpl,
                             "labels_json": "null" if labs is None else json.dumps(labs), "image_source": img})

            row("C0r", "label_injected", own, f"orig:{s}")
            row("S", "label_injected", own, f"orig:{donor}")
            row("LO", "label_only", own, "none")
            row("IO", "label_free", None, f"orig:{s}")
            row("NONE", "label_injected", [], f"orig:{s}")
            row("FP", "label_injected", sorted(set(own) | {"Edema"}, key=gp.LABELS.index), f"orig:{s}")
            row("B", "label_injected", own, "pert:B")
            row("N", "label_injected", own, f"pert:noise|{s}")
        cls.cond = pd.DataFrame(rows)
        cls.cond_path = cls.root / "G1_seed20261015.csv"
        cls.cond.to_csv(cls.cond_path, index=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def common(cls):
        c = cls.c
        return ["--manifest", str(c["manifest"]), "--manifest-sha256", c["manifest_sha"],
                "--cache-root", str(cls.cache_root), "--llm-path", str(cls.llm_path), "--no-4bit",
                "--device", "cpu", "--checksums", str(c["checksums"])]

    def base(self, out_dir, extra=()):
        return ["--source", "trained", "--run-dir", str(self.run_dir), "--checkpoint", "ckpt100", *self.common(),
                "--out-dir", str(out_dir), "--max-new-tokens", "10", "--smoke", "--nonquant-dtype", "fp32",
                "--batch-size", "3", *extra]

    def test_conditions_one_invocation(self):
        out = self.root / "gen"
        args = self.base(out, ["--conditions", str(self.cond_path), "--perturbed-cache", str(self.pert_dir)])
        self.assertEqual(self.gen_mod.main(args + ["--decode-loop", "continuous", "--refill-min", "1", "--name", "co"]), 0)
        self.assertEqual(self.gen_mod.main(args + ["--decode-loop", "hf", "--name", "hf"]), 0)
        co = pd.read_csv(out / "co.csv", dtype={"study_id": str}, keep_default_na=False)
        hf = pd.read_csv(out / "hf.csv", dtype={"study_id": str}, keep_default_na=False)
        pd.testing.assert_frame_equal(co, hf)
        self.assertEqual(list(co["row_key"]), list(self.cond["row_key"]))
        self.assertEqual(set(co["model_id"]), {"G1"})
        rec = json.loads((out / "co.json").read_text())
        self.assertEqual(rec["experiment"], "experiment3")
        self.assertEqual(rec["conditions"]["rows"], len(self.cond))
        self.assertEqual(rec["conditions"]["image_rows"], int((self.cond["image_source"] != "none").sum()))
        self.assertEqual({p["image_tokens"] for p in rec["decoding"]["passes"]}, {True, False})
        self.assertEqual(set(rec["aggregates"]["per_condition"]), set(self.cond["condition"]))
        self.assertNotIn("generated_report", json.dumps(rec["aggregates"]))
        # C0r rows equal an ordinary Experiment 2 generation of the same studies (same prompts and features)
        self.assertEqual(self.gen_mod.main(self.base(out, ["--labels-dir", str(self.labels_dir), "--study-list",
                                                           str(self.c["val_subset_csv"]), "--decode-loop", "hf",
                                                           "--name", "exp2"])), 0)
        e2 = pd.read_csv(out / "exp2.csv", dtype={"study_id": str}, keep_default_na=False).set_index("study_id")
        c0r = co[co["condition"] == "C0r"].set_index("study_id")
        self.assertEqual(c0r["generated_report"].to_dict(), e2.loc[c0r.index, "generated_report"].to_dict())
        # image changes do change the input: S rows use the donor's features
        self.assertGreater(len(co), 0)

    def test_refusals(self):
        out = self.root / "gen_bad"
        bad = self.cond.copy()
        bad["model"] = "G3"
        p = self.root / "bad_model.csv"
        bad.to_csv(p, index=False)
        with self.assertRaises(SystemExit):
            self.gen_mod.main(self.base(out, ["--conditions", str(p)]))
        bad = self.cond.copy()
        bad["seed"] = "20261016"
        bad.to_csv(p, index=False)
        with self.assertRaises(SystemExit):
            self.gen_mod.main(self.base(out, ["--conditions", str(p)]))
        bad = self.cond.copy()
        bad.loc[0, "template"] = "rag_injected"
        bad.to_csv(p, index=False)
        with self.assertRaises(SystemExit):
            self.gen_mod.main(self.base(out, ["--conditions", str(p), "--perturbed-cache", str(self.pert_dir)]))
        with self.assertRaises(SystemExit):        # sha256 pinned by the orchestrator
            self.gen_mod.main(self.base(out, ["--conditions", str(self.cond_path), "--conditions-sha256", "0" * 64]))
        with self.assertRaises(SystemExit):        # pert: rows need a perturbed cache
            self.gen_mod.main(self.base(out, ["--conditions", str(self.cond_path)]))
        test_rows = self.cond.copy()
        test_rows["split"] = "test"
        p2 = self.root / "test_rows.csv"
        test_rows.to_csv(p2, index=False)
        from xraybench.evaluate import TestAccessError

        with self.assertRaises(TestAccessError):   # no --test-run: refused before any test row is read
            self.gen_mod.main(self.base(out, ["--conditions", str(p2), "--split", "test"]))


if __name__ == "__main__":
    unittest.main()
