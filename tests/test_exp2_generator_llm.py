"""Generator wrapper, loss switches, trainable-module matrix, training/generation scripts (tiny LLaMA, CPU).

Needs the LLM stack of the ``xrb-llm`` env (transformers 4.x + peft) and the local
Vicuna_Radiology tokenizer files; every test is skipped cleanly otherwise (e.g. in ``base``).
Run with::

  CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tests /home/shravan/anaconda3/envs/xrb-llm/bin/python \\
      -m unittest discover -s tests -p 'test_exp2_*.py'
"""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import exp2_fixtures as fx

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_OFFLINE", "1")

try:
    import peft  # noqa: F401
    import torch
    import transformers

    LLM_STACK = transformers.__version__.startswith("4.")
except Exception:  # noqa: BLE001
    LLM_STACK = False
REASON = "needs transformers 4.x + peft (xrb-llm env) and the local Vicuna_Radiology tokenizer"
ENABLED = LLM_STACK and fx.have_tokenizer()

if ENABLED:
    from xraybench import generator as gm
    from xraybench import generator_prompts as gp


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TinyBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.llm_path = fx.make_tiny_llm(cls.root)
        cls.tok = gm.load_tokenizer(cls.llm_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def model(self, name, seed=0):
        torch.manual_seed(seed)
        v = gp.VARIANTS[name]
        llm = gm.load_vicuna(self.llm_path, quantize_4bit=False, for_training=True, torch_dtype=torch.float32)
        if v.lora:
            llm = gm.attach_lora(llm)
        return gm.XRayGenerator(llm, self.tok, v)

    def batch(self, v, n=2, labels=None, targets=("The lungs are clear.", "Small left pleural effusion.")):
        name = v.train_template
        text, _ = gp.load_template(name)
        prompts = [gp.render(text, name, labels=(labels or [[], ["Edema"]])[i % 2] if "{labels}" in text else None)
                   for i in range(n)]
        g = torch.Generator().manual_seed(1)
        return gm.GenBatch([str(i) for i in range(n)], prompts, torch.randn(n, 32, 768, generator=g),
                           torch.randint(0, 2, (n, 14), generator=g).float(), list(targets[:n]))


def grads_by_group(m):
    return {g: any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in ps) for g, ps in m.groups().items()}


@unittest.skipUnless(ENABLED, REASON)
class TestTrainableMatrix(TinyBase):
    def test_grads_match_design_matrix(self):
        for name in gp.VARIANTS:
            m = self.model(name)
            self.assertEqual(m.trainable_groups(), gp.TRAINABLE_MATRIX[name], name)
            out = m(self.batch(m.variant))
            self.assertTrue(torch.isfinite(out["loss"]))
            out["loss"].backward()
            got = {g for g, has in grads_by_group(m).items() if has}
            self.assertEqual(got, set(gp.TRAINABLE_MATRIX[name]), name)       # llm_base never gets a gradient
            self.assertEqual(out["bce"] is not None, "bce" in gp.LOSS_MATRIX[name])
            self.assertEqual(out["lm"] is not None, "lm" in gp.LOSS_MATRIX[name])
            if out["bce"] is not None and out["lm"] is not None:
                self.assertAlmostEqual(float(out["loss"]), 2.0 * float(out["bce"]) + float(out["lm"]), places=4)

    def test_g3_has_no_image_path(self):
        m = self.model("G3")
        self.assertIsNone(m.llama_proj)
        self.assertIsNone(m.classifier)
        b = self.batch(m.variant)
        self.assertFalse(b.prompts[0].has_image)

    def test_loss_paths_architecture_section_3_3(self):
        """BCE never reaches LoRA; LM never reaches the classifier head (ARCHITECTURE.md 3.3)."""
        m = self.model("G1")
        m(self.batch(m.variant), components=("bce",))["loss"].backward()
        g = grads_by_group(m)
        self.assertTrue(g["head"] and g["proj"])
        self.assertFalse(g["lora"])
        m.zero_grad(set_to_none=True)
        m(self.batch(m.variant), components=("lm",))["loss"].backward()
        g = grads_by_group(m)
        self.assertTrue(g["lora"] and g["proj"])
        self.assertFalse(g["head"])
        with self.assertRaises(ValueError):
            self.model("G0b")(self.batch(gp.VARIANTS["G0b"]), components=("bce",))

    def test_lora_config(self):
        m = self.model("G1")
        names = [n for n, _ in m.llm.named_parameters() if "lora_" in n]
        self.assertEqual(len(names), 2 * 7 * 2)                 # A and B x 7 module types x 2 layers
        cfg = m.llm.peft_config["default"]
        self.assertEqual((cfg.r, cfg.lora_alpha, cfg.lora_dropout), (16, 32, 0.05))
        self.assertEqual(set(cfg.target_modules), set(gm.LORA_TARGETS))
        with self.assertRaises(RuntimeError):                   # LoRA variant without adapters
            llm = gm.load_vicuna(self.llm_path, quantize_4bit=False, for_training=True, torch_dtype=torch.float32)
            gm.XRayGenerator(llm, self.tok, gp.VARIANTS["G1"])

    def test_trainable_state_roundtrip(self):
        a = self.model("G1", seed=0)
        with torch.no_grad():
            for p in a.groups()["lora"]:
                p.add_(0.01)
        b = self.model("G1", seed=5)
        b.load_trainable_state_dict(a.trainable_state_dict())
        for g in ("lora", "proj", "head"):
            for pa, pb in zip(a.groups()[g], b.groups()[g]):
                self.assertTrue(torch.equal(pa, pb))


@unittest.skipUnless(ENABLED, REASON)
class TestSequences(TinyBase):
    def test_label_masking_and_truncation(self):
        m = self.model("G2")
        long_text = " ".join(["opacity"] * 400)
        b = self.batch(m.variant, targets=("Lungs clear.", long_text))
        img = m.project(b.qformer)
        emb, mask, labels, stats = m.build_sequences(b.prompts, img, b.targets, pad_side="right")
        self.assertEqual(m.end_ids, [835])
        for i, t in enumerate(b.targets):
            tgt = m.target_ids(t)
            lab = labels[i][labels[i] != -100].tolist()
            self.assertEqual(lab, tgt)
            self.assertEqual(lab[-1], 835)
            self.assertLessEqual(len(lab), 161)
        self.assertEqual(len(m.target_ids(long_text)), 161)
        # BOS + prompt + 32 image positions are masked
        n_prefix = 1 + len(m._tok(b.prompts[0].before)) + 32 + len(m._tok(b.prompts[0].after))
        self.assertTrue((labels[0, :n_prefix] == -100).all())
        self.assertEqual(int(mask[0].sum()), n_prefix + len(m.target_ids(b.targets[0])))
        self.assertEqual(stats["n_seq_tokens"], int(mask.sum()))
        # image embeddings sit exactly between the prompt halves
        k = 1 + len(m._tok(b.prompts[0].before))
        self.assertTrue(torch.allclose(emb[0, k:k + 32], img[0]))

    def test_left_padded_batch_generation_matches_single(self):
        m = self.model("G1").eval()
        b = self.batch(m.variant, labels=[["Cardiomegaly", "Edema", "Pleural Effusion"], []])
        both = m.generate(b.prompts, b.qformer, max_new_tokens=6)
        singles = [m.generate([b.prompts[i]], b.qformer[i:i + 1], max_new_tokens=6)[0] for i in range(2)]
        self.assertEqual([r["text"] for r in both], [r["text"] for r in singles])
        for r in both:
            self.assertEqual(set(r), {"text", "n_new_tokens", "stop_reason"})
            self.assertLessEqual(r["n_new_tokens"], 6)

    def test_stop_rules(self):
        crit = gm.StopOnSequences(gm.STOP_SEQUENCES)
        ids = torch.tensor([[5, 6, 835], [5, 2277, 29937], [5, 6, 7]])
        self.assertEqual(crit(ids, None).tolist(), [True, True, False])
        self.assertEqual(gm.postprocess("Lungs clear. ### Patient: more"), "Lungs clear.")
        self.assertEqual(gm.postprocess("Doctor: ChatDoctor sees clear lungs###", "xraygpt_upstream"),
                         "XrayGPT sees clear lungs")


@unittest.skipUnless(ENABLED, REASON)
class TestScripts(TinyBase):
    """train_generator.py -> checkpoints -> generate_reports.py on a synthetic cohort (CPU)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.c = fx.make_cohort(cls.root / "cohort")
        cls.cache_root = cls.root / "cache"
        fx.make_feature_caches(cls.cache_root, cls.c["frame"], cls.c["manifest_sha"])
        gen = pd.read_csv(cls.c["generator_csv"], dtype={"study_id": str, "subject_id": str})
        cls.labels_dir = fx.write_label_set(cls.root / "labels", cls.c["frame"], gen, seed=20261015)
        cls.train_mod = load_script("train_generator")
        cls.gen_mod = load_script("generate_reports")

    def common(self):
        c = self.c
        return ["--manifest", str(c["manifest"]), "--manifest-sha256", c["manifest_sha"],
                "--cache-root", str(self.cache_root), "--llm-path", str(self.llm_path), "--no-4bit",
                "--device", "cpu", "--checksums", str(c["checksums"])]

    def train(self, variant, extra=(), tag="test"):
        runs = self.root / f"runs_{variant}_{tag}"
        args = ["--variant", variant, "--seed", "20261015", *self.common(), "--generator-csv", str(self.c["generator_csv"]),
                "--proj-init", "random", "--micro-batch", "2", "--effective-batch", "4", "--smoke",
                "--checkpoint-fracs", "0.5", "1.0", "--runs-dir", str(runs), "--run-id", f"{variant}_{tag}",
                "--precision", "fp32", "--log-every", "1", *extra]
        self.assertEqual(self.train_mod.main(args), 0)
        return runs / f"{variant}_{tag}"

    def test_g1_train_then_generate(self):
        run = self.train("G1", ["--labels-dir", str(self.labels_dir)])
        rec = json.loads((run / "run_record.json").read_text())
        self.assertEqual(rec["model"]["trainable_groups"], ["head", "lora", "proj"])
        self.assertEqual(rec["schedule"]["total_steps"], 5)               # ceil(20 / 4)
        self.assertEqual([c["tag"] for c in rec["checkpoints"]], ["ckpt50", "ckpt100"])
        self.assertEqual(rec["prompts"]["template"], "label_injected")
        self.assertEqual(rec["injected_labels"]["seed"], 20261015)
        self.assertGreater(rec["throughput"]["trained_tokens_per_s_r"], 0)
        self.assertTrue(rec["loss_trend"]["all_finite"])
        for c in rec["checkpoints"]:
            pred = pd.read_csv(REPO / c["val_cls_predictions"]["path"] if not Path(c["val_cls_predictions"]["path"]).is_absolute()
                               else c["val_cls_predictions"]["path"])
            self.assertEqual(set(pred["model_id"]), {"G1-cls"})
            self.assertEqual(len(pred), int((self.c["frame"]["split"] == "val").sum()))
        log = [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines()]
        self.assertEqual(len(log), 5)
        self.assertTrue(all("seq_tokens" in e for e in log))
        out_dir = self.root / "gen"
        self.gen_mod.main(["--source", "trained", "--run-dir", str(run), "--checkpoint", "ckpt100", *self.common(),
                           "--labels-dir", str(self.labels_dir), "--study-list", str(self.c["val_subset_csv"]),
                           "--batch-size", "2", "--out-dir", str(out_dir), "--name", "g1", "--max-new-tokens", "5",
                           "--smoke"])
        df = pd.read_csv(out_dir / "g1.csv", dtype={"study_id": str})
        self.assertEqual(list(df.columns), self.gen_mod.GEN_COLUMNS)
        sub = pd.read_csv(self.c["val_subset_csv"], dtype={"study_id": str})
        self.assertEqual(df["study_id"].tolist(), sub["study_id"].tolist())
        self.assertEqual(set(df["split"]), {"val"})
        self.assertEqual(set(df["model_id"]), {"G1"})
        self.assertEqual(set(df["seed"]), {20261015})
        rec_g = json.loads((out_dir / "g1.json").read_text())
        self.assertEqual(rec_g["aggregates"]["n"], len(sub))
        self.assertNotIn("generated_report", json.dumps(rec_g["aggregates"]))   # aggregates only
        self.assertEqual(rec_g["prompts"]["labels"]["kind"], "val")
        # the harness can read it
        from xraybench.evaluate import read_table

        self.assertIn("generated_report", read_table(out_dir / "g1.csv").columns)
        # G5 on the G1 checkpoint (RAG); G2+inj needs a G2 checkpoint
        from xraybench.rag_hook import CORPUS_FILES

        if all(p.exists() for p in CORPUS_FILES.values()):
            self.gen_mod.main(["--source", "trained", "--run-dir", str(run), "--checkpoint", "ckpt50", *self.common(),
                               "--labels-dir", str(self.labels_dir), "--inference-variant", "G5", "--rag-top-k", "3",
                               "--rag-chunking", "sentence600", "--study-list", str(self.c["val_subset_csv"]),
                               "--out-dir", str(out_dir), "--name", "g5", "--max-new-tokens", "3", "--smoke"])
            self.assertEqual(set(pd.read_csv(out_dir / "g5.csv")["model_id"]), {"G5_top3_sentence600"})
        with self.assertRaises(SystemExit):
            self.gen_mod.main(["--source", "trained", "--run-dir", str(run), "--checkpoint", "ckpt100", *self.common(),
                               "--inference-variant", "G2+inj", "--study-list", str(self.c["val_subset_csv"]),
                               "--out-dir", str(out_dir)])

    def test_p7_bucketing_and_bf16(self):
        """P7: length bucketing keeps the output order and (fp32) the outputs; bf16 cast runs and is recorded."""
        run = self.train("G1", ["--labels-dir", str(self.labels_dir)], tag="p7")
        out_dir = self.root / "gen_p7"
        base = ["--source", "trained", "--run-dir", str(run), "--checkpoint", "ckpt100", *self.common(),
                "--labels-dir", str(self.labels_dir), "--study-list", str(self.c["val_subset_csv"]),
                "--out-dir", str(out_dir), "--max-new-tokens", "5", "--smoke"]
        self.assertEqual(self.gen_mod.main(base + ["--batch-size", "1", "--no-length-bucketing", "--nonquant-dtype", "fp32",
                                                   "--name", "ref"]), 0)
        self.assertEqual(self.gen_mod.main(base + ["--batch-size", "3", "--length-bucketing", "--nonquant-dtype", "fp32",
                                                   "--name", "bucket"]), 0)
        self.assertEqual(self.gen_mod.main(base + ["--batch-size", "3", "--length-bucketing", "--nonquant-dtype", "bf16",
                                                   "--name", "bf16"]), 0)
        ref, buck, bf = (pd.read_csv(out_dir / f"{n}.csv", dtype={"study_id": str}, keep_default_na=False)
                         for n in ("ref", "bucket", "bf16"))
        sub = pd.read_csv(self.c["val_subset_csv"], dtype={"study_id": str})
        for df in (ref, buck, bf):
            self.assertEqual(df["study_id"].tolist(), sub["study_id"].tolist())
        self.assertEqual(ref["generated_report"].tolist(), buck["generated_report"].tolist())
        rec_b = json.loads((out_dir / "bucket.json").read_text())
        self.assertTrue(rec_b["decoding"]["length_bucketing"])
        self.assertEqual(rec_b["decoding"]["nonquant_dtype"], "fp32")
        self.assertIn("prompt_length", rec_b["decoding"])
        rec_f = json.loads((out_dir / "bf16.json").read_text())
        self.assertEqual(rec_f["decoding"]["nonquant_dtype"], "bf16")
        self.assertEqual(rec_f["model"]["nonquant_dtype"], "bf16")
        self.assertGreater(rec_f["model"]["nonquant_cast"]["cast"], 0)
        self.assertEqual(rec_f["aggregates"]["n"], len(sub))
        rec_r = json.loads((out_dir / "ref.json").read_text())
        self.assertFalse(rec_r["decoding"]["length_bucketing"])
        # P7 defaults (no flags): bf16 non-quantised modules, bucketing on, batch 40
        self.assertEqual(self.gen_mod.main(base + ["--name", "defaults"]), 0)
        rec_d = json.loads((out_dir / "defaults.json").read_text())
        self.assertEqual((rec_d["decoding"]["nonquant_dtype"], rec_d["decoding"]["length_bucketing"],
                          rec_d["decoding"]["batch_size"]), ("bf16", True, 40))

    def test_g2_label_free_and_g2inj(self):
        with self.assertRaises(SystemExit):                    # label-free variants refuse labels
            self.train("G2", ["--labels-dir", str(self.labels_dir)])
        run = self.train("G2")
        rec = json.loads((run / "run_record.json").read_text())
        self.assertIsNone(rec["injected_labels"])
        self.assertEqual(rec["prompts"]["template"], "label_free")
        out_dir = self.root / "gen2"
        self.gen_mod.main(["--source", "trained", "--run-dir", str(run), "--checkpoint", "ckpt100", *self.common(),
                           "--inference-variant", "G2+inj", "--labels-dir", str(self.labels_dir),
                           "--study-list", str(self.c["val_subset_csv"]), "--out-dir", str(out_dir), "--name", "g2inj",
                           "--max-new-tokens", "3", "--smoke"])
        rec_g = json.loads((out_dir / "g2inj.json").read_text())
        self.assertEqual(rec_g["prompts"]["template"], "label_injected")
        self.assertEqual(rec_g["prompts"]["injection"], "legacy_inference_only")

    def test_non_smoke_guards(self):
        base = ["--variant", "G0b", "--seed", "1", *self.common(), "--generator-csv", str(self.c["generator_csv"]),
                "--runs-dir", str(self.root / "runs_x")]
        with self.assertRaises(SystemExit):                    # effective batch 16 is fixed outside smoke runs
            self.train_mod.main(base + ["--effective-batch", "4", "--micro-batch", "2"])
        with self.assertRaises(SystemExit):
            self.train_mod.main(base + ["--max-optimizer-steps", "2"])
        with self.assertRaises(SystemExit):                    # injected variant without labels
            self.train_mod.main(["--variant", "G4", "--seed", "1", *self.common(), "--smoke",
                                 "--generator-csv", str(self.c["generator_csv"]), "--runs-dir", str(self.root / "runs_y")])

    def test_generation_test_split_guard(self):
        from xraybench.evaluate import TestAccessError

        with self.assertRaises(TestAccessError):
            self.gen_mod.main(["--source", "trained", "--run-dir", str(self.root), "--checkpoint", "x", *self.common(),
                               "--split", "test"])
        with self.assertRaises(SystemExit):                    # external models: <= 500 val-subset studies
            self.gen_mod.main(["--source", "g0a", *self.common(), "--full-split"])
        with self.assertRaises(SystemExit):                    # decoding is fixed outside smoke runs
            self.gen_mod.main(["--source", "trained", "--run-dir", str(self.root), "--checkpoint", "x", *self.common(),
                               "--max-new-tokens", "5"])


@unittest.skipUnless(ENABLED, REASON)
class TestGeneratorData(TinyBase):
    def test_training_batches_carry_oof_labels(self):
        from xraybench import generator_data as gd

        c = fx.make_cohort(self.root / "cohort_gd")
        gen = pd.read_csv(c["generator_csv"], dtype={"study_id": str, "subject_id": str})
        labels_dir = fx.write_label_set(self.root / "labels_gd", c["frame"], gen, seed=7)
        lab = gp.InjectedLabels.from_labels_dir(labels_dir, "crossfit_train", seed=7)
        gp.check_training_labels(lab, gen, gp.VARIANTS["G1"])
        oof = pd.read_csv(labels_dir / "crossfit_train_labels.csv", dtype={"study_id": str}).set_index("study_id")
        pb = gp.PromptBuilder(gp.VARIANTS["G1"], "train", labels=lab)
        frame = c["frame"].astype({"study_id": str})
        ids = gen["study_id"].tolist()
        ds = gd.GeneratorStudySet(ids, gd.subjects_for(frame, ids), gd.labels_for(frame, ids), pb, None,
                                  gd.load_report_targets(c["manifest"], ids, expected_sha256=c["manifest_sha"]))
        b = ds.batch(np.arange(len(ids)))
        for sid, p in zip(b.study_ids, b.prompts):
            pos = [n for n, col in zip(gp.LABELS, gp.PRED_COLUMNS) if int(oof.loc[sid, col]) == 1]
            self.assertIn(f"Classifier predicts: {gp.format_labels(pos)}.", p.text)
        np.testing.assert_array_equal(gd.epoch_order(10, 3), gd.epoch_order(10, 3))
        self.assertFalse(np.array_equal(gd.epoch_order(50, 3), gd.epoch_order(50, 4)))


@unittest.skipUnless(ENABLED and (REPO / "models_external" / "llava-rad-src" / "llava").exists(),
                     REASON + " and models_external/llava-rad-src")
class TestExternal(unittest.TestCase):
    def test_llava_rad_prompt_is_model_card_v1(self):
        from xraybench.external_models import EXT_SETTINGS, ext_prompt

        q, _ = gp.load_template("ext_llavarad_query")
        self.assertEqual(ext_prompt(q), "A chat between a curious user and an artificial intelligence assistant. "
                                        "The assistant gives helpful, detailed, and polite answers to the user's "
                                        "questions. USER: <image>\nProvide a description of the findings in the "
                                        "radiology image. ASSISTANT:")
        self.assertEqual((EXT_SETTINGS["max_new_tokens"], EXT_SETTINGS["batch_size"]), (256, 1))
        self.assertIsNone(EXT_SETTINGS["indication"])


if __name__ == "__main__":
    unittest.main()
