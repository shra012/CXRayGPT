"""Pruned / continuous greedy decoding (xraybench.fast_greedy) against the HF ``generate`` path (CPU, fp32).

* ``TestFinalize`` is pure Python and runs in every env.
* The rest needs the ``xrb-llm`` stack (transformers 4.x + peft) and the local Vicuna_Radiology
  tokenizer, and skips cleanly otherwise. Tiny random 2-layer LLaMA; an ``lm_head`` bias on the
  stop / EOS tokens makes rows stop at different steps, so pruning and refilling are exercised.
  Run with::

    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tests /home/shravan/anaconda3/envs/xrb-llm/bin/python \\
        -m unittest tests/test_exp2_fast_greedy.py
"""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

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

try:
    from xraybench import fast_greedy as fg
    from xraybench import generator as gm
    BASE_OK = True
except Exception:  # noqa: BLE001
    BASE_OK = False
if ENABLED:
    import pandas as pd
    from torch import nn

    from xraybench import generator_prompts as gp

LABEL_SETS = ([], ["Edema"], ["Cardiomegaly", "Edema", "Pleural Effusion"], ["Atelectasis", "Pneumothorax"],
              ["Support Devices"], ["Lung Opacity", "Consolidation", "Pneumonia", "Fracture"], ["No Finding"],
              ["Pleural Other", "Lung Lesion"], ["Enlarged Cardiomediastinum", "Cardiomegaly"])


class _FakeTok:
    eos_token_id = 2

    def decode(self, ids, skip_special_tokens=True):
        words = {835: "###", 2277: "##", 29937: "#"}         # sentencepiece-like: pieces carry their spaces
        return "".join(words.get(t, f" w{t}") for t in ids if not (skip_special_tokens and t in (0, 1, 2)))


@unittest.skipUnless(BASE_OK, "xraybench.generator needs torch")
class TestFinalize(unittest.TestCase):
    """finalize_ids / is_finished reproduce the per-row rules of XRayGenerator.generate."""

    def test_stop_rules(self):
        tok, stops = _FakeTok(), gm.STOP_SEQUENCES
        self.assertEqual(fg.finalize_ids([5, 6, 835], tok, stops),
                         {"text": "w5 w6", "n_new_tokens": 3, "stop_reason": "stop_sequence"})
        self.assertEqual(fg.finalize_ids([5, 2277, 29937], tok, stops),
                         {"text": "w5", "n_new_tokens": 3, "stop_reason": "stop_sequence"})
        self.assertEqual(fg.finalize_ids([5, 6, 2], tok, stops),
                         {"text": "w5 w6", "n_new_tokens": 3, "stop_reason": "eos"})
        self.assertEqual(fg.finalize_ids([5, 6, 7], tok, stops),
                         {"text": "w5 w6 w7", "n_new_tokens": 3, "stop_reason": "max_new_tokens"})
        # empty outputs
        self.assertEqual(fg.finalize_ids([2], tok, stops), {"text": "", "n_new_tokens": 1, "stop_reason": "eos"})
        self.assertEqual(fg.finalize_ids([835], tok, stops),
                         {"text": "", "n_new_tokens": 1, "stop_reason": "stop_sequence"})
        # HF-padded rows (pad = eos after the stop) give the same result as the pruned row
        self.assertEqual(fg.finalize_ids([5, 835, 2, 2], tok, stops), fg.finalize_ids([5, 835], tok, stops))
        self.assertEqual(fg.finalize_ids([2277, 5], tok, stops)["stop_reason"], "max_new_tokens")

    def test_is_finished(self):
        s = gm.STOP_SEQUENCES
        self.assertTrue(fg.is_finished([5, 835], 2, s, 10))
        self.assertTrue(fg.is_finished([2277, 29937], 2, s, 10))
        self.assertFalse(fg.is_finished([29937], 2, s, 10))
        self.assertFalse(fg.is_finished([2277], 2, s, 10))
        self.assertTrue(fg.is_finished([5, 2], 2, s, 10))
        self.assertTrue(fg.is_finished([5, 6, 7], 2, s, 3))
        self.assertFalse(fg.is_finished([5, 6], 2, s, 3))
        self.assertEqual(fg.DECODE_LOOPS, ("hf", "pruned", "continuous"))


@unittest.skipUnless(ENABLED, REASON)
class TestFastGreedy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.llm_path = fx.make_tiny_llm(cls.root)
        cls.tok = gm.load_tokenizer(cls.llm_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def model(self, name="G1", seed=0, for_training=False):
        torch.manual_seed(seed)
        v = gp.VARIANTS[name]
        llm = gm.load_vicuna(self.llm_path, quantize_4bit=False, for_training=for_training, torch_dtype=torch.float32)
        if v.lora:
            llm = gm.attach_lora(llm)
            with torch.no_grad():                       # LoRA B starts at 0: make the adapters matter
                for n, p in llm.named_parameters():
                    if "lora_B" in n:
                        p.normal_(0, 0.05)
        return gm.XRayGenerator(llm, self.tok, v).eval()

    def inputs(self, m, n=len(LABEL_SETS)):
        name = m.variant.infer_template
        text, _ = gp.load_template(name)
        prompts = [gp.render(text, name, labels=LABEL_SETS[i % len(LABEL_SETS)] if "{labels}" in text else None)
                   for i in range(n)]
        q = torch.randn(n, 32, 768, generator=torch.Generator().manual_seed(1)) if m.variant.use_image else None
        return prompts, q

    @staticmethod
    def set_bias(m, bias, scale=1.0):
        """Replace lm_head by a biased copy (used by both the HF and the pruned path)."""
        base = m.llm.get_base_model() if hasattr(m.llm, "get_base_model") else m.llm
        if not hasattr(m, "_orig_head"):
            m._orig_head = base.lm_head
        old = m._orig_head
        new = nn.Linear(old.in_features, old.out_features, bias=True)
        with torch.no_grad():
            new.weight.copy_(old.weight * scale)
            new.bias.zero_()
            for t, v in bias.items():
                new.bias[t] = v
        base.lm_head = new

    def hf_single(self, m, prompts, q, max_new, stops=gm.STOP_SEQUENCES):
        return [m.generate([prompts[i]], q[i:i + 1] if q is not None else None, max_new_tokens=max_new, stops=stops)[0]
                for i in range(len(prompts))]

    def mixed_bias(self, m, prompts, q, max_new, token=835, extra=None):
        """Smallest bias on ``token`` (grid) that gives >= 3 distinct lengths incl. a capped row."""
        for b in [x / 100 for x in range(40, 90, 2)]:
            self.set_bias(m, {token: b, **(extra or {})})
            out = m.generate(prompts, q, max_new_tokens=max_new)
            lens = {r["n_new_tokens"] for r in out}
            reasons = {r["stop_reason"] for r in out}
            if len(lens) >= 3 and "max_new_tokens" in reasons and len(reasons) >= 2:
                return out
        self.fail("no bias in the grid gives a mix of stop steps")

    def assert_all_paths_equal(self, m, prompts, q, max_new, stops=gm.STOP_SEQUENCES, hf_batched=None):
        single = self.hf_single(m, prompts, q, max_new, stops)
        batched = hf_batched if hf_batched is not None else m.generate(prompts, q, max_new_tokens=max_new, stops=stops)
        self.assertEqual(batched, single, "precondition: HF batched == HF batch-1 in fp32")
        pruned = fg.generate(m, prompts, q, max_new_tokens=max_new, stops=stops)
        self.assertEqual(pruned, single)
        for bs, rmin in ((1, None), (2, None), (3, 1), (4, 2)):
            cont = fg.generate(m, prompts, q, max_new_tokens=max_new, stops=stops, batch_size=bs, refill=True,
                               refill_min=rmin)
            self.assertEqual(cont, single, f"continuous bs={bs}")
            static = fg.generate(m, prompts, q, max_new_tokens=max_new, stops=stops, batch_size=bs)
            self.assertEqual(static, single, f"pruned static bs={bs}")
        return single

    # -- tests
    def test_mixed_stops_lora_g1(self):
        """Different prompt lengths, rows stopping at different steps (P3 '###'), LoRA-wrapped LLaMA."""
        m = self.model("G1")
        self.assertTrue(hasattr(m.llm, "get_base_model"))      # PEFT wrapper
        prompts, q = self.inputs(m)
        lengths = gm.prompt_lengths(self.tok, prompts)
        self.assertGreaterEqual(len(set(lengths)), 4)
        hf = self.mixed_bias(m, prompts, q, 24)
        out = self.assert_all_paths_equal(m, prompts, q, 24, hf_batched=hf)
        self.assertIn("stop_sequence", {r["stop_reason"] for r in out})
        self.assertIn("max_new_tokens", {r["stop_reason"] for r in out})
        for r in out:
            self.assertLessEqual(r["n_new_tokens"], 24)
            self.assertNotIn("###", r["text"])

    def test_eos_and_stop_mix(self):
        m = self.model("G1", seed=1)
        prompts, q = self.inputs(m)
        hf = self.mixed_bias(m, prompts, q, 20, token=2, extra={835: 0.45})
        out = self.assert_all_paths_equal(m, prompts, q, 20, hf_batched=hf)
        self.assertIn("eos", {r["stop_reason"] for r in out})

    def test_max_length_only(self):
        m = self.model("G1")
        prompts, q = self.inputs(m)
        self.set_bias(m, {})
        out = self.assert_all_paths_equal(m, prompts, q, 9)
        self.assertEqual({(r["n_new_tokens"], r["stop_reason"]) for r in out}, {(9, "max_new_tokens")})
        out1 = self.assert_all_paths_equal(m, prompts, q, 1)
        self.assertEqual({r["n_new_tokens"] for r in out1}, {1})

    def test_empty_outputs(self):
        m = self.model("G1")
        prompts, q = self.inputs(m, n=4)
        self.set_bias(m, {2: 50.0})
        out = self.assert_all_paths_equal(m, prompts, q, 8)
        self.assertEqual(out, [{"text": "", "n_new_tokens": 1, "stop_reason": "eos"}] * 4)
        self.set_bias(m, {835: 50.0})
        out = self.assert_all_paths_equal(m, prompts, q, 8)
        self.assertEqual(out, [{"text": "", "n_new_tokens": 1, "stop_reason": "stop_sequence"}] * 4)
        self.assertEqual(fg.generate(m, [], None, max_new_tokens=4), [])

    def test_two_token_stop_sequence(self):
        """A 2-token stop sequence (like [2277, 29937]) taken from the model's own output."""
        m = self.model("G1")
        prompts, q = self.inputs(m)
        self.set_bias(m, {})
        # raw HF token ids of row 2 without stop sequences; its tokens 5-6 become the stop sequence
        row = m.llm.generate(**self._hf_kwargs(m, prompts, q, 12)).tolist()[2]
        stop = (row[4], row[5])
        self.assertNotIn(self.tok.eos_token_id, stop)
        out = self.assert_all_paths_equal(m, prompts, q, 12, stops=(stop,))
        self.assertEqual(out[2]["stop_reason"], "stop_sequence")
        self.assertLessEqual(out[2]["n_new_tokens"], 6)

    def _hf_kwargs(self, m, prompts, q, max_new):
        from transformers import GenerationConfig

        img = m.project(q)
        embeds, mask, _, _ = m.build_sequences(prompts, img, None, pad_side="left")
        cfg = GenerationConfig(max_new_tokens=max_new, do_sample=False, num_beams=1, eos_token_id=self.tok.eos_token_id,
                               pad_token_id=self.tok.pad_token_id, use_cache=True)
        return {"inputs_embeds": embeds, "attention_mask": mask, "generation_config": cfg}

    def test_other_variants(self):
        """No-image (G3), no-LoRA (G0b) and a model prepared for training (eval mode) give HF outputs."""
        for name, ft in (("G3", False), ("G0b", False), ("G4", True)):
            m = self.model(name, for_training=ft)
            prompts, q = self.inputs(m, n=6)
            self.mixed_bias(m, prompts, q, 16)
            self.assert_all_paths_equal(m, prompts, q, 16)
            self.assertFalse(m.training)

    def test_stats_pruning_and_refill(self):
        m = self.model("G1")
        prompts, q = self.inputs(m)
        hf = self.mixed_bias(m, prompts, q, 24)
        n = len(prompts)

        def fetch(rows):
            return [prompts[i] for i in rows], q[rows]

        dec = fg.FastGreedyDecoder(m)
        res_p, st_p = dec.generate(list(range(n)), fetch, batch_size=n, max_new_tokens=24)
        self.assertEqual([res_p[i] for i in range(n)], hf)
        longest = max(r["n_new_tokens"] for r in hf)
        self.assertEqual(st_p.prefills, 1)
        self.assertEqual(st_p.decode_steps, longest - 1)
        self.assertEqual(st_p.row_steps, sum(r["n_new_tokens"] - 1 for r in hf))   # finished rows cost nothing
        self.assertLess(st_p.row_steps, n * (longest - 1))
        self.assertEqual(st_p.new_tokens, sum(r["n_new_tokens"] for r in hf))
        res_c, st_c = dec.generate(list(range(n)), fetch, batch_size=3, max_new_tokens=24, refill=True, refill_min=1)
        self.assertEqual([res_c[i] for i in range(n)], hf)
        self.assertGreater(st_c.admissions_while_active, 0)
        self.assertLessEqual(st_c.max_active, 3)
        self.assertEqual(st_c.prefill_rows, n)
        # deterministic
        self.assertEqual(dec.generate(list(range(n)), fetch, batch_size=3, max_new_tokens=24, refill=True,
                                      refill_min=1)[0], res_c)
        with self.assertRaises(ValueError):
            dec.generate([0, 0], fetch, batch_size=2, max_new_tokens=4)

    def test_bf16_runs(self):
        """bf16 non-quantised modules (P7) run through the pruned loop (no equality claim)."""
        m = self.model("G1")
        prompts, q = self.inputs(m, n=5)
        self.set_bias(m, {835: 0.6})
        gm.cast_nonquantized_(m, torch.bfloat16)
        out = fg.generate(m, prompts, q, max_new_tokens=10, batch_size=2, refill=True)
        self.assertEqual(len(out), 5)
        for r in out:
            self.assertEqual(set(r), {"text", "n_new_tokens", "stop_reason"})
            self.assertTrue(1 <= r["n_new_tokens"] <= 10)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(ENABLED, REASON)
class TestGenerateReportsDecodeLoop(unittest.TestCase):
    """generate_reports.py --decode-loop {pruned,continuous} == hf (fp32, CPU, tiny trained checkpoint)."""

    @classmethod
    def setUpClass(cls):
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
                               "--runs-dir", str(runs), "--run-id", "G1_fg", "--precision", "fp32", "--log-every", "1",
                               "--labels-dir", str(cls.labels_dir)]) == 0
        cls.run_dir = runs / "G1_fg"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def common(cls):
        c = cls.c
        return ["--manifest", str(c["manifest"]), "--manifest-sha256", c["manifest_sha"],
                "--cache-root", str(cls.cache_root), "--llm-path", str(cls.llm_path), "--no-4bit",
                "--device", "cpu", "--checksums", str(c["checksums"])]

    def test_same_csv_as_hf(self):
        out_dir = self.root / "gen"
        base = ["--source", "trained", "--run-dir", str(self.run_dir), "--checkpoint", "ckpt100", *self.common(),
                "--labels-dir", str(self.labels_dir), "--study-list", str(self.c["val_subset_csv"]),
                "--out-dir", str(out_dir), "--max-new-tokens", "12", "--smoke", "--nonquant-dtype", "fp32",
                "--batch-size", "3"]
        self.assertEqual(self.gen_mod.main(base + ["--decode-loop", "hf", "--name", "hf"]), 0)
        self.assertEqual(self.gen_mod.main(base + ["--decode-loop", "pruned", "--name", "pruned"]), 0)
        self.assertEqual(self.gen_mod.main(base + ["--decode-loop", "continuous", "--refill-min", "1",
                                                   "--name", "cont"]), 0)
        self.assertEqual(self.gen_mod.main(base + ["--decode-loop", "pruned", "--no-length-bucketing",
                                                   "--name", "pruned_nob"]), 0)
        hf, pr, co, nb = (pd.read_csv(out_dir / f"{n}.csv", dtype={"study_id": str}, keep_default_na=False)
                          for n in ("hf", "pruned", "cont", "pruned_nob"))
        for df in (pr, co, nb):
            pd.testing.assert_frame_equal(df, hf)
        rec_h, rec_p, rec_c = (json.loads((out_dir / f"{n}.json").read_text()) for n in ("hf", "pruned", "cont"))
        self.assertEqual(rec_h["decoding"]["decode_loop"], "hf")
        self.assertNotIn("decode_stats", rec_h["decoding"])
        self.assertEqual(rec_p["decoding"]["decode_loop"], "pruned")
        st = rec_p["decoding"]["decode_stats"]
        self.assertEqual(st["new_tokens"], int(hf["n_new_tokens"].sum()))
        self.assertLessEqual(st["row_steps"], st["hf_row_steps_same_outputs"])
        self.assertEqual(rec_c["decoding"]["decode_loop"], "continuous")
        self.assertEqual(rec_c["decoding"]["refill_min"], 1)
        self.assertIn("fast_greedy.py", " ".join(rec_p["code"]["file_sha256"]))
        self.assertNotIn("generated_report", json.dumps(rec_p["decoding"]))
        # P8: no CLI default; main() resolves continuous for --source trained, hf otherwise
        self.assertIsNone(self.gen_mod.parse_args(["--source", "trained"]).decode_loop)

    def test_guards(self):
        with self.assertRaises(SystemExit):
            self.gen_mod.main(["--source", "ext", *self.common(), "--decode-loop", "pruned"])
        with self.assertRaises(SystemExit):
            self.gen_mod.main(["--source", "trained", "--run-dir", str(self.run_dir), "--checkpoint", "ckpt100",
                               *self.common(), "--decode-loop", "hf", "--refill-min", "2"])


if __name__ == "__main__":
    unittest.main()
