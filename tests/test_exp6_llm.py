"""Experiment 6 LLM-side code on synthetic data, CPU only (xrb-llm env: transformers 4.x + peft).

* ``fast_greedy`` sampling: temperature 0 and a tiny temperature reproduce greedy; seeded samples do not
  depend on the batch size (fp32); top-p truncation.
* ``exp6_lm`` rescoring: teacher-forced NLL equals the model's own LM loss; finding-sentence mask.
* ``scripts/exp6_generate.py``: greedy rows equal the Exp 3 arm-E engine output; sampled rows are
  reproducible and resume from chunks; rescoring and G-ENC-cls probabilities; test refusals.
* ``scripts/exp6_tta_cache.py`` is covered by the TTA unit tests (base env) and its RAD-DINO path is the
  arm-E cache path (tests/test_exp3_arm_e.py).

Run::

  CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tests /home/shravan/anaconda3/envs/xrb-llm/bin/python -m pytest -q tests/test_exp6_llm.py
"""
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from xraybench import exp6_lm as LM  # noqa: E402

try:
    import torch

    from xraybench import fast_greedy as fg
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False

import test_exp3_arm_e as T3  # noqa: E402

PRE_CHANGE_COMMIT = "3d65290"           # last commit before the Exp 6 sampling addition to fast_greedy.py


class _FakeTok:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(f" w{t}" if t < 100 else "." for t in ids)


class PureTests(unittest.TestCase):
    def test_sentences_and_findings(self):
        sp = LM.sentence_spans("Small left effusion. No pneumothorax. Heart size is normal.")
        self.assertEqual([f for _, _, f in sp], [True, False, False])
        tok = _FakeTok()
        ids = [5, 6, 100, 7, 100]                       # " w5 w6. w7."
        text = tok.decode(ids).strip()
        m = LM.finding_mask(text, tok, ids)
        self.assertEqual(m.tolist(), [True, True, True, True, True])
        st = LM.row_stats(np.array([1.0, 3.0, 0.5]), np.array([2.0, 2.0, 1.0]), 2, np.array([True, False]))
        self.assertEqual(st["tok_n"], 2)
        self.assertAlmostEqual(st["tok_nll_mean"], 2.0)
        self.assertAlmostEqual(st["tok_nll_max"], 3.0)
        self.assertAlmostEqual(st["stop_nll"], 0.5)
        self.assertAlmostEqual(st["tok_nll_mean_find"], 1.0)

    def test_fast_char_ends_match_prefix_decoding(self):
        import exp2_fixtures as fx

        if not (T3.LLM_STACK and fx.have_tokenizer()):
            self.skipTest("needs the local Vicuna_Radiology tokenizer")
        from xraybench import generator as gm
        from xraybench import visual_backbone as vb

        tok = gm.load_tokenizer(vb.VICUNA_RADIOLOGY_PATH)

        class Slow:                                    # hides convert_ids_to_tokens -> exact prefix decoding
            def decode(self, ids, skip_special_tokens=True):
                return tok.decode(ids, skip_special_tokens=skip_special_tokens)

        for text in ("Small left pleural effusion. No pneumothorax.", "Heart size is normal.  Lungs are clear.",
                     "ET tube 4.5 cm above the carina; NG tube in the stomach.", "Mild edema, unchanged."):
            ids = tok(text, add_special_tokens=False).input_ids
            self.assertEqual(LM.token_char_ends(tok, ids), LM.token_char_ends(Slow(), ids))
            self.assertEqual(LM.finding_mask(text, tok, ids).tolist(), LM.finding_mask(text, Slow(), ids).tolist())

    @unittest.skipUnless(HAVE_TORCH, "torch")
    def test_sample_tokens(self):
        logits = torch.tensor([[0.0, 2.0, 1.0, -1.0], [3.0, 3.0, 0.0, 0.0]])
        cfg0 = fg.SamplingConfig(0.0, 0.95, 1)
        self.assertEqual(fg.sample_tokens(logits, cfg0, [0.9, 0.9]).tolist(), [1, 0])
        tiny = fg.SamplingConfig(1e-4, 0.95, 1)
        self.assertEqual(fg.sample_tokens(logits[:1], tiny, [0.999]).tolist(), [1])
        nuc = fg.SamplingConfig(1.0, 0.01, 1)           # top-p keeps only the arg-max
        for u in (0.0, 0.5, 0.999):
            self.assertEqual(fg.sample_tokens(logits[:1], nuc, [u]).tolist(), [1])
        full = fg.SamplingConfig(1.0, 1.0, 1)
        p = torch.softmax(logits[0], -1).numpy()
        order = np.argsort(-p, kind="stable")
        cum = np.cumsum(p[order])
        for u in np.linspace(0.01, 0.99, 25):
            want = order[np.searchsorted(cum, u, side="right")]
            self.assertEqual(fg.sample_tokens(logits[:1], full, [u]).item(), want)
        with self.assertRaises(ValueError):
            fg.SamplingConfig(-1.0)
        a, b = fg.row_rng(1, "k").random(), fg.row_rng(1, "k").random()
        self.assertEqual(a, b)
        self.assertNotEqual(a, fg.row_rng(2, "k").random())


@unittest.skipUnless(T3.LLM_STACK and T3.HAVE_TORCH, T3.LLM_REASON)
class Exp6GenerationTests(T3.GencGenerationTests):
    test_conditions_one_invocation = None          # the arm-E tests run in their own module
    test_refusals = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.X = T3.load_script("exp6_generate")
        c0 = cls.cond[cls.cond["condition"].isin(["C0r", "NONE"])].copy()
        c0["condition"] = c0["condition"].replace({"C0r": "C0"})
        c0 = c0.drop(columns=["arm", "arm_model"])
        cls.rows = cls.root / "rows6.csv"
        c0.to_csv(cls.rows, index=False)
        cls.rows_df = c0.reset_index(drop=True)

    def args6(self, mode, out, name, rows=None, extra=()):
        c = self.c
        return [mode, "--run-dir", str(self.run_dir), "--checkpoint", "ckpt100", "--rows", str(rows or self.rows),
                "--manifest", str(c["manifest"]), "--manifest-sha256", c["manifest_sha"], "--cache-root-2b", str(self.c2b),
                "--llm-path", str(self.llm_path), "--no-4bit", "--device", "cpu", "--smoke", "--max-new-tokens", "6",
                "--nonquant-dtype", "fp32", "--batch-size", "3", "--out-dir", str(out), "--name", name, *extra]

    def test_greedy_equals_arm_e_engine_and_sampling(self):
        out = self.root / "g6"
        self.assertEqual(self.X.main(self.args6("generate", out, "greedy")), 0)
        self.assertEqual(self.G.main(self.base(out, self.rows) + ["--name", "armE"]), 0)
        a = pd.read_csv(out / "greedy.csv", dtype={"study_id": str}, keep_default_na=False)
        b = pd.read_csv(out / "armE.csv", dtype={"study_id": str}, keep_default_na=False)
        self.assertEqual(a["generated_report"].tolist(), b["generated_report"].tolist())
        self.assertEqual(a["row_key"].tolist(), self.rows_df["row_key"].tolist())
        # T -> 0 reproduces greedy; seeded sampling is batch-size and chunk independent
        self.assertEqual(self.X.main(self.args6("generate", out, "t0", extra=["--sample", "--temperature", "1e-6"])), 0)
        t0 = pd.read_csv(out / "t0.csv", dtype={"study_id": str}, keep_default_na=False)
        self.assertEqual(t0["generated_report"].tolist(), a["generated_report"].tolist())
        smp = ["--sample", "--temperature", "1.5", "--top-p", "1.0"]
        self.assertEqual(self.X.main(self.args6("generate", out, "s1", extra=smp)), 0)
        args = self.args6("generate", out, "s2", extra=smp + ["--chunk", "4"])
        args[args.index("--batch-size") + 1] = "2"
        self.assertEqual(self.X.main(args), 0)
        s1 = pd.read_csv(out / "s1.csv", dtype={"study_id": str}, keep_default_na=False)
        s2 = pd.read_csv(out / "s2.csv", dtype={"study_id": str}, keep_default_na=False)
        self.assertEqual(s1["generated_report"].tolist(), s2["generated_report"].tolist())
        self.assertNotEqual(s1["generated_report"].tolist(), a["generated_report"].tolist())
        self.assertEqual(self.X.main(self.args6("generate", out, "s3", extra=smp + ["--sample-seed", "7"])), 0)
        s3 = pd.read_csv(out / "s3.csv", dtype={"study_id": str}, keep_default_na=False)
        self.assertNotEqual(s1["generated_report"].tolist(), s3["generated_report"].tolist())
        rec = json.loads((out / "s1.json").read_text())
        self.assertEqual(rec["experiment"], "experiment6")
        self.assertFalse(rec["decoding"]["greedy"])
        self.assertNotIn("generated_report", json.dumps(rec["aggregates"]))

    def test_rescore(self):
        out = self.root / "r6"
        self.assertEqual(self.X.main(self.args6("generate", out, "greedy")), 0)
        self.assertEqual(self.X.main(self.args6("rescore", out, "resc", extra=["--texts", str(out / "greedy.csv")])), 0)
        r = pd.read_csv(out / "resc.csv", dtype={"study_id": str})
        self.assertEqual(r["row_key"].tolist(), self.rows_df["row_key"].tolist())
        for c in LM.STAT_COLUMNS + tuple(self.X.GCLS_COLUMNS):
            self.assertIn(c, r.columns)
        # NLL equals the model's own LM loss on the same layout (one row)
        GR = T3.load_script("exp2b_generate_reports")
        import argparse

        ns = argparse.Namespace(run_dir=self.run_dir, checkpoint="ckpt100", smoke=True, llm_path=self.llm_path, no_4bit=True,
                                precision="bf16", device="cpu", nonquant_dtype="fp32")
        model, *_ = GR.load_trained(ns)
        W = T3.load_script("exp3_arm_e_worker")
        orig = W.orig_raddino_cache("val", sorted(self.rows_df["study_id"].unique()), self.c["manifest_sha"], self.c2b)
        data = self.G.ConditionRows(self.rows_df, orig, [])
        texts = pd.read_csv(out / "greedy.csv", dtype={"study_id": str}, keep_default_na=False)["generated_report"].tolist()
        i = 0
        vis = data.visual([i])
        img = model.project(vis)
        embeds, mask, labels, _ = model.build_sequences([data.prompts[i]], img, [texts[i]], pad_side="right")
        with torch.no_grad():
            loss = model.llm(inputs_embeds=embeds, attention_mask=mask, labels=labels, return_dict=True).loss.item()
            got = LM.rescore_batch(model, [data.prompts[i]], vis, [texts[i]])[0]
            p = torch.sigmoid(model.classify(vis).float()).numpy()[0]
        n_all = got["tok_n"] + len(model.end_ids)
        total = got["tok_nll_sum"] + got["stop_nll"]
        self.assertAlmostEqual(total / n_all, loss, places=4)
        np.testing.assert_allclose(r.loc[0, self.X.GCLS_COLUMNS].to_numpy(float), p, rtol=1e-5, atol=1e-6)

    def test_greedy_path_identical_to_pre_change_engine(self):
        """sampling=None must be token-identical to xraybench/fast_greedy.py before the Exp 6 change
        (commit 3d65290), on a tiny CPU model, for pruned and continuous loops and several batch sizes."""
        import importlib.util
        import subprocess
        import tempfile

        src = subprocess.run(["git", "show", f"{PRE_CHANGE_COMMIT}:xraybench/fast_greedy.py"], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout
        self.assertNotIn("SamplingConfig", src)
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "fast_greedy_pre.py"
            f.write_text(src)
            spec = importlib.util.spec_from_file_location("xraybench.fast_greedy_pre", f)
            old = importlib.util.module_from_spec(spec)
            sys.modules["xraybench.fast_greedy_pre"] = old
            spec.loader.exec_module(old)
        GR = T3.load_script("exp2b_generate_reports")
        import argparse

        ns = argparse.Namespace(run_dir=self.run_dir, checkpoint="ckpt100", smoke=True, llm_path=self.llm_path, no_4bit=True,
                                precision="bf16", device="cpu", nonquant_dtype="fp32")
        model, *_ = GR.load_trained(ns)
        W = T3.load_script("exp3_arm_e_worker")
        orig = W.orig_raddino_cache("val", sorted(self.rows_df["study_id"].unique()), self.c["manifest_sha"], self.c2b)
        data = self.G.ConditionRows(self.rows_df, orig, [])
        n = len(self.rows_df)
        prompts = [data.prompts[i] for i in range(n)]
        vis = data.visual(list(range(n)))["raddino"]
        for bs, refill in ((1, False), (3, False), (3, True), (5, True), (n, False)):
            a = old.generate(model, prompts, vis, max_new_tokens=12, batch_size=bs, refill=refill)
            b = fg.generate(model, prompts, vis, max_new_tokens=12, batch_size=bs, refill=refill)
            c = fg.generate(model, prompts, vis, max_new_tokens=12, batch_size=bs, refill=refill, sampling=None)
            self.assertEqual(a, b, f"bs={bs} refill={refill}")
            self.assertEqual(a, c)

    def test_refusals6(self):
        out = self.root / "bad6"
        t = self.rows_df.copy()
        t["split"] = "test"
        p = self.root / "rows_test.csv"
        t.to_csv(p, index=False)
        log = self.root / "log6.csv"
        with self.assertRaises(SystemExit):
            self.X.main(self.args6("generate", out, "x", rows=p, extra=["--split", "test"]))
        with self.assertRaises(SystemExit):           # smoke settings never on test
            self.X.main(self.args6("generate", out, "x", rows=p, extra=["--split", "test", "--test-run", "--reason", "r",
                                                                         "--test-access-log", str(log)]))
        self.assertFalse(log.exists())
        with self.assertRaises(SystemExit):           # rescore needs texts
            self.X.main(self.args6("rescore", out, "x"))
        bad = self.rows_df.copy()
        bad["template"] = "label_only"
        bad["image_source"] = "none"
        bad.to_csv(p, index=False)
        with self.assertRaises(SystemExit):
            self.X.main(self.args6("generate", out, "x", rows=p))


if __name__ == "__main__":
    unittest.main()
