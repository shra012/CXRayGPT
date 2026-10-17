"""GREEN (xraybench.green_scorer): CPU tests with made-up text and mock / tiny models only.

* Prompt, response cleaning and parsing equal the reference code (Stanford-AIMI/GREEN
  commit 29567040): prompt SHA-256 and parsed values computed from the upstream functions
  (extracted with ``ast``) on the same made-up inputs.
* ``GreenScorer`` batching, input-order output, length sorting and caching with a mock
  tokenizer/model (any env with torch).
* Real tokenizer + tiny random LLaMA (2 layers) end to end on the CPU: chat formatting with
  the upstream template, left padding, batch-size invariance (xrb-llm env; skipped
  elsewhere). No GREEN weights are loaded; real GPU runs are Phase 7 only.
"""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from xraybench import green_scorer as G  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None
try:
    import transformers
    HAS_TF4 = int(transformers.__version__.split(".")[0]) == 4
except ImportError:  # pragma: no cover
    HAS_TF4 = False
VICUNA_TOK = REPO / "Vicuna_Radiology_fp16"

COMPLETION = """
[Explanation]:
The candidate misses a finding.

[Clinically Significant Errors]:
(a) False report of a finding in the candidate: 1. Small effusion.
(b) Missing a finding present in the reference: 2. Cardiomegaly; edema.
(c) Misidentification of a finding's anatomic location/position: 0.
(d) Misassessment of the severity of a finding: 0.
(e) Mentioning a comparison that isn't in the reference: 0.
(f) Omitting a comparison detailing a change from a prior study: 0.

[Clinically Insignificant Errors]:
(a) False report of a finding in the candidate: 0.
(b) Missing a finding present in the reference: 1. Old rib fracture.
(c) Misidentification of a finding's anatomic location/position: 0.
(d) Misassessment of the severity of a finding: 0.
(e) Mentioning a comparison that isn't in the reference: 0.
(f) Omitting a comparison detailing a change from a prior study: 0.

[Matched Findings]:
3. No pneumothorax; normal mediastinum; clear left lung.
"""
OTHERS = ["\n[Explanation]:\nx\n\n[Clinically Significant Errors]:\nNo errors.\n\n[Matched Findings]:\n0. none\n",
          "garbage without sections",
          "\n[Clinically Significant Errors]:\n(1) False: 2. a; b\n(3) Mis: 1. c\n\n[Matched Findings]:\n4. a; b; c; d",
          "[Matched Findings]:\n5. x\n"]
# upstream compute_green on COMPLETION, *OTHERS (computed with the reference code)
UPSTREAM_GREEN = [0.5, 0, 0, 4 / 7, 1.0]
# sha256 of upstream make_prompt on the made-up pair / the 400-word case
UPSTREAM_PROMPT_SHA = "a924974ee4da1010df8f7a9a35e9b6e4255c62638ddf9529a04bd52013a8fe33"
UPSTREAM_PROMPT_SHA_LONG = "7018987106d684ff7f3e3acfef422aced06955ae6c5dc2e0a70ca47d94816a14"


class TestUpstreamPort(unittest.TestCase):
    def test_prompt_identical_to_upstream(self):
        p = G.make_prompt("The heart is normal in size. No pleural effusion.", "Mild cardiomegaly. Small left effusion.")
        self.assertEqual(hashlib.sha256(p.encode()).hexdigest(), UPSTREAM_PROMPT_SHA)
        long = " ".join(f"w{i}" for i in range(400))
        p2 = G.make_prompt(long, "x  y\n z")
        self.assertEqual(hashlib.sha256(p2.encode()).hexdigest(), UPSTREAM_PROMPT_SHA_LONG)
        self.assertIn("w299", p2)
        self.assertNotIn("w300", p2)              # 300-word cut
        self.assertIn("3. Candidate Report:\n    x y z\n", p2)

    def test_clean_responses(self):
        self.assertEqual(G.clean_responses("<|user|>\nQ</s>\n<|assistant|>\n[Explanation]:\nfoo\n</s>"), "\nfoo\n")
        self.assertEqual(G.clean_responses("abc <unk> def</s>"), "abc  def")
        self.assertEqual(G.clean_responses("[Explanation]: a [Explanation]: b"), " b")

    def test_parse_and_score(self):
        for text, want in zip([COMPLETION, *OTHERS], UPSTREAM_GREEN):
            self.assertAlmostEqual(G.compute_green(text), want)
        row = G.parse_completion(COMPLETION)
        self.assertEqual(row["green_matched"], 3)
        self.assertEqual(row["green_sig_total"], 3)
        self.assertEqual((row["green_sig_a"], row["green_sig_b"]), (1, 2))
        self.assertEqual(row["green_insig_total"], 1)
        self.assertEqual(row["green_insig_b"], 1)
        self.assertEqual(row["green_has_matched_section"], 1)
        self.assertEqual(set(row), set(G.SCORE_COLUMNS))
        self.assertEqual(G.parse_completion("garbage")["green_has_matched_section"], 0)
        self.assertEqual(G.parse_error_counts("garbage", G.CATEGORIES[0], for_reward=True), (None, None))
        with self.assertRaises(ValueError):
            G.parse_error_counts("x", "Bogus")


class _MockTokenizer:
    eos_token, eos_token_id, pad_token_id = "</s>", 2, 2

    def __init__(self):
        self.registry = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert messages[1] == {"from": "gpt", "value": ""} and add_generation_prompt and not tokenize
        return f"<|user|>\n{messages[0]['value']}</s>\n<|assistant|>\n</s>\n<|assistant|>"

    def __call__(self, texts, return_tensors=None, padding=False, truncation=False, max_length=None):
        if isinstance(texts, str):
            return {"input_ids": list(range(len(texts)))}
        ids = []
        for t in texts:
            self.registry.append(t)
            ids.append([len(self.registry) - 1])
        t_ = torch.tensor(ids)
        return {"input_ids": t_, "attention_mask": torch.ones_like(t_)}

    def batch_decode(self, out, skip_special_tokens=True):
        res = []
        for row in out.tolist():
            text = self.registry[row[0]]
            cand = text.split("3. Candidate Report:\n    ")[1].split("\n")[0]
            sig, matched = (int(x) for x in cand.split("|"))
            res.append(text + f"\n[Explanation]:\nok\n\n[Clinically Significant Errors]:\n(a) X: {sig}. y\n\n"
                              f"[Matched Findings]:\n{matched}. z\n</s>")
        return res


class _MockModel:
    def __init__(self):
        self.batch_sizes = []

    def generate(self, input_ids, attention_mask, **kw):
        assert kw["do_sample"] is False and kw["max_length"] == G.MAX_LENGTH
        self.batch_sizes.append(len(input_ids))
        return input_ids


@unittest.skipIf(torch is None, "torch not installed")
class TestScorerMock(unittest.TestCase):
    def test_order_batches_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "g.json.gz"
            refs = ["Reference one." * (i + 1) for i in range(7)]
            cands = [f"{i % 3}|{i}" for i in range(7)]
            m, tok = _MockModel(), _MockTokenizer()
            sc = G.GreenScorer(m, tok, batch_size=3, cache_path=cache)
            self.assertEqual(tok.chat_template, G.CHAT_TEMPLATE)
            self.assertEqual((tok.pad_token, tok.padding_side), ("</s>", "left"))
            rows = sc.score(refs, cands)
            self.assertEqual(m.batch_sizes, [3, 3, 1])
            for i, r in enumerate(rows):
                sig, matched = i % 3, i
                self.assertEqual(r["green_matched"], matched)
                self.assertAlmostEqual(r["green"], 0.0 if matched == 0 else matched / (matched + sig))
            self.assertTrue(cache.exists())
            m2 = _MockModel()
            sc2 = G.GreenScorer(m2, _MockTokenizer(), batch_size=3, cache_path=cache)
            self.assertEqual(sc2.score(refs, cands), rows)
            self.assertEqual(m2.batch_sizes, [])                 # cached
            m3 = _MockModel()
            sc3 = G.GreenScorer(m3, _MockTokenizer(), batch_size=4, cache_path=cache, cache_tag="other")
            sc3.score(refs[:2] * 2, cands[:2] * 2)               # duplicates scored once; new tag -> no reuse
            self.assertEqual(m3.batch_sizes, [2])
            self.assertEqual(sc.info()["batch_size"], 3)
            with self.assertRaises(ValueError):
                sc.score(["a"], [])

    def test_load_refuses_bad_precision_and_missing_files(self):
        with self.assertRaises(ValueError):
            G.GreenScorer.load(precision="int3", device="cpu")
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            G.GreenScorer.load(Path(tmp), precision="4bit", device="cpu")


@unittest.skipUnless(torch is not None and HAS_TF4 and (VICUNA_TOK / "tokenizer.model").exists(),
                     "needs transformers 4.x (xrb-llm) and the local LLaMA tokenizer")
class TestTinyLlamaCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer

        # Same sentencepiece model as GREEN (tokenizer.model sha256 9e556afd...).
        cls.tok = LlamaTokenizer.from_pretrained(str(VICUNA_TOK), add_eos_token=True, padding_side="left")
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=32000, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=2048)
        cls.model = LlamaForCausalLM(cfg).eval()

    def test_chat_text_and_generation(self):
        sc = G.GreenScorer(self.model, self.tok, batch_size=2, max_length=760, length_sort=True)
        prompt = G.make_prompt("Small left effusion.", "No effusion.")
        chat = sc._chat_text(prompt)
        # HF renders chat templates with trim_blocks/lstrip_blocks (as for upstream)
        self.assertEqual(chat, "<|user|>\n" + prompt + "</s>\n<|assistant|>\n</s>\n<|assistant|>\n")
        enc = self.tok(chat)["input_ids"]
        self.assertEqual((enc[0], enc[-1]), (1, 2))        # BOS ... EOS (add_eos_token=True, as upstream)
        refs = ["Small left effusion.", "Heart size normal. Lungs clear.", "Mild edema."]
        hyps = ["No effusion.", "Normal heart and clear lungs, no effusion seen today.", "Edema."]
        rows2 = sc.score(refs, hyps)
        sc1 = G.GreenScorer(self.model, self.tok, batch_size=1, max_length=760, length_sort=False)
        rows1 = sc1.score(refs, hyps)
        self.assertEqual(rows1, rows2)                      # batch / order invariant (fp32, left padding)
        self.assertEqual(len(rows2), 3)
        for r in rows2:
            self.assertGreaterEqual(r["green"], 0.0)
            self.assertLessEqual(r["green"], 1.0)


@unittest.skipUnless(torch is not None and HAS_TF4 and (G.DEFAULT_MODEL_DIR / "tokenization_chexagent.py").exists(),
                     "needs transformers 4.x (xrb-llm) and models_external/GREEN-RadLlama2-7b (tokenizer files only)")
class TestGreenTokenizerCPU(unittest.TestCase):
    """The pinned GREEN tokenizer (remote code, sha256-checked); no weights are loaded."""

    def test_tokenizer_and_tiny_model(self):
        from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer

        tok = G.load_tokenizer()
        self.assertEqual(type(tok).__name__, "CheXagentTokenizer")
        self.assertTrue(tok.add_eos_token)
        ref = LlamaTokenizer.from_pretrained(str(G.DEFAULT_MODEL_DIR), add_eos_token=True, legacy=False)
        chat = "<|user|>\n" + G.make_prompt("Small left effusion.", "No effusion; 3 mm nodule.") + \
            "</s>\n<|assistant|>\n</s>\n<|assistant|>\n"
        self.assertEqual(tok(chat)["input_ids"], ref(chat)["input_ids"])
        torch.manual_seed(1)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32000, hidden_size=32, intermediate_size=64,
                                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                             max_position_embeddings=2048)).eval()
        sc = G.GreenScorer(model, tok, batch_size=2, max_length=700)
        self.assertEqual(sc._chat_text("P"), "<|user|>\nP</s>\n<|assistant|>\n</s>\n<|assistant|>\n")
        rows = sc.score(["Small left effusion.", "Mild edema."], ["No effusion.", "Edema."])
        self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
