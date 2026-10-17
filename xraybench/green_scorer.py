"""GREEN score with the local GREEN-RadLlama2-7b model (protocol 5.2; DESIGN.md sections 3, 10).

Ostmeier et al. 2024, "GREEN: Generative Radiology Report Evaluation and Error Notation"
(Findings of EMNLP 2024). Reference code: github.com/Stanford-AIMI/GREEN, package
``green_score`` (setup.py licence MIT), commit ``29567040`` (``green_score/green.py``,
``green_score/utils.py``). Model: Hugging Face ``StanfordAIMI/GREEN-RadLlama2-7b``, revision
``832389d5`` (model-card licence ``llama2``, i.e. the Llama 2 Community License; fine-tuned
from ``StanfordAIMI/RadLLaMA-7b``), downloaded to ``models_external/GREEN-RadLlama2-7b`` and
verified file by file (``MODEL_FILES``). Inference is local only; report text never leaves
the machine (DUA).

What is ported verbatim from the reference code (checked in ``tests/test_exp2_green.py``):

* ``make_prompt(reference, candidate)``: each report is cut to its first 300
  whitespace-separated words and placed in the fixed instruction prompt.
* chat formatting: messages ``[{"from": "human", "value": prompt}, {"from": "gpt", "value": ""}]``
  through ``CHAT_TEMPLATE`` with ``add_generation_prompt=True``; the tokenizer is the model's
  own (``tokenization_chexagent.py``, ``add_eos_token=True``, left padding, pad = EOS),
  truncation to 2,048 tokens.
* decoding: greedy (``do_sample=False``), ``max_length=2048`` (prompt + completion), EOS stop;
  ``batch_decode(skip_special_tokens=True)`` then ``clean_responses``.
* parsing (``parse_error_counts``) and the score::

      GREEN = matched / (matched + Σ_{a..f} clinically significant errors)   if matched > 0
            = 0                                                                if matched = 0

  The clinically insignificant counts are parsed and reported but do not enter the score.
  A completion without a "[Matched Findings]" section therefore scores 0 (as upstream).

Departures (throughput / memory on one 16 GB GPU; recorded in every score file):

* Precision: upstream loads fp16. The fp16 weights (13.5 GB) do not fit under the 14,848 MiB
  VRAM limit (P6(8)) together with a KV cache, so ``precision`` offers ``fp16``, ``bf16``,
  ``8bit`` (LLM.int8) and ``4bit`` (NF4, double quantisation, fp16 compute). The choice is a
  user decision before Phase 7 (see ``experiments/experiment2/SCORERS.md``); fp16/bf16 are
  refused when the weights alone exceed the VRAM cap.
* Batching: upstream uses batch 8 in input order; here the batch size is a parameter
  (default 8) and studies may be sorted by prompt length (``length_sort``) to reduce padding.
  Outputs are returned in input order.
* Cache: completions and parsed counts are cached per (model revision, precision, reference,
  candidate) in a local git-ignored ``.json.gz`` (MIMIC-derived; never committed).

Model loading imports torch / transformers lazily; the prompt, parsing and score code is
pure Python and CPU-testable.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from . import REPO_ROOT

HF_REPO = "StanfordAIMI/GREEN-RadLlama2-7b"
HF_REVISION = "832389d56bbd45a36bbd61dfa4f0be76e99f1dad"
MODEL_LICENSE = "llama2 (Llama 2 Community License; HF model card)"
CODE_REPO = "https://github.com/Stanford-AIMI/GREEN"
CODE_COMMIT = "29567040fba813e1d62503954ec234e056807d05"
CODE_LICENSE = "MIT (green_score setup.py; the repository has no LICENSE file)"
DEFAULT_MODEL_DIR = REPO_ROOT / "models_external" / "GREEN-RadLlama2-7b"
DEFAULT_CACHE_DIR = REPO_ROOT / "experiments" / "experiment2" / "scorer_cache"
# HF LFS sha256 (weights, tokenizer.model) or sha256 of the downloaded file at HF_REVISION.
MODEL_FILES = {
    "model-00001-of-00003.safetensors": "6123664f7ec846809e176164cfcbe5d1fc093db533e03d710c42a6304b58f74b",
    "model-00002-of-00003.safetensors": "624058eaf73ec34d4113390bdda20be416fb73cd9ab08f27a2e81b101dc62b33",
    "model-00003-of-00003.safetensors": "d1082c88976866c4c91fad6522c521a911a5f5026f0b371357d0341c2c9be21b",
    "tokenizer.model": "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
}
# Small files: sha256 of the files downloaded at HF_REVISION (2026-10-17); checked like
# MODEL_FILES (tokenization_chexagent.py is executed as remote code).
SMALL_FILES: Dict[str, str] = {
    "tokenization_chexagent.py": "41cd5a036cb6f78b0ed3e8557e36a9f16739f9e977568c3d6d8e50f7e6d98b07",
    "tokenizer_config.json": "f3f9570f456ef91657c1f3f38b75f48a54f59db84fcc8e55a5c04057b1540685",
    "special_tokens_map.json": "7142ace60dcc4f3baba2057b7427e8130ec3e1bc4098d466249dbffe044dfb44",
    "added_tokens.json": "3121be9b22d3660de5c92f16d6f24530baad2f74c1539f854cdb818860056c1a",
    "config.json": "d001b4b2b08dd2bd05d47e726cf271aac01923d56f9cba237b2c9953737a8c3d",
    "generation_config.json": "16ee210ea76bb5a21cd2adb1904e80fc4c81c2d844e7f3bc9a588c073f328889",
    "model.safetensors.index.json": "091fdb60b8ee3713df38fd6f9849c3aa82d7eeeb5f6d224a77139543b1db8652",
}
WEIGHTS_BYTES = 4938985352 + 4947390880 + 3590488816
PRECISIONS = ("fp16", "bf16", "8bit", "4bit")
MAX_LENGTH = 2048
MAX_WORDS = 300
UPSTREAM_BATCH_SIZE = 8

CATEGORIES = ("Clinically Significant Errors", "Clinically Insignificant Errors", "Matched Findings")
SUB_CATEGORIES = (
    "(a) False report of a finding in the candidate",
    "(b) Missing a finding present in the reference",
    "(c) Misidentification of a finding's anatomic location/position",
    "(d) Misassessment of the severity of a finding",
    "(e) Mentioning a comparison that isn't in the reference",
    "(f) Omitting a comparison detailing a change from a prior study",
)
SUB_KEYS = ("a", "b", "c", "d", "e", "f")
SCORE_COLUMNS = (("green", "green_matched", "green_sig_total", "green_insig_total")
                 + tuple(f"green_sig_{k}" for k in SUB_KEYS) + tuple(f"green_insig_{k}" for k in SUB_KEYS)
                 + ("green_has_matched_section",))
METRIC_KEYS = ("green", "green_matched", "green_sig_total", "green_insig_total")
DEFINITION = ("GREEN (Ostmeier et al. 2024) with GREEN-RadLlama2-7b@" + HF_REVISION[:8]
              + ": matched / (matched + clinically significant errors a-f), 0 if matched = 0; "
                "greedy, max_length 2048; mean over studies")

CHAT_TEMPLATE = (
    "{% for message in messages %}\n{% if message['from'] == 'human' %}\n{{ '<|user|>\n' + message['value'] "
    "+ eos_token }}\n{% elif message['from'] == 'system' %}\n{{ '<|system|>\n' + message['value'] + eos_token "
    "}}\n{% elif message['from'] == 'gpt' %}\n{{ '<|assistant|>\n'  + message['value'] + eos_token }}\n{% endif "
    "%}\n{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>' }}\n{% endif %}\n{% endfor %}"
)


# ------------------------------------------------------------ prompt (verbatim)
def make_prompt(text1: str, text2: str, max_len: int = MAX_WORDS) -> str:
    """Upstream ``green_score.utils.make_prompt``: text1 = reference, text2 = candidate."""
    text1 = " ".join(text1.split()[:max_len])
    text2 = " ".join(text2.split()[:max_len])
    prompt = f"Objective: Evaluate the accuracy of a candidate radiology report in comparison to a reference radiology report composed by expert radiologists.\n\n    Process Overview: You will be presented with:\n\n    1. The criteria for making a judgment.\n    2. The reference radiology report.\n    3. The candidate radiology report.\n    4. The desired format for your assessment.\n\n    1. Criteria for Judgment:\n\n    For each candidate report, determine:\n\n    The count of clinically significant errors.\n    The count of clinically insignificant errors.\n\n    Errors can fall into one of these categories:\n\n    a) False report of a finding in the candidate.\n    b) Missing a finding present in the reference.\n    c) Misidentification of a finding's anatomic location/position.\n    d) Misassessment of the severity of a finding.\n    e) Mentioning a comparison that isn't in the reference.\n    f) Omitting a comparison detailing a change from a prior study.\n    Note: Concentrate on the clinical findings rather than the report's writing style. Evaluate only the findings that appear in both reports.\n\n    2. Reference Report:\n    {text1}\n\n    3. Candidate Report:\n    {text2}\n\n    4. Reporting Your Assessment:\n\n    Follow this specific format for your output, even if no errors are found:\n    ```\n    [Explanation]:\n    <Explanation>\n\n    [Clinically Significant Errors]:\n    (a) <Error Type>: <The number of errors>. <Error 1>; <Error 2>; ...; <Error n>\n    ....\n    (f) <Error Type>: <The number of errors>. <Error 1>; <Error 2>; ...; <Error n>\n\n    [Clinically Insignificant Errors]:\n    (a) <Error Type>: <The number of errors>. <Error 1>; <Error 2>; ...; <Error n>\n    ....\n    (f) <Error Type>: <The number of errors>. <Error 1>; <Error 2>; ...; <Error n>\n\n    [Matched Findings]:\n    <The number of matched findings>. <Finding 1>; <Finding 2>; ...; <Finding n>\n    ```\n"  # noqa: E501
    return prompt


def chat_messages(prompt: str) -> List[Dict[str, str]]:
    return [{"from": "human", "value": prompt}, {"from": "gpt", "value": ""}]


def clean_responses(response: str) -> str:
    """Upstream ``green_score.utils.clean_responses`` (including its ``or`` quirk)."""
    if "[Explanation]:" in response:
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1]
        if ("[Explanation]:\n    <Explanation>\n" or "[Explanation]:\n<Explanation>") in response:
            response = response.split("[Explanation]:")[1]
        else:
            response = response.split("[Explanation]:")[-1]
    if "<|assistant|>" in response:
        response = response.split("<|assistant|>")[-1]
    return response.replace("</s>", "").replace("<unk>", "")


# --------------------------------------------------------------- parsing (verbatim)
def parse_error_counts(text: str, category: str, for_reward: bool = False) -> Tuple[Optional[int], Optional[List[int]]]:
    """Upstream ``GREEN.parse_error_counts``: (sum, [a..f]) for an error category, or
    (matched, [0]*6) for "Matched Findings"."""
    if category not in CATEGORIES:
        raise ValueError(f"Category {category} is not a valid category. Please choose from {CATEGORIES}.")
    pattern = rf"\[{category}\]:\s*(.*?)(?:\n\s*\n|\Z)"
    category_text = re.search(pattern, text, re.DOTALL)
    sum_counts = 0
    sub_counts = [0 for _ in range(6)]
    if not category_text:
        if for_reward:
            return None, None
        return sum_counts, sub_counts
    if category_text.group(1).startswith("No"):
        return sum_counts, sub_counts
    if category == "Matched Findings":
        counts = re.findall(r"^\b\d+\b(?=\.)", category_text.group(1))
        if len(counts) > 0:
            sum_counts = int(counts[0])
        return sum_counts, sub_counts
    sub_categories = [s.split(" ", 1)[0] + " " for s in SUB_CATEGORIES]
    matches = sorted(re.findall(r"\([a-f]\) .*", category_text.group(1)))
    if len(matches) == 0:
        matches = sorted(re.findall(r"\([1-6]\) .*", category_text.group(1)))
        sub_categories = [f"({i})" + " " for i in range(1, len(SUB_CATEGORIES) + 1)]
    for position, sub_category in enumerate(sub_categories):
        for match in range(len(matches)):
            if matches[match].startswith(sub_category):
                count = re.findall(r"(?<=: )\b\d+\b(?=\.)", matches[match])
                if len(count) > 0:
                    sub_counts[position] = int(count[0])
    return sum(sub_counts), sub_counts


def compute_green(response: str) -> float:
    """Upstream ``GREEN.compute_green`` (never None: ``for_reward`` is False there)."""
    _, sig_errors = parse_error_counts(response, CATEGORIES[0])
    matched, _ = parse_error_counts(response, CATEGORIES[2])
    if matched == 0:
        return 0.0
    return matched / (matched + sum(sig_errors))


def parse_completion(response: str) -> Dict[str, float]:
    """All numbers of one cleaned completion (one row of a GREEN score file)."""
    sig_total, sig = parse_error_counts(response, CATEGORIES[0])
    insig_total, insig = parse_error_counts(response, CATEGORIES[1])
    matched, _ = parse_error_counts(response, CATEGORIES[2])
    row: Dict[str, float] = {"green": float(compute_green(response)), "green_matched": int(matched),
                             "green_sig_total": int(sig_total), "green_insig_total": int(insig_total)}
    for k, a, b in zip(SUB_KEYS, sig, insig):
        row[f"green_sig_{k}"] = int(a)
        row[f"green_insig_{k}"] = int(b)
    row["green_has_matched_section"] = int(bool(re.search(r"\[Matched Findings\]:", response)))
    return row


def sha256_file(path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def pair_key(reference: str, candidate: str, tag: str) -> str:
    return hashlib.sha256(f"{tag}\x1e{reference}\x1f{candidate}".encode("utf-8")).hexdigest()


def verify_model_dir(model_dir: Path = DEFAULT_MODEL_DIR, full: bool = True) -> Dict[str, str]:
    """Check every pinned file (weights by LFS sha256; small files by recorded sha256)."""
    model_dir = Path(model_dir)
    got = {}
    for name, want in {**MODEL_FILES, **SMALL_FILES}.items():
        p = model_dir / name
        if not p.exists():
            raise FileNotFoundError(f"{p} missing; download {HF_REPO}@{HF_REVISION} (SCORERS.md)")
        if full or name in SMALL_FILES or name == "tokenizer.model":
            h = sha256_file(p)
            if h != want:
                raise RuntimeError(f"sha256 mismatch for {p}: {h}")
            got[name] = h
    return got


def load_tokenizer(model_dir: Path = DEFAULT_MODEL_DIR, verify: bool = True):
    """The GREEN tokenizer exactly as upstream: ``AutoTokenizer(add_eos_token=True,
    use_fast=True, trust_remote_code=True, padding_side="left")``. The remote code is
    ``tokenization_chexagent.py`` of the pinned revision (a sentencepiece LLaMA tokenizer with
    ``legacy=False``; no network use on this path), SHA-256-checked before it is executed."""
    from transformers import AutoTokenizer

    model_dir = Path(model_dir)
    if verify:
        for name in ("tokenization_chexagent.py", "tokenizer_config.json", "special_tokens_map.json",
                     "added_tokens.json"):
            h = sha256_file(model_dir / name)
            if h != SMALL_FILES[name]:
                raise RuntimeError(f"sha256 mismatch for {model_dir / name}: {h}")
        if sha256_file(model_dir / "tokenizer.model") != MODEL_FILES["tokenizer.model"]:
            raise RuntimeError("sha256 mismatch for tokenizer.model")
    return AutoTokenizer.from_pretrained(str(model_dir), add_eos_token=True, use_fast=True, trust_remote_code=True,
                                         padding_side="left")


class CompletionCache:
    """pair key -> {"completion": text, ...parsed}; gzip JSON, local and git-ignored."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self.data: Dict[str, dict] = {}
        if self.path and self.path.exists():
            with gzip.open(self.path, "rt", encoding="utf-8") as f:
                self.data = json.load(f)["entries"]

    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump({"entries": self.data}, f)
        os.replace(tmp, self.path)


# --------------------------------------------------------------------- scorer
class GreenScorer:
    """Batched local GREEN inference. Use ``GreenScorer.load(...)`` for the real model or
    pass ``model`` / ``tokenizer`` objects directly (tests: tiny or mock models)."""

    def __init__(self, model, tokenizer, *, device: str = "cpu", batch_size: int = UPSTREAM_BATCH_SIZE,
                 max_length: int = MAX_LENGTH, length_sort: bool = True, cache_path: Optional[Path] = None,
                 provenance: Optional[Mapping] = None, cache_tag: str = "test"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.length_sort = bool(length_sort)
        self.cache = CompletionCache(cache_path)
        self.cache_tag = cache_tag
        self.provenance = dict(provenance or {})
        self.n_generated = 0
        self._prepare_tokenizer()

    def _prepare_tokenizer(self):
        tok = self.tokenizer
        tok.chat_template = CHAT_TEMPLATE
        tok.pad_token = tok.eos_token
        tok.clean_up_tokenization_spaces = True
        tok.padding_side = "left"

    @classmethod
    def load(cls, model_dir: Path = DEFAULT_MODEL_DIR, *, precision: str = "4bit", device: str = "cuda",
             vram_cap_mib: int = 14336, verify: bool = True, **kwargs) -> "GreenScorer":
        import torch
        import transformers
        from transformers import AutoModelForCausalLM

        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        model_dir = Path(model_dir)
        hashes = verify_model_dir(model_dir, full=verify)
        prov: Dict[str, object] = {"hf_repo": HF_REPO, "hf_revision": HF_REVISION, "model_license": MODEL_LICENSE,
                                   "code_repo": CODE_REPO, "code_commit": CODE_COMMIT, "code_license": CODE_LICENSE,
                                   "file_sha256": hashes, "precision": precision, "device": device,
                                   "torch": torch.__version__, "transformers": transformers.__version__,
                                   "definition": DEFINITION}
        on_cuda = device.startswith("cuda")
        if on_cuda:
            dev = torch.device(device if ":" in device else "cuda:0")
            total_mib = torch.cuda.get_device_properties(dev).total_memory / 2**20
            if vram_cap_mib:
                torch.cuda.set_per_process_memory_fraction(min(1.0, vram_cap_mib / total_mib), dev)
                prov["vram_cap_mib"] = vram_cap_mib
                if precision in ("fp16", "bf16") and WEIGHTS_BYTES / 2**20 > vram_cap_mib - 1024:
                    raise RuntimeError(f"{precision} weights ({WEIGHTS_BYTES / 2**20:.0f} MiB) do not fit under the "
                                       f"{vram_cap_mib} MiB cap with a KV cache; use 8bit or 4bit")
            torch.cuda.reset_peak_memory_stats(dev)
        load_kw: Dict[str, object] = {"torch_dtype": torch.bfloat16 if precision == "bf16" else torch.float16,
                                      "trust_remote_code": False}
        if precision in ("8bit", "4bit"):
            from transformers import BitsAndBytesConfig

            if not on_cuda:
                raise RuntimeError("8bit/4bit need CUDA")
            load_kw["quantization_config"] = (
                BitsAndBytesConfig(load_in_8bit=True) if precision == "8bit" else
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.float16))
        load_kw["device_map"] = {"": dev.index or 0} if on_cuda else {"": "cpu"}
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kw)
        model.eval()
        tok = load_tokenizer(model_dir, verify=False)      # files verified above
        prov["tokenizer_class"] = type(tok).__name__
        tag = f"{HF_REVISION}|{precision}|max_length={MAX_LENGTH}"
        return cls(model, tok, device=device, provenance=prov, cache_tag=tag, **kwargs)

    def info(self) -> Dict[str, object]:
        out = {**self.provenance, "batch_size": self.batch_size, "max_length": self.max_length,
               "length_sort": self.length_sort, "decoding": "greedy (do_sample=False), EOS stop",
               "n_cached": len(self.cache.data), "n_generated_this_run": self.n_generated}
        try:
            import torch

            if self.device.startswith("cuda") and torch.cuda.is_available():
                out["peak_vram_mib"] = {"allocated": torch.cuda.max_memory_allocated() / 2**20,
                                        "reserved": torch.cuda.max_memory_reserved() / 2**20}
        except ImportError:  # pragma: no cover
            pass
        return out

    def _chat_text(self, prompt: str) -> str:
        return self.tokenizer.apply_chat_template(chat_messages(prompt), tokenize=False, add_generation_prompt=True)

    def _generate(self, prompts: Sequence[str]) -> List[str]:
        import torch

        texts = [self._chat_text(p) for p in prompts]
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self.model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                      eos_token_id=self.tokenizer.eos_token_id,
                                      pad_token_id=self.tokenizer.pad_token_id, max_length=self.max_length,
                                      do_sample=False, temperature=None, top_p=None)
        responses = self.tokenizer.batch_decode(out, skip_special_tokens=True)
        return [clean_responses(r) for r in responses]

    def score(self, references: Sequence[str], candidates: Sequence[str], progress_every: int = 0,
              checkpoint_every: int = 200) -> List[Dict[str, float]]:
        """Parsed GREEN row per (reference, candidate) pair, in input order."""
        if len(references) != len(candidates):
            raise ValueError("references and candidates must have equal length")
        refs = ["" if r is None else str(r) for r in references]
        hyps = ["" if c is None else str(c) for c in candidates]
        keys = [pair_key(r, h, self.cache_tag) for r, h in zip(refs, hyps)]
        todo: Dict[str, Tuple[str, str]] = {}
        for k, r, h in zip(keys, refs, hyps):
            if k not in self.cache.data and k not in todo:
                todo[k] = (r, h)
        items = list(todo.items())
        prompts = {k: make_prompt(r, h) for k, (r, h) in items}
        if self.length_sort:
            lengths = {k: len(self.tokenizer(self._chat_text(p))["input_ids"]) for k, p in prompts.items()}
            items.sort(key=lambda kv: lengths[kv[0]])
        t0, since_save = time.time(), 0
        for lo in range(0, len(items), self.batch_size):
            chunk = items[lo: lo + self.batch_size]
            completions = self._generate([prompts[k] for k, _ in chunk])
            for (k, _), c in zip(chunk, completions):
                self.cache.data[k] = {"completion": c, **parse_completion(c)}
            self.n_generated += len(chunk)
            since_save += len(chunk)
            if self.device.startswith("cuda"):
                import torch

                torch.cuda.empty_cache()
            if since_save >= checkpoint_every:
                self.cache.save()
                since_save = 0
            if progress_every and (lo // self.batch_size) % max(1, progress_every // self.batch_size) == 0:
                print(f"  green {lo + len(chunk):,}/{len(items):,} new pairs ({time.time() - t0:.0f}s)", flush=True)
        self.cache.save()
        return [{c: self.cache.data[k][c] for c in SCORE_COLUMNS} for k in keys]
