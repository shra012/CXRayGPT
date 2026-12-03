#!/usr/bin/env python3
"""Experiment 5 [GPU]: NLI judges (DESIGN.md section 7) - RadNLI dev selection and judging of pairs.

Candidates (D7): cross-encoders ``cross-encoder/nli-deberta-v3-base`` and ``-large`` (pinned revisions in
``models_external/exp5/PROVENANCE.json``; env xrb-llm) for slot J; ``google/gemma-4-E4B-it`` (local HF
cache, 4-bit NF4, env base / transformers 5) with <= 3 prompt variants for slot J2. No fine-tuning.
Local models only. Labels: entailment / neutral / contradiction.

Subcommands
-----------
``radnli-dev --family {xenc,gemma}``  every candidate (and prompt) of the family on RadNLI **dev** only;
    per-pair predictions -> ``experiments/experiment5/runs/judge/`` (git-ignored), aggregates ->
    ``experiments/experiment5/runs/judge/dev_<family>.json``. The RadNLI test file is never opened here.
``radnli-test --family {xenc,gemma} --access-file F --out-dir D``  the selected judge of the family (J = Gemma
    P2, J2 = DeBERTa-v3-base; A-E5-7, user-accepted 2026-12-01) on RadNLI **test**, once (D9). Needs the access
    record written by ``scripts/exp5_test.py access --step RADNLI`` (one guarded access covers both judges);
    in a preflight record (mode ``preflight``) the dev file's first 16 pairs are used instead and the test file
    is not opened. Per-pair probabilities (.npz) and aggregates (.json) -> D.
``pairs --family ... --model ... [--prompt ...] --pairs in.jsonl --out out.npz``  judge (premise,
    hypothesis) pairs (val faithfulness runs); class probabilities saved, nothing printed.

Nothing prints premise / hypothesis text.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

CLASSES = ("entailment", "neutral", "contradiction")
RADNLI_DEV = REPO / "data" / "external" / "radnli-report-inference-1.0.0" / "radnli_dev_v1.jsonl"
RADNLI_TEST = REPO / "data" / "external" / "radnli-report-inference-1.0.0" / "radnli_test_v1.jsonl"
SELECTED = {"gemma": ("J", "gemma-4-E4B-it|P2"), "xenc": ("J2", "deberta-v3-base")}  # A-E5-7, accepted 2026-12-01
XENC = {"deberta-v3-base": REPO / "models_external/exp5/cross-encoder__nli-deberta-v3-base",
        "deberta-v3-large": REPO / "models_external/exp5/cross-encoder__nli-deberta-v3-large"}
GEMMA = "google/gemma-4-E4B-it"
OUT = REPO / "experiments" / "experiment5" / "runs" / "judge"
VRAM_CAP_MIB = 12288

PROMPTS = {
    "P1": ("Premise: {p}\nHypothesis: {h}\n\nDoes the premise entail the hypothesis, contradict it, or neither? "
           "Answer with exactly one word: entailment, contradiction, or neutral."),
    "P2": ("You are a radiologist reading chest X-ray reports. Statement A comes from a report. Statement B is a claim "
           "about the same chest X-ray.\nA: {p}\nB: {h}\n\nIf A being true means B must be true, answer entailment. If A "
           "being true means B must be false, answer contradiction. Otherwise answer neutral. Answer with one word."),
    "P3": ("Natural language inference on radiology text. Decide the relation of the hypothesis to the premise.\n"
           "- entailment: the premise states or clearly implies the hypothesis (same finding, compatible location, "
           "laterality and severity).\n- contradiction: the premise states the opposite (e.g. a finding is present in "
           "one and absent in the other, or the laterality conflicts).\n- neutral: the premise does not settle the "
           "hypothesis.\n\nPremise: {p}\nHypothesis: {h}\n\nAnswer with one word: entailment, neutral, or contradiction."),
}


def cap_vram():
    import torch

    tot = torch.cuda.get_device_properties(0).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, VRAM_CAP_MIB / tot))


# ---------------------------------------------------------------- cross-encoder
class XEnc:
    def __init__(self, path: Path, device="cuda"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(path)
        self.m = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        id2 = {int(k): v.lower() for k, v in self.m.config.id2label.items()}
        self.order = [next(i for i, n in id2.items() if n == c) for c in CLASSES]

    def probs(self, pairs: Sequence[Tuple[str, str]], batch: int = 64) -> np.ndarray:
        out = []
        idx = np.argsort([len(p) + len(h) for p, h in pairs])
        res = np.zeros((len(pairs), 3), np.float32)
        for lo in range(0, len(idx), batch):
            ii = idx[lo:lo + batch]
            enc = self.tok([pairs[i][0] for i in ii], [pairs[i][1] for i in ii], truncation=True, max_length=512,
                           padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad(), self.torch.autocast("cuda", dtype=self.torch.float16):
                lg = self.m(**enc).logits.float()
            res[ii] = self.torch.softmax(lg, -1)[:, self.order].cpu().numpy()
        return res


# ---------------------------------------------------------------- Gemma (constrained next-token scoring)
class GemmaJudge:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(GEMMA)
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        self.m = AutoModelForImageTextToText.from_pretrained(GEMMA, quantization_config=q, device_map={"": 0},
                                                             dtype=torch.bfloat16).eval()
        self.tok.padding_side = "left"
        self.word_ids = []
        for c in CLASSES:
            ids = set()
            for v in (c, c.capitalize(), " " + c, " " + c.capitalize()):
                t = self.tok.encode(v, add_special_tokens=False)
                if t:
                    ids.add(t[0])
            self.word_ids.append(sorted(ids))
        flat = [i for ws in self.word_ids for i in ws]
        if len(flat) != len(set(flat)):
            raise SystemExit("class words share a first token; constrained scoring is ambiguous")

    def prompt(self, template: str, p: str, h: str) -> str:
        msgs = [{"role": "user", "content": template.format(p=p, h=h)}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def probs(self, pairs: Sequence[Tuple[str, str]], template: str, batch: int = 8) -> np.ndarray:
        texts = [self.prompt(template, p, h) for p, h in pairs]
        idx = np.argsort([len(t) for t in texts])
        res = np.zeros((len(pairs), 3), np.float32)
        for lo in range(0, len(idx), batch):
            ii = idx[lo:lo + batch]
            enc = self.tok([texts[i] for i in ii], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with self.torch.no_grad():
                lg = self.m(**enc, logits_to_keep=1).logits[:, -1, :].float()
            pr = self.torch.softmax(lg, -1)
            s = self.torch.stack([pr[:, ws].sum(-1) for ws in self.word_ids], -1)
            res[ii] = (s / s.sum(-1, keepdim=True)).cpu().numpy()
        return res


# ---------------------------------------------------------------- metrics
def nli_metrics(gold: Sequence[str], pred: Sequence[str], n_boot: int = 2000, seed: int = 20261015) -> Dict[str, object]:
    g = np.array([CLASSES.index(x) for x in gold])
    p = np.array([CLASSES.index(x) for x in pred])

    def stats(gi, pi):
        cm = np.zeros((3, 3), int)
        np.add.at(cm, (gi, pi), 1)
        prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
        rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
        return cm, float((gi == pi).mean()), prec, rec, f1

    cm, acc, prec, rec, f1 = stats(g, p)
    rng = np.random.default_rng(seed)
    bs = {"accuracy": [], "macro_f1": [], "entail_precision": [], "contra_recall": []}
    for _ in range(n_boot):
        i = rng.integers(0, len(g), len(g))
        _, a, pr, rc, f = stats(g[i], p[i])
        bs["accuracy"].append(a)
        bs["macro_f1"].append(f.mean())
        bs["entail_precision"].append(pr[0])
        bs["contra_recall"].append(rc[2])
    ci = {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in bs.items()}
    return {"n": int(len(g)), "accuracy": round(acc, 4), "macro_f1": round(float(f1.mean()), 4),
            "per_class": {c: {"precision": round(float(prec[j]), 4), "recall": round(float(rec[j]), 4),
                              "f1": round(float(f1[j]), 4)} for j, c in enumerate(CLASSES)},
            "confusion_rows_gold_cols_pred": cm.tolist(), "ci95_pairs_bootstrap": ci,
            "acceptance_dev_estimate": {"J1_acc>=0.70_and_LB>=0.62": bool(acc >= 0.70 and ci["accuracy"][0] >= 0.62),
                                        "J2_entailP>=0.80": bool(prec[0] >= 0.80), "J3_contraR>=0.60": bool(rec[2] >= 0.60)}}


def read_radnli(path: Path) -> Tuple[List[Tuple[str, str]], List[str], List[str]]:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return [(r["sentence1"], r["sentence2"]) for r in rows], [r["gold_label"] for r in rows], [str(r["pair_id"]) for r in rows]


def cmd_radnli_dev(a) -> int:
    if "test" in str(a.radnli):
        raise SystemExit("RadNLI test is the judge's single validation (D9); not available to selection")
    cap_vram()
    pairs, gold, pid = read_radnli(a.radnli)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    if a.family == "xenc":
        for name, path in XENC.items():
            t0 = time.time()
            pr = XEnc(path).probs(pairs)
            pred = [CLASSES[i] for i in pr.argmax(1)]
            np.savez(OUT / f"dev_{name}.npz", pair_id=np.array(pid), probs=pr)
            res[name] = {**nli_metrics(gold, pred), "seconds": round(time.time() - t0, 1)}
    else:
        J = GemmaJudge()
        for pname, tmpl in PROMPTS.items():
            t0 = time.time()
            pr = J.probs(pairs, tmpl)
            pred = [CLASSES[i] for i in pr.argmax(1)]
            np.savez(OUT / f"dev_gemma_{pname}.npz", pair_id=np.array(pid), probs=pr)
            res[f"gemma-4-E4B-it|{pname}"] = {**nli_metrics(gold, pred), "seconds": round(time.time() - t0, 1)}
    import torch

    rec = {"split": "RadNLI dev", "family": a.family, "candidates": res,
           "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
    (OUT / f"dev_{a.family}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: {"acc": v["accuracy"], "macro_f1": v["macro_f1"]} for k, v in res.items()}))
    return 0


def cmd_radnli_test(a) -> int:
    rec = json.loads(Path(a.access_file).read_text())
    if rec.get("step") != "RADNLI" or not rec.get("access_id"):
        raise SystemExit("no RADNLI access record; run scripts/exp5_test.py access --step RADNLI first")
    preflight = rec.get("mode") == "preflight"
    slot, name = SELECTED[a.family]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"radnli_{slot}.json").exists():
        raise SystemExit(f"radnli_{slot}.json exists: the RadNLI test run is single-use")
    path = RADNLI_DEV if preflight else RADNLI_TEST
    cap_vram()
    pairs, gold, pid = read_radnli(path)
    if preflight:
        pairs, gold, pid = pairs[:16], gold[:16], pid[:16]
    t0 = time.time()
    if a.family == "xenc":
        pr = XEnc(XENC["deberta-v3-base"]).probs(pairs)
    else:
        pr = GemmaJudge().probs(pairs, PROMPTS["P2"])
    pred = [CLASSES[i] for i in pr.argmax(1)]
    np.savez(out / f"radnli_{slot}.npz", pair_id=np.array(pid), probs=pr)
    m = nli_metrics(gold, pred)
    m["acceptance"] = m.pop("acceptance_dev_estimate")
    import torch

    res = {"slot": slot, "judge": name, "file": "preflight: RadNLI dev first 16 pairs" if preflight else "RadNLI test",
           "access_id": rec["access_id"], **m, "seconds": round(time.time() - t0, 1),
           "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
    (out / f"radnli_{slot}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"slot": slot, "n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}))
    return 0


def cmd_pairs(a) -> int:
    cap_vram()
    rows = [json.loads(l) for l in Path(a.pairs).read_text().splitlines() if l.strip()]
    pairs = [(r["premise"], r["hypothesis"]) for r in rows]
    t0 = time.time()
    if a.family == "xenc":
        pr = XEnc(XENC[a.model]).probs(pairs)
    else:
        pr = GemmaJudge().probs(pairs, PROMPTS[a.prompt])
    np.savez(a.out, probs=pr)
    print(json.dumps({"pairs": len(pairs), "seconds": round(time.time() - t0, 1)}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("radnli-dev")
    d.add_argument("--family", choices=("xenc", "gemma"), required=True)
    d.add_argument("--radnli", type=Path, default=RADNLI_DEV)
    t = sp.add_parser("radnli-test")
    t.add_argument("--family", choices=("xenc", "gemma"), required=True)
    t.add_argument("--access-file", type=Path, required=True)
    t.add_argument("--out-dir", type=Path, required=True)
    p = sp.add_parser("pairs")
    p.add_argument("--family", choices=("xenc", "gemma"), required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--prompt", default=None)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return {"radnli-dev": cmd_radnli_dev, "radnli-test": cmd_radnli_test, "pairs": cmd_pairs}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
