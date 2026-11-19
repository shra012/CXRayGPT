#!/usr/bin/env python3
"""Experiment 5: G-ENC generation with an evidence block (arms of DESIGN.md section 3, distractors 6.4).

Wraps the Experiment 3 arm-E condition engine ``scripts/exp3_arm_e_generate.py`` (loaded read-only; its
file is not edited: G-ENC ckpt100 checked against its run record, 4-bit Vicuna + LoRA + mlp2x_gelu, P7
bf16 cast, greedy, 160 new tokens, stop at ``###`` / EOS, P8 continuous decoder, prompt-length
bucketing). Two additions, installed by ``install()``:

* templates ``rag_injected`` (Exp 2, byte-exact) and ``rag_cite`` (``experiments/experiment5/prompts``)
  are allowed; their ``{evidence}`` comes from the condition manifest's ``evidence`` column (the
  ``[E1] ...`` block, built by ``scripts/exp5_run.py``). Rows of the original templates render exactly as
  before (``tests/test_exp5.py`` checks prompt equality with the unpatched engine);
* the test guard is relabelled ``experiment5`` with model ids prefixed ``exp5:`` (as Exp 7 does), and the
  run record's ``experiment`` field is rewritten to ``experiment5``.

Usage = the engine's arguments, e.g. (via scripts/gpu_lock.sh, env xrb-llm)::

  python scripts/exp5_generate.py --run-dir experiments/experiment2b/runs/step2/G-ENC_seed20261015 \\
      --checkpoint ckpt100 --split val --conditions <manifest.csv> --out-dir <dir> --name <name> \\
      --batch-size 24 --vram-cap-mib 12288

Nothing prints report text or row-level data.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

EXPERIMENT = "experiment5"
PREFIX = "exp5:"
EXP5_PROMPTS = REPO / "experiments" / "experiment5" / "prompts"
RAG_TEMPLATES = ("rag_injected", "rag_cite")


def load_engine():
    key = "_exp5_exp3_arm_e_generate"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, REPO / "scripts" / "exp3_arm_e_generate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def template_text(name: str):
    """(text, sha256) of a template: Exp 2 files via ``generator_prompts``, ``rag_cite`` from Exp 5."""
    import hashlib

    from xraybench import generator_prompts as gp

    if name in gp.TEMPLATE_FILES:
        return gp.load_template(name)
    raw = (EXP5_PROMPTS / f"{name}.txt").read_bytes()
    return raw.decode("utf-8"), hashlib.sha256(raw).hexdigest()


def render_rows(cond) -> List[object]:
    """Prompt parts of every condition row (evidence from the ``evidence`` column for RAG templates)."""
    from xraybench import generator_prompts as gp

    texts: Dict[str, str] = {}
    out = []
    has_ev = "evidence" in cond.columns
    for i, (t, lab) in enumerate(zip(cond["template"], cond["labels_json"])):
        if t not in texts:
            texts[t] = template_text(t)[0]
        labels = None if lab in ("", "null") else json.loads(lab)
        ev = None
        if t in RAG_TEMPLATES:
            if not has_ev:
                raise SystemExit("RAG rows need an 'evidence' column")
            ev = cond["evidence"].iat[i]
        out.append(gp.render(texts[t], t, labels=labels, evidence=ev))
    return out


def install():
    mod = load_engine()
    if getattr(mod, "_exp5_installed", False):
        return mod
    base_rows = mod.ConditionRows

    class EvidenceConditionRows(base_rows):
        def __init__(self, cond, orig_cache, pert_caches):
            self.prompts = render_rows(cond)
            self.sources = cond["image_source"].tolist()
            self.orig, self.pert = orig_cache, pert_caches

    mod.ConditionRows = EvidenceConditionRows
    mod.ALLOWED_TEMPLATES = tuple(mod.ALLOWED_TEMPLATES) + RAG_TEMPLATES
    mod.MODULE_FILES = list(mod.MODULE_FILES) + [Path(__file__)]
    from xraybench import evaluate as ev

    orig_guard = ev.guard_split_access

    def guard_split_access(split, test_run=False, reason=None, **kw):
        kw["experiment"] = EXPERIMENT
        kw["model_id"] = PREFIX + str(kw.get("model_id", "")).replace("armE:", "")
        return orig_guard(split, test_run, reason, **kw)

    ev.guard_split_access = guard_split_access
    mod._exp5_installed = True
    return mod


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    mod = install()
    rc = mod.main(argv)
    out_dir = Path(argv[argv.index("--out-dir") + 1])
    name = argv[argv.index("--name") + 1] if "--name" in argv else None
    if name:
        p = out_dir / f"{name}.json"
        if p.exists():
            rec = json.loads(p.read_text())
            rec.update({"experiment": EXPERIMENT, "arm": None, "amendment": None, "engine": "exp3_arm_e_generate (read-only)",
                        "templates": {t: template_text(t)[1] for t in RAG_TEMPLATES}})
            p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
