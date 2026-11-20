#!/usr/bin/env python3
"""Experiment 5 arm A-FT (D5, conditional): continue G-ENC ckpt100 with exemplar-evidence prompts.

Runs the Exp 2b trainer ``scripts/exp2b_train_generator.py`` (loaded read-only; its file is not edited)
with four patches installed here:

* the G-ENC variant trains on ``rag_injected`` (Exp 2 template, byte-exact) instead of ``label_injected``;
  ``{evidence}`` = the ``[E1] ...`` block of the study's top-k RAD-DINO exemplars from corpus E with the
  study's **own patient excluded** (L2, ``exp5_corpus.exclude_same_patient``), k = the A-EX k selected on
  val-dev; injected labels stay the cross-fitted C2-lab training labels (A14 guard unchanged);
* every trainable group (LoRA, ``mlp2x_gelu`` projector, head) starts from G-ENC ckpt100 (sha256 checked
  against its run record) instead of the stage-1 projector;
* fixed continuation recipe (A-E5, written before the run): AdamW lr 1e-4, wd 0.01, 3% warm-up, cosine,
  effective batch 16, the first 25% of the seeded epoch order of the 40% generator set (8,777 studies),
  one checkpoint at the end; everything else is the G-ENC main recipe;
* run directory ``experiments/experiment5/runs/aft/`` (git-ignored).

Env xrb-llm, through scripts/gpu_lock.sh. No text is printed.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

GENC_RUN = REPO / "experiments" / "experiment2b" / "runs" / "step2" / "G-ENC_seed20261015"
AFT_RUNS = REPO / "experiments" / "experiment5" / "runs" / "aft"
EPOCH_FRACTION = 0.25
LR = 1e-4


def load_trainer():
    key = "_exp5_exp2b_train_generator"
    spec = importlib.util.spec_from_file_location(key, REPO / "scripts" / "exp2b_train_generator.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def lpo_evidence(train_ids, k: int):
    """study_id -> evidence block: top-k E exemplars by RAD-DINO cosine, own patient excluded (L2)."""
    import exp5_run as X
    from xraybench import exp5_corpus as KC
    from xraybench import exp5_retrieve as R
    from xraybench import feature_cache_2b as fc

    E = X.load_E()
    Ev = np.load(X.IDX / "E_raddino_pooled.npy")
    row = {s: i for i, s in enumerate(E["study_id"])}
    qi = np.array([row[s] for s in train_ids])            # generator studies are locked-train studies, i.e. in E
    idx, _ = R.cosine_topk(Ev[qi], Ev, k + 64)
    subj = E["subject_id"].to_numpy()
    ok = KC.exclude_same_patient(idx, subj, subj[qi])
    out, n_excl = {}, int((~ok).sum())
    texts = E["text"].to_numpy()
    for j, s in enumerate(train_ids):
        keep = idx[j][ok[j]][:k]
        if len(keep) < k:
            raise SystemExit("not enough other-patient exemplars in the candidate list")
        out[s] = R.evidence_block(list(texts[keep]))
    return out, {"k": k, "candidates_excluded_same_patient": n_excl, "n_queries": len(train_ids)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--run-id", default="A-FT_seed20261015")
    a, rest = ap.parse_known_args(argv)
    T = load_trainer()
    from xraybench import generator as gm
    from xraybench import generator_2b as g2
    from xraybench import generator_prompts as gp
    from xraybench import run_records as rr

    base = g2.VARIANTS_2B["G-ENC"]
    aft = dataclasses.replace(base, train_template="rag_injected", infer_template="rag_injected", rag=True)
    T.g2.get_variant_2b = lambda name, enc_source="raddino": aft
    gen_ids = T.gd.read_generator_csv(T.GENERATOR_CSV)["study_id"].astype(str).tolist()
    evidence, ev_info = lpo_evidence(gen_ids, a.k)

    class EvidencePromptBuilder(gp.PromptBuilder):
        def __init__(self, variant, stage, *, labels=None, prompts_dir=gp.PROMPTS_DIR, evidence_fn=None):
            super().__init__(variant, stage, labels=labels, prompts_dir=prompts_dir, evidence_fn=lambda _l: "")

        def build(self, study_id):
            labs = self.labels.labels_for(study_id) if self.injects else None
            return gp.render(self.template_text, self.template_name, labels=labs, evidence=evidence[str(study_id)])

    T.gp.PromptBuilder = EvidencePromptBuilder
    rec = json.loads((GENC_RUN / "run_record.json").read_text())
    ck = {c["tag"]: c for c in rec["checkpoints"]}["ckpt100"]
    ck_path = REPO / ck["path"] if not Path(ck["path"]).is_absolute() else Path(ck["path"])
    if rr.sha256_file(ck_path) != ck["sha256"]:
        raise SystemExit("G-ENC ckpt100 differs from its run record")
    orig_build = T.build_model

    def build_model(args, variant):
        model, tok, info = orig_build(args, variant)
        model.load_trainable_state_dict(gm.load_checkpoint(ck_path)["trainable_state"])
        model.to_device_(args.device)
        info["init_from"] = {"run": rr.repo_rel(GENC_RUN), "checkpoint": "ckpt100", "sha256": ck["sha256"],
                             "groups": "all trainable (lora, proj_enc, head)"}
        info["exp5_aft"] = {"evidence": ev_info, "template": "rag_injected", "epoch_fraction": EPOCH_FRACTION, "lr": LR}
        return model, tok, info

    T.build_model = build_model
    T.load_align_projector = lambda *x, **y: ({}, {"run_id": None, "sha256": ck["sha256"], "enc_source": "raddino",
                                                     "note": "A-FT starts from G-ENC ckpt100 (all groups)"})

    def validate_args(args, variant):
        T.recipe_defaults(args, variant)
        if args.effective_batch != 16 or args.effective_batch % args.micro_batch:
            raise SystemExit("effective batch 16, divisible by the micro-batch")

    T.validate_args = validate_args
    AFT_RUNS.mkdir(parents=True, exist_ok=True)
    targv = ["--variant", "G-ENC", "--seed", "20261015", "--micro-batch", str(a.micro_batch),
             "--labels-dir", str(REPO / "experiments/experiment2b/runs/c2lab_labels_seed20261015"),
             "--init-from-align", str(GENC_RUN), "--lr", str(LR), "--epoch-fraction", str(EPOCH_FRACTION),
             "--checkpoint-fracs", "1.0", "--runs-dir", str(AFT_RUNS), "--run-id", a.run_id,
             "--purpose", "Exp 5 A-FT: G-ENC ckpt100 continued with leave-patient-out exemplar evidence (rag_injected)",
             "--vram-cap-mib", "12288", *rest]
    return T.main(targv)


if __name__ == "__main__":
    raise SystemExit(main())
