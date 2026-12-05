#!/usr/bin/env python3
"""Experiment 2b step 2 (G-ENC / G-FUSE screen + classifier arm): sequential job queue and summary.

Pre-registration: ``experiments/experiment2b/STEP2_DESIGN.md`` (frozen). VAL ONLY: no job reads the
test split, no step-2 CLI has a ``test`` choice and nothing calls the ``xraybench`` guard with
``--test-run``.

Stages (every job is skip-if-done, so a restart resumes after the last finished job):

1. ``c2comp``     C2-comp ConvNeXt-T, fixed 4 epochs on locked train minus the generator patients (GPU, base)
2. ``caches``     RAD-DINO (generator-train + full val) and C2-comp (same) token caches (GPU, xrb-llm; resumable)
3. ``probe``      P-gate linear probes EVA / RAD-DINO (CPU) + the gate rule (C2-comp sanity check: its run record)
4. ``smoke``      per active arm: 50-step smoke training (micro-batch 8, else 4) + 100-study generation
                  (batch 40, else 32, else 24) -> fixed memory settings of that arm (GPU)
5. ``train``      per active arm: stage-1 projector alignment, then the main run (GPU, xrb-llm; resumable)
6. ``generate``   per arm: val selection subset at ckpt50 / ckpt100, CheXbert, val-subset F1 (A13 inputs)
7. ``select``     A13 checkpoint choice per arm
8. ``extend``     per arm at its A13 checkpoint: remaining 1,230 official-validate studies + swapped-image
                  control on the subset; G* (G1-C2lab ckpt100) on the remaining 1,230; CheXbert
9. ``score``      RadGraph F1 of every step-2 generation (GPU, xrb-radgraph)
10. ``lstar``     L* = G3-C2lab: train (Exp 2 trainer, G3 recipe, C2-lab labels), subset generation at both
                  checkpoints, A13, remaining 1,230 at the chosen checkpoint, CheXbert + RadGraph
11. ``classifier`` K-RAD x 3 seeds (GPU), pool, K-ENS2, K-ENS3, classifier selection (CPU)
12. ``summary``   ``experiments/experiment2b/step2_results.json``: S1-S5 per arm at the frozen CI level,
                  descriptive outputs, classifier decision, compute (aggregates only)

Runner: ``exp2b_step1.Step1Runner`` (Exp 2 runner + step-1 rules: < 2,560 MiB GPU use before a GPU
job, nvidia-smi logged every 10 s to ``logs/gpu_monitor_step2_<job>.log``, stop above 14,848 MiB,
on a non-zero exit or on a signal). An unfinished run directory is moved aside before its job reruns,
**except** a generator run that holds ``resume_state.pt``: that job continues from the saved step.
Status: ``experiments/experiment2b/logs/step2_queue.status``.

Usage (base env)::

  python scripts/exp2b_step2.py plan
  python scripts/exp2b_step2.py run --dry-run
  setsid nohup python scripts/exp2b_step2.py run > experiments/experiment2b/logs/step2_queue.out 2>&1 < /dev/null &
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import exp2_pipeline as P2  # noqa: E402
import exp2b_step1 as S1  # noqa: E402
from exp2_pipeline import Job, rel, utc  # noqa: E402

E2B = REPO / "experiments" / "experiment2b"
RUNS = E2B / "runs"
S2 = RUNS / "step2"
LOGS = E2B / "logs"
STATUS = LOGS / f"step2_queue{S1.SFX}.status"
DESIGN = E2B / "STEP2_DESIGN.md"
RESULTS_JSON = E2B / "step2_results.json"
SUB2B = E2B / "subsets"
SUB2B_SUMS = SUB2B / "checksums.sha256"
OFFICIAL = SUB2B / "val_official_validate.csv"
REMAINING = SUB2B / "val_official_validate_remaining.csv"
VAL_SUBSET = P2.VAL_SUBSET
E2_SUMS = P2.SUBSETS / "checksums.sha256"
GEN_CSV = P2.SUBSETS / "generator_train_40pct.csv"
REF_PRIMARY, REF_SENS = P2.REF_PRIMARY, P2.REF_SENS

SEED = S1.SEED                                 # XRB_SEED (confirmation seeds); default 20261015
ARMS = ("G-ENC", "G-FUSE")
ONLY_ARMS = tuple(a for a in os.environ.get("XRB_ARMS", "").split(",") if a)   # confirmation: G-ENC only
LABELS = S1.LABELS_DIR                        # C2-lab (step 1 GO)
GSTAR = {"model": "G1-C2lab", "run": S1.GEN_RUN, "selection": S1.SEL_JSON}
LSTAR = "G3-C2lab"
C2COMP_RUN = S2 / f"c2comp_seed{SEED}"
PROBE_DIR = S2 / "probes"
GATE_JSON = PROBE_DIR / "gate.json"
SMOKE_DIR = S2 / "smoke"
GEN_DIR = S2 / "generations"
SCORING = S2 / "scoring"
LAB_DIR = SCORING / "chexbert"
RG_DIR = SCORING / "radgraph"
EVAL_DIR = SCORING / "eval"
SEL_DIR = SCORING / "selection"
MERGED_DIR = SCORING / "merged"
HARNESS_JSONL = SCORING / "harness_runs.jsonl"
RG_CACHE = S1.RG_CACHE                         # step-1 private copy of the Exp 2 RadGraph annotation cache
CLS_DIR = RUNS / "classifier"
CLS_SEEDS = (20261015, 20261016, 20261017)

TRAIN_SCRIPT = "scripts/exp2b_train_generator.py"
GEN_SCRIPT = "scripts/exp2b_generate_reports.py"
CACHE_SCRIPT = "scripts/exp2b_cache_features.py"
PROBE_SCRIPT = "scripts/exp2b_linear_probe.py"
PREP_SCRIPT = "scripts/exp2b_step2_prep.py"
CLS_SCRIPT = "scripts/exp2b_classifier_arm.py"
SELF = "scripts/exp2b_step2.py"

# frozen settings (STEP2_DESIGN.md sections 5, 7, 9)
GEN_VRAM_CAP_MIB = 12288
TRAIN_VRAM_CAP_MIB = 13312
SMOKE_STEPS = 50
SMOKE_GEN_STUDIES = 100
MICRO_BATCHES = (8, 4)
MB_RESERVED_MAX_MIB = 11500       # smoke peak torch-reserved above this -> next smaller micro-batch
GEN_BATCHES = (40, 32, 24)
RESUME_EVERY = 100
SWAP_SEED = SEED
GO_DELTA = 0.02
FORWARD_TIE = 0.01
OPTIMISM_MARGIN = 0.03
C2COMP_SANITY_MIN = 0.80
BUDGET_CEILING_GPU_H = 45.0       # STEP2_DESIGN.md 8: no new GPU job once the recorded total passes it (stop and ask)
CKPTS = P2.CKPTS

# planning estimates (GPU-h; STEP2_DESIGN.md section 8); printed by `plan`
ETA_GPU_H = {"c2comp": 0.3, "caches": 0.6, "probe": 0.0, "smoke": 0.5, "train": 19.0, "generate": 2.9, "select": 0.0,
             "extend": 2.0, "score": 0.3, "lstar": 6.0, "classifier": 0.3, "summary": 0.0}
ETA_CPU_H = {"probe": 0.2, "classifier": 0.2, "summary": 0.2}


# ------------------------------------------------------------------ small helpers
def load(path: Path) -> Optional[dict]:
    return P2.load_json(path)


def run_dir(arm: str, stage: str = "main") -> Path:
    return S2 / (f"{arm}-align_seed{SEED}" if stage == "align" else f"{arm}_seed{SEED}")


def lstar_dir() -> Path:
    return S2 / f"{LSTAR}_seed{SEED}"


def gname(model: str, pop: str, ck: str, swap: bool = False) -> str:
    return f"{model}_seed{SEED}_{pop}_{ck}" + ("_swap" if swap else "")


def c2comp_sha() -> Optional[str]:
    rec = load(C2COMP_RUN / "run_record.json") or {}
    return (rec.get("checkpoint") or {}).get("sha256") if rec.get("finished_utc") else None


def cache_meta(source: str, split: str, ckpt_sha: Optional[str] = None) -> Optional[Path]:
    from xraybench import LOCKED_MANIFEST_SHA256
    from xraybench import feature_cache_2b as fc

    if source == "c2comp" and not ckpt_sha:
        return None
    tag = fc.cache_tag(LOCKED_MANIFEST_SHA256, fc.transform_tag_for(source, ckpt_sha), "fp16")
    sub = GEN_CSV.stem if split == "train" else None
    return fc.split_dir(fc.DEFAULT_CACHE_ROOT, tag, split, sub) / "meta.json"


def c2comp_sanity() -> Optional[dict]:
    rec = load(C2COMP_RUN / "run_record.json") or {}
    return rec.get("sanity_check") if rec.get("finished_utc") else None


def gate_result() -> Optional[dict]:
    return load(GATE_JSON)


def active_arms() -> Tuple[List[str], Dict[str, str]]:
    """Arms that proceed after the P-gate and the C2-comp sanity check (design 3). Before those
    outputs exist (dry run) both arms are listed."""
    arms, why = [], {}
    g = gate_result()
    if g is not None and not g.get("g_enc_go"):
        why["G-ENC"] = f"P-gate: probe(RAD-DINO) - probe(EVA) = {g.get('delta_vs_eva'):+.4f} < {GO_DELTA}"
    else:
        arms.append("G-ENC")
    san = c2comp_sanity()
    if san is not None and not san.get("passed"):
        why["G-FUSE"] = f"C2-comp sanity check failed (full-val macro-AUROC-9 {san.get('value'):.4f} < {C2COMP_SANITY_MIN}); user decision"
    else:
        arms.append("G-FUSE")
    if ONLY_ARMS:
        arms = [a for a in arms if a in ONLY_ARMS]
    return arms, why


def arm_settings(arm: str) -> Optional[dict]:
    rec = load(SMOKE_DIR / f"{arm}_settings.json")
    return rec if rec and rec.get("finished_utc") else None


def chosen_ckpt(model: str) -> Optional[str]:
    if model == GSTAR["model"]:
        sel = load(GSTAR["selection"])
    else:
        sel = load(SEL_DIR / f"selection_{model}{S1.SFX}.json")
    return sel.get("chosen") if sel else None


def _gpu_record_job(jid, env, argv, record: Path, desc: str, clean_dir: Optional[Path] = None,
                    resumable: bool = False, **kw) -> Job:
    j = Job(jid, "gpu", env, argv, [record], desc, require_finished=True, **kw)
    j.clean_dir = clean_dir
    j.resumable = resumable
    return j


def _labels_job(name: str, gen_dir: Path = GEN_DIR) -> Job:
    return Job(f"chexbert_{name}", "gpu", "xraygpt",
               [P2.EVAL, "chexbert-label", "--predictions", rel(gen_dir / f"{name}.csv"), "--out", rel(LAB_DIR / f"{name}.csv"),
                "--cache", rel(LAB_DIR / "chexbert_cache.npz"), "--device", "cuda"], [LAB_DIR / f"{name}.csv"],
               f"CheXbert labels of {name}")


def _radgraph_job(name: str, gen_dir: Path = GEN_DIR) -> Job:
    return Job(f"radgraph_{name}", "gpu", "xrb-radgraph",
               [P2.EVAL, "radgraph-score", "--predictions", rel(gen_dir / f"{name}.csv"), "--split", "val",
                "--reference-column", "report_target", "--out", rel(RG_DIR / f"{name}.csv"), "--cache", rel(RG_CACHE),
                "--device", "cuda"], [RG_DIR / f"{name}.csv"], f"RadGraph F1 (partial primary) of {name} vs report_target")


def _eval_sel_job(name: str) -> Job:
    out = EVAL_DIR / f"{name}.json"
    return Job(f"eval_{name}", "cpu", "base",
               [P2.EVAL, "evaluate", "--split", "val", "--gen-labels", rel(LAB_DIR / f"{name}.csv"), "--ref-labels",
                rel(REF_PRIMARY), "--study-list", rel(VAL_SUBSET), "--experiment", "experiment2b", "--runs-jsonl",
                rel(HARNESS_JSONL), "--out", rel(out)], [out], f"val-subset CheXbert micro-F1-14 of {name} (A13 input)")


def _gen2b_job(arm: str, ck: str, pop: str, batch: Optional[int], swap: bool = False) -> Job:
    name = gname(arm, pop, ck, swap)
    argv = [GEN_SCRIPT, "--run-dir", rel(run_dir(arm)), "--checkpoint", ck, "--labels-dir", rel(LABELS),
            "--vram-cap-mib", str(GEN_VRAM_CAP_MIB), "--batch-size", str(batch or "<smoke>"), "--out-dir", rel(GEN_DIR),
            "--name", name]
    if pop == "offrem":
        argv += ["--study-list", rel(REMAINING), "--checksums", rel(SUB2B_SUMS)]
    else:
        argv += ["--study-list", rel(VAL_SUBSET)]
    if swap:
        argv += ["--swap-images-seed", str(SWAP_SEED)]
    what = {"valsel": "2,500-study val selection subset", "offrem": "remaining 1,230 official-validate studies"}[pop]
    return Job(f"gen_{name}", "gpu", "xrb-llm", argv, [GEN_DIR / f"{name}.json", GEN_DIR / f"{name}.csv"],
               f"{arm} {ck}: {what}" + (" with swapped image features (seeded derangement; descriptive)" if swap else ""),
               None if batch else "needs the arm's smoke settings", require_finished=True)


def _gen_e2_job(model: str, rdir: Path, ck: str, pop: str) -> Job:
    """G1-C2lab / G3-C2lab generations with the Exp 2 generator script (P7/P8, C2-lab labels)."""
    name = gname(model, pop, ck)
    argv = ["scripts/generate_reports.py", "--source", "trained", "--run-dir", rel(rdir), "--checkpoint", ck,
            "--labels-dir", rel(LABELS), "--vram-cap-mib", str(GEN_VRAM_CAP_MIB), "--out-dir", rel(GEN_DIR), "--name", name]
    argv += (["--study-list", rel(REMAINING), "--checksums", rel(SUB2B_SUMS)] if pop == "offrem"
             else ["--study-list", rel(VAL_SUBSET)])
    what = {"valsel": "2,500-study val selection subset", "offrem": "remaining 1,230 official-validate studies"}[pop]
    return Job(f"gen_{name}", "gpu", "xrb-llm", argv, [GEN_DIR / f"{name}.json", GEN_DIR / f"{name}.csv"],
               f"{model} {ck}: {what} (P7/P8, batch 40)", require_finished=True)


# ------------------------------------------------------------------ stages
def stage_c2comp(_ctx) -> List[Job]:
    return [_gpu_record_job("train_c2comp", "base",
                            [PREP_SCRIPT, "train-c2comp", "--seed", str(SEED), "--run-id", C2COMP_RUN.name,
                             "--runs-dir", rel(S2)], C2COMP_RUN / "run_record.json",
                            "C2-comp: ConvNeXt-T (P2), fixed 4 epochs, locked train minus the 11,235 generator patients "
                            "(52,659 studies); full-val sanity check", clean_dir=C2COMP_RUN)]


def _cache_job(source: str, split: str) -> Job:
    sha = c2comp_sha() if source == "c2comp" else None
    meta = cache_meta(source, split, sha)
    argv = [CACHE_SCRIPT, "--encoder", source, "--split", split]
    if split == "train":
        argv += ["--study-list", rel(GEN_CSV)]
    if source == "c2comp":
        argv += ["--c2comp-run", rel(C2COMP_RUN)]
    n = "35,106 generator-train" if split == "train" else "11,218 full-val"
    j = Job(f"cache_{source}_{split}", "gpu", "xrb-llm", argv, [meta] if meta else [],
            f"{source} token cache, {n} studies (fp16; resumable)", None if meta else "needs the finished C2-comp run",
            require_finished=True, done_key="complete")
    return j


def stage_caches(_ctx) -> List[Job]:
    return [_cache_job("raddino", "train"), _cache_job("raddino", "val"), _cache_job("c2comp", "train"),
            _cache_job("c2comp", "val")]


def stage_probe(_ctx) -> List[Job]:
    jobs = []
    for enc in ("eva", "raddino"):
        out = PROBE_DIR / f"probe_{enc}_seed{SEED}.json"
        jobs.append(Job(f"probe_{enc}", "cpu", "xrb-llm",
                        [PROBE_SCRIPT, "probe", "--encoder", enc, "--seed", str(SEED), "--out", rel(out)], [out],
                        f"P-gate linear probe on {enc} features (10 epochs, last kept; official-validate endpoint)"))
    jobs.append(Job("gate", "cpu", "xrb-llm",
                    [PROBE_SCRIPT, "gate", "--probe", f"eva={rel(PROBE_DIR / f'probe_eva_seed{SEED}.json')}",
                     "--probe", f"raddino={rel(PROBE_DIR / f'probe_raddino_seed{SEED}.json')}", "--out", rel(GATE_JSON)],
                    [GATE_JSON], "design 3: G-ENC runs only if probe(RAD-DINO) - probe(EVA) >= +0.02 (E* = RAD-DINO, fixed)"))
    return jobs


def stage_smoke(_ctx) -> List[Job]:
    arms, _ = active_arms()
    jobs = []
    for arm in arms:
        out = SMOKE_DIR / f"{arm}_settings.json"
        blocked = None if (arm != "G-FUSE" or c2comp_sha()) else "needs the C2-comp run and cache"
        jobs.append(Job(f"smoke_{arm}", "gpu", "self", [SELF, "smoke", "--arm", arm], [out],
                        f"{arm}: {SMOKE_STEPS}-step smoke training (micro-batch {MICRO_BATCHES}) + {SMOKE_GEN_STUDIES}-study "
                        f"generation (batch {GEN_BATCHES}) -> frozen memory settings", blocked, require_finished=True))
    return jobs


def _train_argv(arm: str, stage: str, mb: Optional[int]) -> List[str]:
    v = f"{arm}-align" if stage == "align" else arm
    d = run_dir(arm, stage)
    argv = [TRAIN_SCRIPT, "--variant", v, "--seed", str(SEED), "--micro-batch", str(mb or "<smoke>"),
            "--effective-batch", "16", "--precision", "bf16", "--runs-dir", rel(S2), "--run-id", d.name,
            "--vram-cap-mib", str(TRAIN_VRAM_CAP_MIB), "--resume", "--resume-every", str(RESUME_EVERY),
            "--purpose", f"Exp 2b step 2 screen: {v} (STEP2_DESIGN.md)"]
    if stage == "main":
        argv += ["--labels-dir", rel(LABELS), "--init-from-align", rel(run_dir(arm, "align"))]
    if arm == "G-FUSE":
        argv += ["--c2comp-run", rel(C2COMP_RUN)]
    return argv


def stage_train(_ctx) -> List[Job]:
    arms, _ = active_arms()
    jobs = []
    for arm in arms:
        st = arm_settings(arm)
        mb = st["micro_batch"] if st else None
        for stage in ("align", "main"):
            d = run_dir(arm, stage)
            j = _gpu_record_job(f"train_{arm}{'-align' if stage == 'align' else ''}", "xrb-llm", _train_argv(arm, stage, mb),
                                d / "run_record.json",
                                (f"{arm} stage 1: new projector only, 0.25 epoch, label-free, LM loss, lr 1e-3" if stage == "align"
                                 else f"{arm} main: G1 recipe, C2-lab injected labels, 1 epoch, ckpt50/ckpt100"),
                                clean_dir=d, resumable=True, blocked=None if mb else "needs the arm's smoke settings")
            if stage == "main":
                j.outputs.append(d / "ckpt100.pt")
            jobs.append(j)
    return jobs


def stage_generate(_ctx) -> List[Job]:
    arms, _ = active_arms()
    jobs = []
    for arm in arms:
        st = arm_settings(arm)
        for ck in CKPTS:
            name = gname(arm, "valsel", ck)
            jobs += [_gen2b_job(arm, ck, "valsel", st["gen_batch"] if st else None), _labels_job(name), _eval_sel_job(name)]
    return jobs


def stage_select(_ctx) -> List[Job]:
    arms, _ = active_arms()
    return [Job(f"select_{arm}", "cpu", "base", [SELF, "select", "--model", arm], [SEL_DIR / f"selection_{arm}{S1.SFX}.json"],
                f"A13 for {arm}: higher val-subset CheXbert micro-F1-14, ties -> ckpt100", require_finished=True)
            for arm in arms]


def stage_extend(_ctx) -> List[Job]:
    arms, _ = active_arms()
    jobs = []
    for arm in arms:
        st = arm_settings(arm)
        ck = chosen_ckpt(arm)
        if not ck:
            jobs.append(Job(f"extend_{arm}", "gpu", "xrb-llm", [], [], f"{arm}: remaining official-validate + swap",
                            blocked=f"needs selection_{arm}.json"))
            continue
        for pop, swap in (("offrem", False), ("valsel", True)):
            jobs += [_gen2b_job(arm, ck, pop, st["gen_batch"] if st else None, swap), _labels_job(gname(arm, pop, ck, swap))]
    gck = chosen_ckpt(GSTAR["model"]) or "ckpt100"
    jobs += [_gen_e2_job(GSTAR["model"], GSTAR["run"], gck, "offrem"), _labels_job(gname(GSTAR["model"], "offrem", gck))]
    return jobs


def _arm_generation_names() -> List[str]:
    arms, _ = active_arms()
    names = []
    for arm in arms:
        names += [gname(arm, "valsel", ck) for ck in CKPTS]
        ck = chosen_ckpt(arm)
        if ck:
            names += [gname(arm, "offrem", ck), gname(arm, "valsel", ck, swap=True)]
    gck = chosen_ckpt(GSTAR["model"]) or "ckpt100"
    return names + [gname(GSTAR["model"], "offrem", gck)]


def stage_score(_ctx) -> List[Job]:
    return [_radgraph_job(n) for n in _arm_generation_names()]


def stage_lstar(_ctx) -> List[Job]:
    d = lstar_dir()
    argv = ["scripts/train_generator.py", "--variant", "G3", "--seed", str(SEED), "--labels-dir", rel(LABELS),
            "--micro-batch", "8", "--effective-batch", "16", "--precision", "bf16", "--runs-dir", rel(S2),
            "--run-id", d.name, "--purpose", "Exp 2b step 2: L* = G3-C2lab (G3 recipe, C2-lab injected labels, no image)"]
    tj = _gpu_record_job("train_G3-C2lab", "xrb-llm", argv, d / "run_record.json",
                         "L* = G3-C2lab: G3 recipe (labels only, no image tokens), C2-lab labels, seed 20261015 "
                         "(Exp 2 trainer: no mid-run resume; a kill restarts from scratch)", clean_dir=d)
    tj.outputs.append(d / "ckpt100.pt")
    jobs = [tj]
    for ck in CKPTS:
        name = gname(LSTAR, "valsel", ck)
        jobs += [_gen_e2_job(LSTAR, d, ck, "valsel"), _labels_job(name), _eval_sel_job(name)]
    jobs.append(Job(f"select_{LSTAR}", "cpu", "base", [SELF, "select", "--model", LSTAR],
                    [SEL_DIR / f"selection_{LSTAR}{S1.SFX}.json"], "A13 for G3-C2lab", require_finished=True))
    ck = chosen_ckpt(LSTAR)
    if ck:
        name = gname(LSTAR, "offrem", ck)
        jobs += [_gen_e2_job(LSTAR, d, ck, "offrem"), _labels_job(name)]
        jobs += [_radgraph_job(gname(LSTAR, "valsel", c)) for c in CKPTS] + [_radgraph_job(name)]
    else:
        jobs.append(Job(f"extend_{LSTAR}", "gpu", "xrb-llm", [], [], "G3-C2lab remaining official-validate + RadGraph",
                        blocked=f"needs selection_{LSTAR}.json"))
    return jobs


def stage_classifier(_ctx) -> List[Job]:
    jobs = []
    for s in CLS_SEEDS:
        d = CLS_DIR / f"K-RAD_seed{s}"
        jobs.append(Job(f"krad_seed{s}", "gpu", "xrb-llm",
                        [CLS_SCRIPT, "train", "--arm", "K-RAD", "--seed", str(s), "--device", "cuda", "--allow-gpu"],
                        [d / "run_record.json"], f"K-RAD seed {s}: cls-only G-ENC path on RAD-DINO tokens, 40% set, "
                        "10 epochs, last kept", require_finished=True))
    pooled = CLS_DIR / "K-RAD_val_seeds3.csv"
    jobs.append(Job("krad_pool", "cpu", "xrb-llm", [CLS_SCRIPT, "pool", "--arm", "K-RAD"], [pooled],
                    "K-RAD: pool the 3 seeds"))
    for name in ("K-ENS2", "K-ENS3"):
        jobs.append(Job(f"ensemble_{name}", "cpu", "xrb-llm", [CLS_SCRIPT, "ensemble", "--name", name],
                        [CLS_DIR / f"{name}_val_seeds3.csv"], f"{name}: fixed equal-weight seed-matched logit mean"))
    out = CLS_DIR / "classifier_results.json"
    jobs.append(Job("classifier_select", "cpu", "xrb-llm", [CLS_SCRIPT, "select", "--out", rel(out)], [out],
                    "classifier selection: official-validate stratum, 98.33% paired patient bootstrap vs C2 / C1 / G1-cls"))
    return jobs


def stage_summary(_ctx) -> List[Job]:
    return [Job("summary", "cpu", "base", [SELF, "summarize"], [RESULTS_JSON], "step2_results.json (aggregates; "
                "S1-S5 per arm at the frozen CI level; classifier decision)", require_finished=True)]


STAGES = [("c2comp", stage_c2comp), ("caches", stage_caches), ("probe", stage_probe), ("smoke", stage_smoke),
          ("train", stage_train), ("generate", stage_generate), ("select", stage_select), ("extend", stage_extend),
          ("score", stage_score), ("lstar", stage_lstar), ("classifier", stage_classifier), ("summary", stage_summary)]


# ------------------------------------------------------------------ runner
class Step2Runner(S1.Step1Runner):
    """Step-1 runner; a resumable generator run with ``resume_state.pt`` is continued, not moved aside."""

    budget_gpu_h = BUDGET_CEILING_GPU_H

    def run_job(self, job: Job) -> None:
        if job.resource == "gpu":
            used = compute_summary(self.status_path).get("gpu_hours_total", 0.0)
            if used > self.budget_gpu_h:
                self.stop(f"gpu_budget_{used:.1f}h_over_{self.budget_gpu_h:.0f}h")
        d = getattr(job, "clean_dir", None)
        if d is not None and getattr(job, "resumable", False) and Path(d).exists() and not job.done() \
                and (Path(d) / "resume_state.pt").exists():
            self.status(f"RESUME {job.id} from {rel(Path(d) / 'resume_state.pt')}")
            job.clean_dir = None
        return super().run_job(job)


def cmd_run(args) -> int:
    if not args.dry_run:
        check_frozen_design()
    ctx = P2.Ctx(runs={}, reductions=())
    runner = Step2Runner(f"step2{S1.SFX}", ctx, args.dry_run, logs=LOGS, phase4_busy=lambda: False, idle_wait_s=S1.IDLE_WAIT_S,
                         vram_limit=P2.VRAM_LIMIT_MIB, monitor_prefix=f"step2{S1.SFX}")
    stages = [s for s in STAGES if not args.stages or s[0] in args.stages]
    return runner.run(stages)


def check_frozen_design(design: Path = DESIGN) -> str:
    """The queue runs only from a committed, unmodified STEP2_DESIGN.md (pre-registration)."""
    if not design.exists():
        raise SystemExit(f"{rel(design)} is missing: freeze and commit the design before any step-2 GPU job")
    st = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", str(design)], capture_output=True, text=True)
    if st.stdout.strip():
        raise SystemExit(f"{rel(design)} has uncommitted changes")
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", str(design)], capture_output=True)
    if tracked.returncode != 0:
        raise SystemExit(f"{rel(design)} is not committed")
    return P2.sha256_file(design)


def cmd_plan(_args) -> int:
    print(f"{'stage':<12} {'GPU-h':>6} {'CPU-h':>6}")
    for s, _ in STAGES:
        print(f"{s:<12} {ETA_GPU_H.get(s, 0):>6.1f} {ETA_CPU_H.get(s, 0):>6.1f}")
    print(f"{'total':<12} {sum(ETA_GPU_H.values()):>6.1f} {sum(ETA_CPU_H.values()):>6.1f}")
    return 0


# ------------------------------------------------------------------ smoke (memory settings)
_CHILD: Optional[subprocess.Popen] = None


def _on_term(signum, _frame):
    if _CHILD is not None and _CHILD.poll() is None:
        _CHILD.terminate()
        try:
            _CHILD.wait(60)
        except subprocess.TimeoutExpired:
            _CHILD.kill()
    sys.exit(128 + signum)


def _child(argv: List[str], log: Path) -> int:
    global _CHILD
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        fh.write("# " + " ".join(argv) + "\n")
        fh.flush()
        _CHILD = subprocess.Popen(argv, cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        rc = _CHILD.wait()
        _CHILD = None
    return rc


def choose_micro_batch(attempts: Sequence[dict]) -> Optional[int]:
    """First micro-batch (in MICRO_BATCHES order) whose smoke run finished with peak reserved <= the limit."""
    for a in attempts:
        if a["rc"] == 0 and a.get("peak_reserved_mib") is not None and a["peak_reserved_mib"] <= MB_RESERVED_MAX_MIB:
            return int(a["micro_batch"])
    return None


def choose_gen_batch(attempts: Sequence[dict]) -> Optional[int]:
    for a in attempts:
        if a["rc"] == 0:
            return int(a["batch"])
    return None


def cmd_smoke(args) -> int:
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGHUP, _on_term)
    arm = args.arm
    py = P2.PY["xrb-llm"]
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    train_attempts, chosen_mb, smoke_run = [], None, None
    for mb in MICRO_BATCHES:
        rid = f"{arm}_smoke_mb{mb}"
        d = SMOKE_DIR / rid
        rec = load(d / "run_record.json")
        if d.exists() and not (rec and rec.get("finished_utc")):
            d.rename(d.with_name(f"{rid}.incomplete-{utc().replace(':', '')}"))
            rec = None
        rc = 0
        if rec is None:
            argv = [py, TRAIN_SCRIPT, "--variant", arm, "--seed", str(SEED), "--labels-dir", rel(LABELS), "--smoke",
                    "--no-align-init", "--max-optimizer-steps", str(SMOKE_STEPS), "--micro-batch", str(mb),
                    "--effective-batch", "16", "--precision", "bf16", "--runs-dir", rel(SMOKE_DIR), "--run-id", rid,
                    "--vram-cap-mib", str(TRAIN_VRAM_CAP_MIB), "--resume-every", "0", "--log-every", "10",
                    "--purpose", f"Exp 2b step 2 smoke ({arm}, micro-batch {mb}): memory settings only"]
            if arm == "G-FUSE":
                argv += ["--c2comp-run", rel(C2COMP_RUN)]
            rc = _child(argv, SMOKE_DIR / f"{rid}.log")
            rec = load(d / "run_record.json")
        pv = (rec or {}).get("peak_vram") or {}
        a = {"micro_batch": mb, "rc": rc if rec and rec.get("finished_utc") else (rc or 1),
             "peak_reserved_mib": pv.get("reserved_mib"), "peak_allocated_mib": pv.get("allocated_mib"),
             "samples_per_s": ((rec or {}).get("throughput") or {}).get("samples_per_s")}
        train_attempts.append(a)
        if choose_micro_batch([a]):
            chosen_mb, smoke_run = mb, d
            break
    if chosen_mb is None:
        print(json.dumps({"arm": arm, "train_attempts": train_attempts, "error": "no micro-batch fits"}), file=sys.stderr)
        return 2
    ck = [c["tag"] for c in load(smoke_run / "run_record.json")["checkpoints"]][-1]
    gen_attempts, chosen_bs = [], None
    for bs in GEN_BATCHES:
        name = f"{arm}_smoke_bs{bs}"
        rec = load(SMOKE_DIR / "gen" / f"{name}.json")
        rc = 0
        if not (rec and rec.get("finished_utc")):
            argv = [py, GEN_SCRIPT, "--run-dir", rel(smoke_run), "--checkpoint", ck, "--labels-dir", rel(LABELS), "--smoke",
                    "--study-list", rel(VAL_SUBSET), "--limit", str(SMOKE_GEN_STUDIES), "--batch-size", str(bs),
                    "--vram-cap-mib", str(GEN_VRAM_CAP_MIB), "--out-dir", rel(SMOKE_DIR / "gen"), "--name", name]
            rc = _child(argv, SMOKE_DIR / f"{name}.log")
            rec = load(SMOKE_DIR / "gen" / f"{name}.json")
        ok = rc == 0 and bool(rec and rec.get("finished_utc"))
        pv = (rec or {}).get("peak_vram") or {}
        a = {"batch": bs, "rc": 0 if ok else (rc or 1), "peak_reserved_mib": pv.get("reserved_mib"),
             "peak_allocated_mib": pv.get("allocated_mib"), "seconds_per_study": (rec or {}).get("seconds_per_study")}
        gen_attempts.append(a)
        if ok:
            chosen_bs = bs
            break
    if chosen_bs is None:
        print(json.dumps({"arm": arm, "gen_attempts": gen_attempts, "error": "no generation batch fits"}), file=sys.stderr)
        return 2
    out = {"created_utc": utc(), "arm": arm, "rule": f"micro-batch: first of {MICRO_BATCHES} whose {SMOKE_STEPS}-step smoke "
           f"run finishes with torch peak reserved <= {MB_RESERVED_MAX_MIB} MiB (allocator cap {TRAIN_VRAM_CAP_MIB}); "
           f"generation batch: first of {GEN_BATCHES} that finishes {SMOKE_GEN_STUDIES} studies under the "
           f"{GEN_VRAM_CAP_MIB} MiB cap. Memory settings only (no val metric is read).",
           "micro_batch": chosen_mb, "gen_batch": chosen_bs, "train_attempts": train_attempts,
           "gen_attempts": gen_attempts, "finished_utc": utc()}
    (SMOKE_DIR / f"{arm}_settings.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("arm", "micro_batch", "gen_batch")}))
    return 0


# ------------------------------------------------------------------ A13 selection
def cmd_select(args) -> int:
    model = args.model
    pts = {ck: P2._report_point(EVAL_DIR / f"{gname(model, 'valsel', ck)}.json") for ck in CKPTS}
    if None in pts.values():
        print(json.dumps({"missing": [ck for ck, v in pts.items() if v is None]}), file=sys.stderr)
        return 2
    ch = P2.choose(pts["ckpt50"], pts["ckpt100"])
    rdir = lstar_dir() if model == LSTAR else run_dir(model)
    rec = load(rdir / "run_record.json") or {}
    ck_info = {c["tag"]: c for c in rec.get("checkpoints", [])}
    out = {"created_utc": utc(), "model": model, "seed": SEED,
           "rule": "higher val-selection-subset CheXbert micro-F1-14 (U-Zero, target_original); ties -> ckpt100 (A13)",
           "val_subset": {"path": rel(VAL_SUBSET), "sha256": P2.sha256_file(VAL_SUBSET)},
           "chexbert_micro_f1_14": pts, "chosen": ch, "run_dir": rel(rdir),
           "checkpoint_sha256": ck_info.get(ch, {}).get("sha256"), "finished_utc": utc()}
    SEL_DIR.mkdir(parents=True, exist_ok=True)
    (SEL_DIR / f"selection_{model}{S1.SFX}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"model": model, "chosen": ch}))
    return 0


# ------------------------------------------------------------------ decision rules (design 6)
def decide_arm(sub_vs_l: dict, sub_vs_g: dict, off_vs_l: float, off_vs_g: float, rg_vs_g: float,
               pregate_ok: bool, delta: float = GO_DELTA) -> Dict[str, object]:
    """S1-S5 of STEP2_DESIGN.md section 6 (deltas are arm - comparator)."""
    crit = {
        "S1_image_matters": bool(sub_vs_l["point"] >= delta and sub_vs_l["ci_low"] > 0),
        "S2_beats_current_system": bool(sub_vs_g["point"] >= delta and sub_vs_g["ci_low"] > 0),
        "S3_official_validate_direction": bool(off_vs_l > 0 and off_vs_g > 0),
        "S4_radgraph_not_worse": bool(rg_vs_g >= 0),
        "S5_pregate": bool(pregate_ok),
    }
    return {"criteria": crit, "verdict": "GO" if all(crit.values()) else "NO-GO"}


def choose_forward(per_arm: Dict[str, dict], tie: float = FORWARD_TIE) -> Optional[str]:
    """Both GO -> larger subset delta(X - L*); within ``tie`` -> G-FUSE (Exp-4-clean, cheaper)."""
    go = [a for a, r in per_arm.items() if r.get("decision", {}).get("verdict") == "GO"]
    if not go:
        return None
    if len(go) == 1:
        return go[0]
    d = {a: per_arm[a]["delta_vs_Lstar_subset"]["point"] for a in go}
    if abs(d["G-ENC"] - d["G-FUSE"]) <= tie:
        return "G-FUSE"
    return max(d, key=d.get)


def ci_level(n_arms: int) -> float:
    return 0.975 if n_arms >= 2 else 0.95


# ------------------------------------------------------------------ comparisons (CPU)
def _model_fn(ref, codes, rg_cols, pol: str = "u_zero"):
    from xraybench import report_metrics as R

    fns = [R.chexbert_metric_fns(ref, codes)[pol]]
    if rg_cols is not None:
        fns.append(R.per_study_mean_fns(rg_cols))
    return R.combine_fns(*fns)


def _load_model(E, pop, manifest, labels: Sequence[Path], radgraph: Sequence[Path]):
    import pandas as pd

    lab = pd.concat([E.read_table(p) for p in labels], ignore_index=True)
    _, codes, _ = E.align_per_seed(lab, pop, "val", E.CHEXBERT_COLUMNS, "labels", manifest)
    rg_cols = None
    if radgraph and all(Path(p).exists() for p in radgraph):
        rg = pd.concat([E.read_table(p) for p in radgraph], ignore_index=True)
        _, per_seed, _ = E.align_per_seed(rg, pop, "val", list(E.RGS.SCORE_COLUMNS), "radgraph", manifest)
        arr = list(per_seed.values())[0]
        names = E.SCORE_KINDS["radgraph"]["metric_names"]
        rg_cols = {names[c]: arr[:, j] for j, c in enumerate(E.RGS.SCORE_COLUMNS)}
    return list(codes.values())[0].astype("int8"), rg_cols


def _pick(d: dict, keys=("point", "ci_low", "ci_high", "p_value")) -> dict:
    return {k: d.get(k) for k in keys if k in d}


def compare_population(pop_ids, models: Dict[str, Tuple[List[Path], List[Path]]], pairs: Sequence[Tuple[str, str]],
                       level: float, n_boot: int = 2000, boot_seed: int = SEED) -> Dict[str, object]:
    """Point/CI per model and paired deltas (B - A for each (A, B) pair) on identical patient draws."""
    from xraybench import evaluate as E
    from xraybench import stats as S

    manifest, _ = E.load_manifest()
    pop, pinfo = E.select_population(manifest, "val", study_ids=pop_ids)
    ref = E.load_label_file(REF_PRIMARY, pop, "val", manifest, per_seed=False)
    boot = S.PatientBootstrap(pop["subject_id"].to_numpy(), n_boot, boot_seed)
    fns = {}
    for m, (labs, rgs) in models.items():
        codes, rg = _load_model(E, pop, manifest, labs, rgs)
        fns[m] = _model_fn(ref, codes, rg)
    out = {"population": pinfo, "ci_level": level, "n_boot": n_boot, "boot_seed": boot_seed, "models": {}, "deltas": {}}
    for m, f in fns.items():
        res = S.bootstrap(f, boot, level=level)
        out["models"][m] = {k: _pick(res[k]) for k in ("chexbert_micro_f1_14", "radgraph_f1", "chexbert_macro_f1_14",
                                                        "chexbert_micro_f1_5") if k in res}
    for a, b in pairs:
        res = S.paired_bootstrap(fns[a], fns[b], boot, level=level)
        out["deltas"][f"{b} - {a}"] = {k: _pick(res[k]["delta"]) for k in ("chexbert_micro_f1_14", "radgraph_f1")
                                       if k in res}
    return out


def _study_ids(path: Path, sums: Path):
    from xraybench import evaluate as E

    ids, _ = E.load_study_list(path, checksums_path=sums)
    return ids


def _carveout_ids(subset_ids):
    from xraybench import evaluate as E

    manifest, _ = E.load_manifest()
    v = manifest[manifest["split"] == "val"].set_index("study_id")
    return [int(s) for s in subset_ids if str(v.loc[int(s), "split_source"]) != "official"]


def _paths(name: str) -> Tuple[List[Path], List[Path]]:
    return [LAB_DIR / f"{name}.csv"], [RG_DIR / f"{name}.csv"]


def gstar_paths(pop: str) -> Tuple[List[Path], List[Path]]:
    ck = chosen_ckpt(GSTAR["model"]) or "ckpt100"
    sub = ([S1.LAB_DIR / f"{S1.gen_name(ck)}.csv"], [S1.RG_DIR / f"{S1.gen_name(ck)}.csv"])
    if pop == "valsel":
        return sub
    lab, rg = _paths(gname(GSTAR["model"], "offrem", ck))
    return sub[0] + lab, sub[1] + rg


def model_paths(model: str, pop: str) -> Tuple[List[Path], List[Path]]:
    """Label + RadGraph files of a model at its A13 checkpoint; ``official`` = subset + remaining."""
    if model == GSTAR["model"]:
        return gstar_paths(pop)
    swap = model.endswith("_swap")
    base = model[:-5] if swap else model
    ck = chosen_ckpt(base)
    sub = _paths(gname(base, "valsel", ck, swap))
    if pop == "valsel":
        return sub
    rem = _paths(gname(base, "offrem", ck))
    return sub[0] + rem[0], sub[1] + rem[1]


def cmd_summarize(args) -> int:
    arms, dropped = active_arms()
    level = ci_level(len(arms))
    gate, san = gate_result(), c2comp_sanity()
    lstar_ck = chosen_ckpt(LSTAR)
    if not lstar_ck:
        print("needs the G3-C2lab selection", file=sys.stderr)
        return 2
    subset_ids = _study_ids(VAL_SUBSET, E2_SUMS)
    official_ids = _study_ids(OFFICIAL, SUB2B_SUMS)
    carve_ids = _carveout_ids(subset_ids)
    per_arm: Dict[str, dict] = {}
    G, L = GSTAR["model"], LSTAR
    for arm in ARMS:
        if arm not in arms:
            per_arm[arm] = {"run": False, "reason": dropped.get(arm),
                            "decision": {"verdict": "NO-GO", "criteria": {"S5_pregate": False}}}
            continue
        ck = chosen_ckpt(arm)
        swap = f"{arm}_swap"
        m_sub = {arm: model_paths(arm, "valsel"), L: model_paths(L, "valsel"), G: model_paths(G, "valsel"),
                 swap: model_paths(swap, "valsel")}
        sub = compare_population(subset_ids, m_sub, [(L, arm), (G, arm), (swap, arm)], level, args.n_boot)
        off = compare_population(official_ids, {k: model_paths(k, "official") for k in (arm, L, G)},
                                 [(L, arm), (G, arm)], level, args.n_boot)
        carve = compare_population(carve_ids, {k: m_sub[k] for k in (arm, L)}, [(L, arm)], level, args.n_boot)
        d_sl = sub["deltas"][f"{arm} - {L}"]["chexbert_micro_f1_14"]
        d_sg = sub["deltas"][f"{arm} - {G}"]["chexbert_micro_f1_14"]
        d_rg = sub["deltas"][f"{arm} - {G}"]["radgraph_f1"]
        o_l = off["deltas"][f"{arm} - {L}"]["chexbert_micro_f1_14"]["point"]
        o_g = off["deltas"][f"{arm} - {G}"]["chexbert_micro_f1_14"]["point"]
        c_l = carve["deltas"][f"{arm} - {L}"]["chexbert_micro_f1_14"]["point"]
        pregate = bool(gate and gate.get("g_enc_go")) if arm == "G-ENC" else bool(san and san.get("passed"))
        rec = load(run_dir(arm) / "run_record.json") or {}
        ck_rec = {c["tag"]: c for c in rec.get("checkpoints", [])}.get(ck, {})
        per_arm[arm] = {
            "run": True, "checkpoint": ck, "settings": {k: (arm_settings(arm) or {}).get(k) for k in ("micro_batch", "gen_batch")},
            "delta_vs_Lstar_subset": d_sl, "delta_vs_Gstar_subset": d_sg, "radgraph_delta_vs_Gstar_subset": d_rg,
            "official_validate_points": {"vs_Lstar": o_l, "vs_Gstar": o_g},
            "decision": decide_arm(d_sl, d_sg, o_l, o_g, d_rg["point"], pregate),
            "descriptive": {
                "swap_control_delta_subset": sub["deltas"][f"{arm} - {swap}"],
                "carveout_delta_vs_Lstar": c_l,
                "optimism_flag": bool(c_l - o_l > OPTIMISM_MARGIN),
                "cls_full_val_macro_auroc_9": ck_rec.get("val_macro_auroc_9"),
                "training": {"throughput": rec.get("throughput"), "peak_vram": rec.get("peak_vram"),
                             "resumes": rec.get("resumes"), "micro_batch": rec.get("micro_batch")},
            },
            "subset": sub, "official_validate": off, "carveout_in_subset": carve,
        }
    forward = choose_forward(per_arm)
    out = {
        "experiment": "experiment2b", "step": "step2", "split": "val", "test_access": "none",
        "design": rel(DESIGN), "design_sha256": P2.sha256_file(DESIGN) if DESIGN.exists() else None,
        "label_source": "C2-lab (step 1 GO)", "seed": SEED, "ci_level": level, "arms_run": arms, "arms_dropped": dropped,
        "pregate": {"gate": gate, "c2comp_sanity": san,
                    "probes": {e: (load(PROBE_DIR / f"probe_{e}_seed{SEED}.json") or {}).get("macro_auroc_9")
                               for e in ("eva", "raddino")}},
        "references": {"Gstar": {"model": G, "checkpoint": chosen_ckpt(G) or "ckpt100"},
                       "Lstar": {"model": L, "checkpoint": lstar_ck}},
        "arms": per_arm, "forward_arm": forward,
        "screen_result": f"GO: {forward} goes to confirmation (seeds 20261016, 20261017)" if forward else "NO-GO for both arms",
        "classifier": load(CLS_DIR / "classifier_results.json"),
        "compute": compute_summary(), "finished_utc": utc(),
    }
    if out["classifier"]:
        out["classifier"] = {k: out["classifier"].get(k) for k in ("decision", "ci_level", "primary_population", "results")}
    RESULTS_JSON.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"forward_arm": forward, "verdicts": {a: r["decision"]["verdict"] for a, r in per_arm.items()},
                      "classifier": (out["classifier"] or {}).get("decision", {}).get("decision")}))
    return 0


GPU_PREFIXES = ("train_", "cache_", "smoke_", "gen_", "chexbert_", "radgraph_", "krad_seed")


def compute_summary(status: Path = STATUS) -> Dict[str, object]:
    """GPU wall time from the status file (last FINISH per job), by block."""
    if not status.exists():
        return {}
    jobs: Dict[str, dict] = {}
    for line in status.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "FINISH":
            kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
            jobs[parts[1]] = {"wall_s": int(kv.get("wall_s", 0)), "peak_smi_mib": int(kv.get("peak_smi_mib", 0)),
                              "peak_torch_mib": int(kv.get("peak_torch_mib", 0))}
    gpu = {k: v for k, v in jobs.items() if k.startswith(GPU_PREFIXES)}
    blocks: Dict[str, int] = {}
    for k, v in gpu.items():
        b = k.split("_", 1)[0]
        blocks[b] = blocks.get(b, 0) + v["wall_s"]
    return {"per_job": gpu, "gpu_hours_by_block": {k: round(v / 3600, 2) for k, v in blocks.items()},
            "gpu_hours_total": round(sum(blocks.values()) / 3600, 2),
            "max_peak_smi_mib": max([v["peak_smi_mib"] for v in gpu.values()] or [0])}


# ------------------------------------------------------------------ CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--stages", nargs="*", default=None, choices=[s[0] for s in STAGES])
    sub.add_parser("plan")
    sm = sub.add_parser("smoke")
    sm.add_argument("--arm", required=True, choices=ARMS)
    se = sub.add_parser("select")
    se.add_argument("--model", required=True, choices=(*ARMS, LSTAR))
    su = sub.add_parser("summarize")
    su.add_argument("--n-boot", type=int, default=2000)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return {"run": cmd_run, "plan": cmd_plan, "smoke": cmd_smoke, "select": cmd_select,
            "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
