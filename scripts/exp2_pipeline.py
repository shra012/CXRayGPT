#!/usr/bin/env python3
"""Experiment 2 Phases 5-7: job planner, sequential queue runner and selection/freeze helpers.

Called by the thin wrappers ``scripts/run_phase5_selection.sh``, ``run_phase5_fullval.sh``,
``run_phase6_scoring.sh`` and ``run_phase7_test_plan.sh``. CPU only itself (base env; no
torch); each job runs in its own interpreter:

* generation: ``xrb-llm`` (``scripts/generate_reports.py``; P3/P6/P7/P8 defaults, i.e. bf16
  non-quantised modules, batch 40, length bucketing, continuous greedy decoding);
* CheXbert labelling: ``xraygpt`` env (``evaluate_predictions.py chexbert-label``, GPU);
* RadGraph F1: ``xrb-radgraph`` venv (``evaluate_predictions.py radgraph-score``, GPU), after a
  CPU job that annotates the val reference ``report_target`` into the scorer cache
  (``radgraph-annotate``);
* evaluation / MDD / selection: base env, ``CUDA_VISIBLE_DEVICES=`` (CPU).

Queue rules (as ``scripts/run_phase4_queue.sh``): one job at a time; a job whose output
marker exists is skipped (idempotent restart); before every GPU job the Phase 4 queue lock
must be free and the GPU idle (< 1,024 MiB used; wait up to 30 min); nvidia-smi is sampled
every 10 s during GPU jobs and the queue stops when the peak exceeds 14,848 MiB (P6(8)), on
the first non-zero exit, or on a signal. One status line per event goes to
``experiments/experiment2/logs/<phase>_queue.status`` (``QUEUE_START``, ``STAGE``, ``START``,
``EXIT``, ``FINISH peak_smi_mib=...``, ``SKIP``, ``STOPPED reason=...``, ``QUEUE_DONE``).
Per-job stdout goes to ``logs/<phase>_<job>.log`` (aggregates only; no script prints text).

Reductions (DESIGN.md section 10): R2 and R3 are applied by default; R1 is NOT applied
(user decision 2026-10-18, P10: full-val generation for G1/G0b × 3 seeds, +≈7 GPU-h, total
≈ 150 GPU-h). R1 = no full-val generation for G1/G0b; R2 = G5 grid top-k {3, 5} ×
sentence600; R3 = external pipeline checks on 200 studies. ``--without R2`` (etc.) restores
the unreduced plan for that item.

Phases 5-6 never read the test split. Phase 7 (``run --phase phase7_preflight`` on val, then
``run --phase phase7_test`` once; ``scripts/run_phase7_test.sh``) executes exactly the 53 planned
test accesses of ``ANALYSIS_FREEZE.json`` (verified before anything runs), with no automatic retry:
see the "Phase 7" section below.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import fcntl
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
E2 = REPO / "experiments" / "experiment2"
RUNS = E2 / "runs"
LOGS = E2 / "logs"
SUBSETS = E2 / "subsets"
VAL_SUBSET = SUBSETS / "val_selection_subset.csv"
PREDICTIONS = E2 / "predictions"
GEN_DIR = RUNS / "generations"
SCORING = RUNS / "scoring"
LAB_DIR = SCORING / "chexbert"
RG_DIR = SCORING / "radgraph"
EVAL_DIR = SCORING / "eval"
SEL_DIR = SCORING / "selection"
MERGED_DIR = SCORING / "merged"
PARAMS_DIR = SCORING / "params"
RESULTS = REPO / "results" / "experiment2"
SELECTION_JSON = SEL_DIR / "phase5_selection.json"
RAG_JSON = SEL_DIR / "g5_rag_selection.json"
PHASE4_LOCK = LOGS / "phase4_queue.lock"

PY = {
    "xrb-llm": os.environ.get("XRB_LLM_PYTHON", "/home/shravan/anaconda3/envs/xrb-llm/bin/python"),
    "xraygpt": os.environ.get("XRAYGPT_PYTHON", "/home/shravan/anaconda3/envs/xraygpt/bin/python"),
    "xrb-radgraph": os.environ.get("XRB_RADGRAPH_PYTHON", "/home/shravan/venvs/xrb-radgraph/bin/python"),
    "base": os.environ.get("XRB_BASE_PYTHON", "/home/shravan/anaconda3/bin/python3"),
}
SEEDS = (20261015, 20261016, 20261017)
GENERATORS = ("G1", "G0b", "G2", "G4", "G3")          # primary pairs first (DESIGN section 10)
INJECTED = {"G1", "G4", "G3"}                        # label-injected at inference (C4-lab, seed-matched)
CKPTS = ("ckpt50", "ckpt100")
MULTITASK = ("G1", "G4")                             # G1-cls / G4-cls (A13: separate cls selection)
RAG_GRID_FULL = ((3, "sentence600"), (3, "char400"), (5, "sentence600"), (5, "char400"))
RAG_GRID_R2 = ((3, "sentence600"), (5, "sentence600"))
G5_BATCH = 8  # P13: RAG prompts OOM at batch >= 16 under the 14,336 MiB cap; batch 8 peaks 10.1 GB
REDUCTIONS = ("R1", "R2", "R3")
DEFAULT_REDUCTIONS = ("R2", "R3")  # P10: R1 not applied (full-val generation for G1/G0b)
VRAM_LIMIT_MIB = 14848
IDLE_MAX_MIB = 1024
IDLE_WAIT_S = 1800
MONITOR_INTERVAL_S = 10
PRIMARY_ALPHA = 0.025                                # A11 co-primaries
REPORT_FAMILY = (("G1", "G2"), ("G1", "G3"), ("G1", "G4"), ("G5", "G1"), ("G2+inj", "G2"))   # Δ = first − second
CLS_FAMILY = (("G1-cls", "C2"), ("G4-cls", "C4"), ("G1-cls", "G4-cls"), ("C4", "C3"), ("C5", "C4"),
              ("C4", "C1-40"))                       # A17: C1-512 dropped (7 -> 6 contrasts)
CLS_ROWS = ("C1", "C1-40", "C2", "C3", "C4", "C5")   # val predictions in experiments/experiment2/predictions


def utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def sha256_file(path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------- jobs
@dataclass
class Job:
    id: str
    resource: str                       # "gpu" | "cpu"
    env: str                            # key of PY, or "self" (this script, base env)
    argv: List[str]
    outputs: List[Path]                 # all exist (and json outputs have "finished_utc" if required) -> skip
    desc: str = ""
    blocked: Optional[str] = None       # dry-run placeholder: depends on a not-yet-existing output
    require_finished: bool = False      # the first output is a JSON record that must contain finished_utc
    extra_env: Dict[str, str] = field(default_factory=dict)
    done_key: str = "finished_utc"      # the JSON key that marks completion (feature caches: "complete")
    access: Optional[Dict[str, str]] = None   # Phase 7: the planned test access this job performs (n, kind, ...)

    def python(self) -> str:
        return PY["base"] if self.env == "self" else PY[self.env]

    def command(self) -> List[str]:
        return [self.python(), *self.argv]

    def env_vars(self) -> Dict[str, str]:
        e = {"CUDA_VISIBLE_DEVICES": "0" if self.resource == "gpu" else "", "HF_HUB_OFFLINE": "1",
             "PYTHONUNBUFFERED": "1"}
        # P12: allocator setting only (no numerical change); torch >= 2.0 envs only, since the
        # xraygpt env (torch 1.12) rejects the option at import time
        if self.resource == "gpu" and self.env in ("xrb-llm", "self", "base"):
            e["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        e.update(self.extra_env)
        return e

    def shell(self) -> str:
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in self.env_vars().items())
        return f"{env} {shlex.join(self.command())}"

    def done(self) -> bool:
        if not self.outputs or not all(Path(o).exists() for o in self.outputs):
            return False
        if self.require_finished:
            try:
                return bool(json.loads(Path(self.outputs[0]).read_text()).get(self.done_key))
            except (OSError, ValueError):
                return False
        return True


EVAL = "scripts/evaluate_predictions.py"
GEN = "scripts/generate_reports.py"
SELF = "scripts/exp2_pipeline.py"


def gen_job(name: str, gen_args: List[str], desc: str, blocked: Optional[str] = None) -> Job:
    return Job(f"gen_{name}", "gpu", "xrb-llm", [GEN, *gen_args, "--out-dir", rel(GEN_DIR), "--name", name],
               [GEN_DIR / f"{name}.json", GEN_DIR / f"{name}.csv"], desc, blocked, require_finished=True)


def chexbert_job(name: str, blocked: Optional[str] = None) -> Job:
    return Job(f"chexbert_{name}", "gpu", "xraygpt",
               [EVAL, "chexbert-label", "--predictions", rel(GEN_DIR / f"{name}.csv"),
                "--out", rel(LAB_DIR / f"{name}.csv"), "--cache", rel(LAB_DIR / "chexbert_cache.npz"),
                "--device", "cuda"], [LAB_DIR / f"{name}.csv"], f"CheXbert labels of {name}", blocked)


def ref_label_jobs() -> List[Job]:
    jobs = []
    for col in ("target_original", "report_target"):
        out = LAB_DIR / f"ref_{col}_val.csv"
        jobs.append(Job(f"chexbert_ref_{col}_val", "gpu", "xraygpt",
                        [EVAL, "chexbert-label", "--manifest-column", col, "--split", "val", "--out", rel(out),
                         "--cache", rel(LAB_DIR / "chexbert_cache.npz"), "--device", "cuda"], [out],
                        f"CheXbert labels of manifest {col}, full val ({'primary' if col == 'target_original' else 'sensitivity'} reference)"))
    return jobs


REF_PRIMARY = LAB_DIR / "ref_target_original_val.csv"
REF_SENS = LAB_DIR / "ref_report_target_val.csv"


def eval_sel_job(name: str, blocked: Optional[str] = None) -> Job:
    out = EVAL_DIR / f"{name}.json"
    return Job(f"eval_{name}", "cpu", "base",
               [EVAL, "evaluate", "--split", "val", "--gen-labels", rel(LAB_DIR / f"{name}.csv"),
                "--ref-labels", rel(REF_PRIMARY), "--study-list", rel(VAL_SUBSET), "--out", rel(out)], [out],
               f"val-subset CheXbert F1 of {name}", blocked)


def radgraph_job(name: str, blocked: Optional[str] = None) -> Job:
    out = RG_DIR / f"{name}.csv"
    return Job(f"radgraph_{name}", "gpu", "xrb-radgraph",
               [EVAL, "radgraph-score", "--predictions", rel(GEN_DIR / f"{name}.csv"), "--split", "val",
                "--reference-column", "report_target", "--out", rel(out), "--device", "cuda"], [out],
               f"RadGraph F1 (radgraph, partial primary) of {name} vs report_target", blocked)


# ------------------------------------------------------------ discovery
def discover_runs(runs: Path = RUNS) -> Dict[Tuple[str, int], Path]:
    """Complete trained generator runs: runs/<V>_seed<S>_<stamp>/ with ckpt100.pt and a
    run_record.json carrying finished_utc (first such dir per (V, S), sorted)."""
    found: Dict[Tuple[str, int], Path] = {}
    for d in sorted(Path(runs).glob("G*_seed*_*")):
        if not d.is_dir() or ".incomplete-" in d.name or d.name.endswith("_smoke"):
            continue
        v, _, rest = d.name.partition("_seed")
        if v not in GENERATORS:
            continue
        try:
            s = int(rest.split("_")[0])
        except ValueError:
            continue
        rec = d / "run_record.json"
        if not (d / "ckpt100.pt").exists() or not rec.exists():
            continue
        try:
            if not json.loads(rec.read_text()).get("finished_utc"):
                continue
        except ValueError:
            continue
        found.setdefault((v, s), d)
    return found


def labels_dir(seed: int) -> Path:
    return RUNS / f"c4lab_labels_seed{seed}"


def sel_name(v: str, s: int, ck: str) -> str:
    return f"{v.replace('+', '')}_seed{s}_valsel_{ck}"


def load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def chosen(selection: Optional[dict], v: str, s: int, kind: str = "generators") -> Optional[str]:
    try:
        return selection[kind][v][str(s)]["chosen"]
    except (TypeError, KeyError):
        return None


# ---------------------------------------------------------------- phases
Stage = Tuple[str, Callable[["Ctx"], List[Job]]]


@dataclass
class Ctx:
    runs: Dict[Tuple[str, int], Path]
    reductions: Tuple[str, ...]
    allow_partial: bool = False
    missing: List[str] = field(default_factory=list)
    resume_approved: Optional[str] = None


def _run_dir(ctx: Ctx, v: str, s: int) -> Optional[Path]:
    d = ctx.runs.get((v, s))
    if d is None:
        ctx.missing.append(f"{v} seed {s}")
    return d


def stage_5sel_jobs(ctx: Ctx) -> List[Job]:
    jobs = ref_label_jobs()
    for v in GENERATORS:
        for s in SEEDS:
            d = _run_dir(ctx, v, s)
            for ck in CKPTS:
                name = sel_name(v, s, ck)
                blocked = None if d else f"run {v} seed {s} not complete (Phase 4)"
                rd = rel(d) if d else f"<runs/{v}_seed{s}_*>"
                ga = ["--source", "trained", "--run-dir", rd, "--checkpoint", ck]
                if v in INJECTED:
                    ga += ["--labels-dir", rel(labels_dir(s))]
                jobs += [gen_job(name, ga, f"{v} seed {s} {ck}: 2,500-study val selection subset (A13, P8)", blocked),
                         chexbert_job(name, blocked), eval_sel_job(name, blocked)]
            if v in MULTITASK:
                for ck in CKPTS:
                    name = f"{v}-cls_seed{s}_{ck}"
                    pred = (d / f"val_cls_predictions_{ck}.csv") if d else Path(f"<runs/{v}_seed{s}_*>/val_cls_predictions_{ck}.csv")
                    out = EVAL_DIR / f"{name}.json"
                    jobs.append(Job(f"eval_{name}", "cpu", "base",
                                    [EVAL, "evaluate", "--split", "val", "--predictions", rel(pred), "--calibration",
                                     "temperature", "--params-out", rel(PARAMS_DIR / f"{name}.json"), "--out", rel(out)],
                                    [out], f"{v}-cls seed {s} {ck}: full-val macro-AUROC-9 (A13 cls selection)",
                                    None if d else f"run {v} seed {s} not complete"))
    return jobs


def stage_5sel_select(ctx: Ctx) -> List[Job]:
    argv = [SELF, "select-checkpoints", "--out", rel(SELECTION_JSON)]
    if ctx.allow_partial:
        argv.append("--allow-partial")
    return [Job("select_checkpoints", "cpu", "self", argv, [], "A13 checkpoint choice: higher val-subset CheXbert "
                "micro-F1-14, ties -> ckpt100; G1-cls/G4-cls: higher full-val macro-AUROC-9, ties -> ckpt100")]


def stage_5full_jobs(ctx: Ctx) -> List[Job]:
    sel = load_json(SELECTION_JSON)
    jobs: List[Job] = []
    block_sel = None if sel else "phase5_selection.json missing (run run_phase5_selection.sh first)"

    def ck_of(v, s):
        return chosen(sel, v, s) or "<selected-ckpt>"

    if "R1" not in ctx.reductions:
        for v in ("G1", "G0b"):
            for s in SEEDS:
                d = _run_dir(ctx, v, s)
                ck = ck_of(v, s)
                name = f"{v}_seed{s}_valfull_{ck}"
                ga = ["--source", "trained", "--run-dir", rel(d) if d else f"<runs/{v}_seed{s}_*>", "--checkpoint", ck,
                      "--full-split"]
                if v in INJECTED:
                    ga += ["--labels-dir", rel(labels_dir(s))]
                b = block_sel or (None if d else f"run {v} seed {s} missing")
                jobs += [gen_job(name, ga, f"{v} seed {s} full val (P-rep MDD input; section 8)", b),
                         chexbert_job(name, b)]
    for s in SEEDS:   # G2+inj: the G2 checkpoint with the injected prompt (legacy zero-shot injection)
        d = _run_dir(ctx, "G2", s)
        ck = ck_of("G2", s)
        name = sel_name("G2+inj", s, ck)
        b = block_sel or (None if d else f"run G2 seed {s} missing")
        ga = ["--source", "trained", "--run-dir", rel(d) if d else f"<runs/G2_seed{s}_*>", "--checkpoint", ck,
              "--inference-variant", "G2+inj", "--labels-dir", rel(labels_dir(s))]
        jobs += [gen_job(name, ga, f"G2+inj seed {s} on the val selection subset", b), chexbert_job(name, b),
                 eval_sel_job(name, b)]
    grid = RAG_GRID_R2 if "R2" in ctx.reductions else RAG_GRID_FULL
    s1 = SEEDS[0]
    d = _run_dir(ctx, "G1", s1)
    ck = ck_of("G1", s1)
    for k, chunk in grid:
        name = f"G5_top{k}_{chunk}_seed{s1}_valsel_{ck}"
        b = block_sel or (None if d else "run G1 seed 20261015 missing")
        ga = ["--source", "trained", "--run-dir", rel(d) if d else "<runs/G1_seed20261015_*>", "--checkpoint", ck,
              "--inference-variant", "G5", "--batch-size", str(G5_BATCH), "--labels-dir", rel(labels_dir(s1)), "--rag-top-k", str(k),
              "--rag-chunking", chunk]
        jobs += [gen_job(name, ga, f"G5 grid top-k {k} {chunk}, G1 seed {s1} (RAG tuning on the val subset)", b),
                 chexbert_job(name, b), eval_sel_job(name, b)]
    n_ext = 200 if "R3" in ctx.reductions else 500
    for src, mid in (("g0a", "G0a"), ("ext", "EXT")):
        name = f"{mid}_valsel_first{n_ext}"
        jobs.append(gen_job(name, ["--source", src, "--limit", str(n_ext)],
                            f"{mid} pipeline check on {n_ext} val-subset studies (A15/P5; format and empty rate only, "
                            "no metric, no tuning)"))
    return jobs


def stage_5full_rag_select(ctx: Ctx) -> List[Job]:
    grid = RAG_GRID_R2 if "R2" in ctx.reductions else RAG_GRID_FULL
    argv = [SELF, "select-rag", "--out", rel(RAG_JSON), "--grid", ",".join(f"{k}:{c}" for k, c in grid)]
    return [Job("select_rag", "cpu", "self", argv, [], "G5 RAG config: highest val-subset CheXbert micro-F1-14 "
                "(G1 seed 20261015); ties -> earlier grid entry (smaller top-k, then sentence600)")]


def stage_5full_g5_seeds(ctx: Ctx) -> List[Job]:
    sel, rag = load_json(SELECTION_JSON), load_json(RAG_JSON)
    jobs = []
    for s in SEEDS[1:]:
        d = _run_dir(ctx, "G1", s)
        ck = chosen(sel, "G1", s) or "<selected-ckpt>"
        k, chunk = (rag["chosen"]["top_k"], rag["chosen"]["chunking"]) if rag else ("<k>", "<chunking>")
        b = None if (sel and rag and d) else "needs phase5_selection.json and g5_rag_selection.json"
        name = f"G5_top{k}_{chunk}_seed{s}_valsel_{ck}"
        ga = ["--source", "trained", "--run-dir", rel(d) if d else f"<runs/G1_seed{s}_*>", "--checkpoint", ck,
              "--inference-variant", "G5", "--batch-size", str(G5_BATCH), "--labels-dir", rel(labels_dir(s)), "--rag-top-k", str(k),
              "--rag-chunking", chunk]
        jobs += [gen_job(name, ga, f"G5 seed {s} at the chosen RAG config", b), chexbert_job(name, b),
                 eval_sel_job(name, b)]
    return jobs


def report_rows(sel: Optional[dict], rag: Optional[dict]) -> Dict[str, Dict[int, str]]:
    """{model: {seed: generation name}} of every report row on the val selection subset."""
    rows: Dict[str, Dict[int, str]] = {}
    for v in GENERATORS:
        rows[v] = {s: sel_name(v, s, chosen(sel, v, s) or "<selected-ckpt>") for s in SEEDS}
    rows["G2+inj"] = {s: sel_name("G2+inj", s, chosen(sel, "G2", s) or "<selected-ckpt>") for s in SEEDS}
    k, chunk = (rag["chosen"]["top_k"], rag["chosen"]["chunking"]) if rag else ("<k>", "<chunking>")
    rows["G5"] = {s: f"G5_top{k}_{chunk}_seed{s}_valsel_{chosen(sel, 'G1', s) or '<selected-ckpt>'}" for s in SEEDS}
    return rows


def radgraph_ref_job() -> Job:
    """CPU warm-up of the RadGraph cache with the val reference texts (``report_target``, P9):
    the reference half of every later ``radgraph-score`` job is then a cache hit. RadGraph runs
    documents one at a time (batch 1), so CPU annotations equal GPU ones up to fp32 kernel
    differences (SCORERS.md)."""
    out = RG_DIR / "ref_report_target_val.annotate.json"
    return Job("radgraph_ref_report_target_val", "cpu", "xrb-radgraph",
               [EVAL, "radgraph-annotate", "--manifest-column", "report_target", "--split", "val",
                "--out", rel(out), "--device", "cpu"], [out],
               "RadGraph annotations of the full-val reference report_target into the scorer cache (CPU)",
               require_finished=True, extra_env={"OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"})


def stage_6_radgraph(ctx: Ctx) -> List[Job]:
    """RadGraph on every val generation set that has CheXbert labels (selection, G2+inj, G5, full val),
    after the CPU reference-annotation job."""
    names = sorted(p.stem for p in GEN_DIR.glob("*_val*.csv")) if GEN_DIR.exists() else []
    names = [n for n in names if not n.startswith(("G0a_", "EXT_"))]     # A15: no metric for external models
    if not names:
        return [radgraph_ref_job(), radgraph_job("<every val generation set>", "no generations yet (Phases 5)")]
    return [radgraph_ref_job(), *[radgraph_job(n) for n in names]]


def stage_6_merge_eval(ctx: Ctx) -> List[Job]:
    sel, rag = load_json(SELECTION_JSON), load_json(RAG_JSON)
    b = None if (sel and rag) else "needs phase5_selection.json and g5_rag_selection.json"
    jobs: List[Job] = []
    for model, per_seed in report_rows(sel, rag).items():
        tag = model.replace("+", "")
        mlab, mrg = MERGED_DIR / f"{tag}_valsel_seeds3_chexbert.csv", MERGED_DIR / f"{tag}_valsel_seeds3_radgraph.csv"
        jobs.append(Job(f"merge_{tag}", "cpu", "self",
                        [SELF, "merge", "--out", rel(mlab), *[rel(LAB_DIR / f"{n}.csv") for n in per_seed.values()]],
                        [mlab], f"merge CheXbert labels of {model} (3 seeds)", b))
        jobs.append(Job(f"merge_rg_{tag}", "cpu", "self",
                        [SELF, "merge", "--out", rel(mrg), *[rel(RG_DIR / f"{n}.csv") for n in per_seed.values()]],
                        [mrg], f"merge RadGraph scores of {model} (3 seeds)", b))
        out = EVAL_DIR / "final" / f"{tag}_valsel_seeds3.json"
        jobs.append(Job(f"eval_final_{tag}", "cpu", "base",
                        [EVAL, "evaluate", "--split", "val", "--gen-labels", rel(mlab), "--ref-labels", rel(REF_PRIMARY),
                         "--ref-labels-sensitivity", f"report_target={rel(REF_SENS)}", "--radgraph-scores", rel(mrg),
                         "--study-list", rel(VAL_SUBSET), "--out", rel(out)], [out],
                        f"{model}: CheXbert micro/macro-F1-14, F1-5, RadGraph F1 on the val subset (seed-averaged)", b))
    for m in MULTITASK:   # G1-cls / G4-cls val predictions at each seed's cls-selected checkpoint
        out = PREDICTIONS / f"{m}-cls_val_seeds3.csv"
        srcs = []
        for s in SEEDS:
            d = ctx.runs.get((m, s))
            ck = chosen(sel, f"{m}-cls", s, "classifiers") or "<selected-ckpt>"
            srcs.append(rel(d / f"val_cls_predictions_{ck}.csv") if d else f"<runs/{m}_seed{s}_*>/val_cls_predictions_{ck}.csv")
        jobs.append(Job(f"merge_{m}-cls", "cpu", "self", [SELF, "merge", "--out", rel(out), *srcs], [out],
                        f"merge {m}-cls val predictions at the cls-selected checkpoints", b))
        pout = PREDICTIONS / f"{m}-cls_params_val.json"
        jobs.append(Job(f"params_{m}-cls", "cpu", "base",
                        [EVAL, "evaluate", "--split", "val", "--predictions", rel(out), "--calibration", "temperature",
                         "--params-out", rel(pout), "--out", rel(PREDICTIONS / f"{m}-cls_eval_val.json")], [pout],
                        f"{m}-cls: val-fit temperature maps and F1-max thresholds per seed (P1), frozen for test", b))
    return jobs


def _cls_pred(row: str) -> Path:
    return PREDICTIONS / f"{row}_val_seeds3.csv"


def stage_6_mdd(ctx: Ctx) -> List[Job]:
    sel, rag = load_json(SELECTION_JSON), load_json(RAG_JSON)
    b = None if (sel and rag) else "needs Phase 5 selection outputs"
    jobs: List[Job] = []
    out = RESULTS / "mdd_pcls.json"
    jobs.append(Job("mdd_pcls", "cpu", "base",
                    [EVAL, "mdd", "--endpoint", "macro_auroc_9", "--a", rel(_cls_pred("C1")),
                     "--b", rel(_cls_pred("G1-cls")), "--alpha", str(PRIMARY_ALPHA), "--target-structure", "test",
                     "--out", rel(out)], [out], "P-cls MDD: G1-cls - C1, full val, alpha 0.025, projected to test", b))
    out = RESULTS / "mdd_prep.json"
    argv = [EVAL, "mdd", "--endpoint", "chexbert_micro_f1_14",
            "--gen-labels-a", rel(MERGED_DIR / "G0b_valsel_seeds3_chexbert.csv"),
            "--gen-labels-b", rel(MERGED_DIR / "G1_valsel_seeds3_chexbert.csv"),
            "--ref-labels", rel(REF_PRIMARY), "--alpha", str(PRIMARY_ALPHA), "--target-structure", "test",
            "--out", rel(out)]
    if "R1" in ctx.reductions:
        argv += ["--study-list", rel(VAL_SUBSET)]
        desc = "P-rep MDD: G1 - G0b on the val selection subset (R1), alpha 0.025, projected to test"
    else:
        argv[argv.index("--gen-labels-a") + 1] = rel(MERGED_DIR / "G0b_valfull_seeds3_chexbert.csv")
        argv[argv.index("--gen-labels-b") + 1] = rel(MERGED_DIR / "G1_valfull_seeds3_chexbert.csv")
        desc = "P-rep MDD: G1 - G0b on full val, alpha 0.025, projected to test"
        for v in ("G1", "G0b"):
            names = [f"{v}_seed{s}_valfull_{chosen(sel, v, s) or '<selected-ckpt>'}" for s in SEEDS]
            mo = MERGED_DIR / f"{v}_valfull_seeds3_chexbert.csv"
            jobs.append(Job(f"merge_{v}_valfull", "cpu", "self",
                            [SELF, "merge", "--out", rel(mo), *[rel(LAB_DIR / f"{n}.csv") for n in names]], [mo],
                            f"merge full-val CheXbert labels of {v}", b))
    jobs.append(Job("mdd_prep", "cpu", "base", argv, [out], desc, b))
    a_rep = round(0.05 / len(REPORT_FAMILY), 6)
    for first, second in REPORT_FAMILY:   # planning MDDs, most stringent Holm level (section 6.3)
        ta, tb = second.replace("+", ""), first.replace("+", "")
        out = RESULTS / "mdd_planning" / f"report_{tb}_minus_{ta}.json"
        jobs.append(Job(f"mdd_report_{tb}_minus_{ta}", "cpu", "base",
                        [EVAL, "mdd", "--endpoint", "chexbert_micro_f1_14",
                         "--gen-labels-a", rel(MERGED_DIR / f"{ta}_valsel_seeds3_chexbert.csv"),
                         "--gen-labels-b", rel(MERGED_DIR / f"{tb}_valsel_seeds3_chexbert.csv"),
                         "--ref-labels", rel(REF_PRIMARY), "--alpha", str(a_rep), "--study-list", rel(VAL_SUBSET),
                         "--target-structure", "test", "--out", rel(out)], [out],
                        f"planning MDD {first} - {second} (report family, alpha {a_rep})", b))
    a_cls = round(0.05 / len(CLS_FAMILY), 6)
    for first, second in CLS_FAMILY:
        out = RESULTS / "mdd_planning" / f"cls_{first}_minus_{second}.json"
        jobs.append(Job(f"mdd_cls_{first}_minus_{second}", "cpu", "base",
                        [EVAL, "mdd", "--endpoint", "macro_auroc_9", "--a", rel(_cls_pred(second)),
                         "--b", rel(_cls_pred(first)), "--alpha", str(a_cls), "--target-structure", "test",
                         "--out", rel(out)], [out], f"planning MDD {first} - {second} (classification family, "
                        f"alpha {a_cls})", b if first.endswith("-cls") or second.endswith("-cls") else None))
    jobs.append(Job("mdd_summary", "cpu", "self", [SELF, "mdd-summary", "--out", rel(RESULTS / "mdd.json")],
                    [], "collect mdd.json (DESIGN section 6.4; commit before any test access)", b))
    return jobs


def stage_6_freeze(ctx: Ctx) -> List[Job]:
    need = [n for n, p in (("phase5_selection.json", SELECTION_JSON), ("g5_rag_selection.json", RAG_JSON),
                           ("mdd.json", RESULTS / "mdd.json")) if not p.exists()]
    argv = [SELF, "freeze", "--out-json", rel(E2 / "ANALYSIS_FREEZE.json"), "--out-md", rel(E2 / "ANALYSIS_FREEZE.md")]
    for r_ in REDUCTIONS:
        if r_ not in ctx.reductions:
            argv += ["--without", r_]
    return [Job("freeze", "cpu", "self", argv, [],
                "G-FREEZE: write the analysis freeze record (section 9.1); review and commit it by hand",
                ("needs " + ", ".join(need)) if need else None)]


PHASES: Dict[str, List[Stage]] = {
    "phase5_selection": [("generate+label+evaluate", stage_5sel_jobs), ("select", stage_5sel_select)],
    "phase5_fullval": [("generate", stage_5full_jobs), ("select-rag", stage_5full_rag_select),
                       ("g5-seeds", stage_5full_g5_seeds)],
    "phase6_scoring": [("radgraph", stage_6_radgraph), ("merge+evaluate", stage_6_merge_eval),
                       ("mdd", stage_6_mdd), ("freeze", stage_6_freeze)],
}


# ---------------------------------------------------------------- runner
def gpu_mem_used() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
        return int(out.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def phase4_running(lock: Path = PHASE4_LOCK) -> bool:
    if not lock.exists():
        return False
    with open(lock, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
    return False


class Stop(RuntimeError):
    pass


class Runner:
    def __init__(self, phase: str, ctx: Ctx, dry_run: bool, logs: Path = LOGS,
                 gpu_mem: Callable[[], Optional[int]] = gpu_mem_used,
                 phase4_busy: Callable[[], bool] = phase4_running, idle_wait_s: int = IDLE_WAIT_S,
                 vram_limit: int = VRAM_LIMIT_MIB, monitor_interval: float = MONITOR_INTERVAL_S,
                 no_retry: bool = False, resume_approved: Optional[str] = None, rerun_access: Sequence[int] = (),
                 test_access_log: Optional[Path] = None, failure_path: Optional[Path] = None):
        self.phase, self.ctx, self.dry = phase, ctx, dry_run
        self.logs = Path(logs)
        self.status_path = self.logs / f"{phase}_queue.status"
        self.gpu_mem, self.phase4_busy = gpu_mem, phase4_busy
        self.idle_wait_s, self.vram_limit, self.monitor_interval = idle_wait_s, vram_limit, monitor_interval
        self.child: Optional[subprocess.Popen] = None
        # Phase 7 (no automatic retry): a second start needs a documented approval; a test access that
        # is already in the log is never repeated unless its number is listed explicitly.
        self.no_retry, self.resume_approved = no_retry, resume_approved
        self.rerun_access = {int(n) for n in rerun_access}
        self.test_access_log = Path(test_access_log) if test_access_log else TEST_ACCESS_LOG
        self.failure_path = failure_path
        self.current: Optional[Job] = None

    def status(self, msg: str):
        line = f"{msg} {utc()}"
        if self.dry:
            print(f"[dry-run status] {line}")
            return
        with open(self.status_path, "a") as f:
            f.write(line + "\n")

    def stop(self, reason: str):
        self.status(f"STOPPED reason={reason}")
        self.record_failure(reason)
        raise Stop(reason)

    def record_failure(self, reason: str) -> None:
        """Phase 7: the first failure stops the queue and is written down (no automatic retry)."""
        if self.dry or not self.failure_path:
            return
        job = self.current
        rec = {"phase": self.phase, "stopped_utc": utc(), "reason": reason,
               "job": job.id if job else None, "access": job.access if job else None,
               "log": rel(self.logs / f"{self.phase}_{job.id}.log") if job else None,
               "access_logged_for_this_job": bool(job and job.access and
                                                  logged_access_numbers(self.test_access_log).get(int(job.access["n"]))),
               "rule": "no automatic retry: a rerun needs a documented bug, a DEVIATIONS.md entry and user approval "
                       "(then: run --phase phase7_test --resume-approved <deviation id> [--rerun-access <n>])"}
        Path(self.failure_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.failure_path).write_text(json.dumps(rec, indent=1))

    def wait_gpu_idle(self):
        if self.phase4_busy():
            self.stop("phase4_queue_running")
        waited = 0
        while True:
            m = self.gpu_mem()
            if m is None:
                self.stop("nvidia_smi_unavailable")
            if m < IDLE_MAX_MIB:
                return
            if waited >= self.idle_wait_s:
                self.stop(f"gpu_not_idle_{m}MiB")
            time.sleep(30)
            waited += 30

    def run_job(self, job: Job) -> None:
        log = self.logs / f"{self.phase}_{job.id}.log"
        if job.resource == "gpu":
            self.wait_gpu_idle()
        peak = {"smi": 0}
        stop_mon = threading.Event()

        def monitor():
            while not stop_mon.wait(self.monitor_interval):
                m = self.gpu_mem()
                if m is not None:
                    peak["smi"] = max(peak["smi"], m)

        mon = threading.Thread(target=monitor, daemon=True) if job.resource == "gpu" else None
        self.status(f"START {job.id} log={rel(log)}" + (f" access={job.access['n']}/{PLANNED_TEST_ACCESSES}"
                                                         if job.access else ""))
        t0 = time.time()
        env = {**os.environ, **job.env_vars()}
        with open(log, "w") as fh:
            fh.write(f"# {job.shell()}\n")
            fh.flush()
            if mon:
                mon.start()
            self.child = subprocess.Popen(job.command(), cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL)
            rc = self.child.wait()
            self.child = None
        stop_mon.set()
        if mon:
            mon.join()
        wall = int(time.time() - t0)
        self.status(f"EXIT {job.id} code={rc} wall_s={wall}")
        if rc != 0:
            self.stop(f"{job.id}_exit_{rc}")
        torch_peak = 0
        if job.resource == "gpu" and job.require_finished:
            rec = load_json(job.outputs[0]) or {}
            pv = rec.get("peak_vram") or {}
            torch_peak = int(round(max(pv.get("reserved_mib", 0) or 0, pv.get("allocated_mib", 0) or 0)))
        self.status(f"FINISH {job.id} peak_smi_mib={peak['smi']} peak_torch_mib={torch_peak} wall_s={wall}")
        if max(peak["smi"], torch_peak) > self.vram_limit:
            self.stop(f"{job.id}_peak_vram_{max(peak['smi'], torch_peak)}MiB")
        if job.outputs and not job.done():
            self.stop(f"{job.id}_exit_0_without_outputs")

    def print_job(self, i: int, job: Job):
        state = "skip" if job.done() else ("blocked" if job.blocked else job.resource)
        acc = f"  [test access {job.access['n']}/{PLANNED_TEST_ACCESSES}: {job.access['kind']}]" if job.access else ""
        print(f"{i:<4} {state:<8} {job.id}{acc}")
        print(f"     {job.desc}")
        if job.blocked and not job.done():
            print(f"     (planned; {job.blocked})")
        print(f"     {job.shell()}")

    def run(self, stages: Sequence[Stage]) -> int:
        lockf = None
        if not self.dry:
            self.logs.mkdir(parents=True, exist_ok=True)
            lockf = open(self.logs / f"{self.phase}_queue.lock", "w")
            try:
                fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                print(f"another {self.phase} queue is running", file=sys.stderr)
                return 75
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(sig, self._on_signal)
        if not self.dry and self.no_retry and self.status_path.exists() and self.status_path.stat().st_size:
            if not self.resume_approved:
                self.status("REFUSED reason=previous_queue_start_exists (no automatic retry; pass --resume-approved "
                            "<deviation id> after user approval)")
                print(f"REFUSED: {rel(self.status_path)} shows an earlier {self.phase} start; Phase 7 is never "
                      "restarted automatically (pass --resume-approved <deviation id> after user approval)",
                      file=sys.stderr)
                return 2
            self.status(f"RESUME_APPROVED id={self.resume_approved} rerun_access={sorted(self.rerun_access)}")
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
        self.status(f"QUEUE_START pid={os.getpid()} commit={commit} reductions={','.join(self.ctx.reductions) or 'none'}")
        n = 0
        try:
            for stage_name, fn in stages:
                self.ctx.missing = []
                jobs = fn(self.ctx)
                missing = sorted(set(self.ctx.missing))
                self.status(f"STAGE {stage_name} jobs={len(jobs)}" + (f" missing_runs={len(missing)}" if missing else ""))
                if missing and not self.dry and not self.ctx.allow_partial:
                    self.stop("incomplete_runs:" + ";".join(m.replace(" ", "_") for m in missing))
                for job in jobs:
                    n += 1
                    if self.dry:
                        self.print_job(n, job)
                        continue
                    if job.blocked:
                        if self.ctx.allow_partial:
                            self.status(f"SKIP {job.id} blocked ({job.blocked})")
                            continue
                        self.stop(f"{job.id}_blocked")
                    if job.done():
                        self.status(f"SKIP {job.id} complete")
                        continue
                    self.current = job
                    if job.access and self.no_retry:
                        n_acc = int(job.access["n"])
                        if logged_access_numbers(self.test_access_log).get(n_acc) and n_acc not in self.rerun_access:
                            self.stop(f"{job.id}_access_{n_acc}_already_logged")
                    self.run_job(job)
                    self.current = None
        except Stop as exc:
            print(f"STOPPED: {exc}", file=sys.stderr)
            return 1
        self.status("QUEUE_DONE")
        return 0

    def _on_signal(self, signum, _frame):
        if self.child and self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(60)
            except subprocess.TimeoutExpired:
                self.child.kill()
        self.status(f"STOPPED reason=signal_{signal.Signals(signum).name}")
        self.record_failure(f"signal_{signal.Signals(signum).name}")
        sys.exit(130)


# -------------------------------------------------------------- helpers
def _report_point(path: Path, key: str = "chexbert_micro_f1_14") -> Optional[float]:
    res = load_json(path)
    try:
        return float(res["report"]["primary"]["u_zero"]["metrics"][key]["point"])
    except (TypeError, KeyError):
        return None


def _cls_point(path: Path, key: str = "macro_auroc_9") -> Optional[float]:
    res = load_json(path)
    try:
        return float(res["classification"]["uncalibrated"]["metrics"][key]["point"])
    except (TypeError, KeyError):
        return None


def choose(p50: float, p100: float) -> str:
    """A13: the higher value; ties go to the 100% checkpoint."""
    return "ckpt50" if p50 > p100 else "ckpt100"


def cmd_select_checkpoints(args) -> int:
    runs = discover_runs()
    out: Dict[str, object] = {"created_utc": utc(), "rule": {
        "generators": "higher val-selection-subset CheXbert micro-F1-14 (U-Zero, target_original labels); ties -> ckpt100 (A13)",
        "classifiers": "G1-cls / G4-cls: higher full-val macro-AUROC-9; ties -> ckpt100 (A13, D6)"},
        "val_subset": {"path": rel(VAL_SUBSET), "sha256": sha256_file(VAL_SUBSET) if VAL_SUBSET.exists() else None},
        "generators": {}, "classifiers": {}, "missing": []}
    for v in GENERATORS:
        for s in SEEDS:
            d = runs.get((v, s))
            pts = {ck: _report_point(EVAL_DIR / f"{sel_name(v, s, ck)}.json") for ck in CKPTS}
            if d is None or None in pts.values():
                out["missing"].append(f"{v} seed {s}")
                continue
            rec = load_json(d / "run_record.json") or {}
            ckinfo = {c["tag"]: c for c in rec.get("checkpoints", [])}
            ch = choose(pts["ckpt50"], pts["ckpt100"])
            out["generators"].setdefault(v, {})[str(s)] = {
                "chosen": ch, "chexbert_micro_f1_14": pts, "run_dir": rel(d),
                "checkpoint_path": ckinfo.get(ch, {}).get("path"), "checkpoint_sha256": ckinfo.get(ch, {}).get("sha256")}
            if v in MULTITASK:
                cp = {ck: _cls_point(EVAL_DIR / f"{v}-cls_seed{s}_{ck}.json") for ck in CKPTS}
                if None in cp.values():
                    out["missing"].append(f"{v}-cls seed {s}")
                    continue
                cc = choose(cp["ckpt50"], cp["ckpt100"])
                out["classifiers"].setdefault(f"{v}-cls", {})[str(s)] = {
                    "chosen": cc, "macro_auroc_9_full_val": cp, "run_dir": rel(d),
                    "params": rel(PARAMS_DIR / f"{v}-cls_seed{s}_{cc}.json"),
                    "checkpoint_path": ckinfo.get(cc, {}).get("path"),
                    "checkpoint_sha256": ckinfo.get(cc, {}).get("sha256")}
    out["complete"] = not out["missing"]
    if out["missing"] and not args.allow_partial:
        print(json.dumps({"missing": out["missing"]}), file=sys.stderr)
        return 2
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    n_gen = sum(len(x) for x in out["generators"].values())
    print(json.dumps({"selected_generators": n_gen, "missing": out["missing"], "out": rel(args.out)}))
    return 0


def cmd_select_rag(args) -> int:
    sel = load_json(SELECTION_JSON)
    s1 = SEEDS[0]
    ck = chosen(sel, "G1", s1)
    if ck is None:
        print("G1 seed 20261015 has no selected checkpoint", file=sys.stderr)
        return 2
    grid = [(int(k), c) for k, c in (x.split(":") for x in args.grid.split(","))]
    vals = []
    for k, c in grid:
        p = _report_point(EVAL_DIR / f"G5_top{k}_{c}_seed{s1}_valsel_{ck}.json")
        if p is None:
            print(f"missing evaluation for G5 top{k} {c}", file=sys.stderr)
            return 2
        vals.append({"top_k": k, "chunking": c, "chexbert_micro_f1_14": p})
    best = vals[0]
    for v in vals[1:]:            # strict improvement only: ties keep the earlier grid entry
        if v["chexbert_micro_f1_14"] > best["chexbert_micro_f1_14"]:
            best = v
    out = {"created_utc": utc(), "seed": s1, "g1_checkpoint": ck, "grid": vals,
           "chosen": {"top_k": best["top_k"], "chunking": best["chunking"]},
           "rule": "highest val-subset CheXbert micro-F1-14; ties -> earlier grid entry"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"chosen": out["chosen"], "out": rel(args.out)}))
    return 0


def cmd_merge(args) -> int:
    """Concatenate per-seed CSVs of one model (same columns, distinct seeds)."""
    import pandas as pd

    frames = [pd.read_csv(p) for p in args.inputs]
    cols = list(frames[0].columns)
    for f, p in zip(frames, args.inputs):
        if list(f.columns) != cols:
            raise SystemExit(f"{p}: columns differ from {args.inputs[0]}")
    df = pd.concat(frames, ignore_index=True)
    if df["model_id"].nunique() != 1:
        raise SystemExit("inputs mix model_ids")
    if df.groupby("seed")["study_id"].apply(lambda s: s.duplicated().any()).any():
        raise SystemExit("duplicate study_id within a seed")
    if len(df["seed"].unique()) != len(frames):
        raise SystemExit("inputs must hold one distinct seed each")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(json.dumps({"rows": int(len(df)), "seeds": sorted(int(s) for s in df["seed"].unique()), "out": rel(args.out)}))
    return 0


def cmd_mdd_summary(args) -> int:
    def pick(path):
        r = load_json(path)
        if r is None:
            return None
        keep = {k: r.get(k) for k in ("endpoint", "alpha", "power", "z_sum", "model_a", "model_b", "seeds", "val",
                                      "target", "test_accesses_logged_for_experiment_at_computation")}
        keep["source"] = rel(path)
        keep["source_sha256"] = sha256_file(path)
        keep["code"] = (r.get("record") or {}).get("code")
        return keep
    out = {"created_utc": utc(), "design": "DESIGN.md section 6", "primary": {
        "P-cls": pick(RESULTS / "mdd_pcls.json"), "P-rep": pick(RESULTS / "mdd_prep.json")},
        "planning": {p.stem: pick(p) for p in sorted((RESULTS / "mdd_planning").glob("*.json"))}}
    if out["primary"]["P-cls"] is None or out["primary"]["P-rep"] is None:
        print("primary MDD results missing", file=sys.stderr)
        return 2
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"out": rel(args.out), "P-cls_mdd_test": (out["primary"]["P-cls"]["target"] or {}).get(
        "mdd_target_conservative"), "P-rep_mdd_test": (out["primary"]["P-rep"]["target"] or {}).get(
        "mdd_target_conservative")}))
    return 0


# ------------------------------------------------------------ Phase 7 plan
def test_access_plan(rag: Optional[dict] = None) -> List[Dict[str, str]]:
    """DESIGN section 9.4 / P6(9): the planned Experiment 2 test accesses, in order.

    1 test feature cache; 3 C4-lab test label sets; 1 classification inference per
    classification row × seed (C1, C1-40, C2, C3, C4, C5, G1-cls, G4-cls; C1-512 dropped,
    A17); 1 generation per report row × seed (G1, G0b, G2, G3, G4, G2+inj, G5) plus G0a and
    EXT once each; 2 evaluations (P-cls + classification family; P-rep + report and external
    families)."""
    plan: List[Dict[str, str]] = []

    def add(kind, model, seed, what):
        plan.append({"n": str(len(plan) + 1), "kind": kind, "model": model, "seed": str(seed), "what": what})

    add("cache", "ViT/Q-Former", "-", "test feature cache (2,986 studies), separate directory (section 9.2)")
    for s in SEEDS:
        add("labels", "C4-lab", s, "C4-lab test labels at its val F1-max thresholds (injected prompts)")
    for row in (*CLS_ROWS, "G1-cls", "G4-cls"):
        for s in SEEDS:
            add("cls_inference", row, s, "test probabilities at the frozen checkpoint (cls-selected for G1/G4-cls)")
    g5 = f"G5 ({rag['chosen']['top_k']}, {rag['chosen']['chunking']})" if rag else "G5 (chosen RAG config)"
    for row in (*GENERATORS, "G2+inj", g5):
        for s in SEEDS:
            add("generation", row, s, "test generation at the selected checkpoint (P8 decoding)")
    add("generation", "G0a", "-", "released XRayGPT, P5 settings")
    add("generation", "EXT", "-", "LLaVA-Rad, P5 settings")
    add("evaluation", "P-cls + classification family", "all",
        "evaluate_predictions.py --split test --test-run (all classification rows in one evaluation)")
    add("evaluation", "P-rep + report + external families", "all",
        "evaluate_predictions.py --split test --test-run (all report rows in one evaluation)")
    return plan


# DESIGN section 9.4 + P6(9), fixed independently of the list above so that the check catches drift:
# 1 cache + 3 C4-lab label sets + 8 classification rows x 3 seeds + (7 report rows x 3 seeds + G0a + EXT)
# + 2 evaluations.
PLANNED_TEST_ACCESSES = 1 + 3 + 8 * 3 + (7 * 3 + 2) + 2      # = 53


def planned_count() -> int:
    return PLANNED_TEST_ACCESSES


def cmd_test_plan(args) -> int:
    plan = test_access_plan(load_json(RAG_JSON))
    want = planned_count()
    print("Experiment 2 Phase 7: planned test-access list (DESIGN section 9; printed only, nothing is run)")
    print(f"{'#':>3}  {'kind':<14} {'model':<36} {'seed':<9} what")
    for p in plan:
        print(f"{p['n']:>3}  {p['kind']:<14} {p['model']:<36} {p['seed']:<9} {p['what']}")
    by_kind: Dict[str, int] = {}
    for p in plan:
        by_kind[p["kind"]] = by_kind.get(p["kind"], 0) + 1
    log = REPO / "experiments" / "test_access_log.csv"
    logged = 0
    if log.exists() and log.stat().st_size:
        with open(log, newline="") as f:
            logged = sum(1 for r in csv.DictReader(f) if r.get("experiment") == "experiment2")
    print(f"\nplanned accesses: {len(plan)} (by kind: {json.dumps(by_kind)}); expected by formula: {want}")
    print(f"experiment2 accesses already in experiments/test_access_log.csv: {logged}")
    print("Not counted as accesses (no metric is computed; they only label text): CheXbert / RadGraph / GREEN "
          "scoring of the test generations and of the test reference text. GREEN runs on test for G1 and G0b "
          "(3 seeds each) only.")
    if args.json:
        Path(args.json).write_text(json.dumps({"planned": plan, "count": len(plan), "formula": want}, indent=1))
    if len(plan) != want:
        print("ERROR: plan length differs from the planned count", file=sys.stderr)
        return 1
    return 0


# Map of the analysis field written by xraybench.evaluate.guard_split_access to the plan's kinds.
ACCESS_KIND_OF_ANALYSIS = {"feature_cache": "cache", "generation": "generation", "evaluate": "evaluation",
                           "compare": "evaluation", "inference": "inference", "labels": "inference",
                           "cls_inference": "inference"}
G_ACCESS_JSON = E2 / "G_ACCESS.json"


def verify_test_accesses(log_path: Path, plan: List[Dict[str, str]]) -> Dict[str, object]:
    """Gate G-ACCESS (DESIGN section 9.5): compare the experiment2 rows of the access log with the plan.

    Passes only if the number of logged experiment2 accesses equals the planned count (P10(3)), the
    per-kind counts match (C4-lab label sets and classification rows are both ``inference``), every
    row is split=test with a reason and a unique access id. Reads log metadata only."""
    want_kind: Dict[str, int] = {}
    for p in plan:
        k = "inference" if p["kind"] in ("labels", "cls_inference") else p["kind"]
        want_kind[k] = want_kind.get(k, 0) + 1
    rows: List[Dict[str, str]] = []
    if Path(log_path).exists() and Path(log_path).stat().st_size:
        with open(log_path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("experiment") == "experiment2"]
    got_kind: Dict[str, int] = {}
    unknown = 0
    for r in rows:
        k = ACCESS_KIND_OF_ANALYSIS.get(r.get("analysis", ""))
        if k is None:
            unknown += 1
            continue
        got_kind[k] = got_kind.get(k, 0) + 1
    problems = []
    if len(rows) != len(plan):
        problems.append(f"logged {len(rows)} experiment2 accesses, planned {len(plan)}")
    if unknown:
        problems.append(f"{unknown} rows have an analysis outside {sorted(ACCESS_KIND_OF_ANALYSIS)}")
    if got_kind != want_kind:
        problems.append(f"per-kind counts differ: logged {got_kind}, planned {want_kind}")
    if any(r.get("split") != "test" for r in rows):
        problems.append("a row is not split=test")
    if any(not (r.get("reason") or "").strip() for r in rows):
        problems.append("a row has no reason")
    ids = [r.get("access_id") for r in rows]
    if len(set(ids)) != len(ids):
        problems.append("duplicate access ids")
    # Phase 7 executor: every planned access number appears exactly once in the reasons, with its kind
    import re

    pat = re.compile(r"planned access (\d+)/" + str(len(plan)) + r"\b")
    seen: Dict[int, int] = {}
    want_analysis = {"cache": {"feature_cache"}, "labels": {"inference"}, "cls_inference": {"cls_inference", "inference"},
                     "generation": {"generation"}, "evaluation": {"evaluate", "compare"}}
    for r in rows:
        m = pat.search(r.get("reason") or "")
        if not m:
            problems.append("a row's reason names no planned access number")
            continue
        n_ = int(m.group(1))
        seen[n_] = seen.get(n_, 0) + 1
        if not 1 <= n_ <= len(plan):
            problems.append(f"access number {n_} is outside the plan")
        elif r.get("analysis") not in want_analysis.get(plan[n_ - 1]["kind"], set()):
            problems.append(f"access {n_}: logged analysis {r.get('analysis')!r} does not match the planned kind "
                            f"{plan[n_ - 1]['kind']!r}")
    missing = [n_ for n_ in range(1, len(plan) + 1) if seen.get(n_, 0) == 0]
    repeated = sorted(n_ for n_, c in seen.items() if c > 1)
    if missing:
        problems.append(f"planned accesses not logged: {missing[:10]}")
    if repeated:
        problems.append(f"planned accesses logged more than once: {repeated[:10]}")
    return {"gate": "G-ACCESS", "passed": not problems, "planned": len(plan), "logged": len(rows),
            "planned_by_kind": want_kind, "logged_by_kind": got_kind, "problems": problems}


def cmd_g_access(args) -> int:
    """Write G_ACCESS.json after the Experiment 2 test evaluations. Refuses (writes nothing) unless the
    log matches the planned list; never overwrites an existing record."""
    plan = test_access_plan(load_json(RAG_JSON))
    if len(plan) != planned_count():
        print("ERROR: plan length differs from the planned count", file=sys.stderr)
        return 1
    rec = verify_test_accesses(Path(args.log), plan)
    out = Path(args.out)
    if not rec["passed"]:
        print(json.dumps({"passed": False, "problems": rec["problems"]}), file=sys.stderr)
        return 2
    if out.exists():
        print(f"{rel(out)} already exists; not overwritten", file=sys.stderr)
        return 3
    rec.update({"created_utc": utc(), "log": rel(args.log), "log_sha256": sha256_file(args.log),
                "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                         text=True).stdout.strip()})
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps({"passed": True, "planned": rec["planned"], "logged": rec["logged"], "out": rel(out)}))
    return 0


def cmd_freeze(args) -> int:
    """G-FREEZE (section 9.1): collect the analysis freeze record. Refuses if inputs are missing."""
    sel, rag, mdd = load_json(SELECTION_JSON), load_json(RAG_JSON), load_json(RESULTS / "mdd.json")
    missing = [n for n, x in (("phase5_selection.json", sel), ("g5_rag_selection.json", rag), ("mdd.json", mdd)) if x is None]
    if sel and not sel.get("complete"):
        missing.append("complete checkpoint selection")
    if missing:
        print(json.dumps({"missing": missing}), file=sys.stderr)
        return 2
    params = {}
    for row in (*CLS_ROWS, "G1-cls", "G4-cls"):
        p = PREDICTIONS / f"{row}_params_val.json"
        params[row] = {"path": rel(p), "sha256": sha256_file(p) if p.exists() else None}
    labels = {}
    for s in SEEDS:
        m = labels_dir(s) / "label_manifest.json"
        labels[str(s)] = {"path": rel(m), "sha256": sha256_file(m) if m.exists() else None}
    prompts = {p.name: sha256_file(p) for p in sorted((E2 / "prompts").glob("*.txt"))}
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    rec = {
        "created_utc": utc(), "experiment": "experiment2", "gate": "G-FREEZE",
        "code": {"commit": commit, "dirty": dirty},
        "design_sha256": sha256_file(E2 / "DESIGN.md"),
        "protocol_amendments_sha256": sha256_file(E2 / "PROTOCOL_AMENDMENTS.md"),
        "selected_checkpoints": {"generators": sel["generators"], "classifiers": sel["classifiers"]},
        "classifier_params": params, "c4lab_label_manifests": labels, "prompt_template_sha256": prompts,
        "decoding": {"trained": "greedy, max_new_tokens 160, stop ###/EOS, bf16 non-quantised modules, batch 40, "
                                "length bucketing, continuous loop (P3, P7, P8)",
                     "G0a": "greedy, 300 new tokens (P5)", "EXT": "greedy, 256 new tokens, batch 1 (P5)"},
        "rag": {**rag["chosen"], "selection": rel(RAG_JSON), "selection_sha256": sha256_file(RAG_JSON)},
        "mdd": {"path": rel(RESULTS / "mdd.json"), "sha256": sha256_file(RESULTS / "mdd.json")},
        "scorers": {"chexbert": "StanfordAIMI/RRG_scorers@6646433b chexbert.pth sha256 6550703c…",
                    "radgraph": "radgraph==0.1.18, model radgraph (RRG_scorers@6646433b, radgraph.tar.gz sha256 "
                                "7808499d…), reward partial (primary), simple/complete reported",
                    "green": "StanfordAIMI/GREEN-RadLlama2-7b@832389d5 (precision: user decision before Phase 7)"},
        "reductions": list(args.reductions),
        "planned_test_accesses": test_access_plan(rag), "planned_test_access_count": planned_count(),
    }
    Path(args.out_json).write_text(json.dumps(rec, indent=1))
    lines = ["# Experiment 2: analysis freeze record (G-FREEZE, DESIGN.md section 9.1)", "",
             f"Written {rec['created_utc']} by `scripts/exp2_pipeline.py freeze` at commit `{commit[:10]}`"
             f"{' (dirty tree)' if dirty else ''}. The JSON copy `ANALYSIS_FREEZE.json` is authoritative.", "",
             f"- DESIGN.md SHA-256 `{rec['design_sha256']}`; PROTOCOL_AMENDMENTS.md SHA-256 "
             f"`{rec['protocol_amendments_sha256']}`",
             f"- MDD record `{rec['mdd']['path']}` SHA-256 `{rec['mdd']['sha256']}`",
             f"- G5 RAG configuration: top-k {rag['chosen']['top_k']}, {rag['chosen']['chunking']}",
             f"- Reductions applied: {', '.join(args.reductions) or 'none'}",
             f"- Planned test accesses: {rec['planned_test_access_count']} (list in the JSON)", "",
             "## Selected checkpoints", "", "| Row | Seed | Checkpoint | SHA-256 |", "|---|---|---|---|"]
    for kind in ("generators", "classifiers"):
        for row, per in sel[kind].items():
            for s, e in sorted(per.items()):
                lines.append(f"| {row} | {s} | {e['chosen']} | `{(e.get('checkpoint_sha256') or '')[:16]}…` |")
    Path(args.out_md).write_text("\n".join(lines) + "\n")
    print(json.dumps({"out_json": rel(args.out_json), "out_md": rel(args.out_md),
                      "next": "review, then git add these two files and results/experiment2/mdd.json and commit "
                              "before any test access"}))
    return 0


# ================================================================ Phase 7 (test, once)
# Executes exactly the 53 planned test accesses of ANALYSIS_FREEZE.json (DESIGN section 9; P6(9), P10(3)).
# * Every test job passes --test-run --reason "Exp2 Phase 7 planned access k/53 ..." through the xraybench
#   guard, which appends one row to experiments/test_access_log.csv; scoring of already-generated test text
#   (CheXbert / RadGraph / GREEN) and labelling of the test reference text are not accesses (P10(3)).
# * Before anything runs: the executor's access list must equal the frozen list entry by entry (n, kind,
#   model, seed), the frozen files must still have their frozen sha256, the log must hold no experiment2
#   row, the tracked tree must be clean and the val preflight (phase7_preflight) must have passed with
#   the same code.
# * No automatic retry: the first failure stops the queue and writes runs/scoring/test/phase7_failure.json;
#   a second start is refused without --resume-approved <deviation id>, and a logged access is never
#   repeated unless --rerun-access <n> names it (DESIGN 9.6: documented bug, deviation, user approval).
TEST_ACCESS_LOG = REPO / "experiments" / "test_access_log.csv"
FREEZE_JSON = E2 / "ANALYSIS_FREEZE.json"
TEST_DIR = SCORING / "test"
TEST_GEN_DIR = RUNS / "generations_test"
TEST_PRED_DIR = RUNS / "test_predictions"
TEST_LAB_DIR = TEST_DIR / "chexbert"
TEST_RG_DIR = TEST_DIR / "radgraph"
TEST_GREEN_DIR = TEST_DIR / "green"
TEST_MERGED_DIR = TEST_DIR / "merged"
TEST_EVAL_DIR = TEST_DIR / "eval"
P7_FAILURE = TEST_DIR / "phase7_failure.json"
P7_PRECHECK = TEST_DIR / "precheck.json"
PREFLIGHT_DIR = SCORING / "preflight"
PREFLIGHT_JSON = PREFLIGHT_DIR / "PREFLIGHT.json"
SCORER_CACHE = E2 / "scorer_cache"
CLS_SPEC_TEST, REP_SPEC_TEST = TEST_DIR / "spec_cls_test.json", TEST_DIR / "spec_report_test.json"
CLS_RESULT_TEST = TEST_EVAL_DIR / "P-cls_classification_family_test.json"
REP_RESULT_TEST = TEST_EVAL_DIR / "P-rep_report_external_families_test.json"
TEST_CACHE_DIR = (REPO / "data" / "cache" / "exp2_visual_test" / "exp2vis_ed6a787cd3bd_blip2_eval_224_fp16"
                  / "test__vit")
N_TEST_STUDIES = 2986
REASON_FMT = "Exp2 Phase 7 planned access {n}/" + str(PLANNED_TEST_ACCESSES)
CLS_RUN_DIRS = {"C1": "c1_densenet121_224_seed{s}", "C1-40": "c1_40_densenet121_224_seed{s}",
                "C2": "c2_convnext_tiny_224_seed{s}", "C3": "c3_seed{s}", "C4": "c4_seed{s}", "C5": "c5_seed{s}"}
CLS_KIND = {"C1": "cnn", "C1-40": "cnn", "C2": "cnn", "C3": "cached", "C4": "cached", "C5": "cached",
            "G1-cls": "gcls", "G4-cls": "gcls"}
CLS_ENV = {"cnn": "base", "cached": "xrb-llm", "gcls": "xrb-llm"}
ANALYSIS_IDS = ("P-cls + classification family", "P-rep + report + external families")
CODE_GLOBS = ("scripts/*.py", "scripts/*.sh", "xraybench/*.py")
FAMILY_ISOLATES = {
    "G1-cls - C2": "full system vs a modern CNN", "G4-cls - C4": "multitask LM supervision of llama_proj",
    "G1-cls - G4-cls": "LoRA, indirect effect", "C4 - C3": "projection trainability", "C5 - C4": "Q-Former trainability",
    "C4 - C1-40": "frozen foundation features + projection vs CNN, matched data",
    "G1 - G2": "label injection, training matched", "G1 - G3": "image tokens, given the same labels",
    "G1 - G4": "LoRA", "G5 - G1": "RAG", "G2+inj - G2": "legacy zero-shot injection"}


def logged_access_numbers(log_path: Path = TEST_ACCESS_LOG) -> Dict[int, int]:
    """{planned access number: experiment2 log rows whose reason names it} (log metadata only)."""
    import re

    out: Dict[int, int] = {}
    if not Path(log_path).exists() or not Path(log_path).stat().st_size:
        return out
    pat = re.compile(r"planned access (\d+)/" + str(PLANNED_TEST_ACCESSES) + r"\b")
    with open(log_path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("experiment") != "experiment2":
                continue
            m = pat.search(r.get("reason") or "")
            if m:
                out[int(m.group(1))] = out.get(int(m.group(1)), 0) + 1
    return out


def experiment2_log_rows(log_path: Path = TEST_ACCESS_LOG) -> int:
    if not Path(log_path).exists() or not Path(log_path).stat().st_size:
        return 0
    with open(log_path, newline="") as f:
        return sum(1 for r in csv.DictReader(f) if r.get("experiment") == "experiment2")


def code_fingerprint() -> Dict[str, str]:
    files = sorted({p for g in CODE_GLOBS for p in REPO.glob(g)})
    return {rel(p): sha256_file(p) for p in files}


def _freeze() -> dict:
    fz = load_json(FREEZE_JSON)
    if fz is None:
        raise SystemExit(f"{rel(FREEZE_JSON)} missing (G-FREEZE)")
    return fz


def _gen_entry(fz: dict, v: str, s: int) -> dict:
    return fz["selected_checkpoints"]["generators"][v][str(s)]


def _rag_label(fz: dict) -> str:
    return f"G5 ({fz['rag']['top_k']}, {fz['rag']['chunking']})"


def _reason(acc: Dict[str, str]) -> str:
    seed = "" if acc["seed"] in ("-", "all") else f" seed {acc['seed']}"
    return f"{REASON_FMT.format(n=acc['n'])}: {acc['kind']} {acc['model']}{seed}"


class _AccessCounter:
    def __init__(self):
        self.n = 0

    def next(self, kind: str, model: str, seed) -> Dict[str, str]:
        self.n += 1
        return {"n": str(self.n), "kind": kind, "model": model, "seed": str(seed)}


def _test_gen_name(v: str, s, ck: Optional[str], fz: dict) -> str:
    if v in ("G0a", "EXT"):
        return f"{v}_test"
    if v == "G5":
        return f"G5_top{fz['rag']['top_k']}_{fz['rag']['chunking']}_seed{s}_test_{ck}"
    return f"{v.replace('+', '')}_seed{s}_test_{ck}"


def phase7_generation_sets(fz: dict) -> List[Dict[str, object]]:
    """The 23 report generation sets of the freeze, in planned order (row, seed, name, model_id)."""
    out = []
    for v in (*GENERATORS, "G2+inj", "G5"):
        base = {"G2+inj": "G2", "G5": "G1"}.get(v, v)
        for s in SEEDS:
            ck = _gen_entry(fz, base, s)["chosen"]
            mid = f"G5_top{fz['rag']['top_k']}_{fz['rag']['chunking']}" if v == "G5" else v
            out.append({"row": v, "seed": s, "base": base, "ckpt": ck, "name": _test_gen_name(v, s, ck, fz),
                        "model_id": mid})
    for v in ("G0a", "EXT"):
        out.append({"row": v, "seed": 0, "base": None, "ckpt": None, "name": _test_gen_name(v, "-", None, fz),
                    "model_id": v})
    return out


def stage_7_access_jobs(ctx: Ctx) -> List[Job]:
    """Planned accesses 1-51: test feature cache, C4-lab test labels, classifier test inference, generation."""
    fz = _freeze()
    acc = _AccessCounter()
    jobs: List[Job] = []
    a = acc.next("cache", "ViT/Q-Former", "-")
    jobs.append(Job("p7_cache_test", "gpu", "xrb-llm",
                    ["scripts/cache_visual_features.py", "--split", "test", "--kinds", "qformer", "vit",
                     "--test-run", "--reason", _reason(a)],
                    [TEST_CACHE_DIR / "meta.json"], "test feature cache: Q-Former outputs + ViT tokens of the 2,986 "
                    "test studies in the separate test root (section 9.2); one access", require_finished=True,
                    done_key="complete", access=a))
    for s in SEEDS:
        a = acc.next("labels", "C4-lab", s)
        out = RUNS / f"c4lab_labels_seed{s}_test"
        jobs.append(Job(f"p7_c4lab_labels_seed{s}", "gpu", "xrb-llm",
                        ["scripts/train_cached_classifier.py", "predict-labels", "--run", rel(RUNS / f"c4lab_seed{s}_full"),
                         "--labels-dir", rel(labels_dir(s)), "--out-dir", rel(out), "--seed", str(s),
                         "--expect-manifest-sha256", fz["c4lab_label_manifests"][str(s)]["sha256"],
                         "--split", "test", "--test-run", "--reason", _reason(a)],
                        [out / "label_manifest.json"], f"C4-lab seed {s}: test labels at its frozen val F1-max "
                        "thresholds (injected prompts, G5 retrieval)", require_finished=True, access=a))
    for row in (*CLS_ROWS, "G1-cls", "G4-cls"):
        for s in SEEDS:
            a = acc.next("cls_inference", row, s)
            kind = CLS_KIND[row]
            out = TEST_PRED_DIR / f"{row}_seed{s}_test.csv"
            argv = ["scripts/classifier_inference.py", "--kind", kind, "--model-id", row, "--expect-seed", str(s)]
            if kind == "gcls":
                e = fz["selected_checkpoints"]["classifiers"][row][str(s)]
                argv += ["--run-dir", e["run_dir"], "--checkpoint", e["chosen"],
                         "--expect-checkpoint-sha256", e["checkpoint_sha256"]]
            else:
                argv += ["--run-dir", rel(RUNS / CLS_RUN_DIRS[row].format(s=s))]
            argv += ["--split", "test", "--test-run", "--reason", _reason(a), "--out", rel(out)]
            jobs.append(Job(f"p7_cls_{row}_seed{s}", "gpu", CLS_ENV[kind], argv,
                            [Path(str(out) + ".json"), out], f"{row} seed {s}: test probabilities at the frozen "
                            "checkpoint", require_finished=True, access=a))
    rag_model = _rag_label(fz)
    for g in phase7_generation_sets(fz):
        v, s = g["row"], g["seed"]
        a = acc.next("generation", rag_model if v == "G5" else v, s if v not in ("G0a", "EXT") else "-")
        if v in ("G0a", "EXT"):
            ga = ["--source", v.lower()]
        else:
            e = _gen_entry(fz, g["base"], s)
            ga = ["--source", "trained", "--run-dir", e["run_dir"], "--checkpoint", g["ckpt"]]
            if v in ("G2+inj", "G5"):
                ga += ["--inference-variant", v]
            if v in INJECTED or v in ("G2+inj", "G5"):
                ga += ["--labels-dir", rel(RUNS / f"c4lab_labels_seed{s}_test")]
            if v == "G5":
                ga += ["--batch-size", str(G5_BATCH), "--rag-top-k", str(fz["rag"]["top_k"]),
                       "--rag-chunking", fz["rag"]["chunking"]]
        ga = [GEN, *ga, "--split", "test", "--full-split", "--test-run", "--reason", _reason(a),
              "--out-dir", rel(TEST_GEN_DIR), "--name", g["name"]]
        jobs.append(Job(f"p7_gen_{g['name']}", "gpu", "xrb-llm", ga,
                        [TEST_GEN_DIR / f"{g['name']}.json", TEST_GEN_DIR / f"{g['name']}.csv"],
                        f"{v} {'seed ' + str(s) if s else ''} test generation ({'P5' if v in ('G0a', 'EXT') else 'P8'} "
                        "decoding)", require_finished=True, access=a))
    return jobs


def stage_7_scoring(ctx: Ctx) -> List[Job]:
    """Scoring of the test text (not accesses, P10(3)): CheXbert labels of the two reference columns and of
    every generation set, RadGraph F1 (reference annotations on the CPU first, as in Phase 6), GREEN 4-bit
    for the primary pair (G1, G0b x 3 seeds; P10(2))."""
    fz = _freeze()
    sets = phase7_generation_sets(fz)
    lab_cache = TEST_LAB_DIR / "chexbert_cache_test.npz"
    rg_cache = SCORER_CACHE / "radgraph_radgraph_annotations_test.json.gz"
    jobs: List[Job] = []
    for col in ("target_original", "report_target"):
        out = TEST_LAB_DIR / f"ref_{col}_test.csv"
        jobs.append(Job(f"p7_chexbert_ref_{col}", "gpu", "xraygpt",
                        [EVAL, "chexbert-label", "--manifest-column", col, "--split", "test", "--out", rel(out),
                         "--cache", rel(lab_cache), "--device", "cuda"], [out],
                        f"CheXbert labels of the test {col} ({'primary' if col == 'target_original' else 'sensitivity'} "
                        "reference)"))
    for g in sets:
        out = TEST_LAB_DIR / f"{g['name']}.csv"
        jobs.append(Job(f"p7_chexbert_{g['name']}", "gpu", "xraygpt",
                        [EVAL, "chexbert-label", "--predictions", rel(TEST_GEN_DIR / f"{g['name']}.csv"), "--out", rel(out),
                         "--cache", rel(lab_cache), "--device", "cuda"], [out], f"CheXbert labels of {g['name']}"))
    out = TEST_RG_DIR / "ref_report_target_test.annotate.json"
    jobs.append(Job("p7_radgraph_ref_report_target", "cpu", "xrb-radgraph",
                    [EVAL, "radgraph-annotate", "--manifest-column", "report_target", "--split", "test", "--out", rel(out),
                     "--cache", rel(rg_cache), "--device", "cpu"], [out],
                    "RadGraph annotations of the test reference report_target (CPU)", require_finished=True,
                    extra_env={"OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}))
    for g in sets:
        out = TEST_RG_DIR / f"{g['name']}.csv"
        jobs.append(Job(f"p7_radgraph_{g['name']}", "gpu", "xrb-radgraph",
                        [EVAL, "radgraph-score", "--predictions", rel(TEST_GEN_DIR / f"{g['name']}.csv"), "--split",
                         "test", "--reference-column", "report_target", "--cache", rel(rg_cache), "--out", rel(out),
                         "--device", "cuda"], [out], f"RadGraph F1 (partial primary) of {g['name']} vs report_target"))
    for g in sets:                       # B2: GREEN on the pre-registered patient-level test subset
        if g["row"] not in ("G1", "G0b"):
            continue
        inp = TEST_GREEN_DIR / "input" / f"{g['name']}_greensub.csv"
        jobs.append(Job(f"p7_greeninput_{g['name']}", "cpu", "self",
                        [SELF, "filter-rows", "--study-list", rel(GREEN_SUBSET_CSV), "--checksums", rel(GREEN_SUBSET_SHA),
                         "--out", rel(inp), rel(TEST_GEN_DIR / f"{g['name']}.csv")], [inp],
                        f"{g['name']}: rows of the GREEN test subset (B2; sha256-verified study list)"))
        out = TEST_GREEN_DIR / f"{g['name']}_greensub.csv"
        jobs.append(Job(f"p7_green_{g['name']}", "gpu", "xrb-llm",
                        [EVAL, "green-score", "--predictions", rel(inp), "--split", "test",
                         "--reference-column", "report_target", "--precision", "4bit",
                         "--cache", rel(SCORER_CACHE / "green_4bit_completions_test.json.gz"), "--out", rel(out)],
                        [out], f"GREEN (4-bit NF4, P10) of {g['name']} vs report_target on the B2 test subset"))
    return jobs


def _test_rows_report(fz: dict) -> Dict[str, List[Dict[str, object]]]:
    rows: Dict[str, List[Dict[str, object]]] = {}
    for g in phase7_generation_sets(fz):
        rows.setdefault(g["row"], []).append(g)
    return rows


def stage_7_merge(ctx: Ctx) -> List[Job]:
    fz = _freeze()
    jobs: List[Job] = []
    for row in (*CLS_ROWS, "G1-cls", "G4-cls"):
        out = TEST_MERGED_DIR / f"{row}_test_seeds3.csv"
        jobs.append(Job(f"p7_merge_cls_{row}", "cpu", "self",
                        [SELF, "merge", "--out", rel(out), *[rel(TEST_PRED_DIR / f"{row}_seed{s}_test.csv") for s in SEEDS]],
                        [out], f"merge {row} test predictions (3 seeds)"))
    for row, sets in _test_rows_report(fz).items():
        if len(sets) == 1:
            continue
        tag = row.replace("+", "")
        kinds = [("chexbert", TEST_LAB_DIR, ""), ("radgraph", TEST_RG_DIR, "")] + (
            [("green", TEST_GREEN_DIR, "_greensub")] if row in ("G1", "G0b") else [])
        for kind, d, sfx in kinds:
            out = TEST_MERGED_DIR / f"{tag}_test{sfx}_seeds3_{kind}.csv"
            jobs.append(Job(f"p7_merge_{kind}_{tag}", "cpu", "self",
                            [SELF, "merge", "--out", rel(out), *[rel(d / f"{g['name']}{sfx}.csv") for g in sets]], [out],
                            f"merge {kind} of {row} (3 seeds{', GREEN subset' if sfx else ''})"))
    return jobs


def stage_7_evaluation(ctx: Ctx) -> List[Job]:
    """Planned accesses 52 and 53: the two frozen analyses, each one guarded `analysis` call."""
    jobs = []
    for i, (spec, out, aid) in enumerate(((CLS_SPEC_TEST, CLS_RESULT_TEST, ANALYSIS_IDS[0]),
                                          (REP_SPEC_TEST, REP_RESULT_TEST, ANALYSIS_IDS[1]))):
        a = {"n": str(PLANNED_TEST_ACCESSES - 1 + i), "kind": "evaluation", "model": aid, "seed": "all"}
        jobs.append(Job(f"p7_analysis_{'cls' if i == 0 else 'report'}", "cpu", "base",
                        [EVAL, "analysis", "--spec", rel(spec), "--split", "test", "--test-run", "--reason", _reason(a),
                         "--out", rel(out)], [out], f"{aid}: every row, the co-primary, the Holm families and the "
                        "prespecified sensitivity analyses in one evaluation (section 9.4)", access=a))
    return jobs


def stage_7_gaccess(ctx: Ctx) -> List[Job]:
    return [Job("p7_g_access", "cpu", "self", [SELF, "g-access"], [G_ACCESS_JSON],
                "gate G-ACCESS: the access log equals the 53 planned accesses; writes G_ACCESS.json (section 9.5)")]


def phase7_all_jobs(ctx: Ctx) -> List[Job]:
    return [j for _, fn in PHASES_P7_TEST for j in fn(ctx)]


def executor_access_list(jobs: Sequence[Job]) -> List[Dict[str, str]]:
    return [dict(j.access) for j in jobs if j.access]


def compare_access_lists(executor: Sequence[Mapping[str, str]], frozen: Sequence[Mapping[str, str]]) -> List[str]:
    """Entry-by-entry equality on (n, kind, model, seed); returns the differences (empty = equal)."""
    keys = ("n", "kind", "model", "seed")
    problems = []
    if len(executor) != len(frozen):
        problems.append(f"executor has {len(executor)} accesses, the freeze {len(frozen)}")
    for i, (e, f) in enumerate(zip(executor, frozen)):
        de = {k: str(e.get(k)) for k in keys}
        df = {k: str(f.get(k)) for k in keys}
        if de != df:
            problems.append(f"entry {i + 1}: executor {de} != frozen {df}")
    return problems


def kind_counts(entries: Sequence[Mapping[str, str]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for e in entries:
        out[e["kind"]] = out.get(e["kind"], 0) + 1
    return out


def freeze_file_checks(fz: dict, *, hash_checkpoints: bool = True) -> Tuple[Dict[str, object], List[str]]:
    """Every file the freeze hashes must still have its frozen sha256."""
    problems: List[str] = []
    checks: Dict[str, object] = {}

    def chk(name, path, want):
        p = REPO / path if not Path(path).is_absolute() else Path(path)
        got = sha256_file(p) if p.exists() else None
        checks[name] = got == want
        if got != want:
            problems.append(f"{name}: sha256 {'missing' if got is None else got[:12]} != frozen {str(want)[:12]}")

    chk("DESIGN.md", "experiments/experiment2/DESIGN.md", fz["design_sha256"])
    chk("PROTOCOL_AMENDMENTS.md", "experiments/experiment2/PROTOCOL_AMENDMENTS.md", fz["protocol_amendments_sha256"])
    chk("mdd.json", fz["mdd"]["path"], fz["mdd"]["sha256"])
    chk("g5_rag_selection.json", fz["rag"]["selection"], fz["rag"]["selection_sha256"])
    for row, e in fz["classifier_params"].items():
        chk(f"params {row}", e["path"], e["sha256"])
    for s, e in fz["c4lab_label_manifests"].items():
        chk(f"C4-lab label manifest {s}", e["path"], e["sha256"])
    for name, sha in fz["prompt_template_sha256"].items():
        chk(f"prompt {name}", f"experiments/experiment2/prompts/{name}", sha)
    if hash_checkpoints:
        for kind in ("generators", "classifiers"):
            for row, per in fz["selected_checkpoints"][kind].items():
                for s, e in per.items():
                    chk(f"checkpoint {row} {s}", e["checkpoint_path"], e["checkpoint_sha256"])
    return checks, problems


def phase7_precheck(ctx: Ctx, *, require_preflight: bool = True, log_path: Path = TEST_ACCESS_LOG,
                    hash_checkpoints: bool = True) -> Dict[str, object]:
    """All conditions that must hold before the first Phase 7 test access (refuse otherwise)."""
    fz = _freeze()
    problems: List[str] = []
    jobs = phase7_all_jobs(ctx)
    exec_list = executor_access_list(jobs)
    frozen = fz["planned_test_accesses"]
    diff = compare_access_lists(exec_list, frozen)
    problems += diff
    plan_now = test_access_plan(load_json(RAG_JSON))
    if [dict(p) for p in plan_now] != [dict(p) for p in frozen]:
        problems.append("test_access_plan() no longer reproduces the frozen list")
    if len(frozen) != PLANNED_TEST_ACCESSES or fz.get("planned_test_access_count") != PLANNED_TEST_ACCESSES:
        problems.append(f"frozen list length {len(frozen)} != {PLANNED_TEST_ACCESSES}")
    checks, p2 = freeze_file_checks(fz, hash_checkpoints=hash_checkpoints)
    problems += p2
    for s in SEEDS:   # cross-check: the C4-lab test labels come from the run the frozen manifest names
        man = load_json(labels_dir(s) / "label_manifest.json") or {}
        if (man.get("sources", {}).get("full", {}).get("run_id")) != f"c4lab_seed{s}_full":
            problems.append(f"C4-lab label manifest {s} does not name run c4lab_seed{s}_full")
    for g in phase7_generation_sets(fz):
        if g["base"]:
            e = _gen_entry(fz, g["base"], g["seed"])
            rec = load_json(REPO / e["run_dir"] / "run_record.json") or {}
            cks = {c["tag"]: c for c in rec.get("checkpoints", [])}
            if cks.get(g["ckpt"], {}).get("sha256") != e["checkpoint_sha256"]:
                problems.append(f"{g['name']}: run record checkpoint sha256 differs from the freeze")
    gs = load_json(GREEN_SUBSET_SUMMARY) or {}         # B2: the GREEN subset is fixed and unchanged
    if not GREEN_SUBSET_CSV.exists() or not GREEN_SUBSET_SHA.exists() or \
            sha256_file(GREEN_SUBSET_CSV) != GREEN_SUBSET_SHA.read_text().split()[0] or \
            gs.get("csv_sha256") != sha256_file(GREEN_SUBSET_CSV):
        problems.append("B2 GREEN test subset missing or its sha256 differs from the recorded value")
    n_logged = experiment2_log_rows(log_path)
    if n_logged and not ctx.resume_approved:
        problems.append(f"the test access log already holds {n_logged} experiment2 rows")
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        problems.append("tracked files are modified (commit first: the access log records the commit)")
    pre = load_json(PREFLIGHT_JSON)
    fp = code_fingerprint()
    if require_preflight:
        if not pre or not pre.get("passed"):
            problems.append(f"{rel(PREFLIGHT_JSON)} missing or not passed (run --phase phase7_preflight)")
        elif pre.get("code_fingerprint") != fp:
            changed = sorted(k for k in set(fp) | set(pre.get("code_fingerprint", {}))
                             if fp.get(k) != pre.get("code_fingerprint", {}).get(k))
            problems.append(f"code changed since the preflight: {changed[:6]}")
    return {"created_utc": utc(), "passed": not problems, "problems": problems,
            "planned": len(frozen), "executor": len(exec_list), "executor_by_kind": kind_counts(exec_list),
            "frozen_by_kind": kind_counts(frozen), "access_lists_equal": not diff, "freeze_file_checks": checks,
            "experiment2_rows_in_log": n_logged, "commit": subprocess.run(
                ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "preflight": {k: (pre or {}).get(k) for k in ("passed", "created_utc", "commit")}}


# ---------------------------------------------------------------- analysis specs (paths + frozen values)
def _mdd_target(mdd: dict, key: Optional[str]) -> Optional[float]:
    if key is None:
        return None
    try:
        e = mdd["primary"][key] if key in ("P-cls", "P-rep") else mdd["planning"][key]
        return float(e["target"]["mdd_target_conservative"])
    except (KeyError, TypeError):
        return None


def _cls_contrasts(mdd: dict) -> List[Dict[str, object]]:
    out = []
    for first, second in CLS_FAMILY:
        cid = f"{first} - {second}"
        out.append({"id": cid, "a": second, "b": first, "isolates": FAMILY_ISOLATES.get(cid),
                    "component": None if cid == "G1-cls - C2" else FAMILY_ISOLATES.get(cid),
                    "mdd": _mdd_target(mdd, f"cls_{first}_minus_{second}")})
    return out


def build_specs(split: str, fz: dict) -> Tuple[dict, dict]:
    """The two analysis specs. ``split='test'``: the Phase 7 inputs; ``'val'``: the same analyses on the
    frozen val outputs (preflight; report rows on the val selection subset, no GREEN, no external rows)."""
    mdd = load_json(REPO / fz["mdd"]["path"]) or {}
    test = split == "test"
    cls_rows = {}
    for row in (*CLS_ROWS, "G1-cls", "G4-cls"):
        pred = TEST_MERGED_DIR / f"{row}_test_seeds3.csv" if test else PREDICTIONS / f"{row}_val_seeds3.csv"
        cls_rows[row] = {"predictions": rel(pred), "params": fz["classifier_params"][row]["path"],
                         "params_sha256": fz["classifier_params"][row]["sha256"], "seeds": list(SEEDS)}
    cls = {"spec_version": 1, "kind": "classification", "split": split, "analysis_id": ANALYSIS_IDS[0],
           "rows": cls_rows,
           "primary": {"id": "P-cls", "a": "C1", "b": "G1-cls", "endpoint": "macro_auroc_9", "alpha": PRIMARY_ALPHA,
                       "mdd": _mdd_target(mdd, "P-cls")},
           "primary_sensitivity_contrasts": [{"id": "G1-cls - C1-40", "a": "C1-40", "b": "G1-cls",
                                              "note": "prespecified data-matched sensitivity of P-cls (not a "
                                                      "separate hypothesis)"}],
           "family_name": "classification", "contrasts": _cls_contrasts(mdd),
           "s2b": {"characterisation": "experiments/experiment1/label_audit/all_blank_characterisation.csv",
                   "keep_category": "a_normal"}}
    if test:
        cls["s1"] = {"radiologist_labels": "data/mimic-cxr-jpg-meta/mimic-cxr-2.1.0-test-set-labeled.csv",
                     "rename": {"Airspace Opacity": "Lung Opacity"}, "exclude_studies": [57554917, 58286219],
                     "min_positives": 30}
    rep_rows: Dict[str, dict] = {}
    if test:
        for row, sets in _test_rows_report(fz).items():
            tag = row.replace("+", "")
            if len(sets) == 1:
                g = sets[0]
                rep_rows[row] = {"labels": rel(TEST_LAB_DIR / f"{g['name']}.csv"),
                                 "radgraph": rel(TEST_RG_DIR / f"{g['name']}.csv"), "model_id": g["model_id"],
                                 "seeds": [0]}
            else:
                r = {"labels": rel(TEST_MERGED_DIR / f"{tag}_test_seeds3_chexbert.csv"),
                     "radgraph": rel(TEST_MERGED_DIR / f"{tag}_test_seeds3_radgraph.csv"),
                     "model_id": sets[0]["model_id"], "seeds": list(SEEDS)}
                rep_rows[row] = r
    else:
        for row, sets in _test_rows_report(fz).items():
            if len(sets) == 1:
                continue
            tag = row.replace("+", "")
            rep_rows[row] = {"labels": rel(MERGED_DIR / f"{tag}_valsel_seeds3_chexbert.csv"),
                             "radgraph": rel(MERGED_DIR / f"{tag}_valsel_seeds3_radgraph.csv"),
                             "model_id": sets[0]["model_id"], "seeds": list(SEEDS)}
    rep_fam = []
    for first, second in REPORT_FAMILY:
        cid = f"{first} - {second}"
        key = f"report_{first.replace('+', '')}_minus_{second.replace('+', '')}"
        rep_fam.append({"id": cid, "a": second, "b": first, "isolates": FAMILY_ISOLATES.get(cid),
                        "component": FAMILY_ISOLATES.get(cid), "mdd": _mdd_target(mdd, key)})
    families = {"report": rep_fam}
    if test:
        families["external"] = [{"id": "G1 - G0a", "a": "G0a", "b": "G1"}, {"id": "G1 - EXT", "a": "EXT", "b": "G1"}]
    rep = {"spec_version": 1, "kind": "report", "split": split, "analysis_id": ANALYSIS_IDS[1], "rows": rep_rows,
           "ref_labels": rel(TEST_LAB_DIR / "ref_target_original_test.csv") if test else rel(REF_PRIMARY),
           "ref_labels_sensitivity": {"report_target": rel(TEST_LAB_DIR / "ref_report_target_test.csv")
                                      if test else rel(REF_SENS)},
           "primary": {"id": "P-rep", "a": "G0b", "b": "G1", "endpoint": "chexbert_micro_f1_14",
                       "alpha": PRIMARY_ALPHA, "mdd": _mdd_target(mdd, "P-rep")},
           "families": families, "credit_families": ["report"],
           "joint_with": {"results": rel(CLS_RESULT_TEST if test else PREFLIGHT_DIR / "analysis_cls_val.json"),
                          "analysis_id": ANALYSIS_IDS[0]}}
    if test:
        rep["green_subset"] = {
            "decision": "B2 (BUDGET_LOG.md, 2026-10-23; supersedes B1)", "study_list": rel(GREEN_SUBSET_CSV),
            "checksums": rel(GREEN_SUBSET_SHA), "rows": {
                r: rel(TEST_MERGED_DIR / f"{r}_test_greensub_seeds3_green.csv") for r in ("G1", "G0b")},
            "note": "GREEN only, on a pre-registered patient-level test subset; patient bootstrap within the "
                    "subset; every other metric on the full test set"}
    if not test:
        rep["study_list"] = rel(VAL_SUBSET)
        rep["note"] = "preflight on the val selection subset (no GREEN on val, external rows have no val metric)"
    return cls, rep


def cmd_phase7_spec(args) -> int:
    fz = _freeze()
    cls, rep = build_specs(args.split, fz)
    for spec, path in ((cls, Path(args.out_cls)), (rep, Path(args.out_report))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(spec, indent=1))
    print(json.dumps({"split": args.split, "cls_spec": rel(args.out_cls), "report_spec": rel(args.out_report)}))
    return 0


# ---------------------------------------------------------------- preflight (val only; no test access)
def _pf(name: str) -> Path:
    return PREFLIGHT_DIR / name


def stage_7pf_verify(ctx: Ctx) -> List[Job]:
    return [Job("pf_verify", "cpu", "self", [SELF, "phase7-verify", "--out", rel(_pf("verify.json"))],
                [_pf("verify.json")], "freeze hashes, run-dir <-> frozen val predictions, access-list equality",
                require_finished=True)]


def stage_7pf_cls(ctx: Ctx) -> List[Job]:
    fz = _freeze()
    jobs = []
    for s in SEEDS:
        out = _pf(f"labels_seed{s}")
        jobs.append(Job(f"pf_c4lab_labels_seed{s}", "gpu", "xrb-llm",
                        ["scripts/train_cached_classifier.py", "predict-labels", "--run", rel(RUNS / f"c4lab_seed{s}_full"),
                         "--labels-dir", rel(labels_dir(s)), "--out-dir", rel(out), "--seed", str(s),
                         "--expect-manifest-sha256", fz["c4lab_label_manifests"][str(s)]["sha256"], "--split", "val"],
                        [out / "preflight_val.json"], f"C4-lab seed {s}: val labels re-predicted == frozen val labels",
                        require_finished=True))
    for row in (*CLS_ROWS, "G1-cls", "G4-cls"):
        for s in SEEDS:
            kind = CLS_KIND[row]
            out = _pf(f"cls/{row}_seed{s}_val.csv")
            argv = ["scripts/classifier_inference.py", "--kind", kind, "--model-id", row, "--expect-seed", str(s)]
            if kind == "gcls":
                e = fz["selected_checkpoints"]["classifiers"][row][str(s)]
                argv += ["--run-dir", e["run_dir"], "--checkpoint", e["chosen"],
                         "--expect-checkpoint-sha256", e["checkpoint_sha256"],
                         "--compare-to", rel(REPO / e["run_dir"] / f"val_cls_predictions_{e['chosen']}.csv")]
            else:
                rd = RUNS / CLS_RUN_DIRS[row].format(s=s)
                argv += ["--run-dir", rel(rd), "--compare-to", rel(rd / "val_predictions.csv")]
            argv += ["--split", "val", "--out", rel(out)]
            jobs.append(Job(f"pf_cls_{row}_seed{s}", "gpu", CLS_ENV[kind], argv, [Path(str(out) + ".json"), out],
                            f"{row} seed {s}: val re-prediction == training-time val predictions", require_finished=True))
    return jobs


def stage_7pf_gen(ctx: Ctx) -> List[Job]:
    """16-study val pipeline checks of the generation paths touched for Phase 7 (load before guard)."""
    fz = _freeze()
    s1 = SEEDS[0]
    jobs = []
    e = _gen_entry(fz, "G1", s1)
    for name, ga in (
            ("G1", ["--source", "trained", "--run-dir", e["run_dir"], "--checkpoint", e["chosen"], "--labels-dir",
                    rel(labels_dir(s1))]),
            ("G5", ["--source", "trained", "--run-dir", e["run_dir"], "--checkpoint", e["chosen"], "--inference-variant",
                    "G5", "--labels-dir", rel(labels_dir(s1)), "--batch-size", str(G5_BATCH), "--rag-top-k",
                    str(fz["rag"]["top_k"]), "--rag-chunking", fz["rag"]["chunking"]]),
            ("G0a", ["--source", "g0a"]), ("EXT", ["--source", "ext"])):
        n = f"pf_{name}_val16"
        jobs.append(Job(f"pf_gen_{name}", "gpu", "xrb-llm", [GEN, *ga, "--limit", "16", "--out-dir", rel(_pf("gen")),
                                                             "--name", n],
                        [_pf(f"gen/{n}.json"), _pf(f"gen/{n}.csv")], f"{name}: 16 val-subset studies (pipeline check)",
                        require_finished=True))
    return jobs


def stage_7pf_green(ctx: Ctx) -> List[Job]:
    src = GEN_DIR / f"G1_seed{SEEDS[0]}_valsel_{_gen_entry(_freeze(), 'G1', SEEDS[0])['chosen']}.csv"
    inp, out = _pf("green_input_val16.csv"), _pf("green_val16.csv")
    return [Job("pf_green_input", "cpu", "self", [SELF, "head-rows", "--n", "16", "--out", rel(inp), rel(src)], [inp],
                "first 16 rows of a val generation set (GREEN pipeline check input)"),
            Job("pf_green", "gpu", "xrb-llm",
                [EVAL, "green-score", "--predictions", rel(inp), "--split", "val", "--reference-column", "report_target",
                 "--precision", "4bit", "--cache", rel(_pf("green_cache_val16.json.gz")), "--out", rel(out)], [out],
                "GREEN 4-bit on 16 val pairs: load, VRAM, s/pair (pipeline check only; no metric is used)")]


def stage_7pf_analysis(ctx: Ctx) -> List[Job]:
    cs, rs = _pf("spec_cls_val.json"), _pf("spec_report_val.json")
    return [Job("pf_spec", "cpu", "self", [SELF, "phase7-spec", "--split", "val", "--out-cls", rel(cs),
                                           "--out-report", rel(rs)], [], "analysis specs on val"),
            Job("pf_analysis_cls", "cpu", "base", [EVAL, "analysis", "--spec", rel(cs), "--split", "val", "--out",
                                                   rel(_pf("analysis_cls_val.json")), "--runs-jsonl",
                                                   rel(_pf("runs_preflight.jsonl"))], [_pf("analysis_cls_val.json")],
                "classification analysis code on full val (frozen val predictions)"),
            Job("pf_analysis_report", "cpu", "base", [EVAL, "analysis", "--spec", rel(rs), "--split", "val", "--out",
                                                      rel(_pf("analysis_report_val.json")), "--runs-jsonl",
                                                      rel(_pf("runs_preflight.jsonl"))],
                [_pf("analysis_report_val.json")], "report analysis code on the val selection subset")]


def stage_7pf_record(ctx: Ctx) -> List[Job]:
    return [Job("pf_record", "cpu", "self", [SELF, "phase7-preflight-record"], [],
                "PREFLIGHT.json: every check passed (required by phase7_test, same code fingerprint)")]


def _verify_val_mapping(fz: dict) -> List[str]:
    """Each row's per-seed run outputs are exactly the rows of the frozen pooled val predictions whose
    sha256 the frozen params record (so test inference uses the frozen models)."""
    import pandas as pd

    problems = []
    for row in (*CLS_ROWS, "G1-cls", "G4-cls"):
        pooled = PREDICTIONS / f"{row}_val_seeds3.csv"
        params = load_json(REPO / fz["classifier_params"][row]["path"]) or {}
        if not pooled.exists() or sha256_file(pooled) != params.get("val_predictions_sha256"):
            problems.append(f"{row}: pooled val predictions do not match the frozen params")
            continue
        P = pd.read_csv(pooled)
        for s in SEEDS:
            if row in CLS_RUN_DIRS:
                f = RUNS / CLS_RUN_DIRS[row].format(s=s) / "val_predictions.csv"
            else:
                e = fz["selected_checkpoints"]["classifiers"][row][str(s)]
                f = REPO / e["run_dir"] / f"val_cls_predictions_{e['chosen']}.csv"
            if not f.exists():
                problems.append(f"{row} seed {s}: {rel(f)} missing")
                continue
            a = pd.read_csv(f).sort_values("study_id").reset_index(drop=True)
            b = P[P["seed"] == s].sort_values("study_id").reset_index(drop=True)
            cols = [c for c in a.columns if c.startswith("prob_")]
            if len(a) != len(b) or not (a["study_id"].to_numpy() == b["study_id"].to_numpy()).all() or \
                    float(abs(a[cols].to_numpy() - b[cols].to_numpy()).max()) > 1e-5:
                problems.append(f"{row} seed {s}: run outputs differ from the frozen pooled val predictions")
    return problems


def cmd_phase7_verify(args) -> int:
    fz = _freeze()
    ctx = Ctx({}, DEFAULT_REDUCTIONS)
    checks, problems = freeze_file_checks(fz)
    problems += _verify_val_mapping(fz)
    jobs = phase7_all_jobs(ctx)
    problems += compare_access_lists(executor_access_list(jobs), fz["planned_test_accesses"])
    rec = {"created_utc": utc(), "passed": not problems, "problems": problems, "freeze_file_checks": checks,
           "executor_by_kind": kind_counts(executor_access_list(jobs)), "finished_utc": utc()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print(json.dumps({"passed": rec["passed"], "n_problems": len(problems)}))
    return 0 if rec["passed"] else 2


def _has_error(obj) -> bool:
    if isinstance(obj, dict):
        return "error" in obj or any(_has_error(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_error(v) for v in obj)
    return False


def cmd_phase7_preflight_record(args) -> int:
    problems: List[str] = []
    ver = load_json(_pf("verify.json")) or {}
    if not ver.get("passed"):
        problems.append("verify did not pass")
    labels = {s: load_json(_pf(f"labels_seed{s}/preflight_val.json")) or {} for s in SEEDS}
    problems += [f"C4-lab labels seed {s} differ" for s, r in labels.items() if not r.get("pass")]
    cls = {}
    for row in (*CLS_ROWS, "G1-cls", "G4-cls"):
        for s in SEEDS:
            r = (load_json(_pf(f"cls/{row}_seed{s}_val.csv.json")) or {}).get("compare_val") or {}
            cls[f"{row}:{s}"] = {k: r.get(k) for k in ("pass", "max_abs_diff", "abs_diff_macro_auroc_9")}
            if not r.get("pass"):
                problems.append(f"{row} seed {s}: val re-prediction differs")
    gens = {}
    for name in ("G1", "G5", "G0a", "EXT"):
        r = load_json(_pf(f"gen/pf_{name}_val16.json")) or {}
        gens[name] = {"finished": bool(r.get("finished_utc")), "seconds_per_study": r.get("seconds_per_study"),
                      "peak_vram": r.get("peak_vram"), "empty_output_rate": (r.get("aggregates") or {}).get(
                          "empty_output_rate")}
        if not r.get("finished_utc"):
            problems.append(f"{name}: val generation check did not finish")
    green = load_json(Path(str(_pf("green_val16.csv")) + ".json")) or {}
    if not green.get("rows"):
        problems.append("GREEN val check did not finish")
    analyses = {}
    for k in ("cls", "report"):
        r = load_json(_pf(f"analysis_{k}_val.json"))
        analyses[k] = {"finished": r is not None, "errors_recorded": _has_error((r or {}).get("results")),
                       "runtime_seconds": (r or {}).get("runtime_seconds")}
        if r is None:
            problems.append(f"{k} analysis did not run on val")
        elif analyses[k]["errors_recorded"]:
            problems.append(f"{k} analysis recorded an error in a sensitivity block on val")
    rec = {"created_utc": utc(), "passed": not problems, "problems": problems,
           "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                    text=True).stdout.strip(),
           "code_fingerprint": code_fingerprint(), "c4lab_labels": labels, "classifiers": cls, "generation": gens,
           "green": {"rows": green.get("rows"), "runtime_seconds": green.get("runtime_seconds"),
                     "seconds_per_pair": (green.get("runtime_seconds") or 0) / max(1, green.get("rows") or 1),
                     "peak_vram_mib": (green.get("scorer") or {}).get("peak_vram_mib")},
           "analyses": analyses, "note": "val only; no test access; no val metric is used for any decision"}
    PREFLIGHT_JSON.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_JSON.write_text(json.dumps(rec, indent=1))
    print(json.dumps({"passed": rec["passed"], "problems": problems[:10]}))
    return 0 if rec["passed"] else 2


def cmd_head_rows(args) -> int:
    import pandas as pd

    df = pd.read_csv(args.input).head(args.n)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(json.dumps({"rows": int(len(df)), "out": rel(args.out)}))
    return 0


# ---------------------------------------------------------------- B2: GREEN on a patient-level test subset
# User decision B2 (2026-10-23, BUDGET_LOG.md; supersedes B1): GREEN (secondary metric, primary pair only) is
# scored on a pre-registered patient-level test subset instead of the full test set. The subset uses test
# patient IDs from the locked manifest only (no labels, predictions or reports): a seeded (20261015) random
# order of the sorted test patients, whole patients added until >= 1,000 studies. It is written before any
# GREEN output exists. CheXbert / RadGraph and every other metric stay on the full test set; the 53-access
# list is unchanged (GREEN is scoring, not an access).
GREEN_SUBSET_CSV = SUBSETS / "green_test_subset.csv"
GREEN_SUBSET_SHA = SUBSETS / "green_test_subset.sha256"
GREEN_SUBSET_SUMMARY = SUBSETS / "green_test_subset_summary.json"
GREEN_SUBSET_SEED = 20261015
GREEN_SUBSET_MIN_STUDIES = 1000


def green_subset_ids(manifest_ids: "pd.DataFrame", seed: int = GREEN_SUBSET_SEED,
                     min_studies: int = GREEN_SUBSET_MIN_STUDIES) -> Tuple[List[str], List[str]]:
    """(patients, studies) of the GREEN subset from a frame with subject_id, study_id, split (test rows)."""
    import numpy as np

    t = manifest_ids[manifest_ids["split"] == "test"]
    patients = sorted(t["subject_id"].astype(str).unique())
    order = np.random.default_rng(seed).permutation(len(patients))
    per = t.groupby(t["subject_id"].astype(str))["study_id"].apply(lambda s: sorted(s.astype(str)))
    chosen, studies = [], []
    for i in order:
        p = patients[i]
        chosen.append(p)
        studies += per[p]
        if len(studies) >= min_studies:
            break
    return chosen, sorted(studies, key=int)


def cmd_make_green_subset(args) -> int:
    import pandas as pd

    if Path(args.out).exists() and not args.force:
        print(f"{rel(args.out)} already exists (the subset is fixed; not rewritten)", file=sys.stderr)
        return 3
    man = pd.read_csv(args.manifest, usecols=["subject_id", "study_id", "split"], dtype=str)
    msha = sha256_file(args.manifest)
    patients, studies = green_subset_ids(man, args.seed, args.min_studies)
    t = man[man["split"] == "test"]
    sub = t[t["study_id"].isin(set(studies))][["study_id", "subject_id"]].sort_values(
        "study_id", key=lambda s: s.astype(int))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    sha = sha256_file(out)
    Path(args.sha_out).write_text(f"{sha}  {out.name}\n")
    summary = {"decision": "B2 (BUDGET_LOG.md, 2026-10-23)", "created_utc": utc(), "purpose":
               "GREEN (secondary metric) for G1 and G0b x 3 seeds on a patient-level test subset",
               "rule": f"np.random.default_rng({args.seed}).permutation over the sorted unique test subject_ids of "
                       f"the locked manifest; whole patients added in that order until >= {args.min_studies} studies",
               "inputs": "locked manifest columns subject_id, study_id, split only (no labels, predictions or text)",
               "manifest_sha256": msha, "n_test_patients": int(t["subject_id"].nunique()),
               "n_test_studies": int(len(t)), "n_patients": len(patients), "n_studies": int(len(sub)),
               "csv": rel(out), "csv_sha256": sha, "green_outputs_existing_at_creation": sorted(
                   p.name for p in TEST_GREEN_DIR.glob("*.csv")) if TEST_GREEN_DIR.exists() else []}
    Path(args.summary_out).write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("n_patients", "n_studies", "n_test_patients", "n_test_studies",
                                              "csv_sha256")}))
    return 0


def cmd_filter_rows(args) -> int:
    """Rows of a per-study CSV whose study_id is in a sha256-verified study list (GREEN subset inputs)."""
    import pandas as pd

    sys.path.insert(0, str(REPO))
    from xraybench.data import load_study_list

    ids, _ = load_study_list(Path(args.study_list), checksums_path=Path(args.checksums))
    df = pd.read_csv(args.input, dtype={"study_id": str}, keep_default_na=False)
    keep = df[df["study_id"].isin(set(map(str, ids)))]
    for s_, g in keep.groupby("seed"):
        if len(g) != len(ids):
            raise SystemExit(f"seed {s_}: {len(g)} of {len(ids)} subset studies present")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    keep.to_csv(args.out, index=False)
    print(json.dumps({"rows": int(len(keep)), "out": rel(args.out)}))
    return 0


# ---------------------------------------------------------------- estimate and plan printing
def phase7_estimate(fz: dict) -> Dict[str, float]:
    """GPU-h estimate of phase7_test from the measured val timings (no test information)."""
    gen = 0.0
    for g in phase7_generation_sets(fz):
        if g["row"] in ("G0a", "EXT"):
            r = load_json(GEN_DIR / f"{g['row']}_valsel_first200.json") or {}
        elif g["row"] == "G5":
            r = load_json(GEN_DIR / f"G5_top{fz['rag']['top_k']}_{fz['rag']['chunking']}_seed{g['seed']}_valsel_{g['ckpt']}.json") or {}
        else:
            r = load_json(GEN_DIR / f"{sel_name(g['row'], g['seed'], g['ckpt'])}.json") or {}
        sps = r.get("seconds_per_study") or 1.0
        gen += (sps * N_TEST_STUDIES + (r.get("load_seconds") or 120)) / 3600
    pre = load_json(PREFLIGHT_JSON) or {}
    green_spp = (pre.get("green") or {}).get("seconds_per_pair")
    gs = load_json(GREEN_SUBSET_SUMMARY) or {}
    n_green = int(gs.get("n_studies") or N_TEST_STUDIES)           # B2: GREEN on the patient-level subset
    green = 6 * (green_spp * n_green / 3600 if green_spp else 1.5)
    other = (2 + 3 + 24) * 2 / 60 + 25 * 0.5 / 60 + 23 * 1.5 / 60     # cache, labels, cls; CheXbert; RadGraph
    return {"generation": round(gen, 2), "green": round(green, 2), "other_gpu": round(other, 2),
            "total_gpu_h": round(gen + green + other, 1), "green_basis": "preflight s/pair" if green_spp else
            "DESIGN estimate 1.5 h/set"}


def print_phase7_plan(ctx: Ctx) -> Dict[str, object]:
    fz = _freeze()
    jobs = phase7_all_jobs(ctx)
    exec_list = executor_access_list(jobs)
    frozen = fz["planned_test_accesses"]
    diff = compare_access_lists(exec_list, frozen)
    print(f"\nPhase 7 test plan: {len(jobs)} jobs, {len(exec_list)} logged test accesses")
    print(f"  executor accesses by kind: {json.dumps(kind_counts(exec_list))}")
    print(f"  frozen accesses by kind:   {json.dumps(kind_counts(frozen))}")
    print(f"  entry-by-entry equality with ANALYSIS_FREEZE.json (n, kind, model, seed): "
          f"{'EQUAL' if not diff else 'DIFFERENT'}")
    for d in diff[:10]:
        print(f"    {d}")
    est = phase7_estimate(fz)
    print(f"  estimated GPU-h: {json.dumps(est)}")
    return {"equal": not diff, "estimate": est}


PHASES_P7_TEST: List[Stage] = [("access", stage_7_access_jobs), ("scoring", stage_7_scoring), ("merge", stage_7_merge),
                               ("evaluation", stage_7_evaluation), ("g-access", stage_7_gaccess)]
PHASES_P7_PREFLIGHT: List[Stage] = [("verify", stage_7pf_verify), ("cls-val", stage_7pf_cls), ("gen-val", stage_7pf_gen),
                                    ("green-val", stage_7pf_green), ("analysis-val", stage_7pf_analysis),
                                    ("record", stage_7pf_record)]
PHASES["phase7_preflight"] = PHASES_P7_PREFLIGHT
PHASES["phase7_test"] = PHASES_P7_TEST


def write_phase7_specs() -> None:
    fz = _freeze()
    cls, rep = build_specs("test", fz)
    for spec, path in ((cls, CLS_SPEC_TEST), (rep, REP_SPEC_TEST)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(spec, indent=1))


def run_phase7_test(ctx: Ctx, args, *, logs: Path = LOGS, log_path: Path = TEST_ACCESS_LOG, **runner_kw) -> int:
    """``run --phase phase7_test``: precheck (refuse on any problem), then the no-retry queue."""
    pre = phase7_precheck(ctx, log_path=log_path)
    if args.dry_run:
        Runner("phase7_test", ctx, True, logs=logs).run(PHASES_P7_TEST)
        print_phase7_plan(ctx)
        print(f"  precheck: {'PASS' if pre['passed'] else 'FAIL'}")
        for pr_ in pre["problems"]:
            print(f"    - {pr_}")
        return 0 if pre["access_lists_equal"] else 1
    P7_PRECHECK.parent.mkdir(parents=True, exist_ok=True)
    P7_PRECHECK.write_text(json.dumps(pre, indent=1))
    if not pre["passed"]:
        print("REFUSED: Phase 7 precheck failed:\n  " + "\n  ".join(pre["problems"]), file=sys.stderr)
        return 2
    write_phase7_specs()
    return Runner("phase7_test", ctx, False, logs=logs, no_retry=True, resume_approved=args.resume_approved,
                  rerun_access=args.rerun_access, test_access_log=log_path, failure_path=P7_FAILURE,
                  **runner_kw).run(PHASES_P7_TEST)


def cmd_phase7_check(args) -> int:
    ctx = Ctx({}, DEFAULT_REDUCTIONS)
    pre = phase7_precheck(ctx, require_preflight=not args.no_preflight, hash_checkpoints=not args.fast)
    print(json.dumps({k: pre[k] for k in ("passed", "planned", "executor", "executor_by_kind", "frozen_by_kind",
                                          "access_lists_equal", "experiment2_rows_in_log", "problems")}, indent=1))
    return 0 if pre["passed"] else 2


# --------------------------------------------------------------------- CLI
def parse_reductions(without: Sequence[str]) -> Tuple[str, ...]:
    bad = [w for w in without if w not in REDUCTIONS]
    if bad:
        raise SystemExit(f"unknown reductions {bad}; choose from {REDUCTIONS}")
    return tuple(r for r in DEFAULT_REDUCTIONS if r not in without)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="plan and run (or --dry-run print) one phase")
    r.add_argument("--phase", required=True, choices=sorted(PHASES))
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--allow-partial", action="store_true",
                   help="process the runs that are complete and skip the others (default: stop)")
    r.add_argument("--without", action="append", default=[], help="drop a reduction (R1, R2, R3)")
    r.add_argument("--resume-approved", default=None,
                   help="phase7_test only: deviation id of a user-approved restart (no automatic retry)")
    r.add_argument("--rerun-access", type=int, action="append", default=[],
                   help="phase7_test only, with --resume-approved: planned access number that may be repeated")
    s = sub.add_parser("select-checkpoints")
    s.add_argument("--out", default=str(SELECTION_JSON))
    s.add_argument("--allow-partial", action="store_true")
    g = sub.add_parser("select-rag")
    g.add_argument("--out", default=str(RAG_JSON))
    g.add_argument("--grid", default=",".join(f"{k}:{c}" for k, c in RAG_GRID_R2))
    m = sub.add_parser("merge")
    m.add_argument("--out", required=True)
    m.add_argument("inputs", nargs="+")
    md = sub.add_parser("mdd-summary")
    md.add_argument("--out", default=str(RESULTS / "mdd.json"))
    fz = sub.add_parser("freeze")
    fz.add_argument("--out-json", default=str(E2 / "ANALYSIS_FREEZE.json"))
    fz.add_argument("--out-md", default=str(E2 / "ANALYSIS_FREEZE.md"))
    fz.add_argument("--without", action="append", default=[])
    tp = sub.add_parser("test-plan", help="Phase 7: print the planned test-access list (nothing is run)")
    tp.add_argument("--json", help="also write the list as JSON")
    ga = sub.add_parser("g-access", help="AFTER the Phase 7 evaluations: verify the access log against the plan "
                                         "and write G_ACCESS.json (refuses if counts differ)")
    ga.add_argument("--log", default=str(REPO / "experiments" / "test_access_log.csv"))
    ga.add_argument("--out", default=str(G_ACCESS_JSON))
    ck = sub.add_parser("phase7-check", help="Phase 7 precheck (plan equality, freeze hashes, log, preflight); "
                                             "prints the result, runs nothing")
    ck.add_argument("--no-preflight", action="store_true", help="skip the preflight requirement (inspection only)")
    ck.add_argument("--fast", action="store_true", help="do not re-hash the checkpoints")
    vf_ = sub.add_parser("phase7-verify", help="preflight: freeze hashes + run-dir mapping + plan equality (CPU)")
    vf_.add_argument("--out", required=True)
    sp = sub.add_parser("phase7-spec", help="write the two analysis specs (paths + frozen values)")
    sp.add_argument("--split", required=True, choices=("val", "test"))
    sp.add_argument("--out-cls", required=True)
    sp.add_argument("--out-report", required=True)
    sub.add_parser("phase7-preflight-record", help="collect the preflight outputs into PREFLIGHT.json")
    gsub = sub.add_parser("make-green-subset", help="B2: write the patient-level GREEN test subset (IDs only)")
    gsub.add_argument("--manifest", default=str(REPO / "experiments" / "experiment1" / "locked_cohort" / "manifest.csv"))
    gsub.add_argument("--seed", type=int, default=GREEN_SUBSET_SEED)
    gsub.add_argument("--min-studies", type=int, default=GREEN_SUBSET_MIN_STUDIES)
    gsub.add_argument("--out", default=str(GREEN_SUBSET_CSV))
    gsub.add_argument("--sha-out", default=str(GREEN_SUBSET_SHA))
    gsub.add_argument("--summary-out", default=str(GREEN_SUBSET_SUMMARY))
    gsub.add_argument("--force", action="store_true", help="tests only")
    fr = sub.add_parser("filter-rows", help="rows of a per-study CSV in a sha256-verified study list")
    fr.add_argument("--study-list", required=True)
    fr.add_argument("--checksums", required=True)
    fr.add_argument("--out", required=True)
    fr.add_argument("input")
    hr = sub.add_parser("head-rows", help="first N rows of a CSV (preflight inputs)")
    hr.add_argument("--n", type=int, required=True)
    hr.add_argument("--out", required=True)
    hr.add_argument("input")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        ctx = Ctx(discover_runs(), parse_reductions(args.without), args.allow_partial,
                  resume_approved=args.resume_approved)
        if args.phase != "phase7_test":
            if args.resume_approved or args.rerun_access:
                raise SystemExit("--resume-approved / --rerun-access are for phase7_test only")
            return Runner(args.phase, ctx, args.dry_run).run(PHASES[args.phase])
        if args.rerun_access and not args.resume_approved:
            raise SystemExit("--rerun-access needs --resume-approved <deviation id>")
        return run_phase7_test(ctx, args)
    if args.cmd == "freeze":
        args.reductions = parse_reductions(args.without)
        return cmd_freeze(args)
    return {"select-checkpoints": cmd_select_checkpoints, "select-rag": cmd_select_rag, "merge": cmd_merge,
            "mdd-summary": cmd_mdd_summary, "test-plan": cmd_test_plan, "g-access": cmd_g_access,
            "phase7-check": cmd_phase7_check, "phase7-verify": cmd_phase7_verify, "phase7-spec": cmd_phase7_spec,
            "phase7-preflight-record": cmd_phase7_preflight_record, "head-rows": cmd_head_rows,
            "make-green-subset": cmd_make_green_subset, "filter-rows": cmd_filter_rows}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
