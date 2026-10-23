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

Nothing here reads or writes the test split. Phase 7 is a printed plan only (``test-plan``).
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

    def python(self) -> str:
        return PY["base"] if self.env == "self" else PY[self.env]

    def command(self) -> List[str]:
        return [self.python(), *self.argv]

    def env_vars(self) -> Dict[str, str]:
        e = {"CUDA_VISIBLE_DEVICES": "0" if self.resource == "gpu" else "", "HF_HUB_OFFLINE": "1",
             "PYTHONUNBUFFERED": "1"}
        # P12: allocator setting only (no numerical change); torch >= 2.0 envs only, since the
        # xraygpt env (torch 1.12) rejects the option at import time
        if self.resource == "gpu" and self.env in ("xrb-llm", "self"):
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
                return bool(json.loads(Path(self.outputs[0]).read_text()).get("finished_utc"))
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
                 vram_limit: int = VRAM_LIMIT_MIB, monitor_interval: float = MONITOR_INTERVAL_S):
        self.phase, self.ctx, self.dry = phase, ctx, dry_run
        self.logs = Path(logs)
        self.status_path = self.logs / f"{phase}_queue.status"
        self.gpu_mem, self.phase4_busy = gpu_mem, phase4_busy
        self.idle_wait_s, self.vram_limit, self.monitor_interval = idle_wait_s, vram_limit, monitor_interval
        self.child: Optional[subprocess.Popen] = None

    def status(self, msg: str):
        line = f"{msg} {utc()}"
        if self.dry:
            print(f"[dry-run status] {line}")
            return
        with open(self.status_path, "a") as f:
            f.write(line + "\n")

    def stop(self, reason: str):
        self.status(f"STOPPED reason={reason}")
        raise Stop(reason)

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
        self.status(f"START {job.id} log={rel(log)}")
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
        print(f"{i:<4} {state:<8} {job.id}")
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
                    self.run_job(job)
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
    args = ap.parse_args(argv)
    if args.cmd == "run":
        ctx = Ctx(discover_runs(), parse_reductions(args.without), args.allow_partial)
        return Runner(args.phase, ctx, args.dry_run).run(PHASES[args.phase])
    if args.cmd == "freeze":
        args.reductions = parse_reductions(args.without)
        return cmd_freeze(args)
    return {"select-checkpoints": cmd_select_checkpoints, "select-rag": cmd_select_rag, "merge": cmd_merge,
            "mdd-summary": cmd_mdd_summary, "test-plan": cmd_test_plan, "g-access": cmd_g_access}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
