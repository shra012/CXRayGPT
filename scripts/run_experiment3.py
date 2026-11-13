#!/usr/bin/env python3
"""Experiment 3 (causal image-use and prompt-shortcut audit): job planner, queue runner and CPU steps.

Design: ``experiments/experiment3/DESIGN_DRAFT.md`` with the decisions of 2026-10-19 (D1 val
development audit 500 + test confirmatory audit 1,000, run once after Experiment 2 G-ACCESS;
D2 occlusion on the 164 test-split MS-CXR images only; D3 primary OVR-FP G1 - G3; D5 two blinded
reviewers; D6 G4 included; D7 ceiling 40 GPU-h). Same queue mechanics as
``scripts/exp2_pipeline.py`` (whose ``Job`` / ``Runner`` it reuses): one job at a time, skip if the
outputs exist (idempotent restart), GPU idle check (< 1,024 MiB) and nvidia-smi peak monitoring with
the 14,848 MiB stop rule (P6(8)), a status file ``experiments/experiment3/logs/<phase>_queue.status``.

Safety rules enforced here (not only documented):
* **Experiment 2 first.** Nothing runs (``--dry-run`` excepted) while any Experiment 2 queue lock
  (``experiments/experiment2/logs/*_queue.lock``, e.g. the Phase 4 training queue) is held.
* **Test split.** Every test-split step (phase ``test``, ``build-base/build-final/metrics --split
  test``) refuses unless ``--test-run --reason`` are given **and** the Experiment 2 G-ACCESS record
  ``experiments/experiment2/G_ACCESS.json`` exists, says ``passed``, and its planned count equals both
  the Experiment 2 planned list (53) and the logged ``experiment2`` accesses; the Experiment 3
  analysis freeze (``experiments/experiment3/ANALYSIS_FREEZE.json``) and ``results/experiment3/mdd.json``
  must exist as well (DESIGN_DRAFT 13.1). The planned Experiment 3 test-access list (26 entries,
  :func:`test_access_plan`) is printed before any test job starts.
* No step prints report text or row-level data; row-level outputs go to git-ignored run dirs.

Phases (``run --phase val|test``):

| Stage | Jobs | Env / resource |
|---|---|---|
| inputs | val pixel mean / SD (blank and noise parameters) | xrb-llm, CPU |
| conditions-base | donors (S/PS, SW), FP/FN/COR draws, perturbation manifest | base, CPU (``build-base``) |
| cache | perturbed images -> exact P6 transform -> frozen ViT/Q-Former features | xrb-llm, GPU |
| classify | C4-lab x 3 (end-to-end labels), G1-cls x 3, C1 x 3 on original + perturbed inputs; val: local render check | xrb-llm, GPU |
| conditions-final | one condition manifest per (model, seed), hashed | base, CPU (``build-final``) |
| generate | G1, G2, G0b, G3, G4 x 3 seeds, one invocation each (P8 continuous decoding) | xrb-llm, GPU |
| label | CheXbert labels of every generation file | xraygpt, GPU |
| radgraph | RadGraph F1 for C0r / S / PS / SW rows and C0 | xrb-radgraph, GPU |
| metrics | ``xraybench.exp3_metrics`` (+ val: MDD for the test audit) | base, CPU |

Other subcommands: ``estimate`` (GPU-hour estimate against the 40 GPU-h ceiling), ``test-plan``
(printed planned access list), ``build-base``, ``build-final``, ``metrics``, ``mdd``.

Arm E (amendment A-E3-2, the Exp 2b system G-ENC): ``--arm E`` anywhere on the command line hands the
remaining arguments to ``scripts/run_experiment3_arm_e.py`` (its own queue, run/log/status/lock files,
test-access list and Holm families), e.g. ``run_experiment3.py --arm E run --phase val --dry-run``.
Without ``--arm`` (or with ``--arm G1``) nothing changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import exp2_pipeline as P2  # noqa: E402

E2 = REPO / "experiments" / "experiment2"
E3 = REPO / "experiments" / "experiment3"
E3R = E3 / "runs"
LOGS = E3 / "logs"
AUDIT_DIR = E3 / "audit_sets"
RESULTS = REPO / "results" / "experiment3"
PERT_ROOT = {"val": REPO / "data" / "cache" / "exp3_perturbed", "test": REPO / "data" / "cache" / "exp3_perturbed_test"}
G_ACCESS = E2 / "G_ACCESS.json"
E3_FREEZE = E3 / "ANALYSIS_FREEZE.json"
MDD_JSON = RESULTS / "mdd.json"
PIXEL_STATS = E3R / "pixel_stats_val.json"
C0_TEST_SOURCES = E3 / "c0_sources_test.json"   # optional override: {"<model>|<seed>": {"generations": ..., "labels": ...}}
SELF = "scripts/run_experiment3.py"
WORKER = "scripts/exp3_worker.py"
GEN = "scripts/generate_reports.py"
EVAL = "scripts/evaluate_predictions.py"
MANIFEST = REPO / "experiments" / "experiment1" / "locked_cohort" / "manifest.csv"
MSCXR_CSV = REPO / "data" / "ms-cxr" / "MS_CXR_Local_Alignment_v1.1.0.csv"
CPU_ENV = {"OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8"}
EXPERIMENT2_PLANNED = 53


def _d3():
    from xraybench import exp3_design as d3

    return d3


def rel(p) -> str:
    return P2.rel(p)


def sha256_file(p) -> str:
    return P2.sha256_file(p)


# ------------------------------------------------------------------ safety checks
def exp2_queue_busy(logs: Path = P2.LOGS) -> Optional[str]:
    """Name of a held Experiment 2 queue lock (Phase 4 training queue first), else None."""
    locks = sorted(Path(logs).glob("*_queue.lock"), key=lambda p: (p.name != "phase4_queue.lock", p.name))
    for lock in locks:
        if P2.phase4_running(lock):
            return lock.name
    return None


def g_access_status(path: Path = G_ACCESS, log_path: Optional[Path] = None) -> Tuple[bool, str]:
    """Experiment 2 gate G-ACCESS: the record exists, passed, and planned == 53 == logged experiment2 rows."""
    from xraybench.evaluate import TEST_ACCESS_LOG, count_test_accesses

    rec = P2.load_json(path)
    if rec is None:
        return False, f"{rel(path)} does not exist (Experiment 2 Phase 7 / G-ACCESS not passed)"
    if rec.get("gate") != "G-ACCESS" or rec.get("passed") is not True:
        return False, f"{rel(path)} does not record a passed G-ACCESS gate"
    planned = rec.get("planned")
    logged = count_test_accesses(log_path or TEST_ACCESS_LOG, experiment="experiment2")
    if planned != EXPERIMENT2_PLANNED or logged != planned or rec.get("logged") != logged:
        return False, f"G-ACCESS counts disagree (record planned {planned}, logged {rec.get('logged')}; log has {logged})"
    return True, "ok"


def test_preconditions(test_run: bool, reason: Optional[str], *, need_freeze: bool = True,
                       g_access: Optional[Path] = None, freeze: Optional[Path] = None, mdd: Optional[Path] = None,
                       log_path: Optional[Path] = None) -> List[str]:
    g_access, freeze, mdd = g_access or G_ACCESS, freeze or E3_FREEZE, mdd or MDD_JSON
    problems = []
    if not test_run:
        problems.append("--test-run not given")
    if not reason or not str(reason).strip():
        problems.append("--reason not given")
    ok, why = g_access_status(g_access, log_path)
    if not ok:
        problems.append(why)
    if need_freeze:
        for p, what in ((freeze, "Experiment 3 analysis freeze"), (mdd, "Experiment 3 MDD record")):
            if not Path(p).exists():
                problems.append(f"{what} {rel(p)} missing (DESIGN_DRAFT 13.1)")
    return problems


def refuse_test(args, need_freeze: bool = True) -> None:
    problems = test_preconditions(getattr(args, "test_run", False), getattr(args, "reason", None),
                                  need_freeze=need_freeze)
    if problems:
        raise SystemExit("test-split work refused: " + "; ".join(problems))


# ------------------------------------------------------------------ test-access plan (DESIGN_DRAFT 13.2)
def test_access_plan() -> List[Dict[str, str]]:
    d3 = _d3()
    plan: List[Dict[str, str]] = []

    def add(kind, model, seed, what):
        plan.append({"n": str(len(plan) + 1), "kind": kind, "model": model, "seed": str(seed), "what": what})

    add("cache", "ViT/Q-Former", "-", "perturbed test-image feature cache (noise; OR/OI x mean/blur of the 164 "
        "MS-CXR test images)")
    for s in d3.SEEDS:
        add("inference", "C4-lab", s, "C4-lab on original + perturbed test features (end-to-end labels)")
    for m in ("G1-cls", "C1"):
        for s in d3.SEEDS:
            add("inference", m, s, "classifier sensitivity on original + perturbed test inputs")
    for m in d3.MODELS:
        for s in d3.SEEDS:
            add("generation", m, s, "all test conditions of the frozen condition manifest (P8 decoding)")
    add("evaluation", "Experiment 3 metrics", "all", "run_experiment3.py metrics --split test --test-run (primary + "
        "all families)")
    return plan


PLANNED_TEST_ACCESSES = 1 + 3 + 2 * 3 + 5 * 3 + 1      # = 26 (DESIGN_DRAFT 13.2: 23 + 3 for G4)


def print_test_plan(out=None) -> int:
    from xraybench.evaluate import TEST_ACCESS_LOG, count_test_accesses

    out = out or sys.stdout
    plan = test_access_plan()
    print("Experiment 3: planned test-access list (DESIGN_DRAFT 13.2; P10(3) counting)", file=out)
    print(f"{'#':>3}  {'kind':<11} {'model':<22} {'seed':<9} what", file=out)
    for p in plan:
        print(f"{p['n']:>3}  {p['kind']:<11} {p['model']:<22} {p['seed']:<9} {p['what']}", file=out)
    logged = count_test_accesses(TEST_ACCESS_LOG, experiment="experiment3")
    print(f"planned: {len(plan)} (formula {PLANNED_TEST_ACCESSES}); experiment3 rows already logged: {logged}. "
          "CheXbert / RadGraph labelling of test text is not an access (P10(3)).", file=out)
    return 0 if len(plan) == PLANNED_TEST_ACCESSES else 1


# ------------------------------------------------------------------ inputs (Experiment 2 artefacts)
def audit_path(split: str) -> Path:
    return AUDIT_DIR / f"audit_{split}.csv"


def load_audit(split: str, audit_dir: Path = AUDIT_DIR):
    import pandas as pd

    from xraybench.data import checksum_for

    path = Path(audit_dir) / f"audit_{split}.csv"
    want = checksum_for(Path(audit_dir) / "checksums.sha256", path.name)
    if want is None or sha256_file(path) != want:
        raise SystemExit(f"{path.name}: missing or sha256 differs from audit_sets/checksums.sha256")
    return pd.read_csv(path, dtype={"study_id": str, "subject_id": str})


def selection():
    return P2.load_json(P2.SELECTION_JSON)


def chosen_ckpt(sel, model: str, seed: int) -> Optional[str]:
    return P2.chosen(sel, model, seed)


def c4lab_full_run(seed: int) -> Path:
    return P2.RUNS / f"c4lab_seed{seed}_full"


def c1_run(seed: int) -> Path:
    return P2.RUNS / f"c1_densenet121_224_seed{seed}"


# Experiment 2 Phase 7 wrote its test artefacts to separate test folders (exp2_pipeline TEST_*); D-E3-1
def c1_predictions(split: str) -> Path:
    return (P2.PREDICTIONS if split == "val" else P2.TEST_MERGED_DIR) / f"C1_{split}_seeds3.csv"


def ref_labels(split: str) -> Path:
    return (P2.LAB_DIR if split == "val" else P2.TEST_LAB_DIR) / f"ref_target_original_{split}.csv"


def labels_dir_for(seed: int, split: str) -> Path:
    """C4-lab injected-label folder: Phase 3 folder (train/val) or the Phase 7 test folder."""
    return P2.labels_dir(seed) if split != "test" else P2.RUNS / f"c4lab_labels_seed{seed}_test"


def c0_sources(model: str, seed: int, split: str, sel) -> Dict[str, Path]:
    """Experiment 2 original-condition generations and their CheXbert labels."""
    ck = chosen_ckpt(sel, model, seed) or "<selected-ckpt>"
    if split == "val":
        name = P2.sel_name(model, seed, ck)
    else:
        override = (P2.load_json(C0_TEST_SOURCES) or {}).get(f"{model}|{seed}")
        if override:
            return {"generations": REPO / override["generations"], "labels": REPO / override["labels"]}
        name = f"{model}_seed{seed}_test_{ck}"          # Phase 7 naming (confirm or override at Phase 7)
    if split == "test":
        return {"generations": P2.TEST_GEN_DIR / f"{name}.csv", "labels": P2.TEST_LAB_DIR / f"{name}.csv"}
    return {"generations": P2.GEN_DIR / f"{name}.csv", "labels": P2.LAB_DIR / f"{name}.csv"}


# ------------------------------------------------------------------ paths of Experiment 3 outputs
def cond_dir(split: str) -> Path:
    return E3R / "conditions" / split


def base_dir(split: str) -> Path:
    return cond_dir(split) / "base"


def cond_csv(split: str, model: str, seed: int) -> Path:
    return cond_dir(split) / f"{model}_seed{seed}.csv"


def pert_cache_dir(split: str) -> Path:
    return PERT_ROOT[split] / split


def realised_csv(split: str) -> Path:
    d = pert_cache_dir(split)
    return d.parent / f"{d.name}.realised.csv"


def cls_csv(split: str, model: str, seed: int) -> Path:
    return E3R / "classifiers" / split / f"{model}_seed{seed}.csv"


def gen_name(model: str, seed: int, split: str) -> str:
    return f"{model}_seed{seed}_{split}_exp3"


def gen_dir(split: str) -> Path:
    return E3R / "generations" / split


def lab_dir(split: str) -> Path:
    return E3R / "scoring" / "chexbert" / split


def rg_dir(split: str) -> Path:
    return E3R / "scoring" / "radgraph" / split


def metrics_json(split: str) -> Path:
    return RESULTS / f"audit_{split}_metrics.json"


# ------------------------------------------------------------------ jobs
@dataclass
class Ctx:
    split: str
    test_run: bool = False
    reason: Optional[str] = None
    allow_partial: bool = False
    reductions: Tuple[str, ...] = ()
    missing: List[str] = field(default_factory=list)


def _cpu(job_id, env, argv, outputs, desc, blocked=None, require_finished=False) -> P2.Job:
    return P2.Job(job_id, "cpu", env, argv, outputs, desc, blocked, require_finished, extra_env=dict(CPU_ENV))


def _gpu(job_id, env, argv, outputs, desc, blocked=None, require_finished=False) -> P2.Job:
    # expandable_segments is a torch>=2 allocator option; torch 1.12 (xraygpt env) rejects it (P12)
    extra = {} if env == "xraygpt" else {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    return P2.Job(job_id, "gpu", env, argv, outputs, desc, blocked, require_finished, extra_env=extra)


def _test_args(ctx: Ctx) -> List[str]:
    return ["--test-run", "--reason", ctx.reason or "<reason>"] if ctx.split == "test" else []


def stage_inputs(ctx: Ctx) -> List[P2.Job]:
    if ctx.split != "val":
        return []
    return [_cpu("pixel_stats_val", "xrb-llm", [WORKER, "pixel-stats", "--split", "val", "--out", rel(PIXEL_STATS),
                                                "--workers", "8"], [PIXEL_STATS],
                 "val-set pixel mean and SD of the stored images (B and N parameters; aggregate JSON)",
                 require_finished=True)]


def stage_base(ctx: Ctx) -> List[P2.Job]:
    s = ctx.split
    need = [audit_path(s), ref_labels(s), c1_predictions(s), PIXEL_STATS] + \
           [labels_dir_for(x, s) / f"{s}_labels.csv" for x in _d3().SEEDS]
    missing = [rel(p) for p in need if not Path(p).exists()]
    out = base_dir(s) / "base_summary.json"
    return [_cpu(f"build_base_{s}", "self", [SELF, "build-base", "--split", s, *_test_args(ctx)], [out],
                 "donors (S/PS, SW), FP/FN/COR draws and the perturbation manifest",
                 f"missing inputs: {', '.join(missing)}" if missing else None, require_finished=True)]


def stage_cache(ctx: Ctx) -> List[P2.Job]:
    s = ctx.split
    pert = base_dir(s) / "perturbations.csv"
    d = pert_cache_dir(s)
    blocked = None if pert.exists() else "perturbation manifest not built yet (conditions-base)"
    return [_gpu(f"cache_perturbed_{s}", "xrb-llm", [WORKER, "cache-perturbed", "--split", s, "--perturbations", rel(pert),
                                                     "--out", rel(d), *_test_args(ctx)],
                 [d / "meta.json", realised_csv(s)], "perturbed images -> exact P6 transform -> frozen ViT/Q-Former "
                 "features (realised geometry saved)", blocked, require_finished=True)]


def _pert_caches(split: str) -> List[str]:
    out = []
    if split == "test":
        out += ["--perturbed-cache", rel(pert_cache_dir("val"))]          # the blank image is split-independent
    return out + ["--perturbed-cache", rel(pert_cache_dir(split))]


def stage_classify(ctx: Ctx) -> List[P2.Job]:
    d3 = _d3()
    s = ctx.split
    sel = selection()
    real = realised_csv(s)
    studies = base_dir(s) / "studies.csv"
    jobs = []
    for model in ("C4-lab", "G1-cls", "C1"):
        for seed in d3.SEEDS:
            blocked = None if real.exists() else "perturbed cache not built yet"
            extra = []
            if model == "C4-lab":
                run = c4lab_full_run(seed)
            elif model == "C1":
                run = c1_run(seed)
            else:
                run = P2.discover_runs().get(("G1", seed))
                ck = P2.chosen(sel, "G1-cls", seed, "classifiers")
                if run is None or ck is None:
                    blocked = blocked or "G1-cls checkpoint selection (Exp 2 Phase 5) missing"
                extra = ["--checkpoint", ck or "<cls-selected-ckpt>"]
                run = run or Path("<runs/G1_seed*>")
            out = cls_csv(s, model, seed)
            jobs.append(_gpu(f"classify_{model}_seed{seed}_{s}", "xrb-llm",
                             [WORKER, "classify", "--split", s, "--model", model, "--seed", str(seed), "--run-dir",
                              rel(run), *extra, "--realised", rel(real), "--studies", rel(studies),
                              *_pert_caches(s), "--out", rel(out), *_test_args(ctx)],
                             [Path(str(out) + ".json"), out],
                             f"{model} seed {seed}: original + perturbed inputs ({'end-to-end labels' if model == 'C4-lab' else 'sensitivity'})",
                             blocked, require_finished=True))
    if s == "val":
        out_dir = E3R / "render_check_val"
        jobs.append(_cpu("render_check_val", "xrb-llm", [WORKER, "render-check", "--split", "val", "--realised", rel(real),
                                                         "--n", "20", "--out-dir", rel(out_dir)],
                         [out_dir / "check_019.png"], "local PNG overlays of 20 synthetic-box val images (author check, "
                         "DESIGN_DRAFT 12; never committed)", None if real.exists() else "perturbed cache not built"))
    return jobs


def stage_final(ctx: Ctx) -> List[P2.Job]:
    s = ctx.split
    d3 = _d3()
    need = [cls_csv(s, "C4-lab", x) for x in d3.SEEDS] + [base_dir(s) / "base_summary.json"]
    missing = [p for p in need if not p.exists()]
    out = cond_dir(s) / "conditions_summary.json"
    return [_cpu(f"build_final_{s}", "self", [SELF, "build-final", "--split", s, *_test_args(ctx)], [out],
                 "one condition manifest per (model, seed) incl. end-to-end rows; hashes",
                 "C4-lab end-to-end labels / base conditions missing" if missing else None, require_finished=True)]


def stage_generate(ctx: Ctx) -> List[P2.Job]:
    d3 = _d3()
    s = ctx.split
    sel = selection()
    runs = P2.discover_runs()
    jobs = []
    for model in d3.MODELS:
        for seed in d3.SEEDS:
            d = runs.get((model, seed))
            ck = chosen_ckpt(sel, model, seed)
            cpath = cond_csv(s, model, seed)
            blocked = None
            if d is None:
                blocked = f"run {model} seed {seed} not complete (Exp 2 Phase 4)"
                ctx.missing.append(f"{model} seed {seed}")
            elif ck is None:
                blocked = "phase5_selection.json missing (Exp 2 Phase 5)"
            elif not cpath.exists():
                blocked = "condition manifest not built yet (conditions-final)"
            name = gen_name(model, seed, s)
            pin = []
            sums = cond_dir(s) / "checksums.sha256"
            if cpath.exists() and sums.exists():
                from xraybench.data import checksum_for

                want = checksum_for(sums, cpath.name)
                pin = ["--conditions-sha256", want] if want else []
            argv = [GEN, "--source", "trained", "--run-dir", rel(d) if d else f"<runs/{model}_seed{seed}_*>",
                    "--checkpoint", ck or "<selected-ckpt>", "--split", s, "--conditions", rel(cpath), *pin,
                    *_pert_caches(s), *_test_args(ctx), "--out-dir", rel(gen_dir(s)), "--name", name]
            jobs.append(_gpu(f"gen_{name}", "xrb-llm", argv, [gen_dir(s) / f"{name}.json", gen_dir(s) / f"{name}.csv"],
                             f"{model} seed {seed}: every {s} condition row, one invocation (P8 continuous, bf16, b40)",
                             blocked, require_finished=True))
    return jobs


def stage_label(ctx: Ctx) -> List[P2.Job]:
    d3 = _d3()
    s = ctx.split
    jobs = []
    for model in d3.MODELS:
        for seed in d3.SEEDS:
            name = gen_name(model, seed, s)
            g = gen_dir(s) / f"{name}.csv"
            out = lab_dir(s) / f"{name}.csv"
            jobs.append(_gpu(f"chexbert_{name}", "xraygpt",
                             [EVAL, "chexbert-label", "--predictions", rel(g), "--out", rel(out), "--cache",
                              rel(lab_dir(s) / "chexbert_cache.npz"), "--device", "cuda"], [out],
                             f"CheXbert labels of {name} (row-aligned)", None if g.exists() else "generation pending"))
    return jobs


def stage_radgraph(ctx: Ctx) -> List[P2.Job]:
    d3 = _d3()
    s = ctx.split
    sel = selection()
    jobs = []
    for model in d3.MODELS:
        for seed in d3.SEEDS:
            name = gen_name(model, seed, s)
            g = gen_dir(s) / f"{name}.csv"
            c0 = c0_sources(model, seed, s, sel)["generations"]
            out = rg_dir(s) / f"{name}.csv"
            blocked = None if (g.exists() and c0.exists()) else "generation / Exp 2 C0 generation pending"
            jobs.append(_gpu(f"radgraph_{name}", "xrb-radgraph",
                             [WORKER, "radgraph-exp3", "--split", s, "--generations", rel(g), "--conditions",
                              rel(cond_csv(s, model, seed)), "--c0", rel(c0), "--device", "cuda", "--out", rel(out)],
                             [Path(str(out) + ".json"), out],
                             f"RadGraph F1 (partial) of {name}: C0r/S/PS/SW rows and C0 vs own/donor reference",
                             blocked, require_finished=True))
    return jobs


def stage_metrics(ctx: Ctx) -> List[P2.Job]:
    s = ctx.split
    out = metrics_json(s)
    jobs = [_cpu(f"metrics_{s}", "self", [SELF, "metrics", "--split", s, *_test_args(ctx)], [out],
                 "Experiment 3 endpoints (paired patient bootstrap, Holm families, gate table)",
                 None if lab_dir(s).exists() else "labels pending", require_finished=True)]
    if s == "val":
        jobs.append(_cpu("mdd_val", "self", [SELF, "mdd"], [MDD_JSON], "MDD for the test audit from audit_val "
                         "(DESIGN_DRAFT 10.5)", None if out.exists() else "val metrics pending", require_finished=True))
    return jobs


STAGES = [("inputs", stage_inputs), ("conditions-base", stage_base), ("cache", stage_cache),
          ("classify", stage_classify), ("conditions-final", stage_final), ("generate", stage_generate),
          ("label", stage_label), ("radgraph", stage_radgraph), ("metrics", stage_metrics)]


# ------------------------------------------------------------------ GPU estimate (DESIGN_DRAFT 14)
def eligibility_from_val() -> Optional[Dict[str, object]]:
    """FP / FN / COR / SW eligible counts on audit_val from the available val inputs (aggregate only;
    no model output of any Experiment 3 condition). None if inputs are missing."""
    try:
        inputs = gather_base_inputs("val")
    except (SystemExit, FileNotFoundError, KeyError, ValueError):
        return None
    d3 = _d3()
    audit = inputs["audit"]
    ids = audit["study_id"].tolist()
    fp, fn, cor, summ = d3.injection_tables(ids, inputs["ref"], inputs["uzero"], inputs["raw"], inputs["c1_mean"],
                                            inputs["c1_thr"], [inputs["labels"][s] for s in d3.SEEDS])
    sw = sw_donors(inputs)
    return {"n": len(ids), "eligible_fp": len(fp), "eligible_fn": len(fn), "eligible_cor": len(cor),
            "eligible_sw": int(sw["donor_study_id"].notna().sum())}


def estimate(eligible: Optional[Dict[str, object]] = None, *, occl_pairs: int = None) -> Dict[str, object]:
    """GPU hours per split and block; generation rows from condition manifests if built, else planned."""
    d3 = _d3()
    occl_pairs = occl_pairs or d3.PLANNING_OCCLUSION_PAIRS
    sizes = {"val": sum(d3.VAL_QUOTA.values()), "test": sum(d3.TEST_QUOTA.values())}
    nested = {split: {k: v.get(split, 0) for k, v in d3.NESTED.items()} for split in sizes}
    out: Dict[str, object] = {"rates": {"generation_s_per_row": d3.GEN_S_PER_STUDY, "model_load_s": d3.MODEL_LOAD_S,
                                        "cache_img_per_s": d3.CACHE_IMG_PER_S,
                                        "chexbert_texts_per_s": d3.CHEXBERT_TEXTS_PER_S,
                                        "radgraph_texts_per_s": d3.RADGRAPH_TEXTS_PER_S,
                                        "thermal_margin": d3.THERMAL_MARGIN},
                              "eligibility": eligible, "splits": {}}
    totals = {"upper": 0.0, "expected": 0.0}
    for split, n in sizes.items():
        sp = {}
        for mode in ("upper", "expected"):
            el = None
            if mode == "expected" and eligible:
                frac = {k: eligible[k] / eligible["n"] for k in ("eligible_fp", "eligible_fn", "eligible_cor",
                                                                  "eligible_sw")}
                el = {k: int(round(v * n)) for k, v in frac.items()}
            rows, gen_rows, rg_rows = {}, 0, 0
            for m in d3.MODELS:
                per = {}
                for seed in d3.SEEDS:
                    p = cond_csv(split, m, seed)
                    if p.exists():
                        import pandas as pd

                        c = pd.read_csv(p, usecols=["condition", "radgraph"])
                        per[seed] = int(len(c))
                        rg_rows += int(c["radgraph"].astype(int).sum())
                    else:
                        pr = d3.planned_rows(m, split, n, nested[split], occl_pairs, el)
                        per[seed] = sum(pr.values()) + (1 if split == "val" else 0)      # + val fill C0
                        rg_rows += sum(v for k, v in pr.items() if d3.CONDITION_BY_CODE[k].radgraph)
                rows[m] = per
                gen_rows += sum(per.values())
            n_inv = len(d3.MODELS) * len(d3.SEEDS)
            gen_h = (gen_rows * d3.GEN_S_PER_STUDY + n_inv * d3.MODEL_LOAD_S) / 3600
            n_img = (1 + n + nested[split]["synthetic_box"] * 2) if split == "val" else (n + occl_pairs * 4)
            cache_h = (n_img / d3.CACHE_IMG_PER_S + 300) / 3600
            n_cls_keys = (n * 2 + n_img)
            cls_h = 9 * (n_cls_keys / 200 + 60) / 3600
            label_h = (gen_rows / d3.CHEXBERT_TEXTS_PER_S + n_inv * 30) / 3600
            # RadGraph annotates each generated text in scope once (+ C0 outputs of the audit studies)
            rg_texts = rg_rows + n * len(d3.MODELS) * len(d3.SEEDS)
            rg_h = (rg_texts / d3.RADGRAPH_TEXTS_PER_S + n_inv * 60) / 3600
            central = gen_h + cache_h + cls_h + label_h + rg_h
            sp[mode] = {"generation_rows": gen_rows, "rows_per_model_seed": rows, "invocations": n_inv,
                        "gpu_h": {"generation": round(gen_h, 2), "feature_cache": round(cache_h, 2),
                                  "classifiers": round(cls_h, 2), "chexbert": round(label_h, 2),
                                  "radgraph": round(rg_h, 2), "central": round(central, 2),
                                  "planning_x1.15": round(central * d3.THERMAL_MARGIN, 2)}}
            totals[mode] += central
        out["splits"][split] = sp
    out["total_gpu_h"] = {m: {"central": round(v, 2), "planning_x1.15": round(v * d3.THERMAL_MARGIN, 2)}
                          for m, v in totals.items()}
    # DESIGN_DRAFT 14 reductions, in order, if a gate projects over the ceiling (generation rows only)
    red = {}
    for mode in totals:
        r1 = r2 = 0
        for split in sizes:
            n = sizes[split]
            el = (out["eligibility"] or {}) if mode == "expected" else {}
            sw = int(round(el["eligible_sw"] / el["n"] * n)) if el else n
            if split == "test":
                r1 += 2 * occl_pairs * len(d3.SEEDS)                      # G1 OR-blur + OI-blur
            r2 += (n + sw) * len(d3.SEEDS)                                # G0b S + SW
        h1 = r1 * d3.GEN_S_PER_STUDY / 3600 * d3.THERMAL_MARGIN
        h2 = r2 * d3.GEN_S_PER_STUDY / 3600 * d3.THERMAL_MARGIN
        red[mode] = {"R1_drop_blur_h": round(h1, 2), "R2_drop_G0b_S_SW_h": round(h2, 2),
                     "planning_after_R1": round(totals[mode] * d3.THERMAL_MARGIN - h1, 2),
                     "planning_after_R1_R2": round(totals[mode] * d3.THERMAL_MARGIN - h1 - h2, 2)}
    out["reductions"] = red
    out["ceiling_gpu_h"] = d3.GPU_CEILING_H
    out["within_ceiling"] = {m: bool(v * d3.THERMAL_MARGIN <= d3.GPU_CEILING_H) for m, v in totals.items()}
    return out


# ------------------------------------------------------------------ build-base
def _manifest_frame(split: str):
    import pandas as pd

    from xraybench import LABEL_COLUMNS, RAW_LABEL_COLUMNS
    from xraybench.data import verify_manifest

    verify_manifest(MANIFEST)
    cols = ["study_id", "subject_id", "dicom_id", "split", "view_position", *LABEL_COLUMNS, *RAW_LABEL_COLUMNS,
            "ledger_width_original", "ledger_height_original", "ledger_width_stored", "ledger_height_stored"]
    f = pd.read_csv(MANIFEST, usecols=cols, dtype={"study_id": str, "subject_id": str, "dicom_id": str})
    return f[f["split"] == split].reset_index(drop=True)


def _c1_mean(split: str, ids: Sequence[str]):
    """Seed-mean calibrated C1 probability and seed-mean calibrated F1-max threshold (14 labels)."""
    import numpy as np
    import pandas as pd

    from xraybench import LABELS, PROB_COLUMNS
    from xraybench.metrics import CalibrationMap

    preds = pd.read_csv(c1_predictions(split), dtype={"study_id": str})
    params = json.loads((P2.PREDICTIONS / "C1_params_val.json").read_text())
    Ps, Ts = [], []
    for s in _d3().SEEDS:
        e = params["seeds"][str(s)]
        p = preds[preds["seed"].astype(int) == s].set_index("study_id").loc[list(ids), list(PROB_COLUMNS)].to_numpy(float)
        Ps.append(CalibrationMap.from_dict(e["calibration"]).apply(p))
        block = e.get("thresholds_calibrated") or e["thresholds_uncalibrated"]
        Ts.append(np.array([block["f1"][n]["threshold"] for n in LABELS], dtype=float))
    return np.mean(Ps, axis=0), np.mean(Ts, axis=0)


def gather_base_inputs(split: str) -> Dict[str, object]:
    import numpy as np
    import pandas as pd

    from xraybench import CHEXBERT_COLUMNS, LABEL_COLUMNS, RAW_LABEL_COLUMNS
    from xraybench import generator_prompts as gp

    d3 = _d3()
    audit = load_audit(split)
    frame = _manifest_frame(split)
    ids = audit["study_id"].tolist()
    f = frame.set_index("study_id")
    labels = {}
    for s in d3.SEEDS:
        labels[s] = gp.InjectedLabels.from_labels_dir(labels_dir_for(s, split), split, seed=s).table
    ref = pd.read_csv(ref_labels(split), dtype={"study_id": str}).set_index("study_id")
    c1m, c1t = _c1_mean(split, ids)
    return {"split": split, "audit": audit, "frame": frame, "labels": labels,
            "ref_all": ref, "ref": ref.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy(int),
            "uzero": f.loc[ids, list(LABEL_COLUMNS)].to_numpy(int),
            "raw": f.loc[ids, list(RAW_LABEL_COLUMNS)].to_numpy(float), "c1_mean": c1m, "c1_thr": c1t}


def sw_donors(inputs):
    from xraybench import perturbations as pt

    d3 = _d3()
    audit, frame = inputs["audit"], inputs["frame"]
    rec = frame.set_index("study_id").loc[audit["study_id"]].reset_index()
    return pt.same_label_donor(rec, frame, inputs["labels"][d3.SEEDS[0]], seed=d3.SEED)


def _write_tracked_csv(path: Path, df) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return sha256_file(path)


def mscxr_occlusion_specs(audit, frame, *, seed: int):
    """(study, category) -> relevant + exclusion rects (stored pixels) for the audit's MS-CXR studies."""
    import pandas as pd

    from xraybench import perturbations as pt

    ms = pd.read_csv(MSCXR_CSV, usecols=["dicom_id", "category_name", "x", "y", "w", "h", "image_width",
                                         "image_height"], dtype={"dicom_id": str})
    f = frame.set_index("study_id")
    want = set(audit.loc[audit["mscxr"].astype(int) == 1, "study_id"])
    by_dicom = {f.loc[s, "dicom_id"]: s for s in want}
    ms = ms[ms["dicom_id"].isin(set(by_dicom))]
    specs, geometry = [], {"images": 0, "boxes": int(len(ms)), "checked": 0}
    for dicom, g in ms.groupby("dicom_id"):
        sid = by_dicom[dicom]
        row = f.loc[sid]
        orig = (int(row["ledger_width_original"]), int(row["ledger_height_original"]))
        stored = (int(row["ledger_width_stored"]), int(row["ledger_height_stored"]))
        pt.check_box_geometry((int(g["image_width"].iat[0]), int(g["image_height"].iat[0])), orig, stored)
        geometry["images"] += 1
        geometry["checked"] += 1
        shape = (stored[1], stored[0])
        boxes = g[["x", "y", "w", "h"]].to_dict("records")
        excl = pt.dilated_rects(boxes, orig, stored, shape)
        for cat, gc in g.groupby("category_name"):
            rel_ = pt.relevant_rects(gc[["x", "y", "w", "h"]].to_dict("records"), orig, stored, shape)
            specs.append((sid, str(cat), rel_, excl))
    if geometry["images"] != len(want):
        raise SystemExit(f"{len(want) - geometry['images']} MS-CXR audit studies have no MS-CXR box row")
    return specs, geometry


def synthetic_occlusion_specs(audit, frame, *, seed: int):
    from xraybench import perturbations as pt

    f = frame.set_index("study_id")
    specs = []
    for sid in audit.loc[audit["synthetic_box"].astype(int) == 1, "study_id"]:
        wh = (int(f.loc[sid, "ledger_width_stored"]), int(f.loc[sid, "ledger_height_stored"]))
        shape = (wh[1], wh[0])
        boxes = pt.synthetic_boxes(shape, seed=seed, key=sid)       # drawn in stored pixels (orig = stored)
        rel_ = pt.relevant_rects(boxes, wh, wh, shape)
        specs.append((sid, "synthetic", rel_, pt.dilated_rects(boxes, wh, wh, shape)))
    return specs


def cmd_build_base(args) -> int:
    import numpy as np
    import pandas as pd

    from xraybench import perturbations as pt
    from xraybench.evaluate import git_state, utc_now

    d3 = _d3()
    split = args.split
    if split == "test":
        refuse_test(args)
    inputs = gather_base_inputs(split)
    audit, frame = inputs["audit"], inputs["frame"]
    ids = audit["study_id"].tolist()
    stats_ = json.loads(PIXEL_STATS.read_text())
    if split == "val":
        sub = pd.read_csv(P2.VAL_SUBSET, dtype=str)
        pool = frame[frame["study_id"].isin(set(sub["study_id"]))]
    else:
        pool = frame
    donors_s = pt.shuffle_donors(audit, pool, seed=d3.SEED)
    sw = sw_donors(inputs).set_index("study_id")
    fp, fn, cor, inj_summary = d3.injection_tables(ids, inputs["ref"], inputs["uzero"], inputs["raw"],
                                                   inputs["c1_mean"], inputs["c1_thr"],
                                                   [inputs["labels"][s] for s in d3.SEEDS])
    donors = pd.DataFrame({"study_id": ids, "donor_S": donors_s.reindex(ids).to_numpy(),
                           "donor_SW": sw.reindex(ids)["donor_study_id"].to_numpy(),
                           "sw_candidates": sw.reindex(ids)["n_candidates"].to_numpy(),
                           "sw_jaccard": sw.reindex(ids)["jaccard"].to_numpy()})
    inj = pd.DataFrame({"study_id": ids,
                        "fp_label": [fp.get(s, (None, None))[0] for s in ids],
                        "fp_explicit_negation": [fp.get(s, (None, None))[1] for s in ids],
                        "fn_label": [fn.get(s) for s in ids], "cor_label": [cor.get(s) for s in ids]})
    rows = []
    if split == "val":
        rows.append({"key": "B", "kind": "blank", "study_id": "", "subject_id": "",
                     "params_json": json.dumps({"value": stats_["mean"], "shape": [1024, 1024]})})
    for r in audit.itertuples(index=False):
        rows.append({"key": d3.pert_key("noise", r.study_id), "kind": "noise", "study_id": r.study_id,
                     "subject_id": r.subject_id,
                     "params_json": json.dumps({"mean": stats_["mean"], "sd": stats_["sd"], "seed": d3.SEED})})
    geometry = None
    if split == "val":
        specs = synthetic_occlusion_specs(audit, frame, seed=d3.SEED)
        fills = ("mean",)
    else:
        specs, geometry = mscxr_occlusion_specs(audit, frame, seed=d3.SEED)
        fills = ("mean", "blur")
    subj = dict(zip(audit["study_id"], audit["subject_id"]))
    for sid, cat, rel_, excl in specs:
        for region in ("OR", "OI"):
            for fill in fills:
                rows.append({"key": d3.pert_key("occlusion", sid, cat, region, fill), "kind": "occlusion",
                             "study_id": sid, "subject_id": subj[sid],
                             "params_json": json.dumps({"region": region, "fill": fill,
                                                        "relevant_rects": [list(x) for x in rel_],
                                                        "exclusion_rects": [list(x) for x in excl],
                                                        "seed": d3.SEED, "match_key": f"{sid}|{cat}"})})
    pert = pd.DataFrame(rows)
    studies = pd.DataFrame({"study_id": sorted(set(ids) | set(donors["donor_S"].dropna()))})
    out = base_dir(split)
    hashes = {"donors.csv": _write_tracked_csv(out / "donors.csv", donors),
              "injections.csv": _write_tracked_csv(out / "injections.csv", inj),
              "perturbations.csv": _write_tracked_csv(out / "perturbations.csv", pert),
              "studies.csv": _write_tracked_csv(out / "studies.csv", studies)}
    summary = {"split": split, "audit_sha256": sha256_file(audit_path(split)), "n_audit": len(ids),
               "pixel_stats": {k: stats_[k] for k in ("mean", "sd", "n_images")},
               "donors_S": {"n": int(donors["donor_S"].notna().sum()), "pool": "val selection subset" if split == "val"
                            else "full test", "distinct": int(donors["donor_S"].nunique())},
               "donors_SW": {"eligible": int(donors["donor_SW"].notna().sum()),
                             "excluded_no_donor": int(donors["donor_SW"].isna().sum()),
                             "jaccard_mean": float(np.nanmean(donors["sw_jaccard"].to_numpy(float)))
                             if donors["donor_SW"].notna().any() else None},
               "injections": inj_summary, "perturbations": pert["kind"].value_counts().to_dict(),
               "occlusion_pairs": len(specs), "box_geometry": geometry,
               "inputs": {"c4lab_label_manifests": {str(s): sha256_file(labels_dir_for(s, split) / "label_manifest.json")
                                                    for s in d3.SEEDS},
                          "ref_labels": sha256_file(ref_labels(split)), "c1_predictions": sha256_file(c1_predictions(split)),
                          "c1_params": sha256_file(P2.PREDICTIONS / "C1_params_val.json")},
               "implementation_choices": d3.IMPLEMENTATION_CHOICES, "files_sha256": hashes, "code": git_state(),
               "finished_utc": utc_now()}
    (out / "base_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ("split", "n_audit", "donors_SW", "perturbations", "occlusion_pairs")}
                     | {"fp": inj_summary["fp"]["n"], "fn": inj_summary["fn"]["n"], "cor": inj_summary["cor"]["n"]},
                     default=str))
    return 0


# ------------------------------------------------------------------ build-final
def cmd_build_final(args) -> int:
    import pandas as pd

    from xraybench.evaluate import git_state, utc_now

    d3 = _d3()
    split = args.split
    if split == "test":
        refuse_test(args)
    inputs_audit = load_audit(split)
    base = base_dir(split)
    donors = pd.read_csv(base / "donors.csv", dtype=str, keep_default_na=False)
    inj = pd.read_csv(base / "injections.csv", dtype=str, keep_default_na=False)
    real = pd.read_csv(realised_csv(split), dtype=str, keep_default_na=False)
    ok = set(real.loc[real["ok"] == "1", "key"])
    from xraybench import generator_prompts as gp

    labels = {s: gp.InjectedLabels.from_labels_dir(labels_dir_for(s, split), split, seed=s).table for s in d3.SEEDS}
    e2e = {}
    for s in d3.SEEDS:
        c = pd.read_csv(cls_csv(split, "C4-lab", s), dtype={"key": str, "study_id": str})
        c = c[~c["key"].str.startswith("orig|")]
        e2e[s] = d3.labels_from_pred_frame(c, key_col="key")
    if split == "test":       # the blank image's end-to-end labels come from the val classify run
        for s in d3.SEEDS:
            cv = pd.read_csv(cls_csv("val", "C4-lab", s), dtype={"key": str})
            e2e[s].update(d3.labels_from_pred_frame(cv[cv["key"] == "B"], key_col="key"))
    occl: Dict[Tuple[str, str, str, str], str] = {}
    excluded_pairs = 0
    occ = real[real["kind"] == "occlusion"]
    levels: Dict[Tuple[str, str], str] = {}
    diffs: Dict[Tuple[str, str], float] = {}
    if "level" in occ.columns:
        for k, lv, df_ in zip(occ["key"], occ["level"], occ["abs_intensity_diff"]):
            _, sid_, cat_, region_, _ = k.split("|")
            if region_ == "OI" and lv:
                levels[(sid_, cat_)] = lv
                if df_ not in ("", "nan", "None"):
                    diffs[(sid_, cat_)] = float(df_)
    for k in occ["key"]:
        _, sid, cat, region, fill = k.split("|")
        partner = "|".join(["occlusion", sid, cat, "OI" if region == "OR" else "OR", fill])
        if k in ok and partner in ok:
            occl[(sid, cat, region, fill)] = k
        elif region == "OR":
            excluded_pairs += 1
    fp = {r.study_id: (r.fp_label, int(float(r.fp_explicit_negation))) for r in inj.itertuples() if r.fp_label}
    fn = {r.study_id: r.fn_label for r in inj.itertuples() if r.fn_label}
    cor = {r.study_id: r.cor_label for r in inj.itertuples() if r.cor_label}
    fill_c0 = (inputs_audit.loc[inputs_audit["source"] == "val_fill", "study_id"].tolist()
               if "source" in inputs_audit.columns else [])
    ci = d3.ConditionInputs(split=split, audit=inputs_audit, prompt_labels=labels,
                            donors_S=dict(zip(donors["study_id"], donors["donor_S"])),
                            donors_SW={a: (b or None) for a, b in zip(donors["study_id"], donors["donor_SW"])},
                            fp=fp, fn=fn, cor=cor, occlusion_keys=occl, e2e_labels=e2e, fill_c0=fill_c0,
                            occlusion_levels=levels, occlusion_diffs=diffs)
    summary = {"split": split, "models": {}, "excluded_occlusion_pairs_no_irrelevant_match": excluded_pairs,
               "n_occlusion_keys": len(occl),
               "irrelevant_region_levels_A_E3_1": pd.Series(list(levels.values()), dtype=str).value_counts().to_dict()}
    lines = []
    for m in d3.MODELS:
        for s in d3.SEEDS:
            df = d3.build_condition_frame(m, s, ci)
            bad = df["pert_key"].notna() & (df["pert_key"] != "") & ~df["pert_key"].isin(ok | {"B"})
            if bad.any():
                raise SystemExit(f"{m} seed {s}: {int(bad.sum())} rows reference unrealised perturbations")
            h = _write_tracked_csv(cond_csv(split, m, s), df)
            lines.append(f"{h}  {cond_csv(split, m, s).name}")
            summary["models"].setdefault(m, {})[str(s)] = {"rows": int(len(df)), "sha256": h,
                                                           "per_condition": df["condition"].value_counts().to_dict()}
    (cond_dir(split) / "checksums.sha256").write_text("\n".join(lines) + "\n")
    summary.update({"code": git_state(), "finished_utc": utc_now()})
    (cond_dir(split) / "conditions_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({m: {s: v["rows"] for s, v in per.items()} for m, per in summary["models"].items()}))
    return 0


# ------------------------------------------------------------------ metrics
def load_audit_data(split: str, *, policy: str = "u_zero"):
    import numpy as np
    import pandas as pd

    from xraybench import CHEXBERT_COLUMNS, LABEL_COLUMNS
    from xraybench import exp3_metrics as M
    from xraybench import generator_prompts as gp

    d3 = _d3()
    audit = load_audit(split)
    frame = _manifest_frame(split).set_index("study_id")
    ref = pd.read_csv(ref_labels(split), dtype={"study_id": str}).set_index("study_id")
    ref_codes = {s: ref.loc[s, list(CHEXBERT_COLUMNS)].to_numpy(int) for s in ref.index}
    uz = {s: frame.loc[s, list(LABEL_COLUMNS)].to_numpy(int) for s in audit["study_id"]}
    sel = selection()
    runs = {}
    for m in d3.MODELS:
        for s in d3.SEEDS:
            name = gen_name(m, s, split)
            gpath, lpath = gen_dir(split) / f"{name}.csv", lab_dir(split) / f"{name}.csv"
            if not gpath.exists() or not lpath.exists():
                continue
            cond = pd.read_csv(cond_csv(split, m, s), dtype=str, keep_default_na=False)
            gen = pd.read_csv(gpath, dtype={"study_id": str, "row_key": str}, usecols=["study_id", "row_key"])
            lab = pd.read_csv(lpath, dtype={"study_id": str})
            if list(gen["row_key"]) != list(cond["row_key"]) or list(lab["study_id"]) != list(cond["study_id"]):
                raise SystemExit(f"{name}: generation / label rows are not aligned with the condition manifest")
            codes = lab[list(CHEXBERT_COLUMNS)].to_numpy(int)
            src = c0_sources(m, s, split, sel)
            c0l = pd.read_csv(src["labels"], dtype={"study_id": str}).set_index("study_id")
            c0 = {sid: c0l.loc[sid, list(CHEXBERT_COLUMNS)].to_numpy(int) for sid in c0l.index}
            for i in np.flatnonzero(cond["condition"].to_numpy() == "C0"):       # val fill studies
                c0[cond["study_id"].iat[i]] = codes[i]
            keep = cond["condition"] != "C0"
            rg = None
            rpath = rg_dir(split) / f"{name}.csv"
            if rpath.exists():
                rg = pd.read_csv(rpath, dtype={"row_key": str})
            runs[(m, s)] = M.RunRows(m, s, cond[keep].reset_index(drop=True), codes[keep.to_numpy()], c0, rg)
    labels = {s: gp.InjectedLabels.from_labels_dir(labels_dir_for(s, split), split, seed=s).table for s in d3.SEEDS}
    classifiers = {}
    for m in ("G1-cls", "C4-lab", "C1"):
        for s in d3.SEEDS:
            p = cls_csv(split, m, s)
            if p.exists():
                df = pd.read_csv(p, dtype={"key": str, "study_id": str})
                pv = cls_csv("val", m, s)
                if split == "test" and pv.exists():       # the blank image is split-independent (val cache)
                    v = pd.read_csv(pv, dtype={"key": str, "study_id": str})
                    df = pd.concat([df, v[v["key"] == "B"]], ignore_index=True)
                classifiers[(m, s)] = df
    return M.AuditData(split, audit, ref_codes, uz, runs, labels, classifiers, policy)


def cmd_metrics(args) -> int:
    from xraybench import exp3_metrics as M
    from xraybench.evaluate import git_state, guard_split_access, utc_now

    access = None
    if args.split == "test":
        refuse_test(args)
        access = guard_split_access("test", True, args.reason, experiment="experiment3", analysis="evaluate",
                                    model_id="exp3_all")
    out = {}
    for policy in ("u_zero", "u_ones"):
        data = load_audit_data(args.split, policy=policy)
        out[policy] = M.compute_all(data, n_boot=args.n_boot)
    res = {"experiment": "experiment3", "split": args.split, "primary_policy": "u_zero", "results": out,
           "test_access_id": access, "code": git_state(), "finished_utc": utc_now()}
    p = Path(args.out or metrics_json(args.split))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(M.to_json(res))
    prim = out["u_zero"]["primary"]
    print(json.dumps({"out": rel(p), "primary_delta": prim.get("delta", {}).get("point"),
                      "n_units": prim.get("n_units")}))
    return 0


def cmd_mdd(args) -> int:
    """DESIGN_DRAFT 10.5: SD of the per-pair primary difference on audit_val, projected to audit_test.

    audit_val has one study per patient, so the intra-patient correlation is not estimable there;
    the MDD is reported for a prespecified ICC grid (0, 0.1, 0.3, 0.5) with the audit_test cluster
    structure (m* from its patient counts), and the largest value is the conservative MDD."""
    import numpy as np

    from xraybench import exp3_metrics as M
    from xraybench import stats
    from xraybench.evaluate import git_state, utc_now

    data = load_audit_data("val")
    a = M.collect(data, "G3", M.injection_units(data, "FP", "ovr_fp"))
    b = M.collect(data, "G1", M.injection_units(data, "FP", "ovr_fp"))
    common = [u for u in a.units if u in set(b.units)]
    ra, rb = M.restrict(a, common), M.restrict(b, common)
    d = np.mean([rb.num[s] for s in sorted(rb.num)], axis=0) - np.mean([ra.num[s] for s in sorted(ra.num)], axis=0)
    at = load_audit("test")
    m = at.groupby("subject_id").size().to_numpy(float)
    m_star = float((m ** 2).sum() / m.sum())
    frac = len(common) / max(len(data.audit), 1)
    n_test = int(round(frac * len(at)))
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else float("nan")
    grid = {}
    for icc in (0.0, 0.1, 0.3, 0.5):
        deff = 1 + (m_star - 1) * icc
        grid[str(icc)] = stats.mdd_from_sd(sd / math.sqrt(max(n_test / deff, 1)))
    rec = {"endpoint": "OVR-FP G1 - G3 (primary)", "alpha": 0.05, "power": 0.80, "val_pairs": len(common),
           "sd_per_pair_delta": sd, "test_pairs_projected": n_test, "test_m_star": m_star, "mdd_by_icc": grid,
           "mdd_conservative": max(grid.values()), "icc_note": "not estimable on audit_val (one study per patient)",
           "code": git_state(), "finished_utc": utc_now()}
    MDD_JSON.parent.mkdir(parents=True, exist_ok=True)
    MDD_JSON.write_text(json.dumps(rec, indent=1))
    print(json.dumps({"mdd_conservative": rec["mdd_conservative"], "val_pairs": len(common)}))
    return 0


# ------------------------------------------------------------------ CLI
def print_summary(split: str, jobs_by_stage: Dict[str, List[P2.Job]], est: Dict[str, object]) -> None:
    n = sum(len(v) for v in jobs_by_stage.values())
    gpu = sum(1 for v in jobs_by_stage.values() for j in v if j.resource == "gpu")
    print(f"\n[{split}] jobs: {n} (gpu {gpu}, cpu {n - gpu}); by stage: "
          + ", ".join(f"{k} {len(v)}" for k, v in jobs_by_stage.items()))
    sp = est["splits"][split]
    for mode in ("upper", "expected"):
        if mode in sp:
            print(f"[{split}] GPU-h ({mode}): {json.dumps(sp[mode]['gpu_h'])}; generation rows {sp[mode]['generation_rows']}")
    print(f"total GPU-h (both splits, planning x1.15): {json.dumps({m: v['planning_x1.15'] for m, v in est['total_gpu_h'].items()})}; "
          f"ceiling {est['ceiling_gpu_h']}")


def cmd_run(args) -> int:
    split = args.phase
    if not args.dry_run:
        busy = exp2_queue_busy()
        if busy:
            print(f"refused: Experiment 2 queue lock {busy} is held (Experiment 2 runs first)", file=sys.stderr)
            return 75
    if split == "test":
        print_test_plan()
        if not args.dry_run:
            refuse_test(args)
    elif args.test_run:
        raise SystemExit("--test-run is only for --phase test")
    ctx = Ctx(split, args.test_run, args.reason, args.allow_partial)
    if args.dry_run:
        busy = exp2_queue_busy()
        if busy:
            print(f"[dry-run] note: Experiment 2 queue lock {busy} is held; a real run would be refused now")
        if split == "test":
            problems = test_preconditions(args.test_run, args.reason)
            print(f"[dry-run] test preconditions: {'all met' if not problems else '; '.join(problems)}")
    runner = P2.Runner(f"exp3_{split}", ctx, args.dry_run, logs=LOGS, phase4_busy=lambda: exp2_queue_busy() is not None)
    rc = runner.run(STAGES)
    if args.dry_run:
        by_stage = {name: fn(Ctx(split, args.test_run, args.reason)) for name, fn in STAGES}
        print_summary(split, by_stage, estimate(eligibility_from_val()))
    return rc


def cmd_estimate(args) -> int:
    el = eligibility_from_val()
    est = estimate(el)
    print(json.dumps(est, indent=1) if args.verbose else json.dumps(
        {"eligibility_audit_val": el, "total_gpu_h": est["total_gpu_h"], "ceiling_gpu_h": est["ceiling_gpu_h"],
         "within_ceiling": est["within_ceiling"], "reductions": est["reductions"],
         "per_split_planning": {s: {m: v[m]["gpu_h"]["planning_x1.15"] for m in v} for s, v in est["splits"].items()}},
        indent=1))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(est, indent=1))
    return 0 if all(est["within_ceiling"].values()) else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--arm" in argv:              # A-E3-2: arm E has its own planner; G1 (default) is unchanged
        i = argv.index("--arm")
        arm, argv = (argv[i + 1] if i + 1 < len(argv) else ""), argv[:i] + argv[i + 2:]
        if arm == "E":
            import run_experiment3_arm_e as arm_e

            return arm_e.main(argv)
        if arm != "G1":
            raise SystemExit("--arm must be G1 or E")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="plan and run (or --dry-run print) one phase")
    r.add_argument("--phase", required=True, choices=("val", "test"))
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--allow-partial", action="store_true")
    r.add_argument("--test-run", action="store_true")
    r.add_argument("--reason", default=None)
    for name in ("build-base", "build-final", "metrics"):
        q = sub.add_parser(name)
        q.add_argument("--split", required=True, choices=("val", "test"))
        q.add_argument("--test-run", action="store_true")
        q.add_argument("--reason", default=None)
        if name == "metrics":
            q.add_argument("--n-boot", type=int, default=2000)
            q.add_argument("--out", default=None)
    sub.add_parser("mdd")
    e = sub.add_parser("estimate")
    e.add_argument("--json", default=None)
    e.add_argument("--verbose", action="store_true")
    sub.add_parser("test-plan")
    args = ap.parse_args(argv)
    if args.cmd in ("build-base", "build-final", "metrics") and args.split == "val" and args.test_run:
        raise SystemExit("--test-run is only for --split test")
    return {"run": cmd_run, "build-base": cmd_build_base, "build-final": cmd_build_final, "metrics": cmd_metrics,
            "mdd": cmd_mdd, "estimate": cmd_estimate, "test-plan": lambda a: print_test_plan()}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
