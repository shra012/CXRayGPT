#!/usr/bin/env python3
"""Experiment 2b step 1 (G1-C2lab): sequential job queue, A13 selection and the go/no-go summary.

Pre-registration: ``experiments/experiment2b/DESIGN.md``. VAL ONLY: no job reads the test split
and nothing calls the ``xraybench`` guard with ``--test-run``.

Stages (each job is skip-if-done, so a restart resumes after the last finished job):

1. ``folds``      5 C2-lab fold models (``exp2b_cnn_crossfit.py train-fold``; GPU, base env)
2. ``labels``     label set in the C4-lab format + D1 label quality vs C4-lab seed 20261015 (CPU)
3. ``train``      G1 recipe with the C2-lab labels, seed 20261015 (``train_generator.py``; GPU, xrb-llm)
4. ``generate``   val selection subset at ckpt50 and ckpt100 (``generate_reports.py``; P7/P8 settings,
                  allocator cap 12,288 MiB), CheXbert labels (GPU, xraygpt env), val-subset CheXbert F1
5. ``select``     A13: higher val-subset CheXbert micro-F1-14, ties -> ckpt100
6. ``score``      RadGraph F1 of both checkpoints (GPU, xrb-radgraph; private copy of the Exp 2
                  annotation cache), per-arm evaluations, paired comparison vs G1 seed 20261015,
                  D2 label-copy diagnostics (CPU)
7. ``summary``    ``experiments/experiment2b/step1_results.json`` (aggregates; go/no-go rule)

The runner is the Experiment 2 one (``exp2_pipeline.Runner``) with three step-1 rules: before a GPU
job the GPU must hold < 2,560 MiB (other usage <= ~2.5 GB; wait up to 2 h, then stop); nvidia-smi
is logged every 10 s per GPU job to ``experiments/experiment2b/logs/gpu_monitor_step1_<job>.log``;
an unfinished trainer run directory is moved aside (``.incomplete-<UTC>``) before its job reruns.
The queue stops when a job's nvidia-smi or torch peak exceeds 14,848 MiB, on a non-zero exit or on
a signal. Status: ``experiments/experiment2b/logs/step1_queue.status``.

Usage (base env)::

  python scripts/exp2b_step1.py run --dry-run
  setsid nohup python scripts/exp2b_step1.py run > experiments/experiment2b/logs/step1_queue.out 2>&1 &
"""
from __future__ import annotations

import os
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import exp2_pipeline as P2  # noqa: E402
from exp2_pipeline import Job, rel, utc  # noqa: E402

E2B = REPO / "experiments" / "experiment2b"
RUNS = E2B / "runs"
LOGS = E2B / "logs"
GEN_DIR = RUNS / "generations"
SCORING = RUNS / "scoring"
LAB_DIR = SCORING / "chexbert"
RG_DIR = SCORING / "radgraph"
EVAL_DIR = SCORING / "eval"
DIAG_DIR = SCORING / "diagnostics"
SEL_JSON = SCORING / "selection.json"
RG_CACHE = RUNS / "scorer_cache" / "radgraph_radgraph_annotations.json.gz"
HARNESS_JSONL = SCORING / "harness_runs.jsonl"
RESULTS_JSON = E2B / "step1_results.json"
SEED = int(os.environ.get("XRB_SEED", "20261015"))   # confirmation seeds (AMENDMENT_SEEDS_2026-12-04.md); default = screen seed
SFX = "" if SEED == 20261015 else f"_seed{SEED}"     # keeps every seed-20261015 path unchanged
STATUS = LOGS / f"step1_queue{SFX}.status"

K = 5
VARIANT = "G1-C2lab"
FOLD_RUN = "c2lab_seed{s}_fold{k}"
LABELS_DIR = RUNS / f"c2lab_labels_seed{SEED}"
GEN_RUN = RUNS / f"{VARIANT}_seed{SEED}"
C2_FULL = P2.RUNS / f"c2_convnext_tiny_224_seed{SEED}"
C4LAB_LABELS = P2.RUNS / f"c4lab_labels_seed{SEED}"
VAL_SUBSET = P2.VAL_SUBSET
REF_PRIMARY, REF_SENS = P2.REF_PRIMARY, P2.REF_SENS
E2_RG_CACHE = REPO / "experiments" / "experiment2" / "scorer_cache" / "radgraph_radgraph_annotations.json.gz"
GEN_VRAM_CAP_MIB = 12288          # DESIGN.md section 7 (memory setting only)
IDLE_MAX_MIB = 2560               # GPU memory in use before a GPU job (other usage <= ~2.5 GB)
IDLE_WAIT_S = 7200
CROSSFIT = "scripts/exp2b_cnn_crossfit.py"
SELF = "scripts/exp2b_step1.py"
GO_DELTA = 0.02                   # DESIGN.md section 5
SMI_QUERY = ("timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm,clocks.current.memory,"
             "power.draw,clocks_event_reasons.active,clocks_event_reasons.sw_thermal_slowdown,"
             "clocks_event_reasons.hw_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_power_cap")


def gen_name(ck: str) -> str:
    return f"{VARIANT}_seed{SEED}_valsel_{ck}"


def comparator(selection_path: Path = P2.SELECTION_JSON) -> Dict[str, object]:
    """G1 seed 20261015 at its Exp 2 A13 checkpoint: existing val-subset outputs (read only)."""
    sel = P2.load_json(selection_path) or {}
    ck = P2.chosen(sel, "G1", SEED)
    if ck is None:
        raise SystemExit("Exp 2 phase5_selection.json has no G1 seed 20261015 choice")
    name = P2.sel_name("G1", SEED, ck)
    return {"model": "G1", "seed": SEED, "checkpoint": ck, "name": name,
            "generations": P2.GEN_DIR / f"{name}.csv", "chexbert": P2.LAB_DIR / f"{name}.csv",
            "radgraph": P2.RG_DIR / f"{name}.csv", "labels_dir": C4LAB_LABELS}


# ------------------------------------------------------------------ jobs
def _gpu_record_job(jid, env, argv, record: Path, desc: str, clean_dir: Optional[Path] = None, **kw) -> Job:
    j = Job(jid, "gpu", env, argv, [record], desc, require_finished=True, **kw)
    j.clean_dir = clean_dir        # moved aside before the job runs if unfinished
    return j


def stage_folds(_ctx) -> List[Job]:
    jobs = []
    for k in range(1, K + 1):
        rid = FOLD_RUN.format(s=SEED, k=k)
        d = RUNS / rid
        jobs.append(_gpu_record_job(
            f"fold{k}", "base", [CROSSFIT, "train-fold", "--fold", str(k), "--seed", str(SEED), "--runs-dir", rel(RUNS),
                                 "--run-id", rid], d / "run_record.json",
            f"C2-lab fold {k}: ConvNeXt-T (P2) on locked train minus fold-{k} generator patients, fixed 4 epochs",
            clean_dir=d))
    return jobs


def stage_labels(_ctx) -> List[Job]:
    argv = [CROSSFIT, "assemble-labels", "--seed", str(SEED), "--full-run", rel(C2_FULL), "--labels-dir", rel(LABELS_DIR)]
    for k in range(1, K + 1):
        argv += ["--fold-run", f"{k}={rel(RUNS / FOLD_RUN.format(s=SEED, k=k))}"]
    lq = DIAG_DIR / f"label_quality{SFX}.json"
    return [Job("assemble_labels", "cpu", "base", argv, [LABELS_DIR / "label_manifest.json"],
                "C2-lab label set (C4-lab format): 5 OOF folds + full C2 val labels at its frozen P1 params"),
            Job("label_quality", "cpu", "base",
                [CROSSFIT, "label-quality", "--source", f"C2-lab={rel(LABELS_DIR)}:{rel(RUNS)}",
                 "--source", f"C4-lab={rel(C4LAB_LABELS)}:{rel(P2.RUNS)}", "--out", rel(lq)], [lq],
                "D1: OOF and val label quality vs manifest U-Zero, C2-lab vs C4-lab (aggregates)",
                require_finished=True)]


def stage_train(_ctx) -> List[Job]:
    argv = ["scripts/train_generator.py", "--variant", "G1", "--seed", str(SEED), "--labels-dir", rel(LABELS_DIR),
            "--micro-batch", "8", "--effective-batch", "16", "--precision", "bf16", "--runs-dir", rel(RUNS),
            "--run-id", GEN_RUN.name, "--purpose", "Exp 2b step 1: G1-C2lab (G1 recipe, C2-lab injected labels)"]
    j = _gpu_record_job("train_G1-C2lab", "xrb-llm", argv, GEN_RUN / "run_record.json",
                        "G1 recipe (P3/P7), seed 20261015, C2-lab cross-fitted training labels", clean_dir=GEN_RUN)
    j.outputs.append(GEN_RUN / "ckpt100.pt")
    return [j]


def _gen_job(ck: str) -> Job:
    name = gen_name(ck)
    argv = ["scripts/generate_reports.py", "--source", "trained", "--run-dir", rel(GEN_RUN), "--checkpoint", ck,
            "--labels-dir", rel(LABELS_DIR), "--study-list", rel(VAL_SUBSET), "--vram-cap-mib", str(GEN_VRAM_CAP_MIB),
            "--out-dir", rel(GEN_DIR), "--name", name]
    return Job(f"gen_{name}", "gpu", "xrb-llm", argv, [GEN_DIR / f"{name}.json", GEN_DIR / f"{name}.csv"],
               f"{VARIANT} {ck}: 2,500-study val selection subset (P7/P8 decoding)", require_finished=True)


def _chexbert_job(name: str) -> Job:
    return Job(f"chexbert_{name}", "gpu", "xraygpt",
               [P2.EVAL, "chexbert-label", "--predictions", rel(GEN_DIR / f"{name}.csv"), "--out", rel(LAB_DIR / f"{name}.csv"),
                "--cache", rel(LAB_DIR / "chexbert_cache.npz"), "--device", "cuda"], [LAB_DIR / f"{name}.csv"],
               f"CheXbert labels of {name}")


def _eval_args(out: Path) -> List[str]:
    return ["--experiment", "experiment2b", "--runs-jsonl", rel(HARNESS_JSONL), "--out", rel(out)]


def stage_generate(_ctx) -> List[Job]:
    jobs = []
    for ck in P2.CKPTS:
        name = gen_name(ck)
        out = EVAL_DIR / f"{name}.json"
        jobs += [_gen_job(ck), _chexbert_job(name),
                 Job(f"eval_{name}", "cpu", "base",
                     [P2.EVAL, "evaluate", "--split", "val", "--gen-labels", rel(LAB_DIR / f"{name}.csv"),
                      "--ref-labels", rel(REF_PRIMARY), "--study-list", rel(VAL_SUBSET), *_eval_args(out)], [out],
                     f"val-subset CheXbert F1 of {name} (A13 input)")]
    return jobs


def stage_select(_ctx) -> List[Job]:
    return [Job("select", "cpu", "base", [SELF, "select"], [SEL_JSON], "A13: higher val-subset CheXbert micro-F1-14; "
                "ties -> ckpt100", require_finished=True)]


def stage_score(_ctx) -> List[Job]:
    jobs: List[Job] = [Job("radgraph_cache_copy", "cpu", "base", [SELF, "copy-radgraph-cache"], [RG_CACHE],
                           "private copy of the Exp 2 RadGraph annotation cache (Exp 2 cache stays untouched)")]
    for ck in P2.CKPTS:
        name = gen_name(ck)
        jobs.append(Job(f"radgraph_{name}", "gpu", "xrb-radgraph",
                        [P2.EVAL, "radgraph-score", "--predictions", rel(GEN_DIR / f"{name}.csv"), "--split", "val",
                         "--reference-column", "report_target", "--out", rel(RG_DIR / f"{name}.csv"), "--cache",
                         rel(RG_CACHE), "--device", "cuda"], [RG_DIR / f"{name}.csv"],
                        f"RadGraph F1 (radgraph, partial primary) of {name} vs report_target (P9)"))
    sel = P2.load_json(SEL_JSON)
    if not sel:
        return jobs + [Job("compare", "cpu", "base", [], [], "paired comparison", blocked="needs selection.json")]
    ck = sel["chosen"]
    comp = comparator()
    full_eval = []
    for ckx in P2.CKPTS:
        name = gen_name(ckx)
        full_eval.append((name, LAB_DIR / f"{name}.csv", RG_DIR / f"{name}.csv"))
    full_eval.append((comp["name"], comp["chexbert"], comp["radgraph"]))
    for name, lab, rg in full_eval:
        out = EVAL_DIR / f"full_{name}.json"
        jobs.append(Job(f"evalfull_{name}", "cpu", "base",
                        [P2.EVAL, "evaluate", "--split", "val", "--gen-labels", rel(lab), "--ref-labels", rel(REF_PRIMARY),
                         "--ref-labels-sensitivity", f"report_target={rel(REF_SENS)}", "--radgraph-scores", rel(rg),
                         "--study-list", rel(VAL_SUBSET), *_eval_args(out)], [out],
                        f"{name}: CheXbert F1 (U-Zero/U-Ones, target_original + report_target refs) and RadGraph F1"))
    cmp_out = EVAL_DIR / f"compare_{VARIANT}_vs_G1_seed{SEED}.json"
    jobs.append(Job("compare", "cpu", "base",
                    [P2.EVAL, "compare", "--split", "val", "--gen-labels-a", rel(comp["chexbert"]),
                     "--gen-labels-b", rel(LAB_DIR / f"{gen_name(ck)}.csv"), "--radgraph-scores-a", rel(comp["radgraph"]),
                     "--radgraph-scores-b", rel(RG_DIR / f"{gen_name(ck)}.csv"), "--ref-labels", rel(REF_PRIMARY),
                     "--study-list", rel(VAL_SUBSET), *_eval_args(cmp_out)], [cmp_out],
                    f"paired patient bootstrap (B=2000): B = {VARIANT} {ck} minus A = G1 seed {SEED} {comp['checkpoint']}"))
    for tag, lab, ldir in (("G1", comp["chexbert"], comp["labels_dir"]),
                           (VARIANT, LAB_DIR / f"{gen_name(ck)}.csv", LABELS_DIR)):
        out = DIAG_DIR / f"copy_{tag}.json"
        jobs.append(Job(f"copy_{tag}", "cpu", "base",
                        [CROSSFIT, "copy-diagnostics", "--gen-labels", rel(lab), "--labels-dir", rel(ldir), "--out", rel(out)],
                        [out], f"D2 label copying: {tag} generated CheXbert labels vs its injected val labels",
                        require_finished=True))
    return jobs


def stage_summary(_ctx) -> List[Job]:
    return [Job("summary", "cpu", "base", [SELF, "summarize"], [RESULTS_JSON], "step1_results.json (aggregates; "
                "go/no-go rule of DESIGN.md section 5)", require_finished=True)]


STAGES = [("folds", stage_folds), ("labels", stage_labels), ("train", stage_train), ("generate", stage_generate),
          ("select", stage_select), ("score", stage_score), ("summary", stage_summary)]


# ------------------------------------------------------------------ runner
def _smi_line() -> Optional[str]:
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={SMI_QUERY}", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


class Step1Runner(P2.Runner):
    """Exp 2 runner + step-1 rules (idle threshold, nvidia-smi log, unfinished run dirs)."""

    def __init__(self, *a, idle_max_mib: int = IDLE_MAX_MIB, smi_line=_smi_line, monitor_prefix: str = "step1", **kw):
        super().__init__(*a, **kw)
        self.idle_max_mib, self.smi_line, self.monitor_prefix = idle_max_mib, smi_line, monitor_prefix

    def wait_gpu_idle(self):
        waited, warned = 0, False
        while True:
            m = self.gpu_mem()
            if m is None:
                self.stop("nvidia_smi_unavailable")
            if m < self.idle_max_mib:
                if warned:
                    self.status(f"GPU_FREE used_mib={m}")
                return
            if not warned:
                self.status(f"WAIT_GPU used_mib={m} limit_mib={self.idle_max_mib} (other GPU usage; waiting up to "
                            f"{self.idle_wait_s // 60} min)")
                warned = True
            if waited >= self.idle_wait_s:
                self.stop(f"gpu_busy_{m}MiB")
            time.sleep(30)
            waited += 30

    def run_job(self, job: Job) -> None:
        d = getattr(job, "clean_dir", None)
        if d is not None and Path(d).exists() and not job.done():
            dest = Path(d).with_name(f"{Path(d).name}.incomplete-{utc().replace(':', '')}")
            Path(d).rename(dest)
            self.status(f"MOVED {rel(d)} -> {dest.name} (unfinished run; restarting from scratch)")
        if job.resource != "gpu":
            return super().run_job(job)
        stop = threading.Event()
        path = self.logs / f"gpu_monitor_{self.monitor_prefix}_{job.id}.log"

        def log_smi():
            with open(path, "a") as fh:
                fh.write(f"# {SMI_QUERY}\n")
                while True:
                    line = self.smi_line()
                    if line:
                        fh.write(line + "\n")
                        fh.flush()
                    if stop.wait(self.monitor_interval):
                        return

        th = threading.Thread(target=log_smi, daemon=True)
        th.start()
        try:
            super().run_job(job)
        finally:
            stop.set()
            th.join(5)


# ------------------------------------------------------------------ commands
def cmd_run(args) -> int:
    ctx = P2.Ctx(runs={}, reductions=())
    runner = Step1Runner(f"step1{SFX}", ctx, args.dry_run, logs=LOGS, phase4_busy=lambda: False, idle_wait_s=IDLE_WAIT_S,
                         vram_limit=P2.VRAM_LIMIT_MIB, monitor_prefix=f"step1{SFX}")
    stages = [s for s in STAGES if not args.stages or s[0] in args.stages]
    return runner.run(stages)


def _point(path: Path) -> Optional[float]:
    return P2._report_point(path)


def cmd_select(_args) -> int:
    pts = {ck: _point(EVAL_DIR / f"{gen_name(ck)}.json") for ck in P2.CKPTS}
    if None in pts.values():
        print(json.dumps({"missing": [ck for ck, v in pts.items() if v is None]}), file=sys.stderr)
        return 2
    ch = P2.choose(pts["ckpt50"], pts["ckpt100"])
    rec = P2.load_json(GEN_RUN / "run_record.json") or {}
    ck_info = {c["tag"]: c for c in rec.get("checkpoints", [])}
    out = {"created_utc": utc(), "variant": VARIANT, "seed": SEED,
           "rule": "higher val-selection-subset CheXbert micro-F1-14 (U-Zero, target_original); ties -> ckpt100 (A13)",
           "val_subset": {"path": rel(VAL_SUBSET), "sha256": P2.sha256_file(VAL_SUBSET)},
           "chexbert_micro_f1_14": pts, "chosen": ch, "run_dir": rel(GEN_RUN),
           "checkpoint_path": ck_info.get(ch, {}).get("path"), "checkpoint_sha256": ck_info.get(ch, {}).get("sha256"),
           "finished_utc": utc()}
    SEL_JSON.parent.mkdir(parents=True, exist_ok=True)
    SEL_JSON.write_text(json.dumps(out, indent=1))
    print(json.dumps({"chosen": ch, "chexbert_micro_f1_14": pts}))
    return 0


def cmd_copy_cache(_args) -> int:
    import shutil

    RG_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = RG_CACHE.with_name(RG_CACHE.name + ".tmp")
    shutil.copyfile(E2_RG_CACHE, tmp)
    tmp.replace(RG_CACHE)
    print(json.dumps({"copied": rel(E2_RG_CACHE), "to": rel(RG_CACHE), "sha256": P2.sha256_file(RG_CACHE)}))
    return 0


def decide(delta_chexbert: float, ci_low: float, ci_high: float, delta_radgraph: float,
           threshold: float = GO_DELTA) -> Dict[str, object]:
    """DESIGN.md section 5: GO iff dCheXbert >= +0.02, its 95% CI excludes 0 (low > 0), dRadGraph >= 0."""
    crit = {"delta_chexbert_ge_threshold": bool(delta_chexbert >= threshold),
            "ci_excludes_zero": bool(ci_low > 0),
            "delta_radgraph_ge_0": bool(delta_radgraph >= 0)}
    return {"criteria": crit, "verdict": "GO" if all(crit.values()) else "NO-GO", "threshold": threshold,
            "ci_high": ci_high}


def _metric(block: dict, key: str) -> Optional[dict]:
    try:
        return block[key]
    except (KeyError, TypeError):
        return None


def _gpu_hours(status: Path = STATUS) -> Dict[str, object]:
    """Wall time of finished GPU jobs from the status file (last FINISH per job)."""
    jobs: Dict[str, dict] = {}
    if not status.exists():
        return {}
    gpu_ids = {j.id for _, fn in STAGES[:4] for j in fn(None) if j.resource == "gpu"}
    for line in status.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "FINISH":
            kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
            jobs[parts[1]] = {"wall_s": int(kv.get("wall_s", 0)), "peak_smi_mib": int(kv.get("peak_smi_mib", 0)),
                              "peak_torch_mib": int(kv.get("peak_torch_mib", 0))}
    gpu = {k: v for k, v in jobs.items() if k in gpu_ids or k.startswith(("radgraph_", "chexbert_", "gen_", "fold",
                                                                              "train_"))}
    blocks = {"folds": sum(v["wall_s"] for k, v in gpu.items() if k.startswith("fold")),
              "train": sum(v["wall_s"] for k, v in gpu.items() if k.startswith("train_")),
              "generate": sum(v["wall_s"] for k, v in gpu.items() if k.startswith("gen_")),
              "scoring": sum(v["wall_s"] for k, v in gpu.items() if k.startswith(("chexbert_", "radgraph_")))}
    return {"per_job": gpu, "gpu_hours_by_block": {k: round(v / 3600, 2) for k, v in blocks.items()},
            "gpu_hours_total": round(sum(blocks.values()) / 3600, 2),
            "max_peak_smi_mib": max([v["peak_smi_mib"] for v in gpu.values()] or [0]),
            "max_peak_torch_mib": max([v["peak_torch_mib"] for v in gpu.values()] or [0])}


def cmd_summarize(_args) -> int:
    sel = P2.load_json(SEL_JSON)
    comp = comparator()
    cmp_res = P2.load_json(EVAL_DIR / f"compare_{VARIANT}_vs_G1_seed{SEED}.json")
    if not (sel and cmp_res):
        print("needs selection.json and the compare output", file=sys.stderr)
        return 2
    rep = cmp_res["report"]
    pz = rep["u_zero"]["paired"]
    if "radgraph_f1" not in pz:
        print("compare output has no radgraph_f1", file=sys.stderr)
        return 2
    d_cx, d_rg = pz["chexbert_micro_f1_14"]["delta"], pz["radgraph_f1"]["delta"]
    verdict = decide(d_cx["point"], d_cx["ci_low"], d_cx["ci_high"], d_rg["point"])
    secondary_keys = ("chexbert_micro_f1_5", "chexbert_macro_f1_14", "chexbert_macro_f1_5", "radgraph_f1_simple",
                      "radgraph_f1_complete", "chexbert_micro_precision_14", "chexbert_micro_recall_14")
    arms = {}
    for tag, name in ((f"{VARIANT}_ckpt50", gen_name("ckpt50")), (f"{VARIANT}_ckpt100", gen_name("ckpt100")),
                      (f"G1_{comp['checkpoint']}", comp["name"])):
        ev = P2.load_json(EVAL_DIR / f"full_{name}.json") or {}
        r = ev.get("report", {})
        m = (r.get("primary", {}).get("u_zero", {}) or {}).get("metrics", {})
        arms[tag] = {"u_zero": {k: m.get(k) for k in ("chexbert_micro_f1_14", "radgraph_f1", *secondary_keys)},
                     "u_ones_micro_f1_14": _metric((r.get("primary", {}).get("u_ones", {}) or {}).get("metrics", {}),
                                                   "chexbert_micro_f1_14"),
                     "report_target_reference": r.get("sensitivity_references")}
    gens = {}
    for ck in P2.CKPTS:
        g = P2.load_json(GEN_DIR / f"{gen_name(ck)}.json") or {}
        dec = g.get("decoding", {})
        gens[ck] = {"seconds_per_study": g.get("seconds_per_study"), "peak_vram": g.get("peak_vram"),
                    "vram_cap_mib": g.get("vram_cap_mib"), "aggregates": g.get("aggregates"),
                    "stop_reasons": (dec.get("decode_stats") or {}).get("by_reason"), "batch_size": dec.get("batch_size")}
    train_rec = P2.load_json(GEN_RUN / "run_record.json") or {}
    out = {
        "experiment": "experiment2b", "step": "step1", "variant": VARIANT, "seed": SEED, "split": "val",
        "population": "val selection subset (2,500 studies)", "test_access": "none",
        "design": rel(E2B / "DESIGN.md"),
        "selection": {k: sel[k] for k in ("chexbert_micro_f1_14", "chosen", "rule")},
        "comparator": {"model": "G1", "seed": SEED, "checkpoint": comp["checkpoint"]},
        "paired_u_zero": {k: pz.get(k) for k in ("chexbert_micro_f1_14", "radgraph_f1", *secondary_keys)},
        "paired_u_ones_micro_f1_14": rep.get("u_ones", {}).get("paired", {}).get("chexbert_micro_f1_14"),
        "decision": verdict, "arms": arms, "generation": gens,
        "training": {"throughput": train_rec.get("throughput"), "peak_vram": train_rec.get("peak_vram"),
                     "injected_labels": train_rec.get("injected_labels"), "created_utc": train_rec.get("created_utc"),
                     "finished_utc": train_rec.get("finished_utc")},
        "label_quality": P2.load_json(DIAG_DIR / "label_quality.json"),
        "label_copy": {"G1": P2.load_json(DIAG_DIR / "copy_G1.json"), VARIANT: P2.load_json(DIAG_DIR / f"copy_{VARIANT}.json")},
        "compute": _gpu_hours(), "compare_population": cmp_res.get("population"),
        "finished_utc": utc(),
    }
    RESULTS_JSON.write_text(json.dumps(out, indent=1))
    print(json.dumps({"verdict": verdict["verdict"], "delta_chexbert": round(d_cx["point"], 4),
                      "ci": [round(d_cx["ci_low"], 4), round(d_cx["ci_high"], 4)], "delta_radgraph": round(d_rg["point"], 4)}))
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--stages", nargs="*", default=None, choices=[s[0] for s in STAGES])
    sub.add_parser("select")
    sub.add_parser("copy-radgraph-cache")
    sub.add_parser("summarize")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return {"run": cmd_run, "select": cmd_select, "copy-radgraph-cache": cmd_copy_cache,
            "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
