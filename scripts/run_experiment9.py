#!/usr/bin/env python3
"""Experiment 9 (image-use audit of public CXR report generators): planner, queue runner and CPU steps.

Design: ``experiments/experiment9/DESIGN_DRAFT.md``; manifests: :mod:`xraybench.exp9_design`; generation and
labelling: ``scripts/exp9_worker.py``; model adapters: :mod:`xraybench.exp9_models` (import only).

| Stage | Jobs | Env / resource |
|---|---|---|
| manifests-p1 | pass-1 manifests per model (C0, NEU, S, B, N, INORM) + MS-CXR OR / OI (test) | base, CPU |
| generate-p1 | one invocation per model, every pass-1 row | model env, GPU (gpu_lock) |
| generate-ms | test only: OR / OI on the 164 MS-CXR images, one invocation per model | model env, GPU |
| label-p1 | CheXbert of the pass-1 file (needed for IFP) | xraygpt, GPU |
| manifests-p2 | IFP from the model's own C0 labels (+ C0r on test) | base, CPU |
| generate-p2 | IFP (+ C0r) | model env, GPU |
| label-final | CheXbert of p2 (+ ms on test) | xraygpt, GPU |
| summary | val: ``summarize-pilot`` (PILOT_SUMMARY.md, aggregates); test: joint metrics (planned access 16) | base |

Each model is loaded once per invocation and every condition of a pass shares that invocation, so a model is
loaded twice on val (p1, p2) and three times on test (p1, ms, p2): the minimum given that IFP depends on the
labelled C0 output and MS-CXR is its own planned access.

Safety rules (enforced here and in the worker):

* Every GPU job runs through ``bash scripts/gpu_lock.sh`` (one GPU job machine-wide); the queue itself holds
  ``experiments/experiment9/logs/<phase>_queue.lock``.
* Test split: ``run --phase test`` and every test step refuse unless ``--test-run``, a ``--reason`` starting
  with ``Exp9 planned access`` and a git-tracked ``experiments/experiment9/ANALYSIS_FREEZE.md``; every test
  access goes through ``guard_split_access`` (experiment ``experiment9``; 16 planned accesses, DESIGN 9).
  The test queue never restarts automatically (``--resume-approved <deviation id>``).
* Nothing prints report text or row-level data.

Subcommands: ``run --phase val|test [--dry-run]``, ``build-p1``, ``build-p2``, ``summarize-pilot``,
``test-plan``, ``estimate``, ``metrics``.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import exp2_pipeline as P2  # noqa: E402
import run_experiment3 as X  # noqa: E402   (Exp 3 helpers, read-only)

from xraybench import exp9_design as D  # noqa: E402

E9 = D.E9
RUNS = E9 / "runs"
LOGS = E9 / "logs"
SELF = "scripts/run_experiment9.py"
WORKER = "scripts/exp9_worker.py"
GPU_LOCK = "scripts/gpu_lock.sh"
CONDA = Path("/home/shravan/anaconda3/envs")
P2.PY.setdefault("xrb-vlm", str(CONDA / "xrb-vlm" / "bin" / "python"))
P2.PY.setdefault("xrb-vlm2", str(CONDA / "xrb-vlm2" / "bin" / "python"))


def rel(p) -> str:
    return P2.rel(p)


# ------------------------------------------------------------------ jobs
@dataclass
class Job9(P2.Job):
    """P2 job; GPU jobs are prefixed with the machine-wide GPU lock."""

    def command(self) -> List[str]:
        base = [self.python(), *self.argv]
        return ["bash", GPU_LOCK, *base] if self.resource == "gpu" else base


class Runner9(P2.Runner):
    """P2 runner; the GPU-idle wait is replaced by scripts/gpu_lock.sh (it blocks until the GPU is free), and the
    VRAM stop uses the worker's torch peak only (nvidia-smi would also see another agent's job while waiting)."""

    def wait_gpu_idle(self):
        if self.phase4_busy():
            self.stop("experiment2_or_3_queue_running")


@dataclass
class Ctx:
    split: str
    test_run: bool = False
    reason: Optional[str] = None
    allow_partial: bool = False
    models: Tuple[str, ...] = D.MODELS
    n_studies: int = D.PILOT_N
    conditions: Tuple[str, ...] = ()
    root: Path = RUNS
    reductions: Tuple[str, ...] = ()
    missing: List[str] = field(default_factory=list)

    def conds(self) -> Tuple[str, ...]:
        return tuple(self.conditions) or D.phase_conditions(self.split)


# ------------------------------------------------------------------ paths
def man_dir(ctx: Ctx) -> Path:
    return Path(ctx.root) / ctx.split / "manifests"


def man_csv(ctx: Ctx, model: str, part: str) -> Path:
    return man_dir(ctx) / f"{model}_{part}.csv"


def p1_summary(ctx: Ctx) -> Path:
    return man_dir(ctx) / "p1_summary.json"


def p2_summary(ctx: Ctx, model: str) -> Path:
    return man_dir(ctx) / f"{model}_p2_summary.json"


def gen_name(ctx: Ctx, model: str, part: str) -> str:
    return f"{model}_{ctx.split}_{part}"


def gen_dir(ctx: Ctx) -> Path:
    return Path(ctx.root) / ctx.split / "generations"


def gen_csv(ctx: Ctx, model: str, part: str) -> Path:
    return gen_dir(ctx) / f"{gen_name(ctx, model, part)}.csv"


def gen_json(ctx: Ctx, model: str, part: str) -> Path:
    return gen_dir(ctx) / f"{gen_name(ctx, model, part)}.json"


def lab_dir(ctx: Ctx) -> Path:
    return Path(ctx.root) / ctx.split / "chexbert"


def lab_csv(ctx: Ctx, model: str, part: str) -> Path:
    return lab_dir(ctx) / f"{gen_name(ctx, model, part)}.csv"


def lab_record(ctx: Ctx, model: str, tag: str) -> Path:
    return lab_dir(ctx) / f"{model}_{ctx.split}_{tag}.record.json"


def realised_files(split: str) -> List[Path]:
    """Exp 3 realised perturbations; the blank image of the test run comes from the val file."""
    return [X.realised_csv("val")] if split == "val" else [X.realised_csv("test"), X.realised_csv("val")]


def summary_md(ctx: Ctx) -> Path:
    return D.PILOT_SUMMARY_MD if Path(ctx.root).resolve() == RUNS.resolve() else \
        Path(ctx.root) / ctx.split / "PILOT_SUMMARY.md"


# ------------------------------------------------------------------ job helpers
def _ctx_args(ctx: Ctx, models: Optional[Sequence[str]] = None) -> List[str]:
    out = ["--split", ctx.split, "--root", rel(ctx.root), "--models", *(models or ctx.models),
           "--n-studies", str(ctx.n_studies)]
    if ctx.conditions:
        out += ["--conditions", *ctx.conditions]
    return out


def _cpu_test_args(ctx: Ctx) -> List[str]:
    return ["--test-run", "--reason", f"{D.REASON_PREFIX} (CPU step, not an access): {ctx.reason or '<reason>'}"] \
        if ctx.split == "test" else []


def _access_args(ctx: Ctx, n: int, what: str, part: Optional[str] = None) -> List[str]:
    if ctx.split != "test":
        return []
    return ["--test-run", "--reason", D.access_reason(n, what, part)]


def _cpu(job_id, argv, outputs, desc, blocked=None, require_finished=True) -> Job9:
    return Job9(job_id, "cpu", "self", argv, outputs, desc, blocked, require_finished, extra_env=dict(X.CPU_ENV))


def _gpu(job_id, env, argv, outputs, desc, blocked=None) -> Job9:
    extra = {} if env == "xraygpt" else {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    return Job9(job_id, "gpu", env, argv, outputs, desc, blocked, True, extra_env=extra)


def _pin(path: Path) -> List[str]:
    return ["--manifest-sha256", P2.sha256_file(path)] if Path(path).exists() else []


# ------------------------------------------------------------------ stages
def stage_build_p1(ctx: Ctx) -> List[P2.Job]:
    need = [X.audit_path(ctx.split), X.ref_labels(ctx.split), X.base_dir(ctx.split) / "donors.csv",
            *realised_files(ctx.split)]
    missing = [rel(p) for p in need if not Path(p).exists()]
    outs = [p1_summary(ctx)] + [man_csv(ctx, m, "p1") for m in ctx.models]
    return [_cpu(f"exp9_build_p1_{ctx.split}", [SELF, "build-p1", *_ctx_args(ctx), *_cpu_test_args(ctx)], outs,
                 "pass-1 manifests (C0, NEU, S, B, N, INORM; MS-CXR OR/OI on test): Exp 3 donors and realised edits",
                 f"missing inputs: {', '.join(missing)}" if missing else None)]


def _gen_job(ctx: Ctx, m: str, part: str, access: List[str], blocked: Optional[str]) -> P2.Job:
    man = man_csv(ctx, m, part)
    argv = [WORKER, "generate", "--model", m, "--manifest", rel(man), *_pin(man), "--split", ctx.split,
            *[a for p in realised_files(ctx.split) for a in ("--realised", rel(p))],
            "--out-dir", rel(gen_dir(ctx)), "--name", gen_name(ctx, m, part), *access]
    if blocked is None and not man.exists():
        blocked = f"{part} manifest not built yet"
    return _gpu(f"exp9_gen_{gen_name(ctx, m, part)}", D.ENV[m], argv, [gen_json(ctx, m, part), gen_csv(ctx, m, part)],
                f"{m} ({D.ADAPTER[m]}, {D.ENV[m]}): every {part} row, one model load, batch {D.BATCH[m]}, greedy",
                blocked)


def stage_gen(part: str):
    def fn(ctx: Ctx) -> List[P2.Job]:
        if part not in D.parts_for(ctx.conds()):
            return []
        jobs = []
        for m in ctx.models:
            if part == "ms":
                acc = _access_args(ctx, D.access_number(m, "ms"), f"{m} MS-CXR OR/OI generation")
            else:
                k = "part 1/2" if part == "p1" else "part 2/2"
                acc = _access_args(ctx, D.access_number(m, "gen"), f"{m} audit_test generation", k)
            jobs.append(_gen_job(ctx, m, part, acc, None))
        return jobs
    return fn


def _label_job(ctx: Ctx, m: str, parts: Sequence[str], tag: str, access: List[str]) -> P2.Job:
    gens = [gen_csv(ctx, m, p) for p in parts]
    recs = [gen_json(ctx, m, p) for p in parts]
    done = all((P2.load_json(r) or {}).get("finished_utc") for r in recs)
    argv = [WORKER, "label", "--generations", *[rel(g) for g in gens], "--out-dir", rel(lab_dir(ctx)),
            "--record", rel(lab_record(ctx, m, tag)), "--split", ctx.split, "--model", m, "--device", "cuda", *access]
    return _gpu(f"exp9_chexbert_{m}_{ctx.split}_{tag}", "xraygpt", argv,
                [lab_record(ctx, m, tag), *[lab_csv(ctx, m, p) for p in parts]],
                f"CheXbert labels of {', '.join(g.name for g in gens)} (row-aligned, row_key added)",
                None if done else "generation pending")


def stage_label_p1(ctx: Ctx) -> List[P2.Job]:
    return [_label_job(ctx, m, ["p1"], "p1", _access_args(ctx, D.access_number(m, "label"), f"{m} CheXbert labelling",
                                                       "part 1/2")) for m in ctx.models]


def stage_build_p2(ctx: Ctx) -> List[P2.Job]:
    if "p2" not in D.parts_for(ctx.conds()):
        return []
    jobs = []
    for m in ctx.models:
        args = [SELF, "build-p2", *_ctx_args(ctx, [m]), "--model", m, *_cpu_test_args(ctx)]
        jobs.append(_cpu(f"exp9_build_p2_{m}_{ctx.split}", args, [p2_summary(ctx, m), man_csv(ctx, m, "p2")],
                         f"{m}: IFP draw from its own C0 CheXbert labels (Exp 3 FP rule, seed {D.SEED})"
                         + (" + C0r" if "C0r" in ctx.conds() else ""),
                         None if lab_record(ctx, m, "p1").exists() else "C0 labels (label-p1) pending"))
    return jobs


def stage_label_final(ctx: Ctx) -> List[P2.Job]:
    parts = [p for p in ("p2", "ms") if p in D.parts_for(ctx.conds())]
    if not parts:
        return []
    return [_label_job(ctx, m, parts, "final", _access_args(ctx, D.access_number(m, "label"),
                                                             f"{m} CheXbert labelling", "part 2/2"))
            for m in ctx.models]


def stage_summary(ctx: Ctx) -> List[P2.Job]:
    if ctx.split == "val":
        out = summary_md(ctx)
        return [_cpu("exp9_summarize_pilot", [SELF, "summarize-pilot", *_ctx_args(ctx), "--out", rel(out)], [out],
                     "pilot summary: per model empty %, truncation %, mean length, CheXbert parse rate, s/report "
                     "(aggregates only)", None, require_finished=False)]
    return [_cpu("exp9_metrics_test", [SELF, "metrics", "--split", "test",
                                       *_access_args(ctx, D.PLANNED_TEST_ACCESSES, "joint metrics")],
                 [RUNS / "test" / "metrics.json"], "joint metrics, all models (planned access 16)",
                 "analysis code is written and frozen with ANALYSIS_FREEZE.md before the test run")]


STAGES = [("manifests-p1", stage_build_p1), ("generate-p1", stage_gen("p1")), ("generate-ms", stage_gen("ms")),
          ("label-p1", stage_label_p1), ("manifests-p2", stage_build_p2), ("generate-p2", stage_gen("p2")),
          ("label-final", stage_label_final), ("summary", stage_summary)]


# ------------------------------------------------------------------ inputs
def load_inputs(split: str, n_studies: int) -> D.DesignInputs:
    import numpy as np
    import pandas as pd

    from xraybench import CHEXBERT_COLUMNS, LABEL_COLUMNS, RAW_LABEL_COLUMNS

    audit = X.load_audit(split)
    if split == "val":
        audit = D.pilot_subset(audit, n_studies)
    ids = audit["study_id"].astype(str).tolist()
    f = X._manifest_frame(split).set_index("study_id")
    ref = pd.read_csv(X.ref_labels(split), dtype={"study_id": str}).set_index("study_id")
    donors = pd.read_csv(X.base_dir(split) / "donors.csv", dtype=str, keep_default_na=False)
    realised = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in realised_files(split)],
                         ignore_index=True).drop_duplicates("key")
    c1m, c1t = X._c1_mean(split, ids)
    return D.DesignInputs(split=split, audit=audit, donors_S=dict(zip(donors["study_id"], donors["donor_S"])),
                          realised=realised, ref_chexbert=ref.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy(int),
                          uzero=f.loc[ids, list(LABEL_COLUMNS)].to_numpy(int),
                          raw=f.loc[ids, list(RAW_LABEL_COLUMNS)].to_numpy(float),
                          c1_mean_prob=np.asarray(c1m), c1_threshold=np.asarray(c1t))


def _ctx_from(args) -> Ctx:
    return Ctx(args.split, getattr(args, "test_run", False), getattr(args, "reason", None), False,
               tuple(args.models), args.n_studies, tuple(args.conditions or ()), Path(REPO / args.root)
               if not Path(args.root).is_absolute() else Path(args.root))


def _check_conditions(conds: Sequence[str], split: str) -> None:
    bad = set(conds) - set(D.phase_conditions(split))
    if bad:
        raise SystemExit(f"conditions {sorted(bad)} are not {split} conditions")
    if "IFP" in conds and "C0" not in conds:
        raise SystemExit("IFP needs C0 (the draw excludes findings asserted at C0)")


def _write(path: Path, df) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return P2.sha256_file(path)


def cmd_build_p1(args) -> int:
    from xraybench.evaluate import git_state, utc_now

    ctx = _ctx_from(args)
    if ctx.split == "test":
        D.refuse_test(args.test_run, args.reason)
    _check_conditions(ctx.conds(), ctx.split)
    di = load_inputs(ctx.split, ctx.n_studies)
    summ = {"experiment": D.EXPERIMENT, "split": ctx.split, "n_audit": int(len(di.audit)),
            "strata": di.audit["stratum"].value_counts().to_dict(),
            "n_abnormal": int(D.abnormal_mask(di.ref_chexbert, di.uzero).sum()),
            "conditions": list(ctx.conds()), "indication_templates_sha256": D.TEMPLATES_SHA256,
            "inputs_sha256": {"audit": X.sha256_file(X.audit_path(ctx.split)),
                              "donors": X.sha256_file(X.base_dir(ctx.split) / "donors.csv"),
                              "realised": [X.sha256_file(p) for p in realised_files(ctx.split)]},
            "implementation_choices": D.IMPLEMENTATION_CHOICES, "models": {}}
    for m in ctx.models:
        p1 = D.build_p1(m, di, ctx.conds())
        rec = {"p1": {"rows": int(len(p1)), "sha256": _write(man_csv(ctx, m, "p1"), p1),
                      "per_condition": p1["condition"].value_counts().to_dict()}}
        if "ms" in D.parts_for(ctx.conds()):
            ms = D.build_ms(m, di)
            rec["ms"] = {"rows": int(len(ms)), "sha256": _write(man_csv(ctx, m, "ms"), ms),
                         "per_condition": ms["condition"].value_counts().to_dict()}
        summ["models"][m] = rec
    summ.update({"code": git_state(), "finished_utc": utc_now()})
    p1_summary(ctx).write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({"n_audit": summ["n_audit"], "n_abnormal": summ["n_abnormal"],
                      "rows": {m: {k: v["rows"] for k, v in r.items()} for m, r in summ["models"].items()}}))
    return 0


def cmd_build_p2(args) -> int:
    import pandas as pd

    from xraybench.evaluate import git_state, utc_now

    ctx = _ctx_from(args)
    if ctx.split == "test":
        D.refuse_test(args.test_run, args.reason)
    _check_conditions(ctx.conds(), ctx.split)
    m = args.model
    di = load_inputs(ctx.split, ctx.n_studies)
    p1 = pd.read_csv(man_csv(ctx, m, "p1"), dtype=str, keep_default_na=False)
    labs = pd.read_csv(lab_csv(ctx, m, "p1"), dtype={"study_id": str, "row_key": str})
    if list(labs["row_key"]) != list(p1["row_key"]):
        raise SystemExit("p1 labels are not row-aligned with the p1 manifest")
    ifp, isum = ({}, None)
    if "IFP" in ctx.conds():
        ifp, isum = D.ifp_draw(di, D.c0_codes_from_labels(labs, di.ids()))
    p2 = D.build_p2(m, di, ifp, ctx.conds())
    sha = _write(man_csv(ctx, m, "p2"), p2)
    rec = {"experiment": D.EXPERIMENT, "split": ctx.split, "model": m, "rows": int(len(p2)), "sha256": sha,
           "per_condition": p2["condition"].value_counts().to_dict(), "ifp": isum,
           "c0_labels_sha256": P2.sha256_file(lab_csv(ctx, m, "p1")),
           "indication_templates_sha256": D.TEMPLATES_SHA256, "code": git_state(), "finished_utc": utc_now()}
    p2_summary(ctx, m).write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({"model": m, "rows": rec["rows"], "per_condition": rec["per_condition"]}))
    return 0


# ------------------------------------------------------------------ pilot summary
WRAPPERS = ("\\boxed", "<think>", "</think>")


def pilot_aggregates(ctx: Ctx) -> Dict[str, Dict[str, object]]:
    import pandas as pd

    from xraybench import CHEXBERT_COLUMNS

    out = {}
    for m in ctx.models:
        gens, labs, recs = [], [], []
        for part in D.parts_for(ctx.conds()):
            g, lpath, r = gen_csv(ctx, m, part), lab_csv(ctx, m, part), gen_json(ctx, m, part)
            if g.exists():
                gens.append(pd.read_csv(g, dtype={"row_key": str}, keep_default_na=False))
            if lpath.exists():
                labs.append(pd.read_csv(lpath, dtype={"row_key": str}))
            if r.exists():
                recs.append(json.loads(r.read_text()))
        if not gens:
            out[m] = {"status": "no generations"}
            continue
        g = pd.concat(gens, ignore_index=True)
        text = g["generated_report"].fillna("").astype(str)
        trunc = g["stop_reason"].astype(str) == "max_new_tokens"
        a = {"rows": int(len(g)), "complete_parts": sum(1 for r in recs if r.get("finished_utc")),
             "parts": len(D.parts_for(ctx.conds())),
             "empty_pct": 100 * float(g["empty"].astype(int).mean()), "truncation_pct": 100 * float(trunc.mean()),
             "wrapper_pct": 100 * float(text.apply(lambda t: any(w in t for w in WRAPPERS)).mean()),
             "mean_words": float(text.str.split().str.len().mean()),
             "mean_new_tokens": float(pd.to_numeric(g["n_new_tokens"], errors="coerce").mean()),
             "s_per_report": float(g["seconds"].astype(float).mean()),
             "peak_vram_mib": max([(r.get("peak_vram") or {}).get("reserved_mib", 0) or 0 for r in recs] or [0]),
             "load_s": [i.get("load_seconds") for r in recs for i in r.get("invocations", []) if i.get("settings")],
             "decoding": next((r.get("decoding") for r in recs if r.get("decoding")), None),
             "per_condition": {}}
        if labs:
            lab = pd.concat(labs, ignore_index=True)
            codes = lab[list(CHEXBERT_COLUMNS)].to_numpy(int)
            a["labelled_rows"] = int(len(lab))
            a["parse_pct"] = 100 * float((codes != 0).any(axis=1).mean())
        for c, gc in g.groupby("condition"):
            a["per_condition"][c] = {"rows": int(len(gc)), "empty_pct": 100 * float(gc["empty"].astype(int).mean()),
                                     "truncation_pct": 100 * float((gc["stop_reason"].astype(str) ==
                                                                    "max_new_tokens").mean())}
        a["criteria_met"] = bool(a["empty_pct"] < 2 and a["truncation_pct"] < 2 and a["wrapper_pct"] == 0
                                 and a.get("parse_pct", 0) > 0)
        out[m] = a
    return out


def cmd_summarize_pilot(args) -> int:
    from xraybench.evaluate import utc_now

    ctx = _ctx_from(args)
    if ctx.split != "val":
        raise SystemExit("summarize-pilot is for the val pilot only")
    agg = pilot_aggregates(ctx)
    p1 = P2.load_json(p1_summary(ctx)) or {}
    lines = ["# Experiment 9: validation pilot summary (aggregates only)", "",
             f"Generated {utc_now()} by `{SELF} summarize-pilot`. Pilot set: {p1.get('n_audit', '?')} audit_val "
             f"studies (strata {json.dumps(p1.get('strata', {}))}); conditions {', '.join(ctx.conds())}. "
             f"Indication templates SHA-256 `{D.TEMPLATES_SHA256[:16]}`. No endpoint value is computed here "
             "(DESIGN 7: the pilot checks output format, truncation, CheXbert parsing, VRAM and throughput only).",
             "", "Pass criteria (DESIGN 7): empty output < 2 %, truncation at the token cap < 2 %, no reasoning "
             "trace / boxed wrapper, CheXbert parses the output (parse rate = reports with >= 1 non-blank "
             "CheXbert code).", "",
             "| Model | Rows | Parts done | Empty % | Trunc. % | Wrapper % | Mean words | Mean new tokens | "
             "CheXbert parse % | s/report | Peak VRAM MiB | Max new tok / batch | Criteria |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, a in agg.items():
        if "rows" not in a:
            lines.append(f"| {m} | 0 | - | - | - | - | - | - | - | - | - | - | {a.get('status')} |")
            continue
        dec = a.get("decoding") or {}
        pr = f"{a['parse_pct']:.1f}" if "parse_pct" in a else "pending"
        lines.append(f"| {m} | {a['rows']} | {a['complete_parts']}/{a['parts']} | {a['empty_pct']:.2f} | "
                     f"{a['truncation_pct']:.2f} | {a['wrapper_pct']:.2f} | {a['mean_words']:.1f} | "
                     f"{a['mean_new_tokens']:.1f} | {pr} | {a['s_per_report']:.2f} | {a['peak_vram_mib']} | "
                     f"{dec.get('max_new_tokens')} / {dec.get('batch_size')} | "
                     f"{'met' if a['criteria_met'] else 'NOT met'} |")
    lines += ["", "Per condition (empty % / truncation %):", "",
              "| Model | " + " | ".join(ctx.conds()) + " |", "|---|" + "---|" * len(ctx.conds())]
    for m, a in agg.items():
        pc = a.get("per_condition", {})
        cells = [f"{pc[c]['empty_pct']:.1f} / {pc[c]['truncation_pct']:.1f} (n={pc[c]['rows']})" if c in pc else "-"
                 for c in ctx.conds()]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    out = Path(args.out) if args.out else summary_md(ctx)
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(json.dumps({"out": rel(out), "models": {m: a.get("criteria_met") for m, a in agg.items()}}))
    return 0


# ------------------------------------------------------------------ plan / estimate
def print_test_plan(out=None) -> int:
    from xraybench.evaluate import TEST_ACCESS_LOG, count_test_accesses

    out = out or sys.stdout
    plan = D.test_access_plan()
    print("Experiment 9: planned test-access list (DESIGN_DRAFT 9)", file=out)
    print(f"{'#':>3}  {'kind':<11} {'model':<14} {'parts':<5} what", file=out)
    for p in plan:
        print(f"{p['n']:>3}  {p['kind']:<11} {p['model']:<14} {p['parts']:<5} {p['what']}", file=out)
    rows = sum(int(p["parts"]) for p in plan)
    ok, why = D.freeze_status()
    print(f"planned: {len(plan)} accesses (formula {D.PLANNED_TEST_ACCESSES}), {rows} guard rows (one per part); "
          f"experiment9 rows already logged: {count_test_accesses(TEST_ACCESS_LOG, experiment=D.EXPERIMENT)}; "
          f"analysis freeze: {'tracked' if ok else why}", file=out)
    return 0 if len(plan) == D.PLANNED_TEST_ACCESSES else 1


def estimate(ctx: Ctx) -> Dict[str, object]:
    if ctx.split == "val":
        try:
            di = load_inputs("val", ctx.n_studies)
            n, abn = len(di.audit), int(D.abnormal_mask(di.ref_chexbert, di.uzero).sum())
        except (OSError, SystemExit, KeyError) as exc:
            n, abn = ctx.n_studies, ctx.n_studies
            print(f"[estimate] val inputs unavailable ({exc}); upper bounds used")
        rows = D.estimate_rows("val", n, abn, conditions=ctx.conds())
    else:     # no test data is read: audit size and upper bounds
        n = sum(X._d3().TEST_QUOTA.values())
        rows = D.estimate_rows("test", n, n - X._d3().TEST_QUOTA["normal"], conditions=ctx.conds())
    return {"split": ctx.split, "rows_per_model": rows, "ifp_rows": "upper bound (one per study)",
            "gpu_h": D.estimate_gpu_h(rows, ctx.models),
            "rates_source": "IU smoke 2026-12-09 (runs/exp9_smoke); UNRG placeholder"}


def cmd_estimate(args) -> int:
    print(json.dumps(estimate(_ctx_from(args)), indent=1))
    return 0


def cmd_metrics(args) -> int:
    if args.split == "test":
        D.refuse_test(args.test_run, args.reason)
    raise SystemExit("Experiment 9 metrics are not implemented yet: the analysis code is written and frozen with "
                     "ANALYSIS_FREEZE.md before any test access")


# ------------------------------------------------------------------ run
def print_summary(ctx: Ctx, jobs_by_stage: Dict[str, List[P2.Job]]) -> None:
    n = sum(len(v) for v in jobs_by_stage.values())
    gpu = sum(1 for v in jobs_by_stage.values() for j in v if j.resource == "gpu")
    print(f"\n[exp9 {ctx.split}] jobs: {n} (gpu {gpu}, cpu {n - gpu}); by stage: "
          + ", ".join(f"{k} {len(v)}" for k, v in jobs_by_stage.items()))
    per_model = {m: sum(1 for v in jobs_by_stage.values() for j in v if f"_{m}_" in j.id + "_") for m in ctx.models}
    print(f"[exp9 {ctx.split}] jobs per model (gen + label + p2 build): {json.dumps(per_model)}")
    est = estimate(ctx)
    print(f"[exp9 {ctx.split}] rows per model: {json.dumps(est['rows_per_model'])} (IFP: {est['ifp_rows']})")
    print(f"[exp9 {ctx.split}] GPU-h: {json.dumps(est['gpu_h'])} ({est['rates_source']})")


def cmd_run(args) -> int:
    split = args.phase
    ctx = Ctx(split, args.test_run, args.reason, args.allow_partial, tuple(args.models), args.n_studies,
              tuple(args.conditions or ()), Path(REPO / args.root) if not Path(args.root).is_absolute()
              else Path(args.root))
    _check_conditions(ctx.conds(), split)
    busy = X.exp2_queue_busy()
    if not args.dry_run and busy:
        print(f"refused: Experiment 2 queue lock {busy} is held", file=sys.stderr)
        return 75
    if split == "test":
        print_test_plan()
        problems = D.test_refusals(args.test_run, args.reason)
        if args.dry_run:
            print(f"[dry-run] test preconditions: {'all met' if not problems else '; '.join(problems)}")
        elif problems:
            raise SystemExit("Experiment 9 test run refused: " + "; ".join(problems))
    elif args.test_run:
        raise SystemExit("--test-run is only for --phase test")
    check = Path(ctx.root).resolve() != RUNS.resolve()
    logs = (Path(ctx.root) / "logs") if check else LOGS
    runner = Runner9(f"exp9_{split}" + ("_check" if check else ""), ctx, args.dry_run, logs=logs,
                     gpu_mem=lambda: None, phase4_busy=lambda: X.exp2_queue_busy() is not None,
                     no_retry=split == "test", resume_approved=args.resume_approved, rerun_access=args.rerun_access,
                     failure_path=Path(ctx.root) / split / "failure.json")
    rc = runner.run(STAGES)
    if args.dry_run:
        print_summary(ctx, {name: fn(ctx) for name, fn in STAGES})
    return rc


def _add_ctx_args(q, split_required=True):
    q.add_argument("--split", required=split_required, choices=("val", "test"))
    q.add_argument("--root", default=rel(RUNS))
    q.add_argument("--models", nargs="+", default=list(D.MODELS), choices=D.MODELS)
    q.add_argument("--n-studies", type=int, default=D.PILOT_N)
    q.add_argument("--conditions", nargs="+", default=None)
    q.add_argument("--test-run", action="store_true")
    q.add_argument("--reason", default=None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="plan and run (or --dry-run print) the val pilot or the test run")
    r.add_argument("--phase", required=True, choices=("val", "test"))
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--allow-partial", action="store_true")
    r.add_argument("--root", default=rel(RUNS), help="run root (a different root = a check run with its own logs)")
    r.add_argument("--models", nargs="+", default=list(D.MODELS), choices=D.MODELS)
    r.add_argument("--n-studies", type=int, default=D.PILOT_N, help="val: pilot size (first n by Exp 3 order)")
    r.add_argument("--conditions", nargs="+", default=None, help="subset of the phase's conditions")
    r.add_argument("--test-run", action="store_true")
    r.add_argument("--reason", default=None)
    r.add_argument("--resume-approved", default=None, help="test: deviation id approving a restart (no auto-retry)")
    r.add_argument("--rerun-access", type=int, nargs="*", default=[])
    for name in ("build-p1", "build-p2", "summarize-pilot", "estimate"):
        q = sub.add_parser(name)
        _add_ctx_args(q)
        if name == "build-p2":
            q.add_argument("--model", required=True, choices=D.MODELS)
        if name == "summarize-pilot":
            q.add_argument("--out", default=None)
    mt = sub.add_parser("metrics")
    mt.add_argument("--split", required=True, choices=("val", "test"))
    mt.add_argument("--test-run", action="store_true")
    mt.add_argument("--reason", default=None)
    sub.add_parser("test-plan")
    args = ap.parse_args(argv)
    if getattr(args, "split", None) == "val" and getattr(args, "test_run", False):
        raise SystemExit("--test-run is only for --split test")
    return {"run": cmd_run, "build-p1": cmd_build_p1, "build-p2": cmd_build_p2, "summarize-pilot": cmd_summarize_pilot,
            "estimate": cmd_estimate, "metrics": cmd_metrics, "test-plan": lambda a: print_test_plan()}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
