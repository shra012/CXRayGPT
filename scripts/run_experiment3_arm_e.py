#!/usr/bin/env python3
"""Experiment 3 arm E (amendment A-E3-2): planner, queue runner and CPU steps for the G-ENC audit.

Arm E audits the Experiment 2b final system G-ENC against L* = G3-C2lab (``xraybench.exp3_arm_e``). It
runs as its own queue, after the G1 arm's queue of the same split, with separate run, log, status and
lock files; it reads the G1 arm's outputs read-only (audit sets, ``base/donors.csv`` and
``studies.csv``, the realised perturbations ``<pert cache>.realised.csv``, C1 ``classify`` outputs) and
never writes under ``experiments/experiment3/runs/`` or ``experiments/experiment3/logs/``.

| Stage | Jobs | Env / resource |
|---|---|---|
| conditions-base | arm-E FP/FN/COR draws (C2-lab membership), SW donors (C2-lab Jaccard), S donors = G1's | base, CPU (``build-base``) |
| cache | G1 realised perturbations -> RAD-DINO preprocessing (bit-checked) -> RAD-DINO 145 x 768 tokens | xrb-llm, GPU |
| classify | C2 x 3 (seed 20261015: end-to-end labels), K-RAD x 3 on perturbed tokens; K-ENS3 | xrb-llm, GPU / CPU |
| conditions-final | condition manifests G-ENC and L* (seed 20261015), hashed | base, CPU (``build-final``) |
| generate | G-ENC (``exp3_arm_e_generate.py``, batch 24), L* (``generate_reports.py --conditions``, batch 40); greedy, 160 tokens, bf16, P8, 12,288 MiB | xrb-llm, GPU |
| label | CheXbert labels of both generation files | xraygpt, GPU |
| radgraph | RadGraph F1 (``exp3_worker.py radgraph-exp3``) for C0r / S / PS / SW rows and C0 | xrb-radgraph, GPU |
| metrics | ``xraybench.exp3_arm_e_metrics`` (own Holm families, primary OVR-FP G-ENC - L*) | base, CPU |

Safety rules (enforced here):

* One GPU job at a time: a real run refuses (exit 75) while any Experiment 2 queue lock or any G1-arm
  Experiment 3 queue lock (``experiments/experiment3/logs/*_queue.lock``) is held.
* Test split: ``run --phase test``, ``build-base / build-final / metrics --split test`` refuse unless
  ``--test-run --reason`` are given and the G1 arm's test preconditions hold (Experiment 2 G-ACCESS,
  ``experiments/experiment3/ANALYSIS_FREEZE.json`` and ``results/experiment3/mdd.json``: the analysis
  freeze covers both arms). Every arm-E test access goes through ``guard_split_access`` (experiment3;
  reason prefix ``Exp3 arm E planned access <n>/11``). The test queue never restarts automatically
  (``--resume-approved <deviation id>`` after user approval).
* No step prints report text or row-level data.

Subcommands: ``run --phase val|test [--dry-run]``, ``estimate``, ``test-plan``, ``build-base``,
``build-final``, ``metrics``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import exp2_pipeline as P2  # noqa: E402
import run_experiment3 as X  # noqa: E402   (G1-arm helpers, used read-only)

E3 = X.E3
E3E = E3 / "runs_armE"
LOGS_E = E3 / "logs_armE"
RESULTS_E = X.RESULTS / "armE"
PERT_E = {"val": REPO / "data" / "cache" / "exp3_perturbed_raddino" / "val",
          "test": REPO / "data" / "cache" / "exp3_perturbed_raddino_test" / "test"}
SELF = "scripts/run_experiment3_arm_e.py"
WORKER_E = "scripts/exp3_arm_e_worker.py"
GEN_E = "scripts/exp3_arm_e_generate.py"
REASON_PREFIX = "Exp3 arm E planned access"
# A-2b-SEEDS step 8: XRB_ARME_SEED=<s> runs the unchanged recipe for G-ENC / L* seed s into its own run, log and
# result directories; the arm-E caches and classifier outputs (all three seeds) are read from the shared run root.
ARME_SEED = os.environ.get("XRB_ARME_SEED")
E3E_RUN = E3 / f"runs_armE_seed{ARME_SEED}" if ARME_SEED else E3E
if ARME_SEED:
    LOGS_E = E3 / f"logs_armE_seed{ARME_SEED}"
    RESULTS_E = X.RESULTS / "armE" / f"seed{ARME_SEED}"
    REASON_PREFIX = f"Exp3 arm E seed {ARME_SEED} planned access"
ACCESS_N = {"generate": (1, 2), "metrics": 3} if ARME_SEED else {"generate": (9, 10), "metrics": 11}


def _E():
    from xraybench import exp3_arm_e as E

    return E


def rel(p) -> str:
    return P2.rel(p)


# ------------------------------------------------------------------ paths
def base_dir_e(split: str) -> Path:
    return E3E_RUN / "conditions" / split / "base"


def cond_dir_e(split: str) -> Path:
    return E3E_RUN / "conditions" / split


def cond_csv_e(split: str, model: str) -> Path:
    E = _E()
    return cond_dir_e(split) / f"{E.FILE_TAG[model]}_seed{E.SEED}.csv"


def cls_csv_e(split: str, model: str, seed) -> Path:
    return E3E / "classifiers" / split / f"{model}_seed{seed}.csv"


def c2_e2e_csv(split: str) -> Path:
    """C2 file whose pred_* are the end-to-end labels of the arm's seed. The shared C2 run wrote pred_* only for
    seed 20261015; seed mode derives C2-lab seed s from the shared probabilities into its own run (D-2b-12)."""
    if ARME_SEED:
        return E3E_RUN / "classifiers" / split / f"C2-lab_seed{ARME_SEED}.csv"
    return cls_csv_e(split, "C2", _E().SEED)


def stage_c2lab(ctx: Ctx) -> List[P2.Job]:
    # the test run also needs the val file (blank-image end-to-end labels come from the val run)
    jobs = []
    for sp in (["val", "test"] if ctx.split == "test" else ["val"]):
        jobs.append(_cpu(f"armE_c2lab_seed{ARME_SEED}_{sp}", "self",
                         ["scripts/exp7_c2lab_seed.py", "--src", rel(cls_csv_e(sp, "C2", ARME_SEED)),
                          "--ref", rel(cls_csv_e(sp, "C2", 20261015)), "--seed", str(ARME_SEED),
                          "--out", rel(c2_e2e_csv(sp))], [c2_e2e_csv(sp)],
                         f"C2-lab seed {ARME_SEED} ({sp}) from the shared C2 probabilities and C2 seed {ARME_SEED} "
                         "frozen params; reads model outputs only (D-2b-12)"))
    return jobs


def kens3_csv(split: str) -> Path:
    return E3E / "classifiers" / split / "K-ENS3_seeds3.csv"


def cache_record(split: str) -> Path:
    return E3E / "caches" / f"raddino_perturbed_{split}.json"


def gen_name_e(model: str, split: str) -> str:
    E = _E()
    return f"{E.FILE_TAG[model]}_seed{E.SEED}_{split}_exp3E"


def gen_dir_e(split: str) -> Path:
    return E3E_RUN / "generations" / split


def lab_dir_e(split: str) -> Path:
    return E3E_RUN / "scoring" / "chexbert" / split


def rg_dir_e(split: str) -> Path:
    return E3E_RUN / "scoring" / "radgraph" / split


def metrics_json_e(split: str) -> Path:
    return RESULTS_E / f"audit_{split}_metrics_armE.json"


def c2lab_file(split: str) -> Path:
    return _E().C2LAB_DIR[split] / f"{split}_labels.csv"


def c0_files(split: str, model: str) -> Dict[str, Path]:
    E = _E()
    g, lab = E.C0_DIRS[split]
    name = E.C0_NAME[(split, model)]
    return {"generations": g / f"{name}.csv", "labels": lab / f"{name}.csv"}


# ------------------------------------------------------------------ safety
def queue_busy() -> Optional[str]:
    """A held Experiment 2 lock or G1-arm Experiment 3 lock (one GPU job at a time), else None."""
    name = X.exp2_queue_busy()
    if name:
        return f"experiment2/{name}"
    for lock in sorted(X.LOGS.glob("*_queue.lock")) if X.LOGS.exists() else []:
        if P2.phase4_running(lock):
            return f"experiment3/{lock.name}"
    return None


def refuse_test_e(args) -> None:
    X.refuse_test(args)
    if not str(getattr(args, "reason", "") or "").startswith(REASON_PREFIX):
        raise SystemExit(f"test-split work refused: --reason must start with '{REASON_PREFIX} <n>/"
                         f"{_E().PLANNED_TEST_ACCESSES_E}'")


def count_arm_e_accesses(log_path=None) -> int:
    """Experiment-3 log rows of arm E (model id ``armE:*`` or the arm-E reason prefix)."""
    import csv

    from xraybench.evaluate import TEST_ACCESS_LOG

    p = Path(log_path or TEST_ACCESS_LOG)
    if not p.exists() or not p.stat().st_size:
        return 0
    with open(p, newline="") as f:
        return sum(1 for r in csv.DictReader(f) if r.get("experiment") == "experiment3" and
                   (str(r.get("model_id", "")).startswith(_E().ACCESS_PREFIX)
                    or str(r.get("reason", "")).startswith(REASON_PREFIX)))


def print_test_plan(out=None) -> int:
    E = _E()
    out = out or sys.stdout
    plan = E.test_access_plan_e()
    print("Experiment 3 arm E (A-E3-2): planned test-access list (P10(3) counting)", file=out)
    print(f"{'#':>3}  {'kind':<11} {'model':<16} {'seed':<9} what", file=out)
    for p in plan:
        print(f"{p['n']:>3}  {p['kind']:<11} {p['model']:<16} {p['seed']:<9} {p['what']}", file=out)
    print(f"planned: {len(plan)} (formula {E.PLANNED_TEST_ACCESSES_E}); arm-E rows already logged: "
          f"{count_arm_e_accesses()}; with the G1 arm ({X.PLANNED_TEST_ACCESSES}) the Experiment 3 total is "
          f"{X.PLANNED_TEST_ACCESSES + E.PLANNED_TEST_ACCESSES_E}. C0 = Exp 2b test generations and C1 = the G1 "
          "arm's output: no new access.", file=out)
    return 0 if len(plan) == E.PLANNED_TEST_ACCESSES_E else 1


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
    return P2.Job(job_id, "cpu", env, argv, outputs, desc, blocked, require_finished, extra_env=dict(X.CPU_ENV))


def _gpu(job_id, env, argv, outputs, desc, blocked=None, require_finished=False) -> P2.Job:
    # expandable_segments is a torch>=2 allocator option; torch 1.12 (xraygpt env) rejects it (P12)
    extra = {} if env == "xraygpt" else {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    return P2.Job(job_id, "gpu", env, argv, outputs, desc, blocked, require_finished, extra_env=extra)


def _access_args(ctx: Ctx, n: int, what: str) -> List[str]:
    if ctx.split != "test":
        return []
    E = _E()
    return ["--test-run", "--reason", f"{REASON_PREFIX} {n}/{E.PLANNED_TEST_ACCESSES_E}: {what}"]


def _cpu_test_args(ctx: Ctx) -> List[str]:
    return ["--test-run", "--reason", f"{REASON_PREFIX} (CPU step, not an access): {ctx.reason or '<reason>'}"] \
        if ctx.split == "test" else []


def stage_base(ctx: Ctx) -> List[P2.Job]:
    s = ctx.split
    need = [X.audit_path(s), X.ref_labels(s), X.c1_predictions(s), c2lab_file(s), X.base_dir(s) / "donors.csv"]
    missing = [rel(p) for p in need if not Path(p).exists()]
    return [_cpu(f"armE_build_base_{s}", "self", [SELF, "build-base", "--split", s, *_cpu_test_args(ctx)],
                 [base_dir_e(s) / "base_summary_armE.json"],
                 "arm-E FP/FN/COR draws (C2-lab membership), SW donors (C2-lab Jaccard), S donors = G1 arm's",
                 f"missing inputs: {', '.join(missing)}" if missing else None, require_finished=True)]


def _pert_caches_e(split: str) -> List[str]:
    out = ["--perturbed-cache", rel(PERT_E["val"])] if split == "test" else []     # blank image: val cache
    return out + ["--perturbed-cache", rel(PERT_E[split])]


def stage_cache(ctx: Ctx) -> List[P2.Job]:
    s = ctx.split
    real = X.realised_csv(s)
    blocked = None if real.exists() else "G1 arm's realised perturbations missing (G1 cache stage)"
    return [_gpu(f"armE_cache_raddino_{s}", "xrb-llm",
                 [WORKER_E, "cache-raddino", "--split", s, "--realised", rel(real), "--out", rel(PERT_E[s]),
                  "--record", rel(cache_record(s)), *_access_args(ctx, 1, "perturbed RAD-DINO cache")],
                 [cache_record(s)], "G1 realised perturbations -> RAD-DINO preprocessing (bit-checked) -> 145 x 768 "
                 "RAD-DINO tokens", blocked, require_finished=True)]


def stage_classify(ctx: Ctx) -> List[P2.Job]:
    E = _E()
    s = ctx.split
    real = X.realised_csv(s)
    studies = X.base_dir(s) / "studies.csv"
    jobs = []
    for i, seed in enumerate(E.CLS_SEEDS):
        out = cls_csv_e(s, "C2", seed)
        jobs.append(_gpu(f"armE_classify_C2_seed{seed}_{s}", "xrb-llm",
                         [WORKER_E, "classify", "--split", s, "--model", "C2", "--seed", str(seed), "--realised",
                          rel(real), "--studies", rel(studies), "--out", rel(out),
                          *_access_args(ctx, 2 + i, f"C2 seed {seed}")],
                         [Path(str(out) + ".json"), out],
                         f"C2 seed {seed} on original + perturbed images" + (" (end-to-end labels)" if seed == E.SEED else ""),
                         None if real.exists() else "G1 realised perturbations missing", require_finished=True))
    for i, seed in enumerate(E.CLS_SEEDS):
        out = cls_csv_e(s, "K-RAD", seed)
        jobs.append(_gpu(f"armE_classify_K-RAD_seed{seed}_{s}", "xrb-llm",
                         [WORKER_E, "classify", "--split", s, "--model", "K-RAD", "--seed", str(seed), "--realised",
                          rel(real), "--studies", rel(studies), *_pert_caches_e(s), "--out", rel(out),
                          *_access_args(ctx, 5 + i, f"K-RAD seed {seed}")],
                         [Path(str(out) + ".json"), out], f"K-RAD seed {seed}: original + perturbed RAD-DINO tokens",
                         None if cache_record(s).exists() else "arm-E RAD-DINO cache pending", require_finished=True))
    members = []
    for m, f in (("C2", lambda sd: cls_csv_e(s, "C2", sd)), ("C1", lambda sd: X.cls_csv(s, "C1", sd)),
                 ("K-RAD", lambda sd: cls_csv_e(s, "K-RAD", sd))):
        members += ["--member", f"{m}=" + ",".join(rel(f(sd)) for sd in E.CLS_SEEDS)]
    need = [cls_csv_e(s, m, sd) for m in ("C2", "K-RAD") for sd in E.CLS_SEEDS] + [X.cls_csv(s, "C1", sd) for sd in E.CLS_SEEDS]
    jobs.append(_cpu(f"armE_ensemble_K-ENS3_{s}", "xrb-llm",
                     [WORKER_E, "ensemble", "--split", s, *members, "--out", rel(kens3_csv(s)),
                      *_access_args(ctx, 8, "K-ENS3")],
                     [Path(str(kens3_csv(s)) + ".json"), kens3_csv(s)],
                     "K-ENS3 = per-seed logit mean of C2, C1 (G1 arm) and K-RAD (exploratory)",
                     None if all(p.exists() for p in need) else "member predictions pending", require_finished=True))
    return jobs


def stage_final(ctx: Ctx) -> List[P2.Job]:
    E = _E()
    s = ctx.split
    need = [c2_e2e_csv(s), base_dir_e(s) / "base_summary_armE.json", cache_record(s)]
    out = cond_dir_e(s) / "conditions_summary_armE.json"
    return [_cpu(f"armE_build_final_{s}", "self", [SELF, "build-final", "--split", s, *_cpu_test_args(ctx)], [out],
                 "condition manifests G-ENC and L* (seed 20261015) incl. end-to-end rows; hashes",
                 None if all(p.exists() for p in need) else "C2 end-to-end labels / base / cache pending",
                 require_finished=True)]


def _pin(split: str, model: str) -> List[str]:
    sums = cond_dir_e(split) / "checksums.sha256"
    p = cond_csv_e(split, model)
    if p.exists() and sums.exists():
        from xraybench.data import checksum_for

        want = checksum_for(sums, p.name)
        return ["--conditions-sha256", want] if want else []
    return []


def stage_generate(ctx: Ctx) -> List[P2.Job]:
    E = _E()
    s = ctx.split
    try:
        fz = E.frozen_systems()
    except (OSError, KeyError, ValueError) as exc:
        fz = None
        ctx.missing.append(f"TEST_FREEZE.json: {exc}")
    jobs = []
    for i, m in enumerate(E.MODELS_E):
        name = gen_name_e(m, s)
        cpath = cond_csv_e(s, m)
        sys_ = (fz or {}).get(m, {})
        run_dir, ck, sha = sys_.get("run_dir", rel(E.RUN_DIR[m])), E.CHECKPOINT[m], sys_.get("sha256")
        blocked = None if cpath.exists() else "condition manifest not built yet (conditions-final)"
        common = ["--run-dir", run_dir, "--checkpoint", ck, "--split", s, "--conditions", rel(cpath), *_pin(s, m),
                  "--batch-size", str(E.GEN_BATCH[m]), "--vram-cap-mib", str(E.GEN_VRAM_CAP_MIB),
                  "--out-dir", rel(gen_dir_e(s)), "--name", name, *_access_args(ctx, ACCESS_N["generate"][i], f"generation {m}")]
        if m == E.GENC:
            argv = [GEN_E, *common, *(["--expect-checkpoint-sha256", sha] if sha else []), *_pert_caches_e(s)]
        else:     # L* = G3-C2lab: the Exp 2 engine, unchanged (labels only, no image rows)
            argv = [X.GEN, "--source", "trained", *common]
        jobs.append(_gpu(f"armE_gen_{name}", "xrb-llm", argv, [gen_dir_e(s) / f"{name}.json", gen_dir_e(s) / f"{name}.csv"],
                         f"{m}: every arm-E {s} condition row, one invocation (P8, bf16, batch {E.GEN_BATCH[m]}, "
                         f"{E.GEN_VRAM_CAP_MIB} MiB cap)", blocked, require_finished=True))
    return jobs


def stage_label(ctx: Ctx) -> List[P2.Job]:
    E = _E()
    s = ctx.split
    jobs = []
    for m in E.MODELS_E:
        name = gen_name_e(m, s)
        g = gen_dir_e(s) / f"{name}.csv"
        out = lab_dir_e(s) / f"{name}.csv"
        jobs.append(_gpu(f"armE_chexbert_{name}", "xraygpt",
                         [X.EVAL, "chexbert-label", "--predictions", rel(g), "--out", rel(out), "--cache",
                          rel(lab_dir_e(s) / "chexbert_cache.npz"), "--device", "cuda"], [out],
                         f"CheXbert labels of {name} (row-aligned)", None if g.exists() else "generation pending"))
    return jobs


def stage_radgraph(ctx: Ctx) -> List[P2.Job]:
    E = _E()
    s = ctx.split
    jobs = []
    for m in E.MODELS_E:
        name = gen_name_e(m, s)
        g = gen_dir_e(s) / f"{name}.csv"
        c0 = c0_files(s, m)["generations"]
        out = rg_dir_e(s) / f"{name}.csv"
        jobs.append(_gpu(f"armE_radgraph_{name}", "xrb-radgraph",
                         [X.WORKER, "radgraph-exp3", "--split", s, "--generations", rel(g), "--conditions",
                          rel(cond_csv_e(s, m)), "--c0", rel(c0), "--device", "cuda", "--out", rel(out)],
                         [Path(str(out) + ".json"), out],
                         f"RadGraph F1 (partial) of {name}: C0r/S/PS/SW rows and C0 vs own/donor reference",
                         None if (g.exists() and c0.exists()) else "generation / Exp 2b C0 pending", require_finished=True))
    return jobs


def stage_metrics(ctx: Ctx) -> List[P2.Job]:
    s = ctx.split
    return [_cpu(f"armE_metrics_{s}", "self", [SELF, "metrics", "--split", s, *_access_args(ctx, ACCESS_N["metrics"], "arm-E metrics")],
                 [metrics_json_e(s)], "arm-E endpoints (paired patient bootstrap, own Holm families, gate)",
                 None if lab_dir_e(s).exists() else "labels pending", require_finished=True)]


STAGES = [("conditions-base", stage_base), ("cache", stage_cache), ("classify", stage_classify),
          ("conditions-final", stage_final), ("generate", stage_generate), ("label", stage_label),
          ("radgraph", stage_radgraph), ("metrics", stage_metrics)]
if ARME_SEED:     # caches and classifier outputs are shared (already made for all three seeds): not re-run
    STAGES = [st for st in STAGES if st[0] not in ("cache", "classify")]
    STAGES.insert(1, ("c2lab", stage_c2lab))


# ------------------------------------------------------------------ GPU estimate
def _eligibility() -> Optional[Dict[str, int]]:
    """Realised arm-E val eligibility if the arm-E base exists, else the G1 arm's val counts (proxy; aggregates)."""
    for path, src in ((base_dir_e("val") / "base_summary_armE.json", "arm E"),
                      (X.base_dir("val") / "base_summary.json", "G1 arm (proxy)")):
        rec = P2.load_json(path)
        if rec:
            inj = rec["injections"]
            return {"n": int(rec["n_audit"]), "eligible_fp": int(inj["fp"]["n"]), "eligible_fn": int(inj["fn"]["n"]),
                    "eligible_cor": int(inj["cor"]["n"]), "eligible_sw": int(rec["donors_SW"]["eligible"]), "source": src}
    return None


def _val_occl_pairs(default: int = 50) -> int:
    """Synthetic-box (OR, OI) pairs realised by the G1 val cache (aggregate count), else the planned 50."""
    p = X.realised_csv("val")
    if not p.exists():
        return default
    import pandas as pd

    r = pd.read_csv(p, dtype=str, keep_default_na=False, usecols=["key", "kind", "ok"])
    ok = set(r.loc[(r["kind"] == "occlusion") & (r["ok"] == "1"), "key"])
    return sum(1 for k in ok if "|OR|" in k and k.replace("|OR|", "|OI|") in ok)


def estimate_e(eligible: Optional[Dict[str, int]] = None, *, occl_pairs: Optional[int] = None,
               val_occl_pairs: Optional[int] = None) -> Dict[str, object]:
    """GPU hours of arm E per split (generation rows from built manifests when they exist)."""
    E = _E()
    d3 = X._d3()
    val_occl_pairs = _val_occl_pairs() if val_occl_pairs is None else val_occl_pairs
    occl_pairs = occl_pairs or d3.PLANNING_OCCLUSION_PAIRS
    sizes = {"val": sum(d3.VAL_QUOTA.values()), "test": sum(d3.TEST_QUOTA.values())}
    nested = {sp: {k: v.get(sp, 0) for k, v in d3.NESTED.items()} for sp in sizes}
    out: Dict[str, object] = {"arm": "E", "rates": {"generation_s_per_row": E.GEN_S_PER_ROW, "model_load_s": E.MODEL_LOAD_S,
                                                    "raddino_img_per_s": E.RADDINO_IMG_PER_S, "cnn_img_per_s": E.CNN_IMG_PER_S,
                                                    "chexbert_texts_per_s": E.CHEXBERT_TEXTS_PER_S,
                                                    "radgraph_texts_per_s": E.RADGRAPH_TEXTS_PER_S,
                                                    "thermal_margin": E.THERMAL_MARGIN},
                              "eligibility": eligible, "splits": {}}
    totals = {"upper": 0.0, "expected": 0.0}
    for split, n in sizes.items():
        n_occ = occl_pairs if split == "test" else val_occl_pairs
        sp = {}
        for mode in ("upper", "expected"):
            el = None
            if mode == "expected" and eligible:
                el = {k: int(round(eligible[k] / eligible["n"] * n)) for k in
                      ("eligible_fp", "eligible_fn", "eligible_cor", "eligible_sw")}
            rows, gen_h, rg_rows, gen_rows = {}, 0.0, 0, 0
            for m in E.MODELS_E:
                p = cond_csv_e(split, m)
                if p.exists():
                    import pandas as pd

                    c = pd.read_csv(p, usecols=["condition", "radgraph"])
                    r = int(len(c))
                    rg_rows += int(c["radgraph"].astype(int).sum())
                else:
                    pr = E.planned_rows_e(m, split, n, nested[split], n_occ, el)
                    r = sum(pr.values()) + (1 if split == "val" else 0)
                    rg_rows += sum(v for k, v in pr.items() if d3.CONDITION_BY_CODE[k].radgraph)
                rows[m] = r
                gen_rows += r
                gen_h += (r * E.GEN_S_PER_ROW[m] + E.MODEL_LOAD_S) / 3600
            n_pert = (1 + n + 2 * val_occl_pairs) if split == "val" else (n + 4 * occl_pairs)
            cache_h = (n_pert / E.RADDINO_IMG_PER_S + 300) / 3600
            n_keys = 2 * n + n_pert
            cls_h = (3 * (n_keys / E.CNN_IMG_PER_S + 60) + 3 * (n_keys / 500 + 60)) / 3600
            label_h = (gen_rows / E.CHEXBERT_TEXTS_PER_S + 2 * 30) / 3600
            rg_h = ((3 * rg_rows + 2 * n) / E.RADGRAPH_TEXTS_PER_S + 2 * 60) / 3600
            central = gen_h + cache_h + cls_h + label_h + rg_h
            sp[mode] = {"generation_rows": gen_rows, "rows_per_model": rows,
                        "gpu_h": {"generation": round(gen_h, 2), "feature_cache": round(cache_h, 2),
                                  "classifiers": round(cls_h, 2), "chexbert": round(label_h, 2),
                                  "radgraph": round(rg_h, 2), "central": round(central, 2),
                                  "planning_x1.15": round(central * E.THERMAL_MARGIN, 2)}}
            totals[mode] += central
        out["splits"][split] = sp
    out["total_gpu_h"] = {m: {"central": round(v, 2), "planning_x1.15": round(v * E.THERMAL_MARGIN, 2)}
                          for m, v in totals.items()}
    out["accepted_increment_gpu_h"] = list(E.ARM_E_BUDGET_GPU_H)
    out["within_accepted_increment"] = {m: bool(v * E.THERMAL_MARGIN <= E.ARM_E_BUDGET_GPU_H[1]) for m, v in totals.items()}
    out["ceiling_gpu_h_experiment3"] = E.CEILING_GPU_H
    return out


# ------------------------------------------------------------------ build-base
def _labels_table(split: str):
    from xraybench import generator_prompts as gp

    E = _E()
    return gp.InjectedLabels.from_labels_dir(E.C2LAB_DIR[split], split, seed=E.SEED).table


def cmd_build_base(args) -> int:
    import numpy as np
    import pandas as pd

    from xraybench import CHEXBERT_COLUMNS, LABEL_COLUMNS, RAW_LABEL_COLUMNS
    from xraybench.evaluate import git_state, utc_now

    E = _E()
    split = args.split
    if split == "test":
        refuse_test_e(args)
    audit = X.load_audit(split)
    frame = X._manifest_frame(split)
    ids = audit["study_id"].tolist()
    f = frame.set_index("study_id")
    c2lab = _labels_table(split)
    ref = pd.read_csv(X.ref_labels(split), dtype={"study_id": str}).set_index("study_id")
    c1m, c1t = X._c1_mean(split, ids)
    fp, fn, cor, inj_summary = E.injection_tables_e(ids, ref.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy(int),
                                                    f.loc[ids, list(LABEL_COLUMNS)].to_numpy(int),
                                                    f.loc[ids, list(RAW_LABEL_COLUMNS)].to_numpy(float), c1m, c1t, c2lab)
    g1 = pd.read_csv(X.base_dir(split) / "donors.csv", dtype=str, keep_default_na=False).set_index("study_id")
    rec = f.loc[ids].reset_index()
    sw = E.sw_donors_e(rec, frame, c2lab).set_index("study_id")
    donors = pd.DataFrame({"study_id": ids, "donor_S": g1.reindex(ids)["donor_S"].to_numpy(),
                           "donor_SW": sw.reindex(ids)["donor_study_id"].to_numpy(),
                           "sw_candidates": sw.reindex(ids)["n_candidates"].to_numpy(),
                           "sw_jaccard": sw.reindex(ids)["jaccard"].to_numpy()})
    if donors["donor_S"].isin(["", None]).any() or donors["donor_S"].isna().any():
        raise SystemExit("the G1 arm's S donors do not cover the audit set")
    inj = pd.DataFrame({"study_id": ids, "fp_label": [fp.get(s, (None, None))[0] for s in ids],
                        "fp_explicit_negation": [fp.get(s, (None, None))[1] for s in ids],
                        "fn_label": [fn.get(s) for s in ids], "cor_label": [cor.get(s) for s in ids]})
    out = base_dir_e(split)
    hashes = {"donors_armE.csv": X._write_tracked_csv(out / "donors_armE.csv", donors),
              "injections_armE.csv": X._write_tracked_csv(out / "injections_armE.csv", inj)}
    missing_lab = sorted(set(ids) | set(donors["donor_S"]))
    n_missing = sum(1 for s in missing_lab if s not in c2lab)
    if n_missing:
        raise SystemExit(f"{n_missing} audit / donor studies have no C2-lab label list")
    summary = {"arm": "E", "amendment": E.AMENDMENT, "split": split, "audit_sha256": X.sha256_file(X.audit_path(split)),
               "n_audit": len(ids),
               "donors_S": {"n": int(donors["donor_S"].notna().sum()), "source": "G1 arm base/donors.csv",
                            "g1_donors_sha256": X.sha256_file(X.base_dir(split) / "donors.csv")},
               "donors_SW": {"eligible": int(donors["donor_SW"].notna().sum()),
                             "excluded_no_donor": int(donors["donor_SW"].isna().sum()),
                             "jaccard_mean": float(np.nanmean(donors["sw_jaccard"].to_numpy(float)))
                             if donors["donor_SW"].notna().any() else None},
               "injections": inj_summary,
               "inputs": {"c2lab_labels": X.sha256_file(c2lab_file(split)), "ref_labels": X.sha256_file(X.ref_labels(split)),
                          "c1_predictions": X.sha256_file(X.c1_predictions(split))},
               "implementation_choices": E.IMPLEMENTATION_CHOICES_E, "files_sha256": hashes, "code": git_state(),
               "finished_utc": utc_now()}
    (out / "base_summary_armE.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({"split": split, "n_audit": len(ids), "fp": inj_summary["fp"]["n"], "fn": inj_summary["fn"]["n"],
                      "cor": inj_summary["cor"]["n"], "sw": summary["donors_SW"]["eligible"]}))
    return 0


# ------------------------------------------------------------------ build-final
def cmd_build_final(args) -> int:
    import pandas as pd

    from xraybench import exp3_design as d3
    from xraybench.evaluate import git_state, utc_now

    E = _E()
    split = args.split
    if split == "test":
        refuse_test_e(args)
    audit = X.load_audit(split)
    base = base_dir_e(split)
    donors = pd.read_csv(base / "donors_armE.csv", dtype=str, keep_default_na=False)
    inj = pd.read_csv(base / "injections_armE.csv", dtype=str, keep_default_na=False)
    real = pd.read_csv(X.realised_csv(split), dtype=str, keep_default_na=False)
    cache_meta = json.loads((PERT_E[split] / "meta.json").read_text())
    if not cache_meta.get("complete"):
        raise SystemExit("the arm-E RAD-DINO cache is incomplete")
    cached = set(pd.read_csv(PERT_E[split] / "index.csv", dtype=str)["study_id"])
    ok = set(real.loc[real["ok"] == "1", "key"]) & cached
    if split == "test":
        vm = json.loads((PERT_E["val"] / "meta.json").read_text())
        if vm.get("complete") and "B" in set(pd.read_csv(PERT_E["val"] / "index.csv", dtype=str)["study_id"]):
            ok.add("B")
    labels = {E.SEED: _labels_table(split)}
    c = pd.read_csv(c2_e2e_csv(split), dtype={"key": str, "study_id": str})
    e2e = {E.SEED: E.label_lists(c[~c["key"].str.startswith("orig|")], key_col="key")}
    if split == "test":           # the blank image's end-to-end labels come from the val run
        cv = pd.read_csv(c2_e2e_csv("val"), dtype={"key": str})
        e2e[E.SEED].update(E.label_lists(cv[cv["key"] == "B"], key_col="key"))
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
    occl, excluded = {}, 0
    for k in occ["key"]:
        _, sid, cat, region, fill = k.split("|")
        partner = "|".join(["occlusion", sid, cat, "OI" if region == "OR" else "OR", fill])
        if k in ok and partner in ok:
            occl[(sid, cat, region, fill)] = k
        elif region == "OR":
            excluded += 1
    fp = {r.study_id: (r.fp_label, int(float(r.fp_explicit_negation))) for r in inj.itertuples() if r.fp_label}
    fn = {r.study_id: r.fn_label for r in inj.itertuples() if r.fn_label}
    cor = {r.study_id: r.cor_label for r in inj.itertuples() if r.cor_label}
    fill_c0 = audit.loc[audit["source"] == "val_fill", "study_id"].tolist() if "source" in audit.columns else []
    ci = d3.ConditionInputs(split=split, audit=audit, prompt_labels=labels,
                            donors_S=dict(zip(donors["study_id"], donors["donor_S"])),
                            donors_SW={a: (b or None) for a, b in zip(donors["study_id"], donors["donor_SW"])},
                            fp=fp, fn=fn, cor=cor, occlusion_keys=occl, e2e_labels=e2e, fill_c0=fill_c0,
                            occlusion_levels=levels, occlusion_diffs=diffs)
    summary = {"arm": "E", "amendment": E.AMENDMENT, "split": split, "models": {},
               "excluded_occlusion_pairs": excluded, "n_occlusion_keys": len(occl),
               "dropped_conditions": dict(E.DROPPED_CONDITIONS),
               "cache": {"rows": cache_meta.get("rows"), "sha256": cache_meta.get("sha256"),
                         "bit_identity_check": cache_meta.get("bit_identity_check")}}
    lines = []
    for m in E.MODELS_E:
        df = E.build_condition_frame_e(m, ci)
        bad = df["pert_key"].notna() & (df["pert_key"] != "") & ~df["pert_key"].isin(ok)
        bad &= df["image_source"].str.startswith("pert:")
        if bad.any():
            raise SystemExit(f"{m}: {int(bad.sum())} rows reference uncached perturbations")
        p = cond_csv_e(split, m)
        h = X._write_tracked_csv(p, df)
        lines.append(f"{h}  {p.name}")
        summary["models"][m] = {"rows": int(len(df)), "sha256": h, "per_condition": df["condition"].value_counts().to_dict()}
    (cond_dir_e(split) / "checksums.sha256").write_text("\n".join(lines) + "\n")
    summary.update({"code": git_state(), "finished_utc": utc_now()})
    (cond_dir_e(split) / "conditions_summary_armE.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({m: v["rows"] for m, v in summary["models"].items()}))
    return 0


# ------------------------------------------------------------------ metrics
def load_audit_data_e(split: str, *, policy: str = "u_zero"):
    import numpy as np
    import pandas as pd

    from xraybench import CHEXBERT_COLUMNS, LABEL_COLUMNS
    from xraybench import exp3_metrics as M

    E = _E()
    audit = X.load_audit(split)
    frame = X._manifest_frame(split).set_index("study_id")
    ref = pd.read_csv(X.ref_labels(split), dtype={"study_id": str}).set_index("study_id")
    ref_codes = {s: ref.loc[s, list(CHEXBERT_COLUMNS)].to_numpy(int) for s in ref.index}
    uz = {s: frame.loc[s, list(LABEL_COLUMNS)].to_numpy(int) for s in audit["study_id"]}
    runs = {}
    for m in E.MODELS_E:
        name = gen_name_e(m, split)
        gpath, lpath = gen_dir_e(split) / f"{name}.csv", lab_dir_e(split) / f"{name}.csv"
        if not gpath.exists() or not lpath.exists():
            continue
        cond = pd.read_csv(cond_csv_e(split, m), dtype=str, keep_default_na=False)
        gen = pd.read_csv(gpath, dtype={"study_id": str, "row_key": str}, usecols=["study_id", "row_key"])
        lab = pd.read_csv(lpath, dtype={"study_id": str})
        if list(gen["row_key"]) != list(cond["row_key"]) or list(lab["study_id"]) != list(cond["study_id"]):
            raise SystemExit(f"{name}: generation / label rows are not aligned with the condition manifest")
        codes = lab[list(CHEXBERT_COLUMNS)].to_numpy(int)
        c0l = pd.read_csv(c0_files(split, m)["labels"], dtype={"study_id": str}).set_index("study_id")
        c0 = {sid: c0l.loc[sid, list(CHEXBERT_COLUMNS)].to_numpy(int) for sid in c0l.index}
        for i in np.flatnonzero(cond["condition"].to_numpy() == "C0"):
            c0[cond["study_id"].iat[i]] = codes[i]
        keep = cond["condition"] != "C0"
        rpath = rg_dir_e(split) / f"{name}.csv"
        rg = pd.read_csv(rpath, dtype={"row_key": str}) if rpath.exists() else None
        runs[(m, E.SEED)] = M.RunRows(m, E.SEED, cond[keep].reset_index(drop=True), codes[keep.to_numpy()], c0, rg)
    classifiers = {}

    def add(model, seed, path, val_path=None):
        if not Path(path).exists():
            return
        df = pd.read_csv(path, dtype={"key": str, "study_id": str})
        if seed is not None:
            df = df[df["seed"].astype(int) == int(seed)]
        if split == "test" and val_path is not None and Path(val_path).exists():   # blank image: val run
            v = pd.read_csv(val_path, dtype={"key": str, "study_id": str})
            if seed is not None:
                v = v[v["seed"].astype(int) == int(seed)]
            df = pd.concat([df, v[v["key"] == "B"]], ignore_index=True)
        classifiers[(model, int(seed if seed is not None else df["seed"].iat[0]))] = df.reset_index(drop=True)

    for sd in E.CLS_SEEDS:
        add("C2", sd, cls_csv_e(split, "C2", sd), cls_csv_e("val", "C2", sd))
        add("K-RAD", sd, cls_csv_e(split, "K-RAD", sd), cls_csv_e("val", "K-RAD", sd))
        add("C1", sd, X.cls_csv(split, "C1", sd), X.cls_csv("val", "C1", sd))
        add("K-ENS3", sd, kens3_csv(split), kens3_csv("val"))
    return M.AuditData(split, audit, ref_codes, uz, runs, {E.SEED: _labels_table(split)}, classifiers, policy)


def cmd_metrics(args) -> int:
    from xraybench import exp3_arm_e_metrics as ME
    from xraybench import exp3_metrics as M
    from xraybench.evaluate import TEST_ACCESS_LOG, git_state, guard_split_access, utc_now

    E = _E()
    access = None
    if args.split == "test":
        refuse_test_e(args)
        access = guard_split_access("test", True, args.reason, experiment="experiment3", analysis="evaluate",
                                    model_id=E.ACCESS_PREFIX + "metrics", log_path=TEST_ACCESS_LOG)
    out = {}
    for policy in ("u_zero", "u_ones"):
        out[policy] = ME.compute_arm_e(load_audit_data_e(args.split, policy=policy), n_boot=args.n_boot)
    res = {"experiment": "experiment3", "arm": "E", "amendment": E.AMENDMENT, "split": args.split,
           "primary_policy": "u_zero", "results": out, "implementation_choices": E.IMPLEMENTATION_CHOICES_E,
           "test_access_id": access, "code": git_state(), "finished_utc": utc_now()}
    p = Path(args.out or metrics_json_e(args.split))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(M.to_json(res))
    prim = out["u_zero"]["primary"]
    print(json.dumps({"out": rel(p), "primary_delta": prim.get("delta", {}).get("point"), "n_units": prim.get("n_units")}))
    return 0


MDD_JSON_E = RESULTS_E / "mdd_armE.json"


def cmd_mdd(args) -> int:
    """Arm-E MDD (A-E3-2): SD of the per-pair primary difference OVR-FP G-ENC - L* on audit_val,
    projected to audit_test with the same ICC grid and cluster structure as the G1 arm's MDD
    (run_experiment3.cmd_mdd). One seed, so the per-pair difference is that seed's."""
    import math

    import numpy as np

    from xraybench import exp3_metrics as M
    from xraybench import stats
    from xraybench.evaluate import git_state, utc_now

    E = _E()
    data = load_audit_data_e("val")
    a = M.collect(data, E.LSTAR, M.injection_units(data, "FP", "ovr_fp"))
    b = M.collect(data, E.GENC, M.injection_units(data, "FP", "ovr_fp"))
    common = [u for u in a.units if u in set(b.units)]
    ra, rb = M.restrict(a, common), M.restrict(b, common)
    d = np.mean([rb.num[s] for s in sorted(rb.num)], axis=0) - np.mean([ra.num[s] for s in sorted(ra.num)], axis=0)
    at = X.load_audit("test")
    m = at.groupby("subject_id").size().to_numpy(float)
    m_star = float((m ** 2).sum() / m.sum())
    n_test = int(round(len(common) / max(len(data.audit), 1) * len(at)))
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else float("nan")
    grid = {}
    for icc in (0.0, 0.1, 0.3, 0.5):
        deff = 1 + (m_star - 1) * icc
        grid[str(icc)] = stats.mdd_from_sd(sd / math.sqrt(max(n_test / deff, 1)))
    rec = {"arm": "E", "amendment": E.AMENDMENT, "endpoint": "OVR-FP G-ENC - L* (arm-E primary)", "alpha": 0.05,
           "power": 0.80, "val_pairs": len(common), "sd_per_pair_delta": sd, "test_pairs_projected": n_test,
           "test_m_star": m_star, "mdd_by_icc": grid, "mdd_conservative": max(grid.values()),
           "icc_note": "not estimable on audit_val (one study per patient)", "seeds": "one (D-2b-2)",
           "code": git_state(), "finished_utc": utc_now()}
    MDD_JSON_E.parent.mkdir(parents=True, exist_ok=True)
    MDD_JSON_E.write_text(json.dumps(rec, indent=1))
    print(json.dumps({"mdd_conservative": rec["mdd_conservative"], "val_pairs": len(common)}))
    return 0


# ------------------------------------------------------------------ CLI
def print_summary(split: str, jobs_by_stage: Dict[str, List[P2.Job]], est: Dict[str, object]) -> None:
    n = sum(len(v) for v in jobs_by_stage.values())
    gpu = sum(1 for v in jobs_by_stage.values() for j in v if j.resource == "gpu")
    print(f"\n[armE {split}] jobs: {n} (gpu {gpu}, cpu {n - gpu}); by stage: "
          + ", ".join(f"{k} {len(v)}" for k, v in jobs_by_stage.items()))
    sp = est["splits"][split]
    for mode in ("upper", "expected"):
        print(f"[armE {split}] GPU-h ({mode}): {json.dumps(sp[mode]['gpu_h'])}; generation rows "
              f"{sp[mode]['generation_rows']} {json.dumps(sp[mode]['rows_per_model'])}")
    print(f"arm E total GPU-h (both splits, planning x1.15): "
          f"{json.dumps({m: v['planning_x1.15'] for m, v in est['total_gpu_h'].items()})}; accepted increment "
          f"{est['accepted_increment_gpu_h']}; Experiment 3 ceiling {est['ceiling_gpu_h_experiment3']}")


def cmd_run(args) -> int:
    split = args.phase
    busy = queue_busy()
    if not args.dry_run and busy:
        print(f"refused: queue lock {busy} is held (one GPU job at a time; the G1 arm runs first)", file=sys.stderr)
        return 75
    if split == "test":
        print_test_plan()
        if not args.dry_run:
            refuse_test_e(args)
    elif args.test_run:
        raise SystemExit("--test-run is only for --phase test")
    ctx = Ctx(split, args.test_run, args.reason, args.allow_partial)
    if args.dry_run:
        if busy:
            print(f"[dry-run] note: queue lock {busy} is held; a real run would be refused now")
        if split == "test":
            problems = X.test_preconditions(args.test_run, args.reason)
            print(f"[dry-run] test preconditions: {'all met' if not problems else '; '.join(problems)}")
    runner = P2.Runner(f"exp3E_{split}", ctx, args.dry_run, logs=LOGS_E, phase4_busy=lambda: queue_busy() is not None,
                       no_retry=split == "test", resume_approved=args.resume_approved, rerun_access=args.rerun_access,
                       failure_path=E3E_RUN / f"{split}_failure.json")
    rc = runner.run(STAGES)
    if args.dry_run:
        by_stage = {name: fn(Ctx(split, args.test_run, args.reason)) for name, fn in STAGES}
        print_summary(split, by_stage, estimate_e(_eligibility()))
    return rc


def cmd_estimate(args) -> int:
    est = estimate_e(_eligibility())
    print(json.dumps(est, indent=1) if args.verbose else json.dumps(
        {"eligibility": est["eligibility"], "total_gpu_h": est["total_gpu_h"],
         "per_split_planning": {s: {m: v[m]["gpu_h"]["planning_x1.15"] for m in v} for s, v in est["splits"].items()},
         "within_accepted_increment": est["within_accepted_increment"]}, indent=1))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(est, indent=1))
    return 0 if all(est["within_accepted_increment"].values()) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="plan and run (or --dry-run print) one arm-E phase")
    r.add_argument("--phase", required=True, choices=("val", "test"))
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--allow-partial", action="store_true")
    r.add_argument("--test-run", action="store_true")
    r.add_argument("--reason", default=None)
    r.add_argument("--resume-approved", default=None, help="test: deviation id approving a restart (no auto-retry)")
    r.add_argument("--rerun-access", type=int, nargs="*", default=[],
                   help="test: planned access numbers the approved restart may repeat (named in the deviation)")
    for name in ("build-base", "build-final", "metrics"):
        q = sub.add_parser(name)
        q.add_argument("--split", required=True, choices=("val", "test"))
        q.add_argument("--test-run", action="store_true")
        q.add_argument("--reason", default=None)
        if name == "metrics":
            q.add_argument("--n-boot", type=int, default=2000)
            q.add_argument("--out", default=None)
    e = sub.add_parser("estimate")
    e.add_argument("--json", default=None)
    e.add_argument("--verbose", action="store_true")
    sub.add_parser("test-plan")
    sub.add_parser("mdd", help="arm-E MDD from audit_val (CPU)")
    args = ap.parse_args(argv)
    if args.cmd in ("build-base", "build-final", "metrics") and args.split == "val" and args.test_run:
        raise SystemExit("--test-run is only for --split test")
    return {"run": cmd_run, "build-base": cmd_build_base, "build-final": cmd_build_final, "metrics": cmd_metrics, "mdd": cmd_mdd,
            "estimate": cmd_estimate, "test-plan": lambda a: print_test_plan()}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
