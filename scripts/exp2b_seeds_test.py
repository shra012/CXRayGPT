#!/usr/bin/env python3
"""Amendment A-2b-SEEDS step 6: MIMIC test for G-ENC and L* seeds 20261016 / 20261017, and the 3-seed analysis.

Seed 20261015 stays the frozen primary result (``TEST_FREEZE.json``, ``test_results.json``); nothing here
reads or rewrites its records. Per new seed s the run reuses the frozen Exp 2b test workers unchanged
(``scripts/exp2b_test_workers.py``):

1. ``c2lab-labels``: C2-lab test labels from the Exp 2 C2 seed-s test probabilities at their frozen P1
   parameters (test access 1/3).
2. ``generate`` G-ENC seed s at its A13 checkpoint (access 2/3), then L* = G3-C2lab seed s at its A13
   checkpoint (access 3/3). Frozen decoding; the Exp 2b test RAD-DINO cache is re-used (seed independent).
3. CheXbert labels and RadGraph scores of both generations (not accesses, as in Exp 2 P10(3)).

``analyze`` (one logged access) runs once, after both seeds: CheXbert micro-F1-14 and RadGraph F1 per seed
and as 3-seed means for G-ENC, L* and the seed-matched G1 (Exp 2 per-seed files), seed-paired patient
bootstrap (B = 2000, seed 20261015, the same draws for every system), and the G-ENC seed SD. No Holm family:
sensitivity estimates only (amendment, "Analyses fixed now").

Accesses are logged by the xraybench guard under ``experiment2b_seeds`` (env ``XRB_TEST_EXPERIMENT`` read by
the workers), so the seed-20261015 G-ACCESS-2B record stays verifiable. Aggregates only are printed.

Usage (base env)::

  python scripts/exp2b_seeds_test.py freeze --seed 20261016      # after the seed's A13 selections exist
  python scripts/exp2b_seeds_test.py run --seed 20261016 [--dry-run]
  python scripts/exp2b_seeds_test.py analyze                     # after both seeds are scored
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import List, Mapping

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import exp2_pipeline as P2  # noqa: E402
from exp2_pipeline import rel, sha256_file, utc  # noqa: E402
import exp2b_test_run as T  # noqa: E402

SEED15 = T.SEED
NEW_SEEDS = (20261016, 20261017)
SEEDS3 = (SEED15,) + NEW_SEEDS
TAG = "experiment2b_seeds"
SEED_DIR = T.E2B / "seeds"
ROOT = T.RUNS / "test_seeds"
SCORER_CACHE = ROOT / "scorer_cache"
RESULTS = SEED_DIR / "seeds_test_results.json"
GSTAR_EXP2 = "G1"                              # the Exp 2 system, seed-matched per seed
ARMS = ("G-ENC", T.LSTAR)
PREFIX = T.REASON_PREFIX
GPU_LOCK = REPO / "scripts" / "gpu_lock.sh"


def freeze_path(seed: int) -> Path:
    return SEED_DIR / f"TEST_FREEZE_SEED{seed}.json"


def seed_root(seed: int) -> Path:
    return ROOT / f"seed{seed}"


def gen_name(model: str, seed: int, ck: str) -> str:
    return f"{model}_seed{seed}_test_{ck}"


# ====================================================================== freeze
def cmd_freeze(args) -> int:
    s = args.seed
    if s not in NEW_SEEDS:
        raise SystemExit(f"seed {s} is not an amendment seed {NEW_SEEDS}")
    out = freeze_path(s)
    if out.exists():
        raise SystemExit(f"{rel(out)} exists; not overwritten")
    base = json.loads(T.FREEZE_JSON.read_text())
    systems = {}
    for m in ARMS:
        sel = json.loads((T.SEL_DIR / f"selection_{m}_seed{s}.json").read_text())
        if not sel.get("finished_utc") or int(sel["seed"]) != s:
            raise SystemExit(f"selection_{m}_seed{s}.json incomplete")
        run_dir = REPO / sel["run_dir"]
        rec = json.loads((run_dir / "run_record.json").read_text())
        cks = {c["tag"]: c for c in rec.get("checkpoints", [])}
        ck = sel["chosen"]
        sha = sha256_file(REPO / cks[ck]["path"])
        if sha != cks[ck]["sha256"]:
            raise SystemExit(f"{m} seed {s} {ck}: file differs from its run record")
        frozen15 = base["systems"][m]
        systems[m] = {"run_dir": rel(run_dir), "checkpoint": ck, "path": cks[ck]["path"], "sha256": sha,
                      "engine": frozen15["engine"], "gen_batch": frozen15["gen_batch"],
                      "a13_val_micro_f1": sel.get("chexbert_micro_f1_14")}
    pred = T.P2.TEST_PRED_DIR / f"C2_seed{s}_test.csv"
    labels = {"c2_run": rel(P2.RUNS / f"c2_convnext_tiny_224_seed{s}"),
              "predictions": {"path": rel(pred), "sha256": sha256_file(pred), "what": f"Exp 2 C2 seed-{s} test probabilities"},
              "step1_labels_dir": rel(T.RUNS / f"c2lab_labels_seed{s}")}
    plan = [{"n": "1", "kind": "labels", "model": "C2-lab", "seed": str(s)},
            {"n": "2", "kind": "generation", "model": "G-ENC", "seed": str(s)},
            {"n": "3", "kind": "generation", "model": T.LSTAR, "seed": str(s)}]
    fz = {"gate": "A-2b-SEEDS test freeze (sensitivity; seed 20261015 stays primary)", "experiment": TAG, "seed": s,
          "created_utc": utc(), "commit": _git_head(), "amendment": "experiments/experiment2b/AMENDMENT_SEEDS_2026-12-04.md",
          "systems": systems, "labels": labels, "references": base["references"],
          "decoding": "frozen Exp 2b test decoding (TEST_FREEZE.json engines and batches)",
          "planned_test_accesses": plan, "planned_test_access_count": len(plan)}
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fz, indent=1))
    print(json.dumps({"freeze": rel(out), "systems": {m: v["checkpoint"] for m, v in systems.items()}}))
    return 0


def _git_head() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


# ====================================================================== run
def _reason(fz: Mapping, a: Mapping) -> str:
    return (f"{PREFIX} {a['n']}/{fz['planned_test_access_count']}: A-2b-SEEDS seed {fz['seed']} "
            f"{a['kind']} {a['model']}")


def steps(fz: Mapping) -> List[dict]:
    s, root = fz["seed"], seed_root(fz["seed"])
    lab_dir, gen_dir = root / "c2lab_labels_test", root / "generations"
    plan = {(a["kind"], a["model"]): a for a in fz["planned_test_accesses"]}
    acc = lambda k, m: ["--split", "test", "--test-run", "--reason", _reason(fz, plan[(k, m)])]  # noqa: E731
    L = fz["labels"]
    out = [{"id": "labels", "res": "cpu", "env": "base", "done": lab_dir / "label_manifest.json",
            "argv": [T.WORKERS, "c2lab-labels", "--c2-run", L["c2_run"], "--predictions", L["predictions"]["path"],
                     "--expect-predictions-sha256", L["predictions"]["sha256"], "--step1-labels-dir",
                     L["step1_labels_dir"], "--seed", str(s), "--out-dir", rel(lab_dir), *acc("labels", "C2-lab")]}]
    lab_cache = SCORER_CACHE / T.SCORER_CACHES["chexbert"].name
    rg_cache = SCORER_CACHE / T.SCORER_CACHES["radgraph"].name
    for m in ARMS:
        e = fz["systems"][m]
        name = gen_name(m, s, e["checkpoint"])
        gen = [T.WORKERS, "generate", "--engine", e["engine"], "--model-id", m, "--seed", str(s),
               "--expect-checkpoint-sha256", e["sha256"], *acc("generation", m), "--",
               *T._gen_argv(m, {"systems": fz["systems"]}, "test", name, gen_dir, lab_dir)]
        out.append({"id": f"gen_{m}", "res": "gpu", "env": "xrb-llm", "done": gen_dir / f"{name}.json",
                    "require_finished": True, "argv": gen})
        out.append({"id": f"chexbert_{m}", "res": "gpu", "env": "xraygpt", "done": root / "chexbert" / f"{name}.csv",
                    "argv": [T.EVAL, "chexbert-label", "--predictions", rel(gen_dir / f"{name}.csv"), "--out",
                             rel(root / "chexbert" / f"{name}.csv"), "--cache", rel(lab_cache), "--device", "cuda"]})
        out.append({"id": f"radgraph_{m}", "res": "gpu", "env": "xrb-radgraph", "done": root / "radgraph" / f"{name}.csv",
                    "argv": [T.EVAL, "radgraph-score", "--predictions", rel(gen_dir / f"{name}.csv"), "--split", "test",
                             "--reference-column", "report_target", "--cache", rel(rg_cache), "--out",
                             rel(root / "radgraph" / f"{name}.csv"), "--device", "cuda"]})
    return out


def _done(st: Mapping) -> bool:
    p = Path(st["done"])
    if not p.exists():
        return False
    if st.get("require_finished"):
        return bool(json.loads(p.read_text()).get("finished_utc"))
    return True


def _copy_scorer_caches() -> None:
    SCORER_CACHE.mkdir(parents=True, exist_ok=True)
    for src in (T.SCORER_CACHES["chexbert"], T.SCORER_CACHES["radgraph"]):
        seed15_copy = T.SCORER_CACHE_TEST / src.name     # the seed-20261015 test run's private copy (has test texts)
        dst = SCORER_CACHE / src.name
        if not dst.exists():
            shutil.copyfile(seed15_copy if seed15_copy.exists() else src, dst)


def cmd_run(args) -> int:
    fp = freeze_path(args.seed)
    fz = json.loads(fp.read_text())
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", rel(fp)], capture_output=True)
    if tracked.returncode != 0 and not args.dry_run:
        raise SystemExit(f"{rel(fp)} is not committed; commit the freeze before any test access")
    env = dict(os.environ, XRB_TEST_EXPERIMENT=TAG)
    logs = T.LOGS / f"test_seeds{args.seed}"
    if not args.dry_run:
        logs.mkdir(parents=True, exist_ok=True)
        _copy_scorer_caches()
    for st in steps(fz):
        if _done(st):
            print(f"SKIP {st['id']} (done)")
            continue
        cmd = [P2.PY[st["env"]], *st["argv"]]
        if st["res"] == "gpu":
            cmd = ["bash", str(GPU_LOCK), *cmd]
        if args.dry_run:
            print(f"[dry] {st['id']}: {' '.join(cmd)[:260]}")
            continue
        print(f"START {st['id']} {utc()}", flush=True)
        with open(logs / f"{st['id']}.log", "a") as lf:
            # expandable_segments is a torch>=2 allocator option; torch 1.12 (xraygpt env) rejects it (P12, D-2b-11)
            st_env = env if st["env"] == "xraygpt" else dict(env, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            rc = subprocess.run(cmd, cwd=REPO, env=st_env, stdout=lf, stderr=subprocess.STDOUT).returncode
        print(f"EXIT {st['id']} code={rc} {utc()}", flush=True)
        if rc != 0 or not _done(st):
            print(f"STOPPED at {st['id']} (no automatic retry; log {rel(logs / (st['id'] + '.log'))})", flush=True)
            return 1
    return 0


# ====================================================================== analysis
def model_paths() -> dict:
    """Per-seed CheXbert / RadGraph files of G-ENC, L* and G1 (seed 15 from the frozen test run)."""
    fz15 = json.loads(T.FREEZE_JSON.read_text())
    out = {m: {} for m in ("G-ENC", T.LSTAR, GSTAR_EXP2)}
    for m in ARMS:
        name = gen_name(m, SEED15, fz15["systems"][m]["checkpoint"])
        out[m][SEED15] = {"chexbert": T.LAB_TEST / f"{name}.csv", "radgraph": T.RG_TEST / f"{name}.csv"}
        for s in NEW_SEEDS:
            fz = json.loads(freeze_path(s).read_text())
            name = gen_name(m, s, fz["systems"][m]["checkpoint"])
            out[m][s] = {"chexbert": seed_root(s) / "chexbert" / f"{name}.csv",
                         "radgraph": seed_root(s) / "radgraph" / f"{name}.csv"}
    g1 = T.REUSE_REPORT["G1"]
    for s in SEEDS3:
        out[GSTAR_EXP2][s] = {"chexbert": g1["chexbert"], "radgraph": g1["radgraph"]}
    return out


def cmd_analyze(args) -> int:
    from xraybench import LOCKED_MANIFEST_SHA256
    from xraybench import evaluate as E
    from xraybench import report_metrics as R
    from xraybench import stats as S
    from xraybench.evaluate import LOCKED_MANIFEST, guard_split_access

    if RESULTS.exists():
        raise SystemExit(f"{rel(RESULTS)} exists; not overwritten")
    paths = model_paths()
    missing = [rel(p) for m in paths.values() for d in m.values() for p in d.values() if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing per-seed score files: {missing}")
    reason = f"{PREFIX} 1/1: A-2b-SEEDS 3-seed analysis (G-ENC, L*, G1)"
    access = guard_split_access("test", True, reason, experiment=TAG, analysis="evaluate", model_id="seeds3 report",
                                config_hash=sha256_file(Path(__file__)), inputs_sha256="",
                                log_path=T.TEST_ACCESS_LOG)
    fz15 = json.loads(T.FREEZE_JSON.read_text())
    manifest, _ = E.load_manifest(LOCKED_MANIFEST, expected_sha256=LOCKED_MANIFEST_SHA256)
    pop, pinfo = E.select_population(manifest, "test")
    boot = S.PatientBootstrap(pop["subject_id"].to_numpy(), T.N_BOOT, T.BOOT_SEED)
    ref = E.load_label_file(REPO / fz15["references"]["primary"]["path"], pop, "test", manifest, per_seed=False)

    def fn(m, seeds):
        lab = sorted({str(paths[m][s]["chexbert"]) for s in seeds})
        rg = sorted({str(paths[m][s]["radgraph"]) for s in seeds})
        f, used = T.report_model_fn(E, R, S, pop, "test", manifest, ref, [Path(p) for p in lab], [Path(p) for p in rg],
                                    list(seeds))
        if sorted(int(u) for u in used) != sorted(seeds):
            raise SystemExit(f"{m}: seeds {used} != {seeds}")
        return f

    keys = ("chexbert_micro_f1_14", "radgraph_f1")
    out = {"experiment": TAG, "amendment": "A-2b-SEEDS", "status": "post-test sensitivity; seed 20261015 stays primary",
           "population": pinfo, "n_boot": T.N_BOOT, "boot_seed": T.BOOT_SEED, "test_access_id": access,
           "per_seed": {}, "seeds3_mean": {}, "deltas_seeds3": {}, "deltas_per_seed": {}}
    frozen = json.loads(T.RESULTS_JSON.read_text())["report"]["models"]
    for s in SEEDS3:
        fns = {m: fn(m, [s]) for m in paths}
        out["per_seed"][str(s)] = {m: {k: T._pick(v) for k, v in S.bootstrap(f, boot).items() if k in keys}
                                   for m, f in fns.items()}
        if s == SEED15:                # seed 20261015 must reproduce the frozen Exp 2b test values
            for m, fm in (("G-ENC", "G-ENC"), (T.LSTAR, T.LSTAR), (GSTAR_EXP2, "G1-s20261015")):
                got = out["per_seed"][str(s)][m]["chexbert_micro_f1_14"]["point"]
                if abs(got - frozen[fm]["chexbert_micro_f1_14"]["point"]) > 1e-9:
                    raise SystemExit(f"{m} seed {s} does not reproduce test_results.json ({fm})")
        out["deltas_per_seed"][str(s)] = {
            f"{b} - {a}": {k: T._pick(v["delta"]) for k, v in S.paired_bootstrap(fns[a], fns[b], boot).items() if k in keys}
            for a, b in ((GSTAR_EXP2, "G-ENC"), (T.LSTAR, "G-ENC"))}
    fns3 = {m: fn(m, list(SEEDS3)) for m in paths}
    out["seeds3_mean"] = {m: {k: T._pick(v) for k, v in S.bootstrap(f, boot).items() if k in keys} for m, f in fns3.items()}
    for a, b in ((GSTAR_EXP2, "G-ENC"), (T.LSTAR, "G-ENC")):
        out["deltas_seeds3"][f"{b} - {a}"] = {k: T._pick(v["delta"])
                                              for k, v in S.paired_bootstrap(fns3[a], fns3[b], boot).items() if k in keys}
    pts = [out["per_seed"][str(s)]["G-ENC"]["chexbert_micro_f1_14"]["point"] for s in SEEDS3]
    out["genc_seed_sd_micro_f1"] = statistics.stdev(pts)
    out["finished_utc"] = utc()
    RESULTS.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"out": rel(RESULTS), "genc_per_seed_micro_f1": pts,
                      "delta_seeds3": {k: v["chexbert_micro_f1_14"]["point"] for k, v in out["deltas_seeds3"].items()}}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--seed", type=int, required=True)
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--dry-run", action="store_true")
    sub.add_parser("analyze")
    args = ap.parse_args(argv)
    return {"freeze": cmd_freeze, "run": cmd_run, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
