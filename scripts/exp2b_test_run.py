#!/usr/bin/env python3
"""Experiment 2b final test run: freeze, plan, executor, analysis and G-ACCESS (TEST_PROTOCOL_DRAFT.md).

**DRAFT machinery.** Nothing here reads the test split until ``run`` is started on a frozen
``TEST_FREEZE.json`` (written by ``freeze`` from the step-2 summary, after
``TEST_PROTOCOL.md`` is committed). ``plan`` / ``run --dry-run`` print the job list and the
planned test accesses only.

Branches (protocol section 2): R* in {G1-C2lab, G-ENC, G-FUSE} from ``step2_results.json``
``forward_arm`` (None -> G1-C2lab); K* in {K-RAD, K-ENS2, K-ENS3} from its classifier decision
(``k_star`` None -> no new classifier, G1-cls stays). G* = G1-C2lab is generated on test only when
R* is an image arm; L* = G3-C2lab only when the freeze says so (default: R* is an image arm).

Test accesses (protocol section 6): one logged ``experiment2b`` row per planned access, made by the
worker (``scripts/exp2b_test_workers.py``) or by ``analyze``, each reason
``Exp2b test planned access k/N: ...``. Scoring of generated test text (CheXbert, RadGraph, GREEN)
is not an access (Exp 2 P10(3)). Exp 2 test generations and their per-study scores are re-used,
never regenerated.

No automatic retry (as Exp 2 Phase 7): the first failure stops the queue and writes
``runs/test/test_failure.json``; a second start needs ``--resume-approved <deviation id>``; a
logged access is never repeated unless ``--rerun-access <n>`` names it.

Usage (base env)::

  python scripts/exp2b_test_run.py plan --branch R=G-FUSE,K=K-ENS2          # any branch, no files read
  python scripts/exp2b_test_run.py freeze --include-lstar auto              # after STEP2 summary + TEST_PROTOCOL.md commit
  python scripts/exp2b_test_run.py run --stages preflight                   # val only (GPU ~0.4 h)
  python scripts/exp2b_test_run.py run --dry-run
  setsid nohup python scripts/exp2b_test_run.py run > experiments/experiment2b/logs/test_queue.out 2>&1 < /dev/null &
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import exp2_pipeline as P2  # noqa: E402
from exp2_pipeline import Job, rel, sha256_file, utc  # noqa: E402

EXPERIMENT = "experiment2b"
E2B = REPO / "experiments" / "experiment2b"
E2 = P2.E2
RUNS = E2B / "runs"
S2 = RUNS / "step2"
LOGS = E2B / "logs"
TEST_ROOT = RUNS / "test"
LABELS_TEST = TEST_ROOT / "c2lab_labels_seed20261015_test"
GEN_TEST = TEST_ROOT / "generations"
SCORE_TEST = TEST_ROOT / "scoring"
LAB_TEST = SCORE_TEST / "chexbert"
RG_TEST = SCORE_TEST / "radgraph"
GREEN_TEST = SCORE_TEST / "green"
CLS_TEST = TEST_ROOT / "classifier"
EVAL_TEST = TEST_ROOT / "eval"
CACHE_REC = TEST_ROOT / "caches"
SCORER_CACHE_TEST = TEST_ROOT / "scorer_cache"
PREFLIGHT_DIR = TEST_ROOT / "preflight"
PREFLIGHT_JSON = PREFLIGHT_DIR / "PREFLIGHT_2B.json"
FAILURE_JSON = TEST_ROOT / "test_failure.json"
PROTOCOL = E2B / "TEST_PROTOCOL.md"
PROTOCOL_DRAFT = E2B / "TEST_PROTOCOL_DRAFT.md"
FREEZE_JSON = E2B / "TEST_FREEZE.json"
G_ACCESS_JSON = E2B / "G_ACCESS_2B.json"
RESULTS_JSON = E2B / "test_results.json"
STEP2_RESULTS = E2B / "step2_results.json"
STEP2_DESIGN = E2B / "STEP2_DESIGN.md"
SUB2B = E2B / "subsets"
REMAINING = SUB2B / "val_official_validate_remaining.csv"
SUB2B_SUMS = SUB2B / "checksums.sha256"
TEST_ACCESS_LOG = P2.TEST_ACCESS_LOG
REASON_PREFIX = "Exp2b test planned access"
WORKERS = "scripts/exp2b_test_workers.py"
SELF = "scripts/exp2b_test_run.py"
EVAL = P2.EVAL

SEED = 20261015
SEEDS3 = (20261015, 20261016, 20261017)
R_ARMS = ("G1-C2lab", "G-ENC", "G-FUSE")
IMAGE_ARMS = ("G-ENC", "G-FUSE")
K_ARMS = ("K-RAD", "K-ENS2", "K-ENS3")
K_NONE = "G1-cls"
GSTAR, LSTAR = "G1-C2lab", "G3-C2lab"
N_TEST_STUDIES = P2.N_TEST_STUDIES             # 2,986
N_BOOT, BOOT_SEED, CI_LEVEL, ALPHA = 2000, 20261015, 0.95, 0.05
NI_MARGIN = 0.010                              # K* vs C2 (STEP2_DESIGN.md part C), reported on test at 95%
GEN_VRAM_CAP_MIB = 12288
EXP2_GEN_BATCH = 40
# preflight tolerances (val): generation exact-text agreement; cache / K-RAD / ensemble numerical equality
PF_GEN_MIN_EXACT = 0.99
PF_CACHE_MAX_ABS = 2e-2
PF_CACHE_MIN_COS = 0.999
PF_PROB_MAX_ABS = 1e-4

# Exp 2 test files re-used (never regenerated): per-study CheXbert labels / RadGraph scores (Phase 7)
E2T = P2.TEST_DIR
REUSE_REPORT = {
    "G1": {"chexbert": E2T / "merged" / "G1_test_seeds3_chexbert.csv", "radgraph": E2T / "merged" / "G1_test_seeds3_radgraph.csv",
           "seeds": list(SEEDS3), "what": "Exp 2 system (G1, C4-lab injection), 3 seeds, ckpt50"},
    "G1-s20261015": {"chexbert": E2T / "merged" / "G1_test_seeds3_chexbert.csv",
                     "radgraph": E2T / "merged" / "G1_test_seeds3_radgraph.csv", "seeds": [SEED],
                     "what": "G1 seed 20261015 (the step-1/step-2 seed), seed-matched sensitivity"},
    "G0b": {"chexbert": E2T / "merged" / "G0b_test_seeds3_chexbert.csv", "radgraph": E2T / "merged" / "G0b_test_seeds3_radgraph.csv",
            "seeds": list(SEEDS3), "what": "XRayGPT recipe retrained (Exp 2 G0b), 3 seeds"},
    "G0a": {"chexbert": E2T / "chexbert" / "G0a_test.csv", "radgraph": E2T / "radgraph" / "G0a_test.csv", "seeds": None,
            "what": "released XRayGPT (Exp 2 G0a)"},
    "EXT": {"chexbert": E2T / "chexbert" / "EXT_test.csv", "radgraph": E2T / "radgraph" / "EXT_test.csv", "seeds": None,
            "what": "LLaVA-Rad (Exp 2 EXT, P5 settings)"},
}
REUSE_GREEN = {"G1": E2T / "merged" / "G1_test_greensub_seeds3_green.csv",
               "G0b": E2T / "merged" / "G0b_test_greensub_seeds3_green.csv"}
REF_PRIMARY_TEST = E2T / "chexbert" / "ref_target_original_test.csv"
REF_SENS_TEST = E2T / "chexbert" / "ref_report_target_test.csv"
REUSE_CLS = {"C2": E2T / "merged" / "C2_test_seeds3.csv", "C1": E2T / "merged" / "C1_test_seeds3.csv",
             "G1-cls": E2T / "merged" / "G1-cls_test_seeds3.csv"}
C2_TEST_PRED = P2.TEST_PRED_DIR / f"C2_seed{SEED}_test.csv"
C2_FULL_RUN = P2.RUNS / f"c2_convnext_tiny_224_seed{SEED}"
STEP1_LABELS = RUNS / f"c2lab_labels_seed{SEED}"
STEP1_RUN = RUNS / f"G1-C2lab_seed{SEED}"
STEP1_SEL = RUNS / "scoring" / "selection.json"
SEL_DIR = S2 / "scoring" / "selection"
SMOKE_DIR = S2 / "smoke"
CLS_DIR = RUNS / "classifier"
C2COMP_RUN = S2 / f"c2comp_seed{SEED}"
E2_SPEC_REPORT = E2T / "spec_report_test.json"
E2_SPEC_CLS = E2T / "spec_cls_test.json"
SCORER_CACHES = {"chexbert": E2T / "chexbert" / "chexbert_cache_test.npz",
                 "radgraph": P2.SCORER_CACHE / "radgraph_radgraph_annotations_test.json.gz",
                 "green": P2.SCORER_CACHE / "green_4bit_completions_test.json.gz"}

# Scorer / statistics code must equal the Exp 2 Phase 7 code, so re-used and new per-study scores are comparable
EXP2_TEST_COMMIT = "84b0c5075c670e234413b7c94357646d9924639f"      # G_ACCESS.json commit (Exp 2 test done)
SCORER_FILES = ("scripts/evaluate_predictions.py", "xraybench/report_metrics.py", "xraybench/radgraph_scorer.py",
                "xraybench/green_scorer.py", "xraybench/evaluate.py", "xraybench/stats.py", "xraybench/metrics.py")


def scorer_code_changes(commit: str = EXP2_TEST_COMMIT) -> List[str]:
    import hashlib

    changed = []
    for f in SCORER_FILES:
        old = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{f}"], capture_output=True)
        if old.returncode != 0 or hashlib.sha256(old.stdout).hexdigest() != sha256_file(REPO / f):
            changed.append(f)
    return changed


# GPU-h planning estimates from measured Exp 2 / step-2 timings (no test information):
# G1 test generation 0.74 s/study, G3 0.86 s/study (Exp 2 Phase 7); Exp 2 test feature cache 104 s;
# CheXbert ~15 s and RadGraph ~25 s per 2,986-study set; GREEN 4-bit ~3.3 h per 1,011-study subset set.
GPU_H = {"cache": 0.05, "gen_G1-C2lab": 0.65, "gen_G3-C2lab": 0.75, "gen_G-ENC": 1.0, "gen_G-FUSE": 0.85,
         "chexbert": 0.01, "radgraph": 0.02, "green": 3.4, "krad": 0.0, "pf_gen": 0.45, "pf_cache": 0.02,
         "load_overhead": 0.05}


# ====================================================================== branch + plan
def resolve_branch(step2: Mapping, *, include_lstar: Optional[bool] = None, green: bool = False) -> Dict[str, object]:
    """Protocol section 2: the branch from the step-2 summary (no choice is made here)."""
    fwd = step2.get("forward_arm")
    if fwd not in (None, *IMAGE_ARMS):
        raise SystemExit(f"step2_results forward_arm {fwd!r} is not None / G-ENC / G-FUSE")
    if step2.get("test_access") != "none":
        raise SystemExit("step2_results.json does not state test_access == 'none'")
    cls = (step2.get("classifier") or {}).get("decision")
    if not isinstance(cls, Mapping):
        raise SystemExit("step2_results.json has no classifier decision (rerun the step-2 summary)")
    if cls.get("missing_arms") or cls.get("final") is False:
        raise SystemExit("the classifier decision is not final (an arm is missing): user decision before the freeze")
    k = cls.get("k_star")
    if k not in (None, *K_ARMS):
        raise SystemExit(f"classifier k_star {k!r} is not one of {K_ARMS} / None")
    r = fwd or GSTAR
    lstar = (r in IMAGE_ARMS) if include_lstar is None else bool(include_lstar)
    return {"R*": r, "K*": k or K_NONE, "include_Gstar": r != GSTAR, "include_Lstar": lstar, "green": bool(green),
            "forward_arm": fwd, "k_star": k, "k_status_vs_C2_val": cls.get("status_vs_C2")}


def branch_from_spec(spec: str) -> Dict[str, object]:
    """``R=G-FUSE,K=K-ENS2[,lstar=0|1][,green=0|1]`` (planning / tests only)."""
    kv = dict(p.split("=", 1) for p in spec.split(",") if p)
    r, k = kv.get("R", GSTAR), kv.get("K", K_NONE)
    if r not in R_ARMS or k not in (*K_ARMS, K_NONE):
        raise SystemExit(f"bad branch {spec!r}: R in {R_ARMS}, K in {K_ARMS + (K_NONE,)}")
    lstar = (r in IMAGE_ARMS) if "lstar" not in kv else kv["lstar"] in ("1", "true", "yes")
    return {"R*": r, "K*": k, "include_Gstar": r != GSTAR, "include_Lstar": lstar,
            "green": kv.get("green", "0") in ("1", "true", "yes"), "forward_arm": r if r in IMAGE_ARMS else None,
            "k_star": None if k == K_NONE else k, "k_status_vs_C2_val": None}


def needs_raddino(b: Mapping) -> bool:
    return b["R*"] == "G-ENC" or b["K*"] in ("K-RAD", "K-ENS3")


def needs_c2comp(b: Mapping) -> bool:
    return b["R*"] == "G-FUSE"


def report_models_new(b: Mapping) -> List[str]:
    """New test generation sets, in run order."""
    out = [b["R*"]]
    if b["include_Gstar"]:
        out.append(GSTAR)
    if b["include_Lstar"]:
        out.append(LSTAR)
    return out


def access_plan(b: Mapping) -> List[Dict[str, str]]:
    """Protocol section 6: the planned test accesses of a branch, in executor order."""
    plan: List[Dict[str, str]] = []

    def add(kind, model, seed, what):
        plan.append({"n": str(len(plan) + 1), "kind": kind, "model": model, "seed": str(seed), "what": what})

    add("labels", "C2-lab", SEED, "C2-lab test labels: Exp 2 C2 seed-20261015 test probabilities binarised with its "
        "frozen P1 val parameters (no image read)")
    if needs_raddino(b):
        add("cache", "RAD-DINO", "-", f"RAD-DINO test token cache ({N_TEST_STUDIES} studies, separate test root)")
    if needs_c2comp(b):
        add("cache", "C2-comp", "-", f"C2-comp test token cache ({N_TEST_STUDIES} studies, separate test root)")
    for m in report_models_new(b):
        add("generation", m, SEED, "full test split, frozen checkpoint, P3/P7/P8 decoding, C2-lab test labels")
    if b["K*"] in ("K-RAD", "K-ENS3"):
        for s in SEEDS3:
            add("cls_inference", "K-RAD", s, "K-RAD test probabilities from the frozen head.pt")
    if b["K*"] in ("K-ENS2", "K-ENS3"):
        add("cls_inference", b["K*"], "all", "fixed equal-weight seed-matched logit mean of the member test predictions")
    add("evaluation", "report families", "all", "one guarded analysis: every report contrast, Holm families, "
        "sensitivity analyses")
    if b["K*"] != K_NONE:
        add("evaluation", "classification family", "all", "one guarded analysis: K* vs G1-cls / C2 / C1 macro-AUROC-9")
    return plan


def comparisons(b: Mapping) -> Dict[str, object]:
    """Protocol section 4: contrasts (B - A) and Holm families, fixed by the branch."""
    r = b["R*"]
    g1 = "G1-s20261015"            # U1 (user 2026-11-11): seed-matched G1 is the primary comparator
    fam = {"F1-primary-chexbert": {"metric": "chexbert_micro_f1_14", "pairs": [[g1, r], ["EXT", r]],
                                   "what": "R* vs the Exp 2 system (G1 seed 20261015, seed-matched) and vs LLaVA-Rad; "
                                           "CheXbert micro-F1-14, U-Zero, reference target_original"},
           "F2-secondary-radgraph": {"metric": "radgraph_f1", "pairs": [[g1, r], ["EXT", r]],
                                     "what": "same contrasts, RadGraph F1 (partial) vs report_target"}}
    if r in IMAGE_ARMS:
        pairs = [[GSTAR, r]] + ([[LSTAR, r]] if b["include_Lstar"] else [])
        fam["F3-image-path"] = {"metric": "chexbert_micro_f1_14", "pairs": pairs,
                                "what": "the step-2 claims on test: R* vs G* (beats the current system) and "
                                        "R* vs L* (the image matters)"}
    desc = [["G1", r], ["G0b", r], ["G0a", r]]        # G1 3-seed mean: descriptive only (U1)
    if b["include_Gstar"]:
        desc.append([g1, GSTAR])
    if b["include_Lstar"]:
        desc.append([LSTAR, GSTAR])
    out = {"families": fam, "descriptive_pairs": desc, "n_boot": N_BOOT, "boot_seed": BOOT_SEED, "ci_level": CI_LEVEL,
           "alpha": ALPHA, "multiplicity": "Holm within each family; descriptive pairs unadjusted"}
    if b["K*"] != K_NONE:
        out["classification"] = {"metric": "macro_auroc_9", "pairs": [[K_NONE, b["K*"]], ["C2", b["K*"]], ["C1", b["K*"]]],
                                 "family": "F4-classification", "ni_margin_vs_C2": NI_MARGIN,
                                 "status_rule": "EXCEEDS if CI95_low(K* - C2) > 0; MATCHES if > -0.010; else BELOW",
                                 "caveat": "an ensemble containing C2 / C1 is not an independent comparison with them"
                                 if b["K*"] in ("K-ENS2", "K-ENS3") else None}
    return out


def gpu_estimate(b: Mapping) -> Dict[str, float]:
    est = {"caches": GPU_H["cache"] * (needs_raddino(b) + needs_c2comp(b)),
           "generation": sum(GPU_H[f"gen_{m}"] + GPU_H["load_overhead"] for m in report_models_new(b)),
           "scoring": len(report_models_new(b)) * (GPU_H["chexbert"] + GPU_H["radgraph"]),
           "green": GPU_H["green"] if b["green"] else 0.0,
           "preflight_val": (GPU_H["pf_gen"] if b["R*"] in IMAGE_ARMS else 0.0)
           + GPU_H["pf_cache"] * (needs_raddino(b) + needs_c2comp(b))}
    est["total"] = round(sum(est.values()), 2)
    return {k: round(v, 2) for k, v in est.items()}


# ====================================================================== freeze
def _sha_entry(path: Path, what: str) -> Dict[str, str]:
    return {"path": rel(path), "sha256": sha256_file(path), "what": what}


def _ckpt(run_dir: Path, tag: str) -> Dict[str, str]:
    rec = json.loads((run_dir / "run_record.json").read_text())
    ck = {c["tag"]: c for c in rec.get("checkpoints", [])}[tag]
    path = REPO / ck["path"] if not Path(ck["path"]).is_absolute() else Path(ck["path"])
    sha = sha256_file(path)
    if sha != ck["sha256"]:
        raise SystemExit(f"{path}: sha256 differs from its run record")
    return {"run_dir": rel(run_dir), "checkpoint": tag, "path": rel(path), "sha256": sha}


def _selection(model: str) -> Dict[str, str]:
    if model == GSTAR:
        sel = json.loads(STEP1_SEL.read_text())
        return _ckpt(STEP1_RUN, sel["chosen"])
    sel = json.loads((SEL_DIR / f"selection_{model}.json").read_text())
    e = _ckpt(REPO / sel["run_dir"], sel["chosen"])
    if sel.get("checkpoint_sha256") and sel["checkpoint_sha256"] != e["sha256"]:
        raise SystemExit(f"selection_{model}.json checkpoint sha256 differs from the file")
    return e


def build_freeze(b: Mapping, *, protocol: Path = PROTOCOL, step2_results: Path = STEP2_RESULTS,
                 accept_scorer_change: bool = False) -> Dict[str, object]:
    """G-FREEZE-2B: every input of the test run with its sha256 (re-checked before ``run``)."""
    files: List[Dict[str, str]] = [_sha_entry(protocol, "frozen test protocol"),
                                   _sha_entry(STEP2_DESIGN, "step-2 pre-registration"),
                                   _sha_entry(step2_results, "step-2 summary (branch source)")]
    systems: Dict[str, object] = {}
    for m in report_models_new(b):
        e = _selection(m)
        e["engine"] = "exp2b" if m in IMAGE_ARMS else "exp2"
        if m in IMAGE_ARMS:
            st = json.loads((SMOKE_DIR / f"{m}_settings.json").read_text())
            e["gen_batch"] = int(st["gen_batch"])
        else:
            e["gen_batch"] = EXP2_GEN_BATCH
        systems[m] = e
        files.append({"path": e["path"], "sha256": e["sha256"], "what": f"{m} checkpoint"})
    labels = {"c2_run": rel(C2_FULL_RUN), "predictions": _sha_entry(C2_TEST_PRED, "Exp 2 C2 seed-20261015 test probabilities"),
              "params": _sha_entry(C2_FULL_RUN / "params_val.json", "C2 frozen P1 parameters (temperature + F1-max)"),
              "step1_labels_dir": rel(STEP1_LABELS),
              "step1_manifest": _sha_entry(STEP1_LABELS / "label_manifest.json", "step-1 C2-lab label manifest")}
    files += [labels["predictions"], labels["params"], labels["step1_manifest"]]
    c2comp = None
    if needs_c2comp(b):
        rec = json.loads((C2COMP_RUN / "run_record.json").read_text())
        c2comp = {"run_dir": rel(C2COMP_RUN), "sha256": rec["checkpoint"]["sha256"]}
        ck = REPO / rec["checkpoint"]["path"] if not Path(rec["checkpoint"]["path"]).is_absolute() else Path(rec["checkpoint"]["path"])
        files.append(_sha_entry(ck, "C2-comp checkpoint"))
        if files[-1]["sha256"] != c2comp["sha256"]:
            raise SystemExit("C2-comp checkpoint differs from its run record")
    krad = None
    if b["K*"] in ("K-RAD", "K-ENS3"):
        krad = {}
        for s in SEEDS3:
            d = CLS_DIR / f"K-RAD_seed{s}"
            rec = json.loads((d / "run_record.json").read_text())
            e = _sha_entry(d / "head.pt", f"K-RAD seed {s} head")
            if e["sha256"] != rec["head"]["sha256"]:
                raise SystemExit(f"K-RAD seed {s}: head.pt differs from its run record")
            krad[str(s)] = {"run_dir": rel(d), "sha256": e["sha256"]}
            files.append(e)
    reuse = {}
    spec_text = E2_SPEC_REPORT.read_text() if E2_SPEC_REPORT.exists() else ""
    for name, r in REUSE_REPORT.items():
        reuse[name] = {"chexbert": _sha_entry(r["chexbert"], f"{name} CheXbert labels (Exp 2 Phase 7)"),
                       "radgraph": _sha_entry(r["radgraph"], f"{name} RadGraph scores (Exp 2 Phase 7)"),
                       "seeds": r["seeds"], "what": r["what"]}
        files += [reuse[name]["chexbert"], reuse[name]["radgraph"]]
    refs = {"primary": _sha_entry(REF_PRIMARY_TEST, "CheXbert labels of test target_original (primary reference)"),
            "sensitivity": _sha_entry(REF_SENS_TEST, "CheXbert labels of test report_target (sensitivity)")}
    files += list(refs.values())
    cls_reuse = {}
    if b["K*"] != K_NONE:
        cls_reuse = {m: _sha_entry(p, f"{m} test probabilities, 3 seeds (Exp 2 Phase 7)") for m, p in REUSE_CLS.items()}
        files += list(cls_reuse.values())
    green = None
    if b["green"]:
        green = {m: _sha_entry(p, f"{m} GREEN on the B2 test subset (Exp 2)") for m, p in REUSE_GREEN.items()}
        green["subset"] = _sha_entry(P2.GREEN_SUBSET_CSV, "B2 GREEN test subset (study list)")
        files += list(green.values())
    in_exp2_spec = {f["path"]: (f["sha256"] in spec_text) for f in files if f["path"].startswith(rel(E2T))}
    changed = scorer_code_changes()
    if changed and not accept_scorer_change:
        raise SystemExit(f"scorer / statistics code changed since the Exp 2 test run: {changed}; re-used and new "
                         "scores would not be comparable (user decision; --accept-scorer-change only with a deviation)")
    plan = access_plan(b)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"gate": "G-FREEZE-2B", "experiment": EXPERIMENT, "created_utc": utc(), "commit": head,
            "branch": dict(b), "systems": systems, "labels": labels, "c2comp": c2comp, "krad_heads": krad,
            "reuse_report": reuse, "references": refs, "reuse_classification": cls_reuse, "green": green,
            "exp2_spec_contains_reused_sha256": in_exp2_spec, "scorer_code_changed_since_exp2_test": changed,
            "comparisons": comparisons(b),
            "planned_test_accesses": plan, "planned_test_access_count": len(plan), "gpu_estimate_h": gpu_estimate(b),
            "files": files, "code_fingerprint": P2.code_fingerprint()}


def placeholder_freeze(b: Mapping) -> Dict[str, object]:
    """Planning-only freeze for a branch (paths from the design, '<freeze>' for every hash)."""
    systems = {}
    for m in report_models_new(b):
        rd = STEP1_RUN if m == GSTAR else S2 / f"{m}_seed{SEED}"
        systems[m] = {"run_dir": rel(rd), "checkpoint": "ckpt100" if m == GSTAR else "<A13>", "sha256": "<freeze>",
                      "engine": "exp2b" if m in IMAGE_ARMS else "exp2",
                      "gen_batch": "<smoke>" if m in IMAGE_ARMS else EXP2_GEN_BATCH}
    return {"gate": "PLAN-ONLY", "branch": dict(b), "systems": systems,
            "labels": {"c2_run": rel(C2_FULL_RUN), "predictions": {"path": rel(C2_TEST_PRED), "sha256": "<freeze>"},
                       "step1_labels_dir": rel(STEP1_LABELS)},
            "c2comp": {"run_dir": rel(C2COMP_RUN), "sha256": "<freeze>"} if needs_c2comp(b) else None,
            "krad_heads": {str(s): {"run_dir": rel(CLS_DIR / f"K-RAD_seed{s}"), "sha256": "<freeze>"} for s in SEEDS3}
            if b["K*"] in ("K-RAD", "K-ENS3") else None,
            "comparisons": comparisons(b), "planned_test_accesses": access_plan(b),
            "planned_test_access_count": len(access_plan(b)), "gpu_estimate_h": gpu_estimate(b), "files": []}


# ====================================================================== jobs
def gen_name(model: str, fz: Mapping, split: str = "test") -> str:
    return f"{model}_seed{SEED}_{split}_{fz['systems'][model]['checkpoint']}"


def _access_argv(acc: Mapping[str, str], total: int, log: Optional[Path]) -> List[str]:
    reason = f"{REASON_PREFIX} {acc['n']}/{total}: {acc['kind']} {acc['model']}" + (
        "" if acc["seed"] in ("-", "all") else f" seed {acc['seed']}")
    return ["--split", "test", "--test-run", "--reason", reason] + (["--test-access-log", str(log)] if log else [])


class _Acc:
    def __init__(self, plan: Sequence[Mapping[str, str]]):
        self.plan, self.i = list(plan), 0

    def next(self, kind: str, model: str, seed) -> Dict[str, str]:
        if self.i >= len(self.plan):
            raise SystemExit("executor makes more accesses than planned")
        a = self.plan[self.i]
        self.i += 1
        got = {"kind": kind, "model": model, "seed": str(seed)}
        if any(str(a[k]) != got[k] for k in got):
            raise SystemExit(f"executor access {self.i} {got} != planned {dict(a)}")
        return dict(a)


def _gen_argv(m: str, fz: Mapping, split: str, name: str, out_dir: Path, labels_dir: Path,
              study_list: Optional[Path] = None) -> List[str]:
    e = fz["systems"][m]
    pop = ["--full-split"] if study_list is None else ["--study-list", rel(study_list), "--checksums", rel(SUB2B_SUMS)]
    if e["engine"] == "exp2":
        argv = ["--source", "trained", "--run-dir", e["run_dir"], "--checkpoint", e["checkpoint"]]
    else:
        argv = ["--run-dir", e["run_dir"], "--checkpoint", e["checkpoint"], "--batch-size", str(e["gen_batch"])]
        if m == "G-FUSE" and fz.get("c2comp"):
            argv += ["--c2comp-run", fz["c2comp"]["run_dir"]]
    if e["engine"] == "exp2":
        argv += ["--batch-size", str(e["gen_batch"])]
    return argv + ["--labels-dir", rel(labels_dir), "--split", split, *pop, "--vram-cap-mib", str(GEN_VRAM_CAP_MIB),
                   "--out-dir", rel(out_dir), "--name", name]


def build_jobs(fz: Mapping, *, log: Optional[Path] = None) -> List[Tuple[str, List[Job]]]:
    """Stages of the test run (protocol section 8). Access jobs carry ``job.access``."""
    b = fz["branch"]
    plan = fz["planned_test_accesses"]
    N = len(plan)
    acc = _Acc(plan)
    stages: List[Tuple[str, List[Job]]] = []
    # 0: private copies of the Exp 2 test scorer caches (Exp 2 files stay untouched); not an access
    stages.append(("setup", [Job("copy_scorer_caches", "cpu", "self", [SELF, "copy-caches"],
                                 [SCORER_CACHE_TEST / "copied.json"], "private copies of the Exp 2 test scorer caches",
                                 require_finished=True)]))
    # 1: labels
    a = acc.next("labels", "C2-lab", SEED)
    lab = fz["labels"]
    jobs = [Job("test_c2lab_labels", "cpu", "base",
                [WORKERS, "c2lab-labels", "--c2-run", lab["c2_run"], "--predictions", lab["predictions"]["path"],
                 "--expect-predictions-sha256", lab["predictions"]["sha256"], "--step1-labels-dir", lab["step1_labels_dir"],
                 "--seed", str(SEED), "--out-dir", rel(LABELS_TEST), *_access_argv(a, N, log)],
                [LABELS_TEST / "label_manifest.json"], "C2-lab test labels (no image read)", require_finished=True,
                access=a)]
    stages.append(("labels", jobs))
    # 2: caches
    jobs = []
    for src, need in (("raddino", needs_raddino(b)), ("c2comp", needs_c2comp(b))):
        if not need:
            continue
        a = acc.next("cache", "RAD-DINO" if src == "raddino" else "C2-comp", "-")
        argv = [WORKERS, "cache", "--encoder", src, "--record", rel(CACHE_REC / f"{src}_test.json")]
        if src == "c2comp":
            argv += ["--c2comp-run", fz["c2comp"]["run_dir"], "--expect-checkpoint-sha256", fz["c2comp"]["sha256"]]
        jobs.append(Job(f"test_cache_{src}", "gpu", "xrb-llm", argv + _access_argv(a, N, log),
                        [CACHE_REC / f"{src}_test.json"], f"{src} test token cache (separate test root)",
                        require_finished=True, access=a))
    stages.append(("caches", jobs))
    # 3: generations
    jobs = []
    for m in report_models_new(b):
        a = acc.next("generation", m, SEED)
        e = fz["systems"][m]
        name = gen_name(m, fz)
        argv = [WORKERS, "generate", "--engine", e["engine"], "--model-id", m, "--seed", str(SEED),
                "--expect-checkpoint-sha256", e["sha256"], *_access_argv(a, N, log), "--",
                *_gen_argv(m, fz, "test", name, GEN_TEST, LABELS_TEST)]
        jobs.append(Job(f"test_gen_{m}", "gpu", "xrb-llm", argv, [GEN_TEST / f"{name}.json", GEN_TEST / f"{name}.csv"],
                        f"{m} {e['checkpoint']}: full test split ({N_TEST_STUDIES} studies)", require_finished=True,
                        access=a))
    stages.append(("generate", jobs))
    # 4: scoring (not accesses)
    jobs = []
    lab_cache, rg_cache = SCORER_CACHE_TEST / SCORER_CACHES["chexbert"].name, SCORER_CACHE_TEST / SCORER_CACHES["radgraph"].name
    for m in report_models_new(b):
        name = gen_name(m, fz)
        jobs.append(Job(f"chexbert_{name}", "gpu", "xraygpt",
                        [EVAL, "chexbert-label", "--predictions", rel(GEN_TEST / f"{name}.csv"), "--out",
                         rel(LAB_TEST / f"{name}.csv"), "--cache", rel(lab_cache), "--device", "cuda"],
                        [LAB_TEST / f"{name}.csv"], f"CheXbert labels of {name}"))
        jobs.append(Job(f"radgraph_{name}", "gpu", "xrb-radgraph",
                        [EVAL, "radgraph-score", "--predictions", rel(GEN_TEST / f"{name}.csv"), "--split", "test",
                         "--reference-column", "report_target", "--cache", rel(rg_cache), "--out",
                         rel(RG_TEST / f"{name}.csv"), "--device", "cuda"], [RG_TEST / f"{name}.csv"],
                        f"RadGraph F1 (partial primary) of {name} vs report_target"))
    if b["green"]:
        name = gen_name(b["R*"], fz)
        inp = GREEN_TEST / "input" / f"{name}_greensub.csv"
        jobs.append(Job(f"greeninput_{name}", "cpu", "base",
                        [P2.SELF, "filter-rows", "--study-list", rel(P2.GREEN_SUBSET_CSV), "--checksums",
                         rel(P2.GREEN_SUBSET_SHA), "--out", rel(inp), rel(GEN_TEST / f"{name}.csv")], [inp],
                        f"{name}: rows of the B2 GREEN test subset"))
        jobs.append(Job(f"green_{name}", "gpu", "xrb-llm",
                        [EVAL, "green-score", "--predictions", rel(inp), "--split", "test", "--reference-column",
                         "report_target", "--precision", "4bit", "--cache",
                         rel(SCORER_CACHE_TEST / SCORER_CACHES["green"].name), "--out",
                         rel(GREEN_TEST / f"{name}_greensub.csv")], [GREEN_TEST / f"{name}_greensub.csv"],
                        f"GREEN (4-bit) of {name} on the B2 subset (optional)"))
    stages.append(("score", jobs))
    # 5: classifier
    jobs = []
    if b["K*"] in ("K-RAD", "K-ENS3"):
        for s in SEEDS3:
            a = acc.next("cls_inference", "K-RAD", s)
            h = fz["krad_heads"][str(s)]
            out = CLS_TEST / f"K-RAD_seed{s}_test.csv"
            jobs.append(Job(f"test_krad_seed{s}", "cpu", "xrb-llm",
                            [WORKERS, "krad-predict", "--run-dir", h["run_dir"], "--expect-head-sha256", h["sha256"],
                             "--out", rel(out), "--device", "cpu", *_access_argv(a, N, log)],
                            [Path(str(out) + ".json"), out], f"K-RAD seed {s} test probabilities (CPU)",
                            require_finished=True, access=a))
    if b["K*"] in ("K-ENS2", "K-ENS3"):
        a = acc.next("cls_inference", b["K*"], "all")
        members = [f"C2={rel(REUSE_CLS['C2'])}", f"C1={rel(REUSE_CLS['C1'])}"]
        if b["K*"] == "K-ENS3":
            members.append("K-RAD=" + ",".join(rel(CLS_TEST / f"K-RAD_seed{s}_test.csv") for s in SEEDS3))
        out = CLS_TEST / f"{b['K*']}_test_seeds3.csv"
        argv = [WORKERS, "ensemble", "--name", b["K*"], "--out", rel(out)]
        for mm in members:
            argv += ["--member", mm]
        jobs.append(Job(f"test_{b['K*']}", "cpu", "base", argv + _access_argv(a, N, log), [Path(str(out) + ".json"), out],
                        f"{b['K*']} test probabilities (logit mean, nothing fitted)", access=a))
    stages.append(("classifier", jobs))
    # 6: analyses
    jobs = []
    a = acc.next("evaluation", "report families", "all")
    out = EVAL_TEST / "report_families_test.json"
    jobs.append(Job("test_analysis_report", "cpu", "base",
                    [SELF, "analyze", "--kind", "report", "--freeze", rel(FREEZE_JSON), "--out", rel(out),
                     *_access_argv(a, N, log)], [out], "report families (one guarded analysis)", require_finished=True,
                    access=a))
    if b["K*"] != K_NONE:
        a = acc.next("evaluation", "classification family", "all")
        out = EVAL_TEST / "classification_family_test.json"
        jobs.append(Job("test_analysis_cls", "cpu", "base",
                        [SELF, "analyze", "--kind", "cls", "--freeze", rel(FREEZE_JSON), "--out", rel(out),
                         *_access_argv(a, N, log)], [out], "classification family (one guarded analysis)",
                        require_finished=True, access=a))
    stages.append(("analysis", jobs))
    if acc.i != len(plan):
        raise SystemExit(f"executor makes {acc.i} accesses, the plan {len(plan)}")
    stages.append(("gaccess", [Job("g_access_2b", "cpu", "self", [SELF, "g-access"], [G_ACCESS_JSON],
                                   "G-ACCESS-2B: the log equals the planned accesses")]))
    stages.append(("summary", [Job("test_summary", "cpu", "self", [SELF, "summarize"], [RESULTS_JSON],
                                   "test_results.json (aggregates only)", require_finished=True)]))
    return stages


def build_preflight_jobs(fz: Mapping) -> List[Tuple[str, List[Job]]]:
    """Val preflight (protocol section 8.2): each worker path on val, compared with the step-2 outputs."""
    b = fz["branch"]
    jobs = [Job("pf_labels", "cpu", "base",
                [WORKERS, "c2lab-labels", "--split", "val", "--c2-run", fz["labels"]["c2_run"], "--predictions",
                 rel(REPO / fz["labels"]["c2_run"] / "val_predictions.csv"), "--step1-labels-dir",
                 fz["labels"]["step1_labels_dir"], "--seed", str(SEED), "--out-dir", rel(PREFLIGHT_DIR / "c2lab_val")],
                [PREFLIGHT_DIR / "c2lab_val" / "label_manifest.json"], "C2-lab labels on val (== step-1 val labels)",
                require_finished=True)]
    for src, need in (("raddino", needs_raddino(b)), ("c2comp", needs_c2comp(b))):
        if need:
            argv = [WORKERS, "cache", "--split", "val", "--encoder", src, "--limit", "256", "--cache-root",
                    rel(PREFLIGHT_DIR / "cache"), "--record", rel(PREFLIGHT_DIR / f"cache_{src}_val.json")]
            if src == "c2comp":
                argv += ["--c2comp-run", fz["c2comp"]["run_dir"]]
            jobs.append(Job(f"pf_cache_{src}", "gpu", "xrb-llm", argv, [PREFLIGHT_DIR / f"cache_{src}_val.json"],
                            f"{src} cache of the first 256 val studies (== step-2 val cache)", require_finished=True))
    if b["R*"] in IMAGE_ARMS:
        m = b["R*"]
        name = f"{m}_seed{SEED}_pf_offrem_{fz['systems'][m]['checkpoint']}"
        jobs.append(Job(f"pf_gen_{m}", "gpu", "xrb-llm",
                        [WORKERS, "generate", "--split", "val", "--engine", "exp2b", "--model-id", m, "--seed", str(SEED),
                         "--", *_gen_argv(m, fz, "val", name, PREFLIGHT_DIR / "gen", REPO / fz["labels"]["step1_labels_dir"],
                                          study_list=REMAINING)],
                        [PREFLIGHT_DIR / "gen" / f"{name}.json"], f"{m}: remaining 1,230 official-validate studies via the "
                        "worker (== step-2 generation)", require_finished=True))
    if b["K*"] in ("K-RAD", "K-ENS3"):
        for s in SEEDS3:
            h = fz["krad_heads"][str(s)]
            out = PREFLIGHT_DIR / "cls" / f"K-RAD_seed{s}_val.csv"
            jobs.append(Job(f"pf_krad_seed{s}", "cpu", "xrb-llm",
                            [WORKERS, "krad-predict", "--split", "val", "--run-dir", h["run_dir"], "--out", rel(out),
                             "--device", "cpu"], [Path(str(out) + ".json")], f"K-RAD seed {s} on val (== val_probs.csv)",
                            require_finished=True))
    if b["K*"] in ("K-ENS2", "K-ENS3"):
        e2p = E2 / "predictions"
        members = [f"C2={rel(e2p / 'C2_val_seeds3.csv')}", f"C1={rel(e2p / 'C1_val_seeds3.csv')}"]
        if b["K*"] == "K-ENS3":
            members.append("K-RAD=" + ",".join(rel(PREFLIGHT_DIR / "cls" / f"K-RAD_seed{s}_val.csv") for s in SEEDS3))
        out = PREFLIGHT_DIR / "cls" / f"{b['K*']}_val_seeds3.csv"
        argv = [WORKERS, "ensemble", "--split", "val", "--name", b["K*"], "--out", rel(out)]
        for mm in members:
            argv += ["--member", mm]
        jobs.append(Job(f"pf_{b['K*']}", "cpu", "base", argv, [out], f"{b['K*']} on val (== step-2 ensemble)"))
    jobs.append(Job("pf_compare", "cpu", "self", [SELF, "preflight-compare"], [PREFLIGHT_JSON],
                    "PREFLIGHT_2B.json: every worker output equals the step-2 val output within tolerance",
                    require_finished=True))
    return [("preflight", jobs)]


def executor_access_list(stages) -> List[Dict[str, str]]:
    return [dict(j.access) for _, jobs in stages for j in jobs if j.access]


# ====================================================================== runner
class Stop(RuntimeError):
    pass


def logged_access_numbers(log_path: Path, total: int) -> Dict[int, int]:
    out: Dict[int, int] = {}
    if not Path(log_path).exists() or not Path(log_path).stat().st_size:
        return out
    pat = re.compile(re.escape(REASON_PREFIX) + r" (\d+)/" + str(total) + r"\b")
    with open(log_path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("experiment") != EXPERIMENT:
                continue
            m = pat.search(r.get("reason") or "")
            if m:
                out[int(m.group(1))] = out.get(int(m.group(1)), 0) + 1
    return out


def experiment_rows(log_path: Path) -> List[Dict[str, str]]:
    if not Path(log_path).exists() or not Path(log_path).stat().st_size:
        return []
    with open(log_path, newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("experiment") == EXPERIMENT]


class TestRunner:
    """Sequential executor with the Exp 2 Phase 7 rules (GPU idle check, nvidia-smi log, VRAM stop,
    skip-if-done, no automatic retry)."""

    def __init__(self, stages, *, dry_run: bool, total: int, logs: Path = LOGS, name: str = "test",
                 log_path: Path = TEST_ACCESS_LOG, failure_path: Optional[Path] = FAILURE_JSON, no_retry: bool = True,
                 resume_approved: Optional[str] = None, rerun_access: Sequence[int] = (),
                 gpu_mem: Callable[[], Optional[int]] = P2.gpu_mem_used, idle_max_mib: int = 2560,
                 idle_wait_s: int = 7200, vram_limit: int = P2.VRAM_LIMIT_MIB, monitor_interval: float = 10.0,
                 smi_line: Optional[Callable[[], Optional[str]]] = None):
        self.stages, self.dry, self.total = stages, dry_run, total
        self.logs, self.name = Path(logs), name
        self.status_path = self.logs / f"{name}_queue.status"
        self.log_path, self.failure_path = Path(log_path), failure_path
        self.no_retry, self.resume_approved = no_retry, resume_approved
        self.rerun_access = {int(n) for n in rerun_access}
        self.gpu_mem, self.idle_max_mib, self.idle_wait_s = gpu_mem, idle_max_mib, idle_wait_s
        self.vram_limit, self.monitor_interval, self.smi_line = vram_limit, monitor_interval, smi_line
        self.child: Optional[subprocess.Popen] = None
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
        if not self.dry and self.failure_path:
            job = self.current
            rec = {"queue": self.name, "stopped_utc": utc(), "reason": reason, "job": job.id if job else None,
                   "access": job.access if job else None,
                   "access_logged_for_this_job": bool(job and job.access and logged_access_numbers(
                       self.log_path, self.total).get(int(job.access["n"]))),
                   "rule": "no automatic retry: a rerun needs a documented bug, a DEVIATIONS.md entry and user approval "
                           "(then: run --resume-approved <deviation id> [--rerun-access <n>])"}
            Path(self.failure_path).parent.mkdir(parents=True, exist_ok=True)
            Path(self.failure_path).write_text(json.dumps(rec, indent=1))
        raise Stop(reason)

    def wait_gpu_idle(self):
        waited = 0
        while True:
            m = self.gpu_mem()
            if m is None:
                self.stop("nvidia_smi_unavailable")
            if m < self.idle_max_mib:
                return
            if waited >= self.idle_wait_s:
                self.stop(f"gpu_busy_{m}MiB")
            if waited == 0:
                self.status(f"WAIT_GPU used_mib={m}")
            time.sleep(30)
            waited += 30

    def run_job(self, job: Job) -> None:
        log = self.logs / f"{self.name}_{job.id}.log"
        if job.resource == "gpu":
            self.wait_gpu_idle()
        peak, done = {"smi": 0}, threading.Event()

        def monitor():
            fh = open(self.logs / f"gpu_monitor_{self.name}_{job.id}.log", "a") if self.smi_line else None
            while not done.wait(self.monitor_interval):
                m = self.gpu_mem()
                if m is not None:
                    peak["smi"] = max(peak["smi"], m)
                if fh:
                    line = self.smi_line()
                    if line:
                        fh.write(line + "\n")
                        fh.flush()
            if fh:
                fh.close()

        th = threading.Thread(target=monitor, daemon=True) if job.resource == "gpu" else None
        self.status(f"START {job.id} log={rel(log)}" + (f" access={job.access['n']}/{self.total}" if job.access else ""))
        t0 = time.time()
        with open(log, "w") as fh:
            fh.write(f"# {job.shell()}\n")
            fh.flush()
            if th:
                th.start()
            self.child = subprocess.Popen(job.command(), cwd=str(REPO), env={**os.environ, **job.env_vars()}, stdout=fh,
                                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            rc = self.child.wait()
            self.child = None
        done.set()
        if th:
            th.join(5)
        wall = int(time.time() - t0)
        self.status(f"EXIT {job.id} code={rc} wall_s={wall}")
        if rc != 0:
            self.stop(f"{job.id}_exit_{rc}")
        self.status(f"FINISH {job.id} peak_smi_mib={peak['smi']} wall_s={wall}")
        if peak["smi"] > self.vram_limit:
            self.stop(f"{job.id}_peak_vram_{peak['smi']}MiB")
        if job.outputs and not job.done():
            self.stop(f"{job.id}_exit_0_without_outputs")

    def print_job(self, i: int, job: Job):
        state = "skip" if job.done() else job.resource
        acc = f"  [test access {job.access['n']}/{self.total}: {job.access['kind']} {job.access['model']}]" if job.access else ""
        print(f"{i:<4} {state:<5} {job.id}{acc}\n     {job.desc}\n     {job.shell()}")

    def run(self) -> int:
        if not self.dry:
            self.logs.mkdir(parents=True, exist_ok=True)
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(sig, self._on_signal)
            if self.no_retry and self.status_path.exists() and self.status_path.stat().st_size:
                if not self.resume_approved:
                    print(f"REFUSED: {rel(self.status_path)} shows an earlier start; the test run is never restarted "
                          "automatically (pass --resume-approved <deviation id> after user approval)", file=sys.stderr)
                    return 2
                self.status(f"RESUME_APPROVED id={self.resume_approved} rerun_access={sorted(self.rerun_access)}")
            self.status(f"QUEUE_START pid={os.getpid()}")
        n = 0
        try:
            for stage, jobs in self.stages:
                self.status(f"STAGE {stage} jobs={len(jobs)}")
                for job in jobs:
                    n += 1
                    if self.dry:
                        self.print_job(n, job)
                        continue
                    if job.done():
                        self.status(f"SKIP {job.id} complete")
                        continue
                    self.current = job
                    if job.access and self.no_retry:
                        k = int(job.access["n"])
                        if logged_access_numbers(self.log_path, self.total).get(k) and k not in self.rerun_access:
                            self.stop(f"{job.id}_access_{k}_already_logged")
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
        try:
            self.stop(f"signal_{signal.Signals(signum).name}")
        except Stop:
            pass
        sys.exit(130)


# ====================================================================== prechecks
def load_freeze(path: Path = FREEZE_JSON) -> dict:
    if not Path(path).exists():
        raise SystemExit(f"{rel(path)} missing: run `freeze` after the step-2 summary and the TEST_PROTOCOL.md commit")
    return json.loads(Path(path).read_text())


def file_checks(fz: Mapping) -> List[str]:
    problems = []
    for f in fz.get("files", []):
        p = REPO / f["path"]
        if not p.exists():
            problems.append(f"missing: {f['path']}")
        elif sha256_file(p) != f["sha256"]:
            problems.append(f"sha256 changed: {f['path']}")
    return problems


def committed_clean(path: Path) -> bool:
    st = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", str(path)], capture_output=True, text=True)
    tr = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", str(path)], capture_output=True)
    return not st.stdout.strip() and tr.returncode == 0


def precheck(fz: Mapping, stages, *, log_path: Path = TEST_ACCESS_LOG, require_preflight: bool = True,
             resume: bool = False) -> List[str]:
    problems = file_checks(fz)
    if fz.get("gate") != "G-FREEZE-2B":
        problems.append("not a G-FREEZE-2B record")
    if not committed_clean(PROTOCOL):
        problems.append(f"{rel(PROTOCOL)} is not committed and clean")
    if not committed_clean(FREEZE_JSON):
        problems.append(f"{rel(FREEZE_JSON)} is not committed and clean")
    keys = ("n", "kind", "model", "seed")
    ex, fr = executor_access_list(stages), fz["planned_test_accesses"]
    if [{k: str(e[k]) for k in keys} for e in ex] != [{k: str(f[k]) for k in keys} for f in fr]:
        problems.append("executor access list differs from the frozen list")
    if access_plan(fz["branch"]) != [{k: v for k, v in f.items()} for f in fr]:
        problems.append("access_plan() no longer reproduces the frozen list")
    if experiment_rows(log_path) and not resume:
        problems.append(f"the access log already holds {len(experiment_rows(log_path))} {EXPERIMENT} rows")
    st = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                        text=True)
    if st.stdout.strip():
        problems.append("tracked tree is not clean")
    if require_preflight:
        pf = P2.load_json(PREFLIGHT_JSON) or {}
        if not pf.get("passed"):
            problems.append(f"{rel(PREFLIGHT_JSON)} missing or not passed (run --stages preflight)")
        elif pf.get("code_fingerprint") != P2.code_fingerprint():
            problems.append("code changed since the val preflight")
    return problems


# ====================================================================== analysis
def _concat(paths: Sequence[Path]):
    import pandas as pd

    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def _seed_filter(df, seeds: Optional[Sequence[int]]):
    if seeds is None or "seed" not in df.columns:
        return df
    return df[df["seed"].astype(int).isin([int(s) for s in seeds])]


def report_model_fn(E, R, S, pop, split, manifest, ref_codes, lab_paths, rg_paths, seeds=None):
    """Seed-averaged metric fn: CheXbert U-Zero (+ U-Ones prefixed) + RadGraph means."""
    lab = _seed_filter(_concat(lab_paths), seeds)
    _, codes, _ = E.align_per_seed(lab, pop, split, E.CHEXBERT_COLUMNS, "labels", manifest)
    rg_sets = {}
    if rg_paths:
        rg = _seed_filter(_concat(rg_paths), seeds)
        _, per, _ = E.align_per_seed(rg, pop, split, list(E.RGS.SCORE_COLUMNS), "radgraph", manifest)
        names = E.SCORE_KINDS["radgraph"]["metric_names"]
        rg_sets = {s: {names[c]: arr[:, j] for j, c in enumerate(E.RGS.SCORE_COLUMNS)} for s, arr in per.items()}
    fns = []
    for s, c in sorted(codes.items()):
        cf = R.chexbert_metric_fns(ref_codes, c.astype("int8"))
        uo = cf["u_ones"]
        parts = [cf["u_zero"], (lambda f: (lambda W=None: {f"u_ones_{k}": v for k, v in f(W).items()}))(uo)]
        if rg_sets:
            if s not in rg_sets:
                raise SystemExit("RadGraph seeds differ from CheXbert seeds")
            parts.append(R.per_study_mean_fns(rg_sets[s]))
        fns.append(R.combine_fns(*parts))
    return S.seed_average_fn(fns), sorted(codes)


def _pick(d: Mapping, keys=("point", "ci_low", "ci_high", "p_value", "se_boot")) -> dict:
    return {k: d[k] for k in keys if k in d}


def analyze_report(fz: Mapping, *, split: str, manifest_path, manifest_sha, paths: Optional[Mapping] = None) -> dict:
    """Report families on the full ``split`` population. ``paths`` overrides file locations (tests)."""
    from xraybench import evaluate as E
    from xraybench import report_metrics as R
    from xraybench import stats as S

    b, comp = fz["branch"], fz["comparisons"]
    manifest, _ = E.load_manifest(manifest_path, expected_sha256=manifest_sha)
    pop, pinfo = E.select_population(manifest, split)
    P = paths or default_report_paths(fz)
    out = {"population": pinfo, "n_boot": comp["n_boot"], "boot_seed": comp["boot_seed"], "ci_level": comp["ci_level"],
           "models": {}, "families": {}, "descriptive": {}, "sensitivity_report_target": {}}
    boot = S.PatientBootstrap(pop["subject_id"].to_numpy(), comp["n_boot"], comp["boot_seed"])
    for refname in ("primary", "sensitivity"):
        ref = E.load_label_file(P["references"][refname], pop, split, manifest, per_seed=False)
        fns, seeds = {}, {}
        for m, spec in P["models"].items():
            fns[m], seeds[m] = report_model_fn(E, R, S, pop, split, manifest, ref, spec["chexbert"],
                                               spec.get("radgraph") or [], spec.get("seeds"))
        if refname == "primary":
            for m, f in fns.items():
                res = S.bootstrap(f, boot, level=comp["ci_level"])
                out["models"][m] = {"seeds": seeds[m], **{k: _pick(v) for k, v in res.items()}}
            for fam, spec in comp["families"].items():
                deltas = {}
                for a, bb in spec["pairs"]:
                    res = S.paired_bootstrap(fns[a], fns[bb], boot, level=comp["ci_level"])
                    deltas[f"{bb} - {a}"] = {k: _pick(res[k]["delta"]) for k in res}
                pv = {k: v[spec["metric"]]["p_value"] for k, v in deltas.items()}
                holm = S.holm(pv, alpha=comp["alpha"])
                out["families"][fam] = {"metric": spec["metric"], "what": spec["what"], "deltas": deltas, "holm": holm,
                                        "rejected": [k for k, h in holm.items() if h["reject"]
                                                     and deltas[k][spec["metric"]]["point"] > 0]}
            for a, bb in comp["descriptive_pairs"]:
                if a in fns and bb in fns:
                    res = S.paired_bootstrap(fns[a], fns[bb], boot, level=comp["ci_level"])
                    out["descriptive"][f"{bb} - {a}"] = {k: _pick(res[k]["delta"]) for k in res}
        else:
            fam = comp["families"]["F1-primary-chexbert"]
            for a, bb in fam["pairs"]:
                res = S.paired_bootstrap(fns[a], fns[bb], boot, level=comp["ci_level"])
                out["sensitivity_report_target"][f"{bb} - {a}"] = _pick(res["chexbert_micro_f1_14"]["delta"])
    if P.get("green"):
        out["green_subset"] = analyze_green(E, R, S, manifest, split, P["green"], comp)
    return out


def analyze_green(E, R, S, manifest, split, gp: Mapping, comp: Mapping) -> dict:
    """GREEN on the B2 patient-level subset: R* vs G1 and G0b (descriptive, optional)."""
    import pandas as pd

    want = Path(gp["subset_sha"]).read_text().split()[0]
    if sha256_file(gp["subset"]) != want:
        raise SystemExit("GREEN subset list differs from its sha256")
    ids = pd.read_csv(gp["subset"])["study_id"].astype(int).tolist()
    pop, pinfo = E.select_population(manifest, split, study_ids=ids)
    boot = S.PatientBootstrap(pop["subject_id"].to_numpy(), comp["n_boot"], comp["boot_seed"])
    fns = {}
    for m, path in gp["models"].items():
        _, per, _, _ = E.load_score_file(path, pop, split, "green", manifest)
        fns[m] = S.seed_average_fn([R.per_study_mean_fns(cols) for _, cols in sorted(per.items())])
    r = gp["R*"]
    return {"population": pinfo, "deltas": {f"{r} - {a}": {k: _pick(v["delta"]) for k, v in
                                                          S.paired_bootstrap(fns[a], fns[r], boot).items()}
                                            for a in fns if a != r}}


def default_report_paths(fz: Mapping) -> dict:
    b = fz["branch"]
    models = {m: {"chexbert": [REPO / r["chexbert"]["path"]], "radgraph": [REPO / r["radgraph"]["path"]], "seeds": r["seeds"]}
              for m, r in fz["reuse_report"].items()}
    for m in report_models_new(b):
        name = gen_name(m, fz)
        models[m] = {"chexbert": [LAB_TEST / f"{name}.csv"], "radgraph": [RG_TEST / f"{name}.csv"], "seeds": None}
    out = {"models": models, "references": {k: REPO / v["path"] for k, v in fz["references"].items()}}
    if b["green"]:
        name = gen_name(b["R*"], fz)
        out["green"] = {"subset": P2.GREEN_SUBSET_CSV, "subset_sha": P2.GREEN_SUBSET_SHA, "R*": b["R*"],
                        "models": {b["R*"]: GREEN_TEST / f"{name}_greensub.csv",
                                   **{m: REPO / fz["green"][m]["path"] for m in REUSE_GREEN}}}
    return out


def auroc9_fn(Y, Pm):
    from xraybench import LABELS, PRIMARY_LABELS
    from xraybench import metrics as M

    prim = [LABELS.index(n) for n in PRIMARY_LABELS]
    return M.classification_metric_fn(Y[:, prim], Pm[:, prim], label_names=PRIMARY_LABELS,
                                      primary_labels=PRIMARY_LABELS, with_calibration_metrics=False)


def analyze_cls(fz: Mapping, *, split: str, manifest_path, manifest_sha, paths: Optional[Mapping] = None) -> dict:
    from xraybench import PROB_COLUMNS
    from xraybench import evaluate as E
    from xraybench import stats as S

    spec = fz["comparisons"]["classification"]
    manifest, _ = E.load_manifest(manifest_path, expected_sha256=manifest_sha)
    pop, pinfo = E.select_population(manifest, split)
    Y = E.reference_labels(pop, "u_zero")
    P = paths or default_cls_paths(fz)
    boot = S.PatientBootstrap(pop["subject_id"].to_numpy(), fz["comparisons"]["n_boot"], fz["comparisons"]["boot_seed"])
    fns, seeds = {}, {}
    for m, ps in P.items():
        _, per, _ = E.align_per_seed(_concat(ps), pop, split, PROB_COLUMNS, f"predictions {m}", manifest)
        base = S.seed_average_fn([auroc9_fn(Y, Pm) for _, Pm in sorted(per.items())])
        fns[m] = (lambda f: (lambda W=None: {"macro_auroc_9": f(W)["macro_auroc_9"]}))(base)
        seeds[m] = sorted(per)
    out = {"population": pinfo, "models": {m: {"seeds": seeds[m], **_pick(S.bootstrap(f, boot)["macro_auroc_9"])}
                                           for m, f in fns.items()}, "deltas": {}}
    for a, bb in spec["pairs"]:
        res = S.paired_bootstrap(fns[a], fns[bb], boot)
        out["deltas"][f"{bb} - {a}"] = _pick(res["macro_auroc_9"]["delta"])
    pv = {k: v["p_value"] for k, v in out["deltas"].items()}
    out["holm"] = S.holm(pv, alpha=fz["comparisons"]["alpha"])
    k = fz["branch"]["K*"]
    lo = out["deltas"][f"{k} - C2"]["ci_low"]
    out["status_vs_C2"] = "EXCEEDS" if lo > 0 else ("MATCHES" if lo > -spec["ni_margin_vs_C2"] else "BELOW")
    out["caveat"] = spec.get("caveat")
    return out


def default_cls_paths(fz: Mapping) -> dict:
    k = fz["branch"]["K*"]
    kp = ([CLS_TEST / f"K-RAD_seed{s}_test.csv" for s in SEEDS3] if k == "K-RAD" else [CLS_TEST / f"{k}_test_seeds3.csv"])
    return {k: kp, **{m: [REPO / e["path"]] for m, e in fz["reuse_classification"].items()}}


# ====================================================================== commands
def cmd_plan(args) -> int:
    fz = placeholder_freeze(branch_from_spec(args.branch)) if args.branch else load_freeze(Path(args.freeze))
    b = fz["branch"]
    print(f"branch: R* = {b['R*']}, K* = {b['K*']}, G* on test: {b['include_Gstar']}, L* on test: {b['include_Lstar']}, "
          f"GREEN: {b['green']}")
    print(f"{'#':>3}  {'kind':<14} {'model':<22} {'seed':<9} what")
    for p in fz["planned_test_accesses"]:
        print(f"{p['n']:>3}  {p['kind']:<14} {p['model']:<22} {p['seed']:<9} {p['what']}")
    print(f"planned test accesses: {len(fz['planned_test_accesses'])}")
    print(f"GPU-h estimate: {json.dumps(fz['gpu_estimate_h'])}")
    print("families: " + json.dumps({k: v["pairs"] for k, v in fz["comparisons"]["families"].items()}))
    if args.jobs:
        stages = (build_preflight_jobs(fz) if args.preflight else []) + build_jobs(fz)
        TestRunner(stages, dry_run=True, total=len(fz["planned_test_accesses"])).run()
    return 0


def cmd_freeze(args) -> int:
    if Path(args.out).exists():
        print(f"{rel(args.out)} exists; never overwritten", file=sys.stderr)
        return 3
    if not committed_clean(PROTOCOL):
        print(f"{rel(PROTOCOL)} must be committed (frozen) before the freeze", file=sys.stderr)
        return 2
    step2 = json.loads(STEP2_RESULTS.read_text())
    inc = {"auto": None, "yes": True, "no": False}[args.include_lstar]
    b = resolve_branch(step2, include_lstar=inc, green=args.green)
    fz = build_freeze(b, accept_scorer_change=args.accept_scorer_change)
    Path(args.out).write_text(json.dumps(fz, indent=1))
    print(json.dumps({"out": rel(args.out), "branch": {k: b[k] for k in ("R*", "K*", "include_Gstar", "include_Lstar")},
                      "planned_test_accesses": fz["planned_test_access_count"], "gpu_estimate_h": fz["gpu_estimate_h"]}))
    return 0


def cmd_run(args) -> int:
    fz = load_freeze(Path(args.freeze))
    log = Path(args.test_access_log) if args.test_access_log else None
    if args.stages == ["preflight"]:
        stages = build_preflight_jobs(fz)
        return TestRunner(stages, dry_run=args.dry_run, total=fz["planned_test_access_count"], name="test_preflight",
                          failure_path=None, no_retry=False, smi_line=_smi()).run()
    stages = build_jobs(fz, log=log)
    if args.stages:
        stages = [s for s in stages if s[0] in args.stages]
    if not args.dry_run:
        problems = precheck(fz, build_jobs(fz, log=log), log_path=log or TEST_ACCESS_LOG,
                            resume=bool(args.resume_approved))
        if problems:
            print(json.dumps({"precheck": "FAILED", "problems": problems}, indent=1), file=sys.stderr)
            return 2
    return TestRunner(stages, dry_run=args.dry_run, total=fz["planned_test_access_count"],
                      log_path=log or TEST_ACCESS_LOG, resume_approved=args.resume_approved,
                      rerun_access=args.rerun_access, smi_line=_smi()).run()


def _smi():
    try:
        import exp2b_step1 as S1

        return S1._smi_line
    except Exception:  # noqa: BLE001
        return None


def cmd_copy_caches(_args) -> int:
    SCORER_CACHE_TEST.mkdir(parents=True, exist_ok=True)
    rec = {}
    for k, src in SCORER_CACHES.items():
        dst = SCORER_CACHE_TEST / src.name
        if src.exists() and not dst.exists():
            shutil.copyfile(src, dst)
        rec[k] = {"source": rel(src), "source_sha256": sha256_file(src) if src.exists() else None,
                  "copy": rel(dst) if dst.exists() else None}
    rec["finished_utc"] = utc()
    (SCORER_CACHE_TEST / "copied.json").write_text(json.dumps(rec, indent=1))
    return 0


def _guard(args, analysis_id: str) -> Optional[str]:
    if args.split != "test":
        return None
    from xraybench.evaluate import guard_split_access

    if not str(args.reason or "").startswith(REASON_PREFIX + " "):
        raise SystemExit(f"--reason must start with '{REASON_PREFIX}'")
    return guard_split_access("test", args.test_run, args.reason, experiment=EXPERIMENT, analysis="evaluate",
                              model_id=analysis_id, config_hash=sha256_file(Path(__file__)),
                              inputs_sha256=sha256_file(args.freeze), log_path=args.test_access_log or TEST_ACCESS_LOG)


def cmd_analyze(args) -> int:
    from xraybench import LOCKED_MANIFEST_SHA256
    from xraybench.evaluate import LOCKED_MANIFEST

    fz = load_freeze(Path(args.freeze))
    if args.split == "test":
        problems = file_checks(fz)
        if problems:
            print(json.dumps({"problems": problems}), file=sys.stderr)
            return 2
    paths = json.loads(Path(args.paths).read_text()) if args.paths else None
    access = _guard(args, f"{args.kind} families")
    mp = args.manifest or LOCKED_MANIFEST
    ms = args.manifest_sha256 or (LOCKED_MANIFEST_SHA256 if not args.manifest else None)
    fn = analyze_report if args.kind == "report" else analyze_cls
    res = fn(fz, split=args.split, manifest_path=mp, manifest_sha=ms, paths=paths)
    res.update({"experiment": EXPERIMENT, "split": args.split, "kind": args.kind, "test_access_id": access,
                "branch": fz["branch"], "freeze_sha256": sha256_file(args.freeze), "finished_utc": utc()})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"out": rel(args.out), "kind": args.kind, "split": args.split}))
    return 0


def verify_access_log(log_path: Path, plan: Sequence[Mapping[str, str]]) -> Dict[str, object]:
    """G-ACCESS-2B: the experiment2b rows of the log equal the planned list (metadata only)."""
    rows = experiment_rows(log_path)
    want_analysis = {"labels": {"labels"}, "cache": {"feature_cache"}, "generation": {"generation"},
                     "cls_inference": {"cls_inference"}, "evaluation": {"evaluate"}}
    problems = []
    if len(rows) != len(plan):
        problems.append(f"logged {len(rows)} {EXPERIMENT} accesses, planned {len(plan)}")
    pat = re.compile(re.escape(REASON_PREFIX) + r" (\d+)/" + str(len(plan)) + r"\b")
    seen: Dict[int, int] = {}
    for r in rows:
        if r.get("split") != "test":
            problems.append("a row is not split=test")
        m = pat.search(r.get("reason") or "")
        if not m:
            problems.append("a row's reason names no planned access number")
            continue
        k = int(m.group(1))
        seen[k] = seen.get(k, 0) + 1
        if not 1 <= k <= len(plan):
            problems.append(f"access number {k} is outside the plan")
        elif r.get("analysis") not in want_analysis[plan[k - 1]["kind"]]:
            problems.append(f"access {k}: analysis {r.get('analysis')!r} does not match kind {plan[k - 1]['kind']!r}")
    ids = [r.get("access_id") for r in rows]
    if len(set(ids)) != len(ids):
        problems.append("duplicate access ids")
    missing = [k for k in range(1, len(plan) + 1) if not seen.get(k)]
    repeated = sorted(k for k, c in seen.items() if c > 1)
    if missing:
        problems.append(f"planned accesses not logged: {missing}")
    if repeated:
        problems.append(f"planned accesses logged more than once: {repeated}")
    return {"gate": "G-ACCESS-2B", "passed": not problems, "planned": len(plan), "logged": len(rows), "problems": problems}


def cmd_g_access(args) -> int:
    fz = load_freeze(Path(args.freeze))
    rec = verify_access_log(Path(args.log), fz["planned_test_accesses"])
    if not rec["passed"]:
        print(json.dumps(rec), file=sys.stderr)
        return 2
    out = Path(args.out)
    if out.exists():
        print(f"{rel(out)} exists; not overwritten", file=sys.stderr)
        return 3
    rec.update({"created_utc": utc(), "log": rel(args.log), "log_sha256": sha256_file(args.log)})
    out.write_text(json.dumps(rec, indent=1))
    return 0


def cmd_summarize(args) -> int:
    fz = load_freeze(Path(args.freeze))
    rep = P2.load_json(EVAL_TEST / "report_families_test.json")
    cls = P2.load_json(EVAL_TEST / "classification_family_test.json")
    ga = P2.load_json(G_ACCESS_JSON)
    out = {"experiment": EXPERIMENT, "test": "single use (TEST_PROTOCOL.md)", "branch": fz["branch"],
           "g_access": ga, "report": rep and {k: rep[k] for k in ("population", "models", "families", "descriptive",
                                                                   "sensitivity_report_target") if k in rep},
           "classification": cls and {k: cls[k] for k in ("population", "models", "deltas", "holm", "status_vs_C2",
                                                           "caveat") if k in cls},
           "limitations": ["single training seed for R* (one seed, user decision 2026-11-11); the bootstrap covers "
                           "study sampling only", "R* was selected on val (winner's curse is removed on test, the seed "
                           "draw is not)"], "finished_utc": utc()}
    RESULTS_JSON.write_text(json.dumps(out, indent=1, default=float))
    return 0


def preflight_compare() -> Dict[str, object]:
    """Compare each val-mode worker output with the step-2 / step-1 val outputs (aggregates only)."""
    import numpy as np
    import pandas as pd

    fz = load_freeze()
    b, checks = fz["branch"], {}
    a = pd.read_csv(PREFLIGHT_DIR / "c2lab_val" / "val_labels.csv", dtype={"study_id": str})
    s = pd.read_csv(STEP1_LABELS / "val_labels.csv", dtype={"study_id": str})
    cols = [c for c in s.columns if c.startswith("pred_")]
    same = a.set_index("study_id").loc[s["study_id"], cols].to_numpy() == s.set_index("study_id")[cols].to_numpy()
    checks["labels"] = {"identical": bool(same.all()), "n": int(len(s))}
    if b["R*"] in IMAGE_ARMS:
        m = b["R*"]
        ck = fz["systems"][m]["checkpoint"]
        mine = pd.read_csv(PREFLIGHT_DIR / "gen" / f"{m}_seed{SEED}_pf_offrem_{ck}.csv", dtype={"study_id": str})
        ref = pd.read_csv(S2 / "generations" / f"{m}_seed{SEED}_offrem_{ck}.csv", dtype={"study_id": str})
        j = mine.merge(ref, on="study_id", suffixes=("_a", "_b"))
        rate = float((j["generated_report_a"].fillna("") == j["generated_report_b"].fillna("")).mean())
        checks["generation"] = {"exact_text_agreement": rate, "n": int(len(j)), "min": PF_GEN_MIN_EXACT,
                                "passed": bool(len(j) == len(ref) and rate >= PF_GEN_MIN_EXACT)}
    from xraybench import LOCKED_MANIFEST_SHA256
    from xraybench import feature_cache_2b as fc

    for src, need in (("raddino", needs_raddino(b)), ("c2comp", needs_c2comp(b))):
        if not need:
            continue
        rec = json.loads((PREFLIGHT_DIR / f"cache_{src}_val.json").read_text())
        mine = fc.ArrayCache(REPO / rec["dir"], split="val")
        csha = fz["c2comp"]["sha256"] if src == "c2comp" else None
        ref = fc.locate("val", src, mine.study_ids, manifest_sha=LOCKED_MANIFEST_SHA256, checkpoint_sha256=csha)
        x = mine.get(mine.study_ids, src).astype(np.float32).reshape(len(mine), -1)
        y = ref.get(mine.study_ids, src).astype(np.float32).reshape(len(mine), -1)
        cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-12)
        mad = float(np.abs(x - y).max())
        checks[f"cache_{src}"] = {"max_abs_diff": mad, "min_cosine": float(cos.min()), "n": len(mine),
                                  "passed": bool(mad <= PF_CACHE_MAX_ABS and cos.min() >= PF_CACHE_MIN_COS)}
    from xraybench import PROB_COLUMNS

    if b["K*"] in ("K-RAD", "K-ENS3"):
        diffs = []
        for s_ in SEEDS3:
            x = pd.read_csv(PREFLIGHT_DIR / "cls" / f"K-RAD_seed{s_}_val.csv", dtype={"study_id": str}).set_index("study_id")
            y = pd.read_csv(CLS_DIR / f"K-RAD_seed{s_}" / "val_probs.csv", dtype={"study_id": str}).set_index("study_id")
            diffs.append(float(np.abs(x.loc[y.index, list(PROB_COLUMNS)].to_numpy() - y[list(PROB_COLUMNS)].to_numpy()).max()))
        checks["krad"] = {"max_abs_diff": max(diffs), "passed": bool(max(diffs) <= PF_PROB_MAX_ABS)}
    if b["K*"] in ("K-ENS2", "K-ENS3"):
        k = b["K*"]
        x = pd.read_csv(PREFLIGHT_DIR / "cls" / f"{k}_val_seeds3.csv", dtype={"study_id": str}).set_index(["seed", "study_id"])
        y = pd.read_csv(CLS_DIR / f"{k}_val_seeds3.csv", dtype={"study_id": str}).set_index(["seed", "study_id"])
        d = float(np.abs(x.loc[y.index, list(PROB_COLUMNS)].to_numpy() - y[list(PROB_COLUMNS)].to_numpy()).max())
        checks["ensemble"] = {"max_abs_diff": d, "passed": bool(d <= PF_PROB_MAX_ABS)}
    passed = checks["labels"]["identical"] and all(v.get("passed", True) for v in checks.values())
    return {"gate": "PREFLIGHT-2B", "passed": bool(passed), "checks": checks, "code_fingerprint": P2.code_fingerprint(),
            "finished_utc": utc()}


def cmd_preflight_compare(_args) -> int:
    rec = preflight_compare()
    PREFLIGHT_JSON.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_JSON.write_text(json.dumps(rec, indent=1))
    print(json.dumps({"passed": rec["passed"], "checks": {k: v.get("passed", v.get("identical")) for k, v in rec["checks"].items()}}))
    return 0 if rec["passed"] else 1


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--branch", default=None, help="R=<R*>,K=<K*>[,lstar=0|1][,green=0|1] (no files read)")
    pl.add_argument("--freeze", default=str(FREEZE_JSON))
    pl.add_argument("--jobs", action="store_true", help="also print the job list (dry run)")
    pl.add_argument("--preflight", action="store_true", help="with --jobs: include the val preflight")
    fr = sub.add_parser("freeze")
    fr.add_argument("--include-lstar", default="auto", choices=("auto", "yes", "no"))
    fr.add_argument("--green", action="store_true")
    fr.add_argument("--accept-scorer-change", action="store_true", help="only with a logged deviation")
    fr.add_argument("--out", default=str(FREEZE_JSON))
    ru = sub.add_parser("run")
    ru.add_argument("--freeze", default=str(FREEZE_JSON))
    ru.add_argument("--dry-run", action="store_true")
    ru.add_argument("--stages", nargs="*", default=None)
    ru.add_argument("--resume-approved", default=None)
    ru.add_argument("--rerun-access", type=int, nargs="*", default=[])
    ru.add_argument("--test-access-log", default=None, help="tests only")
    an = sub.add_parser("analyze")
    an.add_argument("--kind", required=True, choices=("report", "cls"))
    an.add_argument("--freeze", default=str(FREEZE_JSON))
    an.add_argument("--out", required=True)
    an.add_argument("--split", default="val", choices=("val", "test"))
    an.add_argument("--test-run", action="store_true")
    an.add_argument("--reason", default=None)
    an.add_argument("--test-access-log", type=Path, default=None)
    an.add_argument("--paths", default=None, help="tests only: JSON of file locations")
    an.add_argument("--manifest", default=None, help="tests only")
    an.add_argument("--manifest-sha256", default=None, help="tests only")
    ga = sub.add_parser("g-access")
    ga.add_argument("--freeze", default=str(FREEZE_JSON))
    ga.add_argument("--log", default=str(TEST_ACCESS_LOG))
    ga.add_argument("--out", default=str(G_ACCESS_JSON))
    su = sub.add_parser("summarize")
    su.add_argument("--freeze", default=str(FREEZE_JSON))
    sub.add_parser("copy-caches")
    sub.add_parser("preflight-compare")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return {"plan": cmd_plan, "freeze": cmd_freeze, "run": cmd_run, "analyze": cmd_analyze, "g-access": cmd_g_access,
            "summarize": cmd_summarize, "copy-caches": cmd_copy_caches,
            "preflight-compare": cmd_preflight_compare}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
