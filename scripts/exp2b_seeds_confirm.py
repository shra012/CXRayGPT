#!/usr/bin/env python3
"""Amendment A-2b-SEEDS step 5: the pre-specified confirmation rule on validation (STEP2_DESIGN.md, Confirmation).

CONFIRMED only if all three hold on the val selection subset (2,500 studies), CheXbert micro-F1-14 (U-Zero):
  - delta(G-ENC - L*) > 0 in 3/3 seeds;
  - the 3-seed mean delta >= +0.02;
  - the seed-paired patient-bootstrap 95% CI of the mean excludes 0.
Each seed uses its A13 checkpoint (selection files). Same patient bootstrap as the step-2 screen
(B = 2000, seed 20261015, identical draws for every model and seed). The amendment reports this; it is not a
gate (the test runs of steps 6-8 do not depend on it). Validation data only, no test access.

Usage: python scripts/exp2b_seeds_confirm.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import exp2b_step2 as T  # noqa: E402

SEEDS = (20261015, 20261016, 20261017)
OUT = REPO / "experiments" / "experiment2b" / "seeds" / "val_confirmation.json"
METRIC = "chexbert_micro_f1_14"


def chosen(model: str, s: int) -> str:
    sfx = "" if s == 20261015 else f"_seed{s}"
    return json.loads((T.SEL_DIR / f"selection_{model}{sfx}.json").read_text())["chosen"]


def files(model: str, s: int):
    name = f"{model}_seed{s}_valsel_{chosen(model, s)}"
    return [T.LAB_DIR / f"{name}.csv"], [T.RG_DIR / f"{name}.csv"]


def main() -> int:
    from xraybench import evaluate as E
    from xraybench import stats as S

    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwritten")
    ids = T._study_ids(T.VAL_SUBSET, T.E2_SUMS)
    manifest, _ = E.load_manifest()
    pop, pinfo = E.select_population(manifest, "val", study_ids=ids)
    ref = E.load_label_file(T.REF_PRIMARY, pop, "val", manifest, per_seed=False)
    boot = S.PatientBootstrap(pop["subject_id"].to_numpy(), 2000, 20261015)
    fns = {}
    for s in SEEDS:
        for m in ("G-ENC", "G3-C2lab"):
            codes, rg = T._load_model(E, pop, manifest, *files(m, s))
            fns[(m, s)] = T._model_fn(ref, codes, rg)

    def mean_fn(model):
        parts = [fns[(model, s)] for s in SEEDS]

        def f(*a, **k):
            rs = [p(*a, **k) for p in parts]
            return {METRIC: np.mean([np.asarray(r[METRIC], dtype=float) for r in rs], axis=0)}
        return f

    per_seed = {}
    for s in SEEDS:
        r = S.paired_bootstrap(fns[("G3-C2lab", s)], fns[("G-ENC", s)], boot, level=0.95)[METRIC]["delta"]
        per_seed[str(s)] = {"checkpoints": {m: chosen(m, s) for m in ("G-ENC", "G3-C2lab")}, **T._pick(r)}
    r = S.paired_bootstrap(mean_fn("G3-C2lab"), mean_fn("G-ENC"), boot, level=0.95)[METRIC]["delta"]
    mean = T._pick(r)
    crit = {"positive_3_of_3": all(v["point"] > 0 for v in per_seed.values()),
            "mean_ge_0.02": mean["point"] >= 0.02, "ci_excludes_0": mean["ci_low"] > 0}
    res = {"amendment": "A-2b-SEEDS", "step": 5, "rule": "STEP2_DESIGN.md Confirmation; reported, not a gate",
           "population": pinfo, "metric": f"{METRIC} (U-Zero)", "bootstrap": "patient, B=2000, seed 20261015, shared draws",
           "delta_G-ENC_minus_Lstar": {"per_seed": per_seed, "seeds3_mean": mean}, "criteria": crit,
           "verdict": "CONFIRMED" if all(crit.values()) else "NOT CONFIRMED"}
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"per_seed": {k: round(v["point"], 4) for k, v in per_seed.items()},
                      "mean": {k: round(v, 4) for k, v in mean.items() if v is not None},
                      "criteria": crit, "verdict": res["verdict"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
