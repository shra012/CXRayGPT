"""Experiment 3, arm E (amendment A-E3-2, 2026-11-12): the Experiment 2b final system G-ENC as a second audited arm.

``experiments/experiment3/DESIGN_DRAFT.md``, amendment A-E3-2. The G1 audit (sections 1-18, A-E3-1) is
unchanged; nothing in :mod:`xraybench.exp3_design`, :mod:`xraybench.perturbations` or
:mod:`xraybench.exp3_metrics` is modified. This module only *reuses* them (read-only imports), so the
running G1 queue is unaffected. Pure numpy / pandas at import time (the RAD-DINO array path imports
torch / PIL / transformers lazily), so the planner and the tests import it in any env.

Arm E
-----

| ID | System | Role (the G1-audit counterpart) | Engine |
|---|---|---|---|
| ``G-ENC`` | Exp 2b R*: frozen RAD-DINO (518 px, 145 tokens) + mlp2x_gelu + Vicuna QLoRA, C2-lab labels, ckpt100, seed 20261015 | audited system (G1) | ``scripts/exp3_arm_e_generate.py`` (Exp 2b engine) |
| ``L*`` | G3-C2lab, labels only, C2-lab labels, ckpt50 | prompt-copying anchor (G3) | ``scripts/generate_reports.py --conditions`` (Exp 2 engine, unchanged) |
| ``C2`` | ConvNeXt-T seed 20261015, frozen P1 temperature + val F1-max thresholds | label source; end-to-end mode re-runs it on the perturbed image (C4-lab role) | ``scripts/exp3_arm_e_worker.py classify`` |
| ``K-ENS3`` | Exp 2b K*: per seed, logit mean of C2, C1 and K-RAD | exploratory classification sensitivity (G1-cls role), no gate | ``scripts/exp3_arm_e_worker.py classify`` + ``ensemble`` |

Conditions: G-ENC gets every condition of the G1 row of the condition table (``exp3_design.CONDITIONS``),
L* every condition of the G3 row. The condition manifests are built with the unchanged
:func:`xraybench.exp3_design.build_condition_frame` under the role name (so row keys, units and edits are
exactly those of the G1 audit) and then relabelled: ``model`` = the engine's variant name (``G-ENC``;
``G3`` for L*, which the Exp 2 engine checks), ``arm`` = ``E``, ``arm_model`` = ``G-ENC`` / ``L*``.

LO and IO: the Exp 2b engine supports them without training. LO switches the image path off (the
G1 mechanism: ``variant.use_image = False`` for that pass, ``label_only`` template); IO uses the
``label_free`` template with the image. Both are out of distribution for G-ENC, exactly as for G1, so
they are run (:data:`DROPPED_CONDITIONS` is empty). There is no label-free G-ENC, so the G2 / G0b
image-only anchors have no arm-E counterpart (no G2/G0b rows, and the G1-G2 image-use contrasts are
not defined for arm E).

Perturbations: arm E re-uses the G1 arm's **realised** perturbations (``<pert cache>.realised.csv``:
the blank value, the noise parameters, the realised OR / OI rectangles of A-E3-1 and the fill value),
so both arms see the identical edit of the identical stored image. The edited ``uint8`` image then
goes through RAD-DINO's own preprocessing (:func:`raddino_array_tensor`: grey -> RGB, shortest edge
518 bicubic, centre crop 518, rescale 1/255, mean / std 0.5307 / 0.2583 = the ``BitImageProcessor`` of
``models_external/rad-dino``), which is **bit-identical** to the Exp 2b cache path
(``encoders_2b.build_raddino_transform``) on an unperturbed image; the worker re-checks that on real
images before caching and the tests check it on synthetic JPEGs (the P6 check of the G1 arm).
C2 (end-to-end labels, K-ENS3 member) applies the same realised edit to its own decode (OpenCV) and
its own P2 letterbox-224 transform, as C1 does in the G1 arm.

Injections (FP / FN / COR) use the eligibility rules of section 4 with the **arm's own prompt**: the
membership test is "in the C2-lab list" (one label source, one seed) instead of "in any of the 3
C4-lab seeds"; the reference and C1 consensus rules are unchanged. SW donors keep the identical
14-label vector and view rule; the Jaccard tie-break uses the C2-lab lists (the arm's prompt). S / PS
donors are the G1 arm's (same seeded derangement, same image cells). All choices are listed in
:data:`IMPLEMENTATION_CHOICES_E` and copied into every arm-E summary record.

Statistics: arm E is its own Holm family set (:mod:`xraybench.exp3_arm_e_metrics`); primary OVR-FP
G-ENC - L*; one seed (D-2b-2), so the seed credit rule (section 10.4) is not applied and the claims
cover one trained model.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from . import REPO_ROOT
from . import exp3_design as d3
from . import perturbations as pt

ARM = "E"
AMENDMENT = "A-E3-2"
SEED = 20261015                                   # one seed (D-2b-2)
SEEDS_E = (SEED,)
GENC, LSTAR = "G-ENC", "L*"
MODELS_E = (GENC, LSTAR)
ROLE_OF = {GENC: "G1", LSTAR: "G3"}                # condition-table row each arm-E model takes
ENGINE_MODEL = {GENC: "G-ENC", LSTAR: "G3"}        # value of the manifest 'model' column (the engine checks it)
FILE_TAG = {GENC: "G-ENC", LSTAR: "Lstar"}         # file-name safe
ENGINE = {GENC: "exp2b", LSTAR: "exp2"}
CHECKPOINT = {GENC: "ckpt100", LSTAR: "ckpt50"}
FREEZE_SYSTEM = {GENC: "G-ENC", LSTAR: "G3-C2lab"}  # keys of TEST_FREEZE.json "systems"
SHA_PREFIX = {GENC: "f2d8dc05", LSTAR: "6673a6a2"}  # amendment table
C2_PARAMS_SHA_PREFIX = "f32da3b3"
# Frozen Exp 2b decoding (TEST_FREEZE.json systems.*.gen_batch; greedy, 160 new tokens, P7 bf16, P8)
GEN_BATCH = {GENC: 24, LSTAR: 40}
GEN_VRAM_CAP_MIB = 12288
MAX_NEW_TOKENS = 160
N_IMAGE_TOKENS = 145
DROPPED_CONDITIONS: Dict[str, str] = {}            # LO / IO are supported by the Exp 2b engine without training
CLS_SEEDS = (20261015, 20261016, 20261017)         # C2, K-RAD, C1 (K-ENS3 is seed-matched)
CLASSIFIERS_E = ("C2", "K-RAD", "K-ENS3")          # + C1 re-used from the G1 arm's classify outputs
K_ENS3_MEMBERS = ("C2", "C1", "K-RAD")
LOGIT_CLIP = 1e-6

E2 = REPO_ROOT / "experiments" / "experiment2"
E2B = REPO_ROOT / "experiments" / "experiment2b"
TEST_FREEZE_2B = E2B / "TEST_FREEZE.json"
C2_RUN = {s: E2 / "runs" / f"c2_convnext_tiny_224_seed{s}" for s in CLS_SEEDS}
KRAD_RUN = {s: E2B / "runs" / "classifier" / f"K-RAD_seed{s}" for s in CLS_SEEDS}
C2LAB_DIR = {"val": E2B / "runs" / "c2lab_labels_seed20261015",
             "test": E2B / "runs" / "test" / "c2lab_labels_seed20261015_test"}
RUN_DIR = {GENC: E2B / "runs" / "step2" / "G-ENC_seed20261015", LSTAR: E2B / "runs" / "step2" / "G3-C2lab_seed20261015"}
# Original-condition (C0) outputs: Exp 2b val selection-subset generations / Exp 2b test generations
C0_NAME = {("val", GENC): "G-ENC_seed20261015_valsel_ckpt100", ("val", LSTAR): "G3-C2lab_seed20261015_valsel_ckpt50",
           ("test", GENC): "G-ENC_seed20261015_test_ckpt100", ("test", LSTAR): "G3-C2lab_seed20261015_test_ckpt50"}
C0_DIRS = {"val": (E2B / "runs" / "step2" / "generations", E2B / "runs" / "step2" / "scoring" / "chexbert"),
           "test": (E2B / "runs" / "test" / "generations", E2B / "runs" / "test" / "scoring" / "chexbert")}

IMPLEMENTATION_CHOICES_E = {
    "amendment": "A-E3-2 (DESIGN_DRAFT 2026-11-12); G1 audit unchanged",
    "conditions": "G-ENC = every condition of the G1 row of exp3_design.CONDITIONS (incl. LO, IO, blur fills, "
                  "pipeline checks); L* = every condition of the G3 row; built by exp3_design.build_condition_frame "
                  "under the role name, identical row keys",
    "LO_IO": "run: the Exp 2b engine switches the image path off for LO (label_only template) and uses label_free "
             "with the image for IO; no training; out of distribution for G-ENC as for G1",
    "no_image_only_anchor": "no label-free G-ENC exists: no G2/G0b counterpart, image-use contrasts vs G2 undefined",
    "perturbations": "the G1 arm's realised perturbations (same blank value, noise parameters, OR/OI rectangles "
                     "and fill values) applied to the stored image, then RAD-DINO's own BitImageProcessor "
                     "(bit-identical to the Exp 2b cache path on unperturbed images; checked before caching)",
    "prompt_labels": "C2-lab seed 20261015 (val: step-1 val labels; test: the Exp 2b test label set)",
    "injection_eligibility": "section 4 rules with membership = in the C2-lab list (one source, one seed); "
                             "reference and C1 seed-mean consensus rules unchanged; balanced seeded draw",
    "donors_S_PS": "the G1 arm's S donors (base/donors.csv): identical image cells; PS uses the donor's C2-lab list",
    "donors_SW": "identical 14-label U-Zero vector, same view, different patient; best Jaccard of C2-lab lists, "
                 "seeded ties (perturbations.same_label_donor)",
    "end_to_end": "C2 seed 20261015 re-run on the perturbed image (own decode + P2 letterbox 224, bf16 autocast, "
                  "channels_last as its run record), binarised with its frozen params_val.json (temperature + "
                  "val F1-max thresholds)",
    "k_ens3": "per seed s: sigmoid(mean logit(clip(p, 1e-6))) of C2_s, C1_s (G1 arm's classify output on the same "
              "realised inputs) and K-RAD_s (frozen head on the perturbed RAD-DINO tokens); exploratory, no gate",
    "c0": "val: Exp 2b val selection-subset generations (G-ENC ckpt100, L* ckpt50) and their CheXbert labels; the "
          "val fill study gets a C0 row; test: the Exp 2b test generations (no new access)",
    "decoding": "greedy, 160 new tokens, P7 bf16 non-quantised modules, P8 continuous loop, VRAM cap 12,288 MiB; "
                "generation batch 24 (G-ENC) / 40 (L*), the frozen TEST_FREEZE.json values",
    "statistics": "own Holm families; primary OVR-FP G-ENC - L*; one seed, no seed credit rule; gate per arm",
}


# ------------------------------------------------------------------ frozen inputs
def frozen_systems(path: Path = TEST_FREEZE_2B) -> Dict[str, Dict[str, str]]:
    """{G-ENC, L*} -> run_dir / checkpoint / path / sha256 from the Exp 2b test freeze (read only)."""
    rec = json.loads(Path(path).read_text())
    out = {}
    for m, key in FREEZE_SYSTEM.items():
        s = rec["systems"][key]
        if s["checkpoint"] != CHECKPOINT[m] or not s["sha256"].startswith(SHA_PREFIX[m]):
            raise ValueError(f"{key}: TEST_FREEZE.json disagrees with amendment A-E3-2 ({s['checkpoint']}, "
                             f"{s['sha256'][:8]})")
        out[m] = {k: s[k] for k in ("run_dir", "checkpoint", "path", "sha256", "gen_batch")}
        if int(s["gen_batch"]) != GEN_BATCH[m]:
            raise ValueError(f"{key}: frozen generation batch {s['gen_batch']} != {GEN_BATCH[m]}")
    params = rec["labels"]["params"]
    if not params["sha256"].startswith(C2_PARAMS_SHA_PREFIX):
        raise ValueError("C2 params_val.json sha256 differs from amendment A-E3-2")
    out["C2-params"] = {"path": params["path"], "sha256": params["sha256"]}
    return out


# ------------------------------------------------------------------ condition plan
def conditions_for_e(model: str, split: str) -> List[d3.Condition]:
    """Conditions of one arm-E model: its role's row of the G1 condition table, minus dropped ones."""
    return [c for c in d3.conditions_for(ROLE_OF[model], split) if c.code not in DROPPED_CONDITIONS]


def build_condition_frame_e(model: str, ci: d3.ConditionInputs, *, allow_missing_e2e: bool = False) -> pd.DataFrame:
    """Condition rows for one arm-E model (seed 20261015). ``ci.prompt_labels`` / ``ci.e2e_labels`` hold the
    C2-lab lists under seed 20261015."""
    df = d3.build_condition_frame(ROLE_OF[model], SEED, ci, allow_missing_e2e=allow_missing_e2e)
    if DROPPED_CONDITIONS:
        df = df[~df["condition"].isin(set(DROPPED_CONDITIONS))].reset_index(drop=True)
    df["model"] = ENGINE_MODEL[model]
    df["arm"] = ARM
    df["arm_model"] = model
    return df


def planned_rows_e(model: str, split: str, n_audit: int, nested: Mapping[str, int], n_occl_pairs: int,
                   eligible: Optional[Mapping[str, int]] = None) -> Dict[str, int]:
    rows = d3.planned_rows(ROLE_OF[model], split, n_audit, nested, n_occl_pairs, eligible)
    return {k: v for k, v in rows.items() if k not in DROPPED_CONDITIONS}


def injection_tables_e(study_ids: Sequence[str], chexbert_ref: np.ndarray, uzero: np.ndarray, raw: np.ndarray,
                       c1_mean_prob: np.ndarray, c1_threshold: np.ndarray, c2lab: Mapping[str, Sequence[str]]):
    """FP / FN / COR draws of arm E: section 4 rules, prompt membership = the C2-lab list."""
    return d3.injection_tables(study_ids, chexbert_ref, uzero, raw, c1_mean_prob, c1_threshold, [c2lab], seed=SEED)


def sw_donors_e(recipients: pd.DataFrame, pool: pd.DataFrame, c2lab: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    return pt.same_label_donor(recipients, pool, c2lab, seed=SEED)


def label_lists(df: pd.DataFrame, key_col: str = "study_id") -> Dict[str, List[str]]:
    """``pred_*`` 0/1 frame -> {key: positive labels} (C2-lab files and the C2 end-to-end labels)."""
    return d3.labels_from_pred_frame(df, key_col=key_col)


# ------------------------------------------------------------------ cost model (A-E3-2 budget)
GEN_S_PER_ROW = {GENC: 1.00, LSTAR: 0.67}     # measured: Exp 2b val selection subset (batch 24 / 40, P8)
MODEL_LOAD_S = 120.0
RADDINO_IMG_PER_S = 20.0                     # measured: Exp 2b val RAD-DINO cache (19.9 img/s)
CNN_IMG_PER_S = 150.0                        # C2 decode + letterbox + ConvNeXt-T (planning value)
CHEXBERT_TEXTS_PER_S = d3.CHEXBERT_TEXTS_PER_S
RADGRAPH_TEXTS_PER_S = d3.RADGRAPH_TEXTS_PER_S
THERMAL_MARGIN = d3.THERMAL_MARGIN
CEILING_GPU_H = 60.0                         # D7 revised (A-E3-2): whole Experiment 3, both arms
ARM_E_BUDGET_GPU_H = (15.0, 20.0)            # accepted arm-E increment


# ------------------------------------------------------------------ test-access plan (arm E)
def test_access_plan_e() -> List[Dict[str, str]]:
    """Arm-E test accesses (P10(3) counting), logged under experiment3 with model ids ``armE:*``. The
    original-condition test outputs are the Exp 2b test generations, and C1 on the perturbed test
    inputs is the G1 arm's classify output: neither is a new access."""
    plan: List[Dict[str, str]] = []

    def add(kind, model, seed, what):
        plan.append({"n": str(len(plan) + 1), "kind": kind, "model": model, "seed": str(seed), "what": what})

    add("cache", "armE:RAD-DINO", "-", "perturbed test-image RAD-DINO token cache (noise; OR/OI x mean/blur of the "
        "164 MS-CXR test images), G1 arm's realised geometry")
    for s in CLS_SEEDS:
        add("inference", "armE:C2", s, "C2 on original + perturbed test images" +
            (" (end-to-end labels)" if s == SEED else " (K-ENS3 member)"))
    for s in CLS_SEEDS:
        add("inference", "armE:K-RAD", s, "K-RAD frozen head on original + perturbed test RAD-DINO tokens")
    add("inference", "armE:K-ENS3", "all", "K-ENS3 logit mean of C2, C1 (G1 arm output) and K-RAD per seed")
    add("generation", "armE:G-ENC", SEED, "all G-ENC test conditions of the frozen arm-E manifest (Exp 2b engine)")
    add("generation", "armE:L*", SEED, "all L* test conditions of the frozen arm-E manifest (Exp 2 engine)")
    add("evaluation", "armE:metrics", "all", "run_experiment3_arm_e.py metrics --split test (arm-E primary + families)")
    return plan


PLANNED_TEST_ACCESSES_E = 1 + 3 + 3 + 1 + 2 + 1      # = 11
ACCESS_PREFIX = "armE:"


# ------------------------------------------------------------------ K-ENS3
def logit_mean(prob_list: Sequence[np.ndarray]) -> np.ndarray:
    """K-ENS3 rule (Exp 2b): sigmoid of the mean clipped logit, equal weights, nothing fitted."""
    z = [np.log(np.clip(p, LOGIT_CLIP, 1 - LOGIT_CLIP)) - np.log1p(-np.clip(p, LOGIT_CLIP, 1 - LOGIT_CLIP))
         for p in prob_list]
    return 1.0 / (1.0 + np.exp(-np.mean(z, axis=0)))


# ------------------------------------------------------------------ RAD-DINO array path
def raddino_processor(directory=None):
    """RAD-DINO's own ``BitImageProcessor``, built exactly as ``encoders_2b.build_raddino_transform`` builds it."""
    from transformers import AutoImageProcessor

    from .encoders_2b import RADDINO_DIR

    return AutoImageProcessor.from_pretrained(str(directory or RADDINO_DIR), local_files_only=True)


def raddino_array_tensor(gray: np.ndarray, proc):
    """``uint8`` H x W (the stored image after a perturbation) -> 3 x 518 x 518 float32 through RAD-DINO's
    preprocessing. On an unperturbed image this equals ``build_raddino_transform(dir)(path)`` bit for bit:
    that path decodes the mode-L JPEG and converts it to RGB; here the decoded array is wrapped as mode L
    and converted the same way, then the same processor runs."""
    from PIL import Image

    g = np.asarray(gray)
    if g.ndim != 2 or g.dtype != np.uint8:
        raise ValueError("expected a 2-D uint8 grayscale image")
    im = Image.fromarray(np.ascontiguousarray(g), mode="L").convert("RGB")
    return proc(images=im, return_tensors="pt")["pixel_values"][0]


def check_raddino_bit_identity(paths: Sequence, directory=None) -> Dict[str, object]:
    """Array path (``load_stored_gray`` -> :func:`raddino_array_tensor`) vs the Exp 2b cache path
    (``encoders_2b.build_raddino_transform``) on the given stored JPEGs; bit equality required."""
    import torch

    from .encoders_2b import RADDINO_DIR, build_raddino_transform

    d = directory or RADDINO_DIR
    proc = raddino_processor(d)
    ref = build_raddino_transform(d)
    n_equal, max_abs = 0, 0.0
    for p in paths:
        a = raddino_array_tensor(pt.load_stored_gray(p), proc)
        b = ref(p)
        if a.shape == b.shape and torch.equal(a, b):
            n_equal += 1
        else:
            max_abs = max(max_abs, float((a - b).abs().max()) if a.shape == b.shape else float("inf"))
    return {"n": len(paths), "bit_identical": n_equal, "max_abs_diff": max_abs, "ok": n_equal == len(paths) > 0}


# ------------------------------------------------------------------ A-2b-SEEDS (seeds 20261016 / 20261017)
def _apply_seed_override() -> None:
    """``XRB_ARME_SEED=<s>`` runs the unchanged arm-E recipe for G-ENC / L* seed s (amendment A-2b-SEEDS step 8):
    seed-s checkpoints at their A13 choice (``seeds/TEST_FREEZE_SEED<s>.json``), seed-s C2-lab labels, seed-s
    draws, the seed-s Exp 2b C0 outputs. The arm-E caches and classifier outputs (all three seeds) are shared.
    Accesses are logged with model ids ``armE-seed<s>:*`` and a seed-specific reason prefix, so the seed-20261015
    arm-E access count is unchanged. Unset: nothing here runs."""
    import os

    s = os.environ.get("XRB_ARME_SEED")
    if not s:
        return
    s = int(s)
    if s not in (20261016, 20261017):
        raise ValueError(f"XRB_ARME_SEED={s} is not an amendment seed")
    g = globals()
    fz_path = E2B / "seeds" / f"TEST_FREEZE_SEED{s}.json"
    fz = json.loads(fz_path.read_text())
    ck = {GENC: fz["systems"]["G-ENC"]["checkpoint"], LSTAR: fz["systems"]["G3-C2lab"]["checkpoint"]}
    params = E2 / "runs" / f"c2_convnext_tiny_224_seed{s}" / "params_val.json"
    from .run_records import sha256_file

    psha = sha256_file(params)
    seed_test = E2B / "runs" / "test_seeds" / f"seed{s}"
    g.update({
        "SEED": s, "SEEDS_E": (s,), "TEST_FREEZE_2B": fz_path, "CHECKPOINT": ck,
        "SHA_PREFIX": {GENC: fz["systems"]["G-ENC"]["sha256"][:8], LSTAR: fz["systems"]["G3-C2lab"]["sha256"][:8]},
        "C2_PARAMS_SHA_PREFIX": psha[:8],
        "C2LAB_DIR": {"val": E2B / "runs" / f"c2lab_labels_seed{s}", "test": seed_test / "c2lab_labels_test"},
        "RUN_DIR": {GENC: E2B / "runs" / "step2" / f"G-ENC_seed{s}", LSTAR: E2B / "runs" / "step2" / f"G3-C2lab_seed{s}"},
        "C0_NAME": {("val", GENC): f"G-ENC_seed{s}_valsel_{ck[GENC]}", ("val", LSTAR): f"G3-C2lab_seed{s}_valsel_{ck[LSTAR]}",
                    ("test", GENC): f"G-ENC_seed{s}_test_{ck[GENC]}", ("test", LSTAR): f"G3-C2lab_seed{s}_test_{ck[LSTAR]}"},
        "C0_DIRS": {"val": C0_DIRS["val"], "test": (seed_test / "generations", seed_test / "chexbert")},
        "ACCESS_PREFIX": f"armE-seed{s}:", "PLANNED_TEST_ACCESSES_E": 3,
    })
    _base_frozen = frozen_systems

    def frozen_systems_seed(path: Path = fz_path) -> Dict[str, Dict[str, str]]:
        rec = json.loads(Path(path).read_text())
        rec = {**rec, "labels": {**rec["labels"], "params": {"path": str(params.relative_to(REPO_ROOT)), "sha256": psha}}}
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".json") as tmp:
            tmp.write(json.dumps(rec))
            tmp.flush()
            return _base_frozen(Path(tmp.name))

    def test_access_plan_seed() -> List[Dict[str, str]]:
        return [{"n": "1", "kind": "generation", "model": f"armE-seed{s}:G-ENC", "seed": str(s),
                 "what": "all G-ENC test conditions of the seed-s arm-E manifest (Exp 2b engine)"},
                {"n": "2", "kind": "generation", "model": f"armE-seed{s}:L*", "seed": str(s),
                 "what": "all L* test conditions of the seed-s arm-E manifest (Exp 2 engine)"},
                {"n": "3", "kind": "evaluation", "model": f"armE-seed{s}:metrics", "seed": "all",
                 "what": "run_experiment3_arm_e.py metrics --split test (seed s)"}]

    g["frozen_systems"], g["test_access_plan_e"] = frozen_systems_seed, test_access_plan_seed


_apply_seed_override()
