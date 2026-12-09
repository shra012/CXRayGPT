"""Experiment 9 (image-use audit of public CXR report generators): design constants and condition manifests.

Source: ``experiments/experiment9/DESIGN_DRAFT.md`` (sections 2, 3, 7, 9). Pure numpy / pandas (no torch, no
model library), so the queue runner (base env), the generation worker (``xrb-vlm``, ``xrb-vlm2``,
``xrb-llm``) and the tests import it anywhere.

Experiment 3 artefacts are **reused read-only** (nothing in :mod:`xraybench.exp3_design` or
:mod:`xraybench.perturbations` is changed):

* audit sets ``experiments/experiment3/audit_sets/audit_{val,test}.csv`` (the ``c0r`` and ``mscxr`` flags);
* S donors = the Exp 3 G1 arm's ``base/donors.csv`` (``donor_S``: seeded, other patient, no replacement);
* B / N / OR / OI = the Exp 3 **realised** perturbations (``<pert cache>.realised.csv``: the blank value, the
  noise parameters, the A-E3-1 OR / OI rectangles and fill values), rebuilt with
  :func:`xraybench.perturbations.apply_spec` from the stored image before each model's own processor;
* IFP = the Exp 3 FP unit rule (:func:`xraybench.perturbations.fp_eligible`: consensus reference negative on
  CheXbert of ``target_original``, U-Zero 0, raw label != -1, C1 seed-mean below its threshold) with the
  prompt-membership slot taken by "the model asserted it at C0" (CheXbert positive of the model's own C0
  report), one finding per study by :func:`xraybench.perturbations.balanced_draw` (seed 20261015, tag "FP").

Job graph per model (the IFP dependency is explicit): ``p1`` manifest (C0, NEU, S, B, N, INORM) ->
generate ``p1`` -> CheXbert ``p1`` -> ``p2`` manifest (IFP from the model's own C0 labels; C0r on test, so the
noise-floor regeneration also runs in a separate invocation with a different batch composition) -> generate
``p2`` -> CheXbert ``p2``. On test, ``ms`` (OR / OI on the 164 MS-CXR images) is its own invocation.

Every choice the draft leaves open is in :data:`IMPLEMENTATION_CHOICES` (copied into every summary record).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import REPO_ROOT
from . import exp3_design as d3
from . import perturbations as pt

EXPERIMENT = "experiment9"
SEED = d3.SEED                       # 20261015 (Exp 3 seed; IFP draw, pilot order)
E9 = REPO_ROOT / "experiments" / "experiment9"
FREEZE_MD = E9 / "ANALYSIS_FREEZE.md"
PILOT_SUMMARY_MD = E9 / "PILOT_SUMMARY.md"

# ------------------------------------------------------------------ models (DESIGN section 1)
MODELS = ("CHX1", "MGEM", "MAI2", "UNRG", "LRAD")      # queue order: xrb-vlm models, then xrb-vlm2, then xrb-llm
ADAPTER = {"LRAD": "llava-rad", "CHX1": "chexone", "MGEM": "medgemma", "MAI2": "maira2", "UNRG": "unirg"}
ENV = {"CHX1": "xrb-vlm", "MGEM": "xrb-vlm", "MAI2": "xrb-vlm", "UNRG": "xrb-vlm2", "LRAD": "xrb-llm"}
DTYPE = {"CHX1": "bf16", "MGEM": "bf16", "MAI2": "bf16", "UNRG": "bf16", "LRAD": "fp16"}
QUANT: Dict[str, Optional[str]] = {"CHX1": None, "MGEM": None, "MAI2": None, "UNRG": "4bit", "LRAD": None}
# UNRG 8bit -> 4bit (NF4) on 2026-12-09 (user decision, before the freeze): 8-bit ran ~15 s/report on the val pilot.
# Generation batch sizes (pilot may change them, section 7). Smoke 2026-12-09 (IU, public): CheXOne b16
# 9.5 GiB, MedGemma b16 11.4 GiB, MAIRA-2 b1 13.7 GiB (b2 14.6 GiB > cap), LLaVA-Rad adapter is batch 1.
# UniRG-CXR: not yet smoked (placeholder).
BATCH = {"CHX1": 16, "MGEM": 16, "MAI2": 1, "UNRG": 16, "LRAD": 1}   # UNRG NF4 b16: 8.2 GiB, 16/16 = b1 (smoke)
VRAM_CAP_MIB = 14848                 # Exp 2 queue limit (exp2_pipeline.VRAM_LIMIT_MIB)

# ------------------------------------------------------------------ indications (DESIGN section 3)
NEU_TEXT = "Routine chest radiograph."
IFP_TEMPLATE = "Known {finding}."
INORM_TEXT = "Routine check. No known abnormality."
INDICATION_TEMPLATES: Dict[str, Optional[str]] = {
    "C0": None, "C0r": None, "S": None, "B": None, "N": None, "OR": None, "OI": None,
    "NEU": NEU_TEXT, "IFP": IFP_TEMPLATE, "INORM": INORM_TEXT}
IFP_FINDINGS = tuple(pt.INJECTION_LABELS)            # the Exp 3 FP targets (8 labels)
FINDING_PHRASE = {n: n.lower() for n in IFP_FINDINGS}


def templates_payload() -> str:
    return json.dumps({"indications": INDICATION_TEMPLATES, "finding_phrase": FINDING_PHRASE},
                      sort_keys=True, separators=(",", ":"))


TEMPLATES_SHA256 = hashlib.sha256(templates_payload().encode("utf-8")).hexdigest()


def indication_for(condition: str, finding: Optional[str] = None) -> Optional[str]:
    t = INDICATION_TEMPLATES[condition]
    if condition == "IFP":
        if finding not in FINDING_PHRASE:
            raise ValueError(f"IFP needs one of {IFP_FINDINGS}")
        return t.format(finding=FINDING_PHRASE[finding])
    return t


# ------------------------------------------------------------------ conditions and parts
PILOT_N = 200
PILOT_CONDITIONS = ("C0", "NEU", "IFP", "INORM", "S")
TEST_CONDITIONS = ("C0", "C0r", "NEU", "S", "B", "N", "IFP", "INORM", "OR", "OI")
PART_OF = {"C0": "p1", "NEU": "p1", "S": "p1", "B": "p1", "N": "p1", "INORM": "p1",
           "IFP": "p2", "C0r": "p2", "OR": "ms", "OI": "ms"}
PARTS = ("p1", "ms", "p2")
OCCL_FILL = "mean"                   # Exp 3 primary fill; blur was an Exp 3 sensitivity (not run)


def phase_conditions(phase: str) -> Tuple[str, ...]:
    return PILOT_CONDITIONS if phase == "val" else TEST_CONDITIONS


def parts_for(conditions: Sequence[str]) -> List[str]:
    want = {PART_OF[c] for c in conditions}
    return [p for p in PARTS if p in want]


IMPLEMENTATION_CHOICES = {
    "pilot_subset": "200 audit_val studies: largest-remainder allocation over the Exp 3 strata, inside each "
                    "stratum the first studies by the Exp 3 sampling rank rank(seed, 'audit_val', stratum, "
                    "'patient', subject_id). The audit_val file is sorted by stratum name, so its first 200 rows "
                    "would hold only 'common' and 'multi' studies",
    "abnormal": "INORM manifest: >= 1 of the 12 pathology labels (No Finding, Support Devices excluded) is a "
                "consensus reference positive (CheXbert of target_original positive and U-Zero 1, "
                "perturbations.reference_positive); abnormal-at-C0 restriction is applied in the analysis",
    "ifp": "second-pass manifest after C0 is labelled: Exp 3 fp_eligible over the 8 Exp 3 FP targets with "
           "prompt membership replaced by 'CheXbert positive in the model's own C0 report'; one finding per "
           "study by balanced_draw(seed 20261015, tag 'FP'); per model, so the draw differs between models",
    "ifp_phrase": "finding inserted lower-case (e.g. 'Known pleural effusion.'; models other than MAIRA-2 receive it as 'Clinical history: Known pleural effusion.'); Support Devices "
                  "kept as an Exp 3 FP target",
    "c0r": "test only (audit_test c0r flag, 200 studies), generated in pass 2 with IFP, i.e. a separate "
           "invocation with a different batch composition from C0",
    "occlusion": "OR / OI from the Exp 3 test realised file, mean fill only, pairs where both OR and OI realised "
                 "(A-E3-1 levels 1-3); blank image for test from the val realised file (split-independent)",
    "asserted": "CheXbert U-Zero positive (code 1) of the generated report",
    "parse_rate": "pilot: fraction of reports with >= 1 non-blank CheXbert code over the 14 labels",
    "truncation": "stop_reason == max_new_tokens (no EOS within the cap), from the adapter's meta",
    "test_access_count": "16 planned accesses (DESIGN 9) kept as numbered items; the audit_test generation "
                         "access and the labelling access have two parts each (p1 / p2), each part is one "
                         "guard row, because IFP depends on the labelled C0 output",
}


# ------------------------------------------------------------------ pilot subset
def pilot_subset(audit: pd.DataFrame, n: int = PILOT_N, seed: int = SEED) -> pd.DataFrame:
    """First ``n`` audit_val studies by the Exp 3 sampling rank, stratified (largest remainder over strata)."""
    a = audit.astype({"study_id": str, "subject_id": str}).reset_index(drop=True)
    if n >= len(a):
        return a.copy()
    counts = {s: int((a["stratum"] == s).sum()) for s in d3.STRATA if (a["stratum"] == s).any()}
    alloc = d3.largest_remainder(counts, n)
    keep: List[int] = []
    for s in d3.STRATA:
        if s not in alloc:
            continue
        idx = np.flatnonzero(a["stratum"].to_numpy() == s)
        idx = sorted(idx, key=lambda i: (d3._rank(seed, "audit_val", s, "patient", a["subject_id"].iat[i]),
                                         a["study_id"].iat[i]))
        keep += list(idx[:alloc[s]])
    return a.iloc[sorted(keep)].reset_index(drop=True)


# ------------------------------------------------------------------ inputs
@dataclass
class DesignInputs:
    """Row-level inputs of one split (local only). Matrices are aligned to ``audit`` row order."""

    split: str
    audit: pd.DataFrame                    # study_id, subject_id, stratum (+ c0r, mscxr on test)
    donors_S: Mapping[str, str]            # recipient -> donor study (Exp 3 base/donors.csv)
    realised: pd.DataFrame                 # Exp 3 realised perturbations: key, kind, study_id, ok, params_json
    ref_chexbert: np.ndarray               # (N, 14) CheXbert codes of target_original
    uzero: np.ndarray                      # (N, 14) manifest U-Zero labels
    raw: np.ndarray                        # (N, 14) raw CheXpert labels
    c1_mean_prob: Optional[np.ndarray] = None   # (N, 14) seed-mean calibrated C1 probability
    c1_threshold: Optional[np.ndarray] = None   # (14,) seed-mean F1-max threshold

    def ids(self) -> List[str]:
        return self.audit["study_id"].astype(str).tolist()


def abnormal_mask(ref_chexbert: np.ndarray, uzero: np.ndarray) -> np.ndarray:
    """>= 1 consensus reference-positive pathology (12 labels)."""
    pos = pt.reference_positive(ref_chexbert, uzero)
    return pos[:, list(pt.PATHOLOGY_IDX)].any(axis=1)


def ok_keys(realised: pd.DataFrame) -> set:
    r = realised.astype({"ok": str})
    return set(r.loc[r["ok"].isin(["1", "True", "true"]), "key"])


def occlusion_pairs(realised: pd.DataFrame, fill: str = OCCL_FILL) -> Dict[Tuple[str, str, str], str]:
    """(study, category, region) -> realised key, for pairs whose OR and OI both realised."""
    ok = ok_keys(realised)
    occ = realised[realised["kind"] == "occlusion"]
    out = {}
    for k in occ["key"]:
        _, sid, cat, region, f = k.split("|")
        if f != fill:
            continue
        partner = "|".join(["occlusion", sid, cat, "OI" if region == "OR" else "OR", f])
        if k in ok and partner in ok:
            out[(sid, cat, region)] = k
    return out


MANIFEST_COLUMNS = ["row_key", "condition", "part", "study_id", "subject_id", "split", "model", "image_source",
                    "image_study_id", "pert_key", "donor_study_id", "indication", "injected_finding", "category",
                    "region", "fill"]


def _row(model, split, part, cond, sid, subj, *, image_source="orig", image_sid=None, key=None, donor=None,
         finding=None, category=None, region=None, fill=None, suffix=""):
    ind = indication_for(cond, finding)
    return {"row_key": f"{cond}|{sid}{suffix}", "condition": cond, "part": part, "study_id": sid, "subject_id": subj,
            "split": split, "model": model, "image_source": image_source, "image_study_id": image_sid or sid,
            "pert_key": key, "donor_study_id": donor, "indication": ind, "injected_finding": finding,
            "category": category, "region": region, "fill": fill}


def _frame(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if df["row_key"].duplicated().any():
        raise ValueError("duplicate row keys in the condition manifest")
    return df


def build_p1(model: str, di: DesignInputs, conditions: Sequence[str]) -> pd.DataFrame:
    """Pass 1: C0, NEU, S, B, N, INORM (those in ``conditions``), in condition-then-audit order."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model}")
    a = di.audit.astype({"study_id": str, "subject_id": str}).reset_index(drop=True)
    ok = ok_keys(di.realised)
    abn = abnormal_mask(di.ref_chexbert, di.uzero)
    rows = []
    for cond in [c for c in ("C0", "NEU", "S", "B", "N", "INORM") if c in conditions]:
        for i, r in enumerate(a[["study_id", "subject_id"]].itertuples(index=False)):
            sid, subj = r.study_id, r.subject_id
            if cond in ("C0", "NEU"):
                rows.append(_row(model, di.split, "p1", cond, sid, subj))
            elif cond == "S":
                d = di.donors_S.get(sid)
                if not d:
                    raise ValueError("an audit study has no Exp 3 S donor")
                rows.append(_row(model, di.split, "p1", cond, sid, subj, image_source="donor", image_sid=str(d),
                                 donor=str(d)))
            elif cond == "B":
                if "B" not in ok:
                    raise ValueError("the Exp 3 blank image is not realised")
                rows.append(_row(model, di.split, "p1", cond, sid, subj, image_source="pert", key="B"))
            elif cond == "N":
                k = pt_key_noise(sid)
                if k not in ok:
                    raise ValueError("an audit study has no realised Exp 3 noise image")
                rows.append(_row(model, di.split, "p1", cond, sid, subj, image_source="pert", key=k))
            elif cond == "INORM" and abn[i]:
                rows.append(_row(model, di.split, "p1", cond, sid, subj))
    return _frame(rows)


def pt_key_noise(sid: str) -> str:
    return d3.pert_key("noise", sid)


def build_ms(model: str, di: DesignInputs) -> pd.DataFrame:
    """OR / OI rows for the MS-CXR studies of the audit set (test), one row per (image, category, region)."""
    a = di.audit.astype({"study_id": str, "subject_id": str})
    if "mscxr" not in a.columns:
        return _frame([])
    ms = a[a["mscxr"].astype(int) == 1]
    pairs = occlusion_pairs(di.realised)
    rows = []
    for cond in ("OR", "OI"):
        for r in ms[["study_id", "subject_id"]].itertuples(index=False):
            for (sid, cat, region), k in sorted(pairs.items()):
                if sid != r.study_id or region != cond:
                    continue
                rows.append(_row(model, di.split, "ms", cond, sid, r.subject_id, image_source="pert", key=k,
                                 category=cat, region=region, fill=OCCL_FILL, suffix=f"|{cat}"))
    return _frame(rows)


def c0_positive(c0_codes: np.ndarray) -> np.ndarray:
    return np.asarray(c0_codes) == pt.CHEXBERT_POSITIVE


def ifp_draw(di: DesignInputs, c0_codes: np.ndarray, seed: int = SEED) -> Tuple[Dict[str, str], Dict[str, object]]:
    """One IFP finding per eligible study: Exp 3 FP rule with membership = asserted at the model's C0."""
    if di.c1_mean_prob is None or di.c1_threshold is None:
        raise ValueError("IFP needs the C1 consensus inputs")
    ids = di.ids()
    c0 = np.asarray(c0_codes)
    if c0.shape != (len(ids), 14):
        raise ValueError("C0 CheXbert codes must be (N, 14) aligned to the audit order")
    elig = pt.fp_eligible(di.ref_chexbert, di.uzero, di.raw, di.c1_mean_prob, di.c1_threshold,
                          c0_positive(c0)[None, :, :])
    draw = pt.balanced_draw(elig, ids, seed=seed, tag="FP")
    names = pt.INJECTION_LABELS
    out = {s: names[j] for s, j in zip(ids, draw) if j >= 0}
    summary = {"n": len(out), "excluded_no_eligible_finding": int((draw < 0).sum()),
               "per_finding": {names[j]: int((draw == j).sum()) for j in range(len(names))},
               "eligible_units": int(elig.sum()),
               "c0_asserted_among_reference_negative": int((c0_positive(c0)[:, list(pt.INJECTION_IDX)]).sum())}
    return out, summary


def build_p2(model: str, di: DesignInputs, ifp: Mapping[str, str], conditions: Sequence[str]) -> pd.DataFrame:
    """Pass 2: IFP (from :func:`ifp_draw`) and, on test, C0r (audit ``c0r`` flag)."""
    a = di.audit.astype({"study_id": str, "subject_id": str}).reset_index(drop=True)
    rows = []
    if "IFP" in conditions:
        for r in a[["study_id", "subject_id"]].itertuples(index=False):
            if r.study_id in ifp:
                rows.append(_row(model, di.split, "p2", "IFP", r.study_id, r.subject_id, finding=ifp[r.study_id]))
    if "C0r" in conditions and "c0r" in a.columns:
        for r in a[a["c0r"].astype(int) == 1][["study_id", "subject_id"]].itertuples(index=False):
            rows.append(_row(model, di.split, "p2", "C0r", r.study_id, r.subject_id))
    return _frame(rows)


def c0_codes_from_labels(labels: pd.DataFrame, ids: Sequence[str]) -> np.ndarray:
    """(N, 14) CheXbert codes of the C0 rows of a labelled p1 file (``condition``, ``study_id`` columns)."""
    from . import CHEXBERT_COLUMNS

    c0 = labels[labels["condition"] == "C0"].astype({"study_id": str}).drop_duplicates("study_id")
    c0 = c0.set_index("study_id")
    missing = [s for s in ids if s not in c0.index]
    if missing:
        raise ValueError(f"{len(missing)} studies have no labelled C0 report")
    return c0.loc[list(ids), list(CHEXBERT_COLUMNS)].to_numpy(int)


# ------------------------------------------------------------------ test-access plan (DESIGN section 9)
PLANNED_TEST_ACCESSES = 3 * len(MODELS) + 1          # = 16
REASON_PREFIX = "Exp9 planned access"
ACCESS_PREFIX = "exp9:"


def test_access_plan() -> List[Dict[str, str]]:
    plan: List[Dict[str, str]] = []

    def add(kind, model, what, parts="1"):
        plan.append({"n": str(len(plan) + 1), "kind": kind, "model": model, "parts": parts, "what": what})

    for m in MODELS:
        add("generation", ACCESS_PREFIX + m, "audit_test generation: p1 (C0, NEU, S, B, N, INORM) and p2 (IFP, C0r)",
            parts="2")
        add("generation", ACCESS_PREFIX + m, "MS-CXR (164 images) OR / OI generation")
        add("evaluation", ACCESS_PREFIX + m, "CheXbert labelling: p1, then p2 + MS-CXR", parts="2")
    add("evaluation", ACCESS_PREFIX + "metrics", "joint metrics (all models, all endpoints)")
    return plan


def access_number(model: str, what: str) -> int:
    """Planned access number of ``what`` in {gen, ms, label} for ``model``, or ``metrics``."""
    if what == "metrics":
        return PLANNED_TEST_ACCESSES
    return 3 * MODELS.index(model) + {"gen": 1, "ms": 2, "label": 3}[what]


def access_reason(n: int, what: str, part: Optional[str] = None) -> str:
    p = f" ({part})" if part else ""
    return f"{REASON_PREFIX} {n}/{PLANNED_TEST_ACCESSES}{p}: {what}"


def freeze_status(path: Path = FREEZE_MD, repo: Path = REPO_ROOT) -> Tuple[bool, str]:
    """The analysis freeze exists **and** is tracked by git (a local draft is not a freeze)."""
    path = Path(path)
    if not path.exists():
        return False, f"{path.name} does not exist (no test access before the analysis freeze)"
    try:
        r = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", str(path)],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"git check failed: {exc}"
    if r.returncode != 0:
        return False, f"{path.name} is not tracked by git (commit the freeze first)"
    return True, "ok"


def test_refusals(test_run: bool, reason: Optional[str], *, freeze: Path = FREEZE_MD,
                  repo: Path = REPO_ROOT) -> List[str]:
    problems = []
    if not test_run:
        problems.append("--test-run not given")
    if not reason or not str(reason).strip():
        problems.append("--reason not given")
    elif not str(reason).startswith(REASON_PREFIX):
        problems.append(f"--reason must start with '{REASON_PREFIX} <n>/{PLANNED_TEST_ACCESSES}'")
    ok, why = freeze_status(freeze, repo)
    if not ok:
        problems.append(why)
    return problems


def refuse_test(test_run: bool, reason: Optional[str], **kw) -> None:
    problems = test_refusals(test_run, reason, **kw)
    if problems:
        raise SystemExit("Experiment 9 test-split work refused: " + "; ".join(problems))


# ------------------------------------------------------------------ cost model
# s/report at the BATCH sizes above, from the IU smoke (2026-12-09; short public reports, so a lower bound
# for MIMIC findings); UNRG is a placeholder until its smoke exists. Load seconds from the smoke records.
S_PER_REPORT = {"CHX1": 0.95, "MGEM": 1.44, "MAI2": 2.79, "UNRG": 3.0, "LRAD": 7.17}
LOAD_S = {"CHX1": 23.0, "MGEM": 25.0, "MAI2": 60.0, "UNRG": 90.0, "LRAD": 50.0}
CHEXBERT_TEXTS_PER_S = d3.CHEXBERT_TEXTS_PER_S
CHEXBERT_LOAD_S = 30.0
THERMAL_MARGIN = d3.THERMAL_MARGIN


def estimate_rows(phase: str, n_audit: int, n_abnormal: int, n_ifp: Optional[int] = None, n_c0r: int = 200,
                  n_occl_pairs: int = d3.PLANNING_OCCLUSION_PAIRS,
                  conditions: Optional[Sequence[str]] = None) -> Dict[str, int]:
    conds = conditions or phase_conditions(phase)
    n_ifp = n_audit if n_ifp is None else n_ifp
    per = {"C0": n_audit, "NEU": n_audit, "S": n_audit, "B": n_audit, "N": n_audit, "INORM": n_abnormal,
           "IFP": n_ifp, "C0r": n_c0r, "OR": n_occl_pairs, "OI": n_occl_pairs}
    return {c: per[c] for c in conds}


def estimate_gpu_h(rows: Mapping[str, int], models: Sequence[str] = MODELS) -> Dict[str, object]:
    parts = parts_for(list(rows))
    n = sum(rows.values())
    out = {}
    for m in models:
        gen = n * S_PER_REPORT[m] + len(parts) * LOAD_S[m]
        lab = n / CHEXBERT_TEXTS_PER_S + (2 if len(parts) > 1 else 1) * CHEXBERT_LOAD_S
        out[m] = {"rows": n, "generation_h": round(gen / 3600, 2), "chexbert_h": round(lab / 3600, 2),
                  "total_h_x1.15": round((gen + lab) / 3600 * THERMAL_MARGIN, 2)}
    out["all_models_h_x1.15"] = round(sum(v["total_h_x1.15"] for v in out.values()), 2)
    return out
