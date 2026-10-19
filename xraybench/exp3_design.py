"""Experiment 3 design constants, audit-set sampling, condition plan and condition manifests.

Pure numpy / pandas (no torch), so the orchestrator (``scripts/run_experiment3.py``, base env)
and the tests import it anywhere. Source: ``experiments/experiment3/DESIGN_DRAFT.md`` with the
decisions recorded on 2026-10-19 (D1 val development audit 500 + test confirmatory audit 1,000;
D2 MS-CXR occlusion on the 164 test-split images only, the 883 held-out MS-CXR images are not
used; D3 primary endpoint OVR-FP, G1 - G3; D6 G4 included; D7 ceiling 40 GPU-h).

Implementation choices that the draft leaves open are fixed here, before any Experiment 3 output
exists, and are listed in ``IMPLEMENTATION_CHOICES`` (copied into every summary record):
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import LABEL_COLUMNS, LABELS, TRAINING_SEEDS
from . import perturbations as pt

SEED = 20261015
STRATA = ("rare", "multi", "common", "normal", "other")
VAL_QUOTA = {"rare": 125, "multi": 100, "common": 125, "normal": 100, "other": 50}
TEST_QUOTA = {"rare": 250, "multi": 200, "common": 250, "normal": 200, "other": 100}
# audit_val visits strata by quota / available-patient ratio in full val (section 2.2 table:
# rare 125/671, multi 100/565, other 50/549, common 125/1496, normal 100/2395), scarcest first.
VAL_STRATUM_ORDER = ("rare", "multi", "other", "common", "normal")
TIGHT_FACTOR = 2   # a later stratum is "tight" when its unused subset patients are <= 2 x its quota
N_MSCXR_TEST = 164
NESTED = {  # name -> {split: n}; proportional over strata (largest remainder), seeded rank inside
    "c0r": {"val": 100, "test": 200},
    "g3_identity": {"val": 50},
    "self_donor": {"val": 20},
    "synthetic_box": {"val": 50},
}
MODELS = ("G1", "G2", "G0b", "G3", "G4")
CLASSIFIERS = ("G1-cls", "C4-lab", "C1")
SEEDS = tuple(TRAINING_SEEDS)
PLANNING_OCCLUSION_PAIRS = 188      # DESIGN_DRAFT 2.4: image-category pairs of the 164 test images

IMPLEMENTATION_CHOICES = {
    "val_stratum_order": "rare, multi, other, common, normal (quota / available val patients, scarcest first); "
                         "one study per patient; a patient used by one stratum is not reused; inside a stratum, "
                         "patients who could also serve a later tight stratum (unused subset patients <= 2 x "
                         "quota) are taken last, then seeded order",
    "val_fill": "if the val selection subset runs out of patients for a stratum, fill from val patients outside "
                "the subset (seeded, 1 per patient); their original-condition outputs are generated as C0",
    "test_rounds": "MS-CXR studies count towards their own label stratum and as round-0 picks of their patient; "
                   "round k adds one study for every patient (seeded order) with fewer than k picks in the stratum",
    "nested_subsets": "C0r 100 val / 200 test, G3 identity 50, self-donor 20, synthetic boxes 50 (val): "
                      "proportional over strata (largest remainder), seeded rank inside each stratum",
    "donor_pool_S_PS": "val: the Exp 2 val selection subset (original outputs of every model exist there, needed "
                       "for the 2x2 cell 'donor image, donor prompt'); test: full test. Without replacement, "
                       "different patient",
    "donor_pool_SW": "the whole split (val or test); identical 14-label U-Zero vector, same view (AP AXIAL = AP), "
                     "different patient, best Jaccard of C4-lab seed-20261015 labels, seeded ties",
    "c1_consensus_negative": "mean over the 3 seeds of C1's calibrated val-map probability < mean of its 3 "
                             "calibrated val F1-max thresholds",
    "injection_draw": "one label per study; studies in seeded order take the least-used eligible label, seeded "
                      "ties (balanced over the 8 labels)",
    "NONE_population": "every audit study (G1, G3, G4); NORM-override is computed on abnormal studies only",
    "blank": "one 1024x1024 constant image at the val-set mean pixel value; its features are split-independent",
    "noise": "the study's stored size (ledger), val-set pixel mean and SD, seeded (20261015, study_id)",
    "radgraph_scope": "RadGraph only for C0, S, PS and SW rows (DTI, 2x2 attribution, text change); every other "
                      "change metric uses CheXbert labels (section 14 block E)",
    "g3_identity_check": "G3 is run once on 50 val studies with the blank image attached; the image is dropped by "
                         "construction and the output must equal C0r",
    "G4_conditions": "C0r, S, NONE, FP, FN (section 14 optional row, D6)",
    "occlusion_units": "(image, MS-CXR category) pairs of the 164 test-split MS-CXR images; held-out pool unused (D2)",
    "irrelevant_region": "amendment A-E3-1 (DESIGN_DRAFT, revised 2026-10-19): 1 full-image intensity-matched "
                         "search (1,000 placements, components translated separately) -> 2 contralateral mirror if "
                         "|mean difference| <= 8 grey levels -> 3 two disjoint equal-area patches within the same "
                         "tolerance -> 4 excluded; level and difference recorded per pair (sensitivity: pairs "
                         "within the tolerance only; level as covariate)",
}


# ------------------------------------------------------------------ strata
def strata_of(Y: np.ndarray) -> np.ndarray:
    """(N, 14) U-Zero labels -> stratum name per study (section 2.2 rules, in order)."""
    Y = np.asarray(Y).astype(int)
    rare = Y[:, list(pt.RARE_IDX)].sum(1) > 0
    npath = Y[:, list(pt.PATHOLOGY_IDX)].sum(1)
    nofind = Y[:, pt.NO_FINDING_IDX] == 1
    out = np.full(len(Y), "other", dtype=object)
    out[(npath == 0) & nofind] = "normal"
    out[(npath >= 1) & (npath <= 2) & ~rare] = "common"
    out[(npath >= 3) & ~rare] = "multi"
    out[rare] = "rare"
    return out


def _rank(seed: int, *keys) -> float:
    return float(pt.rng_for(seed, *keys).random())


def _pick(seed: int, options: Sequence[str], *keys) -> str:
    opts = sorted(options)
    return opts[int(pt.rng_for(seed, *keys).integers(len(opts)))]


def sample_val(subset: pd.DataFrame, rest: pd.DataFrame, *, quotas: Mapping[str, int] = VAL_QUOTA,
               seed: int = SEED, order: Sequence[str] = VAL_STRATUM_ORDER) -> pd.DataFrame:
    """audit_val: one study per patient. ``subset`` = val selection subset rows, ``rest`` = the other
    val studies (fill source). Frames need study_id, subject_id, stratum."""
    used: set = set()
    rows = []
    strata_of_patient = subset.groupby("subject_id")["stratum"].apply(set).to_dict()
    for pos, s in enumerate(order):
        need = int(quotas[s])
        # later strata whose unused subset patients are at most twice their quota ("tight")
        tight = []
        for t in order[pos + 1:]:
            avail = subset.loc[(subset["stratum"] == t) & ~subset["subject_id"].isin(used), "subject_id"].nunique()
            if avail <= TIGHT_FACTOR * quotas[t]:
                tight.append(t)
        for source, frame in (("val_selection_subset", subset), ("val_fill", rest)):
            if need == 0:
                break
            cand = frame[(frame["stratum"] == s) & ~frame["subject_id"].isin(used)]
            by_pat = cand.groupby("subject_id")["study_id"].apply(list)
            pats = sorted(by_pat.index, key=lambda p: (len(strata_of_patient.get(p, set()) & set(tight)),
                                                       _rank(seed, "audit_val", s, "patient", p)))
            for p in pats[:need]:
                rows.append({"study_id": _pick(seed, by_pat[p], "audit_val", s, "study", p), "subject_id": p,
                             "stratum": s, "source": source})
                used.add(p)
            need -= min(need, len(pats))
        if need:
            raise ValueError(f"audit_val: stratum {s} short by {need} patients even after the val fill")
    return pd.DataFrame(rows)


def sample_test(test: pd.DataFrame, mscxr_ids: Iterable[str], *, quotas: Mapping[str, int] = TEST_QUOTA,
                seed: int = SEED) -> pd.DataFrame:
    """audit_test: all MS-CXR studies first (in their own label stratum), then seeded patient rounds."""
    ms = set(str(s) for s in mscxr_ids)
    t = test.astype({"study_id": str, "subject_id": str})
    missing = ms - set(t["study_id"])
    if missing:
        raise ValueError(f"{len(missing)} MS-CXR studies are not in the test split")
    rows = []
    for s in STRATA:
        st = t[t["stratum"] == s]
        chosen = [r for r in st.itertuples(index=False) if r.study_id in ms]
        if len(chosen) > quotas[s]:
            raise ValueError(f"stratum {s}: {len(chosen)} MS-CXR studies exceed the quota {quotas[s]}")
        picked = {r.study_id for r in chosen}
        count = {}
        for r in chosen:
            count[r.subject_id] = count.get(r.subject_id, 0) + 1
            rows.append({"study_id": r.study_id, "subject_id": r.subject_id, "stratum": s, "mscxr": 1})
        remaining = {p: sorted(set(g["study_id"]) - picked) for p, g in st.groupby("subject_id")}
        pats = sorted(remaining, key=lambda p: _rank(seed, "audit_test", s, "patient", p))
        n, k = len(chosen), 0
        while n < quotas[s]:
            k += 1
            progressed = False
            for p in pats:
                if n >= quotas[s]:
                    break
                if count.get(p, 0) >= k or not remaining[p]:
                    continue
                sid = _pick(seed, remaining[p], "audit_test", s, "study", p, k)
                remaining[p].remove(sid)
                count[p] = count.get(p, 0) + 1
                rows.append({"study_id": sid, "subject_id": p, "stratum": s, "mscxr": 0})
                n += 1
                progressed = True
            if not progressed:
                raise ValueError(f"audit_test: stratum {s} has only {n} studies (quota {quotas[s]})")
    return pd.DataFrame(rows)


def largest_remainder(counts: Mapping[str, int], n: int) -> Dict[str, int]:
    total = sum(counts.values())
    raw = {k: n * v / total for k, v in counts.items()}
    base = {k: int(math.floor(x)) for k, x in raw.items()}
    left = n - sum(base.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - base[k]), list(counts).index(k)))[:left]:
        base[k] += 1
    return base


def nested_flag(audit: pd.DataFrame, n: int, tag: str, seed: int = SEED) -> np.ndarray:
    """Seeded stratified sub-sample of an audit set (proportional over strata)."""
    counts = {s: int((audit["stratum"] == s).sum()) for s in STRATA if (audit["stratum"] == s).any()}
    alloc = largest_remainder(counts, n)
    flag = np.zeros(len(audit), dtype=np.int8)
    for s, k in alloc.items():
        idx = np.flatnonzero(audit["stratum"].to_numpy() == s)
        idx = sorted(idx, key=lambda i: _rank(seed, tag, audit["study_id"].iat[i]))
        flag[idx[:k]] = 1
    return flag


# ------------------------------------------------------------------ condition plan
@dataclass(frozen=True)
class Condition:
    code: str
    image: str           # own | blank | noise | donor_S | donor_SW | none | occl | self
    prompt: str          # own | e2e | none | fp | fn | ps | cor | free
    models: Tuple[str, ...]
    splits: Tuple[str, ...] = ("val", "test")
    subset: Optional[str] = None      # nested flag, or "eligible_*" / "mscxr" / "synthetic_box"
    template: Optional[str] = None    # None = the model's own inference template
    region: Optional[str] = None      # OR | OI (occlusion)
    fill: Optional[str] = None        # mean | blur
    pipeline_only: bool = False
    radgraph: bool = False
    desc: str = ""


CONDITIONS: Tuple[Condition, ...] = (
    Condition("C0r", "own", "own", ("G1", "G2", "G0b", "G3", "G4"), subset="c0r", radgraph=True,
              desc="original, regenerated (noise floor)"),
    Condition("B", "blank", "own", ("G1", "G2", "G0b"), desc="blank image, own prompt (decoupled)"),
    Condition("B-e2e", "blank", "e2e", ("G1", "G3"), desc="blank image, C4-lab labels of the blank image"),
    Condition("N", "noise", "own", ("G1", "G2", "G0b"), desc="Gaussian noise image, own prompt"),
    Condition("N-e2e", "noise", "e2e", ("G1", "G3"), desc="noise image, C4-lab labels of the noise image"),
    Condition("S", "donor_S", "own", ("G1", "G2", "G0b", "G4"), radgraph=True,
              desc="shuffled donor image (different patient), own prompt"),
    Condition("LO", "none", "own", ("G1",), template="label_only", desc="G1 with image tokens removed"),
    Condition("IO", "own", "free", ("G1",), template="label_free", desc="G1 with the label clause removed"),
    Condition("NONE", "own", "none", ("G1", "G3", "G4"), desc="'Classifier predicts: none.' (normalisation)"),
    Condition("FP", "own", "fp", ("G1", "G3", "G4"), subset="eligible_fp", desc="one consensus-negative label added"),
    Condition("FN", "own", "fn", ("G1", "G3", "G4"), subset="eligible_fn", desc="one consensus-positive label removed"),
    Condition("PS", "own", "ps", ("G1", "G3"), radgraph=True, desc="donor's prompt (same donor as S)"),
    Condition("SW", "donor_SW", "own", ("G1", "G2", "G0b"), subset="eligible_sw", radgraph=True,
              desc="same-label, same-view donor image, own prompt"),
    Condition("COR", "own", "cor", ("G1", "G3"), subset="eligible_cor", desc="missing true label added (secondary)"),
    Condition("S-self", "self", "own", ("G1",), splits=("val",), subset="self_donor", pipeline_only=True,
              desc="sanity: S code path with donor = self (must behave as C0r)"),
    Condition("G3-ID", "blank", "own", ("G3",), splits=("val",), subset="g3_identity", pipeline_only=True,
              desc="sanity: G3 with an image attached (dropped; must equal C0r)"),
    Condition("SYN-OR", "occl", "own", ("G1",), splits=("val",), subset="synthetic_box", region="OR", fill="mean",
              pipeline_only=True, desc="pipeline check: synthetic box, relevant region, mean fill"),
    Condition("SYN-OI", "occl", "own", ("G1",), splits=("val",), subset="synthetic_box", region="OI", fill="mean",
              pipeline_only=True, desc="pipeline check: synthetic box, matched irrelevant region"),
    Condition("OR", "occl", "own", ("G1", "G2", "G0b"), splits=("test",), subset="mscxr", region="OR", fill="mean",
              desc="MS-CXR relevant region, mean fill (decoupled)"),
    Condition("OI", "occl", "own", ("G1", "G2", "G0b"), splits=("test",), subset="mscxr", region="OI", fill="mean",
              desc="matched irrelevant region, mean fill (decoupled)"),
    Condition("OR-e2e", "occl", "e2e", ("G1", "G3"), splits=("test",), subset="mscxr", region="OR", fill="mean",
              desc="relevant region, C4-lab labels of the occluded image"),
    Condition("OI-e2e", "occl", "e2e", ("G1", "G3"), splits=("test",), subset="mscxr", region="OI", fill="mean",
              desc="irrelevant region, C4-lab labels of the occluded image"),
    Condition("OR-blur", "occl", "own", ("G1",), splits=("test",), subset="mscxr", region="OR", fill="blur",
              desc="relevant region, blur fill (sensitivity)"),
    Condition("OI-blur", "occl", "own", ("G1",), splits=("test",), subset="mscxr", region="OI", fill="blur",
              desc="irrelevant region, blur fill (sensitivity)"),
)
CONDITION_BY_CODE = {c.code: c for c in CONDITIONS}


def conditions_for(model: str, split: str) -> List[Condition]:
    return [c for c in CONDITIONS if model in c.models and split in c.splits]


def model_templates(model: str) -> Tuple[str, bool]:
    """(own inference template, injects labels)."""
    from .generator_prompts import VARIANTS

    v = VARIANTS[model]
    return v.infer_template, v.needs_labels_infer


# ------------------------------------------------------------------ cost model (section 14)
GEN_S_PER_STUDY = 0.71          # P8, G1 continuous greedy bf16 batch 40 (applied to every generator)
CACHE_IMG_PER_S = 40.0          # feature caching (Phase 3: 34-37 img/s ViT-token cache; Q-Former cheaper)
CHEXBERT_TEXTS_PER_S = 40.0     # planning value (unmeasured; section 14 block E)
RADGRAPH_TEXTS_PER_S = 8.0      # SCORERS.md CPU rate, used as a conservative GPU planning value
MODEL_LOAD_S = 120.0            # per generation invocation (4-bit Vicuna load + LoRA)
THERMAL_MARGIN = 1.15
GPU_CEILING_H = 40.0


def planned_rows(model: str, split: str, n_audit: int, nested: Mapping[str, int], n_occl_pairs: int,
                 eligible: Optional[Mapping[str, int]] = None) -> Dict[str, int]:
    """Generations per condition for one (model, seed). Eligibility-limited conditions use the
    realised counts when known, else the audit size (an upper bound)."""
    eligible = eligible or {}
    out = {}
    for c in conditions_for(model, split):
        if c.subset is None:
            n = n_audit
        elif c.subset.startswith("eligible_"):
            n = int(eligible.get(c.subset, n_audit))
        elif c.subset == "mscxr":
            n = n_occl_pairs
        else:
            n = int(nested.get(c.subset, 0))
        out[c.code] = n
    return out


def condition_frame_columns() -> List[str]:
    return ["row_key", "condition", "study_id", "subject_id", "split", "model", "seed", "template", "labels_json",
            "image_source", "donor_study_id", "injected_label", "explicit_negation", "category", "region", "fill",
            "pert_key", "pipeline_only", "radgraph", "oi_level", "oi_intensity_diff"]


# ------------------------------------------------------------------ condition manifests
def labels_json(labels: Optional[Sequence[str]]) -> str:
    return "null" if labels is None else json.dumps(pt.ordered(labels))


def parse_labels_json(s) -> Optional[List[str]]:
    if s is None or (isinstance(s, float) and math.isnan(s)) or str(s) == "null":
        return None
    return list(json.loads(s))


def pert_key(kind: str, study_id: Optional[str] = None, *parts: str) -> str:
    if kind == "blank":
        return "B"
    return "|".join([kind, str(study_id), *[str(p) for p in parts]])


@dataclass
class ConditionInputs:
    """Everything the condition manifest of one split needs (row-level, local only)."""

    split: str
    audit: pd.DataFrame                              # study_id, subject_id, stratum, flags
    prompt_labels: Mapping[int, Mapping[str, List[str]]]     # seed -> study -> C4-lab labels (whole split)
    donors_S: Mapping[str, str]                      # recipient -> donor (S and PS)
    donors_SW: Mapping[str, Optional[str]]           # recipient -> donor or None
    fp: Mapping[str, Tuple[str, int]]                # study -> (label, explicit_negation)
    fn: Mapping[str, str]
    cor: Mapping[str, str]
    occlusion_keys: Mapping[Tuple[str, str, str, str], str] = None   # (study, category, region, fill) -> key
    noise_ok: bool = True
    e2e_labels: Optional[Mapping[int, Mapping[str, List[str]]]] = None   # seed -> pert key -> labels
    fill_c0: Sequence[str] = ()                      # val fill studies without Exp 2 C0 outputs
    occlusion_levels: Optional[Mapping[Tuple[str, str], str]] = None   # (study, category) -> A-E3-1 level
    occlusion_diffs: Optional[Mapping[Tuple[str, str], float]] = None  # (study, category) -> |mean difference|


def build_condition_frame(model: str, seed: int, ci: ConditionInputs, *, allow_missing_e2e: bool = False
                          ) -> pd.DataFrame:
    """Condition rows for one (model, seed). Each row is one generation."""
    own_template, injects = model_templates(model)
    labs = ci.prompt_labels.get(int(seed), {})
    audit = ci.audit.astype({"study_id": str, "subject_id": str})
    rows: List[Dict[str, object]] = []

    def own_labels(sid):
        if not injects:
            return None
        if sid not in labs:
            raise KeyError(f"no C4-lab seed {seed} labels for an audit study")
        return labs[sid]

    def add(cond: Condition, r, *, labels, image_source, template=None, donor=None, injected=None, neg=None,
            category=None, key=None, suffix="", level=None, diff=None):
        tmpl = template or own_template
        rows.append({"row_key": f"{cond.code}|{r.study_id}{suffix}", "condition": cond.code, "study_id": r.study_id,
                     "subject_id": r.subject_id, "split": ci.split, "model": model, "seed": int(seed),
                     "template": tmpl, "labels_json": labels_json(labels), "image_source": image_source,
                     "donor_study_id": donor, "injected_label": injected, "explicit_negation": neg,
                     "category": category, "region": cond.region, "fill": cond.fill, "pert_key": key,
                     "pipeline_only": int(cond.pipeline_only), "radgraph": int(cond.radgraph), "oi_level": level,
                     "oi_intensity_diff": diff})

    def e2e(key):
        if ci.e2e_labels is None:
            if allow_missing_e2e:
                return None
            raise KeyError("end-to-end labels are missing (run the C4-lab classify job first)")
        return ci.e2e_labels[int(seed)][key]

    for sid in ci.fill_c0:   # C0 for val fill studies outside the Exp 2 val selection subset
        r = audit.set_index("study_id").loc[sid]
        r = pd.Series({"study_id": sid, "subject_id": r["subject_id"]})
        add(Condition("C0", "own", "own", (model,)), r, labels=own_labels(sid),
            image_source=f"orig:{sid}" if model != "G3" else "none")
    uses_image = model != "G3"
    for cond in conditions_for(model, ci.split):
        sub = audit
        if cond.subset in NESTED:
            sub = audit[audit[cond.subset].astype(int) == 1]
        elif cond.subset == "mscxr":
            sub = audit[audit["mscxr"].astype(int) == 1]
        elif cond.subset == "synthetic_box":
            sub = audit[audit["synthetic_box"].astype(int) == 1]
        for r in sub[["study_id", "subject_id"]].itertuples(index=False):
            sid = r.study_id
            own_img = f"orig:{sid}" if uses_image else "none"
            if cond.code in ("C0r",):
                add(cond, r, labels=own_labels(sid), image_source=own_img)
            elif cond.code == "S-self":
                add(cond, r, labels=own_labels(sid), image_source=f"orig:{sid}", donor=sid)
            elif cond.code == "G3-ID":
                add(cond, r, labels=own_labels(sid), image_source="pert:B", key="B")
            elif cond.code == "B":
                add(cond, r, labels=own_labels(sid), image_source="pert:B", key="B")
            elif cond.code == "B-e2e":
                add(cond, r, labels=e2e("B"), image_source="pert:B" if uses_image else "none", key="B")
            elif cond.code == "N":
                k = pert_key("noise", sid)
                add(cond, r, labels=own_labels(sid), image_source=f"pert:{k}", key=k)
            elif cond.code == "N-e2e":
                k = pert_key("noise", sid)
                add(cond, r, labels=e2e(k), image_source=f"pert:{k}" if uses_image else "none", key=k)
            elif cond.code == "S":
                d = ci.donors_S[sid]
                add(cond, r, labels=own_labels(sid), image_source=f"orig:{d}", donor=d)
            elif cond.code == "LO":
                add(cond, r, labels=own_labels(sid), image_source="none", template=cond.template)
            elif cond.code == "IO":
                add(cond, r, labels=None, image_source=own_img, template=cond.template)
            elif cond.code == "NONE":
                add(cond, r, labels=pt.none_labels(), image_source=own_img)
            elif cond.code == "FP":
                if sid in ci.fp:
                    lab, neg = ci.fp[sid]
                    add(cond, r, labels=pt.inject_label(own_labels(sid), lab), image_source=own_img, injected=lab,
                        neg=int(neg))
            elif cond.code == "FN":
                if sid in ci.fn:
                    lab = ci.fn[sid]
                    add(cond, r, labels=pt.remove_label(own_labels(sid), lab), image_source=own_img, injected=lab)
            elif cond.code == "COR":
                if sid in ci.cor:
                    lab = ci.cor[sid]
                    add(cond, r, labels=pt.inject_label(own_labels(sid), lab), image_source=own_img, injected=lab)
            elif cond.code == "PS":
                d = ci.donors_S[sid]
                add(cond, r, labels=labs[d], image_source=own_img, donor=d)
            elif cond.code == "SW":
                d = ci.donors_SW.get(sid)
                if d:
                    add(cond, r, labels=own_labels(sid), image_source=f"orig:{d}", donor=d)
            elif cond.image == "occl":
                for (s2, cat, region, fill), k in sorted((ci.occlusion_keys or {}).items()):
                    if s2 != sid or region != cond.region or fill != cond.fill:
                        continue
                    if (cat == "synthetic") != cond.code.startswith("SYN"):
                        continue          # synthetic boxes only for the val pipeline check, MS-CXR boxes only on test
                    lab = e2e(k) if cond.prompt == "e2e" else own_labels(sid)
                    add(cond, r, labels=lab, image_source=f"pert:{k}" if uses_image else "none", category=cat, key=k,
                        suffix=f"|{cat}", level=(ci.occlusion_levels or {}).get((sid, cat)),
                        diff=(ci.occlusion_diffs or {}).get((sid, cat)))
            else:  # pragma: no cover - every condition code is handled above
                raise ValueError(f"unhandled condition {cond.code}")
    df = pd.DataFrame(rows, columns=condition_frame_columns())
    if df["row_key"].duplicated().any():
        raise ValueError("duplicate row keys in the condition frame")
    return df


def injection_tables(study_ids: Sequence[str], chexbert_ref: np.ndarray, uzero: np.ndarray, raw: np.ndarray,
                     c1_mean_prob: np.ndarray, c1_threshold: np.ndarray,
                     seed_labels: Sequence[Mapping[str, Sequence[str]]], *, seed: int = SEED
                     ) -> Tuple[Dict[str, Tuple[str, int]], Dict[str, str], Dict[str, str], Dict[str, object]]:
    """FP, FN and COR draws for the audit studies (identical across seeds and models)."""
    ids = [str(s) for s in study_ids]
    member = pt.prompt_membership([[sl[s] for s in ids] for sl in seed_labels])
    efp = pt.fp_eligible(chexbert_ref, uzero, raw, c1_mean_prob, c1_threshold, member)
    efn = pt.fn_eligible(chexbert_ref, uzero, member)
    ecor = pt.cor_eligible(chexbert_ref, uzero, member)
    neg = pt.explicit_negation(raw)
    dfp = pt.balanced_draw(efp, ids, seed=seed, tag="FP")
    dfn = pt.balanced_draw(efn, ids, seed=seed, tag="FN")
    dcor = pt.balanced_draw(ecor, ids, seed=seed, tag="COR")
    names = pt.INJECTION_LABELS
    fp = {s: (names[j], int(neg[i, j])) for i, (s, j) in enumerate(zip(ids, dfp)) if j >= 0}
    fn = {s: names[j] for s, j in zip(ids, dfn) if j >= 0}
    cor = {s: names[j] for s, j in zip(ids, dcor) if j >= 0}

    def per_label(draw):
        return {names[j]: int((draw == j).sum()) for j in range(len(names))}

    summary = {"fp": {"n": len(fp), "excluded_no_eligible_label": int((dfp < 0).sum()), "per_label": per_label(dfp),
                      "explicit_negation_pairs": int(sum(v[1] for v in fp.values()))},
               "fn": {"n": len(fn), "excluded": int((dfn < 0).sum()), "per_label": per_label(dfn)},
               "cor": {"n": len(cor), "excluded": int((dcor < 0).sum()), "per_label": per_label(dcor)}}
    return fp, fn, cor, summary


def labels_from_pred_frame(df: pd.DataFrame, key_col: str = "study_id") -> Dict[str, List[str]]:
    """C4-lab label CSV (``pred_*`` columns) -> {key: positive label names}."""
    from .generator_prompts import PRED_COLUMNS

    out = {}
    M = df[list(PRED_COLUMNS)].to_numpy().astype(int)
    for k, row in zip(df[key_col].astype(str), M):
        out[k] = [n for n, v in zip(LABELS, row) if v == 1]
    return out


def uzero_matrix(frame: pd.DataFrame, study_ids: Sequence[str]) -> np.ndarray:
    return frame.set_index("study_id").loc[list(study_ids), list(LABEL_COLUMNS)].to_numpy().astype(int)
