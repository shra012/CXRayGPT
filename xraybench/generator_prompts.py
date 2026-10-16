"""Generator variants, prompt templates, injected-label sources and the leakage guard.

Pure Python + pandas (no torch / transformers), so the prompt and leakage logic is testable in
any environment.

Templates (DESIGN.md section 2; P3: SHA-256 recorded before training) live in
``experiments/experiment2/prompts/*.txt`` and are read byte-exactly (no trailing newline;
``###Doctor: `` ends with one space). Placeholders are replaced literally (``{labels}``,
``{evidence}``), never with ``str.format``.

| Template | Used by | Text |
|---|---|---|
| ``label_free`` | G0b, G2 (train + inference) | ``###Patient: <Img><ImageHere></Img> Write the findings and impression of this chest x-ray report. ###Doctor: `` |
| ``label_injected`` | G1, G4 (train + inference), G2+inj (inference) | the same with ``Classifier predicts: {labels}.`` before ``Write`` |
| ``label_only`` | G3 | ``label_injected`` without ``<Img><ImageHere></Img>`` (and its following space) |
| ``rag_injected`` | G5 (inference) | ``label_injected`` with ``Evidence:\\n{evidence}\\n`` before ``Write`` |
| ``g0a_xraygpt`` | G0a (P5) | upstream default system message + upstream training format with the first ``alignment.txt`` instruction |

``{labels}`` = the positive labels in ``xraybench.LABELS`` order, comma-separated, or ``none``.
All labels at or above the label model's own val F1-max threshold are listed: no top-3
fallback and no 0.5 default (A14).

Injection modes (per variant): ``none`` (label-free throughout), ``crossfit`` (training
prompts use **out-of-fold** C4-lab labels; inference uses the full C4-lab model's labels),
``label_only`` (as crossfit, without image tokens), ``legacy_inference_only`` (trained
label-free, injected at inference only: G2+inj).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from . import LABELS, REPO_ROOT

PROMPTS_DIR = REPO_ROOT / "experiments" / "experiment2" / "prompts"
TEMPLATE_FILES = {
    "label_free": "label_free.txt",
    "label_injected": "label_injected.txt",
    "label_only": "label_only.txt",
    "rag_injected": "rag_injected.txt",
    "g0a_xraygpt": "g0a_xraygpt.txt",
    "g0a_xraygpt_nosystem": "g0a_xraygpt_nosystem.txt",
    "ext_llavarad_query": "ext_llavarad_query.txt",
}
IMAGE_PLACEHOLDER = "<ImageHere>"
PRED_COLUMNS = tuple(f"pred_{n.lower().replace(' ', '_')}" for n in LABELS)
INJECTION_MODES = ("none", "crossfit", "label_only", "legacy_inference_only")


class LabelLeakageError(RuntimeError):
    """Training prompts would use labels from a model that saw the study's patient."""


# ------------------------------------------------------------------ templates
def load_template(name: str, prompts_dir: Path = PROMPTS_DIR) -> Tuple[str, str]:
    """(template text, sha256 of the file bytes)."""
    path = Path(prompts_dir) / TEMPLATE_FILES[name]
    raw = path.read_bytes()
    return raw.decode("utf-8"), hashlib.sha256(raw).hexdigest()


def template_hashes(names: Sequence[str] = tuple(TEMPLATE_FILES), prompts_dir: Path = PROMPTS_DIR) -> Dict[str, str]:
    return {n: load_template(n, prompts_dir)[1] for n in names}


def format_labels(positive: Sequence[str]) -> str:
    """Positive labels in LABELS order, comma-separated, or 'none'."""
    unknown = [p for p in positive if p not in LABELS]
    if unknown:
        raise ValueError(f"unknown labels {unknown}")
    ordered = [n for n in LABELS if n in set(positive)]
    return ", ".join(ordered) if ordered else "none"


def positives_from_row(row: Mapping[str, object]) -> List[str]:
    return [n for n, c in zip(LABELS, PRED_COLUMNS) if int(row[c]) == 1]


@dataclass(frozen=True)
class PromptParts:
    """Text before/after the 32 image embeddings; ``after`` is None when there are no image tokens."""

    before: str
    after: Optional[str]
    template: str

    @property
    def has_image(self) -> bool:
        return self.after is not None

    @property
    def text(self) -> str:
        return self.before if self.after is None else f"{self.before}{IMAGE_PLACEHOLDER}{self.after}"


def render(template_text: str, template_name: str, *, labels: Optional[Sequence[str]] = None,
           evidence: Optional[str] = None) -> PromptParts:
    text = template_text
    if "{labels}" in text:
        if labels is None:
            raise ValueError(f"template {template_name} needs injected labels")
        text = text.replace("{labels}", format_labels(labels))
    elif labels is not None:
        raise ValueError(f"template {template_name} takes no labels")
    if "{evidence}" in text:
        if evidence is None:
            raise ValueError(f"template {template_name} needs an evidence block")
        text = text.replace("{evidence}", evidence)
    elif evidence is not None:
        raise ValueError(f"template {template_name} takes no evidence")
    n_img = text.count(IMAGE_PLACEHOLDER)
    if n_img > 1:
        raise ValueError("at most one image placeholder")
    if n_img == 0:
        return PromptParts(text, None, template_name)
    before, after = text.split(IMAGE_PLACEHOLDER)
    return PromptParts(before, after, template_name)


# ------------------------------------------------------------------ variants
@dataclass(frozen=True)
class GeneratorVariant:
    name: str
    lora: bool
    train_proj: bool
    head: bool
    use_image: bool
    losses: Tuple[str, ...]              # subset of ("bce", "lm")
    injection: str                       # INJECTION_MODES
    train_template: Optional[str]
    infer_template: str
    base: Optional[str] = None           # inference-only variants reuse this variant's checkpoint
    rag: bool = False
    max_new_tokens: int = 160
    postprocess: str = "split_stop"

    @property
    def trainable(self) -> frozenset:
        g = set()
        if self.lora:
            g.add("lora")
        if self.train_proj:
            g.add("proj")
        if self.head:
            g.add("head")
        return frozenset(g)

    @property
    def needs_labels_train(self) -> bool:
        return self.injection in ("crossfit", "label_only")

    @property
    def needs_labels_infer(self) -> bool:
        return self.injection != "none"


VARIANTS: Dict[str, GeneratorVariant] = {
    "G0b": GeneratorVariant("G0b", lora=False, train_proj=True, head=False, use_image=True, losses=("lm",),
                            injection="none", train_template="label_free", infer_template="label_free"),
    "G1": GeneratorVariant("G1", lora=True, train_proj=True, head=True, use_image=True, losses=("bce", "lm"),
                           injection="crossfit", train_template="label_injected", infer_template="label_injected"),
    "G2": GeneratorVariant("G2", lora=True, train_proj=True, head=True, use_image=True, losses=("bce", "lm"),
                           injection="none", train_template="label_free", infer_template="label_free"),
    "G3": GeneratorVariant("G3", lora=True, train_proj=False, head=False, use_image=False, losses=("lm",),
                           injection="label_only", train_template="label_only", infer_template="label_only"),
    "G4": GeneratorVariant("G4", lora=False, train_proj=True, head=True, use_image=True, losses=("bce", "lm"),
                           injection="crossfit", train_template="label_injected", infer_template="label_injected"),
}
INFERENCE_VARIANTS: Dict[str, GeneratorVariant] = {
    "G2+inj": GeneratorVariant("G2+inj", lora=True, train_proj=True, head=True, use_image=True, losses=(),
                               injection="legacy_inference_only", train_template=None,
                               infer_template="label_injected", base="G2"),
    "G5": GeneratorVariant("G5", lora=True, train_proj=True, head=True, use_image=True, losses=(),
                           injection="crossfit", train_template=None, infer_template="rag_injected", base="G1",
                           rag=True),
    # External reference (P5): released XRayGPT projection + Vicuna_Radiology fp16, no LoRA, no head.
    "G0a": GeneratorVariant("G0a", lora=False, train_proj=False, head=False, use_image=True, losses=(),
                            injection="none", train_template=None, infer_template="g0a_xraygpt",
                            max_new_tokens=300, postprocess="xraygpt_upstream"),
}
# DESIGN.md section 2 variant table, "Trainable modules" (ViT, Q-Former and the Vicuna base are
# frozen in every G-variant; G3 has no image path at all).
TRAINABLE_MATRIX = {
    "G0b": frozenset({"proj"}),
    "G1": frozenset({"lora", "proj", "head"}),
    "G2": frozenset({"lora", "proj", "head"}),
    "G3": frozenset({"lora"}),
    "G4": frozenset({"proj", "head"}),
}
LOSS_MATRIX = {"G0b": ("lm",), "G1": ("bce", "lm"), "G2": ("bce", "lm"), "G3": ("lm",), "G4": ("bce", "lm")}


def get_variant(name: str) -> GeneratorVariant:
    if name in VARIANTS:
        return VARIANTS[name]
    if name in INFERENCE_VARIANTS:
        return INFERENCE_VARIANTS[name]
    raise KeyError(f"unknown generator variant {name!r}")


# ------------------------------------------------------------------ label sources
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class InjectedLabels:
    """Binarised C4-lab labels for one seed, hash-verified against ``label_manifest.json``.

    ``kind='crossfit_train'``: out-of-fold labels of the generator-train studies (training
    prompts only). ``kind='val'`` / ``'test'``: full-model labels for inference."""

    kind: str
    table: Dict[str, List[str]]
    sha256: str
    seed: int
    source: str
    fold_of: Dict[str, int] = field(default_factory=dict)

    def labels_for(self, study_id: str) -> List[str]:
        try:
            return self.table[str(study_id)]
        except KeyError:
            raise LabelLeakageError(f"no {self.kind} label for study {study_id}") from None

    @classmethod
    def from_labels_dir(cls, labels_dir: Path, kind: str, *, seed: Optional[int] = None) -> "InjectedLabels":
        labels_dir = Path(labels_dir)
        manifest = json.loads((labels_dir / "label_manifest.json").read_text())
        if seed is not None and int(manifest["seed"]) != int(seed):
            raise LabelLeakageError(f"label set is for seed {manifest['seed']}, not {seed} (seed-matched labels required)")
        if kind not in manifest["files"]:
            raise LabelLeakageError(f"label manifest has no {kind!r} file")
        entry = manifest["files"][kind]
        path = labels_dir / entry["path"]
        actual = _sha256(path)
        if actual != entry["sha256"]:
            raise LabelLeakageError(f"{path.name}: sha256 differs from label_manifest.json (G-LAB)")
        df = pd.read_csv(path, dtype={"study_id": "string"})
        return cls.from_frame(df, kind, sha256=actual, seed=int(manifest["seed"]), source=str(path))

    @classmethod
    def from_frame(cls, df: pd.DataFrame, kind: str, *, sha256: str = "", seed: int = 0,
                   source: str = "frame") -> "InjectedLabels":
        if kind not in ("crossfit_train", "val", "test"):
            raise ValueError(f"unknown label kind {kind!r}")
        missing = [c for c in ("study_id", *PRED_COLUMNS) if c not in df.columns]
        if missing:
            raise LabelLeakageError(f"label table lacks columns {missing[:3]}")
        if kind == "crossfit_train":
            for c in ("cv_fold", "source_fold_model"):
                if c not in df.columns:
                    raise LabelLeakageError(f"crossfit labels need column {c!r} (out-of-fold provenance)")
            if (df["cv_fold"].astype(int) != df["source_fold_model"].astype(int)).any():
                raise LabelLeakageError("some training labels come from a model that trained on the study's fold")
        elif "source_fold_model" in df.columns:
            raise LabelLeakageError(f"{kind} labels must come from the full C4-lab model, not a fold model")
        if df["study_id"].duplicated().any():
            raise LabelLeakageError("duplicate study_id in label table")
        table = {str(r["study_id"]): positives_from_row(r) for _, r in df.iterrows()}
        fold_of = ({str(s): int(f) for s, f in zip(df["study_id"], df["cv_fold"])}
                   if kind == "crossfit_train" else {})
        return cls(kind=kind, table=table, sha256=sha256, seed=seed, source=source, fold_of=fold_of)


def check_training_labels(labels: Optional[InjectedLabels], generator: pd.DataFrame, variant: GeneratorVariant) -> None:
    """Leakage guard for training prompts (A14).

    A label-injected training run must use the out-of-fold table, it must cover every
    generator-train study, and each study's label must come from the fold model that excluded
    that study's fold (``cv_fold`` of the frozen generator file). Label-free variants must not
    receive labels at all."""
    if not variant.needs_labels_train:
        if labels is not None:
            raise LabelLeakageError(f"{variant.name} is trained label-free; no labels may be passed")
        return
    if labels is None:
        raise LabelLeakageError(f"{variant.name} needs cross-fitted training labels")
    if labels.kind != "crossfit_train":
        raise LabelLeakageError(f"training prompts must use out-of-fold labels, got kind {labels.kind!r}")
    gen = generator.astype({"study_id": str})
    missing = set(gen["study_id"]) - set(labels.table)
    if missing:
        raise LabelLeakageError(f"{len(missing)} generator-train studies lack out-of-fold labels")
    for sid, fold in zip(gen["study_id"], gen["cv_fold"].astype(int)):
        if labels.fold_of.get(sid) != fold:
            raise LabelLeakageError(f"study {sid}: label fold {labels.fold_of.get(sid)} != generator cv_fold {fold}")


class PromptBuilder:
    """Builds the per-study prompt for a variant and stage ('train' or 'infer')."""

    def __init__(self, variant: GeneratorVariant, stage: str, *, labels: Optional[InjectedLabels] = None,
                 prompts_dir: Path = PROMPTS_DIR, evidence_fn=None):
        if stage not in ("train", "infer"):
            raise ValueError("stage must be 'train' or 'infer'")
        self.variant, self.stage, self.labels = variant, stage, labels
        name = variant.train_template if stage == "train" else variant.infer_template
        if name is None:
            raise ValueError(f"{variant.name} has no {stage} template (inference-only variant)")
        self.template_name = name
        self.template_text, self.template_sha256 = load_template(name, prompts_dir)
        self.injects = "{labels}" in self.template_text
        if self.injects and labels is None:
            raise LabelLeakageError(f"{variant.name}/{stage}: template {name} needs injected labels")
        if not self.injects and labels is not None:
            raise LabelLeakageError(f"{variant.name}/{stage}: template {name} is label-free; labels were passed")
        if self.injects:
            want = "crossfit_train" if stage == "train" else ("val", "test")
            if (stage == "train" and labels.kind != want) or (stage == "infer" and labels.kind not in want):
                raise LabelLeakageError(f"{variant.name}/{stage}: label kind {labels.kind!r} not allowed here")
        if variant.rag and evidence_fn is None:
            raise ValueError(f"{variant.name} needs an evidence function (RAG)")
        self.evidence_fn = evidence_fn

    def build(self, study_id: str) -> PromptParts:
        labs = self.labels.labels_for(study_id) if self.injects else None
        evidence = self.evidence_fn(labs or []) if self.variant.rag else None
        return render(self.template_text, self.template_name, labels=labs, evidence=evidence)

    def describe(self) -> Dict[str, object]:
        return {"template": self.template_name, "template_sha256": self.template_sha256, "stage": self.stage,
                "injection": self.variant.injection,
                "labels": None if self.labels is None else {"kind": self.labels.kind, "sha256": self.labels.sha256,
                                                            "seed": self.labels.seed}}
