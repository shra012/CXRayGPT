"""Experiment 2b step 2: report generators with alternative visual token sources (G-ENC, G-FUSE).

STEP2_DESIGN_DRAFT sections 1 and 5 (+ the user decisions of 2026-11-10). Both arms keep G1's
LLM, LoRA, prompt and label injection; only the image path changes:

    G-ENC   raddino (B, 145, 768) --mlp2x_gelu--> (B, 145, 4096)                                   = 145 tokens
    G-FUSE  qformer (B, 32, 768)  --llama_proj (Linear, MiniGPT-4 init)--> (B, 32, 4096)  --+
            c2comp  (B, 49, 768)  --mlp2x_gelu (random init)----------> (B, 49, 4096)  --+--> cat = 81 tokens
                                                                         (EVA tokens first)

The projected tokens go inside ``<Img>...</Img>`` exactly where G1's 32 tokens go
(:meth:`XRayGenerator.build_sequences` is reused unchanged), and the classifier head (G1's
LN -> Dropout 0.1 -> Linear(4096 -> 14)) sits on the mean of *all* projected tokens. Losses are
G1's (2 BCE + LM). ``mlp2x_gelu`` = Linear(768 -> 4096) -> GELU -> Linear(4096 -> 4096)
(19,931,136 parameters; LLaVA / LLaVA-Rad shape), default PyTorch init under its own seeded RNG.

**Stage-1 alignment** (design 5.3; user decision: yes): ``G-ENC-align`` / ``G-FUSE-align`` train
**only the new projector** with the LM loss on the label-free G0b prompt, no LoRA, no head
(LLaVA stage 1). The main run then loads that projector (``--init-from-align``).

The trainable modules are checked against :data:`TRAINABLE_MATRIX_2B` exactly as Exp 2 checks
``generator_prompts.TRAINABLE_MATRIX``. Nothing in the Exp 2 modules is modified: this module
subclasses :class:`xraybench.generator.XRayGenerator` and reuses its sequence assembly,
losses, HF generation and the P8 continuous decoder (``xraybench.fast_greedy``), which only
call ``model.project(visual)``.

Visual inputs are a ``{source: tensor}`` dict (sources of :mod:`xraybench.feature_cache_2b`),
carried in the ``qformer`` field of :class:`xraybench.generator.GenBatch`.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from .cached_classifiers import ClassifierHead
from .generator import CLS_LOSS_WEIGHT, END_SYM, MAX_TXT_LEN, GenBatch, XRayGenerator
from .generator_prompts import GeneratorVariant, PromptBuilder

PROJECTOR_GROUPS = ("proj", "proj_enc", "proj_cnn")
ALL_GROUPS = ("lora", "llm_base", *PROJECTOR_GROUPS, "head")
PROJ_INIT_SEED_OFFSET = 1009          # projector RNG = seed + offset (independent of LLM / LoRA init order)


@dataclass(frozen=True)
class VisualBlock:
    """One visual token source and its projector."""

    name: str             # 'eva' | 'enc' | 'cnn'
    source: str           # cache kind: 'qformer' (Exp 2 EVA cache), 'raddino', 'biomedclipcxr', 'c2comp'
    n_tokens: int
    in_dim: int
    projector: str        # 'linear' | 'mlp2x_gelu'
    group: str            # trainable group of its projector: 'proj' | 'proj_enc' | 'proj_cnn'
    init: str             # 'minigpt4' (llama_proj of G1) | 'random'


EVA_BLOCK = VisualBlock("eva", "qformer", 32, 768, "linear", "proj", "minigpt4")
RADDINO_BLOCK = VisualBlock("enc", "raddino", 145, 768, "mlp2x_gelu", "proj_enc", "random")
BCLIPCXR_BLOCK = VisualBlock("enc", "biomedclipcxr", 145, 768, "mlp2x_gelu", "proj_enc", "random")
CNN_BLOCK = VisualBlock("cnn", "c2comp", 49, 768, "mlp2x_gelu", "proj_cnn", "random")
ENC_SOURCES = {"raddino": RADDINO_BLOCK, "biomedclipcxr": BCLIPCXR_BLOCK}


@dataclass(frozen=True)
class GeneratorVariant2b(GeneratorVariant):
    blocks: Tuple[VisualBlock, ...] = ()
    train_groups: Tuple[str, ...] = ()          # trainable projector groups
    stage: str = "main"                         # 'main' | 'align'
    align_of: Optional[str] = None              # align variant: the main variant it initialises

    @property
    def n_image_tokens(self) -> int:
        return sum(b.n_tokens for b in self.blocks)

    @property
    def sources(self) -> Tuple[str, ...]:
        return tuple(b.source for b in self.blocks)

    @property
    def trainable(self) -> frozenset:
        g = set(self.train_groups)
        if self.lora:
            g.add("lora")
        if self.head:
            g.add("head")
        return frozenset(g)


def _main(name, blocks, groups):
    return GeneratorVariant2b(name, lora=True, train_proj=True, head=True, use_image=True, losses=("bce", "lm"),
                              injection="crossfit", train_template="label_injected", infer_template="label_injected",
                              blocks=blocks, train_groups=groups)


def _align(name, blocks, groups, of):
    return GeneratorVariant2b(name, lora=False, train_proj=True, head=False, use_image=True, losses=("lm",),
                              injection="none", train_template="label_free", infer_template="label_free",
                              blocks=blocks, train_groups=groups, stage="align", align_of=of)


VARIANTS_2B: Dict[str, GeneratorVariant2b] = {
    "G-ENC": _main("G-ENC", (RADDINO_BLOCK,), ("proj_enc",)),
    "G-FUSE": _main("G-FUSE", (EVA_BLOCK, CNN_BLOCK), ("proj", "proj_cnn")),
    # stage 1: only the new (randomly initialised) projector; G-FUSE keeps llama_proj frozen at MiniGPT-4
    "G-ENC-align": _align("G-ENC-align", (RADDINO_BLOCK,), ("proj_enc",), "G-ENC"),
    "G-FUSE-align": _align("G-FUSE-align", (EVA_BLOCK, CNN_BLOCK), ("proj_cnn",), "G-FUSE"),
}
TRAINABLE_MATRIX_2B = {
    "G-ENC": frozenset({"lora", "proj_enc", "head"}),
    "G-FUSE": frozenset({"lora", "proj", "proj_cnn", "head"}),
    "G-ENC-align": frozenset({"proj_enc"}),
    "G-FUSE-align": frozenset({"proj_cnn"}),
}
LOSS_MATRIX_2B = {"G-ENC": ("bce", "lm"), "G-FUSE": ("bce", "lm"), "G-ENC-align": ("lm",), "G-FUSE-align": ("lm",)}
N_IMAGE_TOKENS_2B = {"G-ENC": 145, "G-FUSE": 81, "G-ENC-align": 145, "G-FUSE-align": 81}
# Fixed stage-1 / main recipes (design 5.3; checked by the trainer unless --smoke).
ALIGN_RECIPE = {"lr": 1e-3, "epoch_fraction": 0.25, "checkpoint_fracs": [1.0], "warmup_frac": 0.03}
MAIN_RECIPE = {"lr": 1e-4, "epoch_fraction": 1.0, "checkpoint_fracs": [0.5, 1.0], "warmup_frac": 0.03}


def get_variant_2b(name: str, enc_source: str = "raddino") -> GeneratorVariant2b:
    """A registered variant; ``enc_source='biomedclipcxr'`` swaps G-ENC's encoder (design 3: only if
    BiomedCLIP-CXR wins the P-gate). The trainable / loss matrices do not depend on the source."""
    if name not in VARIANTS_2B:
        raise KeyError(f"unknown step-2 variant {name!r}; choose from {sorted(VARIANTS_2B)}")
    v = VARIANTS_2B[name]
    if enc_source not in ENC_SOURCES:
        raise KeyError(f"unknown encoder source {enc_source!r}")
    if enc_source != "raddino":
        if not any(b.group == "proj_enc" for b in v.blocks):
            raise ValueError(f"{name} has no encoder block to swap")
        v = dataclasses.replace(v, blocks=tuple(ENC_SOURCES[enc_source] if b.group == "proj_enc" else b
                                                for b in v.blocks))
    return v


def build_projector(block: VisualBlock, hidden: int) -> nn.Module:
    if block.projector == "linear":
        return nn.Linear(block.in_dim, hidden)
    if block.projector == "mlp2x_gelu":
        return nn.Sequential(nn.Linear(block.in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
    raise ValueError(f"unknown projector {block.projector!r}")


class MultiSourceGenerator(XRayGenerator):
    """:class:`XRayGenerator` with a list of (token source, projector) blocks."""

    def __init__(self, llm, tokenizer, variant: GeneratorVariant2b, *, proj_init: Optional[Dict[str, torch.Tensor]] = None,
                 init_seed: int = 0, cls_loss_weight: float = CLS_LOSS_WEIGHT, max_txt_len: int = MAX_TXT_LEN,
                 end_sym: str = END_SYM, n_labels: int = 14):
        nn.Module.__init__(self)
        if not isinstance(variant, GeneratorVariant2b) or not variant.blocks:
            raise ValueError("MultiSourceGenerator needs a step-2 variant with visual blocks")
        names = [b.name for b in variant.blocks]
        if len(set(names)) != len(names):
            raise ValueError("duplicate visual block names")
        self.llm = llm
        self.tokenizer = tokenizer
        self.variant = variant
        hidden = llm.config.hidden_size
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(init_seed) + PROJ_INIT_SEED_OFFSET)
            self.projectors = nn.ModuleDict({b.name: build_projector(b, hidden) for b in variant.blocks})
        for b in variant.blocks:
            if b.init == "minigpt4" and proj_init is not None:
                if b.projector != "linear":
                    raise ValueError("the MiniGPT-4 init applies to the linear EVA projector only")
                with torch.no_grad():
                    self.projectors[b.name].weight.copy_(proj_init["weight"])
                    self.projectors[b.name].bias.copy_(proj_init["bias"])
        self.llama_proj = None        # the EVA projector lives in self.projectors['eva']
        self.classifier = ClassifierHead(hidden, n_labels) if variant.head else None
        self.cls_loss_weight = cls_loss_weight
        self.max_txt_len = max_txt_len
        self.end_ids = tokenizer(end_sym, add_special_tokens=False).input_ids
        self.configure_trainable()

    # -- parameters
    def groups(self) -> Dict[str, List[nn.Parameter]]:
        g: Dict[str, List[nn.Parameter]] = {
            "lora": [p for n, p in self.llm.named_parameters() if self._is_lora(n)],
            "llm_base": [p for n, p in self.llm.named_parameters() if not self._is_lora(n)],
            "proj": [], "proj_enc": [], "proj_cnn": [],
            "head": list(self.classifier.parameters()) if self.classifier is not None else []}
        for b in self.variant.blocks:
            g[b.group] += list(self.projectors[b.name].parameters())
        return g

    def configure_trainable(self) -> None:
        v = self.variant
        bad = set(v.train_groups) - {b.group for b in v.blocks}
        if bad:
            raise ValueError(f"{v.name}: trainable groups {sorted(bad)} have no visual block")
        want = {"lora": v.lora, "head": v.head, "llm_base": False, **{g: g in v.train_groups for g in PROJECTOR_GROUPS}}
        groups = self.groups()
        if v.lora and not groups["lora"]:
            raise RuntimeError(f"{v.name} needs LoRA adapters: call attach_lora() on the LLM first")
        if not v.lora and groups["lora"]:
            raise RuntimeError(f"{v.name} has no LoRA, but the LLM carries adapters")
        for name, params in groups.items():
            for p in params:
                p.requires_grad_(bool(want[name]))

    def projector_state(self, group: str) -> Dict[str, torch.Tensor]:
        b = self._block_of(group)
        return {k: v.detach().cpu().clone() for k, v in self.projectors[b.name].state_dict().items()}

    def _block_of(self, group: str) -> VisualBlock:
        for b in self.variant.blocks:
            if b.group == group:
                return b
        raise KeyError(f"{self.variant.name} has no {group} projector")

    def trainable_state_dict(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """Every projector (frozen ones too, so a checkpoint is self-contained), LoRA and head."""
        out: Dict[str, Dict[str, torch.Tensor]] = {}
        if self.variant.lora:
            out["lora"] = {n: p.detach().cpu().clone() for n, p in self.llm.named_parameters() if self._is_lora(n)}
        for b in self.variant.blocks:
            out[b.group] = self.projector_state(b.group)
        if self.classifier is not None:
            out["head"] = {k: v.detach().cpu().clone() for k, v in self.classifier.state_dict().items()}
        return out

    def load_trainable_state_dict(self, state: Mapping[str, Dict[str, torch.Tensor]]) -> None:
        unknown = set(state) - {"lora", "head", *(b.group for b in self.variant.blocks)}
        if unknown:
            raise RuntimeError(f"checkpoint groups {sorted(unknown)} do not exist in {self.variant.name}")
        if "lora" in state:
            if not self.variant.lora:
                raise RuntimeError(f"{self.variant.name} has no LoRA")
            params = dict(self.llm.named_parameters())
            missing = [n for n in state["lora"] if n not in params]
            if missing or len(state["lora"]) != sum(1 for n in params if self._is_lora(n)):
                raise RuntimeError(f"LoRA state does not match the model ({len(missing)} unknown tensors)")
            with torch.no_grad():
                for n, t in state["lora"].items():
                    params[n].copy_(t.to(params[n].device, params[n].dtype))
        for b in self.variant.blocks:
            if b.group in state:
                self.projectors[b.name].load_state_dict(state[b.group])
        if "head" in state:
            if self.classifier is None:
                raise RuntimeError(f"{self.variant.name} has no classifier head")
            self.classifier.load_state_dict(state["head"])

    def load_projector(self, group: str, tensors: Dict[str, torch.Tensor]) -> None:
        """Initialise one projector from a stage-1 checkpoint (``--init-from-align``)."""
        b = self._block_of(group)
        self.projectors[b.name].load_state_dict(tensors)

    def to_device_(self, device) -> None:
        self.projectors.to(device)
        if self.classifier is not None:
            self.classifier.to(device)

    # -- image path
    def project(self, visual) -> torch.Tensor:
        """``{source: (B, T_b, D_b)}`` -> (B, sum T_b, hidden): each block through its projector, in block order."""
        if isinstance(visual, torch.Tensor):
            if len(self.variant.blocks) != 1:
                raise ValueError(f"{self.variant.name} needs a dict of visual inputs {self.variant.sources}")
            visual = {self.variant.blocks[0].source: visual}
        outs = []
        for b in self.variant.blocks:
            if b.source not in visual:
                raise KeyError(f"missing visual input {b.source!r} for {self.variant.name}")
            x = visual[b.source]
            if tuple(x.shape[1:]) != (b.n_tokens, b.in_dim):
                raise ValueError(f"{b.source}: expected (B, {b.n_tokens}, {b.in_dim}), got {tuple(x.shape)}")
            proj = self.projectors[b.name]
            w = next(proj.parameters())
            outs.append(proj(x.to(w.device, w.dtype)))
        dt = outs[0].dtype
        return torch.cat([o.to(dt) for o in outs], dim=1)

    def classify(self, visual) -> torch.Tensor:
        if self.classifier is None:
            raise RuntimeError(f"{self.variant.name} has no classifier head")
        return self.classifier(self.project(visual).mean(dim=1))


# ------------------------------------------------------------------ data
def derangement(n: int, seed: int) -> np.ndarray:
    """Seeded permutation of range(n) with no fixed point (swapped-image control, design 6)."""
    if n < 2:
        raise ValueError("a derangement needs at least 2 items")
    rng = np.random.default_rng(int(seed))
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


class MultiSourceStudySet:
    """Ordered studies with prompts, labels, targets and features of every visual source.

    ``caches`` maps source -> a cache object with ``rows_for(ids)`` and ``array(kind)``
    (``visual_features.FeatureCache`` for 'qformer', ``feature_cache_2b.ArrayCache`` otherwise).
    ``feature_ids`` (default = ``study_ids``) names the study whose features each row uses (the
    swapped-image control passes a derangement)."""

    def __init__(self, study_ids: Sequence[str], subject_ids: Sequence[str], labels14: np.ndarray,
                 prompts: PromptBuilder, caches: Mapping[str, object], targets: Optional[Dict[str, str]] = None,
                 feature_ids: Optional[Sequence[str]] = None):
        self.study_ids = [str(s) for s in study_ids]
        self.subject_ids = list(subject_ids)
        self.labels14 = labels14
        self.prompts = prompts
        self.caches = dict(caches)
        self.targets = targets
        self.feature_ids = [str(s) for s in (feature_ids if feature_ids is not None else self.study_ids)]
        if len(self.feature_ids) != len(self.study_ids):
            raise ValueError("feature_ids must align with study_ids")
        self._rows = {src: c.rows_for(self.feature_ids) for src, c in self.caches.items()}

    def __len__(self) -> int:
        return len(self.study_ids)

    def visual(self, idx: Sequence[int]) -> Dict[str, torch.Tensor]:
        idx = np.asarray(idx, dtype=np.int64)
        out = {}
        for src, cache in self.caches.items():
            rows = self._rows[src][idx]
            order = np.argsort(rows)
            arr = np.asarray(cache.array(src)[rows[order]], dtype=np.float32)
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            out[src] = torch.from_numpy(arr[inv])
        return out

    def batch(self, idx: Sequence[int]) -> GenBatch:
        idx = np.asarray(idx, dtype=np.int64)
        sids = [self.study_ids[i] for i in idx]
        return GenBatch(study_ids=sids, prompts=[self.prompts.build(s) for s in sids], qformer=self.visual(idx),
                        labels14=torch.from_numpy(np.asarray(self.labels14[idx], dtype=np.float32)),
                        targets=[self.targets[s] for s in sids] if self.targets is not None else None)


def align_subset(n: int, seed: int, fraction: float) -> np.ndarray:
    """Stage-1 studies: the first ceil(fraction * n) positions of the main run's seeded epoch order
    (``generator_data.epoch_order``), i.e. 8,777 of 35,106 at 0.25."""
    from .generator_data import epoch_order

    k = int(np.ceil(fraction * n))
    return epoch_order(n, seed)[:k]
