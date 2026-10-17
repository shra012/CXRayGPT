"""Report generator: cached Q-Former features -> llama_proj -> Vicuna_Radiology (4-bit NF4 + LoRA).

DESIGN.md section 2 / ARCHITECTURE.md sections 1.5-1.7 and 3, re-implemented on cached
features (ViT and Q-Former are frozen in every G-variant, so their outputs come from
``scripts/cache_visual_features.py``):

    q (B, 32, 768) --llama_proj--> img (B, 32, 4096) --+--> mean over 32 -> LN -> Dropout(0.1) -> Linear(14)  [BCE]
                                                       +--> [BOS] prompt_before | img | prompt_after | target ###  [LM]

* LLM: Vicuna_Radiology 7B, frozen, ``BitsAndBytesConfig(load_in_4bit, nf4, double quant,
  bf16 compute)``, ``prepare_model_for_kbit_training`` with gradient checkpointing
  (non-reentrant). LoRA r 16 / alpha 32 / dropout 0.05 on q,k,v,o,gate,up,down of all 32 layers
  (39,976,960 parameters at 7B, as legacy), when the variant has LoRA.
* Losses: BCE = mean BCE (no pos_weight) on the 14 U-Zero labels; LM = causal cross-entropy on
  target tokens only (BOS, prompt, image and padding positions are -100). Total = 2 BCE + LM
  when both are on (legacy ``cls_loss_weight``), otherwise whichever is on.
* Target: ``report_target`` tokenised without special tokens, truncated to 160 tokens, then
  the ``###`` end symbol appended (so the stop symbol is always trained).
* Sequence assembly follows upstream ``prompt_wrap`` + ``forward``: BOS, then the text before
  ``<ImageHere>`` and the text after it tokenised separately without special tokens, the 32
  image embeddings between them, then the target. Per-sample prompts may differ (injected
  labels), so sequences are built per sample and padded (right for training, left for
  generation).
* Decoding (P3): greedy, ``max_new_tokens`` 160, stop at ``###`` (token ids [835] or
  [2277, 29937], as upstream) or EOS, no repetition penalty.

The trainable modules per variant come from ``xraybench.generator_prompts.VARIANTS`` and are
checked against ``TRAINABLE_MATRIX`` (DESIGN.md section 2) by :meth:`XRayGenerator.trainable_groups`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .cached_classifiers import ClassifierHead
from .generator_prompts import GeneratorVariant, PromptParts

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
CLS_LOSS_WEIGHT = 2.0
MAX_TXT_LEN = 160
END_SYM = "###"
STOP_SEQUENCES = ((835,), (2277, 29937))     # '###' as one or two tokens (upstream StoppingCriteriaSub)


# ------------------------------------------------------------------ loading
def load_tokenizer(path):
    from transformers import LlamaTokenizer

    tok = LlamaTokenizer.from_pretrained(str(path), use_fast=False)
    tok.pad_token = tok.eos_token          # upstream: pad = eos (labels are built explicitly)
    return tok


def load_vicuna(path, *, quantize_4bit: bool = True, compute_dtype=torch.bfloat16, device_map=None,
                for_training: bool = True, gradient_checkpointing: bool = True, torch_dtype=None):
    """Vicuna_Radiology as frozen 4-bit NF4 (double quantisation, ``compute_dtype`` compute).

    ``for_training`` applies ``prepare_model_for_kbit_training`` (non-quantised weights to fp32,
    input grads, gradient checkpointing with ``use_reentrant=False``)."""
    from transformers import BitsAndBytesConfig, LlamaForCausalLM

    kwargs = {"low_cpu_mem_usage": True}
    if quantize_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype)
        kwargs["torch_dtype"] = torch_dtype or compute_dtype
        kwargs["device_map"] = device_map or {"": 0}
    else:
        kwargs["torch_dtype"] = torch_dtype or torch.float16
        if device_map is not None:
            kwargs["device_map"] = device_map
    llm = LlamaForCausalLM.from_pretrained(str(path), **kwargs)
    for p in llm.parameters():
        p.requires_grad_(False)
    if for_training:
        llm = prepare_for_training(llm, quantized=quantize_4bit, gradient_checkpointing=gradient_checkpointing)
    return llm


def prepare_for_training(llm, *, quantized: bool, gradient_checkpointing: bool = True):
    gc_kwargs = {"use_reentrant": False}
    if quantized:
        from peft import prepare_model_for_kbit_training

        llm = prepare_model_for_kbit_training(llm, use_gradient_checkpointing=gradient_checkpointing,
                                              gradient_checkpointing_kwargs=gc_kwargs)
    elif gradient_checkpointing:
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
    llm.config.use_cache = False
    return llm


def attach_lora(llm, r: int = LORA_R, alpha: int = LORA_ALPHA, dropout: float = LORA_DROPOUT,
                targets: Sequence[str] = LORA_TARGETS):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none", task_type="CAUSAL_LM",
                     target_modules=list(targets))
    return get_peft_model(llm, cfg)


# ------------------------------------------------------------------ batches
@dataclass
class GenBatch:
    study_ids: List[str]
    prompts: List[PromptParts]
    qformer: Optional[torch.Tensor] = None       # (B, 32, 768)
    labels14: Optional[torch.Tensor] = None      # (B, 14) float, U-Zero
    targets: Optional[List[str]] = None          # report_target text (never logged)


class StopOnSequences:
    """Per-row stopping on any of the stop token sequences (transformers >= 4.39 API)."""

    def __init__(self, stops: Sequence[Sequence[int]]):
        self.stops = [torch.tensor(s) for s in stops]

    def __call__(self, input_ids: torch.LongTensor, scores, **kwargs) -> torch.BoolTensor:
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for s in self.stops:
            n = len(s)
            if input_ids.shape[1] >= n:
                done |= (input_ids[:, -n:] == s.to(input_ids.device)).all(dim=1)
        return done


def _criteria(stops):
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _Wrap(StoppingCriteria):
        def __init__(self, inner):
            self.inner = inner

        def __call__(self, input_ids, scores, **kwargs):
            return self.inner(input_ids, scores, **kwargs)

    return StoppingCriteriaList([_Wrap(StopOnSequences(stops))])


# ------------------------------------------------------------------ model
class XRayGenerator(nn.Module):
    def __init__(self, llm, tokenizer, variant: GeneratorVariant, *, qformer_dim: int = 768,
                 proj_init: Optional[Dict[str, torch.Tensor]] = None, cls_loss_weight: float = CLS_LOSS_WEIGHT,
                 max_txt_len: int = MAX_TXT_LEN, end_sym: str = END_SYM, n_labels: int = 14):
        super().__init__()
        self.llm = llm
        self.tokenizer = tokenizer
        self.variant = variant
        hidden = llm.config.hidden_size
        self.llama_proj = nn.Linear(qformer_dim, hidden) if variant.use_image else None
        if self.llama_proj is not None and proj_init is not None:
            with torch.no_grad():
                self.llama_proj.weight.copy_(proj_init["weight"])
                self.llama_proj.bias.copy_(proj_init["bias"])
        self.classifier = ClassifierHead(hidden, n_labels) if variant.head else None
        self.cls_loss_weight = cls_loss_weight
        self.max_txt_len = max_txt_len
        self.end_ids = tokenizer(end_sym, add_special_tokens=False).input_ids
        self.configure_trainable()

    # -- parameters
    def _is_lora(self, name: str) -> bool:
        return "lora_" in name

    def groups(self) -> Dict[str, List[nn.Parameter]]:
        g = {"lora": [p for n, p in self.llm.named_parameters() if self._is_lora(n)],
             "llm_base": [p for n, p in self.llm.named_parameters() if not self._is_lora(n)],
             "proj": list(self.llama_proj.parameters()) if self.llama_proj is not None else [],
             "head": list(self.classifier.parameters()) if self.classifier is not None else []}
        return g

    def configure_trainable(self) -> None:
        v = self.variant
        want = {"lora": v.lora, "proj": v.train_proj, "head": v.head, "llm_base": False}
        groups = self.groups()
        if v.lora and not groups["lora"]:
            raise RuntimeError(f"{v.name} needs LoRA adapters: call attach_lora() on the LLM first")
        if not v.lora and groups["lora"]:
            raise RuntimeError(f"{v.name} has no LoRA, but the LLM carries adapters")
        for name, params in groups.items():
            for p in params:
                p.requires_grad_(bool(want[name]))

    def trainable_groups(self) -> frozenset:
        return frozenset(n for n, ps in self.groups().items() if any(p.requires_grad for p in ps))

    def parameter_counts(self) -> Dict[str, int]:
        return {n: int(sum(p.numel() for p in ps)) for n, ps in self.groups().items()}

    def trainable_state_dict(self) -> Dict[str, Dict[str, torch.Tensor]]:
        out: Dict[str, Dict[str, torch.Tensor]] = {}
        if self.variant.lora:
            out["lora"] = {n: p.detach().cpu().clone() for n, p in self.llm.named_parameters() if self._is_lora(n)}
        if self.llama_proj is not None:
            out["proj"] = {k: v.detach().cpu().clone() for k, v in self.llama_proj.state_dict().items()}
        if self.classifier is not None:
            out["head"] = {k: v.detach().cpu().clone() for k, v in self.classifier.state_dict().items()}
        return out

    def load_trainable_state_dict(self, state: Dict[str, Dict[str, torch.Tensor]]) -> None:
        if "lora" in state:
            params = dict(self.llm.named_parameters())
            missing = [n for n in state["lora"] if n not in params]
            if missing or len(state["lora"]) != sum(1 for n in params if self._is_lora(n)):
                raise RuntimeError(f"LoRA state does not match the model ({len(missing)} unknown tensors)")
            with torch.no_grad():
                for n, t in state["lora"].items():
                    params[n].copy_(t.to(params[n].device, params[n].dtype))
        if "proj" in state and self.llama_proj is not None:
            self.llama_proj.load_state_dict(state["proj"])
        if "head" in state and self.classifier is not None:
            self.classifier.load_state_dict(state["head"])

    # -- pieces
    @property
    def device(self) -> torch.device:
        return self.llm.get_input_embeddings().weight.device

    def embed(self, ids: Sequence[int]) -> torch.Tensor:
        emb = self.llm.get_input_embeddings()
        t = torch.as_tensor(list(ids), dtype=torch.long, device=emb.weight.device)
        return emb(t)

    def project(self, qformer: torch.Tensor) -> torch.Tensor:
        q = qformer.to(self.llama_proj.weight.device, self.llama_proj.weight.dtype)
        return self.llama_proj(q)

    def classify(self, qformer: torch.Tensor) -> torch.Tensor:
        if self.classifier is None:
            raise RuntimeError(f"{self.variant.name} has no classifier head")
        img = self.project(qformer)
        return self.classifier(img.mean(dim=1))

    def _tok(self, text: str) -> List[int]:
        return self.tokenizer(text, add_special_tokens=False).input_ids if text else []

    def target_ids(self, text: str) -> List[int]:
        return self._tok(str(text).strip())[: self.max_txt_len] + list(self.end_ids)

    def build_sequences(self, prompts: Sequence[PromptParts], img: Optional[torch.Tensor],
                        targets: Optional[Sequence[str]], pad_side: str) -> Tuple[torch.Tensor, torch.Tensor,
                                                                                  Optional[torch.Tensor], Dict]:
        """inputs_embeds (B, L, H), attention_mask (B, L), labels (B, L) or None, token stats."""
        bos = self.tokenizer.bos_token_id
        seqs, labs, n_target = [], [], 0
        for i, p in enumerate(prompts):
            if p.has_image != (img is not None):
                raise ValueError("prompt/image mismatch: image tokens present iff the template has <ImageHere>")
            pieces = [self.embed([bos] + self._tok(p.before))]
            n_prefix = pieces[0].shape[0]
            if p.has_image:
                pieces.append(img[i].to(pieces[0].dtype))
                pieces.append(self.embed(self._tok(p.after)) if p.after else pieces[0][:0])
                n_prefix += img.shape[1] + pieces[-1].shape[0]
            lab = [-100] * n_prefix
            if targets is not None:
                t_ids = self.target_ids(targets[i])
                pieces.append(self.embed(t_ids))
                lab += t_ids
                n_target += len(t_ids)
            seqs.append(torch.cat(pieces, dim=0))
            labs.append(lab)
        L = max(s.shape[0] for s in seqs)
        H = seqs[0].shape[1]
        B = len(seqs)
        embeds = seqs[0].new_zeros((B, L, H))
        mask = torch.zeros((B, L), dtype=torch.long, device=embeds.device)
        labels = torch.full((B, L), -100, dtype=torch.long, device=embeds.device) if targets is not None else None
        for i, s in enumerate(seqs):
            n = s.shape[0]
            sl = slice(0, n) if pad_side == "right" else slice(L - n, L)
            embeds[i, sl] = s
            mask[i, sl] = 1
            if labels is not None:
                labels[i, sl] = torch.as_tensor(labs[i], dtype=torch.long, device=embeds.device)
        stats = {"n_seq_tokens": int(mask.sum()), "n_target_tokens": n_target, "max_len": L, "batch": B}
        return embeds, mask, labels, stats

    # -- training step
    def forward(self, batch: GenBatch, components: Optional[Sequence[str]] = None) -> Dict[str, object]:
        """Losses of the variant (or the ``components`` subset; tests use it to isolate paths)."""
        comps = tuple(self.variant.losses if components is None else components)
        bad = set(comps) - set(self.variant.losses)
        if bad:
            raise ValueError(f"{self.variant.name} has no {sorted(bad)} loss")
        img = self.project(batch.qformer) if self.variant.use_image else None
        out: Dict[str, object] = {"bce": None, "lm": None, "logits": None, "stats": {}}
        if "bce" in comps:
            logits = self.classifier(img.mean(dim=1))
            out["logits"] = logits
            out["bce"] = F.binary_cross_entropy_with_logits(logits.float(), batch.labels14.to(logits.device).float())
        if "lm" in comps:
            embeds, mask, labels, stats = self.build_sequences(batch.prompts, img, batch.targets, pad_side="right")
            res = self.llm(inputs_embeds=embeds, attention_mask=mask, labels=labels, return_dict=True, use_cache=False)
            out["lm"] = res.loss
            out["stats"] = stats
        if out["bce"] is not None and out["lm"] is not None:
            out["loss"] = self.cls_loss_weight * out["bce"] + out["lm"]
        else:
            out["loss"] = out["bce"] if out["bce"] is not None else out["lm"]
        return out

    # -- generation
    @torch.no_grad()
    def generate(self, prompts: Sequence[PromptParts], qformer: Optional[torch.Tensor] = None, *,
                 max_new_tokens: Optional[int] = None, stops=STOP_SEQUENCES) -> List[Dict[str, object]]:
        """Greedy decoding; returns per-study dicts {text, n_new_tokens, stop_reason}."""
        from transformers import GenerationConfig

        was_training = self.training
        self.eval()
        max_new = max_new_tokens or self.variant.max_new_tokens
        img = self.project(qformer) if self.variant.use_image else None
        embeds, mask, _, _ = self.build_sequences(prompts, img, None, pad_side="left")
        tok = self.tokenizer
        gcfg = GenerationConfig(max_new_tokens=max_new, do_sample=False, num_beams=1, repetition_penalty=1.0,
                                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                                bos_token_id=tok.bos_token_id, use_cache=True)
        use_cache_before = getattr(self.llm.config, "use_cache", None)
        self.llm.config.use_cache = True
        try:
            out = self.llm.generate(inputs_embeds=embeds, attention_mask=mask, generation_config=gcfg,
                                    stopping_criteria=_criteria(stops))
        finally:
            self.llm.config.use_cache = use_cache_before
            if was_training:
                self.train()
        results = []
        for row in out.tolist():
            ids, reason = [], "max_new_tokens"
            for t in row:
                ids.append(t)
                if t == tok.eos_token_id:
                    reason = "eos"
                    ids.pop()
                    break
                if any(tuple(ids[-len(s):]) == tuple(s) for s in stops if len(ids) >= len(s)):
                    reason = "stop_sequence"
                    break
            n_new = len(ids) + (1 if reason == "eos" else 0)
            text = postprocess(tok.decode(ids, skip_special_tokens=True), self.variant.postprocess)
            results.append({"text": text, "n_new_tokens": n_new, "stop_reason": reason})
        return results


def cast_nonquantized_(module: nn.Module, dtype: torch.dtype) -> Dict[str, int]:
    """P7 inference setting: cast every floating-point *parameter* that is not 4-bit packed to ``dtype``.

    Covers ``llama_proj``, the classifier head, LoRA A/B, RMSNorm weights, the input embeddings
    and ``lm_head``. bitsandbytes ``Params4bit`` are stored as uint8 and are skipped (they are not
    floating point). Buffers (e.g. the rotary ``inv_freq``) are left untouched. Inference only.
    Returns counts {"cast": n_tensors_cast, "kept": n_tensors_not_cast}."""
    cast = kept = 0
    for p in module.parameters():
        if p.is_floating_point() and p.dtype != dtype and type(p).__name__ != "Params4bit":
            p.data = p.data.to(dtype)
            cast += 1
        else:
            kept += 1
    return {"cast": cast, "kept": kept}


def prompt_lengths(tokenizer, prompts: Sequence[PromptParts], n_image_tokens: int = 32) -> List[int]:
    """Number of input positions per prompt as built by :meth:`XRayGenerator.build_sequences` for
    generation (BOS + text before + image tokens + text after)."""
    out = []
    for p in prompts:
        n = 1 + len(tokenizer(p.before, add_special_tokens=False).input_ids if p.before else [])
        if p.has_image:
            n += n_image_tokens + len(tokenizer(p.after, add_special_tokens=False).input_ids if p.after else [])
        out.append(n)
    return out


def length_buckets(lengths: Sequence[int], batch_size: int, bucketing: bool = True) -> List[List[int]]:
    """Batches of row indices. With ``bucketing`` the rows are stably sorted by prompt length
    (ties keep the input order) and cut into consecutive batches, so each batch pads to a
    near-uniform length (P7). Without it, consecutive input order. Every index appears once;
    callers write results back by index, so the output order never depends on bucketing."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i)) if bucketing else list(range(len(lengths)))
    return [order[s: s + batch_size] for s in range(0, len(order), batch_size)]


def postprocess(text: str, mode: str = "split_stop") -> str:
    """Cut at the first '###'. ``xraygpt_upstream`` also applies upstream ``Chat.answer`` cleanup."""
    text = text.split(END_SYM)[0]
    if mode == "xraygpt_upstream":
        text = text.split("Doctor:")[-1]
        text = text.replace("ChatDoctor", "XrayGPT")
    return text.strip()


def checkpoint_payload(model: XRayGenerator, *, step: int, total_steps: int, tag: str, extra: Dict) -> Dict:
    return {"trainable_state": model.trainable_state_dict(), "variant": model.variant.name, "step": step,
            "total_steps": total_steps, "tag": tag, **extra}


def load_checkpoint(path: Path) -> Dict:
    return torch.load(path, map_location="cpu", weights_only=True)
