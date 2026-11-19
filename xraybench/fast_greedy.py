"""Greedy decoding with active-set pruning (and optional continuous batching) for XRayGenerator.

Why. ``XRayGenerator.generate`` calls ``transformers`` ``generate``, which keeps every row of a
batch in the forward pass until the *longest* row stops. Finished rows are fed pad tokens and
cost a full decode step each (P7_EQUIVALENCE.md section 4: mean ~72 new tokens against a 160 cap).
This module decodes the same model with its own loop:

* **prefill**: the inputs are built by :meth:`XRayGenerator.build_sequences` (BOS, prompt halves,
  projected visual tokens, left padding), exactly as in the HF path; one forward of the inner
  ``LlamaModel`` on ``inputs_embeds`` with the 2-D attention mask, HF's position ids
  (``cumsum(mask) - 1``, pads at 1) and ``cache_position = arange(L)``, into a fresh
  ``DynamicCache``. ``lm_head`` is applied to the last position only (HF computes it for all
  positions and keeps the last); logits are cast to fp32 and arg-maxed, as HF greedy does.
* **decode step**: the last token of every *active* row, the mask extended by one column,
  ``position_ids = mask.sum - 1``, ``cache_position = [cache length]``.
* **stopping** (P3/P6, identical to ``StopOnSequences`` + HF EOS + max length): a row is finished
  after the step whose token is EOS, or completes one of ``STOP_SEQUENCES`` ('###' as ``[835]`` or
  ``[2277, 29937]``), or reaches ``max_new_tokens``. Its generated ids are post-processed by
  :func:`finalize_ids`, a copy of the per-row loop in ``XRayGenerator.generate`` (same text,
  ``n_new_tokens`` and ``stop_reason``).
* **pruning**: finished rows are removed from the token vector, the attention mask and every
  layer's K/V (``index_select`` on the batch dim). Left padding is kept: all rows share one
  column axis; leading columns that are padding for *every* remaining row are cut off (those
  columns are masked for everyone, so attention is unchanged; RoPE is applied before caching
  and positions come from the mask, so column shifts do not move positions).
* **continuous batching** (``refill=True``): when at least ``refill_min`` slots are free, the next
  studies of the queue are prefilled separately and merged into the running batch (both sides
  left-padded with zero K/V and zero mask to a common column count, then concatenated on the
  batch dim). Without ``refill`` a new group is admitted only once the active set is empty,
  which reproduces static batches of ``batch_size`` consecutive queue items, just pruned.

Sampling (Experiment 6, optional ``sampling=SamplingConfig(...)``): temperature + top-p with a
per-row seeded generator, so a row's sample does not depend on the batch it is decoded in (up to
the same bf16 batch-composition effects as greedy). Default is greedy (unchanged behaviour).

Determinism: greedy by default; the schedule depends only on the generated tokens. Numerically, a row
is computed in different batch compositions than in the HF path (smaller or mixed batches,
different padding), so bf16/fp16 outputs can differ in the way batch 32 vs 40 vs 48 differ
(P7_EQUIVALENCE.md section 2). In fp32 the outputs match the HF path token for token on the CPU
test model (tests/test_exp2_fast_greedy.py). Inference only; ``scripts/train_generator.py``
does not import this module.

Tested with transformers 4.44 (``DynamicCache`` with ``key_cache``/``value_cache`` lists; a
legacy tuple cache returned by an older model is converted). Works for the 4-bit NF4 + PEFT LoRA
generators (LoRA layers are injected into the base model's modules, so the inner ``LlamaModel``
call includes them) and for G0a (plain fp16 ``LlamaForCausalLM``). Not for EXT (LLaVA-Rad has
its own model class; it stays on its HF path at batch 1).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Hashable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .generator import STOP_SEQUENCES, postprocess

DECODE_LOOPS = ("hf", "pruned", "continuous")


# ------------------------------------------------------------------ sampling (Experiment 6, U5)
@dataclass(frozen=True)
class SamplingConfig:
    """Temperature / nucleus sampling (Experiment 6 self-consistency, DESIGN_DRAFT 4 U5).

    Reproducibility does not depend on batch composition: every row draws its own uniforms from a
    ``numpy`` generator seeded by ``(seed, key)`` (one uniform per decode step), and the token is the
    inverse CDF of the temperature-scaled, top-p-truncated distribution (tokens sorted by
    probability, ties by token id). ``temperature == 0`` is exact arg-max (greedy); a tiny positive
    temperature also reproduces greedy whenever the arg-max is unique (tested)."""

    temperature: float = 0.7
    top_p: float = 0.95
    seed: int = 20261015

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")


def row_rng(seed: int, key) -> "np.random.Generator":
    """Per-row generator: sha256 of (seed, key) -> 128-bit entropy (no Python hash randomisation)."""
    import hashlib

    import numpy as np

    h = hashlib.sha256(f"{int(seed)}|{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:16], "little"))


def sample_tokens(logits: torch.Tensor, cfg: SamplingConfig, uniforms: Sequence[float]) -> torch.Tensor:
    """(B, V) fp32 logits + one uniform per row -> (B,) sampled token ids (see :class:`SamplingConfig`)."""
    if cfg.temperature == 0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits.float() / cfg.temperature, dim=-1)
    # sort by probability descending, ties broken by token id (stable sort of -p over ascending ids)
    sp, si = torch.sort(probs, dim=-1, descending=True, stable=True)
    cum = sp.cumsum(dim=-1)
    keep = (cum - sp) < cfg.top_p                          # the smallest prefix whose mass reaches top_p
    keep[:, 0] = True
    sp = sp * keep
    cum = sp.cumsum(dim=-1)
    u = torch.as_tensor(list(uniforms), dtype=cum.dtype, device=cum.device)[:, None] * cum[:, -1:]
    idx = torch.searchsorted(cum, u, right=True).clamp_(max=sp.shape[-1] - 1)
    # never land on a dropped (zero-mass) position
    n_keep = keep.sum(dim=-1, keepdim=True) - 1
    idx = torch.minimum(idx, n_keep)
    return si.gather(-1, idx).squeeze(-1)


# ------------------------------------------------------------------ per-row stopping / output
def is_finished(ids: Sequence[int], eos_id: int, stops, max_new_tokens: int) -> bool:
    """HF stopping after appending ``ids[-1]``: EOS, a completed stop sequence, or the length cap."""
    if len(ids) >= max_new_tokens or ids[-1] == eos_id:
        return True
    return any(len(ids) >= len(s) and tuple(ids[-len(s):]) == tuple(s) for s in stops)


def finalize_ids(ids: Sequence[int], tokenizer, stops=STOP_SEQUENCES, mode: str = "split_stop") -> Dict[str, object]:
    """The per-row post-processing of ``XRayGenerator.generate`` (kept identical on purpose)."""
    out, reason = [], "max_new_tokens"
    for t in ids:
        out.append(t)
        if t == tokenizer.eos_token_id:
            reason = "eos"
            out.pop()
            break
        if any(tuple(out[-len(s):]) == tuple(s) for s in stops if len(out) >= len(s)):
            reason = "stop_sequence"
            break
    n_new = len(out) + (1 if reason == "eos" else 0)
    text = postprocess(tokenizer.decode(out, skip_special_tokens=True), mode)
    return {"text": text, "n_new_tokens": n_new, "stop_reason": reason}


# ------------------------------------------------------------------ KV-cache helpers
def _as_dynamic(cache):
    from transformers.cache_utils import DynamicCache

    if isinstance(cache, DynamicCache):
        return cache
    return DynamicCache.from_legacy_cache(cache)          # legacy tuple-of-tuples


def _cache_map(cache, fn) -> None:
    for i in range(len(cache.key_cache)):
        cache.key_cache[i] = fn(cache.key_cache[i])
        cache.value_cache[i] = fn(cache.value_cache[i])
    cache._seen_tokens = cache.key_cache[0].shape[-2] if cache.key_cache else 0


def _left_pad_cols(t: torch.Tensor, n: int) -> torch.Tensor:
    """Left-pad dim -2 (K/V: (B, heads, cols, d)) or dim -1 (mask: (B, cols)) with zeros."""
    if n == 0:
        return t
    return F.pad(t, (n, 0)) if t.dim() == 2 else F.pad(t, (0, 0, n, 0))


@dataclass
class _Active:
    keys: List[Hashable]
    ids: List[List[int]]
    last: torch.Tensor          # (B,) token generated last, not yet fed
    mask: torch.Tensor          # (B, C) long
    cache: object               # DynamicCache with C columns

    def __len__(self):
        return len(self.keys)

    def select(self, rows: List[int]) -> None:
        idx = torch.as_tensor(rows, dtype=torch.long, device=self.mask.device)
        self.keys = [self.keys[r] for r in rows]
        self.ids = [self.ids[r] for r in rows]
        self.last = self.last.index_select(0, idx)
        self.mask = self.mask.index_select(0, idx)
        _cache_map(self.cache, lambda t: t.index_select(0, idx.to(t.device)))
        self.trim()

    def trim(self) -> None:
        """Drop leading columns that are padding for every row."""
        if not len(self):
            return
        used = self.mask.any(dim=0).nonzero()
        start = int(used[0]) if used.numel() else 0
        if start > 0:
            self.mask = self.mask[:, start:]
            _cache_map(self.cache, lambda t: t[:, :, start:, :])

    def merge(self, other: "_Active") -> None:
        c_self, c_other = self.mask.shape[1], other.mask.shape[1]
        c = max(c_self, c_other)
        self.keys += other.keys
        self.ids += other.ids
        self.last = torch.cat([self.last, other.last.to(self.last.device)])
        self.mask = torch.cat([_left_pad_cols(self.mask, c - c_self), _left_pad_cols(other.mask, c - c_other)])
        for i in range(len(self.cache.key_cache)):
            for store, src in ((self.cache.key_cache, other.cache.key_cache),
                               (self.cache.value_cache, other.cache.value_cache)):
                store[i] = torch.cat([_left_pad_cols(store[i], c - c_self),
                                      _left_pad_cols(src[i].to(store[i].device), c - c_other)])
        self.cache._seen_tokens = c
        self.trim()


@dataclass
class DecodeStats:
    """Aggregate counters (no text). ``row_steps`` = sum over forwards of active rows; the HF
    path costs ``sum over batches of batch_size x longest row`` row-steps for the same studies."""
    prefills: int = 0
    prefill_rows: int = 0
    decode_steps: int = 0
    row_steps: int = 0
    max_active: int = 0
    max_columns: int = 0
    admissions_while_active: int = 0
    new_tokens: int = 0
    by_reason: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return dict(self.__dict__)


# ------------------------------------------------------------------ decoder
class FastGreedyDecoder:
    """Greedy decoding of an :class:`xraybench.generator.XRayGenerator` with active-set pruning."""

    def __init__(self, model, *, stops=STOP_SEQUENCES, sampling: Optional[SamplingConfig] = None):
        self.model = model
        self.sampling = sampling
        self._rngs: Dict[Hashable, object] = {}
        self.tok = model.tokenizer
        llm = model.llm
        self.base = llm.get_base_model() if hasattr(llm, "get_base_model") else llm   # PEFT -> LlamaForCausalLM
        self.inner = self.base.model                                                 # LlamaModel
        self.stops = tuple(tuple(s) for s in stops)
        self.eos = self.tok.eos_token_id

    # -- model calls
    def _logits_last(self, hidden: torch.Tensor) -> torch.Tensor:
        """``hidden`` (B, 1, H) -> fp32 logits (B, V), as ``LlamaForCausalLM.forward``."""
        tp = getattr(self.base.config, "pretraining_tp", 1)
        if tp > 1:
            slices = self.base.lm_head.weight.split(self.base.config.vocab_size // tp, dim=0)
            logits = torch.cat([F.linear(hidden, s) for s in slices], dim=-1)
        else:
            logits = self.base.lm_head(hidden)
        return logits.float()[:, -1, :]

    def _choose(self, logits: torch.Tensor, keys: Sequence[Hashable]) -> torch.Tensor:
        """Greedy arg-max, or one seeded sample per row (``sampling``)."""
        if self.sampling is None:
            return logits.argmax(dim=-1)
        us = []
        for k in keys:
            if k not in self._rngs:
                self._rngs[k] = row_rng(self.sampling.seed, k)
            us.append(float(self._rngs[k].random()))
        return sample_tokens(logits, self.sampling, us)

    def _prefill(self, keys, prompts, qformer) -> _Active:
        from transformers.cache_utils import DynamicCache

        m = self.model
        img = m.project(qformer) if m.variant.use_image else None
        embeds, mask, _, _ = m.build_sequences(prompts, img, None, pad_side="left")
        pos = mask.long().cumsum(-1) - 1
        pos.masked_fill_(mask == 0, 1)
        L = embeds.shape[1]
        out = self.inner(inputs_embeds=embeds, attention_mask=mask, position_ids=pos,
                         past_key_values=DynamicCache(), use_cache=True,
                         cache_position=torch.arange(L, device=embeds.device), return_dict=True)
        nxt = self._choose(self._logits_last(out.last_hidden_state[:, -1:, :]), list(keys))
        return _Active(list(keys), [[t] for t in nxt.tolist()], nxt, mask, _as_dynamic(out.past_key_values))

    def _step(self, st: _Active) -> None:
        B, C = st.mask.shape
        mask = torch.cat([st.mask, st.mask.new_ones((B, 1))], dim=1)
        pos = mask.long().sum(-1, keepdim=True) - 1
        out = self.inner(input_ids=st.last[:, None], attention_mask=mask, position_ids=pos,
                         past_key_values=st.cache, use_cache=True,
                         cache_position=torch.tensor([C], dtype=torch.long, device=mask.device), return_dict=True)
        st.cache = _as_dynamic(out.past_key_values)
        st.mask = mask
        nxt = self._choose(self._logits_last(out.last_hidden_state[:, -1:, :]), st.keys)
        st.last = nxt
        for r, t in enumerate(nxt.tolist()):
            st.ids[r].append(t)

    # -- main loop
    @torch.no_grad()
    def generate(self, keys: Sequence[Hashable], fetch: Callable[[List[Hashable]], Tuple[Sequence, Optional[torch.Tensor]]],
                 *, batch_size: int, max_new_tokens: Optional[int] = None, refill: bool = False,
                 refill_min: Optional[int] = None, on_admit: Optional[Callable[[], None]] = None,
                 on_finish: Optional[Callable[[Hashable, Dict[str, object]], None]] = None,
                 ) -> Tuple[Dict[Hashable, Dict[str, object]], DecodeStats]:
        """Decode every key of ``keys`` (queue order). ``fetch(list_of_keys) -> (prompts, qformer)``
        supplies the inputs of the rows being admitted. Returns ``{key: {text, n_new_tokens,
        stop_reason}}`` and aggregate :class:`DecodeStats`.

        ``refill=False`` (``--decode-loop pruned``): groups of ``batch_size`` consecutive keys,
        each decoded with pruning until empty. ``refill=True`` (``continuous``): free slots are
        refilled from the queue whenever at least ``refill_min`` (default ``max(1, batch_size // 8)``)
        are free."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if len(set(keys)) != len(keys):
            raise ValueError("keys must be unique")
        m = self.model
        max_new = max_new_tokens or m.variant.max_new_tokens
        if max_new < 1:
            raise ValueError("max_new_tokens must be >= 1")
        refill_min = max(1, batch_size // 8) if refill_min is None else max(1, int(refill_min))
        mode = m.variant.postprocess
        was_training = m.training
        m.eval()
        queue = deque(keys)
        results: Dict[Hashable, Dict[str, object]] = {}
        stats = DecodeStats()
        st: Optional[_Active] = None

        def retire(state: _Active) -> None:
            keep = []
            for r, ids in enumerate(state.ids):
                if is_finished(ids, self.eos, self.stops, max_new):
                    res = finalize_ids(ids, self.tok, self.stops, mode)
                    results[state.keys[r]] = res
                    stats.new_tokens += res["n_new_tokens"]
                    stats.by_reason[res["stop_reason"]] = stats.by_reason.get(res["stop_reason"], 0) + 1
                    if on_finish is not None:
                        on_finish(state.keys[r], res)
                else:
                    keep.append(r)
            if len(keep) < len(state):
                state.select(keep)

        try:
            while True:
                n_active = len(st) if st is not None else 0
                free = batch_size - n_active
                if queue and (n_active == 0 or (refill and free >= refill_min)):
                    take = [queue.popleft() for _ in range(min(free, len(queue)))]
                    prompts, qformer = fetch(take)
                    new = self._prefill(take, prompts, qformer)
                    stats.prefills += 1
                    stats.prefill_rows += len(take)
                    stats.admissions_while_active += int(n_active > 0)
                    retire(new)                         # first token may already stop a row
                    if len(new):
                        if st is None or not len(st):
                            st = new
                        else:
                            st.merge(new)
                    if on_admit is not None:
                        on_admit()
                    continue                            # re-check: more slots may be free
                if n_active == 0:
                    break                               # queue empty and nothing active
                self._step(st)
                stats.decode_steps += 1
                stats.row_steps += len(st)
                stats.max_active = max(stats.max_active, len(st))
                stats.max_columns = max(stats.max_columns, int(st.mask.shape[1]))
                retire(st)
        finally:
            if was_training:
                m.train()
        missing = [k for k in keys if k not in results]
        if missing:
            raise RuntimeError(f"fast greedy decoding lost {len(missing)} rows")
        return results, stats


def generate(model, prompts: Sequence, qformer: Optional[torch.Tensor] = None, *, max_new_tokens: Optional[int] = None,
             stops=STOP_SEQUENCES, batch_size: Optional[int] = None, refill: bool = False,
             refill_min: Optional[int] = None, sampling: Optional[SamplingConfig] = None,
             keys: Optional[Sequence[Hashable]] = None) -> List[Dict[str, object]]:
    """Drop-in for ``XRayGenerator.generate(prompts, qformer, max_new_tokens=...)``: same list of
    per-study dicts, in input order. ``batch_size`` defaults to ``len(prompts)`` (one pruned batch)."""
    n = len(prompts)
    if n == 0:
        return []

    names = list(keys) if keys is not None else list(range(n))
    pos = {k: i for i, k in enumerate(names)}

    def fetch(rows):
        idx = [pos[r] for r in rows]
        q = qformer[idx] if qformer is not None else None
        return [prompts[i] for i in idx], q

    res, _ = FastGreedyDecoder(model, stops=stops, sampling=sampling).generate(
        names, fetch, batch_size=batch_size or n, max_new_tokens=max_new_tokens, refill=refill,
        refill_min=refill_min)
    return [res[k] for k in names]
