# Experiment 2: P7 equivalence check (bf16 generation settings)

Status: **PASS. Use bf16 at batch 40** (2026-10-17). Batch 48 exceeded the VRAM limit, so
the P7 addendum of the same date (`PROTOCOL_AMENDMENTS.md`) sets the batch to 40.

Scope:
- Val only. No test access (`experiments/test_access_log.csv` does not exist).
- Population: the same 200 val-selection-subset studies as the G-SMOKE generation (first 200
  rows of `val_selection_subset.csv`).
- Checkpoint: the smoke checkpoint `smoke_step211`. Prompt labels are U-Zero reference
  labels, which P6(8) allows for smoke pipeline checks only.
- Everything here is an aggregate. Generated texts stay in the git-ignored
  `runs/smoke_20261016T235126Z/generations*/` and were not read; they were compared only
  through CheXbert labels and string equality.
- Raw aggregates: `runs/smoke_20261016T235126Z/generations_p7/p7_equivalence_aggregates.json`.

## 1. Settings compared

| Run | Non-quantised modules | Batch | Prompt-length bucketing | Decoding | Code |
|---|---|---:|---|---|---|
| **Reference** (G-SMOKE) | fp32 (P6(6)) | 16 | no | greedy, 160 new tokens, stop `###`/EOS | `4e8a587` as recorded = `1d85cf3` after the 2026-10-17 rewrite (`experiments/COMMIT_MAP.md`) |
| **P7 candidate** | bf16 (proj, head, LoRA, norms, embeddings, lm_head) | **40** | yes | identical | `e0b6567` |

- The 4-bit NF4 weights, bf16 compute dtype and bf16 autocast are the same in both runs.
- Implementation, all in `scripts/generate_reports.py` and `xraybench/generator.py`:
  - `--nonquant-dtype`, `--length-bucketing` (output order unchanged), `--vram-cap-mib`;
  - `torch.cuda.empty_cache()` between batches.
- Unit tests: `tests/test_exp2_generation_p7.py` (base env and xrb-llm) and
  `test_exp2_generator_llm.TestScripts.test_p7_bucketing_and_bf16`.
  - In fp32, bucketed output equals unbucketed output, in the same study order.
  - bf16 runs and is recorded in the run record.
  - The P7 defaults apply when no flags are given.
- Test results: base-env pytest 211 passed / 16 skipped; xrb-llm `test_exp2_*` 50 OK.

## 2. Equivalence (P7 rule: CheXbert label agreement ≥ 98%, bf16 vs fp32)

Reports were labelled with CheXbert (`scripts/chexbert_label.py`, pinned weights, fp32, CPU,
xraygpt env) and compared cell by cell over 200 studies × 14 labels.

| Quantity | bf16 b40 (P7) | bf16 b32 | bf16 b48 (spilled; see §3) |
|---|---:|---:|---:|
| **CheXbert cell agreement, 4-class** (blank/pos/neg/uncertain) | **98.39%** | 98.54% | 98.46% |
| CheXbert cell agreement, binary U-Zero (positive vs rest) | 98.96% | 99.18% | 99.07% |
| Studies with all 14 labels identical | 88.5% | 89.0% | 89.5% |
| ... among studies whose text differs | 67.1% | 71.4% | 70.4% |
| Lowest per-label agreement, 4-class | 94.5% (Cardiomegaly) | 95.0% (Cardiomegaly) | 96.5% |
| Positive-label F1 vs reference labels (U-Zero) | 0.956 | 0.965 | 0.961 |
| CheXbert positive rate over 14 labels (reference 11.82%) | 11.79% | 11.86% | 11.82% |
| **Exact text match** | **65.0%** | 61.5% | 64.5% |
| Same number of new tokens | 67.0% | 63.5% | 65.5% |
| Mean new tokens (reference 71.5) | 72.3 | 72.7 | 73.7 |
| Stop reasons, `###` / max tokens (reference 197/3) | 197/3 | 198/2 | 197/3 |
| Empty outputs | 0 | 0 | 0 |

**Decision under P7: agreement is 98.39% ≥ 98%, so bf16 is used.** The binary agreement
(99.0%) also passes.

Caveats:
- The margin is small: 0.39 points on the stricter 4-class definition.
- The reference ran fp32 at batch 16 without bucketing. The comparison therefore measures
  the whole P7 change (dtype, batch composition and padding), which is what will be used. It
  does not isolate the dtype.
  - About a third of the texts differ.
  - The texts differ about as much between bf16 at batch 32, 40 and 48 as they do against
    the reference. This fits greedy decoding that is sensitive to small numerical changes:
    once one token flips, the rest of the text diverges. It does not point to a systematic
    bias. The positive rate and mean length are unchanged.
- No fp32 control at batch 40 was run (a batch-composition-only control), so the dtype
  effect is not isolated.
- This is a 0.709 macro-AUROC smoke checkpoint after 10% of an epoch. Agreement on trained
  checkpoints is not measured here.

## 3. VRAM and the batch size (P7 addendum)

| Run | nvidia-smi peak | torch reserved / allocated | Result |
|---|---:|---:|---|
| bf16 b48, no allocator cap | **16,104 MiB** | 19,410 / 10,092 MiB | finished, but **spilled** into WSL shared memory (reserved > 16 GiB physical). g = 52 tok/s; the throughput is invalid. The outputs are numerically valid (§2) |
| bf16 b48, cap 14,336 MiB | 10,988 MiB | — | **OOM** in the 2nd batch (4.6 GB reserved but unallocated: fragmentation) |
| bf16 b48, cap + `empty_cache` between batches | 11,026 MiB | — | **OOM** again, within a batch |
| bf16 b32 (no cap) | 10,504 MiB | 10,026 / 7,967 MiB | OK, g = 56.4 tok/s |
| **bf16 b40, cap + empty_cache** | **10,852 MiB** | 10,374 / 8,940 MiB | **OK, g = 68.3 tok/s** |

- The limit is 14,848 MiB on the higher of nvidia-smi and torch (P6(8)).
- Batch 48 needs only about 10 GB of live tensors. The KV cache grows step by step and
  fragments the caching allocator past the physical 16 GiB.
- Batch 40 stays 4 GB under the limit, with the same peak pattern over its 5 batches. It
  matched the uncapped b40 run byte for byte (200/200 identical texts): the run is
  deterministic and the cap does not change outputs.
- `--vram-cap-mib 14336` is now the default: 14,848 MiB minus about 0.5 GB of CUDA
  context. A future fragmentation spike therefore fails loudly instead of spilling silently.

**Not covered:** G5 (RAG) prompts carry an evidence block and are much longer. Their KV cache
at batch 40 is untested; check VRAM on the first G5 batch before the grid.

## 4. Generation speed under P7 (bf16, batch 40, bucketing)

| | Reference (fp32 b16) | P7 (bf16 b40) | Ratio |
|---|---:|---:|---:|
| g, new tokens/s | 28.9 | **68.3** | 2.36× |
| Seconds per study | 2.47 | **1.06** | 2.33× faster |
| Peak VRAM (nvidia-smi) | 11,512 MiB | 10,852 MiB | |

Thermals during the b40 run (10 s samples, samples at ≥ 50% utilisation):

| Measure | Value |
|---|---|
| SW thermal slowdown active | 86% of busy samples |
| SW power cap active | 14% of busy samples |
| HW slowdown | none |
| Temperature | max 85 °C |
| SM clock | median 1,222 MHz (min 1,132) |
| Utilisation | mean 97% |

The per-study rate is the sustained, throttled rate. Each batch runs until its longest row
stops: up to 160 tokens, against a mean of 72 new tokens. Prompt-length bucketing cannot
remove that waste, because output length is unknown in advance.

**Re-costing consequence.** The ~140–145 GPU-h plan (scenario C after R1–R3, without C1-512;
A17) assumed batch-48 bf16 generation at about 0.73 s/study. P7 is measured at 1.06 s/study.

| Item | Change |
|---|---|
| Generation (per study ×1.45 against scenario C, after R1–R3) | **+18 GPU-h** |
| Training at micro-batch 8 (P7, r ≈ 287 tok/s) instead of 16 (scenario C, 296 tok/s) | **+2.3 GPU-h** |
| **Updated projection** | **≈ 164–166 GPU-h** after R1–R3, **above the 150 GPU-h ceiling** |

Gate G-G1 will re-measure this. Options for the user:
- trim generation, e.g. a custom decode loop that drops finished rows;
- cut scope;
- accept more than 150 h.

GPU time for this check (all P7 runs, including the failed b48 attempts): **0.44 GPU-h**.
