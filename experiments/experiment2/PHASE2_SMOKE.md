# Experiment 2 Phase 2: G-SMOKE (QLoRA feasibility gate)

Status: **G-SMOKE re-costing = STOP AND ASK THE USER** (2026-10-16). The pipeline checks
all pass, but the measured rates put the remaining plan well over the 150 GPU-h ceiling
(D9), even after R1–R3. Phase 3+ was not started.

Scope: train and val only, with no test access (`experiments/test_access_log.csv` does
not exist). Everything here is an aggregate. Generated texts stay in the git-ignored run
directory and were not read. Raw numbers are in `smoke_summary.json`. The run directory is
`runs/smoke_20261016T235126Z/` (git-ignored). Env: `xrb-llm`, `HF_HUB_OFFLINE=1`,
commit `6c188ff`.

## 1. Feature cache (Phase 2 cache row)

`cache_visual_features.py --split train --split val --kinds qformer` (fp16, `blip2_eval_224`, batch 32):

| Split | Studies | Time | Throughput | Disk |
|---|---:|---:|---:|---:|
| train (full locked train, includes the generator set) | 87,765 | 36.6 min | 40.0 img/s | 4.1 GB |
| val | 11,218 | 4.8 min | 39.3 img/s | 0.53 GB |

- Peak VRAM: 2,734 MiB (torch) and 3,536 MiB (nvidia-smi).
- GPU time: 0.71 h, against 0.5 h central / 0.7 h planning.
- Throughput fell from about 45 img/s at the start to a sustained 39–40 img/s (−11%).

## 2. QLoRA smoke run (G1, seed 20261015, micro-batch 4 × accumulation 4, gen batch 16)

Only one attempt was needed: there was no OOM, and peak VRAM stayed below 14,848 MiB.

| Check | Result | Pass |
|---|---|---|
| Sustained training | 35.0 min, 211 optimizer steps, 3,376 samples | ✔ |
| **r**, trained tokens/s (all non-padding LLM input tokens) | **258** (first 5 min 255; last 10 min 261) | — |
| Samples/s; tokens per sample | 1.61; 160.8 (the design assumed about 200) | — |
| **g**, new tokens/s, greedy, batch 16 | **28.9** (2.47 s/study; mean 71.5 new tokens, median 63; 197/200 stopped on `###`; empty rate 0) | — |
| Peak VRAM (the higher of nvidia-smi and torch) | **11,512 MiB** (from generation; training 7,394 MiB nvidia-smi / 6,908 MiB reserved) | ✔ ≤ 14,848 |
| Loss | finite. Decile means 3.33 → 2.53 → 2.36 → 2.17 → 2.21 → 2.07 → 2.03 → 1.97 → 2.01 → 1.97. LM 2.32 → 1.35, BCE 0.50 → 0.32 | ✔ decreasing |
| 200 val-subset generations | 200 | ✔ |

Val number seen: the pipeline wrote one smoke checkpoint classifier aggregate (full-val
macro-AUROC-9 0.709). This came after 10% of an epoch, with U-Zero labels in the prompts
(P6(8)). It is not used for any decision.

## 3. Thermal behaviour

nvidia-smi was sampled every 5 s for 87 min, logging `temperature.gpu`, `clocks.sm` and the
throttle reasons.
- **SW thermal slowdown** started 1.5 min into the cache build. It was active in 97% of busy
  samples from then on: cache 96%, training 99%, generation 96%.
- HW slowdown appeared in 0.1% of busy samples and the power cap in 2.7%.
- The temperature stayed at 85 °C (median) with a maximum of 87 °C. Mean power was 98 W
  against a 140 W cap.
- The SM clock was about 1,530 MHz before throttling. Under throttling the medians were
  1,286 → 1,170 MHz during the cache build, 1,275 MHz during training and 1,237 MHz during
  generation.
- Training started already throttled, so **r is the sustained throttled rate**: it was flat
  at 255–262 tok/s over the 35 min. The initial and sustained rates differ by only about
  11%, and that difference showed up in the cache build. No further derating is applied.

## 4. Why the rates are low (timing-only probes; not gate runs, not prespecified)

**Generation is limited by per-step overhead, not by batch size.** A synthetic decode probe
(random token ids, no MIMIC data) measured ms per decode step at 64 new tokens:

| Non-quantised weights | Batch 1 | Batch 16 | Batch 32 | Batch 48 |
|---|---:|---:|---:|---:|
| fp32, as in generation now | 176 ms | 262 ms | 302 ms | — |
| bf16 | 135 ms | 225 ms | 187 ms | 233 ms (206 tok/s) |

Real batches cost 2.4× the synthetic ones per study, because finished rows wait for the
longest row in the batch.

**Training.** A larger micro-batch helps only a little:

| Micro-batch | Optimizer steps | r (tok/s) | Peak VRAM |
|---:|---:|---:|---|
| 8 | 25 | 287 | 9.1 GB |
| 16 | 20 | 296 | 13.2 GB nvidia-smi (close to the limit on long batches) |

## 5. Re-costing (DESIGN §10 rule)

GPU hours spent so far: Phase 1 1.22 h; Phase 2 1.64 h (cache + smoke 1.45 h, probes
0.19 h); **2.86 h in total**.

**Phase 1 remaining, at the measured throttled rates, with no A6 escalation (D-E2-1).**
The measured C1 epoch took 6.77 min against 4.8 min planned (×1.41). Each row is given
for the epoch count observed in Phase 1 (7; C1-40 8) and for the 10-epoch maximum:

| Rows | GPU-h (observed epochs / 10 epochs) |
|---|---:|
| C1 seeds 2–3 | 1.58 / 2.26 |
| C1-40 × 3 | 1.12 / 1.40 |
| C2 × 3 | 2.22 / 3.17 |
| C1-512 × 3 | 9.53 / 13.61 |
| **Total** | **14.5 / 20.4** (plan 16.7 planning) |

Unmeasured items keep their planning values: Phase 3 3.4 h, Phase 6 3.9 h, Phase 7
scoring 3.9 h, GREEN 11.7 h. GREEN is also LLM generation and is probably understated
too.

| Scenario | Generator training | Val + test generation | **Total incl. spent** | After R1–R3 | Decision |
|---|---:|---:|---:|---:|---|
| A. DESIGN rule as written (53.2 × 500/r; 29.0 × 300/g) | 103.0 | 300.5 | **444–450** | 356–362 | stop |
| B. Per sample / per study (2.5 samples/s and 0.367 s/study assumed; 1.61 and 2.47 measured) | 82.8 | 195.4 | **318–324** | 261–267 | stop |
| C. Indicative, with mitigations that are **not** prespecified (micro-batch 16, bf16 non-quantised weights, gen batch 48) | 72.2 | 58.0 | **170–176** | 153–159 | stop |

**G-SMOKE decision: STOP AND ASK THE USER.** No scenario fits 150 GPU-h, even after
R1–R3.
- The dominant problem is generation. g is 10× below the 300 tok/s assumption, and per
  study it is 6.7× slower.
- r is half the assumed 500 tok/s; per sample it is 1.56× slower.

**Wall-clock for the remaining plan** (single GPU, continuous): A about 18.5 days, B about
13.3 days, C about 7.1 days. Add 10–20% for model loading, CPU scoring and gaps.

## 6. Options for the user (none applied)

1. Engineering fixes to generation, logged as a P-record before any real generation:
   - bf16 non-quantised weights;
   - a larger generation batch with length bucketing;
   - possibly LoRA merged into an fp16 inference copy.

   These are throughput changes only, and greedy decoding is unchanged. Even then,
   scenario C is about 153 h after R1–R3.
2. Scope cuts, each a user decision:
   - fewer seeds for the ablation generators;
   - drop the G5 grid, or G3/G4;
   - full-val generation only for G1 (R1 is already in C).
3. Accept more than 150 GPU-h (about 1–2 weeks of continuous GPU time), or use a cloud GPU.
