# Experiment 8: offline operational benchmark (results)

Run 2026-11-18, `scripts/exp8_operational.py` (env `xrb-llm`), plan in `OPERATIONAL_PLAN.md`. Aggregates:
`results/experiment8/operational.json`. **Validation split only** (first 1,000 / 200 studies of the frozen
`val_selection_subset.csv`); no test access. Technical evaluation only: no reader study, no clinical claim.

## Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti Laptop GPU, 16,384 MiB (allocator cap 12,288 MiB, as in Exp 2b) |
| Driver / driver CUDA | 596.08 / 13.2 (WSL2) |
| CPU / RAM | Intel Core i9-12900HK (20 threads) / 23.5 GiB visible to WSL2 |
| Software | Python 3.10.22, torch 2.4.1+cu121 (CUDA 12.1, cuDNN 9.1), transformers 4.44.2, bitsandbytes 0.44.1, peft 0.12.0, OpenCV 4.10.0 |
| GPU temperature during run | 56-86 °C (nvidia-smi, 0.5 s polling, 4,535 samples); mean utilisation 37 % |

## Systems (all frozen, TEST_FREEZE.json)

C2 alone = ConvNeXt-T seed 20261015 + frozen `params_val.json` binarisation (C2-lab labels). K-ENS3 = logit mean of
C2, C1 (DenseNet-121) and K-RAD (head on RAD-DINO tokens), seed 20261015. G-ENC = `ckpt100` (sha256 checked),
4-bit Vicuna + LoRA, bf16 non-quantised modules, greedy, 160 new tokens, P8 continuous loop, length bucketing,
batch 24. Full pipeline = stored JPEG -> both decodes -> C2, C1, RAD-DINO, K-RAD, K-ENS3, C2-lab -> G-ENC prompt
-> report, all models co-resident on the GPU.

## Model load time (s, weights from local disk, page cache as found)

| C2 | C1 | RAD-DINO (incl. sha256 check) | K-RAD head | G-ENC (Vicuna 4-bit + LoRA + projector) |
|---|---|---|---|---|
| 0.7 | 0.3 | 0.4 | 0.3 | 32.3 |

## Latency at batch 1 (ms; first 3 studies excluded as warm-up)

| Stage | n | p50 | p95 | p99 | mean |
|---|---|---|---|---|---|
| Decode + preprocess (OpenCV letterbox 224 + RAD-DINO 518) | 997 | 31.2 | 39.8 | 44.7 | 31.3 |
| C2 forward | 997 | 16.9 | 25.1 | 29.8 | 17.5 |
| C1 forward | 997 | 26.0 | 46.6 | 55.0 | 28.1 |
| RAD-DINO forward | 997 | 38.2 | 40.1 | 42.2 | 37.8 |
| K-RAD head | 997 | 0.8 | 1.4 | 2.1 | 0.9 |
| K-ENS3 logit mean + C2-lab binarisation | 997 | 0.3 | 0.4 | 0.6 | 0.3 |
| **C2 alone, end to end** (decode + C2 + binarise) | 997 | 19.4 | 28.7 | 33.6 | 20.5 |
| **K-ENS3 stack, end to end** | 997 | 114.1 | 141.7 | 154.3 | 115.9 |
| Full pipeline: decode + preprocess | 197 | 38.0 | 48.9 | 54.6 | 38.8 |
| Full pipeline: classifier stack (K-ENS3 + C2-lab) | 197 | 129.4 | 159.0 | 183.7 | 133.5 |
| Full pipeline: prompt build | 197 | 0.2 | 0.3 | 0.3 | 0.2 |
| Full pipeline: G-ENC generation | 197 | 8,251 | 19,999 | 24,203 | 9,923 |
| **Full pipeline, end to end** | 197 | 8,426 | 20,170 | 24,391 | 10,096 |

Generation dominates (98 % of end-to-end time). At batch 1 the frozen 4-bit decoder runs at 6.8 new tokens/s
(GPU mostly idle; Python and 4-bit kernel overhead per step), so latency tracks report length (mean 67 new
tokens; the p95/p99 tail is long reports).

## Throughput (studies/s)

| Configuration | Studies/s |
|---|---|
| C2 alone, batch 1 (sequential) | 48.7 |
| C2 alone, batch 64, 4 loader workers | 415.7 |
| K-ENS3 stack, batch 1 | 8.6 |
| K-ENS3 stack, batch 32, 4 loader workers | 25.4 |
| G-ENC generation only, batch 24 (200 studies; 46.1 new tokens/s) | 0.70 |
| Full pipeline, batched (K-ENS3 b32 + G-ENC b24; 200 studies in 310 s) | 0.64 |
| Full pipeline, batch 1 | 0.099 |

## Peak VRAM (MiB)

| Phase | torch max allocated | torch max reserved | nvidia-smi device peak |
|---|---|---|---|
| Classifier stack loaded | 540 | 552 | |
| Classifier stack, batch 1 | 743 | 790 | |
| C2 alone, batch 64 | 1,026 | 1,190 | |
| K-ENS3 stack, batch 32 | 6,865 | 7,232 | 7,823 (classifier phase) |
| All models resident (after G-ENC load) | 5,214 | 7,232 | |
| Full pipeline, batched (G-ENC b24) | 10,666 | 11,010 | 11,561 (generation phase) |
| Full pipeline, batch 1 | 4,728 | 9,324 | |

nvidia-smi values include the desktop baseline of 346 MiB. All phases stayed under the 12,288 MiB cap.

## Failure and abstention behaviour (end-to-end pipeline)

| Input | Outcome | Detail |
|---|---|---|
| Blank image (all zero, 2544 x 3056) | output | report produced; 3 labels injected by C2-lab; ran to the 160-token limit |
| Uniform grey image (128) | output | report produced; 2 labels injected; 33 tokens |
| Missing label list | rejected | `LabelLeakageError` from the prompt builder |
| Empty label list (no positives) | output | prompt says "none"; report produced (87 tokens) |
| Corrupt file (random bytes) | rejected | `FileNotFoundError` (OpenCV decode fails) |
| Zero-byte file | rejected | `FileNotFoundError` |
| Missing file path | rejected | `FileNotFoundError` |
| Truncated JPEG (50 % / 5 % of bytes) | rejected (2) | `OSError` from the RAD-DINO (PIL) decode |

Counts: output 3, rejected 6, crash 0; the process stayed healthy after every case (a normal study ran
afterwards). The system has **no abstention mechanism**: non-diagnostic images (blank, uniform) yield a
full report with positive findings injected by C2-lab. Malformed files fail cleanly at decode, as raw
Python exceptions; there is no user-facing error handling.

## Sanity aggregates (not quality metrics)

* Live C2-lab labels vs the stored C2-lab val labels (1,000 studies): 98.5 % identical label vectors,
  99.89 % per-label agreement (bf16 numerics near the thresholds).
* Exact report-text agreement with the stored Exp 2b val generations: 78.5 % (batch 24) and 74.5 % (batch 1);
  batch 1 vs batch 24 in this run: 77.5 %. Greedy 4-bit/bf16 decoding depends on batch composition and
  padding, and the live RAD-DINO tokens are recomputed rather than read from the cache, so exact-text
  reproducibility is not batch-invariant. All 200 batched outputs were non-empty (194 stopped at `###`/EOS,
  6 at the 160-token limit).

## Deviations and notes

* K-ENS3 batched runs use batch 32. The first attempt used batch 64 and ran out of memory in RAD-DINO's
  eager attention under the 12,288 MiB cap, so the batch was halved (log
  `experiments/experiment8/logs/operational_run_attempt1_oom.log`). C2 alone kept batch 64; G-ENC kept the
  frozen batch 24 (no out-of-memory).
* The batched classifier passes run after the batch-1 pass over the same files, so they read from a warm
  page cache. Cold-cache C2 throughput in a 20-study smoke test was about 75 studies/s.
* G1 was not benchmarked (different engine and feature path; GPU time budget).
* GPU time: smoke test about 3 min, failed first attempt about 5 min, full run 43.3 min (about 51 min in total).
  The laptop GPU reached 86 °C during batch-24 generation; clocks were not pinned, so throughput includes any
  thermal throttling.
