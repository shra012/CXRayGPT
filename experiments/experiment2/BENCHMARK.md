# Experiment 2 — hardware benchmark (image classifiers)

Measured 2026-10-16 with `scripts/benchmark_gpu_experiment2.py` (raw numbers:
`benchmark_results.json`, no MIMIC data). Only the GPU process running at the time; no
LLM loaded. Only train images were read; no test data was touched.

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti Laptop, 16,384 MiB, driver 596.08 (WSL2) |
| CPU / RAM | i9-12900HK, 20 logical cores / 23 GB |
| Software | Python 3.12.7, torch 2.5.1+cu121, torchvision 0.20.1, cuDNN 9.1, OpenCV 4.10 |
| Pipeline | `xraybench.data.LockedCohortDataset` (cv2 JPEG decode, zero-pad letterbox, area resize, light affine, uint8 collate, normalisation on the GPU), channels-last, `cudnn.benchmark` |

## (a) Data loader throughput (train transform incl. augmentation, batch 64)

Each configuration reads a disjoint seeded random sample of 2,560 train images, so the
reads are mostly cold (stored JPEGs: ~204 KB, long side 1,024 px).

| Workers | 224 px (img/s) | 512 px (img/s) |
|---:|---:|---:|
| 4 | 545 | 532 |
| 8 | 885 | 927 |
| 12 | 984 | 1,139 |
| 16 | 1,286 | 1,545 |

With a warm page cache, 224 px reaches 723 / 1,037 / 1,585 img/s with 4 / 8 / 16 workers.
Single-core decode: cv2 308 img/s and PIL 145 img/s, which is why cv2 is used.

**Fast-path decision.** JPEG decoding is **not** the bottleneck. In the end-to-end runs
(c) the training loop waits on data for 0–1% of the time, even with 6 workers, at both
224 and 512 px. The pre-resized uint8 memmap cache (`xraybench.data.build_image_cache`,
`data/cache/`) is implemented and tested on synthetic data, but it was not built and is
not needed. It may help only for inference-heavy jobs at 224 px, where the val pass is
close to loader-bound (~1.5k img/s GPU vs ~1.3–1.6k img/s loader).

## (b) GPU train-step throughput and peak VRAM (synthetic GPU-resident batches, AMP)

Short bursts: 8 warm-up + 30 timed AdamW steps. Inference is measured at 2x the batch
size. "Peak reserved" is the torch allocator peak (train + inference). "Headroom" is
16,384 MiB minus peak reserved; the CUDA context (~0.3–0.5 GB) and the Windows desktop
(~0.2 GB) also come out of it.

| Model | Size | Precision | Batch | Train img/s | Infer img/s | Peak alloc MiB | Peak reserved MiB | Headroom MiB |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| DenseNet-121 | 224 | fp16 | 64 | 505 | 1,567 | 4,240 | 5,252 | 11,132 |
| DenseNet-121 | 224 | fp16 | 128 | 528 | 1,596 | 8,310 | 10,186 | 6,198 |
| DenseNet-121 | 224 | bf16 | 64 | 444 | 1,539 | 4,241 | 5,178 | 11,206 |
| DenseNet-121 | 224 | bf16 | 128 | 490 | 1,575 | 8,309 | 10,038 | 6,346 |
| DenseNet-121 | 512 | fp16 | 16 | 97 | 301 | 5,474 | 6,588 | 9,796 |
| DenseNet-121 | 512 | fp16 | 32 | 104 | 301 | 10,798 | 12,970 | 3,414 |
| DenseNet-121 | 512 | bf16 | 16 | 91 | 273 | 5,474 | 6,568 | 9,816 |
| DenseNet-121 | 512 | bf16 | 32 | 88 | 269 | 10,776 | 12,954 | 3,430 |
| ConvNeXt-T | 224 | fp16 | 64 | 379 | 1,275 | 5,344 | 5,640 | 10,744 |
| ConvNeXt-T | 224 | fp16 | 128 | 402 | 1,287 | 9,262 | 9,676 | 6,708 |
| ConvNeXt-T | 224 | bf16 | 64 | 393 | 1,250 | 4,279 | 4,654 | 11,730 |
| ConvNeXt-T | 224 | bf16 | 128 | 418 | 1,246 | 8,069 | 8,690 | 7,694 |
| ConvNeXt-T | 512 | fp16 | 16 | 74 | 238 | 5,430 | 5,884 | 10,500 |
| ConvNeXt-T | 512 | fp16 | 32 | 78 | 236 | 10,342 | 11,124 | 5,260 |
| ConvNeXt-T | 512 | bf16 | 16 | 74 | 228 | 5,428 | 5,874 | 10,510 |
| ConvNeXt-T | 512 | bf16 | 32 | 78 | 228 | 10,342 | 11,130 | 5,254 |

The nvidia-smi log (5 s sampling, `logs/gpu_monitor_benchmark.log`) peaked at 12,314 MiB
used and 100% utilisation during this sweep. Its baseline was 211 MiB. The 5 s sampling
misses the true peak (torch: 12,970 MiB reserved).

**Thermal throttling (laptop GPU).** These burst numbers overstate sustained speed. For
DenseNet-121 at 224 px, fp16, batch 64, throughput fell from 433 to 432 to 338 img/s
for 30, 150 and 400 timed steps. Over the same runs the SM clock dropped from 1,050 to
817 MHz at 88 °C (throttle reason `SW thermal slowdown`) while power stayed at ~124 W.
Use the end-to-end numbers below for planning.

## (c) End-to-end throughput and projected epoch time (87,765 train studies)

Real pipeline: JPEG loader, augmentation, AMP train step, 10 warm-up steps, then 120
steps (224 px) or 30 steps (512 px), with a sustained, thermally throttled GPU.

| Model | Size | Precision | Batch | Workers 6 / 10 / 16 (img/s) | Data wait | Train epoch (min) | + val pass, 11,218 studies (min) | Epoch incl. val (min) |
|---|---:|---|---:|---|---:|---:|---:|---:|
| DenseNet-121 | 224 | fp16 | 64 | 333 / 316 / 320 | 0% | 4.4–4.6 | ~0.3 | **~4.8** |
| ConvNeXt-T | 224 | bf16 | 64 | 378 / 344 / 334 | 0–1% | 3.9–4.4 | ~0.3 | **~4.5** |
| DenseNet-121 | 512 | fp16 | 16 | 80 / 78 / 80 | 0% | 18.3–18.7 | ~0.8 | **~19.3** |
| ConvNeXt-T | 512 | fp16 | 16 | 74 / 74 / 73 | 0% | 19.8–20.2 | ~1.0 | **~21** |

The val-pass estimate is 11,218 divided by the minimum of loader and inference
throughput, with ~20% taken off for throttling. In the smoke run, the cold-read val pass
at 224 px took 16.9 s (664 img/s).

Budget implication for 3 seeds x 2 architectures at ~10 epochs: ~4.7 GPU-hours at 224 px
and ~20 GPU-hours at 512 px. Peak VRAM is ≤ 6.6 GB at batch 64 (224 px) or batch 16
(512 px). That leaves ~9–11 GB of headroom, which is not enough to hold a 7B fp16 LLM
(~14 GB) at the same time. The later LLM steps must run alone, as planned.

## Recommendations

- 224 px: batch 64, 6–8 workers. Use fp16 for DenseNet-121 (14% faster than bf16 in
  bursts); bf16 and fp16 are equal for ConvNeXt-T. Using more workers does not help, because
  the main process competes with the workers for CPU while the GPU is the limit.
- 512 px: batch 16 (≤ 6.6 GB). Batch 32 adds only 5–7% throughput, at 11–13 GB.
- Keep the laptop on mains power with maximum cooling. The sustained rate is ~30% below
  the burst rate.

## Smoke training (pipeline validation only, not a result)

`scripts/train_image_classifier.py --model densenet121 --image-size 224 --epochs 1
--train-fraction 0.1 --seed 20261015 --batch-size 64 --precision fp16 --workers 12`:

- train 8,658 studies (patient-level 10% sample, subset seed 20261015); 135 steps;
  31 s at 275 img/s (start-up and cuDNN autotuning included);
- full val, 11,218 studies;
- **val macro-AUROC-9 = 0.768** (14-label 0.708) after one short epoch;
- peak VRAM 5,260 MiB reserved (torch) / 5,222 MiB used (nvidia-smi);
- val predictions load through the harness (`xraybench.evaluate.load_classification_predictions`:
  11,218/11,218 studies), and the harness recomputes the same macro-AUROC-9 from
  manifest labels. This is an independent check of the label order.

This number is a sanity check of the pipeline only. It is not an Experiment 2 result and
must not be used for any decision. No test inference was run.
