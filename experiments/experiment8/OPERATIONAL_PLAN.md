# Experiment 8: offline operational benchmark (plan)

Date: 2026-11-18. Status: technical evaluation only.

## Why this is technical only

No reader study or clinical deployment is possible in this project (no radiologist panel, no PACS/RIS
integration, DUA-restricted data). Experiment 8 therefore reports only what can be measured offline on
the development machine: speed, memory, robustness to malformed inputs and the hardware/software
record. It makes no claim about clinical utility, workflow time savings or reader acceptance.

## Data and protocol

* **Validation split only**: the first 1,000 studies (classifiers) and the first 200 of those
  (generation) of the frozen Experiment 2 `val_selection_subset.csv` (sha256 checked against
  `experiments/experiment2/subsets/checksums.sha256`). No test access, no `xraybench` guard call.
* Nothing is tuned or selected. All models and settings are the frozen ones from
  `experiments/experiment2b/TEST_FREEZE.json` and their run records.
* Only aggregates are written (latency percentiles, throughput, VRAM, temperature, outcome counts).
  No study IDs and no generated text are printed or saved.

## Systems

| System | What runs | Frozen source |
|---|---|---|
| C2 alone | ConvNeXt-T seed 20261015, P2 letterbox 224, bf16, channels_last, then the frozen `params_val.json` binarisation (C2-lab labels) | Exp 2 run `c2_convnext_tiny_224_seed20261015` |
| K-ENS3 | logit mean of C2, C1 (DenseNet-121, fp16) and K-RAD (head on RAD-DINO 145 x 768 tokens), seed 20261015 | `exp3_arm_e_worker` / `exp3_worker` inference paths |
| G-ENC | Exp 2b final generator, `ckpt100` (sha256 from TEST_FREEZE), 4-bit Vicuna + LoRA, non-quantised modules bf16, greedy, 160 new tokens, stop `###`/EOS, P8 continuous loop, length bucketing, batch 24, VRAM cap 12,288 MiB; prompt labels = C2-lab | `exp2b_generate_reports.load_trained`, `xraybench.fast_greedy` |
| End-to-end pipeline | stored JPEG -> decode + preprocess (OpenCV letterbox 224 and RAD-DINO 518) -> C2, C1, RAD-DINO, K-RAD, K-ENS3, C2-lab -> G-ENC report | all of the above, co-resident on one GPU |

G1 (Exp 2 engine, BLIP-2 cached features) is not included: it needs a different feature path and
engine, and the GPU time budget is kept for the final system.

## Measurements

1. Model load time per component (weights from local disk; page cache state recorded as "as found").
2. Per-study latency at batch 1 (p50/p95/p99, mean, min, max), per stage and end to end; the first
   3 studies are warm-up and excluded.
3. Throughput (studies/s) at batch 1 (sequential) and at the frozen batch (64 for classifiers with
   4 loader workers, 24 for G-ENC), including the batched end-to-end pipeline.
4. Peak VRAM: `torch.cuda.max_memory_allocated` / `max_memory_reserved` per phase, and the
   device-level peak from `nvidia-smi` polling (includes the desktop baseline, recorded separately).
5. Failure behaviour under malformed inputs: blank image, missing label list, empty label list,
   corrupt file, truncated JPEG, zero-byte file, missing file. Each case is classified as
   `output` (pipeline returned a report or prediction), `rejected` (clean exception at a stage
   boundary, process continues) or `crash` (process-level failure or unhealthy process afterwards).
   The system has no abstention mechanism; whether it emits a report on a non-diagnostic input is
   recorded.
6. Sanity aggregates: agreement of live C2-lab labels with the stored C2-lab val labels; exact-text
   agreement rate of live batch-24 and batch-1 generations with the stored Exp 2b val generations
   (rates only).
7. Hardware/software record (GPU, driver, CUDA, torch, transformers, bitsandbytes, peft) and GPU
   temperature min/max during the run.

Outputs: `results/experiment8/operational.json` (aggregates) and
`experiments/experiment8/OPERATIONAL_RESULTS.md` (table). Script: `scripts/exp8_operational.py`.
