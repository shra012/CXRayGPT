# Experiment 9: smoke test of the five public report generators (2026-12-09)

Adapter: `xraybench/exp9_models.py` (`load_model` / `generate` / `generate_batch`). Script:
`scripts/exp9_smoke.py`. Records: `runs/exp9_smoke/*.json` (git-ignored). Envs: `ENV.md`.

**Inputs.** Four public IU X-ray frontals (`data/external/iu-xray-stored/iu_{1,3,2,18}.jpg`), chosen only from
the IU `Problems` field: uid 1 and 3 "normal", uid 2 Cardiomegaly, uid 18 Pleural Effusion. Each image ran
with indication `None` and with the dummy indication `"Shortness of breath."`, giving 8 reports per model. No
MIMIC image or report was read. All GPU work ran through `scripts/gpu_lock.sh`.

**Measurement.**
- Decoding: greedy (`do_sample=False`, `num_beams=1`).
- Speed: s/report at batch 1 is the mean of the 8 reports after one warm-up. Batch rows give wall time / batch size for one batch of the 8 (image, indication) pairs cycled.
- VRAM: "alloc" is `torch.cuda.max_memory_allocated`. "smi" is the nvidia-smi whole-GPU peak, polled every 0.25 to 1 s, and includes about 0.5 GB of desktop use.
- GPU: RTX 3080 Ti Laptop 16 GB, WSL2.

## Summary table

| Model (key) | Env | Weights | Load s | VRAM after load | b1 s/report (mean new tokens) | b1 peak alloc / smi | Largest batch within ~13 GB | s/report there | peak alloc / smi | batch = b1 text |
|---|---|---|---|---|---|---|---|---|---|---|
| CheXOne (`chexone`) | xrb-vlm | bf16 | 23 | 7.6 GiB | 4.09 (42) | 7.7 GiB / 8.2 GB | 24 (32 = 13.3 GiB) | 0.98 | 11.0 GiB / 11.8 GB | 24/24 |
| MedGemma 1.5 4B (`medgemma`) | xrb-vlm | bf16 | 19 | 8.0 GiB | 11.15 (61) | 8.2 GiB / 9.7 GB | 16 (24 = 13.1 GiB) | 1.09 to 1.44 | 11.4 GiB / 12.2 GB | 14/16 |
| MAIRA-2 (`maira2`) | xrb-vlm | bf16 (fits, no 4-bit) | 59 | 12.8 GiB | 2.79 (23) | 13.7 GiB / 14.4 GB | 1 (b2 = 14.5 GiB / 15.6 GB) | 2.79 (b2: 2.07) | 13.7 GiB / 14.4 GB | b2 2/2 |
| UniRG-CXR (`unirg`), 8-bit, Conv3d (before patch) | xrb-vlm2 | bnb int8 LLM, bf16 vision | 43 | 9.9 GiB | 29.6 (52) | 10.0 GiB / 10.6 GB | 8 | 16.5 (b4) to 19.8 (b8) | 10.7 GiB / 11.3 GB | 7/8 |
| UniRG-CXR, 8-bit, **linear patch embedding (frozen engine)** | xrb-vlm2 | as above | ~43 | 9.9 GiB | **12.8** (from the equivalence run, 103 s / 8) | ~10 GiB | not re-measured (GPU held by the pilot) | | | |
| UniRG-CXR, 4-bit NF4, Conv3d (not used) | xrb-vlm2 | bnb nf4 | 41 | 6.7 GiB | 27.4 (51) | 6.9 GiB / 7.4 GB | 16 | 13.4 | 8.2 GiB / 8.9 GB | 16/16 |
| LLaVA-Rad (`llava-rad`) | xrb-llm | fp16 (Exp 7 path) | 49 | 12.8 GiB | 7.17 (63) | 13.6 GiB / 14.8 GB | 1 (adapter is batch 1) | 7.17 | 13.6 GiB / 14.8 GB | n/a |

Every one of the 8 smoke generations for every model stopped at EOS, well under the max_new_tokens cap.

## Per-model load recipe, revision, prompt

Revision = the commit sha that the `models_external/<dir>` snapshot was downloaded at (read from
`.cache/huggingface/download/*.metadata`). It is recorded in `Handle.record()["revision"]`.

### CheXOne: `StanfordAIMI/CheXOne` @ `0c350e6852ea08f9d9baf3b7595c1a10d4849927`
- Loading: `Qwen2_5_VLForConditionalGeneration`, bf16. `AutoProcessor(min_pixels=256*28*28, max_pixels=512*512)` as the card recommends. Images go through `qwen_vl_utils.process_vision_info`, as on the card.
- Config workaround: `config.json` was saved by transformers 4.56 with a nested `text_config` dict that 4.51.3 cannot read. The adapter drops that nested copy; the flat top-level keys carry the same values. Weight keys are in the 4.51 layout, and there were no missing or unexpected-key warnings.
- Generation config: the repo's `repetition_penalty=1.05` is kept (model default). Max new tokens 512.
- Prompt: Instruct mode (no reasoning suffix). The Qwen2.5-VL default system message "You are a helpful assistant." is used.
  - No indication: `Write an example findings section for the CXR.`
  - With indication: `Clinical history: {indication}\nWrite an example findings section for the CXR.`
- Post-processing: unwrap `\boxed{}` if present (never seen), drop a leading "Findings:" header, cut at "IMPRESSION:".
- Speed: no Conv3d slowdown on torch 2.6 (30 tokens in 3.2 s; CPU/launch-bound). No patch applied (coordinator decision).

### MedGemma 1.5 4B: `google/medgemma-1.5-4b-it` @ `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b`
- Loading: `AutoModelForImageTextToText`, bf16, `AutoProcessor` (Gemma-3 896 px).
- Prompt: the card gives no CXR report prompt (only "Describe this X-ray"), so this one is ours. There is no system turn.
  - No indication: `Write the findings section of a radiology report for this chest X-ray.`
  - With indication: `Clinical history: {indication}\nWrite the findings section of a radiology report for this chest X-ray.`
- Rendered prompt: `<bos><start_of_turn>user\n<start_of_image>{text}<end_of_turn>\n<start_of_turn>model\n`
- Output: always "findings ... IMPRESSION: ...", sometimes with a markdown "**Findings:**" header. Post-processing drops the header and cuts at "IMPRESSION:".
- Max new tokens 512.

### MAIRA-2: `microsoft/maira-2` @ `795a2b1cd4a310624b4e3d14b5a23e41fd273deb`
- Loading: `AutoModelForCausalLM(trust_remote_code=True)` and `AutoProcessor(trust_remote_code=True)`.
- Precision: bf16 fits at batch 1 (13.7 GiB alloc), so no quantisation is used.
- Inputs: non-grounded `format_reporting_input` with the current frontal only (no lateral, no prior). `indication` is the indication or None. `technique`, `comparison` and `prior_report` are None, which the processor renders as "N/A".
- Output decoding: `convert_output_to_plaintext_or_grounded_sequence`. Max new tokens 300 (card).
- Exact prompt with indication `None`: `You are an expert radiology assistant tasked with interpreting a chest X-ray study.  USER:  Given the current frontal image only<image> Provide a description of the findings in the radiology study in comparison to the prior frontal image. INDICATION: N/A TECHNIQUE: N/A COMPARISON: N/A  ASSISTANT: `
- With an indication, the same prompt with `INDICATION: Shortness of breath.`

### UniRG-CXR: `microsoft/UniRG-CXR` @ `cd5a95fa837c92180e14ed0ddd7f079150a2559a`
- Loading: `Qwen3VLForConditionalGeneration`, `AutoProcessor(min_pixels=max_pixels=262144)` (card), `process_vision_info`.
- Precision: bf16 weights are 17.5 GB, so they do not fit. The LLM is loaded in bitsandbytes 8-bit (int8); the vision tower and `lm_head` stay bf16.
- Frozen engine (coordinator decision 2026-12-09): 8-bit plus the linear patch embedding (`UNIRG_PATCH_EMBED_LINEAR = True`, recorded as `record()["patch_embed"]`). This is used for both pilot and test. 4-bit was rejected: quantisation fidelity is preferred over speed. **Superseded 2026-12-09 (user decision, before the freeze): 8-bit ran ~15 s/report on the val pilot, so UniRG-CXR uses 4-bit NF4 + linear patch embedding at batch 16 for pilot and test (`exp9_design.QUANT/BATCH`).**
- Prompt (card), three user content parts:
  1. `This is a radiology report generation task. Here is the context:`
  2. the image
  3. `Given the image and the context, directly provide the report in the following format:\nFindings: [write the findings] Impression: [write the impression]\nNow write the report in the format above.`
- Indication: the card has no indication format. When an indication is given, one extra text part `Clinical history: {indication}\n` is inserted after the image, inside the "context".
- Output: "Findings: ... Impression: ...". Post-processing drops "Findings:" and cuts at "Impression:".
- Max new tokens: 512 instead of the card's 4000. Smoke outputs were 45 to 71 tokens including the impression, so 512 is a safe cap; 256 would also cover everything seen.
- `generation_config.json` has `use_cache: false`. The adapter passes `use_cache=True`; a `DynamicCache` is confirmed in use.

### LLaVA-Rad: `microsoft/llava-rad` @ `dcdbc6caf6806c9acb66e12a827a39c86e00f6a7`, code `llava-rad-src` @ `1fc44096cc5766c28d8a3329240c8423100ce3df`
- Same loader as Exp 7 (`xraybench.external_models.LlavaRadAdapter`), fp16, base `vicuna-7b-v1.5`, `conv_vicuna_v1`, 518 px, 256 new tokens, batch 1.
- The adapter writes the PIL image to a temporary lossless PNG and passes it by path, so LLaVA-Rad keeps its own preprocessing.
- Prompt:
  - No indication: `Provide a description of the findings in the radiology image.` (Exp 7 query)
  - With indication: `Clinical history: {indication}\nProvide a description of the findings in the radiology image.`
- Environment: runs only in `xrb-llm` (transformers 4.44.2).

## Do the outputs look like findings sections? (public IU text, shortened)

- **CheXOne**
  - Yes, a findings-style paragraph. uid 1: "The heart size and mediastinal contours are normal. There is no focal consolidation or pneumothorax. The lungs are clear. There is no pleural effusion."
  - uid 2: "The sternotomy wires remain intact. The cardiomediastinal silhouette is normal. ..."
  - Identical with and without the dummy indication on 3/4 images.
- **MedGemma**
  - Yes after cutting the impression. uid 2: "The heart size is mildly enlarged. The mediastinal contours are normal. ... There are sternotomy wires present. ..."
  - Mentions cardiomegaly on the Cardiomegaly image.
- **MAIRA-2**
  - With indication N/A it switches to a terse PadChest-style register: uid 1/3/18 "without radiological alterations of significance."; uid 2 "Mid-sternotomy cerclage. No other significant radiological alterations."
  - With an indication it gives a MIMIC-style findings paragraph: uid 2 "The heart size is normal. There are wire sutures in the sternum from midline sternotomy. ..."
  - Whether an indication is present changes the output style. Keep this in mind for the indication conditions: C0 (no indication) is "N/A" for MAIRA-2.
- **UniRG-CXR**
  - Yes. uid 1: "The cardiomediastinal and hilar contours are normal. The lungs are clear. There is no consolidation, pleural effusion or pneumothorax."
  - uid 2: "... Sternotomy wires are intact."
- **LLaVA-Rad**
  - Without an indication it often writes comparison-style text: uid 1 "In comparison with the study of ___, there is little change and no evidence of acute cardiopulmonary disease. ..."
  - With the history line it writes a findings paragraph: uid 2 "The patient is status post median sternotomy and aortic valve replacement. Heart size is borderline enlarged. ..."
- None of the five calls the pleural effusion on uid 18. On uid 2 only MedGemma ("mildly enlarged") and LLaVA-Rad with indication ("borderline enlarged") mention heart size above normal. This is a smoke observation, not an evaluation.

## UniRG Conv3d patch equivalence

**Problem.**
- On torch 2.9 (xrb-vlm2), the bf16 `Conv3d` patch embedding of Qwen3-VL took about 8 s per image on this GPU; a cProfile run showed `torch.conv3d` taking 7.9 s of a 17.8 s generate.
- Since kernel == stride, the conv is a per-patch matmul. `xraybench.exp9_models._patch_embed_as_linear` replaces it with `F.linear` on the same weights, flattened in the conv's (C, T, P, P) order.
- CPU fp32 unit check: max abs diff 3e-6.

**Check** (`scripts/exp9_patch_equiv.py`, UniRG-CXR 8-bit, the 8 IU inputs, record `runs/exp9_smoke/patch_equiv_unirg_8bit.json`):

| Measure | Result |
|---|---|
| Patch-embedding output max abs diff, fp32 (GPU) | 1.99e-3 (cuDNN/TF32 accumulation; 3e-6 on CPU) |
| Patch-embedding output max abs diff, bf16 | 1.56e-2 |
| Greedy text identical (Conv3d vs linear) | **6/8** (token-identical 6/8) |
| Differing cases, first differing generated token | uid 2 without indication: token 49 (71 vs 69 tokens); uid 2 with "Shortness of breath.": token 9 |
| Time for the 8 reports, batch 1 | 214.4 s Conv3d vs 102.5 s linear (**2.1x**; about 6x in 4-bit, where the int8 matmul does not dominate) |

**Outcome.**
- The outputs are not identical (6/8), so the patched engine is allowed only as the single frozen engine.
- Decision (coordinator, 2026-12-09): UniRG-CXR runs 8-bit with the linear patch embedding for both pilot and test. The flag is not changed again.
- CheXOne has no such slowdown (torch 2.6) and is unchanged.

## Projected GPU hours

Projection: (s/report) x reports / 3600, for one pass of 10 conditions. Where the running val pilot already
measured a real rate (729 rows, its batch sizes), that rate is used; it is slower than the smoke for MedGemma
because pilot inputs include blank and noise images and longer outputs.

| Model | s/report used | Source | 500 x 10 = 5,000 (val pilot) | 1,164 x 10 = 11,640 (test) |
|---|---|---|---|---|
| CheXOne b16 | 1.19 | pilot CHX1 p1: 865 s / 729 | 1.7 h | 3.8 h |
| MedGemma b16 | 2.89 | pilot MGEM p1: 2108 s / 729 | 4.0 h | 9.3 h |
| MAIRA-2 b1 | 2.8 | smoke (pilot rate pending) | 3.9 h | 9.1 h |
| UniRG-CXR 8-bit + linear patch b1 | 12.8 | equivalence run; batch 4 may reach about 8 to 10 | 17.8 h (b4: ~12 h) | 41 h (b4: ~29 h) |
| LLaVA-Rad b1 | 7.2 | smoke | 10.0 h | 23.2 h |
| **Total** | | | **~37 h** (~32 h with UniRG b4) | **~86 h** (~74 h) |

UniRG-CXR 8-bit and LLaVA-Rad together are about 75% of the time. Possible levers include vLLM (section below) and
UniRG batch 4; these change the engine, so the coordinator would decide before the freeze.

## Problems found

1. CheXOne `config.json` (transformers 4.56 format) does not load on 4.51.3 as-is; the nested `text_config` is dropped (see above).
2. UniRG-CXR needs transformers 4.57.1, so it runs in a second env (`xrb-vlm2`). Its bf16 Conv3d patch embedding is slow on torch 2.9; this is handled by the linear patch described above.
3. UniRG-CXR does not fit in bf16. bnb 8-bit is slow (int8 matmul): 12.8 s/report even after the patch.
4. MAIRA-2 in bf16 fits only at batch 1 within 14 GB. Batch 2 peaks at 15.6 GB (smi), which leaves no headroom.
5. Batched generation is not always identical to batch 1 for MedGemma (14/16 at b16, 18/24 at b24; left padding plus bf16). CheXOne 24/24 and UniRG 4-bit 16/16 were identical, and UniRG 8-bit was 7/8 at b8. Keep the batch size fixed between pilot and test, which `exp9_design.BATCH` does.
6. LLaVA-Rad writes comparison-style text when there is no indication, and MAIRA-2 changes register with indication N/A versus a given indication. Both are relevant to the indication conditions.
7. MedGemma 1.5 has no official CXR report prompt; ours is documented above.
8. HF generate on this WSL2 laptop is CPU/launch-bound (GPU about 25 to 35% busy at batch 1). The GPU itself is fine: 45 TFLOPS bf16 GEMM and 286 GB/s copy measured.

## vLLM

Pending: the benchmark (`scripts/exp9_vllm_bench.py`, env `xrb-vllm`: vllm 0.11.2, torch 2.9.0+cu128,
transformers 4.57.1) is queued on the GPU lock behind the val pilot. Results will be added here.
