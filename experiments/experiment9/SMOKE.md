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
| UniRG-CXR, 8-bit, linear patch embedding (pilot engine until a17bb53) | xrb-vlm2 | as above | ~43 | 9.9 GiB | **12.8** (from the equivalence run, 103 s / 8) | ~10 GiB | not re-measured (GPU held by the pilot) | | | |
| UniRG-CXR, 4-bit NF4, Conv3d (before patch; the frozen engine is NF4 + linear patch, b16) | xrb-vlm2 | bnb nf4 | 41 | 6.7 GiB | 27.4 (51) | 6.9 GiB / 7.4 GB | 16 | 13.4 | 8.2 GiB / 8.9 GB | 16/16 |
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
- Frozen engine: **4-bit NF4 (double quant, bf16 compute; vision tower and `lm_head` in bf16), batch 16, with the linear patch embedding** (`UNIRG_PATCH_EMBED_LINEAR = True`, recorded as `record()["patch_embed"]`), for both pilot and test.
  - This follows the user decision in commit a17bb53 on `exp9_design.QUANT/BATCH`.
  - It supersedes the earlier 8-bit choice, which ran at about 15 s/report on the val pilot. **Superseded 2026-12-09 (user decision, before the freeze): 8-bit ran ~15 s/report on the val pilot, so UniRG-CXR uses 4-bit NF4 + linear patch embedding at batch 16 for pilot and test (`exp9_design.QUANT/BATCH`).**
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
- Decision (coordinator, 2026-12-09): the linear patch embedding stays on for both pilot and test, and the flag is not changed again. The quantisation later moved from 8-bit to NF4 (a17bb53).
- This equivalence check was run in 8-bit. It was not repeated in NF4, because the patch only touches the bf16 vision tower, which NF4 leaves unquantised.
- CheXOne has no such slowdown (torch 2.6) and is unchanged.

## Projected GPU hours

Projection: (s/report) x reports / 3600, for one pass of 10 conditions. Where the running val pilot already
measured a real rate (729 rows, its batch sizes), that rate is used; it is slower than the smoke for MedGemma
because pilot inputs include blank and noise images and longer outputs.

| Model | s/report used | Source | 500 x 10 = 5,000 (val pilot) | 1,164 x 10 = 11,640 (test) |
|---|---|---|---|---|
| CheXOne b16 | 1.19 | pilot CHX1 p1: 865 s / 729 | 1.7 h | 3.8 h |
| MedGemma b16 | 2.89 | pilot MGEM p1: 2108 s / 729 | 4.0 h | 9.3 h |
| MAIRA-2 b1 | 7.5 | pilot MAI2 p1: 3834 s / 508 rows after the resume (smoke 2.8; pilot inputs give longer outputs) | 10.4 h | 24.3 h |
| UniRG-CXR NF4 + linear patch b16 | pending | NF4 + patch rate to come from the pilot; 8-bit pilot was about 15 s, Conv3d NF4 b16 smoke 13.4 s | | |
| LLaVA-Rad b1 | 7.2 | smoke | 10.0 h | 23.2 h |
| **Total without UniRG-CXR** | | | **~26 h** | **~61 h** |

Without vLLM, MAIRA-2 and LLaVA-Rad are the slowest of the four HF engines. vLLM (section below) would cut the
CheXOne and MedGemma rows to minutes. MAIRA-2 (custom `trust_remote_code` class) and LLaVA-Rad (own code) were
not benchmarked in vLLM.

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

Setup:
- Script `scripts/exp9_vllm_bench.py` in env `xrb-vllm` (vllm 0.11.2, torch 2.9.0+cu128, transformers 4.57.1). Records: `runs/exp9_smoke/vllm_{chexone,medgemma}.json`.
- Same 8 IU (image, indication) inputs and the same prompt strings: the HF chat template applied to the `TEMPLATES` messages. For CheXOne the images go through `process_vision_info`, with the same min/max pixels.
- Decoding: greedy (temperature 0), same `max_tokens`. The model `generation_config` is applied by vLLM by default (CheXOne `repetition_penalty` 1.05).
- Engine: `gpu_memory_utilization` 0.85, `max_model_len` 4096, `max_num_seqs` 16, CUDA graphs on.
- Throughput: 64 requests (the 8 cycled) submitted at once.
- Parity: the 8 vLLM texts compared with the HF batch-1 texts after the same post-processing.

| Model | vLLM s/report (reports/s) | HF s/report, same IU inputs (best batch) | HF s/report, val pilot | Speedup vs HF smoke / pilot | Peak VRAM (smi) | Load (incl. compile) | Identical to HF | Identical inside the 64-request batch |
|---|---|---|---|---|---|---|---|---|
| CheXOne | 0.061 (16.5/s) | 0.98 (b24) | 1.19 (b16) | 16x / 20x | 13.6 GB | 51 s | 4/8 | 7/8 |
| MedGemma 1.5 4B | 0.116 (8.6/s) | 1.09 (b16) | 2.89 (b16) | 9x / 25x | 13.0 GB | 85 s | 6/8 | 8/8 |
| UniRG-CXR | not run | | | | | | | |

UniRG-CXR was not run: per the coordinator, NF4 in HF is the frozen choice, so the vLLM bf16-does-not-fit /
fp8 path was cancelled.

**Parity.**
- vLLM greedy text is close to HF but not identical.
- Every difference is either:
  - one trailing sentence present in HF but missing in vLLM ("No acute osseous abnormality identified.", "There is evidence of cervical spine fusion hardware."), or
  - a one-word wording change (CheXOne uid 2: "wires remain intact" vs "wires are intact").
- None contradicts the HF output on these inputs.
- Within vLLM, CheXOne batch composition changed 1/8 texts. This is the same kind of batch-dependence that HF shows for MedGemma.

**Recommendation.**
- vLLM is 9 to 25x faster for CheXOne and MedGemma within about 13.6 GB. But it is a different engine: 4/8 and 6/8 texts are identical to HF.
- Under the protocol it can be used only as the single frozen engine for a model, for both pilot and test.
- The HF engines for these two models are already the cheapest: about 13 h of the about 61 h test projection without UniRG. So switching saves at most about 12 GPU-hours on test.
- If adopted, the CHX1 and MGEM pilot passes would have to be regenerated with vLLM. That costs minutes: 5,000 reports x 0.1 s is about 10 min per model, plus about 1 to 1.5 min load and compile.
- To make it deterministic, fix `max_num_seqs` and the request order.
- Otherwise keep HF. The bigger remaining cost is LLaVA-Rad and MAIRA-2 at batch 1, which vLLM does not cover here.
- The decision belongs to the coordinator before the freeze. `xraybench/exp9_models.py` has no vLLM path and was not changed.
