# Experiment 2: architecture of the current (legacy) CXRayGPT system

Status: draft, 2026-10-16. Read-only audit of `CXRayGPT1/{core.py, rag.py, cache.py, config/}`
and `CXRayGPT1/artifacts/` (configs, histories, metric JSONs, checkpoint key/shape and
optimizer-state inspection via `torch.load(..., mmap=True)` on CPU). No code was changed,
nothing ran on the GPU, and no MIMIC text or row-level data appears here.

Evidence labels:
- **[code]**: read directly in this repository.
- **[ckpt]**: verified from tensors, dtypes or optimizer state inside the four legacy
  checkpoints, or inside `prerained_minigpt4_7b_weights.pth`.
- **[upstream]**: behaviour of the upstream `xraygpt` package (a MiniGPT-4 fork). That
  package is **not vendored in this repo**: `load_xraygpt_runtime` imports it from
  `<project_root>/XRayGPT`, which does not exist here. These claims follow MiniGPT-4 /
  XRayGPT code and must be re-checked once `mbzuai-oryx/XRayGPT` is cloned for the
  reproduction.

## 1. End-to-end data flow

```
image (RGB) ──vis_processor (blip2_image_train, 224 px)──▶ EVA ViT-g/14 (frozen) ─▶ ln_vision
   ─▶ Q-Former (BERT-base, 32 learned query tokens; frozen) ─▶ 32×768
   ─▶ llama_proj  Linear(768→4096)  ─▶ img_embeds 32×4096 ──┬─▶ mean over 32 tokens ─▶ classifier
                                                              │      LayerNorm(4096)→Dropout(0.1)→Linear(4096→14)
                                                              │      → 14 sigmoid logits
                                                              └─▶ prompt_wrap (image tokens spliced into text prompt)
                                                                    ─▶ Vicuna_Radiology 7B (int8; optional LoRA) ─▶ text
```

### 1.1 Image preprocessing
- `vis_processor` is built from `cfg.datasets_cfg.openi.vis_processor.train`, the **train**
  processor, and the same object is used at evaluation (`rag.evaluate_grounded_model_on_manifest`,
  `make_dataloaders`) [code].
- In MiniGPT-4, `blip2_image_train` is `RandomResizedCrop(224, scale=(0.5, 1.0), bicubic)`,
  then ToTensor and CLIP mean/std normalisation [upstream]. **Legacy evaluation therefore
  used random crops, so its outputs were not deterministic.** Experiment 2 must use a fixed
  eval transform.

### 1.2 Image encoder
- EVA ViT-g/14: patch 14, width 1408, `pos_embed` 1×257×1408 (224 px input = 16×16 patches +
  CLS), 39 transformer blocks (MiniGPT-4 drops the last of EVA's 40), about 986 M parameters
  [ckpt].
- Weights come from `eva_vit_g.pth`, present in `~/.cache/torch/hub/checkpoints/`.
- **It is not MedCLIP.** The XRayGPT paper says "frozen medical visual encoder (MedClip)",
  but the encoder that was actually loaded is the EVA ViT-g of BLIP-2/MiniGPT-4 [ckpt].
- Frozen: `freeze_vit: true` in the MiniGPT-4 config embedded in
  `prerained_minigpt4_7b_weights.pth` [ckpt]. The ViT tensors are bit-identical across all
  four legacy checkpoints (`blocks.0.attn.qkv` equal) [ckpt].
- The ViT tensors are stored as fp32. This fits MiniGPT-4's `low_resource` mode, where
  `vit_to_cpu()` runs the ViT on the CPU in fp32 [upstream], and the Vicuna weights are int8
  [ckpt].

### 1.3 Q-Former and projection
- Q-Former: BERT-base with cross-attention, 105.1 M parameters, plus `query_tokens`
  1×32×768 [ckpt]. Initialised from `blip2_pretrained_flant5xxl.pth` (cached locally)
  [upstream]. Frozen: `freeze_qformer: true` [ckpt config]. Bit-identical across all four
  legacy checkpoints [ckpt].
- `llama_proj`: Linear(768→4096), 3,149,824 parameters. Initialised from
  `prerained_minigpt4_7b_weights.pth`, which holds **only** `llama_proj.*` plus position-id
  and rotary buffers.
- That projection is MiniGPT-4 stage-2 (cc_sbu_align) trained against the original
  `vicuna-7b`, not against Vicuna_Radiology [ckpt config]. It is **not** the XRayGPT
  MIMIC-trained checkpoint (CONTAMINATION.md §2).

### 1.4 Pooled-Q-Former classifier head (`NotebookMultitaskXRayGPT.classifier`)
- `encode_image_tokens` → `base_model.encode_img(image)` returns the **projected** tokens
  (32×4096). `pooled = img_embeds.mean(dim=1)` [code, core.py:847–858].
- So the "pooled Q-Former" feature is really pooled `llama_proj(Q-Former output)`.
- The head is LayerNorm(4096) → Dropout(0.1) → Linear(4096→**14**), with 65,550
  parameters [code + ckpt]. Its outputs follow `MIMIC14_CLASSES`: 13 CheXpert observations +
  No Finding.
- Loss: `binary_cross_entropy_with_logits` with `pos_weight = (N−n_pos)/n_pos` from the
  legacy train split [code].
- The stored legacy `pos_weight` gives Enlarged Cardiomediastinum 239.75, which implies a
  prevalence of about 0.4%. The official CheXpert U-Zero prevalence is 3.1% (EXPERIMENT1_REPORT
  §2). The legacy labels came from the regex `extract_mimic14_labels`, not the CheXpert
  table [code + ckpt].

### 1.5 Vicuna and LoRA
- Vicuna_Radiology_fp16 is LlamaForCausalLM, 32 layers, hidden size 4096, intermediate size
  11008, vocab 32000, 13.48 GB fp16 on disk (config.json, transformers 4.29.0.dev0).
- Legacy runs loaded it in **int8** (bitsandbytes 0.37 `load_in_8bit`, `low_resource`)
  [ckpt dtypes int8/uint8/fp16; upstream].
- `attach_vicuna_lora` [code]:
  - `prepare_model_for_kbit_training`, then PEFT LoRA with r=16, α=32, dropout 0.05,
    bias none, CAUSAL_LM.
  - Target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, in all
    32 layers. That is 448 LoRA tensors and **39,976,960 LoRA parameters** [ckpt].
  - It also sets `requires_grad=True` on `classifier` and `llama_proj`.

### 1.6 Generation loss (`_generation_loss`)
- The input sequence is `[BOS] + prompt_wrap(img_embeds, summary_train_prompt) + target
  tokens` [code].
- The training prompt is `###Patient: <Img><ImageHere></Img> Summarize the chest x-ray
  findings briefly and accurately. ###Doctor: `. **It contains no predicted labels.**
- Target: `summary_text + end_sym` ("###"), truncated to `max_txt_len` (160 in the MiniGPT-4
  config). Prompt and image positions are masked to −100, and the loss is the Vicuna causal
  LM cross-entropy on target tokens.
- Total loss: `cls_loss_weight (2.0) × BCE + LM` if both are present, else whichever exists
  [code, core.py:929–935]. Gradient clip 1.0; AdamW over the parameters with
  `requires_grad`.

### 1.7 Label-injection prompt (inference only)
`generate_structured_prediction` [code, core.py:1387–1409]:
1. `predict_labels(image, single_label=False)` uses the **default threshold 0.5**. The
   val-tuned per-label thresholds in `*_thresholds.json` are **not passed** on this code
   path. If no label reaches 0.5, the top-3 labels are used.
2. The summary prompt is `###Patient: <Img><ImageHere></Img> Classifier predicts: {comma-
   separated positive labels}. Describe the imaging features that support each finding in
   under 60 words. ###Doctor: `, with max 96 new tokens and temperature 0.2.
3. Only the **positive** labels are listed. The repository prompt does **not** enumerate
   every label as present or absent, as the revision plan describes. Either the manuscript
   prompt differs from this code, or the plan paraphrases it. The difference needs
   checking before Experiment 3.
4. The explanation prompt (RAG path) is `... Based on the predicted findings and cited
   evidence below, produce a grounded radiology explanation. Use citations like [DOC_ID].\n
   Predicted findings: {labels}\nEvidence:\n{evidence}\n###Doctor: `, max 180 tokens.

**Train/infer mismatch.** The generator was trained only on the label-free summary prompt
(§1.6). Label injection, the RAG evidence block and the "Classifier predicts" instruction
were applied zero-shot at inference.

### 1.8 RAG path (`rag.py`, inference only, no trainable parameters)
- **Corpus.** `data/evidence_{guideline,pubmed,ontology}.json` holds 192 + 292 + 28 = 512
  documents. They are chunked by characters or sentences (sweep: 300/400/600 chars,
  overlap 40/60), which gives 1,652 chunks (sentence, 600 chars) to 2,353 chunks (char,
  400). The manuscript's 441-chunk corpus is not what the current files produce.
- **Retriever.** `HybridRetriever`: 0.7 × TF-IDF word 1–2-gram cosine + 0.3 × TF-IDF char
  3–5-gram cosine. The query is predicted labels + findings + short summary.
- **Generation steps.**
  1. Summary from the label-injected prompt.
  2. Optional "refine summary using only supplied evidence" generation.
  3. Explanation with top-k evidence.
- **Support check.** Per sentence, TF-IDF cosine ≥ 0.18 against the best doc, and a lexical
  negation-mismatch "contradiction".
- **Legacy settings.** RAG eval configs use `split: test`, limit 8 or 64, top_k 5 or 3, and
  top_p 0.9 or 1.0. `rag_sweep_config.json` records **no split**, so it is undocumented
  whether retrieval settings were swept on test.
- **Bug risk.** The legacy classification metrics in `evaluate_grounded_model_on_manifest`
  index into the 3-class `CLASSES` list. For MIMIC-14 they are skipped, because there is no
  `label_index`.

## 2. Existing training modes (verified)

| Mode (checkpoint) | Config | Trainable tensors (optimizer states) | Losses | Init |
|---|---|---|---|---|
| `head_only.pt` | lr 1e-4, wd 1e-4, 10 ep, `disable_gen_loss: true` | 6 tensors, **3,215,374** params = `llama_proj` (3,149,824) + classifier (65,550) [ckpt] | BCE only. History epoch 1 records gen_loss 1.59, so epoch 1 apparently ran with the LM loss on (a resumed/mixed run); epochs 2–10 BCE only | MiniGPT-4 proj |
| `head_only_14k.pt` | lr 1e-4, 12 ep, BCE only, `balanced_train` (WeightedRandomSampler), thresholds by macro-F1 | same 6 tensors / 3,215,374 [ckpt] | BCE only (gen_loss NaN all epochs) | MiniGPT-4 proj |
| `lora.pt` | r16 α32 d0.05, lr 5e-5, 2 ep | 454 tensors, **43,192,334** = LoRA 39,976,960 + proj + classifier [ckpt, exact] | 2·BCE + LM | **continued from head_only**: proj relative diff vs head_only 0.07 vs MiniGPT-4 0.86; classifier relative diff 0.26 [ckpt] |
| `lora_14k.pt` | r16 α32, lr 3e-5, 3 ep | 454 / 43,192,334 [ckpt] | 2·BCE + LM | continued from head_only_14k (proj relative diff 0.076) [ckpt] |
| baseline ("zero-shot XRayGPT") | `baseline_multistep_30sample_config.json`: 30 samples, 5 staged questions + forced multilabel prompt, T 0.2 | none | none | MiniGPT-4 proj + Vicuna_Radiology. **Not** the released XRayGPT MIMIC checkpoint |

In every mode the ViT, Q-Former, query tokens and Vicuna base weights are frozen. The
checkpoints save the full `state_dict`, including the frozen 7B int8 weights, which is why
each file is 11–12 GB.

Legacy validation macro-AUROC (14 labels, regex labels, legacy val = second half of
official-validate rows): head_only_14k 0.689 at the final epoch (best 0.696, epoch 11);
lora_14k 0.690. The threshold-tuned JSONs give 0.6893 and 0.6900. **The LoRA stage did not
change the classifier's discrimination**, which matches the gradient analysis below.

## 3. Trainable-module / loss-path matrix (plan step 3)

Gradient-path notation: `BCE → classifier → pooled → llama_proj ↛ Q-Former (frozen)`.
"LM" is the Vicuna next-token loss on report tokens; its gradient reaches the image side
only through the 32 projected image-token embeddings at the Vicuna input.

### 3.1 Mode `head_only` (`freeze_for_head_only_training`, `disable_gen_loss=True`)

| Module | Params | Trainable? | Loss(es) | Gradient path |
|---|---:|---|---|---|
| Image encoder (EVA ViT-g) | ~986 M | No | none | — |
| Q-Former + query tokens | 105.1 M + 24.6 k | No | none | — |
| Projection `llama_proj` | 3.15 M | **Yes** | BCE | BCE → classifier → mean-pool → llama_proj |
| Classifier head | 65.6 k | **Yes** | BCE | direct |
| Vicuna base | 6.74 B | No | none (not run during training) | — |
| LoRA adapters | — | absent | — | — |

### 3.2 Mode `head_only` with `disable_gen_loss=False` (the code default; the epoch-1 anomaly in `head_only_history.csv`)

| Module | Trainable? | Loss(es) | Gradient path |
|---|---|---|---|
| ViT, Q-Former | No | — | — |
| `llama_proj` | Yes | **BCE + LM** | BCE path as above; LM → frozen Vicuna layers → input image-token embeddings → llama_proj |
| Classifier | Yes | BCE | direct |
| Vicuna base | No (int8 frozen) | carries the LM gradient but is not updated | — |
| LoRA | absent | — | — |

### 3.3 Mode `lora` (`attach_vicuna_lora`; LM on, `cls_loss_weight` 2.0)

| Module | Trainable? | Loss(es) | Gradient path |
|---|---|---|---|
| Image encoder | No | — | — |
| Q-Former + query tokens | No | — | — |
| `llama_proj` | **Yes** | **BCE + LM** | BCE → classifier → pool → proj; LM → Vicuna (+LoRA) → image-token inputs → proj |
| Classifier | **Yes** | **BCE only** | direct. The LM loss never touches it |
| Vicuna base (int8) | No | carries the LM gradient | — |
| LoRA adapters (r16, 7 module types × 32 layers) | **Yes** | **LM only** | LM → LoRA A/B. BCE never reaches LoRA, because the classifier branch splits off before Vicuna |

### 3.4 Inference-time components (no gradients in any mode)

| Component | Effect on classifier outputs | Effect on text |
|---|---|---|
| Label injection (threshold 0.5, top-3 fallback) | none | conditions generation |
| RAG retrieval / evidence block / support check | none | conditions generation; post-hoc scoring |

## 4. Can Vicuna-only LoRA explain a classifier gain? (plan concern)

**No, not directly.** This is verified from the code:

1. `classification_logits(image)` = `classifier(mean(llama_proj(Q-Former(ViT(image)))))`
   (core.py:854–858). The forward pass never enters `llama_model`, so LoRA weights have
   **zero direct influence** on the classifier logits. With a fixed `llama_proj` and
   classifier, adding, removing or changing LoRA leaves the 14 probabilities bit-identical
   (up to the nondeterministic crop in §1.1).
2. The only way the `lora` mode can change the classifier is through the parameters it
   trains **jointly**:
   - (a) more BCE epochs on `llama_proj` + classifier, at a new learning rate, starting from
     the head-only checkpoint;
   - (b) LM-loss gradients reshaping `llama_proj`, a shared representation that feeds the
     classifier.

   LoRA affects (b) only second-order, by changing the LM loss landscape that sends
   gradients into `llama_proj`. The same path exists **without LoRA** whenever the LM loss is
   on (§3.2).
3. So "LoRA on vs off" is confounded with "LM loss on vs off", "extra epochs" and
   "initialisation from head-only" in the legacy pipeline. A classifier difference between
   `head_only*.pt` and `lora*.pt` cannot be attributed to LoRA. The legacy numbers show no
   such difference anyway (val macro-AUROC 0.689 vs 0.690).
4. Matched contrasts that would isolate the components (DESIGN_DRAFT.md):
   - BCE only, proj + head (C4) vs BCE + LM, proj + head, no LoRA (G4 classifier): the
     effect of multitask LM supervision on the representation.
   - G4 vs BCE + LM + LoRA (G1 classifier): the indirect LoRA effect. Same epochs, same
     init, same seeds.
   - Q-Former trainable (C5): the only way to adapt the visual tokens themselves.

## 5. Facts the Experiment 2 reimplementation must not inherit

- Eval through the random-crop train processor (§1.1). Use a deterministic transform.
- Regex labels (§1.4). Use the locked U-Zero CheXpert labels.
- Default threshold 0.5 in label injection (§1.7). Use val-chosen per-label F1-max
  thresholds (EVALUATION_PROTOCOL §5.1).
- Label-free training prompt with label-injected inference prompt (§1.7). Decide
  explicitly (DESIGN_DRAFT D3).
- RAG settings with no recorded split (§1.8). Tune on val only.
- Sequential head-only → LoRA initialisation (§2). Train every variant from the same
  initialisation with the same epoch budget.
- int8 Vicuna with bitsandbytes 0.37 (`xraygpt` env). 4-bit QLoRA needs bitsandbytes ≥ 0.39
  and a newer PEFT/transformers, so a new pinned env is required.
- Single seed, no run record. Use 3 seeds and the protocol §8 record.
