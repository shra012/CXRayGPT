# Experiment 2: report scorers (RadGraph F1, GREEN)

Status: implemented and CPU-tested on 2026-10-17. Neither scorer has seen MIMIC text yet. The
real runs happen later: RadGraph on val in Phase 6, and on test in Phase 7. GREEN runs on
test only, in Phase 7, for the primary pairs. The definitions below are fixed before any
scoring (PROTOCOL_AMENDMENTS P9). CheXbert is unchanged (`scripts/chexbert_label.py`).

## 1. RadGraph F1 (`xraybench/radgraph_scorer.py`)

| Item | Value |
|---|---|
| Definition | `F1RadGraph` of Delbrouck et al. 2022 (Findings of EMNLP), computed by the Stanford AIMI `radgraph` package |
| **Primary variant** | model **`radgraph`** (the original RadGraph DyGIE++ model, Jain et al. 2021) with reward **`partial`**. Metric key `radgraph_f1` |
| Why this variant | The protocol names "partial reward, RRG_scorers implementation". `radgraph` + `partial` is the RadGraph F1 of Delbrouck et al. 2022 and of the LLaVA-Rad evaluation code (`llava/eval/rrg_eval`: `F1RadGraph(reward_level="partial")` on `radgraph==0.0.9`, whose only model is `radgraph`). |
| Also reported (no extra model run) | `radgraph_f1_simple` (entities only) and `radgraph_f1_complete` (entities and relations) |
| Optional sensitivity scorer | `radgraph-xl` / `modern-radgraph-xl` (`--model-type`; the package default is `radgraph-xl`). Not run unless requested; its archive is not downloaded yet (SHA-256 pinned in `ARCHIVES`) |
| Reference text | manifest `report_target` (protocol 4.2) |
| Per-study rule | 0 if either text is empty or whitespace-only, and 0 if either report has no entity. Otherwise F1 of the reward sets. Aggregate: mean over studies, seed-averaged, with the patient bootstrap. Deviation from the package: a whitespace-only text counts as empty, because the package would crash on it |
| Package | PyPI `radgraph==0.1.18` (MIT). sdist SHA-256 `01c37f49a6f63580c3cd6168ecda8df84771ce48c9a84766f361e3cee7423b16` (matches PyPI) |
| Model archive | HF `StanfordAIMI/RRG_scorers` @ `6646433b3ad83a10f6e141db76d0ece44312b236` (repo licence MIT), `radgraph.tar.gz` SHA-256 `7808499d3dc6c37859d3283a4258be0364104420224aeae7395f2f0f9c28bbb9` (HF LFS oid, verified). Extracted `weights.th` SHA-256 `34a529d7ffee36ad9196a0ebd84a6c911948a2c5ba9f3d8c1024c4d264719cbc`, `config.json` `602ecdc439e0292e137b505e28b9e3c96a838e0240a0e1280bbabb5bd1e8bc68`. Local copy: `models_external/RRG_scorers_6646433b/` (git-ignored) |
| Base encoder (config + vocab only; the weights come from `weights.th`) | `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext`, now `…BiomedBERT…` (MIT), HF cache revision `e1354b7a3a09615f6aba48dfad4b7a613eef7062` |
| Licence note | The RadGraph model was trained on the RadGraph dataset (PhysioNet credentialed licence). It is used locally only and is never redistributed |
| Environment | venv `/home/shravan/venvs/xrb-radgraph`, built on the `xrb-llm` interpreter with `--system-site-packages`. `xrb-llm` itself is unchanged. The extra packages are listed in `experiments/environment/requirements_xrb-radgraph_venv.txt.lock` |
| Inference | The package runs documents one at a time (batch 1), so annotations do not depend on batching. The model is loaded on the CPU (`weights_only=True`) and then moved to `--device` (`cpu` in tests, `cuda` in Phases 6 and 7). Annotations are cached per text (SHA-1 of the model type and the text) in `experiments/experiment2/scorer_cache/` (git-ignored; MIMIC-derived). CPU speed is about 8 texts/s |

Equivalence: on made-up sentences, the per-study F1 of our pipeline equals the package's own
`F1RadGraph(reward_level="all")` exactly at all three levels. Our reward port also equals
`radgraph/rewards.py` on 300 random annotation pairs (`tests/test_exp2_radgraph.py`).

## 2. GREEN (`xraybench/green_scorer.py`)

| Item | Value |
|---|---|
| Definition | Ostmeier et al. 2024 (Findings of EMNLP). GREEN = matched / (matched + Σ clinically significant errors (a)–(f)), and 0 when matched = 0. Clinically insignificant errors are parsed and reported but do not enter the score. Metric key `green`; `green_matched`, `green_sig_total` and `green_insig_total` are descriptive |
| Reference code (ported verbatim) | github.com/Stanford-AIMI/GREEN @ `29567040fba813e1d62503954ec234e056807d05` (`green_score`; MIT per `setup.py`; the repository has no LICENSE file). Ported: `make_prompt` (300-word cut per report), the chat template and messages, `clean_responses`, `parse_error_counts` and `compute_green`. Tests check the prompt SHA-256 and the parsed scores against the upstream functions |
| Model | HF `StanfordAIMI/GREEN-RadLlama2-7b` @ `832389d56bbd45a36bbd61dfa4f0be76e99f1dad`. Model-card licence `llama2` (Llama 2 Community License). Fine-tuned from `StanfordAIMI/RadLLaMA-7b`. Local copy: `models_external/GREEN-RadLlama2-7b/` (git-ignored, 13.5 GB) |
| Weights SHA-256 (HF LFS, verified) | shard 1 `6123664f…f74b`, shard 2 `624058ea…2b33`, shard 3 `d1082c88…be21b`, `tokenizer.model` `9e556afd…d347` (identical to Vicuna_Radiology's). Full values in `MODEL_FILES` |
| Small files SHA-256 (verified before use) | `tokenization_chexagent.py` `41cd5a03…6b07` (remote code: a sentencepiece LLaMA tokenizer, `legacy=False`; reviewed, with no network use on the tokenizer path), `tokenizer_config.json` `f3f9570f…0685`, plus 5 more in `SMALL_FILES` |
| Tokenizer | as upstream: `AutoTokenizer(add_eos_token=True, use_fast=True, trust_remote_code=True, padding_side="left")`, pad = EOS, truncation at 2,048 tokens. On CPU, its ids equal `LlamaTokenizer(legacy=False, add_eos_token=True)` on the GREEN prompt |
| Decoding | as upstream: greedy (`do_sample=False`), `max_length=2048` (prompt plus completion), EOS stop, `batch_decode(skip_special_tokens=True)` |
| Batching | batch 8 (upstream). Optionally sorted by prompt length (default on; `--no-length-sort` keeps the upstream input order). Outputs come back in input order |
| Precision | `fp16`, `bf16`, `8bit` (LLM.int8) or `4bit` (NF4, double quantisation, fp16 compute); the CLI default is `4bit`. Upstream uses fp16, but the fp16 weights (13,477 MiB) do not fit under the 14,848 MiB limit with a KV cache, so `fp16`/`bf16` are refused under the default 14,336 MiB allocator cap. **This needs a user decision before Phase 7** (§4) |
| Cache | completion text and parsed counts per (revision, precision, reference, candidate), in `experiments/experiment2/scorer_cache/` (git-ignored; MIMIC-derived) |
| Environment | `xrb-llm` (transformers 4.44.2, bitsandbytes 0.44.1). No new packages. Upstream pins transformers 4.40.0; the tokenizer and the LLaMA path work on 4.44.2 in the CPU tests |
| Tests | CPU only: a mock tokenizer and model (batching, order, cache), and a tiny random 2-layer LLaMA with the real GREEN tokenizer (end to end). The 7B weights have not been loaded yet |

## 3. Harness use

```bash
# per-study score files (no text); a .json sidecar holds the scorer provenance
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 /home/shravan/venvs/xrb-radgraph/bin/python scripts/evaluate_predictions.py \
    radgraph-score --predictions <generations.csv> --split val --out <name>.radgraph.csv --device cuda
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 /home/shravan/anaconda3/envs/xrb-llm/bin/python scripts/evaluate_predictions.py \
    green-score --predictions <generations.csv> --split test --out <name>.green.csv --precision 4bit
# CPU warm-up of the reference side (Phase 6 job radgraph_ref_report_target_val): annotations of the
# val report_target texts go into the same cache; the summary JSON holds aggregates only
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 /home/shravan/venvs/xrb-radgraph/bin/python scripts/evaluate_predictions.py \
    radgraph-annotate --manifest-column report_target --split val \
    --out experiments/experiment2/runs/scoring/radgraph/ref_report_target_val.annotate.json --device cpu
# bootstrapped together with CheXbert F1 (same draws; seeds must match the label file)
python3 scripts/evaluate_predictions.py evaluate --split val --gen-labels L.csv --ref-labels REF.csv \
    --radgraph-scores RG.csv [--green-scores GR.csv] --study-list experiments/experiment2/subsets/val_selection_subset.csv
python3 scripts/evaluate_predictions.py compare --split val --gen-labels-a A.csv --gen-labels-b B.csv --ref-labels REF.csv \
    --radgraph-scores-a RGA.csv --radgraph-scores-b RGB.csv
# P-rep MDD (DESIGN section 6.2): CheXbert micro-F1-14, alpha 0.025, projected to the test patient structure
python3 scripts/evaluate_predictions.py mdd --endpoint chexbert_micro_f1_14 --gen-labels-a G0b.csv --gen-labels-b G1.csv \
    --ref-labels REF.csv --alpha 0.025 [--study-list .../val_selection_subset.csv]
```

`chexbert-label` also writes a provenance sidecar `<out>.json` (device, torch version and
threads, weights SHA-256, output SHA-256, manifest column and split, git state; no text). The
CheXbert labeler is fp32 and takes the argmax per head, so `--device cpu` gives the GPU labels
up to fp32 kernel differences; the val reference labels were made on the CPU (§5).

`evaluate` and `compare` report CheXbert micro-F1-14 (primary), macro-F1-14, micro- and
macro-F1-5, per-label F1, and RadGraph F1 (`radgraph_f1`, plus `_simple` and `_complete`).
They report GREEN when a GREEN file is given. The P-rep secondary Holm family is CheXbert
macro-F1-14, micro-F1-5, macro-F1-5, `radgraph_f1` and `green`. A metric enters the family
only when its scores are supplied.

## 4. Open decisions (user)

1. **GREEN precision on the 16 GB GPU.** Upstream is fp16, which does not fit. The options:
   - `4bit` NF4 (default; about 4 GB of weights; fastest to fit);
   - `8bit` (about 7 GB; closer to fp16, slower);
   - fp16 with CPU offload (not implemented; very slow).

   An agreement check of 4-bit against fp16 cannot run on this GPU. A small check of
   4-bit against 8-bit on val-subset pairs would be a pipeline check only; GREEN is never
   used for a decision.
2. **Test scoring as test accesses.** The Phase 7 plan counts 53 accesses, following DESIGN
   §9.4 and P6(9). CheXbert, RadGraph and GREEN labelling of test text is not counted,
   because no metric is computed there. If labelling should count, the planned count changes.

## 5. Val reference labels and annotations (made on the CPU, 2026-10-18)

The GPU was busy with the Phase 4 queue, so the three val reference jobs ran on the CPU
(`CUDA_VISIBLE_DEVICES=`, 8 torch threads). They used the pipeline's own argv, except for
`--device cpu`. Their outputs are the pipeline's done-markers, so the Phase 5 and Phase 6
queues skip these jobs (checked with `--dry-run`). All files are git-ignored and MIMIC-derived.

| Job | Output (under `experiments/experiment2/`) | Rows / texts | Wall time | SHA-256 |
|---|---|---|---|---|
| `chexbert_ref_target_original_val` (primary reference) | `runs/scoring/chexbert/ref_target_original_val.csv` | 11,218 studies, 10,684 unique texts, 0 truncated | 1,565 s | `c6e8097d8a15f68f9573ff09189d4d22591e48e53ffe086363451c27d52e5013` |
| `chexbert_ref_report_target_val` (sensitivity reference) | `runs/scoring/chexbert/ref_report_target_val.csv` | 11,218 studies, 0 truncated | 1,138 s | `809641638f54edbb226e88f2cfc4ddaf7b76f8e85aa1d6966dd30add369f57a5` |
| `radgraph_ref_report_target_val` (RadGraph reference, P9) | `runs/scoring/radgraph/ref_report_target_val.annotate.json` → cache `scorer_cache/radgraph_radgraph_annotations.json.gz` | 11,218 studies, 10,653 unique texts, 0 empty, 8 with no entity | 2,406 s | cache `de9f49669600e1c6611004e7680ecb738a5a6855c21201daf8c337cfbf5c2b0f` |

There is no separate CheXbert file for the 2,500-study selection subset. `evaluate --study-list`
subsets the full-val reference file.

**CPU against GPU.**
- *CheXbert:* the CPU labels match the GPU-made Experiment 1 cache
  (`experiment1/report_targets/chexbert_cache.npz`, built by `label_preservation_check.py` on
  CUDA on 2026-10-15) for both columns. Every val text was found in that cache, and all
  157,052 label cells per column are identical (0 differences). Only val keys were looked up.
- *RadGraph:* not checked against a GPU run, because the GPU was busy. The model runs fp32
  at batch 1, so any differences can only come from fp32 kernels. A check for when the GPU
  is idle: run `radgraph-annotate` on the GPU with a separate `--cache`, then compare the
  annotations key by key.
