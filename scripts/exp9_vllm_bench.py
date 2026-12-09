#!/usr/bin/env python
"""Experiment 9: vLLM throughput / parity check against HF generate (env ``xrb-vllm``).

Same 4 public IU X-ray frontals x {no indication, dummy indication} as scripts/exp9_smoke.py, same
prompt strings (rendered by the model's HF processor chat template from xraybench.exp9_models
TEMPLATES), greedy (temperature 0). Parity: share of the 8 texts identical to the HF batch-1 texts in
runs/exp9_smoke/<model>[_quant].json after the same postprocess. Throughput: --n-requests prompts
(the 8 cycled) submitted at once with max_num_seqs=--concurrency. No MIMIC data is read.

    bash scripts/gpu_lock.sh /home/shravan/anaconda3/envs/xrb-vllm/bin/python scripts/exp9_vllm_bench.py --model chexone
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

IU_DIR = REPO / "data/external/iu-xray-stored"
IU_UIDS = {1: "normal", 3: "normal", 2: "Cardiomegaly", 18: "Pleural Effusion"}   # as scripts/exp9_smoke.py
INDICATIONS = (None, "Shortness of breath.")


def peak_smi(stop, box):
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            box[0] = max(box[0], int(out.split()[0]))
        except Exception:
            pass
        time.sleep(1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["chexone", "medgemma", "unirg"])
    ap.add_argument("--quantization", default=None, help="vLLM quantization, e.g. fp8 or bitsandbytes")
    ap.add_argument("--hf-ref", default=None, help="HF smoke JSON to compare against")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--n-requests", type=int, default=64)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    from xraybench import exp9_models as M

    name = args.model
    path = str(M.MODEL_DIRS[name])
    pk = {}
    if name == "chexone":
        pk = {"min_pixels": M.CHEXONE_MIN_PIXELS, "max_pixels": M.CHEXONE_MAX_PIXELS}
    elif name == "unirg":
        pk = {"min_pixels": M.UNIRG_PIXELS, "max_pixels": M.UNIRG_PIXELS}
    proc = AutoProcessor.from_pretrained(path, **pk)
    h = M.Handle(name, None, proc, "cpu", "bf16", None, None, 0.0)

    imgs = {u: Image.open(IU_DIR / f"iu_{u}.jpg").convert("RGB") for u in IU_UIDS}
    pairs = [(u, ind) for u in IU_UIDS for ind in INDICATIONS]
    reqs = []
    for u, ind in pairs:
        # same message construction as the HF path (build_inputs), prompt via the HF chat template
        msgs = []
        if name == "unirg":
            t = M.TEMPLATES["unirg"]
            content = [{"type": "text", "text": t["context"]}, {"type": "image", "image": imgs[u]}]
            if ind:
                content.append({"type": "text", "text": t["history"].format(indication=ind)})
            content.append({"type": "text", "text": M.build_user_text(name, ind)})
        else:
            content = [{"type": "image", "image": imgs[u]}, {"type": "text", "text": M.build_user_text(name, ind)}]
        msgs = [{"role": "user", "content": content}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        image = imgs[u]
        if name in ("chexone", "unirg"):
            from qwen_vl_utils import process_vision_info

            image = process_vision_info(msgs)[0][0]   # as the HF path; vLLM's processor then applies pk
        reqs.append({"prompt": text, "multi_modal_data": {"image": image}})

    stop, box = threading.Event(), [0]
    th = threading.Thread(target=peak_smi, args=(stop, box), daemon=True)
    th.start()
    t0 = time.time()
    llm = LLM(model=path, dtype="bfloat16", quantization=args.quantization, gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, max_num_seqs=args.concurrency, limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs=pk or None, enforce_eager=args.enforce_eager, seed=0)
    load_s = time.time() - t0
    sp = SamplingParams(temperature=0.0, max_tokens=M.DEFAULT_MAX_NEW_TOKENS[name])

    llm.generate(reqs[:1], sp, use_tqdm=False)          # warm-up
    outs = llm.generate(reqs, sp, use_tqdm=False)       # parity set (8)
    texts = [M.postprocess(name, o.outputs[0].text) for o in outs]
    ntok = [len(o.outputs[0].token_ids) for o in outs]

    big = [reqs[k % len(reqs)] for k in range(args.n_requests)]
    t = time.time()
    bo = llm.generate(big, sp, use_tqdm=False)
    dt = time.time() - t
    stop.set()

    rec = {"model": name, "quantization": args.quantization, "gpu_memory_utilization": args.gpu_mem,
           "max_model_len": args.max_model_len, "concurrency": args.concurrency, "n_requests": args.n_requests,
           "enforce_eager": args.enforce_eager, "load_seconds": round(load_s, 1),
           "throughput_s_per_report": dt / len(big), "reports_per_s": len(big) / dt,
           "mean_new_tokens": sum(len(o.outputs[0].token_ids) for o in bo) / len(bo),
           "nvidia_smi_peak_mib": box[0]}
    ref_path = Path(args.hf_ref) if args.hf_ref else None
    if ref_path and ref_path.exists():
        ref = json.loads(ref_path.read_text())["batch1"]["outputs"]
        refd = {(r["uid"], r["indication"]): M.postprocess(name, r["text"]) for r in ref}
        same = [texts[k] == refd[p] for k, p in enumerate(pairs)]
        rec["identical_to_hf"] = f"{sum(same)}/{len(same)}"
        rec["hf_ref"] = str(ref_path.relative_to(REPO))
    # batch-composition check: are the 8 parity texts reproduced inside the big batch?
    rec["identical_in_big_batch"] = f"{sum(M.postprocess(name, bo[k].outputs[0].text) == texts[k] for k in range(len(reqs)))}/{len(reqs)}"
    rec["outputs"] = [{"uid": u, "indication": i, "n_new_tokens": n, "text": x} for (u, i), n, x in zip(pairs, ntok, texts)]
    out = args.out or REPO / "runs/exp9_smoke" / f"vllm_{name}{'_' + args.quantization if args.quantization else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print("RESULT " + json.dumps({k: v for k, v in rec.items() if k != "outputs"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
