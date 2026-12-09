#!/usr/bin/env python
"""Experiment 9 smoke test: one model, 4 public IU X-ray frontals x {no indication, dummy indication}.

Measures load time, VRAM peak (torch max_memory_allocated and nvidia-smi polling), s/report at batch 1
and at increasing batch sizes until the torch peak passes --vram-cap-gib or OOM. Writes a JSON record
(generated text for the public IU images included). No MIMIC data is read.

Run through the GPU lock, e.g.::

    bash scripts/gpu_lock.sh conda run -n xrb-vlm python scripts/exp9_smoke.py --model chexone
    bash scripts/gpu_lock.sh conda run -n xrb-llm python scripts/exp9_smoke.py --model llava-rad --dtype fp16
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
# Chosen from the IU "Problems" field only (no report text read): 1, 3 = "normal"; 2 = Cardiomegaly;
# 18 = Pleural Effusion.
IU_UIDS = {1: "normal", 3: "normal", 2: "Cardiomegaly", 18: "Pleural Effusion"}
INDICATIONS = (None, "Shortness of breath.")


class SmiPoller(threading.Thread):
    def __init__(self, dt=1.0):
        super().__init__(daemon=True)
        self.dt, self.peak, self.stop = dt, 0, False

    def run(self):
        while not self.stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.peak = max(self.peak, int(out.split()[0]))
            except Exception:
                pass
            time.sleep(self.dt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--quant", default=None)
    ap.add_argument("--batch-sizes", default="2,4,8,16")
    ap.add_argument("--vram-cap-gib", type=float, default=13.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import torch
    from PIL import Image

    from xraybench import exp9_models as M

    out = args.out or REPO / "runs/exp9_smoke" / f"{args.model}{'_' + args.quant if args.quant else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs = {u: Image.open(IU_DIR / f"iu_{u}.jpg") for u in IU_UIDS}
    for im in imgs.values():
        im.load()
    pairs = [(u, ind) for u in IU_UIDS for ind in INDICATIONS]

    smi = SmiPoller()
    smi.start()
    torch.cuda.reset_peak_memory_stats()
    h = M.load_model(args.model, dtype=args.dtype, quant=args.quant)
    rec = {"model": args.model, "settings": h.record(), "load_seconds": round(h.load_seconds, 1),
           "vram_after_load_gib": torch.cuda.memory_allocated() / 2**30, "images": IU_UIDS}
    torch.cuda.synchronize()

    # warm-up (not timed)
    M.generate_batch(h, [imgs[1]], [None])

    # batch 1
    torch.cuda.reset_peak_memory_stats()
    smi.peak = 0
    b1, t_total = [], 0.0
    for u, ind in pairs:
        torch.cuda.synchronize()
        t = time.time()
        r = M.generate_batch(h, [imgs[u]], [ind], return_meta=True)[0]
        torch.cuda.synchronize()
        dt = time.time() - t
        t_total += dt
        b1.append({"uid": u, "label": IU_UIDS[u], "indication": ind, "seconds": round(dt, 2),
                   "n_new_tokens": r["n_new_tokens"], "stop_reason": r["stop_reason"], "text": r["text"],
                   "raw_differs": r["raw"].strip() != r["text"]})
        print(json.dumps({k: b1[-1][k] for k in ("uid", "indication", "seconds", "n_new_tokens", "stop_reason")}),
              flush=True)
    rec["batch1"] = {"s_per_report": t_total / len(pairs),
                     "mean_new_tokens": sum(r["n_new_tokens"] for r in b1) / len(b1),
                     "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
                     "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                     "nvidia_smi_peak_mib": smi.peak, "outputs": b1}

    # larger batches (LLaVA-Rad adapter is batch 1 only)
    rec["batches"] = []
    if args.model != "llava-rad":
        ref = {(r["uid"], r["indication"]): r["text"] for r in b1}
        for bs in [int(x) for x in args.batch_sizes.split(",")]:
            sel = [pairs[k % len(pairs)] for k in range(bs)]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            smi.peak = 0
            try:
                torch.cuda.synchronize()
                t = time.time()
                res = M.generate_batch(h, [imgs[u] for u, _ in sel], [i for _, i in sel], return_meta=True)
                torch.cuda.synchronize()
                dt = time.time() - t
            except torch.cuda.OutOfMemoryError:
                rec["batches"].append({"batch_size": bs, "oom": True})
                print(json.dumps(rec["batches"][-1]), flush=True)
                break
            peak = torch.cuda.max_memory_allocated() / 2**30
            same = sum(r["text"] == ref[p] for r, p in zip(res, sel))
            rec["batches"].append({"batch_size": bs, "seconds": round(dt, 2), "s_per_report": dt / bs,
                                   "max_new_tokens_in_batch": max(r["n_new_tokens"] for r in res),
                                   "peak_alloc_gib": peak, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                                   "nvidia_smi_peak_mib": smi.peak, "identical_to_batch1": f"{same}/{bs}"})
            print(json.dumps(rec["batches"][-1]), flush=True)
            if peak > args.vram_cap_gib:
                break
    smi.stop = True
    out.write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({"out": str(out), "load_s": rec["load_seconds"], "b1_s": rec["batch1"]["s_per_report"],
                      "b1_peak_gib": rec["batch1"]["peak_alloc_gib"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
