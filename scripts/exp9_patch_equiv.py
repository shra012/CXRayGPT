#!/usr/bin/env python
"""Experiment 9: equivalence check of the Conv3d -> linear patch-embedding replacement.

On the 4 public IU frontals x {no indication, "Shortness of breath."}:
(a) max abs difference of the patch-embedding output, original Conv3d vs the linear map with the same
    weights, on the model's own pixel_values, in fp32 and in bf16;
(b) greedy texts with the original Conv3d vs the patched linear map: identical share and, where they
    differ, the first differing generated-token position.
No MIMIC data is read. Run through the GPU lock in the model's env, e.g.::

    bash scripts/gpu_lock.sh /home/shravan/anaconda3/envs/xrb-vlm2/bin/python scripts/exp9_patch_equiv.py --model unirg --quant 8bit
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

IU_DIR = REPO / "data/external/iu-xray-stored"
IU_UIDS = (1, 3, 2, 18)
INDICATIONS = (None, "Shortness of breath.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["unirg", "chexone"])
    ap.add_argument("--quant", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from PIL import Image

    from xraybench import exp9_models as M

    # load with the ORIGINAL Conv3d (flags off), patch in place afterwards
    M.UNIRG_PATCH_EMBED_LINEAR = False
    h = M.load_model(args.model, quant=args.quant)
    vis = h.model.model.visual if args.model == "unirg" else h.model.visual
    pe = vis.patch_embed
    orig_forward = pe.forward
    w = pe.proj.weight
    imgs = {u: Image.open(IU_DIR / f"iu_{u}.jpg") for u in IU_UIDS}
    pairs = [(u, i) for u in IU_UIDS for i in INDICATIONS]

    # (a) patch-embedding output difference
    diffs = {"fp32": 0.0, "bf16": 0.0}
    with torch.inference_mode():
        for u in IU_UIDS:
            enc, _ = M.build_inputs(h, [imgs[u]], [None])
            pv = enc["pixel_values"].to("cuda")
            for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
                ww, bb = w.to(dt), (pe.proj.bias.to(dt) if pe.proj.bias is not None else None)
                x5 = pv.to(dt).view(-1, w.shape[1], w.shape[2], w.shape[3], w.shape[4])
                conv = F.conv3d(x5, ww, bb, stride=tuple(w.shape[2:])).view(-1, w.shape[0])
                lin = F.linear(pv.to(dt).reshape(-1, w[0].numel()), ww.reshape(w.shape[0], -1), bb)
                diffs[name] = max(diffs[name], (conv.float() - lin.float()).abs().max().item())

    # (b) greedy texts, original vs patched; token ids for first-difference position
    def gen_ids():
        ids, t0 = [], time.time()
        for u, i in pairs:
            enc, _ = M.build_inputs(h, [imgs[u]], [i])
            enc = enc.to("cuda")
            with torch.inference_mode():
                o = h.model.generate(**enc, max_new_tokens=M.DEFAULT_MAX_NEW_TOKENS[args.model], do_sample=False,
                                     num_beams=1, use_cache=True, temperature=None, top_p=None, top_k=None)
            ids.append(o[0, enc["input_ids"].shape[1]:].tolist())
        return ids, time.time() - t0

    ids_orig, s_orig = gen_ids()
    # same replacement as xraybench.exp9_models._patch_embed_as_linear (UniRG); for CheXOne
    # (Qwen2.5-VL, same Conv3d with kernel == stride) it is applied here only, not in the adapter.
    def forward(self, hidden_states):
        wt = self.proj.weight
        x = hidden_states.to(wt.dtype).reshape(-1, wt[0].numel())
        return F.linear(x, wt.reshape(wt.shape[0], -1), self.proj.bias)

    pe.forward = types.MethodType(forward, pe)
    assert pe.forward != orig_forward
    ids_lin, s_lin = gen_ids()
    tok = h.processor.tokenizer
    rows = []
    for (u, i), a, b in zip(pairs, ids_orig, ids_lin):
        first = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if first is None and len(a) != len(b):
            first = min(len(a), len(b))
        ta = M.postprocess(args.model, tok.decode(a, skip_special_tokens=True))
        tb = M.postprocess(args.model, tok.decode(b, skip_special_tokens=True))
        rows.append({"uid": u, "indication": i, "identical_tokens": a == b, "identical_text": ta == tb,
                     "first_diff_token": first, "n_tokens": [len(a), len(b)]})
    rec = {"model": args.model, "quant": args.quant, "patch_embed_max_abs_diff": diffs,
           "identical_text": f"{sum(r['identical_text'] for r in rows)}/{len(rows)}",
           "identical_tokens": f"{sum(r['identical_tokens'] for r in rows)}/{len(rows)}",
           "seconds_8_reports": {"conv3d": round(s_orig, 1), "linear": round(s_lin, 1)}, "rows": rows}
    out = args.out or REPO / "runs/exp9_smoke" / f"patch_equiv_{args.model}{'_' + args.quant if args.quant else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print("RESULT " + json.dumps({k: v for k, v in rec.items() if k != "rows"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
