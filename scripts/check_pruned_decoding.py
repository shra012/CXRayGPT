#!/usr/bin/env python3
"""Equivalence + speed check for the pruned / continuous greedy loops (``--decode-loop``), P7 style.

Regenerates the 200 G-SMOKE val-selection-subset studies with the smoke checkpoint at the P7
settings (bf16 non-quantised modules, batch 40, prompt-length bucketing, 4-bit NF4 bf16 compute,
greedy, 160 new tokens, ``--vram-cap-mib 14336``; U-Zero prompt labels as P6(8) allows for smoke
pipeline checks) with each requested decode loop, then compares against the existing P7 batch-40
outputs (``generations_p7/G1_smoke_step211_bf16_b40_bucket.csv``, HF loop):

* **Rule (as P7):** CheXbert 4-class cell agreement (200 studies x 14 labels) >= 98% vs the P7
  batch-40 outputs -> PASS. Also reported: binary U-Zero agreement, all-14 agreement, the lowest
  per-label agreement, exact text match, same-length rate, mean new tokens, stop reasons, empty
  rate, and the same quantities against the fp32 G-SMOKE reference (informational).
* **Speed:** g (new tokens/s), seconds per study, the decoder's row-step counters, and the ratio
  to the P7 batch-40 HF run (68.3 tok/s, 1.06 s/study).
* **VRAM:** torch peak reserved/allocated from the generation record and the nvidia-smi peak
  sampled every 0.5 s during each generation (whole GPU: the run refuses to start when another
  process holds more than ``--max-baseline-mib``, so the peak and the timing are this run's).
  The P6(8) limit is 14,848 MiB on the higher of the two.
* Optional ``--fp32-control``: the pruned loop with fp32 non-quantised modules at batch 16 without
  bucketing, i.e. the G-SMOKE reference settings except the loop; its exact-match rate against
  the fp32 reference isolates the loop from the dtype / batch changes on the real 4-bit model.

Everything printed and written by this script is an aggregate. Generated texts and per-study
CheXbert labels stay in the git-ignored run directory and are never printed. Val only; no test
access. GPU: run only when nothing else uses the GPU (the generator training run must be done).

Use ``--dry-run`` to check the inputs and print the exact commands without running anything.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
SMOKE = REPO / "experiments" / "experiment2" / "runs" / "smoke_20261016T235126Z"
RUN_DIR = SMOKE / "train" / "smoke_G1_seed20261015_20261017T003338Z"
CHECKPOINT = "smoke_step211"
P7_B40 = SMOKE / "generations_p7" / "G1_smoke_step211_bf16_b40_bucket"            # .csv / .json (HF loop)
FP32_REF = SMOKE / "generations" / "G1_seed20261015_val_val_selection_subset_smoke_step211"
DEFAULT_OUT = SMOKE / "generations_p8"
LLM_PY = Path("/home/shravan/anaconda3/envs/xrb-llm/bin/python")
CHEXBERT_PY = Path("/home/shravan/anaconda3/envs/xraygpt/bin/python")
N_STUDIES = 200
AGREEMENT_RULE = 0.98
VRAM_LIMIT_MIB = 14848
P7_SPEED = {"g_new_tok_per_s": 68.3, "seconds_per_study": 1.06}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modes", nargs="+", default=["pruned", "continuous"], choices=("pruned", "continuous"))
    p.add_argument("--refill-min", type=int, default=None, help="continuous: passed to generate_reports.py")
    p.add_argument("--batch-size", type=int, default=40, help="P7 addendum: 40")
    p.add_argument("--fp32-control", action="store_true", help="also run pruned fp32 b16 unbucketed vs the fp32 reference")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--llm-python", type=Path, default=LLM_PY)
    p.add_argument("--chexbert-python", type=Path, default=CHEXBERT_PY)
    p.add_argument("--max-baseline-mib", type=int, default=1024,
                   help="refuse to start a generation when the GPU already has more memory in use")
    p.add_argument("--skip-generate", action="store_true", help="reuse existing outputs in --out-dir")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--label-worker", nargs=3, metavar=("IN_CSV", "OUT_CSV", "CACHE_NPZ"), help=argparse.SUPPRESS)
    return p.parse_args(argv)


# ------------------------------------------------------------------ runs
def runs(args) -> List[Dict[str, object]]:
    out = []
    for mode in args.modes:
        out.append({"key": f"bf16_b{args.batch_size}_{mode}", "mode": mode, "dtype": "bf16", "batch": args.batch_size,
                    "bucketing": True, "name": f"G1_smoke_step211_bf16_b{args.batch_size}_bucket_{mode}"})
    if args.fp32_control:
        out.append({"key": "fp32_b16_pruned", "mode": "pruned", "dtype": "fp32", "batch": 16, "bucketing": False,
                    "name": "G1_smoke_step211_fp32_b16_pruned"})
    return out


def gen_command(args, r) -> List[str]:
    cmd = [str(args.llm_python), str(REPO / "scripts" / "generate_reports.py"), "--source", "trained",
           "--run-dir", str(RUN_DIR.relative_to(REPO)), "--checkpoint", CHECKPOINT, "--smoke",
           "--smoke-label-source", "manifest_uzero", "--split", "val", "--limit", str(N_STUDIES),
           "--batch-size", str(r["batch"]), "--nonquant-dtype", r["dtype"], "--precision", "bf16",
           "--length-bucketing" if r["bucketing"] else "--no-length-bucketing", "--vram-cap-mib", "14336",
           "--decode-loop", r["mode"], "--out-dir", str(args.out_dir.relative_to(REPO) if args.out_dir.is_relative_to(REPO)
                                                      else args.out_dir), "--name", r["name"]]
    if r["mode"] == "continuous" and args.refill_min is not None:
        cmd += ["--refill-min", str(args.refill_min)]
    return cmd


def gpu_used_mib() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
        return max(int(x) for x in out.split())
    except Exception:  # noqa: BLE001
        return None


class SmiSampler(threading.Thread):
    def __init__(self, every_s: float = 0.5):
        super().__init__(daemon=True)
        self.every, self.peak, self.n, self._halt = every_s, None, 0, threading.Event()

    def run(self):
        while not self._halt.is_set():
            v = gpu_used_mib()
            if v is not None:
                self.peak = v if self.peak is None else max(self.peak, v)
                self.n += 1
            self._halt.wait(self.every)

    def stop(self):
        self._halt.set()
        self.join(timeout=30)


def generate(args, r) -> Dict[str, object]:
    base = gpu_used_mib()
    if base is None:
        raise SystemExit("nvidia-smi unavailable: this check needs the GPU")
    if base > args.max_baseline_mib:
        raise SystemExit(f"GPU already has {base} MiB in use (> {args.max_baseline_mib}); another process (training?) "
                         "owns it. Timings and VRAM would be invalid: wait until it is free")
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    sampler = SmiSampler()
    sampler.start()
    t0 = time.time()
    try:
        subprocess.run(gen_command(args, r), cwd=REPO, env=env, check=True)
    finally:
        sampler.stop()
    return {"baseline_mib": base, "nvidia_smi_peak_mib": sampler.peak, "smi_samples": sampler.n,
            "wall_seconds": time.time() - t0}


# ------------------------------------------------------------------ CheXbert (subprocess in the chexbert env, CPU)
def label_worker(in_csv: str, out_csv: str, cache: str) -> int:
    import pandas as pd

    spec = importlib.util.spec_from_file_location("chexbert_label", REPO / "scripts" / "chexbert_label.py")
    cb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cb)
    df = pd.read_csv(in_csv, dtype={"study_id": str}, keep_default_na=False)
    lab = cb.CheXbertLabeler(device="cpu", cache_path=Path(cache)).label(df["generated_report"].tolist())
    out = pd.concat([df[["study_id"]].reset_index(drop=True), cb.labels_to_frame(lab)], axis=1)
    out.to_csv(out_csv, index=False)
    print(json.dumps({"rows": len(df), "labels_written": True}))      # aggregate only
    return 0


def label_command(args, csv: Path) -> List[str]:
    return [str(args.chexbert_python), str(Path(__file__).resolve()), "--label-worker", str(csv),
            str(labels_path(args, csv)), str(args.out_dir / "chexbert_cache.npz")]


def labels_path(args, csv: Path) -> Path:
    return args.out_dir / f"{csv.stem}.chexbert.csv"


def label(args, csv: Path) -> Path:
    out = labels_path(args, csv)
    if not out.exists() or out.stat().st_mtime < csv.stat().st_mtime:
        subprocess.run(label_command(args, csv), cwd=REPO, check=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"})
    return out


# ------------------------------------------------------------------ comparison (aggregates only)
def compare(ref_csv: Path, ref_lab: Path, cand_csv: Path, cand_lab: Path) -> Dict[str, object]:
    import numpy as np
    import pandas as pd

    kw = {"dtype": {"study_id": str}, "keep_default_na": False}
    a, b = pd.read_csv(ref_csv, **kw), pd.read_csv(cand_csv, **kw)
    if a["study_id"].tolist() != b["study_id"].tolist():
        raise SystemExit(f"{cand_csv.name}: study order differs from {ref_csv.name}")
    la = pd.read_csv(ref_lab, dtype={"study_id": str}).set_index("study_id").loc[a["study_id"]]
    lb = pd.read_csv(cand_lab, dtype={"study_id": str}).set_index("study_id").loc[a["study_id"]]
    conds = list(la.columns)
    A, B = la.to_numpy(), lb.to_numpy()
    same_text = (a["generated_report"].to_numpy() == b["generated_report"].to_numpy())
    cell = A == B
    pa, pb = A == 1, B == 1                                       # U-Zero: positive vs everything else
    tp, fp, fn = int((pa & pb).sum()), int((~pa & pb).sum()), int((pa & ~pb).sum())
    per_label = {c: float(cell[:, j].mean()) for j, c in enumerate(conds)}
    return {
        "n": len(a),
        "exact_match_rate": float(same_text.mean()),
        "chexbert_cell_agreement_4class_14": float(cell.mean()),
        "chexbert_cell_agreement_binary_uzero_14": float((pa == pb).mean()),
        "chexbert_study_all14_agree_4class": float(cell.all(axis=1).mean()),
        "chexbert_study_all14_agree_4class_among_text_differs": (float(cell.all(axis=1)[~same_text].mean())
                                                                  if (~same_text).any() else None),
        "chexbert_per_label_agreement_4class": per_label,
        "chexbert_min_label_agreement_4class": min(per_label.values()),
        "uzero_positive_f1_vs_reference": (2 * tp / (2 * tp + fp + fn)) if (tp + fp + fn) else None,
        "chexbert_positive_rate_14": float(pb.mean()),
        "reference_chexbert_positive_rate_14": float(pa.mean()),
        "mean_new_tokens": float(b["n_new_tokens"].mean()),
        "reference_mean_new_tokens": float(a["n_new_tokens"].mean()),
        "same_length_rate": float((a["n_new_tokens"].to_numpy() == b["n_new_tokens"].to_numpy()).mean()),
        "mean_abs_new_token_diff": float(np.abs(a["n_new_tokens"].to_numpy() - b["n_new_tokens"].to_numpy()).mean()),
        "stop_reason_counts": b["stop_reason"].value_counts().to_dict(),
        "empty_rate": float((b["generated_report"].str.strip() == "").mean()),
    }


def speed(rec: Dict[str, object], smi: Optional[Dict[str, object]]) -> Dict[str, object]:
    peak = rec.get("peak_vram") or {}
    smi_peak = (smi or {}).get("nvidia_smi_peak_mib")
    worst = max([v for v in (peak.get("reserved_mib"), smi_peak) if v is not None], default=None)
    g, sps = rec.get("new_tokens_per_s_g"), rec.get("seconds_per_study")
    return {"g_new_tok_per_s": g, "seconds_per_study": sps, "generation_seconds": rec.get("generation_seconds"),
            "speedup_vs_p7_b40_hf_seconds_per_study": (P7_SPEED["seconds_per_study"] / sps) if sps else None,
            "g_ratio_vs_p7_b40_hf": (g / P7_SPEED["g_new_tok_per_s"]) if g else None,
            "torch_peak_vram": peak, "nvidia_smi": smi, "vram_worst_mib": worst,
            "vram_within_limit": (worst <= VRAM_LIMIT_MIB) if worst is not None else None,
            "decode_stats": (rec.get("decoding") or {}).get("decode_stats"),
            "decoding": {k: v for k, v in (rec.get("decoding") or {}).items() if k != "decode_stats"},
            "code": rec.get("code", {}).get("commit"), "code_dirty": rec.get("code", {}).get("dirty")}


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.label_worker:
        return label_worker(*args.label_worker)
    args.out_dir = args.out_dir if args.out_dir.is_absolute() else (REPO / args.out_dir)
    plan = runs(args)
    needed = [RUN_DIR / "run_record.json", P7_B40.with_suffix(".csv"), P7_B40.with_suffix(".json"),
              FP32_REF.with_suffix(".csv"), args.llm_python, args.chexbert_python]
    missing = [str(p) for p in needed if not Path(p).exists()]
    print(f"[check] inputs: {len(needed) - len(missing)}/{len(needed)} present" + (f"; MISSING {missing}" if missing else ""))
    if args.dry_run:
        print(f"[dry-run] out dir: {args.out_dir}")
        print(f"[dry-run] GPU memory in use now: {gpu_used_mib()} MiB (generation refuses above {args.max_baseline_mib})")
        for r in plan:
            print(f"[dry-run] generate {r['key']}:\n  HF_HUB_OFFLINE=1 " + shlex.join(gen_command(args, r)))
        for csv in [P7_B40.with_suffix(".csv"), FP32_REF.with_suffix(".csv")] + \
                   [args.out_dir / f"{r['name']}.csv" for r in plan]:
            print("[dry-run] chexbert (CPU): CUDA_VISIBLE_DEVICES= " + shlex.join(label_command(args, csv)))
        print(f"[dry-run] rule: 4-class CheXbert cell agreement vs {P7_B40.name} >= {AGREEMENT_RULE:.0%} (P7); "
              f"VRAM <= {VRAM_LIMIT_MIB} MiB (P6(8))")
        return 1 if missing else 0
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    smi: Dict[str, Dict[str, object]] = {}
    smi_path = args.out_dir / "nvidia_smi_peaks.json"
    if smi_path.exists():
        smi = json.loads(smi_path.read_text())
    if not args.skip_generate:
        for r in plan:
            print(f"[check] generating {r['key']} ...", flush=True)
            smi[r["key"]] = generate(args, r)
            smi_path.write_text(json.dumps(smi, indent=2))
    p7_csv, ref_csv = P7_B40.with_suffix(".csv"), FP32_REF.with_suffix(".csv")
    p7_lab, ref_lab = label(args, p7_csv), label(args, ref_csv)
    result: Dict[str, object] = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 "population": f"first {N_STUDIES} rows of val_selection_subset (G-SMOKE)",
                                 "checkpoint": f"{RUN_DIR.name}/{CHECKPOINT}", "rule": {
                                     "chexbert_cell_agreement_4class_14_vs_p7_b40_min": AGREEMENT_RULE,
                                     "vram_limit_mib": VRAM_LIMIT_MIB},
                                 "p7_b40_hf": {"path": str(p7_csv.relative_to(REPO)), "speed": P7_SPEED},
                                 "fp32_reference": str(ref_csv.relative_to(REPO)), "runs": {}}
    ok_all = True
    for r in plan:
        csv = args.out_dir / f"{r['name']}.csv"
        rec = json.loads(csv.with_suffix(".json").read_text())
        lab = label(args, csv)
        entry = {"settings": {k: r[k] for k in ("mode", "dtype", "batch", "bucketing")},
                 "path": str(csv.relative_to(REPO)) if csv.is_relative_to(REPO) else str(csv),
                 "speed": speed(rec, smi.get(r["key"])),
                 "vs_fp32_reference": compare(ref_csv, ref_lab, csv, lab)}
        if r["dtype"] == "bf16":
            entry["vs_p7_b40_hf"] = compare(p7_csv, p7_lab, csv, lab)
            agree = entry["vs_p7_b40_hf"]["chexbert_cell_agreement_4class_14"]
            vram_ok = entry["speed"]["vram_within_limit"]
            entry["pass"] = bool(agree >= AGREEMENT_RULE and vram_ok is not False
                                 and entry["vs_p7_b40_hf"]["n"] == N_STUDIES)
            ok_all &= entry["pass"]
        result["runs"][r["key"]] = entry
        v = entry.get("vs_p7_b40_hf") or entry["vs_fp32_reference"]
        sp = entry["speed"]
        print(f"[check] {r['key']}: agreement 4-class {v['chexbert_cell_agreement_4class_14']:.4f} "
              f"(binary {v['chexbert_cell_agreement_binary_uzero_14']:.4f}), exact match {v['exact_match_rate']:.3f}, "
              f"mean new tok {v['mean_new_tokens']:.1f}, stops {v['stop_reason_counts']}, empty {v['empty_rate']:.3f}; "
              f"g {sp['g_new_tok_per_s']:.1f} tok/s, {sp['seconds_per_study']:.3f} s/study "
              f"(x{sp['speedup_vs_p7_b40_hf_seconds_per_study']:.2f} vs P7 HF b40), VRAM worst {sp['vram_worst_mib']} MiB"
              + (f" -> {'PASS' if entry['pass'] else 'FAIL'}" if "pass" in entry else " (control)"), flush=True)
    result["pass_all_bf16_runs"] = ok_all
    out = args.out_dir / "pruned_equivalence_aggregates.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"[check] {'PASS' if ok_all else 'FAIL'}; aggregates: {out.relative_to(REPO)}")
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
