#!/usr/bin/env python3
"""Experiment 8: offline operational benchmark (technical table only; val split only).

Reuses the frozen inference paths (no model is reimplemented):

* C2 (ConvNeXt-T, seed 20261015) and K-RAD heads via ``exp3_arm_e_worker._c2_model`` / ``_krad_model``;
  C1 (DenseNet-121) loaded as ``exp3_worker`` classify does; K-ENS3 = ``exp3_arm_e.logit_mean``;
  C2-lab = ``cached_classifiers.binarize_with_params`` with the frozen ``params_val.json``.
* RAD-DINO via ``encoders_2b.RadDinoEncoder`` / ``build_raddino_transform`` (the Exp 2b cache path).
* G-ENC via ``exp2b_generate_reports.load_trained`` (checkpoint sha256 checked against TEST_FREEZE.json),
  ``generator_prompts.PromptBuilder`` and ``fast_greedy.FastGreedyDecoder`` (frozen decoding).

Studies: the first ``--n-cls`` / ``--n-gen`` studies of the frozen Exp 2 ``val_selection_subset.csv``.
Nothing touches the test split. Output: aggregates only (``results/experiment8/operational.json``);
no study IDs or text are printed or written.

The torch-free helpers at the top (``summarize``, ``throughput``, ``classify_outcome``) are unit-tested on CPU.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

FREEZE = REPO_ROOT / "experiments" / "experiment2b" / "TEST_FREEZE.json"
VAL_SUBSET = REPO_ROOT / "experiments" / "experiment2" / "subsets" / "val_selection_subset.csv"
CHECKSUMS = REPO_ROOT / "experiments" / "experiment2" / "subsets" / "checksums.sha256"
STORED_GEN = REPO_ROOT / "experiments" / "experiment2b" / "runs" / "step2" / "generations" / \
    "G-ENC_seed20261015_valsel_ckpt100.csv"
C2LAB_VAL = REPO_ROOT / "experiments" / "experiment2b" / "runs" / "c2lab_labels_seed20261015" / "val_labels.csv"
IMAGE_ROOT = REPO_ROOT / "data" / "mimic-cxr-jpg" / "2.1.0"
SEED = 20261015
OUTCOMES = ("output", "rejected", "crash")


# ------------------------------------------------------------------ torch-free helpers (tested)
def summarize(seconds: Sequence[float]) -> Dict[str, Optional[float]]:
    """Latency summary in milliseconds (linear-interpolated percentiles)."""
    x = np.asarray([float(s) for s in seconds], dtype=float)
    if x.size == 0:
        return {"n": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "p99_ms": None, "min_ms": None, "max_ms": None}
    ms = x * 1000.0
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    return {"n": int(x.size), "mean_ms": float(ms.mean()), "p50_ms": float(p50), "p95_ms": float(p95),
            "p99_ms": float(p99), "min_ms": float(ms.min()), "max_ms": float(ms.max())}


def throughput(n: int, seconds: float) -> Optional[float]:
    """Studies per second (None for an empty or zero-time run)."""
    return float(n) / seconds if n > 0 and seconds > 0 else None


def classify_outcome(produced_output: bool, exception: Optional[BaseException], healthy_after: bool) -> str:
    """'crash' if the process is unhealthy afterwards; 'rejected' for a caught exception; else 'output'."""
    if not healthy_after:
        return "crash"
    if exception is not None:
        return "rejected"
    return "output" if produced_output else "rejected"


def count_outcomes(cases: Sequence[Dict[str, object]]) -> Dict[str, int]:
    out = {k: 0 for k in OUTCOMES}
    for c in cases:
        out[str(c["outcome"])] += 1
    return out


# ------------------------------------------------------------------ hardware / monitoring
def nvidia_query(fields: str) -> List[str]:
    r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=10)
    return [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]


class GpuMonitor(threading.Thread):
    """Polls nvidia-smi (device memory used, temperature, utilisation) every ``interval`` s."""

    def __init__(self, interval: float = 0.5):
        super().__init__(daemon=True)
        self.interval, self.stop_flag = interval, threading.Event()
        self.mem, self.temp, self.util = [], [], []

    def run(self):
        while not self.stop_flag.is_set():
            try:
                m, t, u = nvidia_query("memory.used,temperature.gpu,utilization.gpu")
                self.mem.append(float(m)), self.temp.append(float(t)), self.util.append(float(u))
            except Exception:  # noqa: BLE001
                pass
            self.stop_flag.wait(self.interval)

    def mark(self) -> int:
        return len(self.mem)

    def window(self, start: int) -> Dict[str, Optional[float]]:
        m, t = self.mem[start:], self.temp[start:]
        return {"device_mem_used_peak_mib": max(m) if m else None,
                "temp_min_c": min(t) if t else None, "temp_max_c": max(t) if t else None}

    def summary(self) -> Dict[str, Optional[float]]:
        return {"samples": len(self.mem), "device_mem_used_peak_mib": max(self.mem) if self.mem else None,
                "temp_min_c": min(self.temp) if self.temp else None, "temp_max_c": max(self.temp) if self.temp else None,
                "util_mean_pct": float(np.mean(self.util)) if self.util else None}


def env_record() -> Dict[str, object]:
    import torch

    from xraybench import run_records as rr

    info = rr.hardware_info()
    try:
        name, driver, mem = nvidia_query("name,driver_version,memory.total")
        info.update(nvidia_smi_gpu=name, driver=driver, nvidia_smi_memory_total_mib=float(mem))
        hdr = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout
        info["driver_cuda_version"] = hdr.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in hdr else None
    except Exception as e:  # noqa: BLE001
        info["nvidia_smi_error"] = repr(e)
    info["cudnn"] = torch.backends.cudnn.version()
    try:
        info["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:  # noqa: BLE001
        info["cpu"] = platform.processor()
    try:
        info["ram_gib"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:  # noqa: BLE001
        pass
    info["opencv"] = __import__("cv2").__version__
    return info


# ------------------------------------------------------------------ pipeline
def load_script(name: str):
    import importlib.util

    key = f"_exp8_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


class Timer:
    def __init__(self, cuda: bool):
        self.cuda = cuda

    def now(self) -> float:
        if self.cuda:
            import torch

            torch.cuda.synchronize()
        return time.perf_counter()


class Pipeline:
    """The frozen components, co-resident on one device."""

    def __init__(self, device: str):
        self.device = device
        self.load_seconds: Dict[str, float] = {}
        self.T = Timer(device.startswith("cuda"))

    # --- loading
    def load_classifiers(self):
        import torch

        from xraybench import encoders_2b as enc
        from xraybench import exp3_arm_e as E
        from xraybench import models_cnn
        from xraybench import run_records as rr

        W = load_script("exp3_arm_e_worker")
        freeze = json.loads(FREEZE.read_text())
        t = self.T.now()
        self.c2, _, self.c2_info = W._c2_model(E.C2_RUN[SEED], self.device)
        ppath = E.C2_RUN[SEED] / "params_val.json"
        if not rr.sha256_file(ppath) == freeze["labels"]["params"]["sha256"]:
            raise SystemExit("C2 params_val.json differs from TEST_FREEZE.json")
        self.c2_params = json.loads(ppath.read_text())
        self.load_seconds["C2"] = self.T.now() - t
        t = self.T.now()
        c1_dir = REPO_ROOT / "experiments" / "experiment2" / "runs" / f"c1_densenet121_224_seed{SEED}"
        rec = json.loads((c1_dir / "run_record.json").read_text())
        if rr.sha256_file(c1_dir / "best.pt") != rec["checkpoint"]["sha256"]:
            raise SystemExit("C1 checkpoint differs from its run record")
        net = models_cnn.build_model("densenet121", pretrained=False)
        net.load_state_dict(torch.load(c1_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
        self.c1 = net.to(self.device).eval()
        self.load_seconds["C1"] = self.T.now() - t
        t = self.T.now()
        self.raddino = enc.RadDinoEncoder.build(enc.RADDINO_DIR, precision="fp16", device=self.device, verify_sha=True)
        self.rd_transform = enc.build_raddino_transform(enc.RADDINO_DIR)
        self.rd_proc = E.raddino_processor(enc.RADDINO_DIR)
        self.load_seconds["RAD-DINO"] = self.T.now() - t
        t = self.T.now()
        self.krad, _, _ = W._krad_model(E.KRAD_RUN[SEED], freeze["krad_heads"][str(SEED)]["sha256"])
        self.krad.to(self.device)
        self.load_seconds["K-RAD head"] = self.T.now() - t
        self.E = E

    def load_generator(self):
        import types

        from xraybench import generator_prompts as gp
        from xraybench import visual_backbone as vb

        GR = load_script("exp2b_generate_reports")
        s = json.loads(FREEZE.read_text())["systems"]["G-ENC"]
        ns = types.SimpleNamespace(run_dir=REPO_ROOT / s["run_dir"], checkpoint=s["checkpoint"], smoke=False,
                                   llm_path=vb.VICUNA_RADIOLOGY_PATH, no_4bit=False, precision="bf16",
                                   device=self.device, nonquant_dtype="bf16")
        t = self.T.now()
        self.gen, self.variant, seed, info, _ = GR.load_trained(ns)
        self.load_seconds["G-ENC (Vicuna 4-bit + LoRA + projector)"] = self.T.now() - t
        if info["checkpoint_sha256"] != s["sha256"] or seed != SEED or self.variant.name != "G-ENC":
            raise SystemExit("G-ENC checkpoint differs from TEST_FREEZE.json")
        self.gen_batch = int(s["gen_batch"])
        self.max_new = self.variant.max_new_tokens
        self.gp = gp

    # --- per-stage functions (batch of decoded inputs)
    def decode_path(self, path: Path):
        """Both frozen decodes: OpenCV grayscale -> letterbox 224 (C2/C1); PIL -> RAD-DINO processor 518."""
        import torch

        from xraybench.data import decode_grayscale, letterbox_resize

        g = decode_grayscale(path)
        x224 = torch.from_numpy(letterbox_resize(g, 224))[None]
        return x224, self.rd_transform(path)

    def decode_array(self, gray: np.ndarray):
        import torch

        from xraybench.data import letterbox_resize

        return torch.from_numpy(letterbox_resize(gray, 224))[None], self.E.raddino_array_tensor(gray, self.rd_proc)

    def decode_bytes(self, data: bytes):
        """In-memory variant of :meth:`decode_path` (same decoders) for malformed-file tests."""
        import cv2
        import torch
        from PIL import Image

        from xraybench.data import letterbox_resize

        g = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise FileNotFoundError("could not decode image bytes")
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("RGB")
            rd = self.rd_proc(images=im, return_tensors="pt")["pixel_values"][0]
        return torch.from_numpy(letterbox_resize(g, 224))[None], rd

    def c2_probs(self, x224):
        import torch

        from xraybench.data import normalize_batch

        x = normalize_batch((x224[None] if x224.ndim == 3 else x224).to(self.device))
        if self.c2_info["channels_last"]:
            x = x.contiguous(memory_format=torch.channels_last)
        amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.c2_info["precision"])
        with torch.no_grad(), torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            return torch.sigmoid(self.c2(x).float()).cpu().numpy().astype(np.float64)

    def c1_probs(self, x224):
        import torch

        from xraybench.data import normalize_batch

        x = normalize_batch((x224[None] if x224.ndim == 3 else x224).to(self.device))      # same maths as to_normalized_tensor (exp3_worker C1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return torch.sigmoid(self.c1(x).float()).cpu().numpy().astype(np.float64)

    def tokens(self, x518):
        """RAD-DINO 145 x 768 tokens, rounded through fp16 exactly as the Exp 2b cache stores them."""
        return self.raddino.encode(x518)["raddino"].half().float()

    def krad_probs(self, tok):
        import torch

        with torch.no_grad():
            return torch.sigmoid(self.krad({"raddino": tok.to(self.device)}).float()).cpu().numpy().astype(np.float64)

    def c2lab(self, p_c2):
        from xraybench.cached_classifiers import binarize_with_params

        return binarize_with_params(p_c2, self.c2_params, SEED)

    def label_lists(self, B) -> List[List[str]]:
        from xraybench.cached_classifiers import PRED_COLUMNS

        import pandas as pd

        df = pd.DataFrame(B.astype(int), columns=list(PRED_COLUMNS))
        df.insert(0, "study_id", [str(i) for i in range(len(df))])
        lab = self.gp.InjectedLabels.from_frame(df, "val", seed=SEED, source="exp8 live C2-lab")
        return [lab.labels_for(str(i)) for i in range(len(df))]

    def prompts(self, label_lists: Sequence[Optional[List[str]]]):
        """G-ENC infer prompts through the frozen PromptBuilder; a ``None`` entry is a study without a label list."""
        table = {str(i): list(l) for i, l in enumerate(label_lists) if l is not None}
        lab = self.gp.InjectedLabels(kind="val", table=table, sha256="", seed=SEED, source="exp8 live C2-lab")
        builder = self.gp.PromptBuilder(self.variant, "infer", labels=lab)
        return [builder.build(str(i)) for i in range(len(label_lists))]

    def generate(self, prompts, toks, batch_size: int):
        """Frozen G-ENC decoding over all rows; returns list of {text, n_new_tokens, stop_reason}."""
        import torch

        from xraybench import fast_greedy as fg
        from xraybench import generator as gm

        n = len(prompts)
        lengths = gm.prompt_lengths(self.gen.tokenizer, list(prompts), n_image_tokens=self.variant.n_image_tokens)
        batches = gm.length_buckets(lengths, batch_size, bucketing=True)
        order = [i for b in batches for i in b]

        def fetch(rows):
            return [prompts[i] for i in rows], {"raddino": torch.stack([toks[i] for i in rows]).cpu()}

        def on_admit():
            torch.cuda.empty_cache()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            res, _ = fg.FastGreedyDecoder(self.gen).generate(order, fetch, batch_size=batch_size,
                                                             max_new_tokens=self.max_new, refill=True, on_admit=on_admit)
        return [res[i] for i in range(n)]

    def healthy(self, path: Path) -> bool:
        """A normal val study still runs through the classifier stack (process not poisoned)."""
        try:
            x224, x518 = self.decode_path(path)
            p = self.c2_probs(x224)
            self.krad_probs(self.tokens(x518[None]))
            import torch

            torch.cuda.synchronize()
            return bool(np.isfinite(p).all())
        except Exception:  # noqa: BLE001
            return False


# ------------------------------------------------------------------ benchmark phases
def val_studies(n: int):
    import pandas as pd

    from xraybench.data import DEFAULT_MANIFEST, load_study_list, verify_manifest

    ids, sha = load_study_list(VAL_SUBSET, checksums_path=CHECKSUMS)
    verify_manifest(DEFAULT_MANIFEST)
    man = pd.read_csv(DEFAULT_MANIFEST, usecols=["study_id", "split", "relative_image_path"], dtype={"study_id": str})
    man = man.set_index("study_id")
    ids = ids[:n]
    if not (man.loc[ids, "split"] == "val").all():
        raise SystemExit("a selected study is not in the val split")
    return ids, [IMAGE_ROOT / p for p in man.loc[ids, "relative_image_path"]], sha


def peak_reset():
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def peak():
    from xraybench import run_records as rr

    return rr.peak_vram()


def phase_classifiers_b1(P: Pipeline, paths, warmup: int) -> Dict[str, object]:
    stages = {k: [] for k in ("decode_preprocess", "C2", "C1", "RAD-DINO", "K-RAD", "ensemble_binarize",
                              "C2_alone_e2e", "K-ENS3_e2e")}
    peak_reset()
    probs = {"C2": [], "C1": [], "K-RAD": []}
    labs = []
    for i, p in enumerate(paths):
        t0 = P.T.now()
        x224, x518 = P.decode_path(p)
        t1 = P.T.now()
        pc2 = P.c2_probs(x224)
        t2 = P.T.now()
        pc1 = P.c1_probs(x224)
        t3 = P.T.now()
        tok = P.tokens(x518[None])
        t4 = P.T.now()
        pk = P.krad_probs(tok)
        t5 = P.T.now()
        P.E.logit_mean([pc2, pc1, pk])
        b = P.c2lab(pc2)
        t6 = P.T.now()
        if i >= warmup:
            for k, v in zip(("decode_preprocess", "C2", "C1", "RAD-DINO", "K-RAD", "ensemble_binarize"),
                            (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5)):
                stages[k].append(v)
            stages["K-ENS3_e2e"].append(t6 - t0)
        probs["C2"].append(pc2), probs["C1"].append(pc1), probs["K-RAD"].append(pk), labs.append(b)
    # C2 alone end to end: decode (OpenCV letterbox only) + C2 + binarise
    from xraybench.data import decode_grayscale, letterbox_resize
    import torch

    for i, p in enumerate(paths):
        t0 = P.T.now()
        x224 = torch.from_numpy(letterbox_resize(decode_grayscale(p), 224))[None]
        P.c2lab(P.c2_probs(x224))
        t1 = P.T.now()
        if i >= warmup:
            stages["C2_alone_e2e"].append(t1 - t0)
    out = {k: summarize(v) for k, v in stages.items()}
    return {"latency": out, "peak_vram_torch": peak(), "n": len(paths), "warmup_excluded": warmup,
            "throughput_b1": {"C2_alone": throughput(len(stages["C2_alone_e2e"]), sum(stages["C2_alone_e2e"])),
                              "K-ENS3": throughput(len(stages["K-ENS3_e2e"]), sum(stages["K-ENS3_e2e"]))},
            "_labels": np.concatenate(labs)}


class _Imgs:
    def __init__(self, paths, rd, with_rd: bool):
        self.paths, self.rd, self.with_rd = list(paths), rd, with_rd

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch

        from xraybench.data import decode_grayscale, letterbox_resize

        x224 = torch.from_numpy(letterbox_resize(decode_grayscale(self.paths[i]), 224))[None]
        return (i, x224, self.rd(self.paths[i])) if self.with_rd else (i, x224)


def run_batched_classifiers(P: Pipeline, paths, batch: int, workers: int, full: bool, keep_tokens: bool = False):
    """Batched classifier stack with a DataLoader (frozen classify batch 64, 4 workers)."""
    from torch.utils.data import DataLoader

    loader = DataLoader(_Imgs(paths, P.rd_transform, full), batch_size=batch, shuffle=False, num_workers=workers)
    labs, toks, ens = [], [], []
    t0 = P.T.now()
    for b in loader:
        x224 = b[1]
        pc2 = P.c2_probs(x224)
        labs.append(P.c2lab(pc2))
        if full:
            pc1 = P.c1_probs(x224)
            tok = P.tokens(b[2])
            pk = P.krad_probs(tok)
            ens.append(P.E.logit_mean([pc2, pc1, pk]))
            if keep_tokens:
                toks.extend(list(tok.cpu()))
    secs = P.T.now() - t0
    return secs, np.concatenate(labs), toks


def phase_failures(P: Pipeline, ok_path: Path, scratch: Path) -> List[Dict[str, object]]:
    """Malformed-input cases through the end-to-end pipeline; outcome counts only."""
    scratch.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    corrupt = scratch / "corrupt.jpg"
    corrupt.write_bytes(rng.integers(0, 256, 50_000, dtype=np.uint8).tobytes())
    empty = scratch / "empty.jpg"
    empty.write_bytes(b"")
    real_bytes = ok_path.read_bytes()

    def e2e_from(inputs_fn: Callable, labels_override=None):
        x224, x518 = inputs_fn()
        pc2 = P.c2_probs(x224[None])
        pc1 = P.c1_probs(x224[None])
        tok = P.tokens(x518[None])
        pk = P.krad_probs(tok)
        P.E.logit_mean([pc2, pc1, pk])
        labs = P.label_lists(P.c2lab(pc2)) if labels_override == "live" else labels_override
        prompts = P.prompts(labs)
        r = P.generate(prompts, [tok[0].cpu()], 1)[0]
        return {"n_new_tokens": int(r["n_new_tokens"]), "stop_reason": r["stop_reason"],
                "n_positive_labels_injected": len(labs[0]) if labs and labs[0] is not None else None}

    blank = np.zeros((3056, 2544), np.uint8)
    cases = [
        ("blank image (all-zero 2544x3056)", lambda: e2e_from(lambda: P.decode_array(blank), "live")),
        ("uniform grey image (128)", lambda: e2e_from(lambda: P.decode_array(np.full((3056, 2544), 128, np.uint8)), "live")),
        ("missing label list (None for the study)", lambda: e2e_from(lambda: P.decode_path(ok_path), [None])),
        ("empty label list (no positives)", lambda: e2e_from(lambda: P.decode_path(ok_path), [[]])),
        ("corrupt file (random bytes)", lambda: e2e_from(lambda: P.decode_path(corrupt), "live")),
        ("zero-byte file", lambda: e2e_from(lambda: P.decode_path(empty), "live")),
        ("missing file path", lambda: e2e_from(lambda: P.decode_path(scratch / "does_not_exist.jpg"), "live")),
        ("truncated JPEG (first 50% of bytes)", lambda: e2e_from(lambda: P.decode_bytes(real_bytes[: len(real_bytes) // 2]), "live")),
        ("truncated JPEG (first 5% of bytes)", lambda: e2e_from(lambda: P.decode_bytes(real_bytes[: len(real_bytes) // 20]), "live")),
    ]
    out = []
    for name, fn in cases:
        exc, res = None, None
        try:
            res = fn()
        except BaseException as e:  # noqa: BLE001
            if isinstance(e, KeyboardInterrupt):
                raise
            exc = e
        healthy = P.healthy(ok_path)
        rec = {"case": name, "outcome": classify_outcome(res is not None, exc, healthy),
               "exception": type(exc).__name__ if exc else None, "healthy_after": healthy}
        if res:
            rec.update(res)
        out.append(rec)
        print(f"[failure] {name}: {rec['outcome']} {rec['exception'] or ''}", flush=True)
    for f in (corrupt, empty):
        f.unlink(missing_ok=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-cls", type=int, default=1000)
    ap.add_argument("--n-gen", type=int, default=200)
    ap.add_argument("--n-gen-b1", type=int, default=200)
    ap.add_argument("--cls-batch", type=int, default=64, help="C2-alone batch (frozen classify batch)")
    ap.add_argument("--kens-batch", type=int, default=32,
                    help="K-ENS3 batch (RAD-DINO in the stack); 64 ran out of memory under the 12,288 MiB cap")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--vram-cap-mib", type=int, default=12288)
    ap.add_argument("--gen-batch", type=int, default=None, help="default: frozen (24); step down only on OOM")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "experiment8" / "operational.json")
    ap.add_argument("--scratch", type=Path, default=REPO_ROOT / "experiments" / "experiment8" / "scratch")
    args = ap.parse_args(argv)
    import pandas as pd
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    T_start = time.time()
    mon = GpuMonitor()
    mon.start()
    rec: Dict[str, object] = {"experiment": "experiment8", "what": "offline operational benchmark (technical only)",
                              "split": "val", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              "env": env_record()}
    baseline = mon.mem[-1] if mon.mem else None
    time.sleep(1.0)
    rec["device_mem_baseline_mib"] = mon.mem[-1] if mon.mem else baseline
    dev = torch.device("cuda", torch.cuda.current_device())
    total = torch.cuda.get_device_properties(dev).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_cap_mib / total), dev)
    rec["vram_cap_mib"] = args.vram_cap_mib
    rec["notes"] = ["K-ENS3 batched runs use batch 32: batch 64 (RAD-DINO eager attention, fp16) ran out of memory "
                    "under the 12,288 MiB cap in the first attempt (2026-11-18); C2 alone keeps batch 64",
                    "image files are read from local disk; the batch-1 classifier pass reads each file first, so "
                    "the batched passes see a warm page cache"]
    ids, paths, sub_sha = val_studies(max(args.n_cls, args.n_gen, args.n_gen_b1))
    rec["population"] = {"list": "experiments/experiment2/subsets/val_selection_subset.csv", "sha256": sub_sha,
                         "n_cls": args.n_cls, "n_gen": args.n_gen, "n_gen_b1": args.n_gen_b1, "order": "file order prefix"}
    P = Pipeline("cuda")

    # ---------------- classifiers
    m0 = mon.mark()
    peak_reset()
    P.load_classifiers()
    rec["classifier_stack_load_peak_vram_torch"] = peak()
    print(f"[load] classifiers {json.dumps({k: round(v, 1) for k, v in P.load_seconds.items()})}", flush=True)
    cls = phase_classifiers_b1(P, paths[: args.n_cls], args.warmup)
    live_labels = cls.pop("_labels")
    print(f"[cls b1] K-ENS3 p50 {cls['latency']['K-ENS3_e2e']['p50_ms']:.1f} ms", flush=True)
    stored = pd.read_csv(C2LAB_VAL, dtype={"study_id": str}).set_index("study_id")
    from xraybench.cached_classifiers import PRED_COLUMNS

    ref = stored.loc[ids[: args.n_cls], list(PRED_COLUMNS)].to_numpy(int)
    cls["c2lab_vs_stored_val_labels"] = {"n": int(len(ref)),
                                         "identical_label_vectors": float((ref == live_labels).all(1).mean()),
                                         "label_agreement": float((ref == live_labels).mean())}
    thr = {}
    for full, name, b in ((False, "C2_alone", args.cls_batch), (True, "K-ENS3", args.kens_batch)):
        peak_reset()
        secs, _, _ = run_batched_classifiers(P, paths[: args.n_cls], b, args.workers, full)
        thr[name] = {"batch": b, "workers": args.workers, "seconds": secs,
                     "studies_per_s": throughput(args.n_cls, secs), "peak_vram_torch": peak()}
        print(f"[cls b{b}] {name}: {thr[name]['studies_per_s']:.1f} studies/s", flush=True)
    cls["throughput_batched"] = thr
    cls["nvidia_smi"] = mon.window(m0)
    rec["classifiers"] = cls

    # ---------------- G-ENC
    m1 = mon.mark()
    peak_reset()
    P.load_generator()
    rec["load_seconds"] = dict(P.load_seconds)
    rec["all_models_resident_after_load_vram_torch"] = peak()
    bs = args.gen_batch or P.gen_batch
    rec["gen_decoding"] = {"greedy": True, "max_new_tokens": P.max_new, "batch_frozen": P.gen_batch, "batch_used": bs,
                           "loop": "P8 continuous", "length_bucketing": True, "precision": "bf16 autocast, 4-bit NF4 LLM",
                           "nonquant_dtype": "bf16"}
    print(f"[load] G-ENC {P.load_seconds['G-ENC (Vicuna 4-bit + LoRA + projector)']:.1f} s", flush=True)
    stored_gen = pd.read_csv(STORED_GEN, dtype={"study_id": str}, usecols=["study_id", "generated_report"]) \
        .set_index("study_id")["generated_report"].fillna("")
    gpaths, gids = paths[: args.n_gen], ids[: args.n_gen]
    # batched end-to-end: classifier stack (batch 64, loader) then G-ENC at the frozen batch
    peak_reset()
    while True:
        try:
            t0 = P.T.now()
            cls_secs, labs, toks = run_batched_classifiers(P, gpaths, args.kens_batch, args.workers, True, keep_tokens=True)
            t1 = P.T.now()
            prompts = P.prompts(P.label_lists(labs))
            out_b = P.generate(prompts, toks, bs)
            t2 = P.T.now()
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            rec["gen_decoding"].setdefault("oom_stepdowns", []).append(bs)
            rec["gen_decoding"]["batch_used"] = bs
            print(f"[oom] stepping generation batch down to {bs}", flush=True)
    n_new = np.array([r["n_new_tokens"] for r in out_b], float)
    rec["generation_batched"] = {
        "n": len(gpaths), "batch": bs, "classifier_stage_seconds": t1 - t0, "generation_seconds": t2 - t1,
        "pipeline_seconds": t2 - t0, "generation_studies_per_s": throughput(len(gpaths), t2 - t1),
        "pipeline_studies_per_s": throughput(len(gpaths), t2 - t0),
        "new_tokens_per_s": float(n_new.sum() / (t2 - t1)), "mean_new_tokens": float(n_new.mean()),
        "stop_reason_counts": pd.Series([r["stop_reason"] for r in out_b]).value_counts().to_dict(),
        "empty_output_rate": float(np.mean([r["text"].strip() == "" for r in out_b])),
        "exact_text_match_vs_stored_exp2b_val": float(np.mean([r["text"] == stored_gen.get(s, None)
                                                               for r, s in zip(out_b, gids)])),
        "peak_vram_torch": peak()}
    print(f"[gen b{bs}] {rec['generation_batched']['generation_studies_per_s']:.2f} studies/s", flush=True)
    # batch 1 end to end, per stage
    st = {k: [] for k in ("decode_preprocess", "classifiers_K-ENS3_C2lab", "prompt", "generation", "end_to_end")}
    toks_per_s, ntok, match_b1, match_b1_b24 = [], [], [], []
    peak_reset()
    for i, p in enumerate(paths[: args.n_gen_b1]):
        t0 = P.T.now()
        x224, x518 = P.decode_path(p)
        t1 = P.T.now()
        pc2 = P.c2_probs(x224[None])
        pc1 = P.c1_probs(x224[None])
        tok = P.tokens(x518[None])
        pk = P.krad_probs(tok)
        P.E.logit_mean([pc2, pc1, pk])
        labs1 = P.label_lists(P.c2lab(pc2))
        t2 = P.T.now()
        pr = P.prompts(labs1)
        t3 = P.T.now()
        r = P.generate(pr, [tok[0].cpu()], 1)[0]
        t4 = P.T.now()
        if i >= args.warmup:
            for k, v in zip(st, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
                st[k].append(v)
            toks_per_s.append(r["n_new_tokens"] / (t4 - t3))
            ntok.append(r["n_new_tokens"])
        match_b1.append(r["text"] == stored_gen.get(ids[i], None))
        if i < len(out_b):
            match_b1_b24.append(r["text"] == out_b[i]["text"])
        if (i + 1) % 50 == 0:
            print(f"[gen b1] {i + 1}/{args.n_gen_b1}", flush=True)
    rec["end_to_end_b1"] = {"n": args.n_gen_b1, "warmup_excluded": args.warmup,
                            "latency": {k: summarize(v) for k, v in st.items()},
                            "studies_per_s": throughput(len(st["end_to_end"]), sum(st["end_to_end"])),
                            "new_tokens_per_s_mean": float(np.mean(toks_per_s)), "mean_new_tokens": float(np.mean(ntok)),
                            "exact_text_match_vs_stored_exp2b_val": float(np.mean(match_b1)),
                            "exact_text_match_vs_batched_run": float(np.mean(match_b1_b24)) if match_b1_b24 else None,
                            "peak_vram_torch": peak()}
    print(f"[e2e b1] p50 {rec['end_to_end_b1']['latency']['end_to_end']['p50_ms']:.0f} ms", flush=True)
    # failures
    peak_reset()
    fails = phase_failures(P, paths[0], args.scratch)
    rec["failures"] = {"cases": fails, "counts": count_outcomes(fails), "peak_vram_torch": peak()}
    rec["generation_nvidia_smi"] = mon.window(m1)
    mon.stop_flag.set()
    mon.join(timeout=5)
    rec["gpu_monitor"] = mon.summary()
    rec["wall_seconds_total"] = time.time() - T_start
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=1, default=str))
    try:
        args.scratch.rmdir()
    except OSError:
        pass
    print(f"[done] {args.out} ({rec['wall_seconds_total'] / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
