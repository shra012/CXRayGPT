"""CXRayGPT demo engine: the frozen G-ENC pipeline on one chest X-ray, end to end.

image (stored-JPEG convention of Exp 7) ->
  C2 (ConvNeXt-T), C1 (DenseNet-121), RAD-DINO -> K-RAD head      : per-finding sigmoid probabilities
  K-ENS3 = sigmoid(mean logit(C2, C1, K-RAD))                      : shown probabilities
  C2 calibrated probabilities >= frozen val F1-max thresholds      : injected labels (as in Exp 2b / 7)
  RAD-DINO tokens + label-injected prompt -> G-ENC (Vicuna-7B QLoRA): greedy report (frozen decoding)
  Exp 6 risk: U1 = K-ENS3 entropy, U5 = disagreement of 5 sampled reports (T 0.7, top-p 0.95) with the
  greedy report (CheXbert labels); frozen logistic model + Platt map; frozen bands tau_A / tau_X.

All weights, thresholds and risk parameters are the frozen ones (checkpoint sha256 verified by the
loaders). The demo is for illustration on public images (IU X-ray); it is not an evaluation and it
writes no test-access records. Seed 20261015 models only.
"""
from __future__ import annotations

import importlib.util
import io
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from xraybench import exp3_arm_e as E  # noqa: E402
from xraybench import exp6_signals as S  # noqa: E402
from xraybench import generator_prompts as gp  # noqa: E402
from xraybench.cached_classifiers import binarize_with_params  # noqa: E402
from xraybench.data import letterbox_resize, normalize_batch, to_normalized_tensor  # noqa: E402
from xraybench.report_metrics import LABELS, chexbert_to_label_order  # noqa: E402

SEED = 20261015
K_SAMPLES = 5
EXP6_FREEZE = REPO / "experiments" / "experiment6" / "ANALYSIS_FREEZE.json"
BANDS = ("Auto-draft", "Mandatory review", "Abstain")


def _load_script(name: str, key: Optional[str] = None):
    key = key or f"_demo_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def to_stored_gray(data: bytes) -> np.ndarray:
    """Any uploaded image -> the stored-JPEG uint8 grayscale used for every external image in Exp 7."""
    from PIL import Image

    from xraybench.exp7_external import to_stored_jpeg

    stored = to_stored_jpeg(data)[0]
    with Image.open(io.BytesIO(stored)) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


@dataclass
class Result:
    probs: Dict[str, float]
    injected: List[str]
    report: str
    risk: Optional[float] = None
    band: Optional[str] = None
    signals: Dict[str, float] = field(default_factory=dict)
    seconds: Dict[str, float] = field(default_factory=dict)


class Engine:
    def __init__(self, device: str = "cuda", with_risk: bool = True):
        self.device = device
        t0 = time.time()
        W = _load_script("exp3_arm_e_worker", "_exp3E_exp3_arm_e_worker")
        # classifiers (frozen run records, sha256-checked by the loaders)
        self.c2, _, self.c2_info = W._c2_model(E.C2_RUN[SEED], device)
        self.c2_params = json.loads((E.C2_RUN[SEED] / "params_val.json").read_text())
        from xraybench import models_cnn

        self.c1 = models_cnn.build_model("densenet121", pretrained=False)
        c1_dir = REPO / "experiments" / "experiment2" / "runs" / f"c1_densenet121_224_seed{SEED}"
        self.c1.load_state_dict(torch.load(c1_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
        self.c1.to(device).eval()
        self.krad, _, _ = W._krad_model(E.KRAD_RUN[SEED])
        self.krad.to(device).eval()
        # RAD-DINO
        from xraybench import encoders_2b as enc

        self.raddino = enc.RadDinoEncoder.build(enc.RADDINO_DIR, precision="fp16", device=device)
        self.proc = E.raddino_processor()
        # G-ENC (frozen Exp 2b test checkpoint)
        GR = _load_script("exp2b_generate_reports")
        fz = E.frozen_systems()[E.GENC]
        args = GR.parse_args(["--run-dir", str(REPO / fz["run_dir"]), "--checkpoint", fz["checkpoint"],
                              "--device", device])
        self.genc, self.variant, _, self.genc_info, _ = GR.load_trained(args)
        self.template = gp.load_template("label_injected")[0]
        # Exp 6 frozen risk model
        fo = json.loads(EXP6_FREEZE.read_text())["frozen_objects"]
        self.risk_model = S.RiskModel.from_dict(fo["R"])
        self.platt = fo["platt_R"]
        self.tau = fo["thresholds"]
        self.with_risk = with_risk
        self.chexbert = None
        if with_risk:
            from scripts.chexbert_label import DEFAULT_WEIGHTS, CheXbertLabeler

            self.chexbert = CheXbertLabeler(DEFAULT_WEIGHTS, device=device)
        self.load_seconds = time.time() - t0

    # ------------------------------------------------------------------ classifiers
    @torch.no_grad()
    def _classify(self, gray: np.ndarray, tokens: torch.Tensor):
        x = normalize_batch(torch.from_numpy(letterbox_resize(gray, self.c2_info["image_size"]))[None][None].to(self.device))
        if self.c2_info["channels_last"]:
            x = x.contiguous(memory_format=torch.channels_last)
        amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.c2_info["precision"])
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            p_c2 = torch.sigmoid(self.c2(x).float()).cpu().numpy()
        x1 = to_normalized_tensor(letterbox_resize(gray, 224))[None].to(self.device)
        with torch.autocast("cuda", dtype=torch.float16):
            p_c1 = torch.sigmoid(self.c1(x1).float()).cpu().numpy()
        p_kr = torch.sigmoid(self.krad({"raddino": tokens.float()}).float()).cpu().numpy()
        p_k = E.logit_mean([p_c2, p_c1, p_kr])
        return p_c2.astype(np.float64), np.asarray(p_k, dtype=np.float64)

    def _decode(self, prompts, visual, sampling=None, keys=None) -> List[str]:
        from xraybench import fast_greedy as fg

        names = list(keys) if keys is not None else list(range(len(prompts)))
        pos = {k: i for i, k in enumerate(names)}

        def fetch(rows):
            idx = [pos[r] for r in rows]
            return [prompts[i] for i in idx], {"raddino": visual["raddino"][idx]}

        with torch.autocast("cuda", dtype=torch.bfloat16):
            res, _ = fg.FastGreedyDecoder(self.genc, sampling=sampling).generate(
                names, fetch, batch_size=len(names), max_new_tokens=self.variant.max_new_tokens)
        return [res[k]["text"] for k in names]

    # ------------------------------------------------------------------ main
    def run(self, gray: np.ndarray, labels_override: Optional[Sequence[str]] = None, risk: bool = True,
            sample_key: str = "demo") -> Result:
        t = {}
        t0 = time.time()
        pix = E.raddino_array_tensor(gray, self.proc)[None]
        tokens = self.raddino.encode(pix)["raddino"].float()
        t["encode"] = time.time() - t0
        t0 = time.time()
        p_c2, p_k = self._classify(gray, tokens)
        injected = [n for n, v in zip(LABELS, binarize_with_params(p_c2, self.c2_params, SEED)[0]) if v == 1]
        t["classify"] = time.time() - t0
        labels = list(labels_override) if labels_override is not None else injected
        prompt = gp.render(self.template, "label_injected", labels=labels)
        visual = {"raddino": tokens.cpu()}
        t0 = time.time()
        report = self._decode([prompt], visual)[0]
        t["generate"] = time.time() - t0
        res = Result(probs={n: float(p) for n, p in zip(LABELS, p_k[0])}, injected=injected, report=report, seconds=t)
        if risk and self.with_risk and labels_override is None:
            from xraybench import fast_greedy as fg

            t0 = time.time()
            keys = [f"U5|{sample_key}|s{k}" for k in range(K_SAMPLES)]
            vis = {"raddino": visual["raddino"].repeat(K_SAMPLES, 1, 1)}
            samples = self._decode([prompt] * K_SAMPLES, vis, sampling=fg.SamplingConfig(0.7, 0.95, SEED), keys=keys)
            codes = chexbert_to_label_order(self.chexbert.label([report] + samples))
            b = S.binarize_codes(codes)
            u5 = S.u5_self_consistency(b[1:][:, None, :], b[:1])["U5_disagree"]
            u1 = S.u1_entropy(p_k)
            z = self.risk_model.decision({"U1_kens3": u1, "U5_disagree": u5})
            r = float(1.0 / (1.0 + np.exp(-(self.platt["a"] + self.platt["b"] * z[0]))))
            band = int(S.apply_bands(np.array([r]), self.tau)[0])
            res.risk, res.band = r, BANDS[band]
            res.signals = {"U1_kens3_entropy": float(u1[0]), "U5_disagreement": float(u5[0])}
            t["risk"] = time.time() - t0
        return res
