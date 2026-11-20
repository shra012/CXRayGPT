#!/usr/bin/env python3
"""Experiment 4 worker jobs (called by scripts/run_experiment4.py; GPU jobs only via scripts/gpu_lock.sh).

Design: ``experiments/experiment4/DESIGN.md`` (sections 3, 4.3, 10, 12). Parts: ``valsyn`` (val images
with synthetic boxes and a fixed non-MIMIC phrase per category, pipeline / rate check, no access log),
``dev`` / ``confirm`` (held-out pool; every invocation appends its rows to
``experiments/exp4_holdout_access_log.csv``; confirm needs ``--confirm-run`` and the analysis freeze),
``test`` (guard ``guard_split_access('test', test_run=True)``; not used before the freeze).

Subcommands (env):
``realise``  [xrb-llm, CPU]  OR / OI (A-E3-1 chain) regions of every phrase and category unit (access 1).
``cnn``      [xrb-llm, GPU]  C2_s and C1_s (K-ENS2 members) in one process, two logged accesses:
                             Grad-CAM (pre-ReLU 7 x 7 maps), probabilities on original / OR / OI / OP / blur;
                             C2 s20261015 also writes the C2-lab labels (G-FUSE prompts, end-to-end keys).
``qcls``     [xrb-llm, GPU]  C4-lab_s or G1-cls_s on live EVA ViT tokens: gradient x activation maps through
                             the Q-Former, probabilities per condition; C4-lab writes G1's injected labels.
``gen``      [xrb-llm, GPU]  G1_s or G-FUSE: C0 greedy reports, CheXbert (report + per sentence), T-phrase and
                             T-own relevance maps (gradient x activation, batch 1), teacher-forced log-likelihoods
                             under OR / OI / OP / blur / end-to-end, finding-loss generations, checks.
``radgraph`` [xrb-radgraph]  RadGraph F1 of C0 reports vs ``target_original`` (scoring access, logged).
``green``    [xrb-llm, GPU]  GREEN of C0 reports (G-FUSE, G1 s20261015) vs ``target_original`` (same access).

Outputs go below ``experiments/experiment4/runs/<part>/`` (git-ignored): maps (``.npz``), per-unit CSVs,
generations. stdout carries counts, timings and VRAM only; no report text, phrase or row-level value.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from xraybench import LABELS, PROB_COLUMNS  # noqa: E402
from xraybench import exp4_design as d4  # noqa: E402
from xraybench import exp4_saliency as sal  # noqa: E402
from xraybench import perturbations as pt  # noqa: E402

E2R = REPO / "experiments" / "experiment2" / "runs"
E2B = REPO / "experiments" / "experiment2b"
SEED = d4.SEED
BLUR_SEED = SEED                        # design 4.3: blur sensitivity for G-FUSE, K-ENS2, G1 seed 20261015
RANDOMIZATION_N = 20
REPEAT_N = 20
VRAM_CAP_MIB = 12288
CAT_IDX = {c: LABELS.index(c) for c in d4.CATEGORIES}
# fixed pipeline-check phrases for the valsyn part (not MIMIC text)
VALSYN_PHRASE = {c: f"there is {c.lower()}" for c in d4.CATEGORIES}


# ====================================================================== common
def part_dir(part: str) -> Path:
    return d4.RUNS / part


def manifest_dir(part: str) -> Path:
    return d4.RUNS / "valsyn" / "manifest" if part == "valsyn" else d4.MANIFEST_DIR


def load_units(part: str) -> Dict[str, pd.DataFrame]:
    m = d4.load_part(part, manifest_dir(part))
    for k in ("phrase_units", "category_units"):
        m[k]["boxes"] = [json.loads(b) for b in m[k]["boxes_json"]]
    m["images"]["all_boxes"] = [json.loads(b) for b in m["images"]["all_boxes_json"]]
    return m


def subjects_sha(m) -> str:
    return d4.ids_sha256(m["images"]["subject_id"].unique())


def access(args, m, *, analysis: str, model_id: str, seeds: Sequence[int] = (), inputs_sha256: str = "") -> Optional[str]:
    """One access row for (stage, model, seed). valsyn: none (val, no MS-CXR)."""
    if args.part == "valsyn":
        return None
    if args.part == "test":
        from xraybench.evaluate import guard_split_access

        return guard_split_access("test", args.test_run, args.reason, experiment="experiment4", analysis=analysis,
                                  model_id=model_id, seeds=seeds, inputs_sha256=inputs_sha256)
    return d4.log_pool_access(args.part, analysis=analysis, model_id=model_id, seeds=seeds, reason=args.reason or "",
                              subjects_sha256=subjects_sha(m), inputs_sha256=inputs_sha256,
                              confirm_run=getattr(args, "confirm_run", False))


def precheck_access(args) -> None:
    if args.part in d4.STAGES and not args.reason:
        raise SystemExit("pool access needs --reason")
    if args.part == "confirm" and not (args.confirm_run and (d4.E4 / "ANALYSIS_FREEZE.json").exists()):
        raise SystemExit("pool-confirm needs --confirm-run and the analysis freeze")
    if args.part == "test" and not (args.test_run and args.reason):
        raise SystemExit("test part needs --test-run --reason")


def image_path(row) -> Path:
    return d4.IMAGE_ROOT / row["path"]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


def set_vram_cap(device: str, cap: int = VRAM_CAP_MIB) -> None:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), 0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def peak_mib() -> Optional[float]:
    import torch

    return float(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None


class Regions:
    """Realised OR / OI regions per unit (``realise`` output)."""

    def __init__(self, path: Path):
        df = pd.read_csv(path, dtype={"unit_id": str, "dicom_id": str}, keep_default_na=False)
        self.rows = {(r["unit_kind"], r["unit_id"]): r for _, r in df.iterrows()}
        self.sha256 = d4.sha256_file(path)

    def get(self, kind: str, uid: str) -> dict:
        r = self.rows[(kind, uid)]
        return {"or": [tuple(x) for x in json.loads(r["or_rects"])],
                "oi": [tuple(x) for x in json.loads(r["oi_rects"])] if int(r["oi_ok"]) else None,
                "fill_value": float(r["fill_value"]), "level": r["oi_level"]}


def masked(gray: np.ndarray, reg: dict, cond: str, op_mask: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Image under a masking condition (stored pixels): OR / OI / OP with mean fill, ORb / OIb blur."""
    fill = "blur" if cond.endswith("b") else "mean"
    base = cond[:-1] if cond.endswith("b") else cond
    if base == "OP":
        return sal.occlude_mask(gray, op_mask, fill, reg["fill_value"] if fill == "mean" else None)
    rects = reg["or"] if base == "OR" else reg["oi"]
    if rects is None:
        return None
    return pt.occlude(gray, rects, fill, reg["fill_value"] if fill == "mean" else None)


def or_cells(reg: dict, stored_hw, work_hw) -> int:
    return int(sal.stored_rects_to_work_mask(reg["or"], stored_hw, work_hw).sum())


def op_stored_mask(work_map: np.ndarray, n_cells: int, stored_hw) -> np.ndarray:
    return sal.work_mask_to_stored(sal.grow_region(work_map, n_cells), stored_hw)


# ====================================================================== realise (access 1)
def cmd_realise(args) -> int:
    precheck_access(args)
    m = load_units(args.part)
    t0 = time.time()
    aid = access(args, m, analysis="realise_regions", model_id="regions")
    img = m["images"].set_index("dicom_id")
    rows = []
    for kind, df in (("phrase", m["phrase_units"]), ("category", m["category_units"])):
        for dicom, g in df.groupby("dicom_id", sort=True):
            r = img.loc[dicom]
            gray = pt.load_stored_gray(image_path(r))
            orig = (int(r["orig_w"]), int(r["orig_h"]))
            stored = (int(r["stored_w"]), int(r["stored_h"]))
            if (gray.shape[1], gray.shape[0]) != stored:
                raise SystemExit("decoded image size differs from the ledger stored size")
            excl = pt.dilated_rects(r["all_boxes"], orig, stored, gray.shape)
            fill = float(gray.mean())
            for u in g.itertuples(index=False):
                rel = pt.relevant_rects(u.boxes, orig, stored, gray.shape)
                mt = pt.match_irrelevant_chain(gray, rel, excl, seed=SEED, key=f"exp4|{u.unit_id}|OI")
                rows.append({"unit_kind": kind, "unit_id": u.unit_id, "dicom_id": dicom,
                             "or_rects": json.dumps([list(x) for x in rel]),
                             "oi_ok": int(mt.ok), "oi_rects": json.dumps([list(x) for x in mt.rects]) if mt.ok else "[]",
                             "oi_level": mt.level, "abs_intensity_diff": mt.abs_intensity_diff,
                             "oi_matched": int(mt.matched), "fill_value": fill,
                             "or_area_frac": float(pt.rects_mask(rel, gray.shape).mean())})
    out = part_dir(args.part) / "regions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    agg = {k: {lv: int(((df["unit_kind"] == k) & (df["oi_level"] == lv)).sum()) for lv in pt.FALLBACK_LEVELS}
           for k in ("phrase", "category")}
    write_json(Path(str(out) + ".json"), {"part": args.part, "access_id": aid, "rows": len(df), "oi_levels": agg,
                                          "sha256": d4.sha256_file(out), "runtime_s": round(time.time() - t0, 1)})
    print(json.dumps({"regions": len(df), "oi_levels": agg, "runtime_s": round(time.time() - t0, 1)}))
    return 0


# ====================================================================== classifiers: C2 / C1 (K-ENS2)
def _cnn_load(name: str, seed: int, device: str):
    import torch

    from xraybench import models_cnn

    arch = {"C2": "convnext_tiny", "C1": "densenet121"}[name]
    run = E2R / f"{'c2_convnext_tiny' if name == 'C2' else 'c1_densenet121'}_224_seed{seed}"
    net = models_cnn.build_model(arch, pretrained=False)
    net.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True)["model"])
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, run, {"run": str(run.relative_to(REPO)), "best_sha256": d4.sha256_file(run / "best.pt")}


def _cnn_head(name: str, net, A):
    import torch.nn.functional as F

    if name == "C2":
        return net.classifier(net.avgpool(A))
    return net.classifier(F.adaptive_avg_pool2d(F.relu(A), 1).flatten(1))


def _cnn_tensor(gray: np.ndarray):
    from xraybench.data import letterbox_resize, to_normalized_tensor

    return to_normalized_tensor(letterbox_resize(gray, 224))


def cnn_probs(name, net, grays: Sequence[np.ndarray], device: str) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(grays), 32):
            x = torch.stack([_cnn_tensor(g) for g in grays[i:i + 32]]).to(device)
            out.append(torch.sigmoid(_cnn_head(name, net, net.features(x)).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 14))


def cnn_gradcam(name, net, gray: np.ndarray, cats: Sequence[int], device: str) -> Dict[int, np.ndarray]:
    """Pre-ReLU Grad-CAM (7 x 7) of each category logit at the last spatial map."""
    import torch

    x = _cnn_tensor(gray)[None].to(device)
    with torch.no_grad():
        A0 = net.features(x)
    A = A0.detach().requires_grad_(True)
    logits = _cnn_head(name, net, A)
    out = {}
    for j, c in enumerate(cats):
        g, = torch.autograd.grad(logits[0, c], A, retain_graph=j < len(cats) - 1)
        out[c] = sal.gradcam_raw(A[0], g[0])
    return out


def _randomize_cnn(name: str, net) -> None:
    """Model-randomization check (design 4.4): re-initialize the last block and the classifier."""
    import torch

    torch.manual_seed(SEED)
    mods = [net.features[7], net.classifier] if name == "C2" else [net.features.denseblock4, net.features.norm5,
                                                                    net.classifier]
    for mod in mods:
        for sub in mod.modules():
            if hasattr(sub, "reset_parameters"):
                sub.reset_parameters()


def cmd_cnn(args) -> int:
    import torch

    from xraybench.cached_classifiers import PRED_COLUMNS, binarize_with_params
    from xraybench.data import decode_grayscale

    precheck_access(args)
    set_vram_cap(args.device)
    m = load_units(args.part)
    regions = Regions(part_dir(args.part) / "regions.csv")
    t0 = time.time()
    aids = {n: access(args, m, analysis="inference", model_id=n, seeds=[args.seed], inputs_sha256=regions.sha256)
            for n in ("C2", "C1")}
    nets, info = {}, {}
    for n in ("C2", "C1"):
        nets[n], _, info[n] = _cnn_load(n, args.seed, args.device)
    img = m["images"].set_index("dicom_id")
    blur = args.seed == BLUR_SEED
    prob_rows: List[dict] = []
    maps: Dict[str, np.ndarray] = {}
    rep_ok = True

    def add(model, key, unit_kind, uid, cond, P):
        for k, p in zip(key, P):
            prob_rows.append({"model": model, "seed": args.seed, "key": k, "unit_kind": unit_kind, "unit_id": uid,
                              "cond": cond, **{c: float(v) for c, v in zip(PROB_COLUMNS, p)}})

    for dicom, r in img.iterrows():
        gray = decode_grayscale(image_path(r))
        stored_hw = gray.shape
        work_hw = sal.work_shape((gray.shape[1], gray.shape[0]))
        for n in ("C2", "C1"):
            P = cnn_probs(n, nets[n], [gray], args.device)
            if dicom == img.index[0]:
                rep_ok &= bool(np.array_equal(P, cnn_probs(n, nets[n], [gray], args.device)))
            add(n, [f"orig|{dicom}"], "image", dicom, "orig", P)
        cu = m["category_units"][m["category_units"]["dicom_id"] == dicom]
        cats = [CAT_IDX[c] for c in cu["category"]]
        cams = {n: cnn_gradcam(n, nets[n], gray, cats, args.device) for n in ("C2", "C1")}
        for u in cu.itertuples(index=False):
            c = CAT_IDX[u.category]
            s2, s1 = cams["C2"][c], cams["C1"][c]
            maps[f"{u.unit_id}|C2raw"], maps[f"{u.unit_id}|C1raw"] = s2, s1
            reg = regions.get("category", u.unit_id)
            n_or = or_cells(reg, stored_hw, work_hw)
            wm = {k: sal.grid_to_work(v, "letterbox", (gray.shape[1], gray.shape[0]), work_hw)[0]
                  for k, v in (("C2", sal.relu(s2)), ("C1", sal.relu(s1)), ("K-ENS2", sal.relu(0.5 * (s2 + s1))))}
            ops = {k: op_stored_mask(v, n_or, stored_hw) for k, v in wm.items()}
            conds = {"OR": masked(gray, reg, "OR"), "OI": masked(gray, reg, "OI")}
            if blur:
                conds.update({"ORb": masked(gray, reg, "ORb"), "OIb": masked(gray, reg, "OIb")})
            for k, opm in ops.items():
                conds[f"OP:{k}"] = masked(gray, reg, "OP", opm)
            keys = [k for k, v in conds.items() if v is not None]
            for n in ("C2", "C1"):
                P = cnn_probs(n, nets[n], [conds[k] for k in keys], args.device)
                for k, p in zip(keys, P):
                    add(n, [f"{k}|{u.unit_id}"], "category", u.unit_id, k, p[None])
        # phrase-unit OR / OI images: end-to-end labels for the generators' prompts
        for u in m["phrase_units"][m["phrase_units"]["dicom_id"] == dicom].itertuples(index=False):
            reg = regions.get("phrase", u.unit_id)
            conds = {k: masked(gray, reg, k) for k in ("OR", "OI")}
            keys = [k for k, v in conds.items() if v is not None]
            for n in ("C2", "C1"):
                P = cnn_probs(n, nets[n], [conds[k] for k in keys], args.device)
                for k, p in zip(keys, P):
                    add(n, [f"{k}|{u.unit_id}"], "phrase", u.unit_id, k, p[None])
    # randomization check (design 4.4) on the first RANDOMIZATION_N category units
    rand = {}
    if args.randomization:
        sub = m["category_units"].head(RANDOMIZATION_N)
        for n in ("C2", "C1"):
            _randomize_cnn(n, nets[n])
            rhos = []
            for u in sub.itertuples(index=False):
                gray = decode_grayscale(image_path(img.loc[u.dicom_id]))
                s = cnn_gradcam(n, nets[n], gray, [CAT_IDX[u.category]], args.device)[CAT_IDX[u.category]]
                rhos.append(sal.spearman(sal.relu(s), sal.relu(maps[f"{u.unit_id}|{n}raw"])))
            rand[n] = {"n": len(rhos), "median_rho": float(np.nanmedian(rhos)), "mean_rho": float(np.nanmean(rhos))}
    out_dir = part_dir(args.part) / "cnn"
    out_dir.mkdir(parents=True, exist_ok=True)
    probs = pd.DataFrame(prob_rows)
    pcsv = out_dir / f"probs_seed{args.seed}.csv"
    probs.to_csv(pcsv, index=False, float_format="%.7g")
    np.savez_compressed(out_dir / f"maps_seed{args.seed}.npz", **maps)
    labels_info = None
    if args.seed == SEED:
        # C2-lab: C2 s20261015 probabilities binarized with its frozen P1 parameters (G-FUSE prompts)
        params = json.loads((E2R / f"c2_convnext_tiny_224_seed{SEED}" / "params_val.json").read_text())
        lab = c2lab_frame(probs[(probs["model"] == "C2") & (probs["unit_kind"].isin(["image", "phrase"]))]
                          .query("cond in ['orig', 'OR', 'OI']"), params)
        lab.to_csv(out_dir / "c2lab_labels.csv", index=False)
        labels_info = {"rows": len(lab), "sha256": d4.sha256_file(out_dir / "c2lab_labels.csv"),
                       "params_sha256": d4.sha256_file(E2R / f"c2_convnext_tiny_224_seed{SEED}" / "params_val.json")}
    rec = {"part": args.part, "seed": args.seed, "access_ids": aids, "models": info, "rows": len(probs),
           "probs_sha256": d4.sha256_file(pcsv), "repeat_bit_identical": rep_ok, "randomization": rand,
           "c2lab_labels": labels_info, "peak_vram_mib": peak_mib(), "runtime_s": round(time.time() - t0, 1)}
    write_json(out_dir / f"record_seed{args.seed}.json", rec)
    print(json.dumps({k: rec[k] for k in ("seed", "rows", "repeat_bit_identical", "randomization", "peak_vram_mib",
                                          "runtime_s")}))
    return 0


def c2lab_frame(probs: pd.DataFrame, params: dict) -> pd.DataFrame:
    from xraybench.cached_classifiers import PRED_COLUMNS, binarize_with_params

    P = probs[list(PROB_COLUMNS)].to_numpy(np.float64)
    B = binarize_with_params(P, params, SEED)
    df = pd.DataFrame(B, columns=list(PRED_COLUMNS))
    df.insert(0, "study_id", probs["key"].to_numpy())
    return df


# ====================================================================== EVA ViT tokens (G1, G1-cls, C4-lab, G-FUSE)
class EvaPath:
    """Live EVA ViT-g -> ln_vision (frozen, fp16, no grad) -> Q-Former (grad to the ViT tokens)."""

    def __init__(self, device: str):
        from xraybench import visual_backbone as vb

        self.vb = vb.VisualBackbone.build(precision="fp16", device=device)
        self.device = device

    def vit(self, grays: Sequence[np.ndarray]):
        import torch

        x = torch.stack([pt.p6_tensor(g) for g in grays]).to(self.device).half()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
            return self.vb.ln_vision(self.vb.visual_encoder(x))

    def qformer(self, vit):
        import torch

        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
            return self.vb.qformer(vit)

    def features(self, grays):
        import torch

        with torch.no_grad():
            return self.qformer(self.vit(grays)).float()


def eva_map(vit_req, grad) -> np.ndarray:
    """16 x 16 gradient x activation of the EVA patch tokens (CLS token 0 dropped)."""
    return sal.grad_x_act_tokens(vit_req[0, 1:], grad[0, 1:], 16)


# ====================================================================== Q-Former classifiers (C4-lab, G1-cls)
def qcls_load(model: str, seed: int, device: str):
    import torch

    from exp3_worker import _load_cached_head

    if model == "C4-lab":
        run, ck = E2R / f"c4lab_seed{seed}_full", None
    else:
        fz = json.loads((REPO / "experiments" / "experiment2" / "ANALYSIS_FREEZE.json").read_text())
        e = fz["selected_checkpoints"]["classifiers"]["G1-cls"][str(seed)]
        run, ck = REPO / e["run_dir"], e["chosen"]
    net, info = _load_cached_head(model, run, ck)
    net.to(device).float().eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, run, info


def cmd_qcls(args) -> int:
    import torch

    from xraybench.cached_classifiers import PRED_COLUMNS, binarize_with_params

    precheck_access(args)
    set_vram_cap(args.device)
    m = load_units(args.part)
    regions = Regions(part_dir(args.part) / "regions.csv")
    t0 = time.time()
    aid = access(args, m, analysis="inference", model_id=args.model, seeds=[args.seed], inputs_sha256=regions.sha256)
    net, run, info = qcls_load(args.model, args.seed, args.device)
    eva = EvaPath(args.device)
    img = m["images"].set_index("dicom_id")
    blur = args.seed == BLUR_SEED
    rows, maps = [], {}

    def probs(grays):
        with torch.no_grad():
            return torch.sigmoid(net(eva.features(grays)).float()).cpu().numpy()

    def gxa(gray, cats):
        vit = eva.vit([gray]).detach().float().requires_grad_(True)
        logits = net(eva.qformer(vit).float())
        out = {}
        for j, c in enumerate(cats):
            g, = torch.autograd.grad(logits[0, c], vit, retain_graph=j < len(cats) - 1)
            out[c] = eva_map(vit, g)
        return out

    def add(key, kind, uid, cond, p):
        rows.append({"model": args.model, "seed": args.seed, "key": key, "unit_kind": kind, "unit_id": uid,
                     "cond": cond, **{c: float(v) for c, v in zip(PROB_COLUMNS, p)}})

    rep_ok = True
    for dicom, r in img.iterrows():
        gray = pt.load_stored_gray(image_path(r))
        stored_hw, work_hw = gray.shape, sal.work_shape((gray.shape[1], gray.shape[0]))
        p0 = probs([gray])
        if dicom == img.index[0]:
            rep_ok = bool(np.array_equal(p0, probs([gray])))
        add(f"orig|{dicom}", "image", dicom, "orig", p0[0])
        cu = m["category_units"][m["category_units"]["dicom_id"] == dicom]
        gm_ = gxa(gray, [CAT_IDX[c] for c in cu["category"]])
        for u in cu.itertuples(index=False):
            g = gm_[CAT_IDX[u.category]]
            maps[f"{u.unit_id}|eva"] = g
            reg = regions.get("category", u.unit_id)
            wm = sal.grid_to_work(g, "squash", (gray.shape[1], gray.shape[0]), work_hw)[0]
            conds = {"OR": masked(gray, reg, "OR"), "OI": masked(gray, reg, "OI"),
                     "OP": masked(gray, reg, "OP", op_stored_mask(wm, or_cells(reg, stored_hw, work_hw), stored_hw))}
            if blur:
                conds.update({"ORb": masked(gray, reg, "ORb"), "OIb": masked(gray, reg, "OIb")})
            keys = [k for k, v in conds.items() if v is not None]
            for k, p in zip(keys, probs([conds[k] for k in keys])):
                add(f"{k}|{u.unit_id}", "category", u.unit_id, k, p)
        if args.model == "C4-lab":
            for u in m["phrase_units"][m["phrase_units"]["dicom_id"] == dicom].itertuples(index=False):
                reg = regions.get("phrase", u.unit_id)
                conds = {k: masked(gray, reg, k) for k in ("OR", "OI")}
                keys = [k for k, v in conds.items() if v is not None]
                for k, p in zip(keys, probs([conds[k] for k in keys])):
                    add(f"{k}|{u.unit_id}", "phrase", u.unit_id, k, p)
    rand = {}
    if args.randomization:
        torch.manual_seed(SEED)
        for mod in (net.llama_proj, net.classifier):
            for sub in mod.modules():
                if hasattr(sub, "reset_parameters"):
                    sub.reset_parameters()
        rhos = []
        for u in m["category_units"].head(RANDOMIZATION_N).itertuples(index=False):
            g = gxa(pt.load_stored_gray(image_path(img.loc[u.dicom_id])), [CAT_IDX[u.category]])[CAT_IDX[u.category]]
            rhos.append(sal.spearman(g, maps[f"{u.unit_id}|eva"]))
        rand = {"n": len(rhos), "median_rho": float(np.nanmedian(rhos)), "mean_rho": float(np.nanmean(rhos)),
                "randomized": "llama_proj + classifier head (the trained layers)"}
    out_dir = part_dir(args.part) / "qcls"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    pcsv = out_dir / f"probs_{args.model}_seed{args.seed}.csv"
    df.to_csv(pcsv, index=False, float_format="%.7g")
    np.savez_compressed(out_dir / f"maps_{args.model}_seed{args.seed}.npz", **maps)
    lab_info = None
    if args.model == "C4-lab":
        params = json.loads((run / "params.json").read_text())
        sel = df[df["cond"].isin(["orig", "OR", "OI"]) & df["unit_kind"].isin(["image", "phrase"])]
        B = binarize_with_params(sel[list(PROB_COLUMNS)].to_numpy(np.float64), params, args.seed)
        lab = pd.DataFrame(B, columns=list(PRED_COLUMNS))
        lab.insert(0, "study_id", sel["key"].to_numpy())
        lp = out_dir / f"c4lab_labels_seed{args.seed}.csv"
        lab.to_csv(lp, index=False)
        lab_info = {"rows": len(lab), "sha256": d4.sha256_file(lp), "params_sha256": d4.sha256_file(run / "params.json")}
    rec = {"part": args.part, "model": args.model, "seed": args.seed, "access_id": aid, "info": info, "rows": len(df),
           "probs_sha256": d4.sha256_file(pcsv), "repeat_bit_identical": rep_ok, "randomization": rand,
           "labels": lab_info, "peak_vram_mib": peak_mib(), "runtime_s": round(time.time() - t0, 1)}
    write_json(out_dir / f"record_{args.model}_seed{args.seed}.json", rec)
    print(json.dumps({k: rec[k] for k in ("model", "seed", "rows", "repeat_bit_identical", "randomization",
                                          "peak_vram_mib", "runtime_s")}, default=str))
    return 0


# ====================================================================== RAD-DINO classifiers (test part): K-RAD, K-ENS3
def krad_load(seed: int, device: str):
    import torch

    import exp2b_classifier_arm as CA

    run = E2B / "runs" / "classifier" / f"K-RAD_seed{seed}"
    rec = json.loads((run / "run_record.json").read_text())
    want = json.loads((E2B / "TEST_FREEZE.json").read_text())["krad_heads"][str(seed)]["sha256"]
    sha = d4.sha256_file(run / "head.pt")
    if sha != want:
        raise SystemExit(f"K-RAD seed {seed} head differs from the Exp 2b test freeze")
    payload = torch.load(run / "head.pt", map_location="cpu", weights_only=True)
    net = CA.TokenMeanClassifier(CA.HEAD_ARMS["K-RAD"], seed=seed, hidden=int(rec["recipe"]["hidden"]),
                                 dropout=float(rec["recipe"]["dropout"]))
    net.load_state_dict(payload["state"])
    net.to(device).eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return net, {"run": str(run.relative_to(REPO)), "head_sha256": sha}


def cmd_krad(args) -> int:
    """K-RAD x 3 (RAD-DINO tokens) and the K-ENS3 ensemble (C2_s, C1_s, K-RAD_s) on the test part (design
    1.1 / 12.2: RAD-DINO systems are excluded from the pool). Two logged accesses: RAD-DINO, K-RAD; the
    C2 / C1 re-runs on K-ENS3 own-region (OP) images happen inside the K-RAD access (A-E4-5)."""
    import torch

    from xraybench.data import decode_grayscale

    precheck_access(args)
    if args.part in d4.STAGES:
        raise SystemExit("RAD-DINO systems are excluded from the pool (design 1.1)")
    set_vram_cap(args.device)
    m = load_units(args.part)
    regions = Regions(part_dir(args.part) / "regions.csv")
    t0 = time.time()
    aids = {"RAD-DINO": access(args, m, analysis="feature_inference", model_id="RAD-DINO", seeds=[],
                               inputs_sha256=regions.sha256),
            "K-RAD": access(args, m, analysis="inference", model_id="K-RAD", seeds=list(d4.SEEDS),
                            inputs_sha256=regions.sha256)}
    rad = RadDinoPath(args.device)
    heads, info = {}, {}
    cnns = {}
    for sd in d4.SEEDS:
        heads[sd], info[f"K-RAD_s{sd}"] = krad_load(sd, args.device)
        cnns[sd] = {n: _cnn_load(n, sd, args.device)[0] for n in ("C2", "C1")}
    img = m["images"].set_index("dicom_id")
    rows, maps = [], {}

    def kprobs(net, grays):
        with torch.no_grad():
            return torch.sigmoid(net({"raddino": rad.tokens(rad.hidden(grays))}).float()).cpu().numpy()

    def add(model, sd, key, kind, uid, cond, p):
        rows.append({"model": model, "seed": sd, "key": key, "unit_kind": kind, "unit_id": uid, "cond": cond,
                     **{c: float(v) for c, v in zip(PROB_COLUMNS, p)}})

    for dicom, r in img.iterrows():
        gray, cgray = pt.load_stored_gray(image_path(r)), decode_grayscale(image_path(r))
        wh = (gray.shape[1], gray.shape[0])
        work_hw = sal.work_shape(wh)
        hid0 = rad.hidden([gray])
        cu = m["category_units"][m["category_units"]["dicom_id"] == dicom]
        cats = [CAT_IDX[c] for c in cu["category"]]
        for sd in d4.SEEDS:
            net = heads[sd]
            with torch.no_grad():
                add("K-RAD", sd, f"orig|{dicom}", "image", dicom, "orig",
                    torch.sigmoid(net({"raddino": rad.tokens(hid0)}).float()).cpu().numpy()[0])
            h = hid0.detach().requires_grad_(True)
            logits = net({"raddino": rad.e2b.pool_cls_grid(h)})
            kmaps = {}
            for j, c in enumerate(cats):
                g, = torch.autograd.grad(logits[0, c], h, retain_graph=j < len(cats) - 1)
                kmaps[c] = rad_map(h, g, signed=True)
            cams = {n: cnn_gradcam(n, cnns[sd][n], cgray, cats, args.device) for n in ("C2", "C1")}
            for u in cu.itertuples(index=False):
                c = CAT_IDX[u.category]
                maps[f"{u.unit_id}|KRADraw|{sd}"] = kmaps[c]
                reg = regions.get("category", u.unit_id)
                n_or = or_cells(reg, gray.shape, work_hw)
                wk = sal.grid_to_work(kmaps[c], "resize_crop", wh, work_hw)[0]
                w2 = sal.grid_to_work(cams["C2"][c], "letterbox", wh, work_hw)[0]
                w1 = sal.grid_to_work(cams["C1"][c], "letterbox", wh, work_hw)[0]
                op_k = op_stored_mask(sal.relu(wk), n_or, gray.shape)
                op_e = op_stored_mask(sal.relu((wk + w2 + w1) / 3.0), n_or, gray.shape)
                conds = {"OR": masked(gray, reg, "OR"), "OI": masked(gray, reg, "OI"),
                         "OP:K-RAD": masked(gray, reg, "OP", op_k), "OP:K-ENS3": masked(gray, reg, "OP", op_e)}
                if sd == BLUR_SEED:
                    conds.update({"ORb": masked(gray, reg, "ORb"), "OIb": masked(gray, reg, "OIb")})
                keys = [k for k, v in conds.items() if v is not None]
                for k, p in zip(keys, kprobs(heads[sd], [conds[k] for k in keys])):
                    add("K-RAD", sd, f"{k}|{u.unit_id}", "category", u.unit_id, k, p)
                ce = masked(cgray, reg, "OP", op_e)
                for n in ("C2", "C1"):
                    add(n, sd, f"OP:K-ENS3|{u.unit_id}", "category", u.unit_id, "OP:K-ENS3",
                        cnn_probs(n, cnns[sd][n], [ce], args.device)[0])
    rand = {}
    if args.randomization:
        net = heads[SEED]
        torch.manual_seed(SEED)
        for mod in list(net.projectors.values()) + [net.classifier]:
            for sub in mod.modules():
                if hasattr(sub, "reset_parameters"):
                    sub.reset_parameters()
        rhos = []
        for u in m["category_units"].head(RANDOMIZATION_N).itertuples(index=False):
            gray = pt.load_stored_gray(image_path(img.loc[u.dicom_id]))
            h = rad.hidden([gray]).detach().requires_grad_(True)
            g, = torch.autograd.grad(net({"raddino": rad.e2b.pool_cls_grid(h)})[0, CAT_IDX[u.category]], h)
            rhos.append(sal.spearman(rad_map(h, g), sal.relu(maps[f"{u.unit_id}|KRADraw|{SEED}"])))
        rand = {"K-RAD": {"n": len(rhos), "median_rho": float(np.nanmedian(rhos))},
                "randomized": "K-RAD projector + head (seed 20261015)"}
    out_dir = part_dir(args.part) / "krad"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "probs_krad.csv", index=False, float_format="%.7g")
    np.savez_compressed(out_dir / "maps_krad.npz", **maps)
    rec = {"part": args.part, "access_ids": aids, "models": info, "rows": len(df), "randomization": rand,
           "probs_sha256": d4.sha256_file(out_dir / "probs_krad.csv"), "peak_vram_mib": peak_mib(),
           "runtime_s": round(time.time() - t0, 1)}
    write_json(out_dir / "record_krad.json", rec)
    print(json.dumps({k: rec[k] for k in ("rows", "randomization", "peak_vram_mib", "runtime_s")}))
    return 0


# ====================================================================== generators
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in SENT_SPLIT.split(str(text or "").strip()) if s.strip()]


def load_generator(model_id: str, seed: int, device: str):
    import torch

    if model_id == "G1":
        import generate_reports as GR

        fz = json.loads((REPO / "experiments" / "experiment2" / "ANALYSIS_FREEZE.json").read_text())
        e = fz["selected_checkpoints"]["generators"]["G1"][str(seed)]
        a = SimpleNamespace(run_dir=REPO / e["run_dir"], checkpoint=e["chosen"], inference_variant=None,
                            llm_path=None, no_4bit=False, precision="bf16", device=device, nonquant_dtype="bf16",
                            smoke=False)
        from xraybench import visual_backbone as vb

        a.llm_path = vb.VICUNA_RADIOLOGY_PATH
        model, variant, s, info = GR.load_trained(a, split="val")
        if info["checkpoint_sha256"] != e["checkpoint_sha256"]:
            raise SystemExit("G1 checkpoint differs from the Exp 2 freeze")
        return model, variant, info
    if model_id == "G-FUSE":
        import exp2b_generate_reports as G2R
        from xraybench import visual_backbone as vb

        run = E2B / "runs" / "step2" / f"G-FUSE_seed{SEED}"
        a = SimpleNamespace(run_dir=run, checkpoint="ckpt100", smoke=False, llm_path=vb.VICUNA_RADIOLOGY_PATH,
                            no_4bit=False, precision="bf16", device=device, nonquant_dtype="bf16")
        model, variant, s, info, rec = G2R.load_trained(a)
        info["c2comp"] = rec.get("c2comp")
        return model, variant, info
    if model_id == "G-ENC":
        import exp2b_generate_reports as G2R
        from xraybench import visual_backbone as vb

        fz = json.loads((E2B / "TEST_FREEZE.json").read_text())["systems"]["G-ENC"]
        a = SimpleNamespace(run_dir=REPO / fz["run_dir"], checkpoint=fz["checkpoint"], smoke=False,
                            llm_path=vb.VICUNA_RADIOLOGY_PATH, no_4bit=False, precision="bf16", device=device,
                            nonquant_dtype="bf16")
        model, variant, s, info, rec = G2R.load_trained(a)
        if info["checkpoint_sha256"] != fz["sha256"]:
            raise SystemExit("G-ENC checkpoint differs from the Exp 2b test freeze")
        return model, variant, info
    raise SystemExit(f"unknown generator {model_id}")


class RadDinoPath:
    """Live RAD-DINO (fp16 autocast, frozen): stored grey -> PIL RGB -> its own BitImageProcessor (shortest
    edge 518, bicubic, centre crop 518) -> last hidden state (1 + 37 x 37 tokens); pooled to the 145-token
    G-ENC / K-RAD input with ``encoders_2b.pool_cls_grid`` (cached as fp16 in Exp 2b, so rounded the same way)."""

    def __init__(self, device: str):
        from transformers import AutoImageProcessor

        from xraybench import encoders_2b as e2b

        self.e2b = e2b
        self.enc = e2b.RadDinoEncoder.build(precision="fp16", device=device)
        self.proc = AutoImageProcessor.from_pretrained(str(e2b.RADDINO_DIR), local_files_only=True)
        self.device = device

    def hidden(self, grays):
        import torch
        from PIL import Image

        x = torch.stack([self.proc(images=Image.fromarray(g, mode="L").convert("RGB"), return_tensors="pt")
                         ["pixel_values"][0] for g in grays]).to(self.device)
        return self.enc.hidden(x).float()

    def tokens(self, hidden):
        import torch

        return self.e2b.pool_cls_grid(hidden).to(torch.float16).float()


def rad_map(hidden_req, grad, signed: bool = False) -> np.ndarray:
    """37 x 37 gradient x activation of the RAD-DINO patch tokens (CLS dropped); ``signed`` keeps the sign
    (K-ENS3 combines signed member maps before the ReLU)."""
    a, g = sal._np(hidden_req[0, 1:]), sal._np(grad[0, 1:])
    r = (a * g).sum(axis=1).reshape(37, 37).astype(np.float32)
    return r if signed else sal.relu(r)


class GenRunner:
    """Image features (EVA Q-Former tokens, optionally C2-comp stage-4 tokens), prompts, scores."""

    def __init__(self, model, variant, model_id: str, device: str, eva: Optional[EvaPath], c2enc=None, rad=None):
        self.model, self.variant, self.model_id, self.device = model, variant, model_id, device
        self.eva, self.c2enc, self.rad = eva, c2enc, rad
        self.fuse = model_id == "G-FUSE"
        self.n_end = len(model.end_ids)

    # -- visual inputs
    def c2_fmap(self, grays):
        import torch

        from xraybench.data import letterbox_resize, to_normalized_tensor

        x = torch.stack([to_normalized_tensor(letterbox_resize(g, 224)) for g in grays]).to(self.device)
        with torch.no_grad():
            return self.c2enc.model.features(x).float()

    def visual(self, pil_grays, cv_grays=None, grad: bool = False):
        """No-grad features, or (features, handles) with ``grad`` (batch 1)."""
        import torch

        handles = {}
        if self.rad is not None:                 # G-ENC: RAD-DINO tokens only
            hid = self.rad.hidden(pil_grays)
            if grad:
                hid = hid.detach().requires_grad_(True)
                handles["rad"] = hid
                return self.rad.e2b.pool_cls_grid(hid), handles
            return self.rad.tokens(hid)
        vit = self.eva.vit(pil_grays)
        if grad:
            vit = vit.detach().float().requires_grad_(True)
            handles["eva"] = vit
        q = self.eva.qformer(vit if grad else vit)
        q = q.to(torch.float16).float() if not grad else q.float()
        if not self.fuse:
            return (q, handles) if grad else q
        fmap = self.c2_fmap(cv_grays)
        if grad:
            fmap = fmap.detach().requires_grad_(True)
            handles["cnn"] = fmap
        tok = fmap.flatten(2).transpose(1, 2).to(torch.float16).float()
        v = {"qformer": q, "c2comp": tok}
        return (v, handles) if grad else v

    @staticmethod
    def cat_visual(vs):
        import torch

        if isinstance(vs[0], dict):
            return {k: torch.cat([v[k] for v in vs]) for k in vs[0]}
        return torch.cat(vs)

    # -- teacher-forced log-likelihood (mean over target tokens, the ### end symbol excluded)
    def loglik(self, prompts, visual, targets):
        import torch
        import torch.nn.functional as F

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            img = self.model.project(visual)
            emb, mask, labels, _ = self.model.build_sequences(prompts, img, targets, pad_side="right")
            logits = self.model.llm(inputs_embeds=emb, attention_mask=mask, use_cache=False, return_dict=True).logits
        lp = F.log_softmax(logits[:, :-1].float(), dim=-1)
        lab = labels[:, 1:]
        valid = lab != -100
        tok = lp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        out = []
        for i in range(len(prompts)):
            idx = torch.nonzero(valid[i]).squeeze(-1)
            idx = idx[:max(1, len(idx) - self.n_end)]
            out.append(tok[i, idx].mean())
        return torch.stack(out)


def cmd_gen(args) -> int:
    import torch

    from chexbert_label import CONDITIONS, CheXbertLabeler
    from xraybench import encoders_2b as e2b
    from xraybench import fast_greedy as fg
    from xraybench import generator_prompts as gp
    from xraybench.data import decode_grayscale

    precheck_access(args)
    set_vram_cap(args.device)
    m = load_units(args.part)
    regions = Regions(part_dir(args.part) / "regions.csv")
    mid, seed = args.model, (args.seed if args.model == "G1" else SEED)
    lab_path = (part_dir(args.part) / "qcls" / f"c4lab_labels_seed{seed}.csv" if mid == "G1"
                else part_dir(args.part) / "cnn" / "c2lab_labels.csv")
    labels = gp.InjectedLabels.from_frame(pd.read_csv(lab_path, dtype={"study_id": str}), "test",
                                          sha256=d4.sha256_file(lab_path), seed=seed, source=str(lab_path))
    t0 = time.time()
    aid = access(args, m, analysis="inference", model_id=mid, seeds=[seed],
                 inputs_sha256=d4.sha256_file(lab_path))
    model, variant, info = load_generator(mid, seed, args.device)
    prompts = gp.PromptBuilder(variant, "infer", labels=labels)
    if mid == "G-ENC" and args.part in d4.STAGES:
        raise SystemExit("G-ENC is excluded from the pool (RAD-DINO saw the pool subjects; design 1.1)")
    eva = EvaPath(args.device) if mid != "G-ENC" else None
    rad = RadDinoPath(args.device) if mid == "G-ENC" else None
    c2enc = None
    if mid == "G-FUSE":
        c2 = info["c2comp"]
        c2enc = e2b.ConvNeXtStage4Encoder.build(REPO / c2["path"], expected_sha256=c2["sha256"], device=args.device)
    R = GenRunner(model, variant, mid, args.device, eva, c2enc, rad)
    t_load = time.time() - t0
    img = m["images"].set_index("dicom_id")
    blur = seed == BLUR_SEED
    timings = {"load_s": t_load}

    def decode(dicom):
        r = img.loc[dicom]
        return pt.load_stored_gray(image_path(r)), decode_grayscale(image_path(r))

    # ---- 1. C0 greedy reports (decoupled labels = the original image's labels)
    t1 = time.time()
    feats = {}
    for dicom in img.index:
        g, c = decode(dicom)
        feats[f"orig|{dicom}"] = R.visual([g], [c])

    def generate(keys: List[str], label_keys: List[str], visuals: Dict[str, object]) -> Dict[str, dict]:
        lk = dict(zip(keys, label_keys))

        def fetch(rows):
            ps = [prompts.build(lk[k]) for k in rows]
            v = R.cat_visual([visuals[k] for k in rows])
            return ps, v

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
            res, _ = fg.FastGreedyDecoder(model).generate(keys, fetch, batch_size=args.gen_batch,
                                                          max_new_tokens=variant.max_new_tokens, refill=True,
                                                          on_admit=lambda: torch.cuda.empty_cache())
        return res

    keys0 = list(feats)
    c0 = generate(keys0, keys0, feats)
    timings["c0_generation_s"] = time.time() - t1
    timings["c0_s_per_study"] = timings["c0_generation_s"] / max(len(keys0), 1)
    gen_rows = [{"key": k, "dicom_id": k.split("|", 1)[1], "cond": "C0", "unit_id": "", "text": c0[k]["text"],
                 "n_new_tokens": c0[k]["n_new_tokens"], "stop_reason": c0[k]["stop_reason"]} for k in keys0]

    # ---- 2. CheXbert of C0 reports and of their sentences (local model)
    chex = CheXbertLabeler(device=args.device)
    col = {c: CONDITIONS.index(c) for c in d4.CATEGORIES}
    rep_lab = chex.label([r["text"] for r in gen_rows])
    c0_pos = {r["dicom_id"]: {c: int(rep_lab[i, col[c]] == 1) for c in d4.CATEGORIES} for i, r in enumerate(gen_rows)}
    sent_of = {r["dicom_id"]: split_sentences(r["text"]) for r in gen_rows}
    flat = [(d, s) for d, ss in sent_of.items() for s in ss]
    s_lab = chex.label([s for _, s in flat]) if flat else np.zeros((0, 14), np.int8)
    own_text: Dict[Tuple[str, str], str] = {}
    for c in d4.CATEGORIES:
        for d in sent_of:
            pos = [s for (dd, s), lab in zip(flat, s_lab) if dd == d and lab[col[c]] == 1]
            if pos:
                own_text[(d, c)] = " ".join(pos)

    # ---- 3. T-phrase: relevance maps, OP, teacher-forced conditions
    maps: Dict[str, np.ndarray] = {}
    prow = []
    t3 = time.time()
    n_bw = 0
    t_bw = 0.0
    t_fw, n_fw = 0.0, 0
    phrase_of = (lambda u: VALSYN_PHRASE[u.category]) if args.part == "valsyn" else (lambda u: u.phrase)

    def relevance(gray, cgray, prompt, target):
        nonlocal n_bw, t_bw
        ta = time.time()
        v, h = R.visual([gray], [cgray], grad=True)
        ll = R.loglik([prompt], v, [target])[0]
        grads = torch.autograd.grad(ll, list(h.values()))
        g = dict(zip(h.keys(), grads))
        out = {"rad": rad_map(h["rad"], g["rad"])} if "rad" in h else {"eva": eva_map(h["eva"], g["eva"])}
        if "cnn" in h:
            out["cnn"] = sal.grad_x_act_fmap(h["cnn"][0], g["cnn"][0])
        n_bw += 1
        t_bw += time.time() - ta
        return float(ll.detach()), out

    def work_map(parts, gray):
        wh = (gray.shape[1], gray.shape[0])
        hw = sal.work_shape(wh)
        if "rad" in parts:
            mp = sal.grid_to_work(parts["rad"], "resize_crop", wh, hw)[0]
        else:
            mp = sal.grid_to_work(parts["eva"], "squash", wh, hw)[0]
        if "cnn" in parts:
            mp = mp + sal.grid_to_work(parts["cnn"], "letterbox", wh, hw)[0]
        return mp, hw

    def lls(prompt_keys, grays, cgrays, targets):
        nonlocal t_fw, n_fw
        ta = time.time()
        out = []
        for i in range(0, len(grays), args.tf_batch):
            vs = R.visual(list(grays[i:i + args.tf_batch]), list(cgrays[i:i + args.tf_batch]))   # one batched EVA call
            with torch.no_grad():
                out += R.loglik([prompts.build(k) for k in prompt_keys[i:i + args.tf_batch]], vs,
                                targets[i:i + args.tf_batch]).float().cpu().tolist()
        t_fw += time.time() - ta
        n_fw += len(grays)
        return out

    repeat = []
    pu = m["phrase_units"]
    for j, u in enumerate(pu.itertuples(index=False)):
        gray, cgray = decode(u.dicom_id)
        target = phrase_of(u)
        okey = f"orig|{u.dicom_id}"
        _, parts = relevance(gray, cgray, prompts.build(okey), target)
        for k, v in parts.items():
            maps[f"{u.unit_id}|phrase|{k}"] = v
        wm, hw = work_map(parts, gray)
        reg = regions.get("phrase", u.unit_id)
        opm = op_stored_mask(wm, or_cells(reg, gray.shape, hw), gray.shape)
        conds = ["OR", "OI", "OP"] + (["ORb", "OIb"] if blur else [])
        imgs = {k: (masked(gray, reg, k, opm), masked(cgray, reg, k, opm)) for k in conds}
        imgs["orig"] = (gray, cgray)      # original scored in the same no-grad batch as its conditions
        ks = ["orig"] + [k for k in conds if imgs[k][0] is not None]
        vals = dict(zip(ks, lls([okey] * len(ks), [imgs[k][0] for k in ks], [imgs[k][1] for k in ks], [target] * len(ks))))
        e2e = [k for k in ("OR", "OI") if imgs[k][0] is not None and f"{k}|{u.unit_id}" in labels.table]
        vals.update({f"{k}_e2e": v for k, v in zip(e2e, lls([f"{k}|{u.unit_id}" for k in e2e], [imgs[k][0] for k in e2e],
                                                              [imgs[k][1] for k in e2e], [target] * len(e2e)))})
        if j < REPEAT_N:
            repeat.append(abs(vals["orig"] - lls([okey] * len(ks), [imgs[k][0] for k in ks], [imgs[k][1] for k in ks],
                                                 [target] * len(ks))[0]))
        share = None
        if "cnn" in parts:
            se = sal.grid_to_work(parts["eva"], "squash", (gray.shape[1], gray.shape[0]), hw)[0].sum()
            share = float(se / max(wm.sum(), 1e-12))
        prow.append({"unit_id": u.unit_id, "dicom_id": u.dicom_id, "category": u.category,
                     **{f"ll_{k}": v for k, v in vals.items()}, "oi_level": reg["level"], "eva_share": share})
    timings["tphrase_s"] = time.time() - t3

    # ---- 4. T-own (asserted categories) maps and OR / OI log-likelihoods; finding-loss generations
    t4 = time.time()
    crow = []
    fl_keys, fl_lab, fl_vis = [], [], {}
    for u in m["category_units"].itertuples(index=False):
        asserted = c0_pos[u.dicom_id][u.category]
        row = {"unit_id": u.unit_id, "dicom_id": u.dicom_id, "category": u.category, "asserted": asserted,
               "has_own_sentence": int((u.dicom_id, u.category) in own_text)}
        if asserted and (u.dicom_id, u.category) in own_text:
            gray, cgray = decode(u.dicom_id)
            okey = f"orig|{u.dicom_id}"
            target = own_text[(u.dicom_id, u.category)]
            _, parts = relevance(gray, cgray, prompts.build(okey), target)
            for k, v in parts.items():
                maps[f"{u.unit_id}|own|{k}"] = v
            wm, hw = work_map(parts, gray)
            reg = regions.get("category", u.unit_id)
            opm = op_stored_mask(wm, or_cells(reg, gray.shape, hw), gray.shape)
            imgs = {k: (masked(gray, reg, k, opm), masked(cgray, reg, k, opm)) for k in ("OR", "OI", "OP")}
            ks = [k for k in imgs if imgs[k][0] is not None]
            imgs["orig"] = (gray, cgray)
            ko = ["orig"] + ks
            row.update({f"own_ll_{k}": v for k, v in zip(
                ko, lls([okey] * len(ko), [imgs[k][0] for k in ko], [imgs[k][1] for k in ko], [target] * len(ko)))})
            for k in ks:
                key = f"{k}|{u.unit_id}"
                fl_keys.append(key)
                fl_lab.append(okey)
                fl_vis[key] = R.visual([imgs[k][0]], [imgs[k][1]])
        crow.append(row)
    timings["town_s"] = time.time() - t4
    t5 = time.time()
    if fl_keys:
        res = generate(fl_keys, fl_lab, fl_vis)
        fl_rows = [{"key": k, "dicom_id": "", "cond": k.split("|")[0], "unit_id": k.split("|")[1], "text": res[k]["text"],
                    "n_new_tokens": res[k]["n_new_tokens"], "stop_reason": res[k]["stop_reason"]} for k in fl_keys]
        lab = chex.label([r["text"] for r in fl_rows])
        cat_of = m["category_units"].set_index("unit_id")["category"]
        for r, l in zip(fl_rows, lab):
            r["retained"] = int(l[col[cat_of[r["unit_id"]]]] == 1)
        gen_rows += fl_rows
        ret = {(r["unit_id"], r["cond"]): r["retained"] for r in fl_rows}
        for row in crow:
            for k in ("OR", "OI", "OP"):
                if (row["unit_id"], k) in ret:
                    row[f"retained_{k}"] = ret[(row["unit_id"], k)]
    timings["finding_loss_gen_s"] = time.time() - t5
    timings["finding_loss_n"] = len(fl_keys)

    # ---- 5. randomization check (projectors re-initialized), at the end (destroys the model)
    rand = {}
    if args.randomization:
        torch.manual_seed(SEED)
        mods = list(model.projectors.values()) if mid in ("G-FUSE", "G-ENC") else [model.llama_proj]
        for mod in mods:
            for sub in mod.modules():
                if hasattr(sub, "reset_parameters"):
                    sub.reset_parameters()
        rhos = {"eva": [], "cnn": [], "rad": [], "combined": []}
        for u in pu.head(RANDOMIZATION_N).itertuples(index=False):
            gray, cgray = decode(u.dicom_id)
            _, parts = relevance(gray, cgray, prompts.build(f"orig|{u.dicom_id}"), phrase_of(u))
            orig_parts = {k: maps[f"{u.unit_id}|phrase|{k}"] for k in parts}
            for k in parts:
                rhos[k].append(sal.spearman(parts[k], orig_parts[k]))
            rhos["combined"].append(sal.spearman(work_map(parts, gray)[0], work_map(orig_parts, gray)[0]))
        rand = {k: {"n": len(v), "median_rho": float(np.nanmedian(v))} for k, v in rhos.items() if v}
        rand["randomized"] = "image projector(s) re-initialized (llama_proj; G-FUSE: EVA + CNN projectors)"

    # ---- 6. write
    out_dir = part_dir(args.part) / "gen"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{mid}_seed{seed}"
    pd.DataFrame(prow).to_csv(out_dir / f"phrase_{tag}.csv", index=False, float_format="%.7g")
    pd.DataFrame(crow).to_csv(out_dir / f"category_{tag}.csv", index=False, float_format="%.7g")
    gdf = pd.DataFrame(gen_rows)
    gdf.to_csv(out_dir / f"generations_{tag}.csv", index=False)
    lab_df = pd.DataFrame(rep_lab, columns=CONDITIONS)
    lab_df.insert(0, "dicom_id", [r["dicom_id"] for r in gen_rows[:len(keys0)]])
    lab_df.to_csv(out_dir / f"c0_chexbert_{tag}.csv", index=False)
    np.savez_compressed(out_dir / f"maps_{tag}.npz", **maps)
    timings.update({"backward_n": n_bw, "backward_s_per_pair": t_bw / max(n_bw, 1),
                    "forward_n": n_fw, "forward_s_per_image": t_fw / max(n_fw, 1)})
    rec = {"part": args.part, "model": mid, "seed": seed, "access_id": aid, "info": {k: v for k, v in info.items()
                                                                                    if k != "nonquant_cast"},
           "labels": {"path": str(lab_path.relative_to(REPO)), "sha256": labels.sha256},
           "prompts": prompts.describe(), "n_phrase_units": len(prow), "n_category_units": len(crow),
           "n_asserted": int(sum(r["asserted"] for r in crow)), "n_town": int(sum("own_ll_orig" in r for r in crow)),
           "c0_empty_rate": float(np.mean([not r["text"].strip() for r in gen_rows[:len(keys0)]])),
           "repeat_abs_diff_max": float(max(repeat)) if repeat else None, "repeat_n": len(repeat),
           "randomization": rand, "timings": timings, "peak_vram_mib": peak_mib(),
           "generations_sha256": d4.sha256_file(out_dir / f"generations_{tag}.csv"),
           "runtime_s": round(time.time() - t0, 1)}
    write_json(out_dir / f"record_{tag}.json", rec)
    print(json.dumps({k: rec[k] for k in ("model", "seed", "n_phrase_units", "n_asserted", "n_town",
                                          "repeat_abs_diff_max", "randomization", "timings", "peak_vram_mib",
                                          "runtime_s")}, default=str))
    return 0


# ====================================================================== scoring (access 6)
GEN_TAGS = [f"G1_seed{s}" for s in d4.SEEDS] + [f"G-FUSE_seed{SEED}", f"G-ENC_seed{SEED}"]
GREEN_TAGS = [f"G-FUSE_seed{SEED}"]          # A-E4-3: reduction R3 (GREEN on G-FUSE only) pre-committed


def _c0_pairs(part: str, tag: str, m) -> Tuple[List[str], List[str], List[str]]:
    gen = pd.read_csv(part_dir(part) / "gen" / f"generations_{tag}.csv", dtype=str, keep_default_na=False)
    gen = gen[gen["cond"] == "C0"]
    study = m["images"].set_index("dicom_id")["study_id"]
    tg = pd.read_csv(d4.TARGETS_CSV, usecols=["study_id", "target_original"], dtype=str, keep_default_na=False)
    tg = tg.drop_duplicates("study_id").set_index("study_id")["target_original"]
    keep = [(d, t) for d, t in zip(gen["dicom_id"], gen["text"]) if study[d] in tg.index and tg[study[d]].strip()]
    return [d for d, _ in keep], [t for _, t in keep], [tg[study[d]] for d, _ in keep]


def cmd_radgraph(args) -> int:
    from xraybench import radgraph_scorer as RGS

    precheck_access(args)
    m = load_units(args.part)
    t0 = time.time()
    aid = access(args, m, analysis="scoring", model_id="scorers")
    ann = RGS.RadGraphAnnotator("radgraph", device=args.device,
                                cache_path=part_dir(args.part) / "scoring" / "radgraph_annotations.json.gz")
    out_dir = part_dir(args.part) / "scoring"
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = {}
    for tag in GEN_TAGS:
        if not (part_dir(args.part) / "gen" / f"generations_{tag}.csv").exists():
            if args.part == "valsyn" or (tag.startswith("G-ENC") and args.part != "test"):
                continue           # valsyn runs a subset; G-ENC exists on the test part only
            raise SystemExit(f"missing generations of {tag}")
        ids, hyps, refs = _c0_pairs(args.part, tag, m)
        sc = RGS.score_pairs(hyps, refs, ann)
        df = pd.DataFrame({"dicom_id": ids, **sc})
        df.to_csv(out_dir / f"radgraph_{tag}.csv", index=False)
        agg[tag] = {"n": len(df), "radgraph_f1_partial_mean": float(df["radgraph_f1_partial"].mean())}
    write_json(out_dir / "radgraph_record.json", {"access_id": aid, "aggregates": agg, "runtime_s": round(time.time() - t0, 1)})
    print(json.dumps({"radgraph": {k: v["n"] for k, v in agg.items()}, "runtime_s": round(time.time() - t0, 1)}))
    return 0


def cmd_green(args) -> int:
    from xraybench import green_scorer as GS

    precheck_access(args)
    m = load_units(args.part)
    rec = json.loads((part_dir(args.part) / "scoring" / "radgraph_record.json").read_text())
    if args.part in d4.STAGES and not rec.get("access_id"):
        raise SystemExit("GREEN runs inside the logged scoring access (run radgraph first)")
    set_vram_cap(args.device)
    t0 = time.time()
    scorer = GS.GreenScorer.load(precision="4bit", device=args.device, vram_cap_mib=VRAM_CAP_MIB)
    out_dir = part_dir(args.part) / "scoring"
    agg = {}
    for tag in GREEN_TAGS:
        ids, hyps, refs = _c0_pairs(args.part, tag, m)
        res = scorer.score(refs, hyps)
        df = pd.DataFrame(res)
        df.insert(0, "dicom_id", ids)
        df.to_csv(out_dir / f"green_{tag}.csv", index=False)
        agg[tag] = {"n": len(df), "green_mean": float(pd.to_numeric(df.get("green"), errors="coerce").mean())}
    write_json(out_dir / "green_record.json", {"scoring_access_id": rec.get("access_id"), "aggregates": agg,
                                              "peak_vram_mib": peak_mib(), "runtime_s": round(time.time() - t0, 1)})
    print(json.dumps({"green": {k: v["n"] for k, v in agg.items()}, "runtime_s": round(time.time() - t0, 1)}))
    return 0


# ====================================================================== CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q, gpu=True):
        q.add_argument("--part", required=True, choices=("valsyn", "dev", "confirm", "test"))
        q.add_argument("--reason", default=None)
        q.add_argument("--confirm-run", action="store_true")
        q.add_argument("--test-run", action="store_true")
        q.add_argument("--device", default="cuda" if gpu else "cpu")
        q.add_argument("--randomization", action="store_true", help="model-randomization check (dev / valsyn)")

    common(sub.add_parser("realise"), gpu=False)
    c = sub.add_parser("cnn")
    common(c)
    c.add_argument("--seed", type=int, required=True, choices=d4.SEEDS)
    q = sub.add_parser("qcls")
    common(q)
    q.add_argument("--model", required=True, choices=("C4-lab", "G1-cls"))
    q.add_argument("--seed", type=int, required=True, choices=d4.SEEDS)
    g = sub.add_parser("gen")
    common(g)
    g.add_argument("--model", required=True, choices=("G1", "G-FUSE", "G-ENC"))
    g.add_argument("--seed", type=int, default=SEED, choices=d4.SEEDS)
    g.add_argument("--gen-batch", type=int, default=20)
    g.add_argument("--tf-batch", type=int, default=8)
    common(sub.add_parser("krad"))
    common(sub.add_parser("radgraph"))
    common(sub.add_parser("green"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:   # small CPU tensor ops: many threads only add contention with other CPU jobs on the machine
        import torch

        torch.set_num_threads(int(os.environ.get("XRB_TORCH_THREADS", "4")))
    except ImportError:
        pass
    return {"realise": cmd_realise, "cnn": cmd_cnn, "qcls": cmd_qcls, "gen": cmd_gen, "krad": cmd_krad, "radgraph": cmd_radgraph,
            "green": cmd_green}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
