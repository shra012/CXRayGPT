#!/usr/bin/env python3
"""Experiment 2b test-run workers (TEST_PROTOCOL_DRAFT.md; run only by ``scripts/exp2b_test_run.py``).

Every subcommand makes **at most one** logged test access, through
``xraybench.evaluate.guard_split_access`` (experiment ``experiment2b``), after every input has been
verified and before any test row is read. ``--split val`` runs the identical code path without a
guard (the val preflight that checks a worker against the step-2 val outputs).

Subcommands:

* ``c2lab-labels``  C2-lab injected labels of a split from the existing C2 seed-20261015
                    predictions of that split (Exp 2 Phase 7 made the test ones) and the frozen P1
                    parameters (temperature + val F1-max thresholds). No image is read.
* ``cache``         RAD-DINO or C2-comp token cache of a split (``exp2b_cache_features.py`` code; the
                    test cache lives in its own root, ``data/cache/exp2b_visual_test``).
* ``generate``      one report generation set. ``--engine exp2`` wraps ``generate_reports.py``
                    (G1-C2lab, L* = G3-C2lab); ``--engine exp2b`` wraps ``exp2b_generate_reports.py``
                    (G-ENC, G-FUSE). The generator code runs unchanged; this wrapper only (a) owns the
                    one guard call, logged as ``experiment2b``, and (b) for the step-2 script, lets the
                    split, injected-label kind and feature caches be ``test``. The files used by the
                    running step-2 queue are not modified.
* ``krad-predict``  K-RAD probabilities of one seed from its frozen ``head.pt``.
* ``ensemble``      K-ENS2 / K-ENS3: seed-matched equal-weight logit mean of member predictions.

Outputs are git-ignored files with aggregates-only JSON records. No report text or row-level data
is printed.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from unittest import mock

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from xraybench import PROB_COLUMNS  # noqa: E402
from xraybench import run_records as rr  # noqa: E402
from xraybench.data import DEFAULT_MANIFEST, load_manifest  # noqa: E402

EXPERIMENT = os.environ.get("XRB_TEST_EXPERIMENT", "experiment2b")   # A-2b-SEEDS runs log as experiment2b_seeds
REASON_PREFIX = "Exp2b test planned access"
TEST_CACHE_ROOT_2B = REPO_ROOT / "data" / "cache" / "exp2b_visual_test"
SEED = 20261015
K_ENSEMBLES = {"K-ENS2": ("C2", "C1"), "K-ENS3": ("C2", "C1", "K-RAD")}
LOGIT_CLIP = 1e-6


class WorkerError(SystemExit):
    pass


# ====================================================================== guard
def add_access_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--test-run", action="store_true")
    p.add_argument("--reason", default=None, help=f"test: must start with '{REASON_PREFIX} <n>/<N>'")
    p.add_argument("--test-access-log", type=Path, default=None, help="tests only (default: the xraybench log)")


def check_access_args(args) -> None:
    """Refuse a malformed test request before anything is loaded (nothing is logged)."""
    if args.split != "test":
        if args.test_run or args.reason:
            raise WorkerError("--test-run / --reason are for --split test only")
        return
    if not args.test_run or not (args.reason or "").strip():
        raise WorkerError("--split test needs --test-run and --reason")
    if not str(args.reason).startswith(REASON_PREFIX + " "):
        raise WorkerError(f"--reason must start with '{REASON_PREFIX} <n>/<N>' (G-ACCESS parses it)")


def guard(args, *, analysis: str, model_id: str, seeds: Sequence[int] = (), inputs_sha256: str = "") -> Optional[str]:
    """The single logged test access of this invocation (None on val)."""
    if args.split != "test":
        return None
    from xraybench.evaluate import TEST_ACCESS_LOG, guard_split_access

    return guard_split_access("test", args.test_run, args.reason, experiment=EXPERIMENT, analysis=analysis,
                              model_id=model_id, seeds=list(seeds), config_hash=rr.sha256_file(Path(__file__)),
                              inputs_sha256=inputs_sha256, log_path=args.test_access_log or TEST_ACCESS_LOG)


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_exp2b_test_{name}", REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses (and pickling) look the module up in sys.modules
    spec.loader.exec_module(mod)
    return mod


def split_frame(args, split: str):
    frame, manifest_sha = load_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    rows = frame[frame["split"] == split].reset_index(drop=True)
    return frame, rows, manifest_sha


# ====================================================================== c2lab-labels
def cmd_c2lab_labels(args) -> int:
    from xraybench import cached_classifiers as cc
    from xraybench import LABELS
    from xraybench.cached_classifiers import PRED_COLUMNS

    check_access_args(args)
    out = Path(args.out_dir)
    if (out / "label_manifest.json").exists():
        raise WorkerError(f"{out} already holds a label set")
    step1 = json.loads((Path(args.step1_labels_dir) / "label_manifest.json").read_text())
    full = (step1.get("sources") or {}).get("full") or {}
    c2_run = Path(args.c2_run)
    params_path = c2_run / "params_val.json"
    params_sha = rr.sha256_file(params_path)
    if full.get("params_sha256") != params_sha:
        raise WorkerError("params_val.json differs from the one the step-1 C2-lab label set used")
    pred = Path(args.predictions)
    pred_sha = rr.sha256_file(pred)
    if args.expect_predictions_sha256 and pred_sha != args.expect_predictions_sha256:
        raise WorkerError(f"{pred.name}: sha256 differs from the frozen value")
    ck_sha = None
    if args.split == "test":
        rec = json.loads(Path(str(pred) + ".json").read_text())
        ck_sha = (rec.get("checkpoint") or {}).get("sha256")
        if rec.get("model_id") != "C2" or int(rec.get("seed", -1)) != args.seed or rec.get("split") != "test":
            raise WorkerError(f"{pred.name} is not the C2 seed {args.seed} test prediction set")
        if (rec.get("output") or {}).get("sha256") != pred_sha:
            raise WorkerError(f"{pred.name}: sha256 differs from its record")
        if ck_sha != full.get("checkpoint_sha256"):
            raise WorkerError("the test predictions come from another C2 checkpoint than the step-1 label source")
    params = json.loads(params_path.read_text())
    frame, rows, _ = split_frame(args, args.split)
    ids = rows["study_id"].astype(str).tolist()
    access = guard(args, analysis="labels", model_id="C2-lab", seeds=[args.seed], inputs_sha256=pred_sha)
    df = pd.read_csv(pred, dtype={"study_id": str, "subject_id": str})
    if "split" in df.columns and set(df["split"].astype(str)) != {args.split}:
        raise WorkerError(f"{pred.name}: rows of another split")
    if "seed" in df.columns:
        df = df[df["seed"].astype(int) == args.seed]
    if df["study_id"].duplicated().any() or set(df["study_id"]) != set(ids):
        raise WorkerError(f"{pred.name}: does not cover split {args.split} exactly once")
    P = df.set_index("study_id").loc[ids, list(PROB_COLUMNS)].to_numpy(dtype=np.float64)
    lab = cc.label_frame(ids, cc.binarize_with_params(P, params, args.seed))
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{args.split}_labels.csv"
    lab.to_csv(f, index=False)
    rec = {"gate": f"Exp 2b {args.split} C2-lab labels", "seed": args.seed, "label_order": list(LABELS),
           "pred_columns": list(PRED_COLUMNS), "binarisation": step1.get("binarisation"),
           "files": {args.split: {"path": f.name, "sha256": rr.sha256_file(f)}},
           "derived_from": {"labels_dir": rr.repo_rel(args.step1_labels_dir),
                            "label_manifest_sha256": rr.sha256_file(Path(args.step1_labels_dir) / "label_manifest.json"),
                            "c2_run": rr.repo_rel(c2_run), "checkpoint_sha256": ck_sha or full.get("checkpoint_sha256"),
                            "params_sha256": params_sha, "predictions": {"path": rr.repo_rel(pred), "sha256": pred_sha}},
           "test_access_id": access, "n_studies": len(lab), "mean_positive_labels": float(lab["n_positive"].mean()),
           "worker_sha256": rr.sha256_file(Path(__file__)), "finished_utc": rr.utc_stamp()}
    (out / "label_manifest.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({"labels": rr.repo_rel(out), "split": args.split, "n": len(lab)}))
    return 0


# ====================================================================== cache
def _test_writer_class():
    """``ArrayCacheWriter`` without the step-2 test refusal (the guard call precedes it)."""
    from xraybench import feature_cache_2b as fc

    class TestArrayCacheWriter(fc.ArrayCacheWriter):
        def __init__(self, directory, study_ids, subject_ids, *, shapes, config):
            if config.get("split") != "test":
                raise fc.FeatureCacheError("TestArrayCacheWriter is for the test split only")
            cfg = dict(config, split="__test__")          # passes the parent's step-2 refusal ...
            super().__init__(directory, study_ids, subject_ids, shapes=shapes, config=cfg)
            self.meta["config"]["split"] = "test"          # ... and records the true split
            (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))

    return TestArrayCacheWriter


def cmd_cache(args) -> int:
    import torch
    from torch.utils.data import DataLoader, Subset

    from xraybench import encoders_2b as enc
    from xraybench import feature_cache_2b as fc

    check_access_args(args)
    CF = load_script("exp2b_cache_features")
    if args.compute_precision is None:
        args.compute_precision = "fp32" if args.encoder == "c2comp" else "fp16"
    c2 = None
    if args.encoder == "c2comp":
        rec = json.loads((Path(args.c2comp_run) / "run_record.json").read_text())
        if not rec.get("finished_utc") or rec.get("variant") != "C2-comp":
            raise WorkerError(f"{args.c2comp_run} is not a finished C2-comp run")
        ck = _abs(rec["checkpoint"]["path"])
        c2 = {"run_id": rec["run_id"], "path": str(ck), "sha256": rec["checkpoint"]["sha256"]}
        if args.expect_checkpoint_sha256 and c2["sha256"] != args.expect_checkpoint_sha256:
            raise WorkerError("C2-comp checkpoint differs from the frozen one")
    frame, rows, manifest_sha = split_frame(args, args.split)
    if args.limit is not None:
        if args.split == "test":
            raise WorkerError("--limit is for the val preflight only")
        rows = rows.iloc[: args.limit].reset_index(drop=True)
    source = args.encoder
    ttag = fc.transform_tag_for(source, c2["sha256"] if c2 else None)
    tag = fc.cache_tag(manifest_sha, ttag, "fp16")
    root = Path(args.cache_root) if args.cache_root else (TEST_CACHE_ROOT_2B if args.split == "test" else None)
    if root is None:
        raise WorkerError("--cache-root is required for a val preflight cache (never the step-2 cache root)")
    directory = fc.split_dir(root, tag, args.split, None)
    config = {"split": args.split, "subset": None, "subset_sha256": None, "source": source, "transform_tag": ttag,
              "precision": "fp16", "compute_precision": args.compute_precision, "manifest_sha256": manifest_sha,
              "format_version": fc.CACHE_FORMAT_VERSION, "what": fc.SOURCES[source]["what"]}
    if source == "raddino":
        config.update({"weights_sha256": enc.RADDINO_SHA256["model.safetensors"], "revision": enc.RADDINO_REVISION,
                       "processor": enc.raddino_processor_record(args.raddino_dir), "pool_grid": enc.POOL_GRID})
    else:
        config.update({"checkpoint_sha256": c2["sha256"], "c2comp_run_id": c2["run_id"], "image_size": 224})
    encoder = CF.build_encoder(args, c2)                    # weights loaded and hash-verified first
    access = guard(args, analysis="feature_cache", model_id=source, inputs_sha256=(c2 or {}).get("sha256", "")
                   or enc.RADDINO_SHA256["model.safetensors"])
    W = _test_writer_class() if args.split == "test" else fc.ArrayCacheWriter
    writer = W(directory, rows["study_id"].astype(str).tolist(), rows["subject_id"].astype(str).tolist(),
               shapes={source: fc.source_shape(source)}, config=config)
    pending = writer.pending_rows()
    if source == "c2comp":
        from xraybench.data import LockedCohortDataset

        ds = LockedCohortDataset(args.split, image_size=224, normalize=False, manifest_path=args.manifest,
                                 image_root=args.image_root, expected_sha256=args.manifest_sha256,
                                 subset_study_ids=rows["study_id"].astype(str).tolist(),
                                 allow_test=args.split == "test")
        if [str(s) for s in ds.study_ids] != rows["study_id"].astype(str).tolist():
            raise WorkerError("dataset order differs from the cache index")
        loader = DataLoader(Subset(ds, list(map(int, pending))), batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers)
    else:
        ds = CF.PathImages(rows["relative_image_path"].tolist(), pending, args.image_root, source, args.raddino_dir)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    stats = CF.build_cache(writer, loader, encoder, source, c2comp=source == "c2comp")
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        stats["peak_vram"] = rr.peak_vram()
    meta = writer.finalize({"finished_utc": rr.utc_stamp(), "test_access_id": access, "last_run_stats": stats,
                            "code": CF.code_hashes() | {"scripts/exp2b_test_workers.py": rr.sha256_file(Path(__file__))},
                            "encoder": getattr(encoder, "info", None), "device": args.device,
                            "batch_size": args.batch_size, "torch": torch.__version__})
    rec = {"finished_utc": meta["finished_utc"], "complete": True, "dir": rr.repo_rel(directory),
           "test_access_id": access, "rows": meta["rows"], "sha256": meta["sha256"], "peak_vram": stats.get("peak_vram")}
    if args.record:
        rr.write_record(Path(args.record), rec)
    print(json.dumps({"cache": rr.repo_rel(directory), "split": args.split, "rows": meta["rows"]}))
    return 0


# ====================================================================== generate
class _Proxy:
    """Module proxy: overrides some attributes, delegates the rest."""

    def __init__(self, base, **over):
        self._base, self._over = base, over

    def __getattr__(self, k):
        return self._over[k] if k in self._over else getattr(self._base, k)


def _split_arg(argv: List[str]) -> str:
    if "--split" not in argv:
        return "val"
    return argv[argv.index("--split") + 1]


def _arg(argv: Sequence[str], flag: str) -> Optional[str]:
    return argv[list(argv).index(flag) + 1] if flag in argv else None


def locate_test_2b(source: str, ids, *, manifest_sha: str, precision: str, cache_root, checkpoint_sha256=None):
    """Complete test cache of a step-2 source holding every needed study (test root only)."""
    from xraybench import feature_cache_2b as fc

    root = Path(cache_root) if cache_root else TEST_CACHE_ROOT_2B
    tag = fc.cache_tag(manifest_sha, fc.transform_tag_for(source, checkpoint_sha256), precision)
    cache = fc.ArrayCache(fc.split_dir(root, tag, "test", None), split="test", allow_test=True,
                          expected_config={"source": source, "manifest_sha256": manifest_sha, "precision": precision})
    missing = sum(1 for s in ids if str(s) not in cache.row_of)
    if missing:
        raise fc.FeatureCacheError(f"{cache.dir}: lacks {missing} needed test studies")
    if cache.shape(source) != fc.source_shape(source):
        raise fc.FeatureCacheError(f"{cache.dir}: shape {cache.shape(source)} != {fc.source_shape(source)}")
    return cache


@contextlib.contextmanager
def exp2b_split_patches(GR, split: str, access_id: Optional[str]):
    """Let ``exp2b_generate_reports.main`` run on ``split`` without editing it.

    * the CLI accepts ``--split <split>``; ``check_split_access`` passes for that split only, and for
      test only once the guard has logged the access;
    * injected labels are read from the label set's ``<split>`` file;
    * the test label set must derive from the training run's label set (checked here, then the
      generator's own "same label set" check sees the test set);
    * feature caches of the test split come from the test roots (``allow_test``)."""
    from xraybench import generator_prompts as gp
    from xraybench import visual_features as vf

    if split == "test" and not access_id:
        raise WorkerError("test generation without a logged access")
    orig_parse, orig_check, orig_load = GR.parse_args, GR.check_split_access, GR.load_trained

    def parse_args(argv=None):
        argv = list(argv or [])
        s = _split_arg(argv)
        if s != split:
            raise WorkerError(f"generator argv split {s!r} != worker split {split!r}")
        if "--split" in argv:
            i = argv.index("--split")
            del argv[i:i + 2]
        ns = orig_parse(argv)
        ns.split = split
        return ns

    def check_split_access(s, allow_test=False):
        if s == split:
            return None
        return orig_check(s, allow_test)

    class SplitLabels(gp.InjectedLabels):
        @classmethod
        def from_labels_dir(cls, labels_dir, kind, *, seed=None):
            return gp.InjectedLabels.from_labels_dir(labels_dir, split if kind == "val" else kind, seed=seed)

    def load_trained(args):
        model, variant, seed, info, rec = orig_load(args)
        tr = dict(rec.get("injected_labels") or {})
        if split == "test" and args.labels_dir is not None and tr.get("labels_dir"):
            m = json.loads((Path(args.labels_dir) / "label_manifest.json").read_text())
            if (m.get("derived_from") or {}).get("labels_dir") != tr["labels_dir"]:
                raise WorkerError("the test label set does not derive from the training run's label set")
            tr["labels_dir"] = rr.repo_rel(args.labels_dir)
            rec = dict(rec, injected_labels=tr)
        return model, variant, seed, info, rec

    def open_caches(args, variant, s, ids, manifest_sha, c2comp_sha=None):
        if s != "test":
            return orig_t2.open_caches(args, variant, s, ids, manifest_sha, c2comp_sha)
        caches = {}
        for src in variant.sources:
            if src == "qformer":
                caches[src] = vf.locate_cache("test", "qformer", ids, manifest_sha=manifest_sha, transform=args.transform,
                                              precision=args.feature_precision, cache_root=args.cache_root,
                                              subset_names=(None,), allow_test=True)
            else:
                caches[src] = locate_test_2b(src, ids, manifest_sha=manifest_sha, precision=args.feature_precision,
                                             cache_root=args.cache_root_2b, checkpoint_sha256=c2comp_sha)
        return caches

    orig_t2, orig_gp = GR.t2, GR.gp
    with contextlib.ExitStack() as st:
        st.enter_context(mock.patch.object(GR, "parse_args", parse_args))
        st.enter_context(mock.patch.object(GR, "check_split_access", check_split_access))
        st.enter_context(mock.patch.object(GR, "load_trained", load_trained))
        st.enter_context(mock.patch.object(GR, "gp", _Proxy(orig_gp, InjectedLabels=SplitLabels)))
        st.enter_context(mock.patch.object(GR, "t2", _Proxy(orig_t2, open_caches=open_caches)))
        yield


def _verify_generation_inputs(args, gen_argv: List[str]) -> Dict[str, str]:
    run_dir = _abs(_arg(gen_argv, "--run-dir"))
    ck = _arg(gen_argv, "--checkpoint")
    rec = json.loads((run_dir / "run_record.json").read_text())
    cks = {c["tag"]: c for c in rec.get("checkpoints", [])}
    if ck not in cks:
        raise WorkerError(f"checkpoint {ck!r} not in {sorted(cks)}")
    sha = rr.sha256_file(_abs(cks[ck]["path"]))
    if sha != cks[ck]["sha256"]:
        raise WorkerError("checkpoint file differs from its run record")
    if args.expect_checkpoint_sha256 and sha != args.expect_checkpoint_sha256:
        raise WorkerError("checkpoint differs from the frozen sha256")
    out = {"checkpoint_sha256": sha}
    lab = _arg(gen_argv, "--labels-dir")
    if lab:
        m = json.loads((_abs(lab) / "label_manifest.json").read_text())
        entry = (m.get("files") or {}).get(args.split)
        if not entry or rr.sha256_file(_abs(lab) / entry["path"]) != entry["sha256"]:
            raise WorkerError(f"label set {lab} has no verified {args.split!r} file")
        out["labels_sha256"] = entry["sha256"]
        if args.split == "test":
            tr = (rec.get("injected_labels") or {}).get("labels_dir")
            if tr and (m.get("derived_from") or {}).get("labels_dir") != tr:
                raise WorkerError("the test label set does not derive from the training run's label set")
    return out


def cmd_generate(args, gen_argv: List[str]) -> int:
    check_access_args(args)
    if _split_arg(gen_argv) != args.split:
        raise WorkerError("generator --split differs from the worker --split")
    if args.split == "test" and "--full-split" not in gen_argv:
        raise WorkerError("test generation is on the full test split (--full-split)")
    if "--smoke" in gen_argv and args.split == "test" and not args.allow_smoke:
        raise WorkerError("no smoke settings on test")
    if "--test-run" in gen_argv or "--reason" in gen_argv:
        raise WorkerError("pass --test-run / --reason to the worker, not to the generator")
    ins = _verify_generation_inputs(args, gen_argv)
    access = guard(args, analysis="generation", model_id=args.model_id, seeds=[args.seed],
                   inputs_sha256=ins["checkpoint_sha256"])
    if args.engine == "exp2":
        GR = load_script("generate_reports")
        argv = list(gen_argv) + (["--test-run", "--reason", args.reason] if args.split == "test" else [])

        def log_access(_args, _model_id, _seed, inputs_sha256=""):
            return access                                    # the worker's guard row is the only access

        with mock.patch.object(GR, "_log_test_access", log_access):
            rc = GR.main(argv)
    else:
        GR = load_script("exp2b_generate_reports")
        with exp2b_split_patches(GR, args.split, access):
            rc = GR.main(list(gen_argv))
    if rc != 0:
        return rc
    out_dir, name = _abs(_arg(gen_argv, "--out-dir")), _arg(gen_argv, "--name")
    rec_path = out_dir / f"{name}.json"
    rec = json.loads(rec_path.read_text())
    rec.update({"experiment": EXPERIMENT, "test_access_id": access,
                "test_run_worker": {"engine": args.engine, "model_id": args.model_id, "split": args.split,
                                    "worker_sha256": rr.sha256_file(Path(__file__)), **ins}})
    rr.write_record(rec_path, rec)
    print(json.dumps({"generation": rr.repo_rel(out_dir / f"{name}.csv"), "split": args.split,
                      "n": (rec.get("aggregates") or {}).get("n")}))
    return 0


# ====================================================================== K-RAD
def cmd_krad_predict(args) -> int:
    import torch

    from xraybench import feature_cache_2b as fc

    check_access_args(args)
    CA = load_script("exp2b_classifier_arm")
    run_dir = Path(args.run_dir)
    rec = json.loads((run_dir / "run_record.json").read_text())
    if rec.get("arm") != "K-RAD" or not rec.get("finished_utc"):
        raise WorkerError(f"{run_dir} is not a finished K-RAD run")
    if rec.get("smoke") and not args.allow_smoke:
        raise WorkerError("smoke K-RAD run")
    head = run_dir / "head.pt"
    sha = rr.sha256_file(head)
    if sha != (rec.get("head") or {}).get("sha256") or (args.expect_head_sha256 and sha != args.expect_head_sha256):
        raise WorkerError("head.pt differs from its run record / the frozen sha256")
    seed = int(rec["seed"])
    payload = torch.load(head, map_location="cpu", weights_only=True)
    model = CA.TokenMeanClassifier(CA.HEAD_ARMS["K-RAD"], seed=seed, hidden=int(rec["recipe"]["hidden"]),
                                   dropout=float(rec["recipe"]["dropout"]))
    model.load_state_dict(payload["state"])
    frame, rows, manifest_sha = split_frame(args, args.split)
    ids, subj = rows["study_id"].astype(str).tolist(), rows["subject_id"].astype(str).tolist()
    access = guard(args, analysis="cls_inference", model_id="K-RAD", seeds=[seed], inputs_sha256=sha)
    if args.split == "test":
        cache = locate_test_2b("raddino", ids, manifest_sha=manifest_sha, precision="fp16", cache_root=args.cache_root)
    else:
        cache = fc.locate("val", "raddino", ids, manifest_sha=manifest_sha, precision="fp16", cache_root=args.cache_root)
    device = torch.device(args.device)
    model.to(device)
    P = CA.predict(model, CA.MultiCache({"raddino": cache}, ids), device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    psha = rr.write_prob_predictions(out, ids, subj, args.split, P, "K-RAD", seed)
    rr.write_record(Path(str(out) + ".json"), {
        "experiment": EXPERIMENT, "model_id": "K-RAD", "seed": seed, "split": args.split, "run_dir": rr.repo_rel(run_dir),
        "head_sha256": sha, "features": cache.describe(), "n_studies": len(ids), "test_access_id": access,
        "output": {"path": rr.repo_rel(out), "sha256": psha}, "worker_sha256": rr.sha256_file(Path(__file__)),
        "finished_utc": rr.utc_stamp()})
    print(json.dumps({"predictions": rr.repo_rel(out), "split": args.split, "n": len(ids)}))
    return 0


# ====================================================================== ensembles
def read_predictions(paths: Sequence[Path], split: str) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype={"study_id": str, "subject_id": str}) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    need = ("study_id", "subject_id", "split", "model_id", "seed", *PROB_COLUMNS)
    if any(c not in df.columns for c in need):
        raise WorkerError("prediction file lacks harness columns")
    if set(df["split"].astype(str)) != {split}:
        raise WorkerError(f"prediction files must hold split={split!r} rows only")
    if df.duplicated(["seed", "study_id"]).any():
        raise WorkerError("duplicate (seed, study_id) rows")
    return df


def logit_mean(prob_list: Sequence[np.ndarray]) -> np.ndarray:
    z = [np.log(np.clip(p, LOGIT_CLIP, 1 - LOGIT_CLIP)) - np.log1p(-np.clip(p, LOGIT_CLIP, 1 - LOGIT_CLIP))
         for p in prob_list]
    return 1.0 / (1.0 + np.exp(-np.mean(z, axis=0)))


def cmd_ensemble(args) -> int:
    check_access_args(args)
    members = K_ENSEMBLES[args.name]
    paths: Dict[str, List[Path]] = {}
    for item in args.member:
        name, _, p = item.partition("=")
        paths[name] = [Path(x) for x in p.split(",") if x]
    if sorted(paths) != sorted(members):
        raise WorkerError(f"{args.name} members are fixed to {members}; got {sorted(paths)}")
    shas = {m: [rr.sha256_file(p) for p in ps] for m, ps in paths.items()}
    access = guard(args, analysis="cls_inference", model_id=args.name, inputs_sha256=rr.sha256_file(Path(__file__)))
    dfs = {m: read_predictions(paths[m], args.split) for m in members}
    seeds = {m: sorted(int(s) for s in d["seed"].unique()) for m, d in dfs.items()}
    if len({tuple(v) for v in seeds.values()}) != 1:
        raise WorkerError(f"members have different seeds: {seeds}")
    ids = sorted(dfs[members[0]]["study_id"].unique().tolist())
    for m, d in dfs.items():
        if set(d["study_id"]) != set(ids):
            raise WorkerError(f"{m}: different study set")
    subj = dfs[members[0]].drop_duplicates("study_id").set_index("study_id").loc[ids, "subject_id"].tolist()
    parts = []
    for s in seeds[members[0]]:
        mats = [d[d["seed"] == s].set_index("study_id").loc[ids, list(PROB_COLUMNS)].to_numpy(dtype=np.float64)
                for d in dfs.values()]
        part = pd.DataFrame({"study_id": ids, "subject_id": subj, "split": args.split, "model_id": args.name, "seed": s})
        part[list(PROB_COLUMNS)] = logit_mean(mats)
        parts.append(part)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_csv(out, index=False, float_format="%.6g")
    rr.write_record(Path(str(out) + ".json"), {
        "experiment": EXPERIMENT, "model_id": args.name, "members": list(members), "split": args.split,
        "member_files": {m: [{"path": rr.repo_rel(p), "sha256": h} for p, h in zip(paths[m], shas[m])] for m in members},
        "rule": "per seed s: sigmoid(mean_m logit(clip(p_m,s, 1e-6, 1-1e-6))); equal weights, nothing fitted",
        "seeds": seeds[members[0]], "test_access_id": access, "output": {"path": rr.repo_rel(out), "sha256": rr.sha256_file(out)},
        "finished_utc": rr.utc_stamp()})
    print(json.dumps({"ensemble": args.name, "split": args.split, "seeds": seeds[members[0]]}))
    return 0


# ====================================================================== CLI
def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    gen_argv: List[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, gen_argv = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q, manifest=True):
        add_access_args(q)
        if manifest:
            q.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
            q.add_argument("--manifest-sha256", default=None, help="tests only")

    lab = sub.add_parser("c2lab-labels")
    common(lab)
    lab.add_argument("--c2-run", type=Path, required=True)
    lab.add_argument("--predictions", type=Path, required=True)
    lab.add_argument("--expect-predictions-sha256", default=None)
    lab.add_argument("--step1-labels-dir", type=Path, required=True)
    lab.add_argument("--seed", type=int, default=SEED)
    lab.add_argument("--out-dir", type=Path, required=True)

    ca = sub.add_parser("cache")
    common(ca)
    ca.add_argument("--encoder", required=True, choices=("raddino", "c2comp"))
    ca.add_argument("--c2comp-run", type=Path, default=None)
    ca.add_argument("--expect-checkpoint-sha256", default=None)
    ca.add_argument("--cache-root", type=Path, default=None)
    ca.add_argument("--limit", type=int, default=None, help="val preflight only")
    ca.add_argument("--record", type=Path, default=None)
    ca.add_argument("--raddino-dir", type=Path, default=None)
    ca.add_argument("--compute-precision", default=None, choices=("fp16", "bf16", "fp32"))
    ca.add_argument("--device", default="cuda")
    ca.add_argument("--batch-size", type=int, default=64)
    ca.add_argument("--workers", type=int, default=8)
    ca.add_argument("--image-root", type=Path, default=None)
    ca.add_argument("--no-verify-weights", action="store_true", help="tests only")

    ge = sub.add_parser("generate", help="generator argv after '--'")
    common(ge, manifest=False)
    ge.add_argument("--engine", required=True, choices=("exp2", "exp2b"))
    ge.add_argument("--model-id", required=True)
    ge.add_argument("--seed", type=int, default=SEED)
    ge.add_argument("--expect-checkpoint-sha256", default=None)
    ge.add_argument("--allow-smoke", action="store_true", help="CPU tests only (tiny synthetic checkpoints)")

    kr = sub.add_parser("krad-predict")
    common(kr)
    kr.add_argument("--run-dir", type=Path, required=True)
    kr.add_argument("--expect-head-sha256", default=None)
    kr.add_argument("--cache-root", type=Path, default=None)
    kr.add_argument("--out", type=Path, required=True)
    kr.add_argument("--device", default="cpu")
    kr.add_argument("--allow-smoke", action="store_true", help="tests only")

    en = sub.add_parser("ensemble")
    common(en, manifest=False)
    en.add_argument("--name", required=True, choices=tuple(K_ENSEMBLES))
    en.add_argument("--member", action="append", required=True, help="NAME=path[,path...]")
    en.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "cache":
        from xraybench import encoders_2b as enc
        from xraybench.data import DEFAULT_IMAGE_ROOT

        args.raddino_dir = args.raddino_dir or enc.RADDINO_DIR
        args.image_root = args.image_root or DEFAULT_IMAGE_ROOT
    if args.cmd != "generate" and gen_argv:
        raise WorkerError("'--' generator argv is for the generate subcommand only")
    return args, gen_argv


def main(argv=None) -> int:
    args, gen_argv = parse_args(argv)
    if args.cmd == "generate":
        return cmd_generate(args, gen_argv)
    return {"c2lab-labels": cmd_c2lab_labels, "cache": cmd_cache, "krad-predict": cmd_krad_predict,
            "ensemble": cmd_ensemble}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
