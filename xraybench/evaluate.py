"""Evaluation driver: prediction files -> metrics + cluster-bootstrap CIs (frozen protocol).

CLI: ``python3 scripts/evaluate_predictions.py {evaluate,compare,mdd,chexbert-label,radgraph-score,green-score} ...``
(CPU only, except the labelling/scoring subcommands: ``chexbert-label`` (GPU or CPU, xraygpt env),
``radgraph-score`` / ``radgraph-annotate`` (CPU or GPU, xrb-radgraph venv), ``green-score`` (GPU, xrb-llm env).)

Prediction file format (CSV, CSV.GZ or Parquet; one row per study per seed)
---------------------------------------------------------------------------
Required:
  ``study_id`` (int, manifest key), ``split`` (train/val/test; one split per file),
  ``model_id`` (str; one model per file), ``seed`` (int training seed; one model may carry
  several seeds, e.g. 20261015/16/17).
Classification (optional block, all 14 or none):
  ``prob_<key>`` for the 14 labels of ``xraybench.LABELS`` (keys ``atelectasis`` ...
  ``support_devices``), probabilities in [0, 1] (apply the sigmoid before writing).
Generation (optional): ``generated_report`` (text) or ``generated_report_path`` (path to
  a local .txt per study). Text never leaves the machine and is read only by the
  ``chexbert-label`` subcommand, which writes a *label file* (no text):
  ``study_id, model_id, seed, chexbert_<key>`` with raw CheXbert codes 0-3 in ``LABELS``
  order. Reference label files (CheXbert of the manifest ``target_original`` column, or of
  ``report_target`` for the sensitivity reference) have ``study_id, chexbert_<key>``.
Per-study report scores (optional; written by ``radgraph-score`` / ``green-score``, no text):
  ``study_id, split, model_id, seed`` + ``radgraph_f1_simple, radgraph_f1_partial,
  radgraph_f1_complete, radgraph_model, radgraph_reference`` (``--radgraph-scores``) or
  ``green, green_matched, green_sig_total, green_insig_total, green_sig_<a..f>,
  green_insig_<a..f>, green_has_matched_section, green_precision, green_revision,
  green_reference`` (``--green-scores``). They are bootstrapped on the same draws as the
  CheXbert F1 (metric keys ``radgraph_f1`` = partial reward (primary RadGraph variant),
  ``radgraph_f1_simple``, ``radgraph_f1_complete``, ``green``, ``green_matched``,
  ``green_sig_total``, ``green_insig_total``) and must cover the same seeds.
Other columns (e.g. ``subject_id``, logits) are ignored. ``subject_id`` and reference
labels always come from the locked manifest, never from the prediction file.

Rules enforced
--------------
- Locked manifest SHA-256 must equal the frozen value (protocol 1).
- Every study of the evaluated population (the split, restricted by an optional
  ``--study-list`` and optional ``--where`` subgroup filters) must be present exactly once
  per seed; no other-split rows (same-split rows outside the population are ignored).
- Study-list filter (PROTOCOL_AMENDMENTS P6(7)): ``--study-list <csv>`` (column
  ``study_id``) restricts the population to the listed studies. The CSV's SHA-256 must
  match its basename's entry in ``--study-list-checksums`` (default
  ``experiments/experiment2/subsets/checksums.sha256``); an unlisted file, a mismatch, or
  any listed study absent from the evaluated split is refused. The list path and SHA-256
  are recorded in the results JSON (``population.study_list``) and the runs.jsonl record
  (``data.study_list``). Thresholds/calibration are still fit on the full val split.
- Test-access guard: ``--split test`` is refused unless ``--test-run --reason "..."`` is
  given; every allowed test access is appended to ``experiments/test_access_log.csv``
  (timestamp, experiment, model, seeds, reason, git commit, config hash; no data).
- Thresholds (F1-optimal, lowest on ties; Youden as sensitivity) and calibration maps are
  fit on VAL per seed and frozen in a params JSON; a test evaluation must use a frozen
  params file (``--params``) or the val predictions (``--val-predictions``).
- Outputs: a results JSON (aggregate metrics + CIs only) and one record appended to
  ``results/<experiment>/runs.jsonl`` (protocol 8).
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import (BOOTSTRAP_SEED, CHEXBERT_COLUMNS, CHEXBERT_WEIGHTS_SHA256, LABEL_COLUMNS, LABELS,
               LOCKED_MANIFEST, LOCKED_MANIFEST_SHA256, N_BOOTSTRAP, PRIMARY_LABELS, PROB_COLUMNS,
               PROTOCOL_PATH, PROTOCOL_SHA256, RAW_LABEL_COLUMNS, REPO_ROOT, RESULTS_DIR, SPLITS,
               TEST_ACCESS_LOG, __version__)
from . import green_scorer as GRS
from . import metrics as M
from . import radgraph_scorer as RGS
from . import report_metrics as R
from . import stats as S

MANIFEST_COLUMNS = (["subject_id", "study_id", "split", "split_source", "view_position",
                     "study_has_lateral", "report_target_source"]
                    + list(LABEL_COLUMNS) + list(RAW_LABEL_COLUMNS))

PRIMARY_ENDPOINT = "macro_auroc_9"
PRIMARY_REPORT_ENDPOINT = "chexbert_micro_f1_14"
HOLM_FAMILIES_CLASSIFICATION = {
    "per_label_auroc_9": [f"auroc/{n}" for n in PRIMARY_LABELS],
    "per_label_auroc_14": [f"auroc/{n}" for n in LABELS],
    "secondary_metrics": ["macro_auroc_14", "macro_auprc_9", "macro_auprc_14", "macro_f1_9", "macro_ece_9"],
}
# DESIGN.md section 3: P-rep secondary family = CheXbert macro-F1-14, micro/macro-F1-5,
# RadGraph F1 (partial) and GREEN; a metric enters only when its scores were provided.
HOLM_FAMILIES_REPORT = {
    "secondary_metrics": ["chexbert_macro_f1_14", "chexbert_micro_f1_5", "chexbert_macro_f1_5", "radgraph_f1",
                          "green"],
    "per_label_chexbert_f1_14": [f"chexbert_f1/{n}" for n in LABELS],
}
RUN_CONFIG_EXPECTED = ("checkpoint_path", "checkpoint_sha256", "base_model", "seed", "dataloader_seed",
                       "hardware", "precision", "train_batch_size", "inference_batch_size",
                       "image_preprocessing")


class TestAccessError(PermissionError):
    """Raised when the test split is requested without an explicit, reasoned test run."""

    __test__ = False  # not a pytest test class


class PredictionError(ValueError):
    pass


class StudyListError(PredictionError):
    """A study-ID list failed its checksum or does not fit the evaluated split."""


DEFAULT_STUDY_LIST_CHECKSUMS = REPO_ROOT / "experiments" / "experiment2" / "subsets" / "checksums.sha256"


# ----------------------------------------------------------------------- utils
def sha256_file(path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def git_state(repo: Path = REPO_ROOT) -> Dict[str, object]:
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"git_commit": commit, "git_dirty": dirty}


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def host_hardware() -> Dict[str, object]:
    return {"host": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
            "cpu_count": os.cpu_count(), "numpy": np.__version__, "pandas": pd.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "device": "cpu"}


def harness_hashes() -> Dict[str, str]:
    files = [Path(__file__).parent / f for f in ("__init__.py", "metrics.py", "stats.py", "report_metrics.py",
                                                 "evaluate.py", "radgraph_scorer.py", "green_scorer.py",
                                                 "exp2_analysis.py")]
    files.append(REPO_ROOT / "scripts" / "evaluate_predictions.py")
    return {str(f.relative_to(REPO_ROOT)): sha256_file(f) for f in files if f.exists()}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if f != f else f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(obj), indent=1, sort_keys=False))
    tmp.replace(path)


def append_jsonl(path: Path, record) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(_jsonable(record), sort_keys=True) + "\n")


# ------------------------------------------------------------- test-access guard
TEST_LOG_FIELDS = ("access_id", "timestamp_utc", "experiment", "analysis", "model_id", "seeds", "split",
                   "reason", "git_commit", "git_dirty", "config_hash", "inputs_sha256")


def guard_split_access(split: str, test_run: bool = False, reason: Optional[str] = None, *,
                       model_id: str = "", experiment: str = "", analysis: str = "evaluate",
                       seeds: Sequence[int] = (), config_hash: str = "", inputs_sha256: str = "",
                       log_path: Path = TEST_ACCESS_LOG) -> Optional[str]:
    """Refuse ``split == 'test'`` unless ``test_run`` and a non-empty ``reason`` are given.

    On an allowed test access, append one metadata row to ``log_path`` and return its
    access id. Non-test splits return None and log nothing."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split != "test":
        return None
    if not test_run:
        raise TestAccessError("split='test' refused: pass --test-run --reason '<purpose>' (protocol 3: test "
                              "is evaluated once per primary analysis and every access is logged)")
    if not reason or not str(reason).strip():
        raise TestAccessError("split='test' refused: --reason must state the purpose of this test access")
    access_id = uuid.uuid4().hex
    row = {"access_id": access_id, "timestamp_utc": utc_now(), "experiment": experiment, "analysis": analysis,
           "model_id": model_id, "seeds": ";".join(str(s) for s in seeds), "split": split,
           "reason": " ".join(str(reason).split()), **git_state(),
           "config_hash": config_hash, "inputs_sha256": inputs_sha256}
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new = not log_path.exists() or log_path.stat().st_size == 0
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(TEST_LOG_FIELDS))
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in TEST_LOG_FIELDS})
    return access_id


def count_test_accesses(log_path: Path = TEST_ACCESS_LOG, experiment: Optional[str] = None) -> int:
    log_path = Path(log_path)
    if not log_path.exists() or log_path.stat().st_size == 0:
        return 0
    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    return sum(1 for r in rows if experiment is None or r.get("experiment") == experiment)


# -------------------------------------------------------------------- loading
def load_manifest(path: Path = LOCKED_MANIFEST, expected_sha256: Optional[str] = LOCKED_MANIFEST_SHA256
                  ) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Locked manifest, non-text columns only, with SHA-256 verification."""
    path = Path(path)
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise RuntimeError(f"manifest sha256 {digest} != frozen {expected_sha256}")
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in MANIFEST_COLUMNS if c in header]
    df = pd.read_csv(path, usecols=cols)
    if not df["study_id"].is_unique:
        raise RuntimeError("manifest study_id not unique")
    info = {"manifest_path": str(path), "manifest_sha256": digest, "manifest_sha256_expected": expected_sha256,
            "manifest_verified": expected_sha256 is not None and digest == expected_sha256}
    return df, info


def _checksum_for(checksums_path, name: str) -> Optional[str]:
    """SHA-256 listed for ``name`` (basename) in a ``sha256sum``-style file."""
    for line in Path(checksums_path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == name:
            return parts[0]
    return None


def load_study_list(path, *, checksums_path=DEFAULT_STUDY_LIST_CHECKSUMS, expected_sha256: Optional[str] = None
                    ) -> Tuple[np.ndarray, Dict[str, object]]:
    """Read the ``study_id`` column of a frozen subset CSV after verifying its SHA-256.

    Same rules as :func:`xraybench.data.load_study_list` (which is not imported here so that
    the evaluation harness stays torch-free): the expected hash is ``expected_sha256`` or the
    entry for the file's basename in ``checksums_path``; unlisted files, mismatches, blank,
    non-integer or duplicate IDs and empty lists are refused. Returns (int64 study_ids in
    file order, info with path / sha256 / checksums path / count)."""
    path = Path(path)
    if expected_sha256 is None:
        if checksums_path is None:
            raise StudyListError("a study list needs a checksums file or an expected SHA-256")
        expected_sha256 = _checksum_for(checksums_path, path.name)
        if expected_sha256 is None:
            raise StudyListError(f"study list {path.name} is not listed in {checksums_path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise StudyListError(f"study list SHA-256 mismatch for {path.name}: expected {expected_sha256[:16]}..., "
                             f"got {actual[:16]}...")
    raw = pd.read_csv(path, usecols=["study_id"], dtype={"study_id": "string"})["study_id"].str.strip()
    if raw.isna().any() or (raw == "").any():
        raise StudyListError(f"{path.name}: blank study_id")
    if not raw.str.fullmatch(r"\d+").all():
        raise StudyListError(f"{path.name}: non-integer study_id")
    ids = raw.astype("int64").to_numpy()
    if len(ids) == 0:
        raise StudyListError(f"{path.name}: empty study list")
    if pd.Index(ids).duplicated().any():
        raise StudyListError(f"{path.name}: duplicate study_id rows")
    info = {"path": str(path), "sha256": actual,
            "checksums_path": str(checksums_path) if checksums_path is not None else None,
            "n_listed": int(len(ids))}
    return ids, info


def read_table(path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def select_population(manifest: pd.DataFrame, split: str, where: Sequence[str] = (),
                      exclude_all_blank: bool = False, study_ids: Optional[Sequence[int]] = None
                      ) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Manifest rows of ``split`` (sorted by study_id), optionally restricted to
    ``study_ids`` (a frozen study list; every listed study must be in ``split``), then
    optional subgroup filters ``col=v1,v2`` (string match) and S2(a) all-blank exclusion."""
    pop = manifest[manifest["split"] == split]
    if study_ids is not None:
        wanted = np.asarray(study_ids, dtype=np.int64)
        if pd.Index(wanted).duplicated().any():
            raise StudyListError("duplicate study_id in the study list")
        present = np.isin(wanted, pop["study_id"].to_numpy())
        if not present.all():
            raise StudyListError(f"{int((~present).sum())} of {len(wanted)} listed studies are not in split "
                                 f"{split!r}")
        pop = pop[pop["study_id"].isin(wanted)]
    applied = []
    for cond in where or ():
        col, _, vals = cond.partition("=")
        if col not in pop.columns or not vals:
            raise ValueError(f"bad --where {cond!r}")
        allowed = [v.strip() for v in vals.split(",")]
        pop = pop[pop[col].astype(str).isin(allowed)]
        applied.append({"column": col, "values": allowed})
    if exclude_all_blank:
        raw = pop[list(RAW_LABEL_COLUMNS)]
        pop = pop[~raw.isna().all(axis=1)]
    pop = pop.sort_values("study_id", kind="mergesort").reset_index(drop=True)
    if len(pop) == 0:
        raise ValueError("empty population")
    return pop, {"split": split, "where": applied, "exclude_all_blank": bool(exclude_all_blank),
                 "study_list_applied": study_ids is not None,
                 "n_studies": int(len(pop)), "n_patients": int(pop["subject_id"].nunique())}


def reference_labels(pop: pd.DataFrame, policy: str = "u_zero") -> np.ndarray:
    """(N, 14) binary reference: U-Zero = manifest label_* ; U-Ones from raw_label_* (-1 -> 1)."""
    if policy == "u_zero":
        return pop[list(LABEL_COLUMNS)].to_numpy().astype(np.int8)
    if policy == "u_ones":
        raw = pop[list(RAW_LABEL_COLUMNS)].to_numpy(dtype=np.float64)
        return np.isin(raw, (1.0, -1.0)).astype(np.int8)
    raise ValueError(f"unknown reference policy {policy!r}")


def _single(df: pd.DataFrame, col: str, what: str):
    vals = df[col].dropna().unique()
    if len(vals) != 1:
        raise PredictionError(f"{what}: expected exactly one {col}, found {len(vals)}")
    return vals[0]


def align_per_seed(df: pd.DataFrame, pop: pd.DataFrame, split: str, value_cols: Sequence[str],
                   what: str, manifest: Optional[pd.DataFrame] = None
                   ) -> Tuple[str, Dict[int, np.ndarray], Dict[str, object]]:
    """Validate a per-study, per-seed table and return {seed: (N, k) array} in ``pop`` order.

    Rows outside ``pop`` (same split, excluded by a subgroup filter) are ignored; every
    study of ``pop`` must be present exactly once per seed."""
    missing_cols = [c for c in ("study_id", "model_id", "seed", *value_cols) if c not in df.columns]
    if missing_cols:
        raise PredictionError(f"{what}: missing columns {missing_cols[:5]}")
    if "split" in df.columns:
        splits = set(df["split"].astype(str).unique())
        if splits != {split}:
            raise PredictionError(f"{what}: file must contain only split={split!r} rows, found {sorted(splits)}")
    model_id = str(_single(df, "model_id", what))
    if manifest is not None:
        known = manifest.set_index("study_id")["split"]
        sid = df["study_id"].to_numpy()
        in_manifest = np.isin(sid, known.index.to_numpy())
        if not in_manifest.all():
            raise PredictionError(f"{what}: {int((~in_manifest).sum())} study_ids not in the locked manifest")
        wrong = (known.loc[sid].to_numpy() != split)
        if wrong.any():
            raise PredictionError(f"{what}: {int(wrong.sum())} studies belong to another split in the manifest")
    out: Dict[int, np.ndarray] = {}
    coverage = {}
    pop_ids = pop["study_id"].to_numpy()
    for seed, g in df.groupby("seed", sort=True):
        if g["study_id"].duplicated().any():
            raise PredictionError(f"{what}: duplicate study_id rows for seed {seed}")
        g = g.set_index("study_id")
        present = np.isin(pop_ids, g.index.to_numpy())
        n_missing = int((~present).sum())
        if n_missing:
            raise PredictionError(f"{what}: seed {seed} lacks {n_missing} of {len(pop_ids)} studies of the population")
        vals = g.loc[pop_ids, list(value_cols)].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise PredictionError(f"{what}: non-finite values for seed {seed}")
        out[int(seed)] = vals
        coverage[str(int(seed))] = {"n_rows": int(len(g)), "n_used": int(len(pop_ids))}
    return model_id, out, coverage


def load_classification_predictions(path, pop, split, manifest=None):
    df = read_table(path)
    model_id, per_seed, cov = align_per_seed(df, pop, split, PROB_COLUMNS, f"predictions {Path(path).name}",
                                             manifest)
    for seed, P in per_seed.items():
        if ((P < 0) | (P > 1)).any():
            raise PredictionError(f"prob_* must be probabilities in [0, 1] (seed {seed})")
    return model_id, per_seed, cov


def load_label_file(path, pop, split, manifest=None, per_seed: bool = True):
    """CheXbert label file -> (model_id, {seed: codes}) or codes (reference, per_seed=False)."""
    df = read_table(path)
    if per_seed:
        model_id, out, cov = align_per_seed(df, pop, split, CHEXBERT_COLUMNS, f"labels {Path(path).name}", manifest)
        return model_id, {s: v.astype(np.int8) for s, v in out.items()}, cov
    df = df.copy()
    df["model_id"], df["seed"] = "reference", 0
    _, out, _ = align_per_seed(df.drop(columns=[c for c in ("split",) if c in df.columns]), pop, split,
                               CHEXBERT_COLUMNS, f"reference labels {Path(path).name}", manifest)
    return out[0].astype(np.int8)


SCORE_KINDS = {
    "radgraph": {"value_cols": list(RGS.SCORE_COLUMNS),
                 "metric_names": {f"radgraph_f1_{lvl}": RGS.METRIC_KEYS[lvl] for lvl in RGS.REWARD_LEVELS},
                 "meta_cols": ("radgraph_model", "radgraph_reference")},
    "green": {"value_cols": list(GRS.SCORE_COLUMNS),
              "metric_names": {k: k for k in GRS.METRIC_KEYS},
              "meta_cols": ("green_precision", "green_revision", "green_reference")},
}


def load_score_file(path, pop, split, kind: str, manifest=None):
    """Per-study score file (``radgraph-score`` / ``green-score`` output) ->
    (model_id, {seed: {metric name: (N,) array}}, coverage, meta). ``meta`` holds the
    single-valued provenance columns (scorer model / precision, reference column)."""
    spec = SCORE_KINDS[kind]
    df = read_table(path)
    what = f"{kind} scores {Path(path).name}"
    model_id, per_seed, cov = align_per_seed(df, pop, split, spec["value_cols"], what, manifest)
    meta = {}
    for c in spec["meta_cols"]:
        if c not in df.columns:
            raise PredictionError(f"{what}: missing provenance column {c}")
        meta[c] = str(_single(df, c, what))
    if kind == "radgraph" and meta["radgraph_reference"] != "report_target":
        meta["note"] = "reference is not report_target: sensitivity analysis only (protocol 4.2)"
    if kind == "green" and meta["green_reference"] != "report_target":
        meta["note"] = "reference is not report_target: sensitivity analysis only (protocol 4.2)"
    names = spec["metric_names"]
    out = {}
    for s_, arr in per_seed.items():
        cols = {c: arr[:, j] for j, c in enumerate(spec["value_cols"])}
        out[s_] = {names[c]: cols[c] for c in names}
    return model_id, out, cov, meta


def score_fns_per_seed(score_sets: Sequence[Mapping[int, Mapping[str, np.ndarray]]], seeds: Sequence[int],
                       what: str = "scores") -> Dict[int, list]:
    """{seed: [mean-score fn, ...]} from loaded score files; every file must cover ``seeds``."""
    fns: Dict[int, list] = {int(s_): [] for s_ in seeds}
    for per_seed in score_sets:
        if sorted(per_seed) != sorted(fns):
            raise PredictionError(f"{what}: seeds {sorted(per_seed)} differ from the CheXbert label seeds "
                                  f"{sorted(fns)}")
        for s_, cols in per_seed.items():
            fns[int(s_)].append(R.per_study_mean_fns(cols))
    return fns


def _load_extra_scores(args, pop, manifest, model_id: str, suffix: str = ""):
    """(list of {seed: cols}, {kind: meta}, inputs) for --radgraph-scores[-x] / --green-scores[-x]."""
    sets, metas, inputs = [], {}, {}
    for kind in ("radgraph", "green"):
        path = getattr(args, f"{kind}_scores{suffix}", None)
        if not path:
            continue
        mid, per_seed, cov, meta = load_score_file(path, pop, args.split, kind, manifest)
        if mid != model_id:
            raise PredictionError(f"{kind} scores are for model {mid!r}, not {model_id!r}")
        sets.append(per_seed)
        metas[kind] = {**meta, "coverage": cov, "sha256": sha256_file(path)}
        inputs[path] = metas[kind]["sha256"]
    return sets, metas, inputs


# --------------------------------------------------------------- params (val fit)
def fit_params(Y_val: np.ndarray, P_val_per_seed: Mapping[int, np.ndarray], calibration: str) -> Dict[str, object]:
    """Per seed: calibration map fit on val, then thresholds chosen on calibrated val scores
    (primary) and on uncalibrated val scores (for the uncalibrated table).

    Always fit on the full val split against the primary (U-Zero) reference; subgroup,
    S2 and U-Ones analyses reuse these frozen params (they change the population or the
    reference, not the model's operating point)."""
    out = {"calibration_method": calibration, "fit_split": "val", "labels": list(LABELS), "seeds": {}}
    for seed, P in P_val_per_seed.items():
        cmap = M.fit_calibration(Y_val, P, calibration)
        entry = {"calibration": cmap.to_dict(),
                 "thresholds_uncalibrated": M.choose_thresholds(Y_val, P),
                 "thresholds_calibrated": M.choose_thresholds(Y_val, cmap.apply(P)) if calibration != "none" else None}
        out["seeds"][str(seed)] = entry
    out["sha256"] = sha256_json(out["seeds"])
    return out


def _thr_vector(thr: Mapping[str, Mapping[str, float]], rule: str) -> np.ndarray:
    return np.array([thr[rule][n]["threshold"] for n in LABELS], dtype=np.float64)


# ------------------------------------------------------------------ evaluation
def _variant_fns(Y, P_per_seed, params, variant: str, structures: Optional[Mapping[int, list]] = None):
    """{seed: metric fn} for 'uncalibrated' or 'calibrated' scores. ``structures`` (per seed,
    built on uncalibrated scores) are shared so that both variants rank once per chunk."""
    fns = {}
    for seed, P in P_per_seed.items():
        entry = params["seeds"].get(str(seed))
        if entry is None:
            raise PredictionError(f"no frozen params (thresholds/calibration) for seed {seed}")
        if variant == "calibrated":
            S_ = M.CalibrationMap.from_dict(entry["calibration"]).apply(P)
            thr = entry["thresholds_calibrated"]
        else:
            S_, thr = P, entry["thresholds_uncalibrated"]
        st = structures[seed] if structures is not None else M.make_rank_structures(Y, P)
        fns[seed] = M.classification_metric_fn(Y, S_, _thr_vector(thr, "f1"), _thr_vector(thr, "youden"),
                                               rank_structures=st)
    return fns


def classification_results(Y, subject_ids, P_per_seed, params, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED,
                           boot: Optional[S.PatientBootstrap] = None) -> Dict[str, object]:
    """Seed-averaged metrics with cluster-bootstrap CIs, per-seed points and seed spread.

    Both variants (uncalibrated, calibrated) are scored on the same draws in one pass."""
    boot = boot or S.PatientBootstrap(subject_ids, n_boot, seed)
    variants = ["uncalibrated"] + (["calibrated"] if params["calibration_method"] != "none" else [])
    structures = {s_: M.make_rank_structures(Y, P) for s_, P in P_per_seed.items()}
    per_variant = {v: _variant_fns(Y, P_per_seed, params, v, structures) for v in variants}
    avg = {v: S.seed_average_fn(list(f.values())) for v, f in per_variant.items()}
    reps = S.bootstrap_replicates(avg, boot)
    out: Dict[str, object] = {"variants": variants}
    for v in variants:
        point = S._point(avg[v], len(Y))
        res = {k: S.summarise(point[k], reps[v][k]) for k in point}
        per_seed_pts = {s_: S._point(f, len(Y)) for s_, f in per_variant[v].items()}
        out[v] = {"metrics": res, "seed_spread": S.seed_spread(per_seed_pts) if len(per_seed_pts) > 1 else None,
                  "flagged_drops": sorted(k for k, r in res.items() if r["drop_flag"])}
    rel = {}
    for s_, P in P_per_seed.items():
        entry = params["seeds"][str(s_)]
        Pc = M.CalibrationMap.from_dict(entry["calibration"]).apply(P)
        rel[str(s_)] = {n: M.reliability_table(Y[:, j], Pc[:, j]) for j, n in enumerate(LABELS)}
    out["reliability"] = {"probabilities": "calibrated" if params["calibration_method"] != "none" else "uncalibrated",
                          "per_seed": rel}
    out["ranking_note"] = ("calibration maps are strictly increasing (slope > 0), so AUROC/AUPRC are computed "
                           "from the uncalibrated scores' ranking in both variants")
    return out


def report_results(ref_codes, gen_per_seed, subject_ids, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED,
                   boot: Optional[S.PatientBootstrap] = None,
                   extra_fns: Optional[Mapping[int, Sequence]] = None) -> Dict[str, object]:
    """CheXbert F1 (both label policies) plus optional per-study scores (RadGraph F1, GREEN;
    ``extra_fns`` = {seed: [fn, ...]}), all on the same bootstrap draws."""
    boot = boot or S.PatientBootstrap(subject_ids, n_boot, seed)
    extra_fns = extra_fns or {}
    out = {}
    for pol in R.POLICIES:
        fns = {s: R.combine_fns(R.chexbert_metric_fns(ref_codes, g)[pol], *extra_fns.get(s, ()))
               for s, g in gen_per_seed.items()}
        res = S.bootstrap(S.seed_average_fn(list(fns.values())), boot)
        pts = {s: S._point(f, len(ref_codes)) for s, f in fns.items()}
        out[pol] = {"metrics": res, "seed_spread": S.seed_spread(pts) if len(fns) > 1 else None,
                    "flagged_drops": sorted(k for k, v in res.items() if v["drop_flag"])}
    return out


def population_summary(pop: pd.DataFrame, Y: np.ndarray) -> Dict[str, object]:
    sid = pop["subject_id"].to_numpy()
    return {"prevalence": M.prevalence_table(Y, sid), "design_effect": S.design_effect(Y, sid)}


def holm_families(paired: Mapping[str, Mapping[str, object]], families: Mapping[str, Sequence[str]]):
    out = {}
    for fam, keys in families.items():
        pv = {k: paired[k]["delta"]["p_value"] for k in keys if k in paired}
        if pv:
            out[fam] = S.holm(pv)
    return out


# --------------------------------------------------------------------- records
def load_run_configs(paths: Sequence[str]) -> Dict[str, object]:
    configs = [json.loads(Path(p).read_text()) for p in paths or ()]
    keys = set().union(*(c.keys() for c in configs)) if configs else set()
    def has(k):
        return any(k in c or any(isinstance(v, dict) and k in v for v in c.values()) for c in configs)
    return {"run_configs": configs, "run_config_sha256": [sha256_file(p) for p in paths or ()],
            "incomplete_fields": [k for k in RUN_CONFIG_EXPECTED if not has(k)], "top_level_keys": sorted(keys)}


def build_run_record(*, experiment, analysis, model_ids, split, seeds, manifest_info, args_dict,
                     inputs_sha256, params=None, access_id=None, results_path=None, run_configs=None,
                     scorers=None, boot=None, study_list=None) -> Dict[str, object]:
    """Protocol section 8 reproducibility record (no MIMIC text, no row-level data)."""
    protocol_sha = sha256_file(PROTOCOL_PATH) if PROTOCOL_PATH.exists() else None
    rc = run_configs or {"run_configs": [], "incomplete_fields": list(RUN_CONFIG_EXPECTED)}
    return {
        "record_version": 1, "harness_version": __version__, "timestamp_utc": utc_now(),
        "experiment": experiment, "analysis": analysis, "model_id": model_ids, "split": split,
        "seeds": [int(s) for s in seeds],
        "code": git_state(),
        "data": {**manifest_info, "protocol_sha256": protocol_sha,
                 "protocol_verified": protocol_sha == PROTOCOL_SHA256, "study_list": study_list},
        "model_and_run_setup": rc,
        "evaluation": {
            "bootstrap": boot.describe() if boot else None,
            "calibration_method": params["calibration_method"] if params else None,
            "params_sha256": params["sha256"] if params else None,
            "scorers": scorers or {},
            "evaluation_script_sha256": harness_hashes(),
            "inputs_sha256": inputs_sha256,
            "config_hash": sha256_json(args_dict),
            "args": args_dict,
            "evaluation_host": host_hardware(),
            "test_access_id": access_id,
            "results_json": str(results_path) if results_path else None,
        },
    }


# ------------------------------------------------------------------------- CLI
def _add_study_list_args(p: argparse.ArgumentParser):
    p.add_argument("--study-list", help="P6(7): restrict the population to the study_id column of this frozen CSV")
    p.add_argument("--study-list-checksums", default=str(DEFAULT_STUDY_LIST_CHECKSUMS),
                   help="sha256sum-style file that must list the study-list CSV's basename and SHA-256")


def _common(p: argparse.ArgumentParser):
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--experiment", default="experiment2")
    p.add_argument("--manifest", default=str(LOCKED_MANIFEST))
    p.add_argument("--allow-manifest-mismatch", action="store_true",
                   help="skip the frozen-manifest SHA-256 check (synthetic tests only)")
    p.add_argument("--where", action="append", default=[], help="subgroup filter col=v1,v2 (repeatable)")
    p.add_argument("--exclude-all-blank", action="store_true", help="S2(a): drop studies with all 14 raw labels blank")
    p.add_argument("--reference", default="u_zero", choices=("u_zero", "u_ones"))
    p.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    p.add_argument("--boot-seed", type=int, default=BOOTSTRAP_SEED)
    p.add_argument("--calibration", default="none", choices=("none", "temperature", "platt"))
    p.add_argument("--params", action="append", default=[], help="frozen params JSON from a val run (per model)")
    p.add_argument("--run-config", action="append", default=[], help="training/inference sidecar JSON (repeatable)")
    p.add_argument("--out", help="results JSON path (default results/<experiment>/<model>_<split>_<time>.json)")
    p.add_argument("--runs-jsonl", help="default results/<experiment>/runs.jsonl")
    p.add_argument("--test-access-log", default=str(TEST_ACCESS_LOG))
    p.add_argument("--test-run", action="store_true", help="required (with --reason) for --split test")
    p.add_argument("--reason", help="purpose of this test access (logged)")
    _add_study_list_args(p)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="evaluate_predictions.py", description="xraybench evaluation harness (CPU)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="metrics + cluster-bootstrap CIs for one model")
    _common(e)
    e.add_argument("--predictions", help="classification predictions (prob_* columns)")
    e.add_argument("--val-predictions", help="val predictions of the same model (fit params when evaluating test)")
    e.add_argument("--gen-labels", help="CheXbert label file of generated reports")
    e.add_argument("--ref-labels", help="CheXbert label file of target_original (primary report reference)")
    e.add_argument("--ref-labels-sensitivity", action="append", default=[], help="name=path, e.g. report_target=...")
    e.add_argument("--radgraph-scores", help="per-study RadGraph F1 file of the generated reports (radgraph-score)")
    e.add_argument("--green-scores", help="per-study GREEN file of the generated reports (green-score; optional)")
    e.add_argument("--params-out", help="where to write the val-fit params JSON (val runs)")
    c = sub.add_parser("compare", help="paired comparison B - A on identical studies")
    _common(c)
    for k in ("a", "b"):
        c.add_argument(f"--{k}", help=f"classification predictions of model {k.upper()}")
        c.add_argument(f"--val-{k}", help=f"val predictions of model {k.upper()} (params)")
        c.add_argument(f"--gen-labels-{k}", help=f"CheXbert label file of model {k.upper()}")
        c.add_argument(f"--radgraph-scores-{k}", help=f"RadGraph F1 score file of model {k.upper()}")
        c.add_argument(f"--green-scores-{k}", help=f"GREEN score file of model {k.upper()} (optional)")
    c.add_argument("--ref-labels")
    m = sub.add_parser("mdd", help="TBD-7 / DESIGN 6: MDD of a paired endpoint from val outputs")
    m.add_argument("--endpoint", default="macro_auroc_9", choices=("macro_auroc_9", PRIMARY_REPORT_ENDPOINT),
                   help="macro_auroc_9 (P-cls; --a/--b predictions) or chexbert_micro_f1_14 (P-rep; "
                        "--gen-labels-a/--gen-labels-b/--ref-labels)")
    m.add_argument("--a")
    m.add_argument("--b")
    m.add_argument("--gen-labels-a")
    m.add_argument("--gen-labels-b")
    m.add_argument("--ref-labels")
    m.add_argument("--alpha", type=float, default=0.05,
                   help="two-sided alpha of the MDD (protocol default 0.05; the Exp 2 co-primaries use 0.025, A11)")
    m.add_argument("--experiment", default="experiment2")
    m.add_argument("--manifest", default=str(LOCKED_MANIFEST))
    m.add_argument("--allow-manifest-mismatch", action="store_true")
    m.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    m.add_argument("--boot-seed", type=int, default=BOOTSTRAP_SEED)
    m.add_argument("--target-structure", choices=("none", "test"), default="test",
                   help="project the MDD onto the test split's label/patient structure (labels only)")
    m.add_argument("--out")
    m.add_argument("--runs-jsonl")
    m.add_argument("--test-access-log", default=str(TEST_ACCESS_LOG))
    _add_study_list_args(m)
    an = sub.add_parser("analysis", help="Experiment 2 Phase 7: one frozen multi-row analysis (all rows, primary, "
                                         "families, sensitivity analyses) in ONE guarded access (xraybench.exp2_analysis)")
    an.add_argument("--spec", required=True, help="analysis spec JSON (scripts/exp2_pipeline.py phase7-spec)")
    an.add_argument("--split", required=True, choices=SPLITS)
    an.add_argument("--experiment", default="experiment2")
    an.add_argument("--manifest", default=str(LOCKED_MANIFEST))
    an.add_argument("--allow-manifest-mismatch", action="store_true")
    an.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    an.add_argument("--boot-seed", type=int, default=BOOTSTRAP_SEED)
    an.add_argument("--out", required=True)
    an.add_argument("--runs-jsonl")
    an.add_argument("--test-access-log", default=str(TEST_ACCESS_LOG))
    an.add_argument("--test-run", action="store_true")
    an.add_argument("--reason")
    lb = sub.add_parser("chexbert-label", help="GPU: CheXbert label codes for generated or reference text")
    lb.add_argument("--predictions", help="file with generated_report or generated_report_path")
    lb.add_argument("--manifest-column", choices=("target_original", "report_target", "target_gilbert_v2"))
    lb.add_argument("--split", choices=SPLITS)
    lb.add_argument("--manifest", default=str(LOCKED_MANIFEST))
    lb.add_argument("--out", required=True)
    lb.add_argument("--device", default="cuda")
    lb.add_argument("--cache", help="hash->labels .npz cache (no text)")
    lb.add_argument("--weights")
    ra = sub.add_parser("radgraph-annotate", help="RadGraph annotations of a manifest text column into the "
                                                  "annotation cache (no scores, no text output); warms the "
                                                  "reference side of later radgraph-score runs")
    ra.add_argument("--manifest-column", required=True,
                    choices=("report_target", "target_original", "target_gilbert_v2"))
    ra.add_argument("--split", required=True, choices=SPLITS)
    ra.add_argument("--manifest", default=str(LOCKED_MANIFEST))
    ra.add_argument("--allow-manifest-mismatch", action="store_true")
    ra.add_argument("--out", required=True, help="summary JSON (aggregates only); written last, so it marks completion")
    ra.add_argument("--cache", help="annotation cache (.json.gz); default = the radgraph-score default")
    ra.add_argument("--device", default="cpu")
    ra.add_argument("--model-type", default=RGS.PRIMARY_MODEL, choices=sorted(RGS.ARCHIVES))
    ra.add_argument("--model-root", default=str(RGS.DEFAULT_MODEL_ROOT))
    for name, helptext in (("radgraph-score", "RadGraph F1 per study of generated vs reference text (CPU/GPU, "
                                              "xrb-radgraph venv); writes scores only"),
                           ("green-score", "GREEN per study (GPU, xrb-llm env, local GREEN-RadLlama2-7b); writes "
                                           "scores only")):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("--predictions", required=True, help="generation file (generated_report[_path])")
        sp.add_argument("--split", required=True, choices=SPLITS)
        sp.add_argument("--reference-column", default="report_target",
                        choices=("report_target", "target_original", "target_gilbert_v2"))
        sp.add_argument("--manifest", default=str(LOCKED_MANIFEST))
        sp.add_argument("--allow-manifest-mismatch", action="store_true")
        sp.add_argument("--out", required=True, help="score CSV (no text); a .json sidecar is written next to it")
        sp.add_argument("--cache", help="local git-ignored cache (.json.gz); default under "
                                        "experiments/experiment2/scorer_cache/")
        sp.add_argument("--device", default="cpu" if name == "radgraph-score" else "cuda")
        if name == "radgraph-score":
            sp.add_argument("--model-type", default=RGS.PRIMARY_MODEL, choices=sorted(RGS.ARCHIVES))
            sp.add_argument("--model-root", default=str(RGS.DEFAULT_MODEL_ROOT))
        else:
            sp.add_argument("--model-dir", default=str(GRS.DEFAULT_MODEL_DIR))
            sp.add_argument("--precision", default="4bit", choices=GRS.PRECISIONS)
            sp.add_argument("--batch-size", type=int, default=GRS.UPSTREAM_BATCH_SIZE)
            sp.add_argument("--vram-cap-mib", type=int, default=14336)
            sp.add_argument("--no-length-sort", action="store_true", help="keep upstream input-order batching")
    return ap


def _study_list(args, inputs: Optional[Dict[str, str]] = None
                ) -> Tuple[Optional[np.ndarray], Optional[Dict[str, object]]]:
    """Verified study list of ``--study-list`` (checked before any split access) or (None, None)."""
    if not getattr(args, "study_list", None):
        return None, None
    ids, info = load_study_list(args.study_list, checksums_path=args.study_list_checksums)
    if inputs is not None:
        inputs[args.study_list] = info["sha256"]
    return ids, info


def _manifest(args):
    return load_manifest(Path(args.manifest), None if args.allow_manifest_mismatch else LOCKED_MANIFEST_SHA256)


def _default_out(args, model: str, tag: str) -> Path:
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in model)
    return RESULTS_DIR / args.experiment / f"{safe}_{tag}_{stamp}.json"


def _params_for(args, idx: int, model_id: str, val_path: Optional[str], pred_path: Optional[str],
                Y_val_fn, manifest) -> Tuple[Dict[str, object], bool]:
    """Frozen params: --params[idx] file > fit on --val-predictions > (val split only) in-sample."""
    if len(args.params) > idx:
        params = json.loads(Path(args.params[idx]).read_text())
        if params.get("model_id") not in (None, model_id):
            raise PredictionError(f"params file is for model {params.get('model_id')!r}, not {model_id!r}")
        return params, False
    if val_path is None:
        if args.split != "val":
            raise PredictionError("test/train evaluation needs frozen val params: --params or --val-predictions")
        val_path = pred_path
    Y_val, pop_val = Y_val_fn()
    mid, P_val, _ = load_classification_predictions(val_path, pop_val, "val", manifest)
    if mid != model_id:
        raise PredictionError(f"val predictions are for {mid!r}, not {model_id!r}")
    params = fit_params(Y_val, P_val, args.calibration)
    params["model_id"] = model_id
    params["val_predictions_sha256"] = sha256_file(val_path)
    return params, args.split == "val"


def cmd_evaluate(args) -> Dict[str, object]:
    if not args.predictions and not args.gen_labels:
        raise SystemExit("need --predictions and/or --gen-labels")
    if (args.radgraph_scores or args.green_scores) and not args.gen_labels:
        raise SystemExit("--radgraph-scores/--green-scores are report metrics: give --gen-labels and --ref-labels too")
    inputs = {p: sha256_file(p) for p in [args.predictions, args.val_predictions, args.gen_labels, args.ref_labels,
                                          *args.params, *args.run_config] if p}
    study_ids, slist = _study_list(args, inputs)
    peek = read_table(args.predictions or args.gen_labels)
    model_id = str(_single(peek, "model_id", "input"))
    seeds = sorted(int(s) for s in peek["seed"].unique())
    access_id = guard_split_access(args.split, args.test_run, args.reason, model_id=model_id,
                                   experiment=args.experiment, analysis="evaluate", seeds=seeds,
                                   config_hash=sha256_json(vars(args)), inputs_sha256=sha256_json(inputs),
                                   log_path=Path(args.test_access_log))
    t0 = time.time()
    manifest, minfo = _manifest(args)
    pop, pinfo = select_population(manifest, args.split, args.where, args.exclude_all_blank, study_ids)
    Y = reference_labels(pop, args.reference)
    sid = pop["subject_id"].to_numpy()
    boot = S.PatientBootstrap(sid, args.n_boot, args.boot_seed)
    result: Dict[str, object] = {"population": {**pinfo, "study_list": slist, "reference_policy": args.reference,
                                                **population_summary(pop, Y)},
                                 "model_id": model_id, "seeds": seeds, "primary_endpoint": PRIMARY_ENDPOINT}
    params = None
    if args.predictions:
        def y_val():  # thresholds/calibration: always full val, primary (U-Zero) reference
            pv, _ = select_population(manifest, "val")
            return reference_labels(pv, "u_zero"), pv
        params, in_sample = _params_for(args, 0, model_id, args.val_predictions, args.predictions, y_val, manifest)
        _, P, cov = load_classification_predictions(args.predictions, pop, args.split, manifest)
        cls = classification_results(Y, sid, P, params, boot=boot)
        cls["params"] = params
        cls["thresholds_in_sample"] = in_sample
        cls["coverage"] = cov
        result["classification"] = cls
        if args.params_out:
            write_json(Path(args.params_out), params)
    scorers = {}
    if args.gen_labels:
        if not args.ref_labels:
            raise SystemExit("--gen-labels needs --ref-labels (CheXbert labels of target_original)")
        gid, gen, gcov = load_label_file(args.gen_labels, pop, args.split, manifest)
        if gid != model_id:
            raise PredictionError("generated labels and predictions have different model_id")
        ref = load_label_file(args.ref_labels, pop, args.split, manifest, per_seed=False)
        sets, metas, extra_inputs = _load_extra_scores(args, pop, manifest, model_id)
        inputs.update(extra_inputs)
        extra = score_fns_per_seed(sets, sorted(gen), "per-study scores")
        rep = {"reference": "target_original", "primary_endpoint": PRIMARY_REPORT_ENDPOINT,
               "primary": report_results(ref, gen, sid, boot=boot, extra_fns=extra), "coverage": gcov,
               "per_study_scores": metas, "sensitivity_references": {}}
        for item in args.ref_labels_sensitivity:
            name, _, path = item.partition("=")
            rref = load_label_file(path, pop, args.split, manifest, per_seed=False)
            rep["sensitivity_references"][name] = report_results(rref, gen, sid, boot=boot)
            inputs[path] = sha256_file(path)
        result["report"] = rep
        scorers["chexbert_sha256"] = CHEXBERT_WEIGHTS_SHA256
        if "radgraph" in metas:
            scorers["radgraph"] = {"definition": RGS.DEFINITION, "model": metas["radgraph"]["radgraph_model"],
                                   "archive_sha256": RGS.ARCHIVES[metas["radgraph"]["radgraph_model"]][1],
                                   "hf_revision": RGS.HF_REVISION}
        if "green" in metas:
            scorers["green"] = {"definition": GRS.DEFINITION, "hf_revision": GRS.HF_REVISION,
                                "precision": metas["green"]["green_precision"]}
    result["runtime_seconds"] = round(time.time() - t0, 2)
    out = Path(args.out) if args.out else _default_out(args, model_id, args.split)
    record = build_run_record(experiment=args.experiment, analysis="evaluate", model_ids=model_id, split=args.split,
                              seeds=seeds, manifest_info=minfo, args_dict=vars(args), inputs_sha256=inputs,
                              params=params, access_id=access_id, results_path=out,
                              run_configs=load_run_configs(args.run_config), scorers=scorers, boot=boot,
                              study_list=slist)
    result["record"] = record
    write_json(out, result)
    append_jsonl(Path(args.runs_jsonl) if args.runs_jsonl else RESULTS_DIR / args.experiment / "runs.jsonl", record)
    return result


def cmd_compare(args) -> Dict[str, object]:
    if not ((args.a and args.b) or (args.gen_labels_a and args.gen_labels_b)):
        raise SystemExit("need --a/--b predictions and/or --gen-labels-a/--gen-labels-b")
    if (any(getattr(args, f"{k}_scores_{x}") for k in ("radgraph", "green") for x in "ab")
            and not (args.gen_labels_a and args.gen_labels_b)):
        raise SystemExit("per-study report scores need --gen-labels-a/--gen-labels-b and --ref-labels")
    paths = [args.a, args.b, args.val_a, args.val_b, args.gen_labels_a, args.gen_labels_b, args.ref_labels,
             *args.params, *args.run_config]
    inputs = {p: sha256_file(p) for p in paths if p}
    study_ids, slist = _study_list(args, inputs)
    ida = str(_single(read_table(args.a or args.gen_labels_a), "model_id", "A"))
    idb = str(_single(read_table(args.b or args.gen_labels_b), "model_id", "B"))
    access_id = guard_split_access(args.split, args.test_run, args.reason, model_id=f"{ida}|{idb}",
                                   experiment=args.experiment, analysis="compare",
                                   config_hash=sha256_json(vars(args)), inputs_sha256=sha256_json(inputs),
                                   log_path=Path(args.test_access_log))
    t0 = time.time()
    manifest, minfo = _manifest(args)
    pop, pinfo = select_population(manifest, args.split, args.where, args.exclude_all_blank, study_ids)
    Y = reference_labels(pop, args.reference)
    sid = pop["subject_id"].to_numpy()
    boot = S.PatientBootstrap(sid, args.n_boot, args.boot_seed)
    result: Dict[str, object] = {"population": {**pinfo, "study_list": slist, "reference_policy": args.reference},
                                 "model_a": ida,
                                 "model_b": idb, "delta": "B - A"}
    params_all = []
    seeds_all = []
    if args.a and args.b:
        def y_val():  # thresholds/calibration: always full val, primary (U-Zero) reference
            pv, _ = select_population(manifest, "val")
            return reference_labels(pv, "u_zero"), pv
        fns, seeds_ab = {}, {}
        for i, (key, pth, vpth, mid) in enumerate((("a", args.a, args.val_a, ida), ("b", args.b, args.val_b, idb))):
            params, _ = _params_for(args, i, mid, vpth, pth, y_val, manifest)
            _, P, _ = load_classification_predictions(pth, pop, args.split, manifest)
            variant = "calibrated" if params["calibration_method"] != "none" else "uncalibrated"
            fns[key] = S.seed_average_fn(list(_variant_fns(Y, P, params, variant).values()))
            seeds_ab[key] = sorted(P)
            params_all.append(params)
        paired = S.paired_bootstrap(fns["a"], fns["b"], boot)
        result["classification"] = {"variant": variant, "seeds": seeds_ab, "primary_comparison": PRIMARY_ENDPOINT,
                                    "primary": paired[PRIMARY_ENDPOINT], "paired": paired,
                                    "holm": holm_families(paired, HOLM_FAMILIES_CLASSIFICATION)}
        seeds_all += seeds_ab["a"] + seeds_ab["b"]
    if args.gen_labels_a and args.gen_labels_b:
        if not args.ref_labels:
            raise SystemExit("report comparison needs --ref-labels")
        ref = load_label_file(args.ref_labels, pop, args.split, manifest, per_seed=False)
        gens, extras, metas = {}, {}, {}
        for key, pth, mid in (("a", args.gen_labels_a, ida), ("b", args.gen_labels_b, idb)):
            gmid, gens[key], _ = load_label_file(pth, pop, args.split, manifest)
            if gmid != mid:
                raise PredictionError(f"model {key.upper()}: label file is for {gmid!r}, not {mid!r}")
            sets, metas[key], extra_inputs = _load_extra_scores(args, pop, manifest, mid, suffix=f"_{key}")
            inputs.update(extra_inputs)
            extras[key] = score_fns_per_seed(sets, sorted(gens[key]), f"model {key.upper()} per-study scores")
        if set(metas["a"]) != set(metas["b"]):
            raise SystemExit("give the same per-study score kinds (RadGraph / GREEN) for both models")
        rep = {}
        for pol in R.POLICIES:
            f = {key: S.seed_average_fn([R.combine_fns(R.chexbert_metric_fns(ref, g)[pol], *extras[key][s_])
                                         for s_, g in gens[key].items()]) for key in ("a", "b")}
            paired = S.paired_bootstrap(f["a"], f["b"], boot)
            rep[pol] = {"primary": paired[PRIMARY_REPORT_ENDPOINT], "paired": paired,
                        "holm": holm_families(paired, HOLM_FAMILIES_REPORT)}
        result["report"] = {"primary_comparison": PRIMARY_REPORT_ENDPOINT, "reference": "target_original",
                            "per_study_scores": metas, **rep}
    result["runtime_seconds"] = round(time.time() - t0, 2)
    out = Path(args.out) if args.out else _default_out(args, f"{ida}_vs_{idb}", f"compare_{args.split}")
    record = build_run_record(experiment=args.experiment, analysis="compare", model_ids=[ida, idb], split=args.split,
                              seeds=sorted(set(seeds_all)), manifest_info=minfo, args_dict=vars(args),
                              inputs_sha256=inputs, params=params_all[0] if params_all else None,
                              access_id=access_id, results_path=out, run_configs=load_run_configs(args.run_config),
                              boot=boot, study_list=slist)
    record["evaluation"]["params_sha256_all"] = [p["sha256"] for p in params_all]
    result["record"] = record
    write_json(out, result)
    append_jsonl(Path(args.runs_jsonl) if args.runs_jsonl else RESULTS_DIR / args.experiment / "runs.jsonl", record)
    return result


def cmd_mdd(args) -> Dict[str, object]:
    if args.endpoint == PRIMARY_REPORT_ENDPOINT:
        return cmd_mdd_report(args)
    if not (args.a and args.b):
        raise SystemExit("mdd --endpoint macro_auroc_9 needs --a and --b (val classification predictions)")
    t0 = time.time()
    inputs = {p: sha256_file(p) for p in (args.a, args.b)}
    study_ids, slist = _study_list(args, inputs)
    manifest, minfo = _manifest(args)
    pop, pinfo = select_population(manifest, "val", study_ids=study_ids)
    pinfo["study_list"] = slist
    Y = reference_labels(pop)
    ida, Pa, _ = load_classification_predictions(args.a, pop, "val", manifest)
    idb, Pb, _ = load_classification_predictions(args.b, pop, "val", manifest)
    if sorted(Pa) != sorted(Pb):
        raise PredictionError("models A and B must have the same seeds for the MDD computation")
    seeds = sorted(Pa)
    sa = [Pa[s] for s in seeds]
    sb = [Pb[s] for s in seeds]
    kw = {}
    if args.target_structure == "test":
        tpop, _ = select_population(manifest, "test")
        kw = {"target_Y": reference_labels(tpop), "target_subject": tpop["subject_id"].to_numpy()}
    res = S.mdd_paired_macro_auroc(Y, sa, sb, pop["subject_id"].to_numpy(), n_boot=args.n_boot, seed=args.boot_seed,
                                   alpha=args.alpha, **kw)
    res.update({"model_a": ida, "model_b": idb, "seeds": seeds, "val_population": pinfo,
                "test_accesses_logged_for_experiment_at_computation": count_test_accesses(
                    Path(args.test_access_log), args.experiment),
                "runtime_seconds": round(time.time() - t0, 2)})
    out = Path(args.out) if args.out else _default_out(args, f"{ida}_vs_{idb}", "mdd_val")
    record = build_run_record(experiment=args.experiment, analysis="mdd", model_ids=[ida, idb], split="val",
                              seeds=seeds, manifest_info=minfo, args_dict=vars(args), inputs_sha256=inputs,
                              results_path=out, study_list=slist)
    res["record"] = record
    write_json(out, res)
    append_jsonl(Path(args.runs_jsonl) if args.runs_jsonl else RESULTS_DIR / args.experiment / "runs.jsonl", record)
    return res


def cmd_mdd_report(args) -> Dict[str, object]:
    """DESIGN.md section 6.2: MDD of CheXbert micro-F1-14 (U-Zero, reference labels of
    target_original) for B - A from val label files, projected to the test patient structure."""
    if not (args.gen_labels_a and args.gen_labels_b and args.ref_labels):
        raise SystemExit("mdd --endpoint chexbert_micro_f1_14 needs --gen-labels-a, --gen-labels-b and --ref-labels")
    t0 = time.time()
    inputs = {p: sha256_file(p) for p in (args.gen_labels_a, args.gen_labels_b, args.ref_labels)}
    study_ids, slist = _study_list(args, inputs)
    manifest, minfo = _manifest(args)
    pop, pinfo = select_population(manifest, "val", study_ids=study_ids)
    pinfo["study_list"] = slist
    sid = pop["subject_id"].to_numpy()
    ref = load_label_file(args.ref_labels, pop, "val", manifest, per_seed=False)
    ida, ga, _ = load_label_file(args.gen_labels_a, pop, "val", manifest)
    idb, gb, _ = load_label_file(args.gen_labels_b, pop, "val", manifest)
    if sorted(ga) != sorted(gb):
        raise PredictionError("models A and B must have the same seeds for the MDD computation")
    seeds = sorted(ga)
    rbin = R.binarize_chexbert(ref, "u_zero")
    fa = S.seed_average_fn([R.chexbert_metric_fns(ref, ga[s_])["u_zero"] for s_ in seeds])
    fb = S.seed_average_fn([R.chexbert_metric_fns(ref, gb[s_])["u_zero"] for s_ in seeds])
    infl = (np.mean([R.micro_f1_influence(rbin, R.binarize_chexbert(gb[s_], "u_zero")) for s_ in seeds], axis=0)
            - np.mean([R.micro_f1_influence(rbin, R.binarize_chexbert(ga[s_], "u_zero")) for s_ in seeds], axis=0))
    de = S.design_effect(rbin, sid)["labels"]
    label_iccs = [v["icc"] for v in de.values() if v["icc"] == v["icc"]]
    tsub = None
    if args.target_structure == "test":
        tpop, _ = select_population(manifest, "test")
        tsub = tpop["subject_id"].to_numpy()
    res = S.mdd_paired_report(fa, fb, sid, PRIMARY_REPORT_ENDPOINT, delta_influence=infl,
                              label_icc=float(np.mean(label_iccs)) if label_iccs else None, n_boot=args.n_boot,
                              seed=args.boot_seed, alpha=args.alpha, target_subject=tsub)
    res.update({"model_a": ida, "model_b": idb, "seeds": seeds, "val_population": pinfo,
                "reference": "CheXbert labels of target_original, U-Zero",
                "test_accesses_logged_for_experiment_at_computation": count_test_accesses(
                    Path(args.test_access_log), args.experiment),
                "runtime_seconds": round(time.time() - t0, 2)})
    out = Path(args.out) if args.out else _default_out(args, f"{ida}_vs_{idb}", "mdd_report_val")
    record = build_run_record(experiment=args.experiment, analysis="mdd_report", model_ids=[ida, idb], split="val",
                              seeds=seeds, manifest_info=minfo, args_dict=vars(args), inputs_sha256=inputs,
                              results_path=out, study_list=slist)
    res["record"] = record
    write_json(out, res)
    append_jsonl(Path(args.runs_jsonl) if args.runs_jsonl else RESULTS_DIR / args.experiment / "runs.jsonl", record)
    return res


def _generated_and_reference(args) -> Tuple[pd.DataFrame, list, list]:
    """Rows (study_id, split, model_id, seed), generated texts and the manifest reference texts."""
    df = read_table(args.predictions)
    if "generated_report" in df.columns:
        hyps = df["generated_report"].fillna("").astype(str).tolist()
    elif "generated_report_path" in df.columns:
        hyps = [Path(p).read_text() for p in df["generated_report_path"]]
    else:
        raise PredictionError("predictions need generated_report or generated_report_path")
    for c in ("study_id", "model_id", "seed"):
        if c not in df.columns:
            raise PredictionError(f"predictions: missing column {c}")
    if "split" in df.columns and set(df["split"].astype(str)) != {args.split}:
        raise PredictionError(f"predictions must contain only split={args.split!r} rows")
    if args.allow_manifest_mismatch:
        digest_ok = None
    else:
        digest = sha256_file(args.manifest)
        if digest != LOCKED_MANIFEST_SHA256:
            raise RuntimeError(f"manifest sha256 {digest} != frozen {LOCKED_MANIFEST_SHA256}")
        digest_ok = True
    man = pd.read_csv(args.manifest, usecols=["study_id", "split", args.reference_column])
    man = man.set_index("study_id")
    sid = df["study_id"].to_numpy()
    if not np.isin(sid, man.index.to_numpy()).all():
        raise PredictionError("predictions contain study_ids that are not in the manifest")
    if (man.loc[sid, "split"].to_numpy() != args.split).any():
        raise PredictionError("predictions contain studies of another split")
    refs = man.loc[sid, args.reference_column].fillna("").astype(str).tolist()
    ids = df[["study_id", "model_id", "seed"]].reset_index(drop=True)
    ids.insert(1, "split", args.split)
    ids.attrs["manifest_verified"] = digest_ok
    return ids, hyps, refs


def _write_scores(args, ids: pd.DataFrame, cols: Mapping[str, Sequence], meta: Mapping[str, str],
                  info: Mapping[str, object], t0: float) -> Dict[str, object]:
    out = pd.concat([ids, pd.DataFrame({k: list(v) for k, v in cols.items()})], axis=1)
    for k, v in meta.items():
        out[k] = v
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    summary = {"rows": int(len(out)), "out": str(args.out), "out_sha256": sha256_file(args.out),
               "predictions": str(args.predictions), "predictions_sha256": sha256_file(args.predictions),
               "split": args.split, "reference_column": args.reference_column, **dict(meta),
               "manifest_verified": ids.attrs.get("manifest_verified"), "scorer": info, "code": git_state(),
               "harness_sha256": harness_hashes(), "created_utc": utc_now(),
               "runtime_seconds": round(time.time() - t0, 1)}
    write_json(Path(str(args.out) + ".json"), summary)
    print(json.dumps({"rows": summary["rows"], "out": summary["out"], "runtime_seconds": summary["runtime_seconds"]}))
    return summary


def cmd_radgraph_score(args) -> Dict[str, object]:
    """RadGraph F1 per study (all three reward levels; the primary is ``partial``)."""
    t0 = time.time()
    ids, hyps, refs = _generated_and_reference(args)
    cache = _radgraph_cache_path(args)
    ann = RGS.RadGraphAnnotator(args.model_type, model_root=Path(args.model_root), device=args.device,
                                cache_path=cache)
    scores = RGS.score_pairs(hyps, refs, ann, progress_every=2000)
    info = {**ann.info(), "cache": str(cache), "n_empty_hypotheses": int(sum(RGS.is_empty(h) for h in hyps)),
            "n_empty_references": int(sum(RGS.is_empty(r) for r in refs))}
    return _write_scores(args, ids, scores, {"radgraph_model": args.model_type,
                                             "radgraph_reference": args.reference_column}, info, t0)


def _radgraph_cache_path(args) -> Path:
    return Path(args.cache) if args.cache else RGS.DEFAULT_CACHE_DIR / f"radgraph_{args.model_type}_annotations.json.gz"


def cmd_radgraph_annotate(args) -> Dict[str, object]:
    """Annotate every non-empty text of a manifest column (one split) into the RadGraph cache.

    The strings are exactly those ``radgraph-score --reference-column <col>`` passes to the
    annotator (``fillna("").astype(str)``, empty/whitespace-only skipped), so their cache keys
    match. Writes an aggregate-only summary JSON; no text, no per-study rows."""
    t0 = time.time()
    if args.allow_manifest_mismatch:
        digest_ok = None
    else:
        digest = sha256_file(args.manifest)
        if digest != LOCKED_MANIFEST_SHA256:
            raise RuntimeError(f"manifest sha256 {digest} != frozen {LOCKED_MANIFEST_SHA256}")
        digest_ok = True
    man = pd.read_csv(args.manifest, usecols=["study_id", "split", args.manifest_column])
    man = man[man["split"] == args.split].sort_values("study_id")
    texts = man[args.manifest_column].fillna("").astype(str).tolist()
    keep = [t for t in texts if not RGS.is_empty(t)]
    cache = _radgraph_cache_path(args)
    ann = RGS.RadGraphAnnotator(args.model_type, model_root=Path(args.model_root), device=args.device,
                                cache_path=cache)
    n_cached_before = len(ann.cache)
    annotations = ann.annotate(keep, progress_every=2000)
    n_ent = np.array([len(a["entities"]) for a in annotations], dtype=np.int64)
    n_rel = np.array([sum(len(e["relations"]) for e in a["entities"].values()) for a in annotations], dtype=np.int64)
    try:
        import torch
        n_threads = int(torch.get_num_threads())
    except ImportError:   # injected test backends only
        n_threads = None
    summary = {"split": args.split, "manifest_column": args.manifest_column, "manifest": str(args.manifest),
               "manifest_verified": digest_ok, "studies": int(len(texts)), "nonempty_texts": int(len(keep)),
               "unique_nonempty_texts": int(len(set(keep))), "n_empty": int(len(texts) - len(keep)),
               "n_cached_before": int(n_cached_before), "n_cached_after": int(len(ann.cache)),
               "n_annotated_this_run": int(ann.n_annotated),
               "texts_without_entities": int((n_ent == 0).sum()),
               "entities_per_text_mean": float(n_ent.mean()) if len(n_ent) else None,
               "relations_per_text_mean": float(n_rel.mean()) if len(n_rel) else None,
               "cache": str(cache), "cache_sha256": sha256_file(cache) if cache.exists() else None,
               "device": args.device, "torch_num_threads": n_threads,
               "scorer": ann.info(), "code": git_state(), "harness_sha256": harness_hashes(),
               "created_utc": utc_now(), "runtime_seconds": round(time.time() - t0, 1)}
    summary["finished_utc"] = utc_now()
    write_json(Path(args.out), summary)
    print(json.dumps({k: summary[k] for k in ("studies", "nonempty_texts", "n_annotated_this_run", "n_cached_after",
                                              "runtime_seconds")}))
    return summary


def cmd_green_score(args) -> Dict[str, object]:
    """GREEN per study with the local GREEN-RadLlama2-7b (GPU)."""
    t0 = time.time()
    ids, hyps, refs = _generated_and_reference(args)
    cache = Path(args.cache) if args.cache else GRS.DEFAULT_CACHE_DIR / f"green_{args.precision}_completions.json.gz"
    scorer = GRS.GreenScorer.load(Path(args.model_dir), precision=args.precision, device=args.device,
                                  vram_cap_mib=args.vram_cap_mib, batch_size=args.batch_size,
                                  length_sort=not args.no_length_sort, cache_path=cache)
    rows = scorer.score(refs, hyps, progress_every=200)
    cols = {c: [r[c] for r in rows] for c in GRS.SCORE_COLUMNS}
    info = {**scorer.info(), "cache": str(cache)}
    return _write_scores(args, ids, cols, {"green_precision": args.precision, "green_revision": GRS.HF_REVISION,
                                           "green_reference": args.reference_column}, info, t0)


def cmd_chexbert_label(args) -> Dict[str, object]:
    """GPU (or ``--device cpu``) job: label generated reports or a manifest target column;
    writes codes only, plus a provenance sidecar ``<out>.json`` (aggregates only, no text)."""
    t0 = time.time()
    if bool(args.predictions) == bool(args.manifest_column):
        raise SystemExit("give exactly one of --predictions / --manifest-column")
    if args.predictions:
        df = read_table(args.predictions)
        if "generated_report" in df.columns:
            texts = df["generated_report"].fillna("").astype(str).tolist()
        elif "generated_report_path" in df.columns:
            texts = [Path(p).read_text() for p in df["generated_report_path"]]
        else:
            raise PredictionError("predictions need generated_report or generated_report_path")
        ids = df[[c for c in ("study_id", "split", "model_id", "seed") if c in df.columns]].reset_index(drop=True)
    else:
        if not args.split:
            raise SystemExit("--manifest-column needs --split")
        df = pd.read_csv(args.manifest, usecols=["study_id", "split", args.manifest_column])
        df = df[df["split"] == args.split].sort_values("study_id").reset_index(drop=True)
        texts = df[args.manifest_column].fillna("").astype(str).tolist()
        ids = df[["study_id"]]
    for d in (Path(args.out).parent, Path(args.cache).parent if args.cache else None):
        if d is not None:
            d.mkdir(parents=True, exist_ok=True)
    codes, info = R.label_texts_with_chexbert(texts, device=args.device, weights=args.weights,
                                              cache_path=Path(args.cache) if args.cache else None,
                                              progress_every=20000)
    out = pd.concat([ids, pd.DataFrame(codes, columns=list(CHEXBERT_COLUMNS))], axis=1)
    out.to_csv(args.out, index=False)
    summary = {"rows": int(len(out)), "out": args.out, "chexbert_sha256": info.get("sha256"),
               "n_truncated": info.get("n_truncated")}
    print(json.dumps(summary))
    import torch

    src = ({"predictions": str(args.predictions), "predictions_sha256": sha256_file(args.predictions)}
           if args.predictions else
           {"manifest": str(args.manifest), "manifest_sha256": sha256_file(args.manifest),
            "manifest_column": args.manifest_column, "split": args.split})
    side = {**summary, "out_sha256": sha256_file(args.out), **src, "device": args.device,
            "torch": torch.__version__, "torch_num_threads": int(torch.get_num_threads()),
            "cache": args.cache, "chexbert": {k: info.get(k) for k in ("hf_repo", "hf_revision", "file", "sha256",
                                                                       "tokenizer", "max_len", "dtype")},
            "code": git_state(), "harness_sha256": harness_hashes(), "created_utc": utc_now(),
            "runtime_seconds": round(time.time() - t0, 1)}
    write_json(Path(str(args.out) + ".json"), side)
    return summary


def cmd_analysis(args) -> Dict[str, object]:
    from .exp2_analysis import run_analysis

    return run_analysis(args)


def _print_summary(res: Dict[str, object]) -> None:
    """Aggregate-only console summary."""
    lines = []
    if "classification" in res and "variants" in res["classification"]:
        for v in res["classification"]["variants"]:
            m = res["classification"][v]["metrics"]
            for k in ("macro_auroc_9", "macro_auroc_14", "macro_auprc_9", "macro_f1_9", "macro_ece_9"):
                if k in m:
                    lines.append(f"{v:12s} {k:16s} {m[k]['point']:.4f} [{m[k]['ci_low']:.4f}, {m[k]['ci_high']:.4f}]")
    if "report" in res and "primary" in res["report"] and "u_zero" in res["report"]["primary"]:
        m = res["report"]["primary"]["u_zero"]["metrics"]
        for k in ("chexbert_micro_f1_14", "chexbert_macro_f1_14", "chexbert_micro_f1_5", "chexbert_macro_f1_5"):
            if k in m:
                lines.append(f"u_zero       {k:22s} {m[k]['point']:.4f} [{m[k]['ci_low']:.4f}, {m[k]['ci_high']:.4f}]")
    if "classification" in res and "primary" in res["classification"]:
        d = res["classification"]["primary"]["delta"]
        lines.append(f"delta {PRIMARY_ENDPOINT} (B-A) {d['point']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] "
                     f"p={d['p_value']:.4f}")
    if "report" in res and "primary" in res["report"] and "u_zero" in res["report"]["primary"]:
        m = res["report"]["primary"]["u_zero"]["metrics"]
        for k in ("radgraph_f1", "radgraph_f1_simple", "radgraph_f1_complete", "green"):
            if k in m:
                lines.append(f"per-study    {k:22s} {m[k]['point']:.4f} [{m[k]['ci_low']:.4f}, {m[k]['ci_high']:.4f}]")
    if "report" in res and "u_zero" in res["report"] and "primary" in res["report"]["u_zero"]:
        d = res["report"]["u_zero"]["primary"]["delta"]
        lines.append(f"delta {PRIMARY_REPORT_ENDPOINT} (B-A) {d['point']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] "
                     f"p={d['p_value']:.4f}")
    if "val" in res and "mdd" in res.get("val", {}):
        r_ = res["val"].get("r_macro", res["val"].get("r", float("nan")))
        lines.append(f"MDD val {res['endpoint'] if 'endpoint' in res else ''} {res['val']['mdd']:.4f} (r={r_:.3f})")
        if "target" in res:
            lines.append(f"MDD projected test (conservative) {res['target']['mdd_target_conservative']:.4f}")
    if "runtime_seconds" in res:
        lines.append(f"runtime {res['runtime_seconds']} s")
    print("\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    handler = {"evaluate": cmd_evaluate, "compare": cmd_compare, "mdd": cmd_mdd, "analysis": cmd_analysis,
               "chexbert-label": cmd_chexbert_label, "radgraph-score": cmd_radgraph_score,
               "radgraph-annotate": cmd_radgraph_annotate, "green-score": cmd_green_score}[args.cmd]
    try:
        res = handler(args)
    except TestAccessError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    if args.cmd == "analysis":
        from .exp2_analysis import summary_lines

        print("\n".join(summary_lines(res)))
    elif args.cmd not in ("chexbert-label", "radgraph-score", "radgraph-annotate", "green-score"):
        _print_summary(res)
    return 0
