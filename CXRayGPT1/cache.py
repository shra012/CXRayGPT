"""Cache, checkpoint, and artifact persistence helpers."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch

from .config.settings import get_cache_base


@dataclass(frozen=True)
class CacheRoots:
    root: Path
    checkpoints: Path
    results: Path
    tables: Path
    configs: Path


def ensure_cache_roots(paths, cache_base: Optional[Path] = None) -> CacheRoots:
    base = Path(cache_base) if cache_base is not None else get_cache_base()
    root = base / "artifacts"
    checkpoints = root / "checkpoints"
    results = root / "results"
    tables = root / "tables"
    configs = root / "configs"
    for folder in [root, checkpoints, results, tables, configs]:
        folder.mkdir(parents=True, exist_ok=True)
    return CacheRoots(root=root, checkpoints=checkpoints, results=results, tables=tables, configs=configs)


def save_json(path: Path, payload: Dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_json(path: Path) -> Dict:
    return json.loads(Path(path).read_text())


def save_dataframe_csv(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_dataframe_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def save_records_json(records: List[Dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2))
    return path


def load_records_json(path: Path) -> List[Dict]:
    return json.loads(Path(path).read_text())


def save_run_bundle(base_path: Path, metrics: Dict, cases: List[Dict]) -> Dict[str, str]:
    base_path = Path(base_path)
    metrics_path = base_path.with_name(base_path.name + "_metrics.json")
    cases_path = base_path.with_name(base_path.name + "_cases.json")
    save_json(metrics_path, metrics)
    save_records_json(cases, cases_path)
    return {"metrics_path": str(metrics_path), "cases_path": str(cases_path)}


def load_run_bundle(base_path: Path) -> Tuple[Dict, List[Dict]]:
    base_path = Path(base_path)
    metrics_path = base_path.with_name(base_path.name + "_metrics.json")
    cases_path = base_path.with_name(base_path.name + "_cases.json")
    return load_json(metrics_path), load_records_json(cases_path)


def run_bundle_exists(base_path: Path) -> bool:
    base_path = Path(base_path)
    return (
        base_path.with_name(base_path.name + "_metrics.json").exists()
        and base_path.with_name(base_path.name + "_cases.json").exists()
    )


def save_model_checkpoint(model, path: Path, extra: Optional[Dict] = None, optimizer=None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": model.state_dict(), "extra": extra or {}}
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)
    return path


def load_model_checkpoint(model, path: Path, strict: bool = False, map_location: str = "cpu", optimizer=None):
    _map = (lambda storage, loc: storage) if str(map_location) == "cpu" else map_location
    try:
        payload = torch.load(Path(path), map_location=_map, weights_only=False)
    except TypeError:
        payload = torch.load(Path(path), map_location=_map)
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    try:
        model.load_state_dict(state_dict, strict=strict)
    except RuntimeError as exc:
        msg = str(exc)
        if "Loading a quantized checkpoint into non-quantized Linear8bitLt" in msg and torch.cuda.is_available():
            print("[load_model_checkpoint] retrying after model.cuda() for Linear8bitLt quantized checkpoint")
            model = model.cuda()
            model.load_state_dict(state_dict, strict=strict)
        else:
            raise
    extra = payload.get("extra", {}) if isinstance(payload, dict) else {}
    if optimizer is not None and isinstance(payload, dict) and payload.get("optimizer_state") is not None:
        try:
            import copy

            opt_state = copy.deepcopy(payload["optimizer_state"])
            target = next((parameter.device for parameter in model.parameters() if parameter is not None), torch.device("cpu"))
            for param_state in opt_state.get("state", {}).values():
                for k, v in param_state.items():
                    if isinstance(v, torch.Tensor):
                        param_state[k] = v.to(target)
            optimizer.load_state_dict(opt_state)
            if isinstance(extra, dict):
                extra = {**extra, "optimizer_state_loaded": True}
        except Exception as exc:
            print(f"[load_model_checkpoint] optimizer state skipped: {exc}")
            if isinstance(extra, dict):
                extra = {
                    **extra,
                    "optimizer_state_loaded": False,
                    "optimizer_state_error": repr(exc),
                }
    return extra
