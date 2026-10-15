import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml

SETTINGS_YML_PATH = Path(__file__).with_suffix(".yml")


@lru_cache(maxsize=1)
def load_settings() -> dict:
    if not SETTINGS_YML_PATH.exists():
        return {}
    return yaml.safe_load(SETTINGS_YML_PATH.read_text()) or {}


def _get_path_setting(key: str, fallback: str = "") -> Path:
    settings = load_settings()
    env_name = (settings.get("env_overrides") or {}).get(key)
    override = os.environ.get(env_name) if env_name else None
    raw_value = override or (settings.get("paths") or {}).get(key) or fallback
    if not raw_value:
        raise KeyError(f"Missing path setting '{key}' — set it in settings.yml or via env var")
    return Path(raw_value).expanduser()


def _optional_path_setting(key: str) -> Optional[Path]:
    try:
        return _get_path_setting(key)
    except KeyError:
        return None


try:
    DEFAULT_WORKSPACE_ROOT: Path = _get_path_setting("workspace_root")
    DEFAULT_CACHE_BASE: Path = _get_path_setting("cache_base")
    DEFAULT_VICUNA_PATH: Optional[Path] = _optional_path_setting("vicuna_model")
    DEFAULT_XRAYGPT_CKPT: Optional[Path] = _optional_path_setting("xraygpt_ckpt")
except Exception as _settings_exc:
    import warnings
    warnings.warn(f"CXRayGPT settings.yml not loaded: {_settings_exc}")
    DEFAULT_WORKSPACE_ROOT = Path(".")
    DEFAULT_CACHE_BASE = Path(".")
    DEFAULT_VICUNA_PATH = None
    DEFAULT_XRAYGPT_CKPT = None


def get_cache_base() -> Path:
    return _get_path_setting("cache_base")

