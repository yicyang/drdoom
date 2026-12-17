"""Global configuration: $DOOM_HOME/config.json overlaid by DOOM_* environment variables."""
from __future__ import annotations

import os
from typing import Any, Dict

from . import util

DEFAULT_HOME = "/root/workspace/.doomsday"

CONFIG_DEFAULTS: Dict[str, Any] = {
    "lease_dir": "",  # default: $DOOM_HOME/locks
    "amdsmi_cmd": "amd-smi",
    "rocmsmi_cmd": "rocm-smi",
    "rocprof_cmd": "rocprofv3",
    "notify": {"url": "", "format": "json", "dry_run": False},
    "runtime": "auto",  # claude | copilot | auto
    "trace_quota_gb": 20,
    "pmc_auto_approve": False,
}


def home() -> str:
    h = os.environ.get("DOOM_HOME") or DEFAULT_HOME
    os.makedirs(h, exist_ok=True)
    return h


def tasks_dir() -> str:
    d = os.path.join(home(), "tasks")
    os.makedirs(d, exist_ok=True)
    return d


def config_path() -> str:
    return os.path.join(home(), "config.json")


def load() -> Dict[str, Any]:
    cfg = util.deep_merge(CONFIG_DEFAULTS, util.read_json(config_path(), {}) or {})
    # DOOM_AMDSMI_CMD -> amdsmi_cmd ; DOOM_NOTIFY__URL -> notify.url
    for k, v in os.environ.items():
        if not k.startswith("DOOM_") or k in ("DOOM_HOME", "DOOM_SEED", "DOOM_TEST_GPU"):
            continue
        key = k[5:].lower().replace("__", ".")
        util.set_path(cfg, key, util.parse_value(v))
    return cfg


def lease_dir() -> str:
    d = load().get("lease_dir") or os.path.join(home(), "locks")
    os.makedirs(d, exist_ok=True)
    return d


def save_key(dotted: str, value: Any) -> Dict[str, Any]:
    raw = util.read_json(config_path(), {}) or {}
    util.set_path(raw, dotted, value)
    util.write_json(config_path(), raw)
    return raw
