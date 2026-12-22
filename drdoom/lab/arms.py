"""What makes two A/B arms different: code, declared environment, and the files that environment points at."""
from __future__ import annotations

import os
from typing import Any, Dict, List

from drdoom import util
from drdoom.ledger.core import Refused


def env_files(env: Dict[str, str]) -> Dict[str, str]:
    """Hash of every file an environment value points at (e.g. AITER_CONFIG_GEMM_BF16=/x/tuned.csv), so that
    editing the table under an unchanged path is seen as a different candidate."""
    return {k: util.sha256_file(v) for k, v in sorted(env.items())
            if os.path.isabs(str(v)) and os.path.isfile(str(v))}


def identity(arm: Dict[str, Any], declared_env: List[str]) -> Dict[str, Any]:
    env = arm.get("env") or {}
    return {"repos": arm.get("commits") or arm.get("repos", {}),
            "overlays": [],  # retired feature; kept so that sampling caps of older verdicts still match
            "env": {k: env.get(k) for k in sorted(declared_env)},
            "files": arm.get("file_hashes", {})}


def assert_legs_differ(ref: Dict[str, Any], cand: Dict[str, Any], declared_env: List[str]) -> Dict[str, Any]:
    a, b = identity(ref, declared_env), identity(cand, declared_env)
    diffs = [k for k in a if a[k] != b[k]]
    if not diffs:
        raise Refused("assert_legs_differ: reference and candidate are identical in code, declared env and "
                      "files — this would measure baseline vs baseline")
    return {"differs_in": diffs}
