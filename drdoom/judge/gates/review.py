"""Independent review trigger when measured gain greatly exceeds the prediction."""
from __future__ import annotations

from typing import Any, Dict, Optional

from drdoom.judge.gates import result


def needed(expect: Optional[float], measured_r: Optional[float], ratio: float = 2.0) -> bool:
    """expect and measured are relative gains (0.10 = +10%)."""
    if expect is None or measured_r is None or expect <= 0:
        return False
    return (measured_r - 1.0) > ratio * expect


def record(outcome: str, note: str, reviewer: str) -> Dict[str, Any]:
    res = {"second-order": "pass", "confirmed": "pass", "corrupt": "fail", "measurement": "fail"}.get(
        outcome, "unvalidated")
    return result("review", res, {"outcome": outcome, "note": note, "reviewer": reviewer})
