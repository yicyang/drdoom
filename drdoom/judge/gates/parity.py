"""Numeric parity gate for kernel/layer/step: a task command comparing candidate vs reference.

Contract: the parity command runs in the candidate worktree with DRDOOM_REF_<REPO> pointing to the
reference worktree; exit 0 = pass, 1 = fail, 3 = n/a because the reference arm is itself
nondeterministic (then the accuracy smoke becomes required), anything else = unvalidated.
"""
from __future__ import annotations

from typing import Any, Dict

from drdoom.judge.gates import result


def evaluate(run_result: Any, cmd: str, level: str, numerics_change: str = "forbid",
             has_accuracy: bool = False) -> Dict[str, Any]:
    if level == "kernel":
        return result("parity", "n/a", {"na_ok": True, "reason": "kernel level uses correctness"})
    if not cmd and numerics_change == "allowed" and has_accuracy:
        return result("parity", "n/a", {"na_ok": True, "reason": "numerics_change_allowed",
                                        "note": "outputs may differ by design (gates.parity.numerics_change); "
                                                "acceptance rests on commands.accuracy"})
    if not cmd:
        return result("parity", "unvalidated", {"reason": "no parity command configured"})
    if run_result is None:
        return result("parity", "unvalidated", {"reason": "not run"})
    if run_result.timed_out:
        return result("parity", "unvalidated", {"reason": "timeout"})
    if run_result.rc == 0:
        return result("parity", "pass", {"log": run_result.log})
    if run_result.rc == 3:
        return result("parity", "n/a", {"na_ok": True, "reason": "baseline_nondeterministic",
                                        "smoke_required": True, "log": run_result.log})
    if run_result.rc == 1:
        return result("parity", "fail", {"log": run_result.log, "tail": run_result.output[-800:]})
    return result("parity", "unvalidated", {"rc": run_result.rc, "log": run_result.log})
