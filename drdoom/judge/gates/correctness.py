"""Correctness gate: the task's frozen correctness command, run in the arm's clean worktree."""
from __future__ import annotations

from typing import Any, Dict

from drdoom.judge.gates import result


def evaluate(run_result: Any, cmd: str) -> Dict[str, Any]:
    if not cmd:
        return result("correctness", "unvalidated", {"reason": "no correctness command configured"})
    if run_result is None:
        return result("correctness", "unvalidated", {"reason": "not run"})
    if run_result.timed_out:
        return result("correctness", "fail", {"reason": "timeout", "log": run_result.log})
    if run_result.rc == 0:
        return result("correctness", "pass", {"log": run_result.log})
    return result("correctness", "fail", {"rc": run_result.rc, "log": run_result.log,
                                          "tail": run_result.output[-800:]})
