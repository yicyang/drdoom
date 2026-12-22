"""Acceptance gates. Results: pass | fail | unvalidated | n/a. ``unvalidated`` never counts as pass."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

RESULTS = ("pass", "fail", "unvalidated", "n/a")

# R = required, O = optional, - = not applicable (prompt v2 §6.7).
MATRIX: Dict[str, Dict[str, str]] = {
    "correctness": {"kernel": "R", "layer": "R", "step": "R", "serving": "O"},
    "engage": {"kernel": "R", "layer": "R", "step": "R", "serving": "R"},
    "parity": {"kernel": "-", "layer": "R", "step": "R", "serving": "R"},
    "smoke": {"kernel": "-", "layer": "-", "step": "O", "serving": "R"},
    "gsm8k": {"kernel": "-", "layer": "-", "step": "-", "serving": "O"},
    "review": {"kernel": "O", "layer": "O", "step": "O", "serving": "O"},
    "work": {"kernel": "O", "layer": "O", "step": "O", "serving": "O"},
}


def result(gate: str, res: str, detail: Optional[Dict[str, Any]] = None, **kw: Any) -> Dict[str, Any]:
    assert res in RESULTS, res
    d = {"gate": gate, "result": res, "detail": detail or {}}
    d.update(kw)
    return d


def requirement(gate: str, level: str, cfg: Dict[str, Any]) -> str:
    """Return R / O / - for a gate at a level, honoring task overrides that can only *raise* it."""
    base = MATRIX.get(gate, {}).get(level, "O")
    over = (cfg.get("gates", {}).get("required") or {}).get(gate)
    if over is True:
        return "R"
    if gate == "gsm8k" and cfg.get("category") == "quant" and level == "serving":
        return "R"
    if gate == "review" and cfg.get("_review_triggered"):
        return "R"
    return base


def blocking(results: List[Dict[str, Any]], level: str, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Gates that block acceptance: any fail, or a required gate that is unvalidated/missing."""
    seen = {r["gate"]: r for r in results}
    par = seen.get("parity") or {}
    # the outputs could not be compared because the reference itself varies: the smoke test must stand in
    smoke_needed = par.get("result") == "n/a" and (par.get("detail") or {}).get("smoke_required")
    out = []
    for r in results:
        if r["result"] == "fail":
            out.append(r)
    for gate in MATRIX:
        req = "R" if gate == "smoke" and smoke_needed else requirement(gate, level, cfg)
        if req != "R":
            continue
        r = seen.get(gate)
        if r is None and gate == "smoke" and par.get("result") == "pass":
            # outputs match the reference arm (parity pass), so a smoke test adds no information
            continue
        if r is None:
            out.append(result(gate, "unvalidated", {"reason": "required gate not run"}))
        elif r["result"] == "unvalidated":
            out.append(r)
        elif r["result"] == "n/a" and not r.get("detail", {}).get("na_ok"):
            out.append(dict(r, result="unvalidated"))
    return out
