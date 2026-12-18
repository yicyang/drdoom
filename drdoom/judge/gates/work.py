"""Workload-conservation gate: the candidate must do the same work as the reference (DD_WORK counters).

A speed-up that comes from serving fewer requests, emitting fewer tokens or skipping cases is not a
speed-up (StackEvolve's workload-conservation counters; docs/PRIOR-ART.md)."""
from __future__ import annotations

from typing import Any, Dict, List

from drdoom.judge.gates import result


def evaluate(units: List[Dict[str, Any]], ref: str, cand: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    rtol = float(((cfg.get("gates") or {}).get("work") or {}).get("rtol", 0.0))
    ok = [u for u in units if u.get("status") == "ok"]
    if not any(u.get("work") for u in ok):
        return result("work", "n/a", {"reason": "bench prints no DD_WORK counters", "na_ok": True})
    refs = [u.get("work") or {} for u in ok if u.get("arm") == ref]
    cands = [u.get("work") or {} for u in ok if u.get("arm") == cand]
    if not refs or not cands:
        return result("work", "unvalidated", {"reason": "no ok units for one of the arms"})
    baseline: Dict[str, float] = {}
    for w in refs:
        for k, v in w.items():
            baseline.setdefault(k, v)
    mism = []
    for label, group in (("reference", refs), ("candidate", cands)):
        for i, w in enumerate(group):
            for k in sorted(set(baseline) | set(w)):
                want, got = baseline.get(k), w.get(k)
                if want is None or got is None or abs(got - want) > rtol * max(abs(want), 1e-12):
                    mism.append({"arm": label, "unit": i, "key": k, "want": want, "got": got})
    detail = {"keys": sorted(baseline), "rtol": rtol, "units": {"ref": len(refs), "cand": len(cands)}}
    if mism:
        return result("work", "fail", dict(detail, reason="work not conserved: the arms did different "
                                           "amounts of work", mismatches=mism[:10]))
    return result("work", "pass", detail)
