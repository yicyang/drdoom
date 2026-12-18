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
    keys = sorted({k for w in refs + cands for k in w})
    mism: List[Dict[str, Any]] = []
    varies: Dict[str, Dict[str, float]] = {}
    for k in keys:
        rv = [w.get(k) for w in refs]
        if any(v is None for v in rv):
            mism.append({"arm": "reference", "unit": rv.index(None), "key": k, "want": None, "got": None})
            continue
        lo, hi = min(rv), max(rv)
        # A counter that already differs between reference units is workload noise of the bench itself
        # (e.g. client-side random prompt lengths): judge the candidate against the reference's own band.
        if hi > lo:
            half = (hi - lo) / 2.0
            varies[k] = {"min": lo, "max": hi}
            lo, hi = lo - half, hi + half
        tol = rtol * max(abs(lo), abs(hi), 1e-12)
        for i, w in enumerate(cands):
            got = w.get(k)
            if got is None or got < lo - tol or got > hi + tol:
                mism.append({"arm": "candidate", "unit": i, "key": k,
                             "want": rv[0] if lo == hi else [lo, hi], "got": got})
    detail = {"keys": keys, "rtol": rtol, "units": {"ref": len(refs), "cand": len(cands)}}
    if varies:
        detail["reference_varies"] = varies
    if mism:
        return result("work", "fail", dict(detail, reason="work not conserved: the arms did different "
                                           "amounts of work", mismatches=mism[:10]))
    return result("work", "pass", detail)
