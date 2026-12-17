"""Lever-ladder ranking and the below-target gate (spec §4.3)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

PROMOTE_FACTOR = 3.0  # [inferred] calibrate from prediction-vs-measured history


def _gain(c: Dict[str, Any]) -> Optional[float]:
    return (c.get("ceiling") or {}).get("gain")


def by_ladder(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    base = sorted(candidates, key=lambda c: (c["tier"], -c.get("score", 0.0), c["id"]))
    promoted = []
    for c in base:
        lower = [x.get("score", 0.0) for x in candidates if x["tier"] < c["tier"]]
        if not lower:
            continue
        best = max(lower)
        if c.get("score", 0.0) > 0 and c["score"] >= PROMOTE_FACTOR * best:
            promoted.append(c)
    promoted.sort(key=lambda c: (-c["score"], c["tier"], c["id"]))
    pids = {id(c) for c in promoted}
    order = promoted + [c for c in base if id(c) not in pids]
    return {"order": [c["id"] for c in order], "promoted": [c["id"] for c in promoted]}


def gate_below_target(candidates: List[Dict[str, Any]], target_gain: Optional[float]) -> Dict[str, Any]:
    """Hard gate only when at least one `bound` ceiling exists and their union is below target;
    estimates below target produce a soft warning. Union approximated as 1 - prod(1 - g)."""

    def union(gs: List[float]) -> float:
        p = 1.0
        for g in gs:
            p *= (1.0 - min(max(g, 0.0), 1.0))
        return 1.0 - p

    bounds = [_gain(c) for c in candidates if c["ceiling"]["kind"] == "bound" and _gain(c) is not None]
    ests = [_gain(c) for c in candidates if c["ceiling"]["kind"] in ("bound", "estimate") and _gain(c) is not None]
    n_unknown = sum(1 for c in candidates if _gain(c) is None)
    out: Dict[str, Any] = {
        "target_gain": target_gain,
        "bound_union": round(union(bounds), 6) if bounds else None,
        "estimate_union": round(union(ests), 6) if ests else None,
        "n_bound": len(bounds), "n_unknown": n_unknown,
        "hard_gate": False, "soft_warning": False, "reason": "",
        "method": "1 - prod(1 - g) over candidates (approximation of the exclusive-partition union)",
    }
    if target_gain is None:
        out["reason"] = "no target_gain"
        return out
    if bounds and out["bound_union"] < target_gain:
        out["hard_gate"] = True
        out["reason"] = "bound ceilings union %.4f < target %.4f (%d candidate(s) with unknown ceiling)" % (
            out["bound_union"], target_gain, n_unknown)
    elif not bounds:
        out["reason"] = "no provable (bound) ceiling; cannot hard-gate"
    if not out["hard_gate"] and (out["estimate_union"] is None or out["estimate_union"] < target_gain):
        out["soft_warning"] = True
        out["reason"] = (out["reason"] + "; " if out["reason"] else "") + "estimate union %s < target %.4f" % (
            out["estimate_union"], target_gain)
    return out


def rank(candidates: List[Dict[str, Any]], target_gain: Optional[float] = None) -> Dict[str, Any]:
    lad = by_ladder(candidates)
    pct = sorted(candidates, key=lambda c: (-(c.get("pct_gpu") if c.get("pct_gpu") is not None else -1.0), c["id"]))
    gain = sorted(candidates, key=lambda c: (_gain(c) is None, -(_gain(c) or 0.0), c["id"]))
    out = {
        "by_ladder": lad["order"],
        "promoted": lad["promoted"],
        "by_pct_gpu": [c["id"] for c in pct],
        "by_gain": [c["id"] for c in gain],
        "disagreements": [],
        "gate": gate_below_target(candidates, target_gain),
    }
    if pct and gain and pct[0]["id"] != gain[0]["id"]:
        a, b = pct[0], gain[0]
        why = []
        if a.get("pct_gpu") is not None and _gain(a) is not None and _gain(a) < (a["pct_gpu"] / 100.0) * 0.5:
            why.append("%s 占 GPU 时间多，但可获得的收益只是其中一小部分（离 roofline 近或被多 stream 隐藏）" % a["id"])
        if _gain(a) is None:
            why.append("%s 的上限未知" % a["id"])
        if b.get("pct_gpu") is None:
            why.append("%s 的收益来自空闲 / launch 间隙，不体现在 %%GPU 里" % b["id"])
        out["disagreements"].append({"top_by_pct": a["id"], "top_by_gain": b["id"],
                                     "why": why or ["两张表的口径不同：%GPU 是 kernel 时间占比，收益是上限估计"]})
    return out
