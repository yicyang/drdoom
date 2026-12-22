"""Is DrDoom getting better? Per-task indicators in time order, from the ledgers. Observational: tasks
differ in difficulty, so a trend here is a question to look into, not proof."""
from __future__ import annotations

from typing import Any, Dict, List

from drdoom.evolve import calibrate, distill, friction, history
from drdoom.recon import kb
from drdoom.util import median

MIN_TREND = 6


def row(h: Dict[str, Any], task_dir: str, cards: List[Dict[str, Any]]) -> Dict[str, Any]:
    evs = h["events"]
    t0 = evs[0].get("ts") or 0
    outs = history.outcomes(h)
    first = next((e for e in evs if e["kind"] == "verify" and e["data"].get("verdict") in history.DECIDED), None)
    errs = [abs(o["gain"] - o["expect"]) for o in outs if history.usable(o) and not o["informed"]]
    return {"task": h["id"], "level": h["cfg"]["metric"]["level"], "start": evs[0].get("t"),
            "first_verdict_h": round((first["ts"] - t0) / 3600.0, 2) if first else None,
            "plans": len(outs), "closed": sum(1 for o in outs if o["closed"]),
            "revoked": sum(1 for e in evs if e["kind"] == "ms.revoke"),
            "blind_error": median(errs) if errs else None,
            "friction": len(friction.of_task(h, task_dir)),
            "asked": sum(1 for e in evs if e["kind"] == "brief" and e["data"].get("ask")),
            "lessons": len(distill.candidates(h, cards)), "open_lessons": len(distill.pending(h, cards)),
            "suggested": len({c for e in evs if e["kind"] == "kb.suggested" for c in e["data"].get("cards") or []}),
            "ungraded": len(distill.ungraded_cards(h))}


def trend(rows: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    """First half against second half; silent below MIN_TREND tasks."""
    vals = [r[key] for r in rows if r.get(key) is not None]
    if len(vals) < MIN_TREND:
        return {"n": len(vals)}
    k = len(vals) // 2
    return {"n": len(vals), "first": median(vals[:k]), "second": median(vals[-k:])}


def summary(hist: List[Dict[str, Any]], dirs: Dict[str, str], cards: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows = [row(h, dirs[h["id"]], cards) for h in hist]
    closed, revoked = sum(r["closed"] + r["revoked"] for r in rows), sum(r["revoked"] for r in rows)
    lo, hi = calibrate.wilson(revoked, closed)
    loop = {"lessons": sum(r["lessons"] for r in rows), "suggested": sum(r["suggested"] for r in rows),
            "promoted": sum(1 for c in cards if c["meta"].get("promoted") and not kb.promotable(c["meta"]))}
    loop["settled"] = loop["lessons"] - sum(r["open_lessons"] for r in rows)
    loop["graded"] = loop["suggested"] - sum(r["ungraded"] for r in rows)
    return {"tasks": rows, "loop": loop, "backtest": calibrate.backtest(calibrate.observations(hist)),
            "revoked": {"k": revoked, "n": closed, "lo": lo, "hi": hi},
            "trends": {k: trend(rows, k) for k in ("first_verdict_h", "blind_error", "friction", "asked")}}
