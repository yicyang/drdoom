"""Cross-task history: what was predicted, tried and decided in every task (read-only over the ledgers)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from drdoom.ledger import core
from drdoom.recon.kb import tokens

DECIDED = ("accepted", "flat", "regressed", "stack")


def load(exclude: Tuple[str, ...] = ()) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Every readable task as {"id", "cfg", "events"}, oldest first, plus the ids that could not be read."""
    out, bad = [], []
    for tid in core.list_tasks():
        if tid in exclude:
            continue
        try:
            t = core.Task(tid)
            evs = [e for e in t.events.read() if e.get("kind") != "_malformed"]
            if evs:
                h = {"id": tid, "cfg": t.cfg, "events": evs}
                outcomes(h)  # a ledger we cannot interpret is reported here, not in the middle of a plan
                out.append(h)
        except Exception:  # one broken task directory must not take the others down
            bad.append(tid)
    out.sort(key=lambda h: h["events"][0].get("ts") or 0)
    return out, bad


def _self_test(tries: List[Dict[str, Any]], lanes: List[str], before: int) -> Optional[Dict[str, Any]]:
    for e in reversed(tries):
        d = e["data"]
        if e["seq"] < before and d.get("lane") in lanes and d.get("status") == "ok" and d.get("self_r"):
            return d
    return None


def outcomes(h: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One record per planned milestone: prediction, last official verdict, self-test, fate.

    A plan that re-registers the same unfinished lanes replaces the earlier one (``repeats`` counts them),
    so a re-verified candidate is one observation, not two."""
    evs = h["events"]
    level = h["cfg"]["metric"]["level"]
    tries = [e for e in evs if e["kind"] == "try"]
    preps = {v: e for e in evs if e["kind"] == "ms.prep"
             for v in (e["data"].get("verify_ids") or [e["data"].get("verify_id")])}
    revoked = {e["data"].get("n") for e in evs if e["kind"] == "ms.revoke"}
    plans = [e for e in evs if e["kind"] == "ms.plan" and not e["data"].get("bootstrap")]
    out: List[Dict[str, Any]] = []
    closed_r = 1.0
    for i, p in enumerate(plans):
        end = plans[i + 1]["seq"] if i + 1 < len(plans) else math.inf
        mine = [e for e in evs if p["seq"] < e["seq"] < end and e["data"].get("n") == p["data"].get("n")]
        lanes = list(p["data"].get("lanes") or [])
        incs = [e for e in mine if e["kind"] == "verify" and e["data"].get("kind", "inc") == "inc"
                and e["data"].get("verdict") not in ("void", None)]
        v = incs[-1]["data"] if incs else None
        close = next((e for e in mine if e["kind"] == "ms.close"), None)
        drop = next((e for e in mine if e["kind"] == "ms.drop"), None)
        rec: Dict[str, Any] = {
            "task": h["id"], "seq": p["seq"], "n": p["data"].get("n"), "title": p["data"].get("title") or "",
            "level": level, "category": p["data"].get("category") or h["cfg"].get("category"), "lanes": lanes,
            "expect": p["data"].get("expect"), "verdict": v and v.get("verdict"),
            "gain": v["r"] - 1.0 if v and v.get("r") is not None else None,
            "noise": v and v.get("noise"), "thr": v and v.get("thr"), "verify_id": v and v.get("verify_id"),
            "closed": bool(close) and p["data"].get("n") not in revoked,
            "dropped": bool(drop), "why": (drop or {"data": {}})["data"].get("why") or "", "repeats": 0,
            # an expectation written after a self-test on the same lane is a reading, not a prediction
            "informed": _self_test(tries, lanes, p["seq"]) is not None}
        if v:
            prep = preps.get(v.get("verify_id"))
            st = _self_test(tries, [prep["data"].get("lane")], prep["seq"]) if prep else None
            if st and v.get("r"):
                cum = next((e["data"].get("r") for e in reversed(mine) if e["kind"] == "verify"
                            and e["data"].get("kind") == "cum" and e["data"].get("r")), None)
                # self_r is measured against the frozen baseline: compare with the cumulative official ratio
                rec.update(self_r=st["self_r"], official_cum=cum or closed_r * v["r"],
                           self_bench=st.get("bench") or "bench")
        if rec["closed"] and v and v.get("r"):
            closed_r *= v["r"]
        prev = next((o for o in reversed(out) if o["lanes"] and o["lanes"] == lanes and not o["closed"]), None)
        if prev:
            rec["repeats"] = prev["repeats"] + 1
            # the first expectation is the prediction; later ones already saw a verdict
            if prev["gain"] is not None:
                rec["expect"], rec["informed"] = prev["expect"], prev["informed"]
            out.remove(prev)
        out.append(rec)
    return out


def usable(o: Dict[str, Any]) -> bool:
    """Counts toward calibration: resolved, a real prediction, and not an accepted result nobody closed
    (an unreviewed or blocked win is not evidence)."""
    return (o["verdict"] in DECIDED and bool(o["expect"]) and o["expect"] > 0 and o["gain"] is not None
            and (o["verdict"] != "accepted" or o["closed"]))


def attempts(hist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Failures any task recorded: dead-end notes and dropped plans, minus those later found to be wrong."""
    out = []
    for h in hist:
        wrong = {r for e in h["events"] if e["kind"] == "evolve.resolve" and e["data"].get("as") == "wrong"
                 for r in (e["data"].get("refs") or [])}
        for e in h["events"]:
            if e["kind"] == "note" and e["data"].get("kind") == "deadend" and "#%d" % e["seq"] not in wrong:
                out.append({"task": h["id"], "seq": e["seq"], "source": "note", "grade": "self-reported",
                            "text": e["data"].get("text") or ""})
        for o in outcomes(h):
            if o["dropped"] and not o["closed"] and "#%d" % o["seq"] not in wrong:
                res = "%s %+.1f%%" % (o["verdict"], o["gain"] * 100) if o["gain"] is not None else "未验收"
                out.append({"task": h["id"], "seq": o["seq"], "source": "plan",
                            "grade": "paired" if o["verdict"] in DECIDED else "self-reported",
                            "text": "%s（%s）%s" % (o["title"], res, "：" + o["why"] if o["why"] else "")})
    return out


def recall(text: str, hist: List[Dict[str, Any]], limit: int = 3, min_score: float = 0.25) -> List[Dict[str, Any]]:
    """Past failures that share the distinctive words of ``text``: IDF-weighted share of the query covered."""
    items = [dict(a, _tok=tokens(a["text"])) for a in attempts(hist)]
    q = tokens(text)
    if not items or not q:
        return []
    n = len(items)
    df = {w: sum(1 for a in items if w in a["_tok"]) for w in q}
    # words no failure ever mentioned say little about similarity: count them at a quarter
    idf = {w: math.log((n + 1.0) / (df[w] + 0.5)) * (1.0 if df[w] else 0.25) for w in q}
    total = sum(idf.values())
    seen: List[set] = []
    out = []
    for a in sorted(items, key=lambda a: (-sum(idf[w] for w in q & a["_tok"]), -a["seq"])):
        common = q & a["_tok"]
        score = sum(idf[w] for w in common) / total if total > 0 else 0.0
        if score < min_score or len(common) < 2:
            continue
        if any(len(a["_tok"] & s) >= 0.8 * min(len(a["_tok"]), len(s)) for s in seen):
            continue  # the same note recorded twice
        seen.append(a["_tok"])
        out.append({"task": a["task"], "seq": a["seq"], "source": a["source"], "text": a["text"],
                    "grade": a["grade"], "score": round(score, 2)})
        if len(out) >= limit:
            break
    return out
