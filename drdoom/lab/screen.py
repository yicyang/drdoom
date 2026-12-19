"""Same-lease screens: run one command under several environment variants on one GPU lease.

Unpaired screens on different leases mix the lever with the GPU pair (~2% on an 8-GPU MI308X
host); a screen holds one lease for every unit and interleaves the variants (ABBA by round), so a
1-2% lever is visible before an official paired A/B. Each unit is a recorded run; the summary is a
per-variant median of the primary metric, a ratio to the first variant, and constraint checks
(``--require "mean_tpot_ms<=21"``) that pick the best feasible variant, e.g. for a concurrency
sweep under a latency SLA. Screens are diagnostics: never a substitute for ``doom ms prep``.
"""
from __future__ import annotations

import re
import statistics
from typing import Any, Dict, List, Optional, Tuple

from drdoom.ledger import protocol

_REQ = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_./\-]*)\s*(<=|>=|<|>|==)\s*([-+0-9.eE]+)\s*$")
_OPS = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b,
        ">": lambda a, b: a > b, "==": lambda a, b: a == b}


def parse_variant(spec: str) -> Tuple[str, Dict[str, str]]:
    """``"name:K=V,K2=V2"`` (or ``"K=V,..."``, named by its text; ``"name:"`` is an empty env)."""
    name, sep, rest = spec.partition(":")
    if not sep or "=" in name:
        name, rest = spec, spec
    env: Dict[str, str] = {}
    for part in (p for p in rest.split(",") if p.strip()):
        if "=" not in part:
            raise ValueError("variant %r: %r is not K=V" % (spec, part))
        k, v = part.split("=", 1)
        env[k.strip()] = v.strip()
    if not name.strip():
        raise ValueError("variant %r has no name" % spec)
    return name.strip(), env


def parse_require(spec: str) -> Tuple[str, str, float]:
    m = _REQ.match(spec)
    if not m:
        raise ValueError("requirement %r is not KEY<=VALUE (ops <= >= < > ==)" % spec)
    return m.group(1), m.group(2), float(m.group(3))


def schedule(names: List[str], rounds: int) -> List[Tuple[int, str]]:
    """Round r runs the variants forward when r is even and backward when odd (ABBA for two), so
    a drift over the screen (thermal, cache, neighbours) does not favour one variant."""
    out: List[Tuple[int, str]] = []
    for r in range(rounds):
        out.extend((r, n) for n in (names if r % 2 == 0 else list(reversed(names))))
    return out


def unit_values(text: str) -> Dict[str, float]:
    """All numeric DD_METRIC (``case/metric`` and bare ``metric``) and DD_INFO values of one unit."""
    res = protocol.parse(text)
    vals: Dict[str, float] = {}
    for m in res.metrics:
        key = m.get("metric") or m.get("case")
        vals["%s/%s" % (m["case"], key)] = m["value"]
        vals.setdefault(key, m["value"])
    for i in res.infos:
        if "key" in i:
            try:
                vals.setdefault(i["key"], float(i.get("value", "")))
            except ValueError:
                pass
    return vals


def summarize(units: List[Dict[str, Any]], names: List[str], metric: str, direction: str = "max",
              requires: Optional[List[str]] = None) -> Dict[str, Any]:
    """``units``: [{"variant", "round", "ok", "values"}]. Per variant: the primary metric's values
    and median, median ratio to the first variant, per-requirement median and pass/fail; ``best``
    is the feasible variant with the best median (None when none is feasible or measured)."""
    reqs = [parse_require(r) for r in (requires or [])]
    per: Dict[str, Any] = {}
    for n in names:
        us = [u for u in units if u["variant"] == n]
        good = [u for u in us if u.get("ok") and metric in u.get("values", {})]
        vals = [u["values"][metric] for u in good]
        v: Dict[str, Any] = {"units": len(us), "failed": len(us) - len(good), "values": vals,
                             "median": statistics.median(vals) if vals else None}
        checks = []
        for key, op, bound in reqs:
            got = [u["values"][key] for u in good if key in u["values"]]
            med = statistics.median(got) if got else None
            checks.append({"require": "%s%s%g" % (key, op, bound), "median": med,
                           "ok": med is not None and _OPS[op](med, bound)})
        v["requires"] = checks
        v["feasible"] = v["median"] is not None and all(c["ok"] for c in checks)
        per[n] = v
    base = per[names[0]]["median"] if names else None
    for n in names:
        med = per[n]["median"]
        per[n]["vs_first"] = (med / base) if (med is not None and base) else None
    feas = [n for n in names if per[n]["feasible"]]
    best = None
    if feas:
        pick = max if direction == "max" else min
        best = pick(feas, key=lambda n: per[n]["median"])
    return {"metric": metric, "direction": direction, "variants": per, "order": names, "best": best,
            "requires": requires or []}


def render(summary: Dict[str, Any]) -> str:
    lines = ["screen：%s（%s 更好），同一 lease，交错顺序" % (
        summary["metric"], "越大" if summary["direction"] == "max" else "越小")]
    for n in summary["order"]:
        v = summary["variants"][n]
        med = "-" if v["median"] is None else "%.4f" % v["median"]
        ratio = "" if v["vs_first"] is None else " (%+.1f%%)" % ((v["vs_first"] - 1) * 100)
        req = "; ".join("%s: %s %s" % (c["require"], "-" if c["median"] is None else "%.3g" % c["median"],
                                        "ok" if c["ok"] else "FAIL") for c in v["requires"])
        vals = ", ".join("%.4f" % x for x in v["values"])
        lines.append("  %-24s median %s%s  [%s]%s%s" % (
            n, med, ratio, vals, "  失败 %d" % v["failed"] if v["failed"] else "", ("  " + req) if req else ""))
    if summary["requires"]:
        lines.append("满足约束的最优：%s" % (summary["best"] or "无"))
    lines.append("注意：这是诊断性筛选，不能替代 doom ms prep 的配对 A/B。")
    return "\n".join(lines)
