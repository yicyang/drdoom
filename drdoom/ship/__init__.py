"""Human-facing reports.

Everything here is computed only from ``events.jsonl`` (and raw files under ``runs/``), see DESIGN §3.
``View`` is the shared read-only projection of an event list used by learn/final/entry/serve.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from drdoom import util

PROGRESS_KINDS = ("try", "unit", "verify", "gate", "freeze", "preflight", "profile", "analyze", "triage",
                  "ms.plan", "ms.prep", "ms.review", "ms.close", "ms.push", "ms.drop", "ms.revoke", "lane.new",
                  "overlay.apply", "overlay.drop", "learn", "report")
REPORT_KINDS = ("brief", "learn", "report")
WARN_VERDICTS = ("stack", "void", "noisy", "drift")

_UNIT_SUFFIX = [("_us", "µs"), ("_ms", "ms"), ("_ns", "ns"), ("_s", "s"), ("tok_s", "tok/s"), ("tokps", "tok/s"),
                ("_qps", "req/s"), ("qps", "req/s"), ("_gbps", "GB/s"), ("_tflops", "TFLOPS"), ("_pct", "%")]
_MAX_HINTS = ("tok_s", "tokps", "qps", "throughput", "tput", "tflops", "gbps", "bw", "speedup")


def as_ratio(x: Any) -> Optional[float]:
    """Normalize an expectation / measurement to a ratio (1.10 == +10%).

    Accepts ratios (1.1), fractions (0.1), strings ('+10%', '1.1x', '1.1×') or dicts with ``r``.
    """
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, dict):
        return as_ratio(x.get("r", x.get("ratio")))
    if isinstance(x, (int, float)):
        if isinstance(x, float) and math.isnan(x):
            return None
        return float(x) if x > 0.5 else 1.0 + float(x)
    s = str(x).strip().replace("＋", "+").replace("−", "-")
    try:
        if s.endswith("%"):
            return 1.0 + float(s[:-1]) / 100.0
        if s[-1:] in ("x", "×", "X"):
            return float(s[:-1])
        return as_ratio(float(s))
    except (ValueError, IndexError):
        return None


def gain_pct(r: Optional[float]) -> Optional[float]:
    return None if r is None else (r - 1.0) * 100.0


def fmt_ratio(r: Optional[float]) -> str:
    return util.fmt_pct(r)


def fmt_noise(n: Optional[float]) -> str:
    return "n/a" if n is None else "±%.1f%%" % (float(n) * 100.0)


def split_key(key: str) -> Tuple[str, str]:
    case, _, metric = key.partition("/")
    return case, metric


def unit_of(key: str, units: Optional[Dict[str, Any]] = None) -> str:
    units = units if isinstance(units, dict) else {}
    case, metric = split_key(key) if "/" in key else ("", key)
    for k in (key, metric):
        if k and units.get(k):
            return str(units[k])
    m = metric.lower()
    for suf, u in _UNIT_SUFFIX:
        if m.endswith(suf):
            return u
    return ""


def direction_of(metric: str, cfg: Optional[Dict[str, Any]] = None) -> str:
    """'min' (latency-like) or 'max' (throughput-like) for a metric name."""
    m = (cfg or {}).get("metric") or {}
    if m.get("name") and metric == m.get("name"):
        return m.get("direction", "min")
    low = metric.lower()
    if any(h in low for h in _MAX_HINTS):
        return "max"
    if unit_of(metric) in ("µs", "ms", "ns", "s"):
        return "min"
    return m.get("direction", "min")


def fmt_value(v: Optional[float], unit: str = "") -> str:
    if v is None:
        return "n/a"
    a = abs(v)
    s = "%.0f" % v if a >= 1000 else ("%.1f" % v if a >= 100 else ("%.2f" % v if a >= 1 else "%.3g" % v))
    return (s + " " + unit) if unit else s


def _ev(e: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(e.get("data") or {})
    d["_seq"] = e.get("seq")
    d["_t"] = e.get("t")
    d["_ts"] = e.get("ts")
    d["_by"] = e.get("by")
    d["_lane"] = e.get("lane")
    return d


def learn_round(d: Dict[str, Any]) -> Optional[int]:
    """Round of a ``learn`` event: ``round`` field, else parsed from ``path`` (…/LEARN-R<k>.md)."""
    r = d.get("round")
    if r is not None and str(r).isdigit():
        return int(r)
    m = re.search(r"LEARN-R(\d+)", str(d.get("path") or ""))
    return int(m.group(1)) if m else None


def _ms_n(x: Any) -> Optional[int]:
    if x is None:
        return None
    m = re.match(r"^M?(\d+)$", str(x).strip())
    return int(m.group(1)) if m else None


class View:
    """Read-only projection of a task's events used by all reports."""

    def __init__(self, events: List[Dict[str, Any]], cfg: Optional[Dict[str, Any]] = None, task_id: str = ""):
        self.events = [e for e in events if e.get("kind") != "_malformed"]
        self.cfg = cfg or {}
        self.task_id = task_id
        self.milestones: Dict[int, Dict[str, Any]] = {}
        self.verifies: Dict[str, Dict[str, Any]] = {}
        self.verify_order: List[str] = []
        self.units: Dict[str, List[Dict[str, Any]]] = {}
        self.freeze: Optional[Dict[str, Any]] = None
        self.tries: List[Dict[str, Any]] = []
        self.notes: List[Dict[str, Any]] = []
        self.briefs: List[Dict[str, Any]] = []
        self.decides: List[Dict[str, Any]] = []
        self.gates: List[Dict[str, Any]] = []
        self.learns: List[Dict[str, Any]] = []
        self.reports: List[Dict[str, Any]] = []
        self.steers: List[Dict[str, Any]] = []
        self.deviations: List[Dict[str, Any]] = []
        self.sets: List[Dict[str, Any]] = []
        self.signals: List[Dict[str, Any]] = []
        self.state = "spec"
        self._build()

    # ------------------------------------------------------------------
    def _ms(self, n: int) -> Dict[str, Any]:
        return self.milestones.setdefault(n, {"n": n, "title": "", "category": "", "expect": None, "basis": "",
                                              "ceiling": None, "lanes": [], "verify_ids": [], "status": "planned",
                                              "close": None, "anchor": None, "tag": None, "review": [],
                                              "deviation": None, "pushed": {}})

    def _build(self) -> None:
        for e in self.events:
            k = e.get("kind")
            d = _ev(e)
            if k == "state":
                self.state = d.get("to", self.state)
            elif k == "freeze":
                self.freeze = d
            elif k == "try":
                self.tries.append(d)
            elif k == "unit":
                self.units.setdefault(str(d.get("verify_id")), []).append(d)
            elif k == "verify":
                vid = str(d.get("verify_id"))
                if vid not in self.verifies:
                    self.verify_order.append(vid)
                self.verifies[vid] = d
                n = _ms_n(d.get("ms", d.get("n")))
                if n is not None and vid not in self._ms(n)["verify_ids"]:
                    self._ms(n)["verify_ids"].append(vid)
            elif k == "ms.plan":
                n = _ms_n(d.get("n"))
                if n is None:
                    continue
                m = self._ms(n)
                for f in ("title", "category", "expect", "basis", "ceiling", "lanes", "deviation"):
                    if d.get(f) is not None:
                        m[f] = d[f]
                m["plan_seq"] = d["_seq"]
            elif k == "ms.prep":
                n = _ms_n(d.get("n"))
                if n is None:
                    continue
                m = self._ms(n)
                m["status"] = "prepped" if m["status"] == "planned" else m["status"]
                m["lane"] = d.get("lane")
                for vid in d.get("verify_ids") or []:
                    if str(vid) not in m["verify_ids"]:
                        m["verify_ids"].append(str(vid))
            elif k == "ms.review":
                n = _ms_n(d.get("n"))
                if n is not None:
                    self._ms(n)["review"].append(d)
            elif k == "ms.close":
                n = _ms_n(d.get("n"))
                if n is None:
                    continue
                m = self._ms(n)
                m["close"] = d
                m["status"] = "closed"
                m["anchor"] = d.get("anchor") or "local"
                m["tag"] = d.get("tag")
                if m.get("expect") is None and d.get("expect") is not None:
                    m["expect"] = d.get("expect")
                for vid in d.get("verify_ids") or []:
                    if str(vid) not in m["verify_ids"]:
                        m["verify_ids"].append(str(vid))
            elif k == "ms.push":
                n = _ms_n(d.get("n"))
                if n is None:
                    continue
                m = self._ms(n)
                m["pushed"].update(d.get("repos") or {})
                if any(str(s).lower() in ("pushed", "ok", "external", "done") for s in (d.get("repos") or {}).values()):
                    m["anchor"] = "external"
            elif k in ("ms.drop", "ms.revoke"):
                n = _ms_n(d.get("n"))
                if n is not None:
                    self._ms(n)["status"] = "dropped" if k == "ms.drop" else "revoked"
                    self._ms(n)["why"] = d.get("why") or d.get("text") or ""
            elif k == "note":
                self.notes.append(d)
            elif k == "brief":
                self.briefs.append(d)
            elif k == "decide":
                self.decides.append(d)
            elif k == "gate":
                self.gates.append(d)
            elif k == "learn":
                self.learns.append(d)
            elif k == "report":
                self.reports.append(d)
            elif k == "steer":
                self.steers.append(d)
            elif k in ("deviation", "goalpost"):
                d["_kind"] = k
                self.deviations.append(d)
            elif k == "set":
                self.sets.append(d)
            elif k in ("analyze", "profile", "triage"):
                d["_kind"] = k
                self.signals.append(d)
        # an external anchor recorded directly on an event (notify receipt)
        for e in self.events:
            if e.get("kind") == "anchor":
                n = _ms_n((e.get("data") or {}).get("n"))
                if n is not None and n in self.milestones:
                    self.milestones[n]["anchor"] = "external"

    # ------------------------------------------------------------------
    def ms_list(self) -> List[Dict[str, Any]]:
        return [self.milestones[n] for n in sorted(self.milestones)]

    def ms_verifies(self, n: int, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        m = self.milestones.get(n)
        if not m:
            return []
        out = [self.verifies[v] for v in m["verify_ids"] if v in self.verifies]
        if kind:
            out = [v for v in out if (v.get("kind") or "inc") == kind]
        return sorted(out, key=lambda v: v.get("_seq") or 0)

    def ms_verify(self, n: int, kind: str = "inc") -> Optional[Dict[str, Any]]:
        vs = self.ms_verifies(n, kind)
        return vs[-1] if vs else None

    def ms_measured(self, n: int, kind: str = "inc") -> Dict[str, Any]:
        """{r, noise, verdict, strong, source} for a milestone; the verify event wins over ms.close fields."""
        v = self.ms_verify(n, kind)
        if v:
            return {"r": v.get("r"), "noise": v.get("noise"), "verdict": v.get("verdict"), "strong": bool(v.get("strong")),
                    "source": "verify:%s" % v.get("verify_id"), "verify": v}
        m = self.milestones.get(n) or {}
        c = m.get("close") or {}
        raw = c.get("measured_inc" if kind == "inc" else "measured_cum")
        r = as_ratio(raw)
        if r is None:
            return {"r": None, "noise": None, "verdict": None, "strong": False, "source": None, "verify": None}
        extra = raw if isinstance(raw, dict) else {}
        return {"r": r, "noise": extra.get("noise"), "verdict": extra.get("verdict", c.get("verdict") if kind == "inc" else None),
                "strong": bool(extra.get("strong")), "source": "ms.close", "verify": None}

    def cum_verifies(self) -> List[Dict[str, Any]]:
        """Cumulative verifications of work that is on the line: a cum A/B run while preparing a
        plan that was later dropped or revoked (or is still open) measured code that never landed."""
        out = []
        for v in self.verify_order:
            d = self.verifies[v]
            if d.get("kind") != "cum":
                continue
            n = _ms_n(d.get("n"))
            if n is not None and n in self.milestones and self.milestones[n].get("status") != "closed":
                continue
            out.append(d)
        return out

    def latest_cum(self, before_seq: Optional[int] = None) -> Optional[Dict[str, Any]]:
        vs = [v for v in self.cum_verifies() if before_seq is None or (v.get("_seq") or 0) <= before_seq]
        return vs[-1] if vs else None

    def chain_inc(self, upto_seq: Optional[int] = None) -> Tuple[Optional[float], List[int]]:
        """Cumulative gain inferred by multiplying accepted incremental ratios (labelled 推算 in reports)."""
        prod, used = 1.0, []
        for m in self.ms_list():
            c = m.get("close")
            if m["status"] != "closed" or not c or (upto_seq is not None and (c.get("_seq") or 0) > upto_seq):
                continue
            meas = self.ms_measured(m["n"], "inc")
            if meas["r"] is not None and meas.get("verdict") in (None, "accepted"):
                prod *= float(meas["r"])
                used.append(m["n"])
        return (prod if used else None), used

    def units_for(self, verify_id: str) -> List[Dict[str, Any]]:
        src = (self.verifies.get(str(verify_id)) or {}).get("units_from") or verify_id
        return self.units.get(str(src), [])

    def arm_median(self, verify_id: str, arm: str, key: str) -> Optional[float]:
        vals = [(u.get("values") or {}).get(key) for u in self.units_for(verify_id)
                if u.get("arm") == arm and u.get("status", "ok") == "ok"]
        return util.median([float(v) for v in vals if v is not None])

    def unit_points(self, verify_id: str) -> List[Dict[str, Any]]:
        """Units as ab_dots points: geomean over case/metric of the direction-normalized value vs the reference arm."""
        units = self.units_for(verify_id)
        if not units:
            return []
        v = self.verifies.get(str(verify_id), {})
        arms_raw = v.get("arms") or []
        arms = list(arms_raw.values()) if isinstance(arms_raw, dict) else list(arms_raw)
        for u in units:
            if u.get("arm") not in arms:
                arms.append(u.get("arm"))
        ref = arms[0]
        keys = sorted({k for u in units for k in (u.get("values") or {})})
        refmed = {k: self.arm_median(verify_id, ref, k) for k in keys}
        out = []
        for u in units:
            rels = []
            for k, val in (u.get("values") or {}).items():
                rm = refmed.get(k)
                if val is None or not rm or not val:
                    continue
                mx = direction_of(split_key(k)[1] or k, self.cfg) == "max"
                rels.append(float(val) / rm if mx else rm / float(val))
            out.append({"arm": u.get("arm"), "block": u.get("block"), "status": u.get("status", "ok"),
                        "value": util.geomean(rels) if rels else None})
        return out

    def pending_gates(self) -> List[Dict[str, Any]]:
        """Briefs with ``ask`` that have no later ``decide`` for the same gate (``decide --gate auto`` answers all)."""
        out = []
        for b in self.briefs:
            if not b.get("ask"):
                continue
            g = b.get("gate")
            answered = any((d.get("_seq") or 0) > (b.get("_seq") or 0) and d.get("gate") in (g, "auto")
                           for d in self.decides)
            if not answered:
                out.append(b)
        return out

    def deadends(self) -> List[Dict[str, Any]]:
        out = [dict(n, _src="note") for n in self.notes if n.get("kind") == "deadend"]
        for m in self.ms_list():
            if m["status"] in ("dropped", "revoked"):
                out.append({"text": "M%d %s：%s%s" % (m["n"], m.get("title", ""), m["status"],
                                                      "（%s）" % m["why"] if m.get("why") else ""),
                            "_seq": None, "_src": "ms"})
        return out

    def round_seq(self, k: int) -> Optional[int]:
        """seq of the ``learn`` event that closed round k (None when the round is still open)."""
        for d in self.learns:
            if learn_round(d) == int(k):
                return d.get("_seq")
        return None

    def last_ts(self, kinds=None) -> Optional[float]:
        for e in reversed(self.events):
            if kinds is None or e.get("kind") in kinds:
                return e.get("ts")
        return None


def view(task) -> View:
    """Build a View from a drdoom.core.Task."""
    return View(task.events.read(), task.cfg, task.id)


def md_table(header: List[str], rows: List[List[Any]]) -> str:
    def cell(x: Any) -> str:
        return str("" if x is None else x).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(cell(h) for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def verdict_text(verdict: Optional[str], strong: bool = False) -> str:
    if not verdict:
        return ""
    s = verdict + (", strong" if strong else "")
    if verdict in WARN_VERDICTS:
        s = "⚠️ " + s
    return s
