"""Parser for the DD_* bench output protocol (prompt v2 §6.1)."""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

PREFIXES = ("DD_METRIC", "DD_REF", "DD_ENGAGE", "DD_ACC", "DD_INFO", "DD_WORK")
_TOKEN = re.compile(r'([A-Za-z_][A-Za-z0-9_.\-]*)=("(?:[^"\\]|\\.)*"|\S*)')
_LINE = re.compile(r"^\s*(DD_[A-Z]+)\b(.*)$")


def parse_kv(rest: str) -> Tuple[Dict[str, str], Optional[str]]:
    out: Dict[str, str] = {}
    pos = 0
    rest = rest.strip()
    while pos < len(rest):
        while pos < len(rest) and rest[pos] == " ":
            pos += 1
        if pos >= len(rest):
            break
        m = _TOKEN.match(rest, pos)
        if not m:
            return out, "cannot parse near %r" % rest[pos:pos + 20]
        k, v = m.group(1), m.group(2)
        if v.startswith('"'):
            v = v[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        out[k] = v
        pos = m.end()
    return out, None


class ParseResult:
    def __init__(self) -> None:
        self.metrics: List[Dict[str, Any]] = []
        self.refs: List[Dict[str, Any]] = []
        self.engages: List[Dict[str, Any]] = []
        self.accs: List[Dict[str, Any]] = []
        self.infos: List[Dict[str, Any]] = []
        self.works: List[Dict[str, Any]] = []
        self.errors: List[str] = []

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in ("metrics", "refs", "engages", "accs", "infos", "works",
                                                 "errors")}


def _float(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f


def parse(text: str) -> ParseResult:
    res = ParseResult()
    for n, line in enumerate(text.splitlines(), 1):
        m = _LINE.match(line)
        if not m:
            continue
        tag, rest = m.group(1), m.group(2)
        if tag not in PREFIXES:
            res.errors.append("line %d: unknown tag %s" % (n, tag))
            continue
        kv, err = parse_kv(rest)
        if err:
            res.errors.append("line %d: %s" % (n, err))
            continue
        if tag == "DD_INFO":
            res.infos.append(kv)
            continue
        if tag == "DD_ENGAGE":
            if "case" not in kv or "path" not in kv:
                res.errors.append("line %d: DD_ENGAGE needs case= and path=" % n)
                continue
            vals = {}
            for part in (kv.get("values") or "").split(";"):
                if "=" in part:
                    a, b = part.split("=", 1)
                    vals[a.strip()] = b.strip()
            kv = dict(kv, values=vals)
            res.engages.append(kv)
            continue
        if "case" not in kv or "value" not in kv:
            res.errors.append("line %d: %s needs case= and value=" % (n, tag))
            continue
        if tag == "DD_WORK" and "key" not in kv:
            res.errors.append("line %d: DD_WORK needs key=" % n)
            continue
        val = _float(kv["value"])
        if val is None or math.isnan(val) or math.isinf(val):
            res.errors.append("line %d: non-finite value %r" % (n, kv["value"]))
            continue
        rec: Dict[str, Any] = dict(kv, value=val)
        for k in ("flops", "bytes"):
            if k in rec:
                rec[k] = _float(rec[k])
        {"DD_METRIC": res.metrics, "DD_REF": res.refs, "DD_ACC": res.accs, "DD_WORK": res.works}[tag].append(rec)
    return res


def unit_work(res: ParseResult) -> Dict[str, float]:
    """Workload-conservation counters of one unit: {"case/key": total over ranks and lines}."""
    out: Dict[str, float] = {}
    for r in res.works:
        k = "%s/%s" % (r["case"], r["key"])
        out[k] = out.get(k, 0.0) + r["value"]
    return out


def unit_intensity(res: ParseResult, default_metric: str) -> Dict[str, Dict[str, Any]]:
    """Declared work per timed metric ({"case/metric": {"flops", "bytes", "unit", "dtype"}}), for the
    speed-of-light plausibility check. Only metrics that declare flops= or bytes= are kept."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in res.metrics:
        if r.get("flops") is None and r.get("bytes") is None:
            continue
        k = "%s/%s" % (r["case"], r.get("metric") or default_metric)
        out[k] = {f: r.get(f) for f in ("flops", "bytes", "unit", "dtype") if r.get(f) is not None}
    return out


def unit_values(res: ParseResult, default_metric: str, rank_agg: str = "max",
                required: Optional[List[str]] = None) -> Tuple[Dict[str, float], List[str]]:
    """Collapse one unit's records into {"case/metric": value}; returns (values, errors).

    Order: median over samples of the same (case, metric, rank) -> aggregate ranks.
    """
    from drdoom.util import median

    errors = list(res.errors)
    units: Dict[str, set] = {}
    by: Dict[Tuple[str, str, str], List[float]] = {}
    for r in res.metrics:
        key = (r["case"], r.get("metric") or default_metric, r.get("rank", ""))
        by.setdefault(key, []).append(r["value"])
        u = r.get("unit")
        if u:
            units.setdefault("%s/%s" % key[:2], set()).add(u)
    for k, us in units.items():
        if len(us) > 1:
            errors.append("unit conflict for %s: %s" % (k, sorted(us)))
    per_cm: Dict[str, List[float]] = {}
    for (case, metric, _rank), vals in by.items():
        per_cm.setdefault("%s/%s" % (case, metric), []).append(median(vals))
    out: Dict[str, float] = {}
    for k, vals in per_cm.items():
        if rank_agg == "sum":
            out[k] = sum(vals)
        elif rank_agg == "mean":
            out[k] = sum(vals) / len(vals)
        elif rank_agg == "min":
            out[k] = min(vals)
        else:
            out[k] = max(vals)
    for k in required or []:
        if k not in out:
            errors.append("missing required case/metric %s" % k)
    return out, errors


def format_metric(case: str, value: float, metric: Optional[str] = None, **extra: Any) -> str:
    parts = ["DD_METRIC", "case=%s" % case]
    if metric:
        parts.append("metric=%s" % metric)
    parts.append("value=%r" % value)
    for k, v in extra.items():
        parts.append("%s=%s" % (k, v))
    return " ".join(parts)
