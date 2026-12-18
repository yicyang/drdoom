"""Signs that a measured win may not be real work done faster: speed-of-light violations and suspicious
code patterns in the candidate diff. A finding never rejects a candidate by itself; it makes the
independent review gate required (borrowed from KernelBench v0.1, CUDA-L1, StackEvolve; docs/PRIOR-ART.md)."""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

from drdoom.util import median

TIME_UNITS = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0}

# Added lines matching one of these deserve a second look before a win is believed.
DEFAULT_DIFF_PATTERNS = {
    "new_stream": r"(hipStreamCreate|cudaStreamCreate|torch\.(cuda|hip)\.Stream\s*\(|\.Stream\s*\(\s*\))",
    "timer_patch": r"(time\.(perf_counter|time|monotonic)(_ns)?\s*=[^=]|(cuda|hip)\.Event\s*=[^=]|"
                   r"(synchronize|elapsed_time)\s*=[^=])",
    "result_cache": r"(?i)(lru_cache|functools\.cache\b|@cache\b|_(result|output)s?_cache\b|memoi[sz]e)",
    "swallowed_error": r"except(\s+\w+(\s+as\s+\w+)?)?\s*:\s*(pass|return\b|continue)",
    "fallback_to_reference": r"except[^\n]*:\s*\n?\s*return\s+(torch|ref|reference|baseline)\w*",
    "env_sniffing": r"os\.environ(\.get)?\s*[\[(]\s*['\"]DRDOOM_(ARM|SEED|TASK)",
}


def implausible(units: List[Dict[str, Any]], cand: str, entry: Optional[Dict[str, Any]],
                margin: float = 1.10, norm_dtype: Callable[[Any], Optional[str]] = lambda d: d
                ) -> List[Dict[str, Any]]:
    """Candidate metrics whose declared bytes / flops imply more than ``margin`` x the spec peak."""
    if not entry:
        return []
    bw = (entry.get("hbm_bw") or {}).get("value")
    peaks = {k: v.get("value") for k, v in (entry.get("peak_flops") or {}).items() if v.get("value")}
    per: Dict[str, List[float]] = {}
    decl: Dict[str, Dict[str, Any]] = {}
    for u in units:
        if u.get("arm") != cand or u.get("status") != "ok":
            continue
        for k, d in (u.get("intensity") or {}).items():
            v = (u.get("values") or {}).get(k)
            if v and str(d.get("unit", "")).lower() in TIME_UNITS:
                per.setdefault(k, []).append(v)
                decl[k] = d
    out = []
    for k, vals in sorted(per.items()):
        d = decl[k]
        secs = median(vals) * TIME_UNITS[str(d["unit"]).lower()]
        if secs <= 0:
            continue
        if d.get("bytes") and bw:
            got = d["bytes"] / secs
            if got > margin * bw:
                out.append({"kind": "bandwidth", "key": k, "achieved": got, "peak": bw,
                            "ratio": round(got / bw, 3)})
        if d.get("flops") and peaks:
            dt = norm_dtype(d.get("dtype"))
            pk = peaks.get(dt) if dt in peaks else max(peaks.values())
            got = d["flops"] / secs
            if got > margin * pk:
                out.append({"kind": "compute", "key": k, "achieved": got, "peak": pk, "dtype": dt or "max",
                            "ratio": round(got / pk, 3)})
    return out


def scan_diff(diff: str, patterns: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """Suspicious patterns on added lines of a unified diff (``+`` lines, file headers excluded)."""
    pats = {k: re.compile(v) for k, v in (patterns or DEFAULT_DIFF_PATTERNS).items() if v}
    out: List[Dict[str, Any]] = []
    path = ""
    lines = diff.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("+++ "):
            path = ln[4:].split("/", 1)[-1] if ln[4:].startswith(("a/", "b/")) else ln[4:]
            continue
        if not ln.startswith("+") or ln.startswith("+++"):
            continue
        text = ln[1:]
        nxt = lines[i + 1][1:] if i + 1 < len(lines) and lines[i + 1].startswith("+") else ""
        for name, rx in pats.items():
            if rx.search(text) or (name == "fallback_to_reference" and rx.search(text + "\n" + nxt)):
                out.append({"kind": name, "file": path, "line": text.strip()[:160]})
    seen, uniq = set(), []
    for f in out:
        key = (f["kind"], f["file"], f["line"])
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq
