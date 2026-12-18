"""Load any supported profile input(s) into one merged Trace, then segment steps."""
from __future__ import annotations

import glob
import gzip
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from drdoom.recon.profile import rocprof, torch_trace
from drdoom.recon.profile import steps as steps_mod
from drdoom.recon.profile.model import Trace, merge

_DIR_PATTERNS = ("*.json", "*.json.gz", "*kernel_trace.csv", "*memory_copy_trace.csv",
                 "*marker_api_trace.csv", "*.db", "*.rpd")


def _expand(paths: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(paths, str):
        paths = [paths]
    out: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            found = set()
            for pat in _DIR_PATTERNS:
                found.update(glob.glob(os.path.join(p, "**", pat), recursive=True))
            out.extend(sorted(found))
        else:
            out.append(p)
    return out


def _peek(path: str, n: int = 4096) -> str:
    try:
        with open(path, "rb") as f:
            magic = f.read(2)
        if magic == b"\x1f\x8b":
            with gzip.open(path, "rb") as g:
                return g.read(n).decode("utf-8", "replace")
        with open(path, "rb") as f:
            head = f.read(n)
        if head.startswith(b"SQLite format 3"):
            return "SQLITE"
        return head.decode("utf-8", "replace")
    except (OSError, EOFError):
        return ""


def detect(path: str) -> str:
    """torch | rocprof-csv | rocprof-json | rocpd | unknown"""
    low = path.lower()
    head = _peek(path)
    if head == "SQLITE" or low.endswith((".db", ".rpd")):
        return "rocpd"
    if low.endswith(".csv"):
        return "rocprof-csv"
    if "rocprofiler-sdk-tool" in head:
        return "rocprof-json"
    if low.endswith((".json", ".json.gz", ".gz")) or "traceEvents" in head:
        return "torch"
    return "unknown"


def clock_evidence(trace: Trace, assume_shared: bool = False) -> Dict[str, Any]:
    """Decide whether ranks share one clock domain. Never modifies timestamps; returns
    per-rank anchor offsets to add when comparing across ranks."""
    ranks = trace.ranks
    metas: Dict[int, List[Dict[str, Any]]] = trace.meta.get("ranks", {})
    out: Dict[str, Any] = {"shared": None, "evidence": "", "offset_us": {r: 0.0 for r in ranks}}
    if len(ranks) < 2:
        out.update(shared=None, evidence="single rank; cross-rank clock not applicable")
        return out
    sources = {m.get("path") for r in ranks for m in metas.get(r, [])}
    kinds = {m.get("source") for r in ranks for m in metas.get(r, [])}
    if kinds == {"rocpd"} and len(sources) == 1:
        out.update(shared=True, evidence="all ranks from one merged rocpd database (one host clock)")
        return out
    if kinds == {"torch-trace"}:
        hosts = {m.get("host") for r in ranks for m in metas.get(r, [])}
        bases = {r: next((m.get("base_time_ns") for m in metas.get(r, []) if m.get("base_time_ns") is not None), None)
                 for r in ranks}
        if None not in hosts and len(hosts) == 1 and all(v is not None for v in bases.values()):
            ref = min(bases.values())
            out["offset_us"] = {r: (bases[r] - ref) / 1000.0 for r in ranks}
            same = len(set(bases.values())) == 1
            out.update(shared=True, evidence="same host_name %r; Kineto baseTimeNanoseconds %s"
                       % (next(iter(hosts)), "identical across ranks" if same
                          else "differ; anchored by base offsets"))
            return out
        why = []
        if None in hosts or len(hosts) != 1:
            why.append("host_name missing or different (%s)" % sorted(str(h) for h in hosts))
        if any(v is None for v in bases.values()):
            why.append("baseTimeNanoseconds missing")
        if assume_shared:
            out.update(shared=True, evidence="user asserted shared clock; trace evidence lacking: " + "; ".join(why))
        else:
            out.update(shared=None, evidence="no shared-clock evidence: " + "; ".join(why))
        return out
    if assume_shared:
        out.update(shared=True, evidence="user asserted shared clock (%s)" % sorted(str(k) for k in kinds))
    else:
        out.update(shared=None, evidence="separate %s inputs without clock metadata" % sorted(str(k) for k in kinds))
    return out


def load_any(paths: Union[str, Sequence[str]], rank: Optional[int] = None,
             comm_table: Optional[Sequence[Tuple[str, str]]] = None,
             marker_regex: Optional[str] = None, gap_us: Optional[float] = None,
             segment: bool = True, assume_shared_clock: bool = False,
             keep_cpu: bool = True) -> Trace:
    """Parse files/directories (torch .json[.gz], rocprofv3 csv/json, rocpd db) into one Trace."""
    files = _expand(paths)
    parts: List[Trace] = []
    lim: List[str] = []
    for f in files:
        if not os.path.exists(f):
            lim.append("%s: file not found" % f)
            continue
        kind = detect(f)
        r = rank if len(files) == 1 else None
        if kind == "torch":
            parts.append(torch_trace.parse(f, r, comm_table, keep_cpu=keep_cpu))
        elif kind == "rocprof-csv":
            parts.append(rocprof.parse_csv(f, r, comm_table))
        elif kind == "rocprof-json":
            parts.append(rocprof.parse_json(f, r, comm_table))
        elif kind == "rocpd":
            parts.append(rocprof.parse_rocpd(f, r, comm_table))
        else:
            lim.append("%s: unrecognized profile format; skipped" % f)
    tr = merge(parts) if parts else Trace([], [], {"sources": [], "ranks": {}}, [])
    for x in lim:
        tr.limit(x)
    if not files:
        tr.limit("no input files")
    for r, ms in tr.meta.get("ranks", {}).items():
        torch_paths = [m.get("path") for m in ms if m.get("source") == "torch-trace"]
        if len(torch_paths) > 1:
            tr.limit("rank %s comes from %d torch traces %s; events merged into one rank"
                     % (r, len(torch_paths), [os.path.basename(p) for p in torch_paths]))
    tr.meta["clock"] = clock_evidence(tr, assume_shared_clock)
    if segment:
        steps_mod.segment(tr, marker_regex, gap_us)
    return tr
