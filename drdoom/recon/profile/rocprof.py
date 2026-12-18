"""rocprofv3 parsers: kernel/memory-copy/marker CSV, tool JSON, and rocpd SQLite."""
from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from drdoom.recon.profile.model import Trace, TraceEvent, classify_comm


def _int(x: Any) -> Optional[int]:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return int(x)
    m = re.search(r"-?\d+", str(x))
    return int(m.group(0)) if m else None


def _col(header: Sequence[str], *names: str) -> Optional[str]:
    low = {h.lower(): h for h in header}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def _finish(events: List[TraceEvent], path: str, source: str, rank: Optional[int],
            lim: List[str], extra: Optional[Dict[str, Any]] = None) -> Trace:
    from drdoom.recon.profile.torch_trace import rank_from_filename

    tag = os.path.basename(path)
    multi = len({e.rank for e in events}) > 1
    if rank is None and not multi:
        rank = rank_from_filename(path)
        if rank is None:
            rank = 0
            lim.append("%s: rank unknown; assumed 0" % tag)
    if rank is not None and not multi:
        for e in events:
            e.rank = rank
    if not events:
        lim.append("%s: zero usable events" % tag)
    ranks = sorted({e.rank for e in events}) or [rank or 0]
    meta_r = {"path": os.path.abspath(path), "source": source,
              "devices": sorted({e.device for e in events if e.device is not None})}
    meta_r.update(extra or {})
    return Trace(events, ranks, {"sources": [os.path.abspath(path)],
                                 "ranks": {r: dict(meta_r) for r in ranks}}, lim)


def _remap_devices(events: Iterable[TraceEvent], lim: List[str], tag: str) -> Dict[int, int]:
    """Agent ids include CPU agents; map distinct GPU agent ids to 0..n-1 in id order."""
    raw = sorted({e.device for e in events if e.device is not None})
    mapping = {a: i for i, a in enumerate(raw)}
    if raw and raw != list(range(len(raw))):
        lim.append("%s: device index = ordinal of Agent_Id among GPU agents seen (%s)" % (tag, mapping))
    for e in events:
        if e.device is not None:
            e.device = mapping[e.device]
    return mapping


def parse_csv(path: str, rank: Optional[int] = None,
              comm_table: Optional[Sequence[Tuple[str, str]]] = None) -> Trace:
    """rocprofv3 *_kernel_trace.csv / *_memory_copy_trace.csv / *_marker_api_trace.csv (ns -> us)."""
    lim: List[str] = []
    tag = os.path.basename(path)
    events: List[TraceEvent] = []
    try:
        f = open(path, newline="", encoding="utf-8", errors="replace")
    except OSError as ex:
        return _finish([], path, "rocprofv3-csv", rank, ["%s: %s" % (tag, ex)])
    with f:
        rd = csv.DictReader(f)
        header = rd.fieldnames or []
        c_start = _col(header, "Start_Timestamp", "Start_Timestamp_ns", "BeginNs")
        c_end = _col(header, "End_Timestamp", "End_Timestamp_ns", "EndNs")
        c_kname = _col(header, "Kernel_Name", "KernelName")
        c_dir = _col(header, "Direction")
        c_func = _col(header, "Function", "Operation")
        if not c_start or not c_end:
            lim.append("%s: no Start_Timestamp/End_Timestamp columns (header=%s); kernel durations unavailable"
                       % (tag, header[:12]))
            return _finish([], path, "rocprofv3-csv", rank, lim)
        if c_kname:
            kind = "kernel"
        elif c_dir:
            kind = "memcpy"
        elif c_func and "marker" in tag.lower():
            kind = "marker"
        else:
            lim.append("%s: unrecognized rocprofv3 CSV kind (header=%s)" % (tag, header[:12]))
            return _finish([], path, "rocprofv3-csv", rank, lim)
        c_agent = _col(header, "Agent_Id", "Destination_Agent_Id", "gpu-id")
        c_stream = _col(header, "Stream_Id")
        c_queue = _col(header, "Queue_Id")
        c_corr = _col(header, "Correlation_Id")
        bad = 0
        for row in rd:
            try:
                s = int(row[c_start])
                e = int(row[c_end])
            except (TypeError, ValueError):
                bad += 1
                continue
            if e < s:
                bad += 1
                continue
            if kind == "kernel":
                name = row.get(c_kname) or ""
            elif kind == "memcpy":
                name = "Memcpy " + (row.get(c_dir) or "")
            else:
                name = row.get(c_func) or ""
            dev = _int(row.get(c_agent)) if c_agent and kind != "marker" else None
            st = _int(row.get(c_stream)) if c_stream else None
            if (st is None or st == 0) and c_queue:
                q = _int(row.get(c_queue))
                st = st if q is None else ("q%d" % q if st is None else st)
            ev = TraceEvent(device=dev, stream=st, ts_us=s / 1000.0, dur_us=(e - s) / 1000.0,
                            name=name, cat=kind, corr_id=_int(row.get(c_corr)) if c_corr else None,
                            args={"side": "gpu"} if kind == "marker" else {})
            if kind == "kernel":
                cls = classify_comm(name, comm_table)
                if cls:
                    ev.cat, ev.comm_class = "comm", cls
            events.append(ev)
        if bad:
            lim.append("%s: %d rows with unparseable/negative timestamps dropped" % (tag, bad))
    _remap_devices(events, lim, tag)
    if kind == "marker":
        lim.append("%s: rocprofv3 marker rows are host-side; treated as GPU-window markers" % tag)
    return _finish(events, path, "rocprofv3-csv", rank, lim)


def parse_json(path: str, rank: Optional[int] = None,
               comm_table: Optional[Sequence[Tuple[str, str]]] = None) -> Trace:
    """rocprofv3 --output-format json: rocprofiler-sdk-tool[0].buffer_records.kernel_dispatch."""
    lim: List[str] = []
    tag = os.path.basename(path)
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        tool = doc["rocprofiler-sdk-tool"]
        if isinstance(tool, list):
            tool = tool[0]
        recs = tool["buffer_records"].get("kernel_dispatch") or []
        syms = tool.get("kernel_symbols") or []
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as ex:
        return _finish([], path, "rocprofv3-json", rank,
                       ["%s: unsupported rocprofv3 JSON layout (%s: %s)" % (tag, type(ex).__name__, ex)])

    def sym(kid: Any) -> str:
        try:
            if isinstance(syms, dict):
                s = syms.get(str(kid)) or syms.get(kid)
            else:
                s = syms[int(kid)]
                if isinstance(s, dict) and s.get("kernel_id") not in (None, kid):
                    s = next((x for x in syms if isinstance(x, dict) and x.get("kernel_id") == kid), s)
            return (s or {}).get("formatted_kernel_name") or (s or {}).get("kernel_name") or str(kid)
        except (IndexError, ValueError, TypeError, AttributeError):
            return str(kid)

    events: List[TraceEvent] = []
    for r in recs:
        try:
            info = r.get("dispatch_info") or {}
            s, e = int(r["start_timestamp"]), int(r["end_timestamp"])
            agent = info.get("agent_id")
            agent = agent.get("handle") if isinstance(agent, dict) else agent
            queue = info.get("queue_id")
            queue = queue.get("handle") if isinstance(queue, dict) else queue
            corr = r.get("correlation_id")
            corr = corr.get("internal") if isinstance(corr, dict) else corr
            stream = r.get("stream_id")
            stream = stream.get("handle") if isinstance(stream, dict) else stream
        except (KeyError, TypeError, ValueError):
            continue
        name = sym(info.get("kernel_id"))
        ev = TraceEvent(device=_int(agent), stream=stream if stream else ("q%s" % queue),
                        ts_us=s / 1000.0, dur_us=max(0, e - s) / 1000.0, name=name, cat="kernel",
                        corr_id=_int(corr))
        cls = classify_comm(name, comm_table)
        if cls:
            ev.cat, ev.comm_class = "comm", cls
        events.append(ev)
    _remap_devices(events, lim, tag)
    return _finish(events, path, "rocprofv3-json", rank, lim)


def _ro_connect(path: str) -> sqlite3.Connection:
    return sqlite3.connect("file:%s?mode=ro" % os.path.abspath(path), uri=True)


def _columns(con: sqlite3.Connection, name: str) -> List[str]:
    try:
        return [r[1] for r in con.execute("PRAGMA table_info(`%s`)" % name.replace("`", ""))]
    except sqlite3.Error:
        return []


def _pick(cols: Sequence[str], *names: str) -> Optional[str]:
    for n in names:
        if n in cols:
            return n
    return None


def parse_rocpd(path: str, rank: Optional[int] = None,
                comm_table: Optional[Sequence[Tuple[str, str]]] = None) -> Trace:
    """rocpd SQLite database (rocprofv3 --output-format rocpd). Read-only, schema introspected."""
    lim: List[str] = []
    tag = os.path.basename(path)
    try:
        con = _ro_connect(path)
        objs = {r[0]: r[1] for r in con.execute("SELECT name, type FROM sqlite_master")}
    except sqlite3.Error as ex:
        return _finish([], path, "rocpd", rank, ["%s: not a readable SQLite db (%s)" % (tag, ex)])
    events: List[TraceEvent] = []
    pid_seen: Dict[Any, int] = {}
    try:
        kview = "kernels" if "kernels" in objs else None
        if kview is None:
            # Fallback: any table/view with name+start+end columns that looks like kernel dispatch.
            for n in sorted(objs):
                if "kernel" in n.lower() and "dispatch" in n.lower():
                    cols = _columns(con, n)
                    if {"start", "end"} <= set(cols) and _pick(cols, "name", "kernel_name", "display_name"):
                        kview = n
                        break
        if kview is None:
            lim.append("%s: unknown rocpd schema (no `kernels` view or kernel-dispatch table with name/start/end); "
                       "GPU signals unavailable" % tag)
        else:
            cols = _columns(con, kview)
            c_name = _pick(cols, "name", "kernel_name", "display_name")
            c_dev = _pick(cols, "agent_type_index", "agent_log_index", "agent_abs_index", "agent_id")
            c_stream = _pick(cols, "stream_id", "queue_id")
            c_corr = _pick(cols, "corr_id", "correlation_id")
            c_pid = _pick(cols, "pid")
            sel = ", ".join("`%s`" % c if c else "NULL" for c in (c_name, "start", "end", c_dev, c_stream, c_corr, c_pid))
            for name, s, e, dev, st, corr, pid in con.execute("SELECT %s FROM `%s`" % (sel, kview)):
                if s is None or e is None or e < s:
                    continue
                name = str(name or "")
                ev = TraceEvent(device=_int(dev), stream=st, ts_us=s / 1000.0, dur_us=(e - s) / 1000.0,
                                name=name, cat="kernel", corr_id=_int(corr))
                if pid is not None:
                    pid_seen.setdefault(pid, 0)
                    ev.args["pid"] = pid
                cls = classify_comm(name, comm_table)
                if cls:
                    ev.cat, ev.comm_class = "comm", cls
                events.append(ev)
        if "memory_copies" in objs:
            cols = _columns(con, "memory_copies")
            c_dev = _pick(cols, "dst_agent_type_index", "dst_agent_log_index", "dst_agent_abs_index")
            c_pid = _pick(cols, "pid")
            sel = ", ".join("`%s`" % c if c else "NULL" for c in ("name", "start", "end", c_dev, "stream_id", c_pid))
            if {"name", "start", "end", "stream_id"} <= set(cols):
                for name, s, e, dev, st, pid in con.execute("SELECT %s FROM memory_copies" % sel):
                    if s is None or e is None or e < s:
                        continue
                    ev = TraceEvent(device=_int(dev), stream=st, ts_us=s / 1000.0, dur_us=(e - s) / 1000.0,
                                    name=str(name or "memcpy"), cat="memcpy")
                    if pid is not None:
                        ev.args["pid"] = pid
                    events.append(ev)
        if "regions" in objs:
            cols = _columns(con, "regions")
            if {"category", "name", "start", "end"} <= set(cols):
                q = ("SELECT name, start, end%s FROM regions WHERE category LIKE '%%MARKER%%'"
                     % (", pid" if "pid" in cols else ", NULL"))
                for name, s, e, pid in con.execute(q):
                    if s is None or e is None or e < s:
                        continue
                    ev = TraceEvent(device=None, stream=None, ts_us=s / 1000.0, dur_us=(e - s) / 1000.0,
                                    name=str(name or ""), cat="marker", args={"side": "cpu"})
                    if pid is not None:
                        ev.args["pid"] = pid
                    events.append(ev)
    except sqlite3.Error as ex:
        lim.append("%s: rocpd query failed (%s); partial data" % (tag, ex))
    finally:
        con.close()
    extra: Dict[str, Any] = {"clock": "rocpd-single-db"}
    pids = sorted(pid_seen)
    if len(pids) > 1 and rank is None:
        # merged multi-process db: one rank per process, ordered by pid (same host clock)
        order = {p: i for i, p in enumerate(pids)}
        for e in events:
            p = e.args.get("pid")
            e.rank = order.get(p, 0)
        lim.append("%s: %d processes in one rocpd db; rank = ordinal of pid %s" % (tag, len(pids), order))
        return _finish(events, path, "rocpd", None, lim, extra)
    return _finish(events, path, "rocpd", rank, lim, extra)
