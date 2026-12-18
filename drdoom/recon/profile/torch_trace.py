"""PyTorch Kineto chrome-trace parser (.json / .json.gz) with streaming over traceEvents."""
from __future__ import annotations

import codecs
import json
import os
import re
import zlib
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from drdoom.recon.profile.model import Trace, TraceEvent, classify_comm

CHUNK = 1 << 22  # 4 MiB of decoded text per read
_HEADER_LIMIT = 64 << 20

_CAT_MAP = {
    "kernel": "kernel",
    "gpu_memcpy": "memcpy",
    "gpu_memset": "memcpy",
    "cpu_op": "cpu_op",
    "cuda_runtime": "runtime",
    "cuda_driver": "runtime",
    "user_annotation": "marker",
    "gpu_user_annotation": "marker",
}
_GPU_RAW_CATS = ("kernel", "gpu_memcpy", "gpu_memset", "gpu_user_annotation")
# GPU-event args worth keeping; everything else is dropped to bound memory.
_KEEP_GPU_ARGS = ("grid", "block", "registers per thread", "shared memory", "kind", "bytes",
                  "flops", "dtype", "dd_flops", "dd_bytes")
_KEEP_CPU_ARGS = ("Input Dims", "Input type", "Concrete Inputs")

_RANK_PATTERNS = [
    re.compile(r"(?:^|[^A-Za-z])TP[-_]?(\d+)(?!\d)"),
    re.compile(r"rank[-_]?(\d+)(?!\d)", re.IGNORECASE),
]


class TraceFormatError(Exception):
    pass


def rank_from_filename(path: str) -> Optional[int]:
    base = os.path.basename(path)
    for rx in _RANK_PATTERNS:
        m = rx.search(base)
        if m:
            return int(m.group(1))
    return None


class _TextReader:
    """read(n)-style text reader that keeps partial data of truncated gzip streams."""

    def __init__(self, path: str, problems: List[str]) -> None:
        self.f = open(path, "rb")
        self.gz = self.f.read(2) == b"\x1f\x8b"
        self.f.seek(0)
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.z = zlib.decompressobj(wbits=31) if self.gz else None
        self.problems = problems
        self.truncated = False
        self.done = False

    def read(self, n: int) -> str:
        if self.done:
            return ""
        while True:
            raw = self.f.read(max(n // 16, 1 << 16) if self.gz else n)
            if not raw:
                self.done = True
                if self.z is not None and not self.z.eof:
                    self.truncated = True
                    self.problems.append("gzip stream incomplete (no end-of-stream marker); file truncated")
                return self.dec.decode(b"", final=True)
            if self.z is None:
                return self.dec.decode(raw)
            try:
                out = self.z.decompress(raw)
                while self.z.eof and self.z.unused_data:  # concatenated gzip members
                    rest = self.z.unused_data
                    self.z = zlib.decompressobj(wbits=31)
                    out += self.z.decompress(rest)
            except zlib.error as ex:
                self.done = True
                self.truncated = True
                self.problems.append("gzip stream corrupt: %s" % ex)
                return self.dec.decode(b"", final=True)
            if out:
                return self.dec.decode(out)

    def close(self) -> None:
        self.f.close()

    def __enter__(self) -> "_TextReader":
        return self

    def __exit__(self, *a: Any) -> None:
        self.close()


_WS = " \t\r\n,"


class _Stream:
    """Incremental reader: yields traceEvents items one by one via raw_decode."""

    def __init__(self, path: str, chunk: int = CHUNK) -> None:
        self.path = path
        self.chunk = chunk
        self.header: Dict[str, Any] = {}
        self.footer: Dict[str, Any] = {}
        self.problems: List[str] = []
        self.truncated = False
        self.complete = False
        self.n_items = 0

    def _read(self, f: "_TextReader") -> str:
        data = f.read(self.chunk)
        if f.truncated:
            self.truncated = True
        return data

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        dec = json.JSONDecoder()
        with _TextReader(self.path, self.problems) as f:
            buf = ""
            eof = False
            start = None
            array_top = False
            while start is None:
                data = self._read(f)
                if not data:
                    eof = True
                buf += data
                s = buf.lstrip()
                if s.startswith("["):
                    array_top = True
                    start = buf.index("[") + 1
                    break
                m = re.search(r'"traceEvents"\s*:\s*\[', buf)
                if m:
                    prefix = buf[: m.start()].rstrip().rstrip(",").strip()
                    if prefix.startswith("{"):
                        try:
                            self.header = json.loads(prefix + "}") if prefix != "{" else {}
                        except ValueError:
                            self.problems.append("could not parse trace header before traceEvents")
                    start = m.end()
                    break
                if eof or len(buf) > _HEADER_LIMIT:
                    raise TraceFormatError("no traceEvents array found")
            buf = buf[start:]
            idx = 0
            while True:
                n = len(buf)
                while idx < n and buf[idx] in _WS:
                    idx += 1
                if idx >= n:
                    if eof:
                        self.truncated = True
                        break
                    data = self._read(f)
                    if not data:
                        eof = True
                    buf = buf[idx:] + data
                    idx = 0
                    continue
                if buf[idx] == "]":
                    rest = buf[idx + 1:]
                    if not array_top:
                        while not eof:
                            data = self._read(f)
                            if not data:
                                eof = True
                            rest += data
                        tail = rest.strip().lstrip(",").strip()
                        if tail.endswith("}"):
                            tail = tail[:-1]
                        if tail.strip():
                            try:
                                self.footer = json.loads("{" + tail + "}")
                            except ValueError:
                                self.problems.append("could not parse trace footer after traceEvents")
                    self.complete = not self.truncated
                    break
                try:
                    obj, end = dec.raw_decode(buf, idx)
                except ValueError as ex:
                    if eof:
                        self.truncated = True
                        break
                    if n - idx > _HEADER_LIMIT:
                        # no single event is this large: the item itself is malformed
                        self.truncated = True
                        self.problems.append("malformed event after item %d: %s" % (self.n_items, ex))
                        break
                    data = self._read(f)
                    if not data:
                        eof = True
                    buf = buf[idx:] + data
                    idx = 0
                    continue
                idx = end
                self.n_items += 1
                if isinstance(obj, dict):
                    yield obj
                if idx > (1 << 23):
                    buf = buf[idx:]
                    idx = 0


def _num(x: Any) -> Optional[int]:
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float) and x.is_integer():
        return int(x)
    if isinstance(x, str) and x.strip().lstrip("-").isdigit():
        return int(x)
    return None


def parse(path: str, rank: Optional[int] = None,
          comm_table: Optional[Sequence[Tuple[str, str]]] = None,
          keep_cpu: bool = True, chunk: int = CHUNK) -> Trace:
    """Parse one Kineto trace. Never raises on malformed input; problems become limitations."""
    lim: List[str] = []
    tag = os.path.basename(path)
    events: List[TraceEvent] = []
    counts: Dict[str, int] = {}
    skipped: Dict[str, int] = {}
    proc_labels: Dict[Any, str] = {}
    neg = 0
    stream = _Stream(path, chunk)
    try:
        for raw in stream:
            ph = raw.get("ph")
            if ph == "M":
                if raw.get("name") == "process_labels":
                    proc_labels[raw.get("pid")] = str((raw.get("args") or {}).get("labels", ""))
                continue
            if ph != "X":
                skipped[str(ph)] = skipped.get(str(ph), 0) + 1
                continue
            rcat = str(raw.get("cat", "")).lower()
            cat = _CAT_MAP.get(rcat)
            if cat is None:
                skipped[rcat] = skipped.get(rcat, 0) + 1
                continue
            if cat in ("cpu_op", "runtime") and not keep_cpu:
                continue
            ts = raw.get("ts")
            dur = raw.get("dur", 0.0)
            if not isinstance(ts, (int, float)) or not isinstance(dur, (int, float)):
                skipped["bad_ts"] = skipped.get("bad_ts", 0) + 1
                continue
            if dur < 0:
                neg += 1
                continue
            a = raw.get("args") or {}
            name = str(raw.get("name", ""))
            is_gpu = rcat in _GPU_RAW_CATS
            if is_gpu:
                dev = _num(a.get("device"))
                if dev is None:
                    dev = _num(raw.get("pid"))
                st = a.get("stream", raw.get("tid"))
                st = _num(st) if _num(st) is not None else st
                args = {k: a[k] for k in _KEEP_GPU_ARGS if k in a}
            else:
                dev = None
                st = raw.get("tid")
                args = {k: a[k] for k in _KEEP_CPU_ARGS if k in a} if cat == "cpu_op" else {}
            ev = TraceEvent(
                rank=0, device=dev, stream=st, ts_us=ts, dur_us=dur, name=name, cat=cat,
                corr_id=_num(a.get("correlation")), args=args, ext_id=_num(a.get("External id")))
            if cat == "kernel":
                cls = classify_comm(name, comm_table)
                if cls:
                    ev.cat = "comm"
                    ev.comm_class = cls
            if cat == "marker" and not is_gpu:
                ev.args = {"side": "cpu"}
            elif cat == "marker":
                ev.args = {"side": "gpu"}
            counts[ev.cat] = counts.get(ev.cat, 0) + 1
            events.append(ev)
    except TraceFormatError as ex:
        lim.append("%s: not a chrome trace (%s)" % (tag, ex))
    except (OSError, EOFError, zlib.error) as ex:
        lim.append("%s: read error %s: %s" % (tag, type(ex).__name__, ex))
    for p in stream.problems:
        lim.append("%s: %s" % (tag, p))
    if stream.truncated:
        lim.append("%s: traceEvents array is truncated; parsed %d complete items, later events missing"
                   % (tag, stream.n_items))
    if neg:
        lim.append("%s: %d events with negative duration dropped" % (tag, neg))
    header = dict(stream.header)
    header.update(stream.footer)
    if not events:
        lim.append("%s: zero usable events" % tag)
    elif not any(e.cat in ("kernel", "comm", "memcpy") for e in events):
        lim.append("%s: no GPU kernel/memcpy events; GPU signals unavailable" % tag)

    # rank resolution: filename first (TP-<n>/rank<n>), then distributedInfo.rank
    r_file = rank_from_filename(path)
    dist = header.get("distributedInfo") or {}
    r_dist = _num(dist.get("rank")) if isinstance(dist, dict) else None
    if rank is None:
        rank = r_file if r_file is not None else r_dist
        if r_file is not None and r_dist is not None and r_file != r_dist:
            lim.append("%s: filename rank %d != distributedInfo.rank %d; using filename"
                       % (tag, r_file, r_dist))
    if rank is None:
        rank = 0
        lim.append("%s: rank unknown (no TP-<n>/rank<n> in filename, no distributedInfo); assumed 0" % tag)
    for e in events:
        e.rank = rank

    # Attach record_shapes info (Input Dims / Input type) of the launching cpu_op to GPU events.
    if keep_cpu:
        ops: Dict[int, TraceEvent] = {}
        for e in events:
            if e.cat == "cpu_op" and e.ext_id is not None:
                prev = ops.get(e.ext_id)
                # prefer the innermost op (shortest) when an external id is shared
                if prev is None or e.dur_us < prev.dur_us:
                    ops[e.ext_id] = e
        for e in events:
            if e.cat in ("kernel", "comm", "memcpy") and e.ext_id is not None:
                op = ops.get(e.ext_id)
                if op is not None:
                    e.args["op"] = op.name
                    if "Input Dims" in op.args:
                        e.args["shapes"] = op.args["Input Dims"]
                    if "Input type" in op.args:
                        e.args["dtypes"] = op.args["Input type"]

    devices = sorted({e.device for e in events if e.device is not None})
    meta_rank = {
        "path": os.path.abspath(path),
        "source": "torch-trace",
        "host": header.get("host_name"),
        "base_time_ns": header.get("baseTimeNanoseconds"),
        "trace_id": header.get("trace_id"),
        "world_size": dist.get("world_size") if isinstance(dist, dict) else None,
        "device_properties": header.get("deviceProperties"),
        "record_shapes": header.get("record_shapes"),
        "devices": devices,
        "counts": counts,
        "skipped": skipped,
        "complete": stream.complete,
        "n_items": stream.n_items,
        "process_labels": {str(k): v for k, v in proc_labels.items()},
    }
    meta = {"sources": [os.path.abspath(path)], "ranks": {rank: meta_rank}}
    return Trace(events, [rank], meta, lim)
