"""Unified trace event model shared by all profile parsers and triage analyzers."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CATS = ("kernel", "memcpy", "comm", "cpu_op", "runtime", "marker")
GPU_CATS = ("kernel", "memcpy", "comm")
COMM_CLASSES = ("AR", "RS", "AG", "A2A", "other")

# Ordered (regex, class); first match wins. Specific collectives come before the
# generic library fingerprints so `ncclDevKernel_AllReduce_*` resolves to AR.
DEFAULT_COMM_TABLE: List[Tuple[str, str]] = [
    (r"all_?reduce|cross_device_reduce|custom_all_reduce|quick_?reduce", "AR"),
    (r"reduce_?scatter", "RS"),
    (r"all_?gather", "AG"),
    (r"all_?to_?all|all2all", "A2A"),
    (r"nccl|rccl|mori|sdma", "other"),
]

_COMPILED: Dict[Tuple[Tuple[str, str], ...], List[Tuple[Any, str]]] = {}


def _compiled(table: Optional[Sequence[Tuple[str, str]]]) -> List[Tuple[Any, str]]:
    key = tuple(tuple(x) for x in (table or DEFAULT_COMM_TABLE))  # type: ignore[misc]
    c = _COMPILED.get(key)  # type: ignore[arg-type]
    if c is None:
        c = [(re.compile(rx, re.IGNORECASE), cls) for rx, cls in key]
        _COMPILED[key] = c  # type: ignore[index]
    return c


_CLS_CACHE: Dict[Tuple[str, int], Optional[str]] = {}


def classify_comm(name: str, table: Optional[Sequence[Tuple[str, str]]] = None) -> Optional[str]:
    """Return AR/RS/AG/A2A/other for a communication kernel name, else None."""
    comp = _compiled(table)
    key = (name, id(comp))
    if key in _CLS_CACHE:
        return _CLS_CACHE[key]
    out = None
    for rx, cls in comp:
        if rx.search(name):
            out = cls
            break
    if len(_CLS_CACHE) > 200000:
        _CLS_CACHE.clear()
    _CLS_CACHE[key] = out
    return out


class TraceEvent:
    """One timed record. Times are microseconds; `args` keeps a slim raw reference."""

    __slots__ = (
        "rank", "device", "stream", "ts_us", "dur_us", "name", "cat",
        "corr_id", "args", "phase", "step_id", "comm_class", "ext_id",
    )

    def __init__(
        self,
        rank: int = 0,
        device: Optional[int] = None,
        stream: Any = None,
        ts_us: float = 0.0,
        dur_us: float = 0.0,
        name: str = "",
        cat: str = "kernel",
        corr_id: Optional[int] = None,
        args: Optional[Dict[str, Any]] = None,
        phase: Optional[str] = None,
        step_id: Optional[int] = None,
        comm_class: Optional[str] = None,
        ext_id: Optional[int] = None,
    ) -> None:
        self.rank = rank
        self.device = device
        self.stream = stream
        self.ts_us = float(ts_us)
        self.dur_us = float(dur_us)
        self.name = name
        self.cat = cat
        self.corr_id = corr_id
        self.args = args if args is not None else {}
        self.phase = phase
        self.step_id = step_id
        self.comm_class = comm_class
        self.ext_id = ext_id

    @property
    def end_us(self) -> float:
        return self.ts_us + self.dur_us

    @property
    def is_gpu(self) -> bool:
        return self.cat in GPU_CATS and self.device is not None

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__slots__}

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "TraceEvent(r%s d%s s%s %s %.3f+%.3f %s)" % (
            self.rank, self.device, self.stream, self.cat, self.ts_us, self.dur_us, self.name[:40])


class Trace:
    """A set of events from one or more ranks.

    meta: {"sources": [...], "ranks": {rank: {path, host, base_time_ns, ...}}, "clock": {...}}
    (after model.merge, meta["ranks"][rank] is a list of per-file dicts)
    steps: filled by profile.steps.segment(); list of step dicts.
    """

    def __init__(
        self,
        events: Optional[List[TraceEvent]] = None,
        ranks: Optional[List[int]] = None,
        meta: Optional[Dict[str, Any]] = None,
        limitations: Optional[List[str]] = None,
    ) -> None:
        self.events: List[TraceEvent] = events or []
        self.ranks: List[int] = sorted(set(ranks if ranks is not None else (e.rank for e in self.events)))
        self.meta: Dict[str, Any] = meta or {}
        self.limitations: List[str] = limitations or []
        self.steps: List[Dict[str, Any]] = []

    def gpu_events(self, rank: Optional[int] = None) -> List[TraceEvent]:
        return [e for e in self.events if e.cat in GPU_CATS and e.device is not None
                and (rank is None or e.rank == rank)]

    def by_cat(self, *cats: str) -> List[TraceEvent]:
        return [e for e in self.events if e.cat in cats]

    def limit(self, msg: str) -> None:
        if msg not in self.limitations:
            self.limitations.append(msg)

    def summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for e in self.events:
            counts[e.cat] = counts.get(e.cat, 0) + 1
        return {"n_events": len(self.events), "ranks": self.ranks, "by_cat": counts,
                "n_steps": len(self.steps), "limitations": list(self.limitations)}


def reclassify_comm(events: Iterable[TraceEvent], table: Optional[Sequence[Tuple[str, str]]] = None) -> None:
    """Re-run comm classification on kernel/comm events (e.g. with a user regex table)."""
    for e in events:
        if e.cat not in ("kernel", "comm"):
            continue
        cls = classify_comm(e.name, table)
        e.cat = "comm" if cls else "kernel"
        e.comm_class = cls


def merge(traces: Sequence[Trace]) -> Trace:
    events: List[TraceEvent] = []
    meta: Dict[str, Any] = {"sources": [], "ranks": {}}
    lim: List[str] = []
    for t in traces:
        events.extend(t.events)
        meta["sources"].extend(t.meta.get("sources", []))
        for r, m in (t.meta.get("ranks") or {}).items():
            meta["ranks"].setdefault(r, []).append(m)
        for x in t.limitations:
            if x not in lim:
                lim.append(x)
    ranks = sorted({r for t in traces for r in t.ranks} | {e.rank for e in events})
    return Trace(events, ranks, meta, lim)
