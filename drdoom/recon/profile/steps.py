"""Step segmentation: marker windows first, GPU idle gaps as fallback (step_inferred=true)."""
from __future__ import annotations

import bisect
import re
from typing import Any, Dict, List, Optional

from drdoom.recon.profile.model import GPU_CATS, Trace, TraceEvent

# SGLang emits `step[DECODE bs=1]` / `step[EXTEND ...]`; torch emits `ProfilerStep#N`.
DEFAULT_MARKER_REGEX = r"^step\[|^ProfilerStep#\d+|^(forward_)?(decode|extend|prefill)_?(step|batch)\b"
PHASE_PATTERNS = [
    (re.compile(r"decode", re.IGNORECASE), "decode"),
    (re.compile(r"extend|prefill", re.IGNORECASE), "prefill"),
    (re.compile(r"mixed", re.IGNORECASE), "mixed"),
]
MIN_SPLIT_GAP_US = 50.0
MIN_GAP_RATIO = 4.0
STEP_COVERAGE_WARN = 0.10


_TOKS_RX = re.compile(r"\bbs=(\d+)\b.*\btoks=(\d+)")
# Speculative decoding (SGLang EAGLE/MTP): `step[VERIFY bs=14]` is the target-model decode step;
# `step[DRAFT bs=1 toks=12000]` is the draft model extending a fresh prefill (prefill work), while a
# draft step with ~1 token per request is decode work.
_SPEC_VERIFY_RX = re.compile(r"\b(target_)?verify\b", re.IGNORECASE)
_SPEC_DRAFT_RX = re.compile(r"\bdraft", re.IGNORECASE)
DRAFT_PREFILL_TOKS_PER_REQ = 32


def phase_of(name: str) -> Optional[str]:
    if _SPEC_VERIFY_RX.search(name):
        return "decode"
    if _SPEC_DRAFT_RX.search(name):
        m = _TOKS_RX.search(name)
        if m and int(m.group(2)) >= DRAFT_PREFILL_TOKS_PER_REQ * max(1, int(m.group(1))):
            return "prefill"
        return "decode"
    for rx, ph in PHASE_PATTERNS:
        if rx.search(name):
            return ph
    return None


def _dedupe_windows(ms: List[TraceEvent]) -> List[TraceEvent]:
    out: List[TraceEvent] = []
    for m in sorted(ms, key=lambda x: (x.ts_us, -x.dur_us)):
        if out and m.ts_us >= out[-1].ts_us and m.end_us <= out[-1].end_us:
            continue  # nested inside the previous window
        out.append(m)
    return out


def infer_gap_threshold(gaps: List[float], min_gap_us: float = MIN_SPLIT_GAP_US,
                        min_ratio: float = MIN_GAP_RATIO) -> Optional[float]:
    """Natural break in the gap distribution: the largest ratio between consecutive
    sorted gaps, among gaps >= min_gap_us. Returns None when no clear break exists."""
    g = sorted((x for x in gaps if x > 0), reverse=True)
    best = None
    best_ratio = min_ratio
    for i in range(len(g)):
        if g[i] < min_gap_us:
            break
        # the smallest gap is compared against min_gap_us (no intra-step gaps at all)
        nxt = g[i + 1] if i + 1 < len(g) else 0.0
        ratio = g[i] / max(nxt, min_gap_us if i + 1 == len(g) else 1e-9)
        if ratio >= best_ratio and (ratio > best_ratio or best is None):
            best, best_ratio = g[i], ratio
    return best


def _union_gaps(evs: List[TraceEvent]) -> List[Any]:
    """[(gap_start, gap_end)] between merged busy intervals, evs sorted by ts."""
    gaps = []
    cur_end = None
    for e in evs:
        if cur_end is not None and e.ts_us > cur_end:
            gaps.append((cur_end, e.ts_us))
        cur_end = e.end_us if cur_end is None else max(cur_end, e.end_us)
    return gaps


def segment(trace: Trace, marker_regex: Optional[str] = None, gap_us: Optional[float] = None) -> List[Dict[str, Any]]:
    """Assign step_id/phase to GPU events and fill trace.steps. Returns trace.steps."""
    rx = re.compile(marker_regex or DEFAULT_MARKER_REGEX)
    steps: List[Dict[str, Any]] = []
    by_rank: Dict[int, List[TraceEvent]] = {}
    markers: Dict[int, List[TraceEvent]] = {}
    runtime_ts: Dict[int, Dict[int, float]] = {}
    for e in trace.events:
        if e.cat in GPU_CATS and e.device is not None:
            by_rank.setdefault(e.rank, []).append(e)
        elif e.cat == "marker" and rx.search(e.name):
            markers.setdefault(e.rank, []).append(e)
        elif e.cat == "runtime" and e.corr_id is not None:
            runtime_ts.setdefault(e.rank, {})[e.corr_id] = e.ts_us
    any_inferred = False
    for rank in sorted(by_rank):
        gpu = sorted(by_rank[rank], key=lambda x: x.ts_us)
        ms = markers.get(rank, [])
        gpu_ms = _dedupe_windows([m for m in ms if m.args.get("side") == "gpu"])
        cpu_ms = _dedupe_windows([m for m in ms if m.args.get("side") != "gpu"])
        rsteps: List[Dict[str, Any]] = []
        if gpu_ms:
            starts = [m.ts_us for m in gpu_ms]
            for i, m in enumerate(gpu_ms):
                rsteps.append({"rank": rank, "step_id": i, "start_us": m.ts_us, "end_us": m.end_us,
                               "phase": phase_of(m.name), "name": m.name, "inferred": False,
                               "source": "gpu_marker", "n_events": 0})
            for e in gpu:
                i = bisect.bisect_right(starts, e.ts_us) - 1
                if i >= 0 and e.ts_us < gpu_ms[i].end_us:
                    e.step_id = i
                    e.phase = rsteps[i]["phase"]
                    rsteps[i]["n_events"] += 1
        elif cpu_ms and runtime_ts.get(rank):
            launch = runtime_ts[rank]
            starts = [m.ts_us for m in cpu_ms]
            spans: Dict[int, List[float]] = {}
            for e in gpu:
                t = launch.get(e.corr_id) if e.corr_id is not None else None
                if t is None:
                    continue
                i = bisect.bisect_right(starts, t) - 1
                if i >= 0 and t < cpu_ms[i].end_us:
                    e.step_id = i
                    e.phase = phase_of(cpu_ms[i].name)
                    sp = spans.setdefault(i, [e.ts_us, e.end_us, 0])
                    sp[0] = min(sp[0], e.ts_us)
                    sp[1] = max(sp[1], e.end_us)
                    sp[2] += 1
            for i, m in enumerate(cpu_ms):
                if i in spans:
                    rsteps.append({"rank": rank, "step_id": i, "start_us": spans[i][0], "end_us": spans[i][1],
                                   "phase": phase_of(m.name), "name": m.name, "inferred": False,
                                   "source": "cpu_marker+correlation", "n_events": int(spans[i][2])})
        if not rsteps:
            any_inferred = True
            if ms and not gpu_ms:
                trace.limit("rank %d: only host-side step markers and no runtime correlation; steps inferred from GPU gaps" % rank)
            gaps = _union_gaps(gpu)
            thr = gap_us if gap_us is not None else infer_gap_threshold([b - a for a, b in gaps])
            cuts = [b for a, b in gaps if thr is not None and (b - a) >= thr]
            bounds = [gpu[0].ts_us] + cuts if gpu else []
            for i, s in enumerate(bounds):
                rsteps.append({"rank": rank, "step_id": i, "start_us": s, "end_us": s, "phase": None,
                               "name": "inferred", "inferred": True, "source": "gpu_gap",
                               "gap_threshold_us": thr, "n_events": 0})
            for e in gpu:
                i = bisect.bisect_right(bounds, e.ts_us) - 1
                i = max(i, 0)
                e.step_id = i
                st = rsteps[i]
                st["end_us"] = max(st["end_us"], e.end_us)
                st["n_events"] += 1
        for st in rsteps:
            st["span_us"] = max(0.0, st["end_us"] - st["start_us"])
        tot = sum(e.dur_us for e in gpu)
        outside = sum(e.dur_us for e in gpu if e.step_id is None)
        if tot > 0 and outside / tot > STEP_COVERAGE_WARN:
            trace.limit("rank %d: %.0f%% of GPU time is outside every step window and is not analyzed "
                        "(unmarked work, e.g. speculative draft steps between markers)" % (rank, 100.0 * outside / tot))
        trace.meta.setdefault("step_coverage", {})[rank] = round(1.0 - outside / tot, 4) if tot > 0 else None
        steps.extend(rsteps)
    trace.steps = steps
    trace.meta["step_inferred"] = any_inferred
    if any_inferred:
        trace.limit("step boundaries inferred from GPU idle gaps (step_inferred=true)")
    return steps
