"""Bottleneck analyzers: Trace -> signals dict (signals.json).

All time quantities are microseconds of the trace (profiler-inflated "trace estimates").
Fractions are relative to the step span (one step on one device). Per-step values are
summarised as median and p90.
"""
from __future__ import annotations

import bisect
import heapq
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from drdoom import util
from drdoom.recon.hw import table as hwtable
from drdoom.recon.profile.model import COMM_CLASSES, Trace, TraceEvent, reclassify_comm

Interval = Tuple[float, float]
SIGNALS_VERSION = 1
DEFAULT_EFF = 0.8  # [inferred] attainable fraction of roofline; calibrate on MI308X micro-benchmarks
TOP_N = 25
INFERRED_FLOOR_SANITY_US = 10.0  # [inferred] typical empty-kernel floor is ~2-5 us on MI300-class GPUs

# --------------------------------------------------------------------------- intervals


def union(iv: Iterable[Interval]) -> List[Interval]:
    """Merge intervals (any order, any overlap) into sorted disjoint intervals."""
    out: List[List[float]] = []
    for s, e in sorted(iv):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def total(merged: Sequence[Interval]) -> float:
    return sum(e - s for s, e in merged)


def intersect(a: Sequence[Interval], b: Sequence[Interval]) -> List[Interval]:
    out: List[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def subtract(a: Sequence[Interval], b: Sequence[Interval]) -> List[Interval]:
    """a minus b; both must be merged (sorted, disjoint)."""
    out: List[Interval] = []
    j = 0
    for s, e in a:
        cur = s
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                out.append((cur, b[k][0]))
            cur = max(cur, b[k][1])
            if cur >= e:
                break
            k += 1
        if cur < e:
            out.append((cur, e))
    return out


def clip(merged: Sequence[Interval], lo: float, hi: float) -> List[Interval]:
    return [(max(s, lo), min(e, hi)) for s, e in merged if e > lo and s < hi]


class _Coverage:
    """Fast |[s,e] ∩ merged| queries via prefix sums."""

    def __init__(self, merged: Sequence[Interval]) -> None:
        self.starts = [s for s, _ in merged]
        self.iv = list(merged)
        self.pre = [0.0]
        for s, e in merged:
            self.pre.append(self.pre[-1] + e - s)

    def overlap(self, s: float, e: float) -> float:
        if not self.iv or e <= s:
            return 0.0
        i = max(bisect.bisect_right(self.starts, s) - 1, 0)
        j = bisect.bisect_left(self.starts, e)
        if j <= i:
            return 0.0
        acc = self.pre[j] - self.pre[i]
        # trim partial overlaps at both ends
        fs, fe = self.iv[i]
        if fs < s:
            acc -= min(fe, s) - fs
        ls, le = self.iv[j - 1]
        if le > e:
            acc -= le - max(ls, e)
        return max(acc, 0.0)


# --------------------------------------------------------------------------- name tables

# (regex, classification, backend_guess, editable, opt_hint); first match wins. GEAK vocabulary.
KERNEL_CLASSES: List[Tuple[str, str, str, bool, str]] = [
    (r"flydsl", "fused_custom", "flydsl", True, "FlyDSL kernel; tune or compare against aiter/CK for this shape."),
    (r"^Cijk_|Tensile|hipblaslt", "library_gemm", "hipblaslt", False,
     "Library GEMM; tune via hipBLASLt solution index / swap to aiter or CK GEMM."),
    (r"nccl|rccl|all_?reduce|cross_device_reduce|reduce_?scatter|all_?gather|all_?to_?all|quick_?reduce|mori",
     "communication", "rccl", False, "Collective; overlap with compute or tune comm backend, not a kernel rewrite."),
    (r"aiter|fmoe_|wv_splitk|paged_attention|_mha_|fmha|mla_", "fused_custom", "aiter", True,
     "AITER kernel; check tuned config row and compare backends for this shape."),
    (r"ck_tile|\bck_|_ZN2ck|_ZN7ck_tile|composable_kernel|kernel_gemm_xdl", "fused_custom", "ck", True,
     "Composable Kernel; compare CK instance/config."),
    (r"triton_|_kernel_0d1d|BLOCK_SIZE", "triton", "triton", True, "Triton kernel; extractable, tune configs."),
    (r"attention|attn|flash|decode_attention|prefill", "library_attn", "ck", False,
     "Attention kernel; try attention backend swap."),
    (r"rms_?norm|layer_?norm|rope|rotary|softmax|reduce|topk", "reduction_norm", "triton", True,
     "Norm/rope/softmax; candidate for fusion into neighbour."),
    (r"memcpy|memset|copyBuffer|fillBuffer|DtoH|HtoD|DtoD", "memory", "torch_native", False,
     "Memory op; reduce host roundtrips / copies."),
    (r"elementwise|FillFunctor|fill_|copy_|cast|silu|gelu|act_and_mul|index_|scatter|gather", "elementwise_overhead",
     "torch_native", True, "Elementwise/fill/cast; fuse to collapse dispatches."),
    (r"^_?[a-z0-9_]+_kernel(\.kd)?$|^_?[a-z0-9_]+(\.kd)?$", "triton", "triton", True,
     "Snake_case JIT kernel (likely Triton); extractable."),
]
_KC = [(re.compile(rx, re.IGNORECASE), c, b, ed, h) for rx, c, b, ed, h in KERNEL_CLASSES]

# Backend observed for dispatch audit. Order matters.
BACKEND_TABLE: List[Tuple[str, str]] = [
    (r"flydsl", "flydsl"),
    (r"^Cijk_|Tensile|hipblaslt", "hipblaslt"),
    (r"nccl|rccl", "rccl"),
    (r"aiter.*(fmoe_|_asm|asm_|_ps_)|^_ZN5aiter\d+fmoe|^(fmoe_|mla_a8w8|pa_)", "aiter_asm"),
    (r"aiter|wv_splitk|paged_attention", "aiter"),
    (r"ck_tile|\bck_|_ZN2ck|_ZN7ck_tile|composable_kernel|kernel_gemm_xdl", "ck"),
    (r"at::native|aten::|__amd_rocclr|vectorized_elementwise|elementwise_kernel", "torch_native"),
    (r"triton_|_kernel_0d1d|^_?[a-z0-9_]+_kernel(\.kd)?$", "triton"),
]
_BT = [(re.compile(rx, re.IGNORECASE), b) for rx, b in BACKEND_TABLE]

_SDMA_RX = re.compile(r"sdma|PtoP|peer|DtoD", re.IGNORECASE)


def classify_kernel(name: str) -> Tuple[str, str, bool, str]:
    for rx, c, b, ed, h in _KC:
        if rx.search(name):
            return c, b, ed, h
    return "other", "unknown", True, "Unclassified; inspect source to route."


def backend_of(name: str) -> str:
    for rx, b in _BT:
        if rx.search(name):
            return b
    return "unknown"


def short_name(name: str) -> str:
    """Readable short name; demangles the nested-name prefix of Itanium symbols."""
    n = name[:-3] if name.endswith(".kd") else name
    if n.startswith("_ZN"):
        parts, i = [], 3
        while i < len(n) and n[i].isdigit():
            j = i
            while j < len(n) and n[j].isdigit():
                j += 1
            ln = int(n[i:j])
            parts.append(n[j:j + ln])
            i = j + ln
        if parts:
            return "::".join(parts)[:80]
    n = re.sub(r"^void\s+", "", n)
    n = re.sub(r"\(anonymous namespace\)::", "", n)
    m = re.match(r"[\w:]+", n)
    base = m.group(0) if m else n
    return base[:80]


# --------------------------------------------------------------------------- helpers


def _r(x: Optional[float], nd: int = 6) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def _stats(xs: Sequence[float]) -> Dict[str, Optional[float]]:
    xs = [x for x in xs if x is not None]
    return {"median": _r(util.median(xs)), "p90": _r(util.percentile(xs, 0.9)), "n": len(xs)}


_DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8": 1, "fp4": 0.5}


def _gemm_flops_bytes(ev: TraceEvent) -> Optional[Tuple[float, float, Optional[str]]]:
    """flops/bytes from record_shapes of the launching aten op (GEMM family only)."""
    op = ev.args.get("op")
    dims = ev.args.get("shapes")
    types = ev.args.get("dtypes") or []
    if not op or not isinstance(dims, list):
        return None
    dt = hwtable.norm_dtype(types[0] if types else None)
    if dt is None and len(types) > 1:
        dt = hwtable.norm_dtype(types[1])
    try:
        if op in ("aten::mm", "aten::matmul") and len(dims) >= 2 and len(dims[0]) == 2 and len(dims[1]) == 2:
            (m, k), (_, n) = dims[0], dims[1]
            b = 1
        elif op == "aten::addmm" and len(dims) >= 3:
            (m, k), (_, n) = dims[1], dims[2]
            b = 1
        elif op == "aten::bmm" and len(dims) >= 2 and len(dims[0]) == 3:
            (b, m, k), (_, _, n) = dims[0], dims[1]
        elif op == "aten::linear" and len(dims) >= 2 and dims[0] and len(dims[1]) == 2:
            k = dims[0][-1]
            m = 1
            for d in dims[0][:-1]:
                m *= d
            n = dims[1][0]
            b = 1
        else:
            return None
    except (TypeError, ValueError):
        return None
    size = _DTYPE_BYTES.get(dt or "", 2)
    flops = 2.0 * b * m * n * k
    nbytes = float(b * (m * k + m * n) + (k * n if op != "aten::bmm" else b * k * n)) * size
    return flops, nbytes, dt


def _flops_bytes(ev: TraceEvent) -> Optional[Tuple[float, float, Optional[str], str]]:
    a = ev.args
    fl = a.get("flops", a.get("dd_flops"))
    by = a.get("bytes", a.get("dd_bytes")) if ev.cat != "memcpy" else a.get("bytes")
    if fl is not None or (by is not None and ev.cat != "memcpy"):
        try:
            return float(fl or 0.0), float(by or 0.0), hwtable.norm_dtype(a.get("dtype")), "args"
        except (TypeError, ValueError):
            return None
    g = _gemm_flops_bytes(ev)
    if g:
        return g[0], g[1], g[2], "record_shapes"
    return None


# --------------------------------------------------------------------------- main


PHASE_DOMINANT_FRAC = 0.8


def _select_steps(trace: Trace, phase: Optional[str]) -> Tuple[List[Dict[str, Any]], Optional[str], Dict[str, int]]:
    present: Dict[str, int] = {}
    span: Dict[str, float] = {}
    for st in trace.steps:
        k = st.get("phase") or "unknown"
        present[k] = present.get(k, 0) + 1
        span[k] = span.get(k, 0.0) + float(st.get("span_us") or 0.0)
    if phase == "all" or not present:
        return list(trace.steps), "all", present
    if phase is None:
        # weigh phases by step time, not step count: a serving trace has many short decode steps and
        # a few long prefill steps that can hold most of the GPU time
        tot = sum(span.values())
        top = max(sorted(present), key=lambda k: (span.get(k, 0.0), present[k]))
        if tot > 0 and span.get(top, 0.0) / tot < PHASE_DOMINANT_FRAC:
            return list(trace.steps), "all", present
        phase = top
    sel = [st for st in trace.steps if (st.get("phase") or "unknown") == phase]
    return sel, phase, present


def phase_mix(trace: Trace) -> Dict[str, Dict[str, float]]:
    """Per-phase step count and share of summed step time (per rank, then summed)."""
    span: Dict[str, float] = {}
    cnt: Dict[str, int] = {}
    for st in trace.steps:
        k = st.get("phase") or "unknown"
        span[k] = span.get(k, 0.0) + float(st.get("span_us") or 0.0)
        cnt[k] = cnt.get(k, 0) + 1
    tot = sum(span.values()) or 1.0
    return {k: {"steps": cnt[k], "time_frac": _r(span[k] / tot), "time_ms": _r(span[k] / 1000.0)}
            for k in sorted(span)}


def analyze(trace: Trace, hw: Optional[Dict[str, Any]] = None, opts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    opts = dict(opts or {})
    lim: List[str] = list(trace.limitations)
    if opts.get("comm_table"):
        reclassify_comm(trace.events, opts["comm_table"])
    if not trace.steps:
        from drdoom.recon.profile import steps as steps_mod

        steps_mod.segment(trace, opts.get("marker_regex"), opts.get("gap_us"))
        for x in trace.limitations:
            if x not in lim:
                lim.append(x)
    sel_steps, phase, present = _select_steps(trace, opts.get("phase"))
    if len(present) > 1 and phase != "all":
        lim.append("mixed phases %s; analyzing phase=%s only (%d steps); use opts.phase to change"
                   % (present, phase, len(sel_steps)))
    step_of = {(st["rank"], st["step_id"]): st for st in sel_steps}

    # Group selected GPU events by (rank, device, step_id).
    groups: Dict[Tuple[int, int, int], List[TraceEvent]] = {}
    for e in trace.events:
        if e.cat in ("kernel", "memcpy", "comm") and e.device is not None and e.step_id is not None \
                and (e.rank, e.step_id) in step_of:
            groups.setdefault((e.rank, e.device, e.step_id), []).append(e)

    signals: Dict[str, Any] = {
        "version": SIGNALS_VERSION,
        "phase": phase,
        "phases_present": present,
        "phase_mix": phase_mix(trace),
        "step_coverage": trace.meta.get("step_coverage"),
        "ranks": list(trace.ranks),
        "n_steps": len(sel_steps),
        "n_device_steps": len(groups),
        "step_inferred": bool(trace.meta.get("step_inferred")),
        "units": {"time": "us (trace estimate)", "frac": "fraction of step span"},
    }
    if not groups:
        lim.append("no GPU events inside selected steps; GPU signals unavailable")

    per_step: List[Dict[str, Any]] = []
    excl_by_event: Dict[int, float] = {}
    gap_heap: List[Tuple[float, int, Dict[str, Any]]] = []
    gap_seq = 0
    for (rank, dev, sid), evs in sorted(groups.items(), key=lambda kv: kv[0]):
        st = step_of[(rank, sid)]
        lo, hi = st["start_us"], st["end_us"]
        span = hi - lo
        if span <= 0:
            continue
        comp = union((e.ts_us, e.end_us) for e in evs if e.cat != "comm")
        comm = union((e.ts_us, e.end_us) for e in evs if e.cat == "comm")
        comp, comm = clip(comp, lo, hi), clip(comm, lo, hi)
        allb = union(list(comp) + list(comm))
        compute_only = total(subtract(comp, comm))
        comm_exposed = total(subtract(comm, comp))
        overlapped = total(intersect(comp, comm))
        idle = max(0.0, span - total(allb))
        exp_cls: Dict[str, float] = {}
        raw_cls: Dict[str, float] = {}
        for c in COMM_CLASSES:
            mc = union((e.ts_us, e.end_us) for e in evs if e.cat == "comm" and e.comm_class == c)
            if mc:
                mc = clip(mc, lo, hi)
                raw_cls[c] = total(mc)
                exp_cls[c] = total(subtract(mc, comp))
        n_k = sum(1 for e in evs if e.cat in ("kernel", "comm"))
        sdma = [e for e in evs if e.cat == "memcpy" and _SDMA_RX.search(e.name)]
        per_step.append({
            "rank": rank, "device": dev, "step_id": sid, "phase": st.get("phase"), "span_us": span,
            "compute_only": compute_only, "comm_exposed": comm_exposed, "overlapped": overlapped, "idle": idle,
            "busy": total(allb), "comm_raw": total(comm), "exposed_by_class": exp_cls, "raw_by_class": raw_cls,
            "n_kernels": n_k, "n_events": len(evs), "sdma_like_us": sum(e.dur_us for e in sdma),
            "sdma_like_n": len(sdma),
        })
        # exclusive time: own interval minus union of other streams on the same device
        by_stream: Dict[Any, List[TraceEvent]] = {}
        for e in evs:
            by_stream.setdefault(e.stream, []).append(e)
        if len(by_stream) == 1:
            for e in evs:
                excl_by_event[id(e)] = e.dur_us
        else:
            for s, sevs in by_stream.items():
                others = union((e.ts_us, e.end_us) for s2, l2 in by_stream.items() if s2 != s for e in l2)
                cov = _Coverage(others)
                for e in sevs:
                    excl_by_event[id(e)] = e.dur_us - cov.overlap(e.ts_us, e.end_us)
        # largest gaps per (device, stream)
        for s, sevs in by_stream.items():
            sevs.sort(key=lambda x: x.ts_us)
            cur_end, cur_name = None, None
            for e in sevs:
                if cur_end is not None and e.ts_us > cur_end:
                    g = e.ts_us - cur_end
                    item = {"rank": rank, "device": dev, "stream": s, "step_id": sid, "gap_us": _r(g, 3),
                            "start_us": _r(cur_end, 3), "before_kernel": cur_name, "after_kernel": e.name}
                    gap_seq += 1
                    if len(gap_heap) < 10:
                        heapq.heappush(gap_heap, (g, -gap_seq, item))
                    elif g > gap_heap[0][0]:
                        heapq.heapreplace(gap_heap, (g, -gap_seq, item))
                if cur_end is None or e.end_us >= cur_end:
                    cur_end, cur_name = e.end_us, e.name

    spans = [p["span_us"] for p in per_step]
    sum_span = sum(spans)
    signals["step_us"] = _stats(spans)

    # ---- idle
    per_dev: Dict[str, List[float]] = {}
    for p in per_step:
        per_dev.setdefault("r%d:d%d" % (p["rank"], p["device"]), []).append(p["idle"] / p["span_us"])
    idle_fracs = [p["idle"] / p["span_us"] for p in per_step]
    signals["idle"] = {
        "idle_frac": _r(util.median(idle_fracs)),
        "idle_frac_p90": _r(util.percentile(idle_fracs, 0.9)),
        "per_device": {k: _stats(v) for k, v in sorted(per_dev.items())},
        "top_gaps": [it for _, _, it in sorted(gap_heap, key=lambda x: (-x[0], -x[1]))],
        "formula": "idle = 1 - |union(kernel,memcpy,comm intervals)| / step_span, per (rank, device, step)",
        "confidence": "medium" if signals["step_inferred"] else "high",
    }

    # ---- per-call / exclusive (GEAK profile_topN.json + exclusive_ms/hidden_ms)
    agg: Dict[str, Dict[str, Any]] = {}
    for evs in groups.values():
        for e in evs:
            d = agg.get(e.name)
            if d is None:
                d = agg[e.name] = {"durs": [], "excl": 0.0, "shapes": [], "dtypes": [], "cat": e.cat,
                                   "comm_class": e.comm_class, "events": []}
            d["durs"].append(e.dur_us)
            d["excl"] += excl_by_event.get(id(e), e.dur_us)
            d["events"].append(e)
            shp = e.args.get("shapes")
            if shp is not None and len(d["shapes"]) < 5 and shp not in d["shapes"]:
                d["shapes"].append(shp)
            for t in (e.args.get("dtypes") or []):
                if t and t not in d["dtypes"] and len(d["dtypes"]) < 8:
                    d["dtypes"].append(t)
    total_gpu = sum(sum(d["durs"]) for d in agg.values())
    rows = []
    for name, d in agg.items():
        tot = sum(d["durs"])
        cls, backend, editable, hint = classify_kernel(name)
        if d["cat"] == "memcpy":
            cls, backend, editable = "memory", "torch_native", False
        rows.append({
            "name": name, "short_name": short_name(name), "calls": len(d["durs"]),
            "total_ms": _r(tot / 1000.0), "avg_us": _r(tot / len(d["durs"]), 3),
            "median_us": _r(util.median(d["durs"]), 3), "p90_us": _r(util.percentile(d["durs"], 0.9), 3),
            "pct_gpu_time": _r(100.0 * tot / total_gpu if total_gpu else 0.0, 4),
            "shapes": d["shapes"], "dtypes": d["dtypes"], "classification": cls, "backend_guess": backend,
            "editable": editable, "opt_hint": hint,
            "exclusive_ms": _r(d["excl"] / 1000.0), "hidden_ms": _r(max(0.0, tot - d["excl"]) / 1000.0),
            "excl_step_frac": _r(d["excl"] / sum_span if sum_span else 0.0),
            "cat": d["cat"], "comm_class": d["comm_class"],
        })
    rows.sort(key=lambda r: (-r["total_ms"], r["name"]))
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    top_n = int(opts.get("top_n", TOP_N))
    n_launch = sum(r["calls"] for r in rows if r["cat"] in ("kernel", "comm"))
    sources = sorted({m.get("source") for ms in trace.meta.get("ranks", {}).values() for m in
                      (ms if isinstance(ms, list) else [ms])} - {None})
    signals["per_call"] = {
        "source": sources[0] if len(sources) == 1 else ("merged" if sources else "unknown"),
        "total_gpu_time_ms": _r(total_gpu / 1000.0),
        "num_kernel_launches": n_launch,
        "num_distinct_kernels": len(rows),
        "top_kernels": rows[:top_n],
        "phase": phase,
        "note": "totals summed over ranks and selected steps; exclusive = own interval minus other streams on same device",
    }

    # ---- dispatch floor
    floor_meas = opts.get("floor_per_kernel_us") or hwtable.empty_kernel_us(hw)
    kern_meds = [r["median_us"] for r in rows if r["cat"] in ("kernel", "comm") and r["median_us"]]
    if floor_meas:
        floor, fsrc = float(floor_meas), "measured"
    elif kern_meds:
        floor, fsrc = min(kern_meds), "inferred"
        if floor > INFERRED_FLOOR_SANITY_US:
            lim.append("dispatch_floor: inferred floor %.1f us (shortest kernel median) is far above a launch floor; "
                       "floor_frac overstates launch cost; run `doom hw calibrate`" % floor)
    else:
        floor, fsrc = None, "unknown"
    nk = [p["n_kernels"] for p in per_step]
    ffr = [floor * p["n_kernels"] / p["span_us"] for p in per_step] if floor else []
    signals["dispatch_floor"] = {
        "floor_per_kernel_us": _r(floor, 4), "source": fsrc,
        "n_kernels_per_step": _r(util.median(nk), 2),
        "floor_frac": _r(util.median(ffr)), "floor_frac_p90": _r(util.percentile(ffr, 0.9)),
        "label": "estimate",
        "formula": "floor_frac = floor_per_kernel x n_kernels_per_step / step_us",
    }

    # ---- roofline
    signals["roofline"] = _roofline(rows, agg, hw, float(opts.get("eff", DEFAULT_EFF)), lim)

    # ---- exposed comm
    ex: Dict[str, Any] = {}
    rawc: Dict[str, Any] = {}
    for c in COMM_CLASSES:
        if any(c in p["raw_by_class"] for p in per_step):
            ex[c] = _r(util.median([p["exposed_by_class"].get(c, 0.0) / p["span_us"] for p in per_step]))
            rawc[c] = _r(util.median([p["raw_by_class"].get(c, 0.0) / p["span_us"] for p in per_step]))
    signals["exposed_comm"] = {
        "exposed_comm_frac": ex,
        "raw_comm_frac": rawc,
        "total_exposed_frac": _r(util.median([p["comm_exposed"] / p["span_us"] for p in per_step])) if per_step else None,
        "total_raw_frac": _r(util.median([p["comm_raw"] / p["span_us"] for p in per_step])) if per_step else None,
        "overlappable_compute_frac": _r(util.median([p["compute_only"] / p["span_us"] for p in per_step])) if per_step else None,
        "sdma_like": {"n": sum(p["sdma_like_n"] for p in per_step),
                      "total_us": _r(sum(p["sdma_like_us"] for p in per_step), 3),
                      "note": "memcpy events matching sdma/PtoP/peer/DtoD; not counted as comm"},
        "formula": "exposed_c = |union(comm class c) - union(same-device non-comm)| / step_span",
        "label": "estimate",
    }

    # ---- rank skew
    signals["rank_skew"] = _rank_skew(trace, groups, step_of, lim)

    # ---- dispatch audit
    signals["dispatch_audit"] = _dispatch_audit(rows, opts, lim)

    # ---- partition (mutually exclusive; sums to step span)
    keys = ("compute_only", "comm_exposed", "overlapped", "idle")
    frac = {k: _r(sum(p[k] for p in per_step) / sum_span if sum_span else 0.0) for k in keys}
    signals["partition"] = {
        "keys": list(keys),
        "frac": frac,
        "per_step": [dict({"rank": p["rank"], "device": p["device"], "step_id": p["step_id"],
                           "step_us": _r(p["span_us"], 3)},
                          **{k: _r(p[k] / p["span_us"]) for k in keys}) for p in per_step],
        "note": "mutually exclusive per (rank, device, step): compute_only + comm_exposed + overlapped + idle = 1; "
                "frac is time-weighted over steps",
    }
    if opts.get("untraced_step_us") and signals["step_us"]["median"]:
        signals["inflation"] = {"traced_step_us": signals["step_us"]["median"],
                                "untraced_step_us": opts["untraced_step_us"],
                                "inflation": _r(signals["step_us"]["median"] / float(opts["untraced_step_us"])),
                                "note": "diagnostic only; never used to rescale event durations"}
    signals["clock"] = trace.meta.get("clock")
    signals["limitations"] = lim
    return signals


def _roofline(rows: List[Dict[str, Any]], agg: Dict[str, Dict[str, Any]], hw: Optional[Dict[str, Any]],
              eff: float, lim: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"eff": eff, "eff_source": "inferred", "kernels": [], "label": "estimate",
                           "formula": "t_roof = max(flops/peak[dtype], bytes/achievable_bw); ratio = measured/t_roof; "
                                      "attainable = max(1, ratio*eff); expected_e2e_gain = pct*(1-1/attainable)"}
    if not hw:
        lim.append("roofline: no hardware entry; ratio unknown for all kernels")
        out["status"] = "unknown"
        return out
    bw = hwtable.achievable_bw(hw)
    out["achievable_bw"] = bw
    known_us = 0.0
    tot_us = 0.0
    for r in rows:
        d = agg[r["name"]]
        tot_us += sum(d["durs"])
        if r["cat"] == "comm":
            continue
        meas = 0.0
        t_roof = 0.0
        t_fl = 0.0
        t_by = 0.0
        srcs = set()
        n_known = 0
        for e in d["events"]:
            fb = _flops_bytes(e)
            if fb is None:
                continue
            fl, by, dt, src = fb
            pk = hwtable.peak_flops(hw, dt or "bf16")
            if pk is None:
                continue
            tf = fl / pk["value"]
            tb = by / bw["value"]
            t_fl += tf
            t_by += tb
            t_roof += max(tf, tb)
            meas += e.dur_us * 1e-6
            srcs.add(src)
            n_known += 1
        if n_known == 0 or t_roof <= 0:
            continue
        known_us += meas * 1e6
        ratio = meas / t_roof
        att = max(1.0, ratio * eff)
        pct = (r["pct_gpu_time"] or 0.0) / 100.0
        out["kernels"].append({
            "name": r["name"], "short_name": r["short_name"], "calls_known": n_known, "calls": r["calls"],
            "ratio": _r(ratio, 4), "attainable": _r(att, 4), "pct_gpu_time": r["pct_gpu_time"],
            "excl_step_frac": r["excl_step_frac"],
            "expected_e2e_gain": _r(pct * (1.0 - 1.0 / att)),
            "bound": "memory" if t_by >= t_fl else "compute",
            "flops_bytes_source": sorted(srcs),
        })
    out["known_frac"] = _r(known_us / tot_us if tot_us else 0.0)
    out["status"] = "ok" if out["kernels"] else "unknown"
    if not out["kernels"]:
        lim.append("roofline: no kernel has flops/bytes (args or GEMM record_shapes); bound=unknown")
    if bw["source"] != "measured" or hw.get("status") == "uncalibrated":
        lim.append("roofline: peaks/bandwidth for %s are %s (not calibrated)" % (hw.get("name"), hw.get("status")))
    return out


def _rank_skew(trace: Trace, groups: Dict[Tuple[int, int, int], List[TraceEvent]],
               step_of: Dict[Tuple[int, int], Dict[str, Any]], lim: List[str]) -> Dict[str, Any]:
    clock = trace.meta.get("clock") or {}
    out: Dict[str, Any] = {"status": "unknown", "skew_frac": None, "last_rank_hist": {}, "wait_vs_work": None,
                           "clock_evidence": clock.get("evidence", "none"),
                           "match_key": "(phase, step_id, comm_class, seq within step)"}
    ranks = sorted({k[0] for k in groups})
    if len(ranks) < 2:
        out["status"] = "n/a"
        out["clock_evidence"] = clock.get("evidence") or "single rank"
        return out
    if not clock.get("shared"):
        lim.append("rank_skew: no shared-clock evidence (%s); cross-rank skew = unknown" % clock.get("evidence"))
        return out
    off = clock.get("offset_us") or {}
    inst: Dict[Tuple[Any, ...], Dict[int, Tuple[float, float]]] = {}
    for (rank, dev, sid), evs in groups.items():
        seq: Dict[Tuple[int, Optional[str]], int] = {}
        ph = step_of[(rank, sid)].get("phase")
        for e in sorted((e for e in evs if e.cat == "comm"), key=lambda x: x.ts_us):
            k = (sid, e.comm_class)
            n = seq.get(k, 0)
            seq[k] = n + 1
            inst.setdefault((ph, sid, e.comm_class, n), {})[rank] = (e.ts_us + float(off.get(rank, 0.0)), e.dur_us)
    matched = {k: v for k, v in inst.items() if len(v) == len(ranks)}
    if not matched:
        lim.append("rank_skew: no collective instance matched on all ranks")
        out["status"] = "unknown"
        out["n_unmatched"] = len(inst)
        return out
    hist: Dict[str, int] = {}
    skew_by_step: Dict[Any, float] = {}
    sum_skew = 0.0
    sum_comm = 0.0
    for k, v in matched.items():
        entries = {r: t for r, (t, _) in v.items()}
        last = max(entries, key=lambda r: (entries[r], r))
        sk = max(entries.values()) - min(entries.values())
        hist[str(last)] = hist.get(str(last), 0) + 1
        skew_by_step[k[1]] = skew_by_step.get(k[1], 0.0) + sk
        sum_skew += sk * (len(v) - 1)
        sum_comm += sum(d for _, d in v.values())
    fr = []
    for sid, sk in skew_by_step.items():
        sp = [step_of[(r, sid)]["end_us"] - step_of[(r, sid)]["start_us"] for r in ranks if (r, sid) in step_of]
        m = util.median(sp)
        if m:
            fr.append(sk / m)
    out.update({
        "status": "ok", "skew_frac": _r(util.median(fr)), "skew_frac_p90": _r(util.percentile(fr, 0.9)),
        "last_rank_hist": dict(sorted(hist.items())),
        "wait_vs_work": _r(sum_skew / sum_comm if sum_comm else None),
        "n_instances": len(matched), "n_unmatched": len(inst) - len(matched),
        "anchor_offset_us": {str(r): off.get(r, 0.0) for r in ranks},
        "note": "skew = max-min entry time per instance; wait_vs_work = waited time on early ranks / total comm time",
    })
    lim.append("rank_skew: communication group not in trace; matched by comm_class as group proxy")
    return out


_TUNED_HIT = re.compile(r"shape is M:\s*(\d+),\s*N:\s*(\d+),\s*K:\s*(\d+).*?(?:is tuned|found padded)"
                        r"(?:.*?kernel name is\s*(\S+))?")
_TUNED_MISS = re.compile(r"(?:shape is |shape )?M:\s*(\d+),?\s*N:\s*(\d+),?\s*K:\s*(\d+).*?"
                         r"(?:not found tuned config|has no tuned config|untuned)", re.IGNORECASE)


def _gemm_mnk(shapes: List[Any]) -> List[Tuple[int, int, int]]:
    out = []
    for s in shapes or []:
        try:
            if len(s) >= 2 and len(s[0]) == 2 and len(s[1]) == 2:
                out.append((int(s[0][0]), int(s[1][1]) if s[1][0] == s[0][1] else int(s[1][0]), int(s[0][1])))
        except (TypeError, IndexError, ValueError):
            continue
    return out


def _dispatch_audit(rows: List[Dict[str, Any]], opts: Dict[str, Any], lim: List[str]) -> Dict[str, Any]:
    logs = opts.get("logs") or []
    if isinstance(logs, str):
        logs = util.read_text(logs).splitlines() if "\n" not in logs else logs.splitlines()
    hits: List[Dict[str, Any]] = []
    misses: List[Tuple[int, int, int]] = []
    for line in logs:
        m = _TUNED_HIT.search(line)
        if m:
            hits.append({"mnk": (int(m.group(1)), int(m.group(2)), int(m.group(3))), "kernel": m.group(4)})
            continue
        m = _TUNED_MISS.search(line)
        if m:
            misses.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    expected = opts.get("backend_expected") or {}
    hot = [r for r in rows if r["cat"] != "comm"][: int(opts.get("audit_top", 10))]
    items = []
    for r in hot:
        obs = backend_of(r["name"])
        exp = None
        for key, b in expected.items():
            if key == r["classification"] or (key not in ("library_gemm", "library_attn", "triton", "fused_custom",
                                                          "reduction_norm", "elementwise_overhead", "memory", "other")
                                              and re.search(key, r["name"], re.IGNORECASE)):
                exp = b
                break
        mnks = _gemm_mnk(r.get("shapes") or [])
        tuned, ev = "unknown", "no tuned-config log evidence"
        hit = next((h for h in hits if (h["kernel"] and h["kernel"] in r["name"]) or h["mnk"] in mnks), None)
        miss = next((x for x in misses if x in mnks), None)
        if hit:
            tuned, ev = "hit", "log: shape M,N,K=%s tuned%s" % (hit["mnk"], (" kernel " + hit["kernel"]) if hit["kernel"] else "")
        elif miss:
            tuned, ev = "miss", "log: shape M,N,K=%s not in tuned table" % (miss,)
        items.append({"name": r["name"], "short_name": r["short_name"], "pct_gpu_time": r["pct_gpu_time"],
                      "excl_step_frac": r["excl_step_frac"], "classification": r["classification"],
                      "backend_observed": obs, "backend_expected": exp,
                      "mismatch": bool(exp and obs != "unknown" and exp != obs),
                      "tuned_row": tuned, "evidence": ev})
    if not logs:
        lim.append("dispatch_audit: no tuned-config logs (AITER_LOG_TUNED_CONFIG); tuned_row=unknown")
    return {"items": items, "tuned_summary": {"hits": len(hits), "misses": len(misses),
                                              "miss_shapes": [list(x) for x in misses[:20]]},
            "backend_table": [b for _, b in BACKEND_TABLE]}
