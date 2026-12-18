"""Triage rules: signals -> optimization candidates (spec §4.3).

Each candidate carries its threshold source tags, ceiling semantics (bound | estimate | unknown),
prior confidence, ladder tier, cost and score = gain x confidence / cost.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

# Ladder tiers (lower = cheaper lever first).
TIERS = {
    0: "配置 / 环境变量 / 后端",
    1: "调优表",
    2: "launch / graph / 融合",
    3: "通信 overlap",
    4: "任务并行",
    5: "量化",
    6: "kernel 重写",
}
# [inferred] engineer-hours per tier; recalibrate from ms.close history.
TIER_COST = {0: 1.0, 1: 2.0, 2: 4.0, 3: 8.0, 4: 8.0, 5: 12.0, 6: 16.0}

# Thresholds (spec §4.3).
TH_IDLE = 0.20          # [CS gpu-decode-bottleneck-triage]
TH_FLOOR = 0.25         # [CS perf-ab-hygiene]
TH_EXPOSED_COMM = 0.10  # [inferred]
TH_MEM_RATIO = 1.25     # [GEAK roofline]
TH_KERNEL_RATIO = 2.0   # [GEAK Amdahl]
TH_KERNEL_PCT = 5.0     # percent of GPU time [inferred]
TH_SKEW = 0.10          # [inferred]
TH_KNEE_FRAC = 0.25     # knee below 1/4 of max swept concurrency counts as early [inferred]
TH_KNEE_GAIN = 0.10     # <10% throughput gain on the next concurrency step = saturated [inferred]
TH_TTFT_JITTER = 2.0    # TTFT p99/p50 [CS serving-benchmark-sweep]

DEFAULT_CTX = {"noise_floor": 0.01, "target_gain": None, "serving_sweep": None, "enable_batch2": False}


def _cand(rule: str, category: str, tier: int, inference: str, evidence: Dict[str, Any],
          kind: str, gain: Optional[float], formula: str, source: List[str], confidence: float,
          pct_gpu: Optional[float] = None, suffix: str = "") -> Dict[str, Any]:
    return {
        "id": rule + (":" + suffix if suffix else ""),
        "rule": rule, "category": category, "tier": tier, "tier_name": TIERS[tier],
        "inference": inference, "evidence": evidence,
        "ceiling": {"kind": kind, "gain": None if gain is None else round(max(0.0, float(gain)), 6),
                    "formula": formula},
        "source": source, "confidence": confidence, "pct_gpu": pct_gpu,
    }


def r1_launch_bound(s: Dict[str, Any], ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    idle = (s.get("idle") or {}).get("idle_frac")
    df = s.get("dispatch_floor") or {}
    floor = df.get("floor_frac")
    if not ((idle is not None and idle > TH_IDLE) or (floor is not None and floor > TH_FLOOR)):
        return []
    removable = float(ctx.get("removable_kernel_frac", 1.0))
    gain = min(0.95, (idle or 0.0) + (floor or 0.0) * removable)
    return [_cand(
        "R1", "launch / graph / 融合", 2, "launch-bound：GPU 空闲或逐 kernel 固定开销占比高",
        {"idle_frac": idle, "floor_frac": floor, "floor_per_kernel_us": df.get("floor_per_kernel_us"),
         "floor_source": df.get("source"), "n_kernels_per_step": df.get("n_kernels_per_step"),
         "top_gaps": ((s.get("idle") or {}).get("top_gaps") or [])[:3],
         "thresholds": {"idle_frac": TH_IDLE, "floor_frac": TH_FLOOR}},
        "estimate", gain, "idle_frac + floor_per_kernel x removable_kernels / step_us (trace estimate)",
        ["[CS gpu-decode-bottleneck-triage]", "[CS perf-ab-hygiene]", "[inferred]"], 0.6)]


def r2_backend(s: Dict[str, Any], ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    audit = s.get("dispatch_audit") or {}
    items = audit.get("items") or []
    gaps = ctx.get("backend_gap") or {}  # {name or short_name: relative time saved on switch}
    out = []

    def gain_of(sel: List[Dict[str, Any]]) -> Optional[float]:
        if not gaps:
            return None
        g = 0.0
        found = False
        for it in sel:
            v = gaps.get(it["name"], gaps.get(it["short_name"]))
            if v is not None:
                g += float(v) * (it.get("excl_step_frac") or 0.0)
                found = True
        return g if found else None

    mism = [it for it in items if it.get("mismatch")]
    if mism:
        out.append(_cand(
            "R2", "后端选择 / 静默回退", 0, "选错了实现：实际后端与 playbook 推荐不一致",
            {"kernels": [{k: it[k] for k in ("short_name", "backend_observed", "backend_expected", "pct_gpu_time")}
                         for it in mism]},
            "estimate" if gain_of(mism) is not None else "unknown", gain_of(mism),
            "sum(backend gap x share); gap from backend playbook or micro-benchmark",
            ["[GEAK backend_playbook]", "[CS silent-fallback-hunt]"], 0.5,
            pct_gpu=sum(it.get("pct_gpu_time") or 0.0 for it in mism), suffix="backend"))
    miss = [it for it in items if it.get("tuned_row") == "miss"]
    summ = audit.get("tuned_summary") or {}
    if miss or summ.get("misses"):
        conf = 0.5 if miss else 0.3
        out.append(_cand(
            "R2", "调优表", 1, "调优表未命中：热点 shape 走默认配置",
            {"kernels": [{k: it[k] for k in ("short_name", "tuned_row", "evidence", "pct_gpu_time")} for it in miss],
             "tuned_summary": summ},
            "estimate" if gain_of(miss) is not None else "unknown", gain_of(miss),
            "sum(tuned vs default gap x share); unknown without micro-benchmark",
            ["[GEAK backend_playbook]", "[CS multi-backend-tuning-campaign]"], conf,
            pct_gpu=sum(it.get("pct_gpu_time") or 0.0 for it in miss) or None, suffix="tuning"))
    return out


def r3_comm_overlap(s: Dict[str, Any], ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    ec = s.get("exposed_comm") or {}
    exp = ec.get("total_exposed_frac")
    ovl = ec.get("overlappable_compute_frac")
    if exp is None or exp <= TH_EXPOSED_COMM or not ovl:
        return []
    fj = ctx.get("fork_join_frac")
    gain = min(exp, ovl) - (float(fj) if fj else 0.0)
    pct = sum(r.get("pct_gpu_time") or 0.0 for r in (s.get("per_call") or {}).get("top_kernels", [])
              if r.get("cat") == "comm")
    return [_cand(
        "R3", "通信 overlap", 3, "通信没藏住：暴露的通信占比高，且同 step 内有可重叠的计算",
        {"exposed_comm_frac": ec.get("exposed_comm_frac"), "total_exposed_frac": exp,
         "raw_comm_frac": ec.get("raw_comm_frac"), "overlappable_compute_frac": ovl,
         "fork_join_frac": fj, "threshold": TH_EXPOSED_COMM,
         "caveat": "fork/join 代价必须在层内实测校准（trace 空档估计约高估 3 倍）；第二条 stream 会让生产者变慢 12–21%"},
        "estimate", gain, "min(exposed_comm, overlappable_compute) - fork_join (fork_join uncalibrated => not deducted)",
        ["[inferred]", "[myflow fork-join]", "[myflow cross-stream]"], 0.5, pct_gpu=pct or None)]


def r5_memory_bound(s: Dict[str, Any], ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    ks = [k for k in (s.get("roofline") or {}).get("kernels", [])
          if k.get("bound") == "memory" and k.get("ratio") is not None and k["ratio"] < TH_MEM_RATIO]
    if not ks:
        return []
    saved = ctx.get("saved_bytes_frac")
    share = sum(k.get("excl_step_frac") or 0.0 for k in ks)
    kind, gain, formula = "bound", share, "sum(exclusive time of these kernels) / step (upper bound: remove all their bytes)"
    if saved is not None:
        kind, gain, formula = "estimate", share * float(saved), "saved_bytes_frac x share"
    return [_cand(
        "R5", "融合相邻算子 / 换排布", 2, "已贴近带宽 roofline，只能少搬字节",
        {"kernels": [{k2: k[k2] for k2 in ("short_name", "ratio", "pct_gpu_time", "excl_step_frac")} for k in ks],
         "threshold_ratio": TH_MEM_RATIO},
        kind, gain, formula, ["[GEAK roofline]"], 0.4,
        pct_gpu=sum(k.get("pct_gpu_time") or 0.0 for k in ks))]


def r6_kernel(s: Dict[str, Any], ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for k in (s.get("roofline") or {}).get("kernels", []):
        if k.get("ratio") is None or k["ratio"] <= TH_KERNEL_RATIO or (k.get("pct_gpu_time") or 0.0) < TH_KERNEL_PCT:
            continue
        out.append(_cand(
            "R6", "kernel 子任务（递归）", 6, "kernel 写得不好：离 roofline 远且占比高",
            {"kernel": k["short_name"], "name": k["name"], "ratio": k["ratio"], "attainable": k["attainable"],
             "bound": k["bound"], "pct_gpu_time": k["pct_gpu_time"],
             "thresholds": {"ratio": TH_KERNEL_RATIO, "pct_gpu_time": TH_KERNEL_PCT}},
            "estimate", k.get("expected_e2e_gain"), "pct x (1 - 1/attainable), attainable = max(1, ratio x eff)",
            ["[GEAK Amdahl]", "[inferred]"], 0.5, pct_gpu=k.get("pct_gpu_time"), suffix=k["short_name"]))
    return out


def _knee(points: List[Dict[str, Any]]) -> Optional[float]:
    pts = sorted((p for p in points if p.get("throughput") is not None), key=lambda p: p["concurrency"])
    for a, b in zip(pts, pts[1:]):
        if a["throughput"] > 0 and b["throughput"] / a["throughput"] - 1.0 < TH_KNEE_GAIN:
            return float(a["concurrency"])
    return None


def r7_serving(s: Dict[str, Any], ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    sw = ctx.get("serving_sweep")
    if not sw:
        return []
    pts = sw.get("points") or []
    max_c = max((p.get("concurrency") or 0 for p in pts), default=0)
    knee = sw.get("knee_concurrency", _knee(pts))
    early = bool(knee is not None and max_c and knee <= TH_KNEE_FRAC * max_c)
    jit = [p["ttft_ms_p99"] / p["ttft_ms_p50"] for p in pts
           if p.get("ttft_ms_p50") and p.get("ttft_ms_p99") is not None]
    jitter = max(jit) if jit else None
    if not early and not (jitter is not None and jitter > TH_TTFT_JITTER):
        return []
    gap = sw.get("pareto_gap")
    return [_cand(
        "R7", "调度配置", 0, "调度问题：并发拐点早或 TTFT 抖动",
        {"knee_concurrency": knee, "max_concurrency": max_c, "early_knee": early, "ttft_p99_over_p50": jitter,
         "thresholds": {"knee_frac": TH_KNEE_FRAC, "ttft_jitter": TH_TTFT_JITTER}},
        "estimate" if gap is not None else "unknown", gap, "Pareto gap of the serving sweep",
        ["[CS serving-benchmark-sweep]", "[inferred]"], 0.4)]


# ---- batch 2 (disabled by default)


def r4_skew(s: Dict[str, Any], ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    rs = s.get("rank_skew") or {}
    sk = rs.get("skew_frac")
    if rs.get("status") != "ok" or sk is None or sk <= TH_SKEW:
        return []
    n = max(2, len(s.get("ranks") or []))
    return [_cand(
        "R4", "并行布局 / EP 负载均衡", 0, "负载不均：rank 到达集合通信的时间差大",
        {"skew_frac": sk, "last_rank_hist": rs.get("last_rank_hist"), "clock_evidence": rs.get("clock_evidence"),
         "payload_check": "需人工确认与 payload 大小不成比例"},
        "estimate", sk * (1.0 - 1.0 / n), "slowest rank - mean rank (approx skew x (1-1/n))", ["[inferred]"], 0.3)]


def r8_quant(s: Dict[str, Any], ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not ctx.get("precision_headroom"):
        return []
    ks = [k for k in (s.get("roofline") or {}).get("kernels", []) if k.get("bound") == "compute"]
    if not ks:
        return []
    ratio = float(ctx.get("peak_ratio", 2.0))
    share = sum(k.get("excl_step_frac") or 0.0 for k in ks)
    gain = share * (1.0 - 1.0 / ratio) - float(ctx.get("quant_overhead_frac", 0.0))
    return [_cand("R8", "量化（FP8 / MXFP4）", 5, "compute-bound 且精度有余量：换低精度算力",
                  {"kernels": [k["short_name"] for k in ks], "peak_ratio": ratio},
                  "estimate", gain, "share x (1 - 1/peak_ratio) - quant overhead", ["[inferred]"], 0.3,
                  pct_gpu=sum(k.get("pct_gpu_time") or 0.0 for k in ks))]


def r9_spec_decode(s: Dict[str, Any], ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    sd = ctx.get("spec_decode") or {}
    if not sd.get("enabled") or (sd.get("tpot_gain") or 0.0) > 0:
        return []
    g = sd.get("fixed_overhead_frac")
    return [_cand("R9", "投机解码开销", 2, "draft 循环固定开销大：开了投机解码但 TPOT 没降",
                  {"spec_decode": sd}, "estimate" if g is not None else "unknown", g,
                  "fixed per-iteration overhead / TPOT", ["[CS speculative-draft-loop-overhead]"], 0.4)]


def r10_task_parallel(s: Dict[str, Any], ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    br = (s.get("serial_chain") or {}).get("independent_branches") or []
    if not br:
        return []
    g = sum(b.get("short_branch_frac") or 0.0 for b in br) - float(ctx.get("cu_contention_frac", 0.0))
    return [_cand("R10", "任务并行 / 多 stream", 4, "同一 stream 上已证实独立的分支串行执行",
                  {"branches": br[:5]}, "estimate", g, "short branch time - CU contention", ["[inferred]"], 0.3)]


RULES: List[Dict[str, Any]] = [
    {"id": "R1", "batch": 1, "fn": r1_launch_bound},
    {"id": "R2", "batch": 1, "fn": r2_backend},
    {"id": "R3", "batch": 1, "fn": r3_comm_overlap},
    {"id": "R4", "batch": 2, "fn": r4_skew},
    {"id": "R5", "batch": 1, "fn": r5_memory_bound},
    {"id": "R6", "batch": 1, "fn": r6_kernel},
    {"id": "R7", "batch": 1, "fn": r7_serving},
    {"id": "R8", "batch": 2, "fn": r8_quant},
    {"id": "R9", "batch": 2, "fn": r9_spec_decode},
    {"id": "R10", "batch": 2, "fn": r10_task_parallel},
]


def finalize(c: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Fill cost, score and the resolvability flag."""
    noise = float(ctx.get("noise_floor") or 0.0)
    cost = TIER_COST[c["tier"]]
    g = c["ceiling"]["gain"]
    c["cost"] = cost
    c["score"] = 0.0 if g is None else round(g * c["confidence"] / cost, 8)
    c["unresolvable"] = bool(g is not None and g < 2.0 * noise)
    c["noise_floor"] = noise
    return c


def evaluate(signals: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Run enabled rules; batch-2 rules need ctx['enable_batch2'] (or ctx['rules'] listing them)."""
    c = dict(DEFAULT_CTX)
    c.update(ctx or {})
    only = set(c.get("rules") or [])
    out: List[Dict[str, Any]] = []
    for rule in RULES:
        if only:
            if rule["id"] not in only:
                continue
        elif rule["batch"] == 2 and not c.get("enable_batch2"):
            continue
        fn: Callable[[Dict[str, Any], Dict[str, Any]], List[Dict[str, Any]]] = rule["fn"]
        for cand in fn(signals, c):
            cand["batch"] = rule["batch"]
            out.append(finalize(cand, c))
    return out
