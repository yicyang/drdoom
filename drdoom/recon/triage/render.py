"""Render triage.md (Chinese, for the decision maker at the plan gate)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from drdoom.recon.triage.rules import TIERS

_KIND = {"bound": "可证明上界", "estimate": "估计", "unknown": "未知"}


def _pct(x: Optional[float], nd: int = 1) -> str:
    return "n/a" if x is None else ("%." + str(nd) + "f%%") % (100.0 * x)


def _num(x: Any, nd: int = 2) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return ("%." + str(nd) + "f") % x
    return str(x)


def _esc(s: Any) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def _gain(c: Dict[str, Any]) -> str:
    g = c["ceiling"]["gain"]
    return "未知" if g is None else _pct(g)


def triage_md(signals: Dict[str, Any], candidates: List[Dict[str, Any]], ranking: Dict[str, Any],
              ctx: Optional[Dict[str, Any]] = None) -> str:
    ctx = ctx or {}
    by_id = {c["id"]: c for c in candidates}
    L: List[str] = ["# 分诊报告（triage）", ""]
    L.append("> 分诊结论只是先验：不剔除任何候选，最终以无 profiler 的实测为准。所有基于 trace 的时长都是“trace 估计”。")
    L.append("")

    # 瓶颈画像
    part = (signals.get("partition") or {}).get("frac") or {}
    idle = signals.get("idle") or {}
    df = signals.get("dispatch_floor") or {}
    ec = signals.get("exposed_comm") or {}
    rs = signals.get("rank_skew") or {}
    st = signals.get("step_us") or {}
    L += ["## 瓶颈画像", ""]
    L.append("- 阶段：`%s`，step 数 %s（%s），rank：%s；step 时长中位数 %s µs，p90 %s µs（trace 估计）。"
             % (signals.get("phase"), signals.get("n_steps"),
                "按 GPU 空档推断" if signals.get("step_inferred") else "按 marker 切分",
                signals.get("ranks"), _num(st.get("median"), 1), _num(st.get("p90"), 1)))
    L.append("- 时间分解（互斥分区，合计 100%%）：仅计算 %s，暴露的通信 %s，计算与通信重叠 %s，空闲 %s。"
             % (_pct(part.get("compute_only")), _pct(part.get("comm_exposed")),
                _pct(part.get("overlapped")), _pct(part.get("idle"))))
    L.append("- 空闲占比 idle_frac 中位数 %s（p90 %s）；dispatch floor：每 kernel %s µs（来源 %s），每 step %s 个 kernel，"
             "floor_frac %s（估计，不能与上面的分区叠加）。"
             % (_pct(idle.get("idle_frac")), _pct(idle.get("idle_frac_p90")), _num(df.get("floor_per_kernel_us")),
                df.get("source"), _num(df.get("n_kernels_per_step"), 0), _pct(df.get("floor_frac"))))
    exp = ec.get("exposed_comm_frac") or {}
    if exp:
        L.append("- 暴露的通信：" + "，".join("%s %s" % (k, _pct(v)) for k, v in exp.items())
                 + "；通信原始占比 %s。" % _pct(ec.get("total_raw_frac")))
    L.append("- rank skew：%s（时钟证据：%s）。" % (
        _pct(rs.get("skew_frac")) if rs.get("status") == "ok" else ("不适用" if rs.get("status") == "n/a" else "未知"),
        rs.get("clock_evidence")))
    top = ((signals.get("per_call") or {}).get("top_kernels") or [])[:8]
    if top:
        L += ["", "| # | kernel | 类别 | 后端 | 调用次数 | 总时间 ms | %GPU | exclusive ms | hidden ms |",
              "|---:|---|---|---|---:|---:|---:|---:|---:|"]
        for r in top:
            L.append("| %d | `%s` | %s | %s | %d | %s | %s | %s | %s |" % (
                r["rank"], _esc(r["short_name"]), r["classification"], r["backend_guess"], r["calls"],
                _num(r["total_ms"], 3), _num(r["pct_gpu_time"], 1), _num(r["exclusive_ms"], 3), _num(r["hidden_ms"], 3)))
    L.append("")

    # 两种排序
    L += ["## 两种排序", "", "### 按 %GPU 排序", "", "| 候选 | 类别 | %GPU | 上限 |", "|---|---|---:|---|"]
    for cid in ranking.get("by_pct_gpu", []):
        c = by_id[cid]
        L.append("| %s | %s | %s | %s（%s） |" % (cid, c["category"],
                                                  "n/a" if c.get("pct_gpu") is None else "%.1f%%" % c["pct_gpu"],
                                                  _gain(c), _KIND[c["ceiling"]["kind"]]))
    L += ["", "### 按预期收益排序", "", "| 候选 | 类别 | 上限 | 置信度 | score |", "|---|---|---|---:|---:|"]
    for cid in ranking.get("by_gain", []):
        c = by_id[cid]
        L.append("| %s | %s | %s（%s） | %.2f | %.5f |" % (cid, c["category"], _gain(c), _KIND[c["ceiling"]["kind"]],
                                                         c["confidence"], c["score"]))
    for d in ranking.get("disagreements", []):
        L.append("")
        L.append("两种排序不一致：按 %%GPU 第一是 %s，按收益第一是 %s。原因：%s" % (
            d["top_by_pct"], d["top_by_gain"], "；".join(d["why"])))
    L.append("")

    # 杠杆阶梯
    L += ["## 杠杆阶梯", "", "顺序：tier 升序、同 tier 按 score 降序；score ≥ 3 × 更低 tier 最高 score 的候选提到最前。", "",
          "| 顺序 | 候选 | tier | 推断 | 证据来源 | 成本 | score |", "|---:|---|---|---|---|---:|---:|"]
    promoted = set(ranking.get("promoted", []))
    for i, cid in enumerate(ranking.get("by_ladder", []), 1):
        c = by_id[cid]
        L.append("| %d | %s%s | %d %s | %s | %s | %s | %.5f |" % (
            i, cid, "（提前）" if cid in promoted else "", c["tier"], TIERS[c["tier"]], _esc(c["inference"]),
            " ".join(c["source"]), _num(c["cost"], 0), c["score"]))
    if not candidates:
        L.append("")
        L.append("没有规则被触发。")
    L.append("")

    # 上限
    gate = ranking.get("gate") or {}
    L += ["## 上限", ""]
    for c in candidates:
        L.append("- %s（%s）：%s，%s；公式：`%s`" % (c["id"], c["category"], _KIND[c["ceiling"]["kind"]], _gain(c),
                                                c["ceiling"]["formula"]))
    L.append("")
    L.append("不同候选的收益可能重叠，不能直接相加。可证明上界的并集：%s；含估计的并集：%s；目标：%s。"
             % (_pct(gate.get("bound_union")), _pct(gate.get("estimate_union")),
                _pct(gate.get("target_gain")) if gate.get("target_gain") is not None else "未设置"))
    if gate.get("hard_gate"):
        L.append("")
        L.append("**硬 gate：可证明上界的并集低于目标，需要人确认是否调整目标。**（%s）" % gate.get("reason"))
    elif gate.get("soft_warning"):
        L.append("")
        L.append("软警告：估计收益的合计低于目标，或没有可证明上界（%s）。" % gate.get("reason"))
    L.append("")

    # unresolvable
    L += ["## unresolvable 候选", ""]
    unres = [c for c in candidates if c.get("unresolvable")]
    if unres:
        for c in unres:
            L.append("- %s：上限 %s < 2 × 噪声底 %s。仍保留；先在更低层级筛选，或换更安静的测量条件（GEAK method-e2e-ab-harness）。"
                     % (c["id"], _gain(c), _pct(c.get("noise_floor"), 2)))
    else:
        L.append("无（噪声底 %s）。" % _pct(ctx.get("noise_floor"), 2) if ctx.get("noise_floor") is not None else "无。")
    L.append("")

    # limitations
    L += ["## limitations", ""]
    lims = signals.get("limitations") or []
    if lims:
        L += ["- " + _esc(x) for x in lims]
    else:
        L.append("无。")
    L.append("")
    return "\n".join(L)
