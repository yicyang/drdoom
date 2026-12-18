"""Final report ``REPORT.md`` (spec §7): final numbers + audit, all milestones (with anchor level),
dead ends, decisions (incl. delegated / default), learn report index. ``brief`` (MVP-1) or ``full``.
"""
from __future__ import annotations

import glob
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from drdoom import util
from drdoom.ship import (
    View,
    as_ratio,
    fmt_noise,
    fmt_ratio,
    fmt_value,
    learn_round,
    md_table,
    svg,
    unit_of,
    verdict_text,
)
from drdoom.ship import view as make_view
from drdoom.ship.learn import deadend_table, milestone_table

AuditFn = Callable[[Any], Tuple[bool, List[str]]]


def _final_numbers(v: View) -> str:
    rows: List[List[Any]] = []
    target = as_ratio(((v.cfg or {}).get("metric") or {}).get("target"))
    cv = v.latest_cum()
    closed = [m for m in v.ms_list() if m["status"] == "closed"]
    last = closed[-1] if closed else None
    if cv:
        rows.append(["累计收益（直接实测，C 对 F）", "%s %s" % (fmt_ratio(cv.get("r")), verdict_text(cv.get("verdict"), bool(cv.get("strong")))),
                     fmt_noise(cv.get("noise")), "verify %s（#%s）" % (cv.get("verify_id"), cv.get("_seq"))])
    if last:
        mc = v.ms_measured(last["n"], "cum")
        if mc["r"] is not None and (not cv or mc.get("verify") is not cv):
            rows.append(["累计收益（M%d 关闭时）" % last["n"], "%s %s" % (fmt_ratio(mc["r"]), verdict_text(mc.get("verdict"))),
                         fmt_noise(mc.get("noise")) if mc.get("noise") is not None else "—", mc.get("source") or "ms.close"])
    r, used = v.chain_inc()
    if r is not None:
        rows.append(["累计收益（增量连乘推算，非直接实测）", fmt_ratio(r), "—", "×".join("M%d" % n for n in used)])
    if target:
        best = (cv or {}).get("r") if cv and cv.get("verdict") == "accepted" else None
        state = "—" if best is None else ("达到" if best >= target else "未达到")
        rows.append(["目标", fmt_ratio(target), "—", "直接实测：%s" % state if best is not None else "尚无累计验收"])
    if not rows:
        return "（还没有已关闭的里程碑或累计验收）"
    out = [md_table(["项目", "数值", "噪声", "出处"], rows)]
    if cv:
        units = (v.freeze or {}).get("units") or {}
        arms = list(cv.get("arms") or ["F", "C"])
        ref, cand = arms[0], arms[-1]
        keys = sorted({k for u in v.units_for(str(cv.get("verify_id"))) for k in (u.get("values") or {})})
        per = []
        for k in keys:
            a = v.arm_median(str(cv.get("verify_id")), ref, k)
            b = v.arm_median(str(cv.get("verify_id")), cand, k)
            pc = (cv.get("per_case") or {}).get(k)
            pr = as_ratio(pc) if pc is not None else None
            per.append([k, fmt_value(a, unit_of(k, units)), fmt_value(b, unit_of(k, units)),
                        fmt_ratio(pr) if pr is not None else "—",
                        "回退" if k in [(c.get("key") if isinstance(c, dict) else c) for c in (cv.get("regress_cases") or [])] else ""])
        if per:
            out.append("\n逐 case（累计验收的单元中位数，%s 臂 vs %s 臂）：\n" % (ref, cand))
            out.append(md_table(["case/指标", ref, cand, "比值（越大越好）", "备注"], per))
    return "\n".join(out)


def _audit(task, audit_fn: Optional[AuditFn]) -> Tuple[bool, List[str], str]:
    if audit_fn is not None:
        try:
            ok, problems = audit_fn(task)
            return bool(ok), list(problems), "doom audit"
        except Exception as e:  # an audit crash must be visible, not a pass
            return False, ["审计函数出错：%s" % e], "doom audit"
    ok, problems = task.events.audit()
    return ok, problems, "仅事件哈希链（未运行完整 doom audit）"


def _decisions(v: View) -> str:
    rows = []
    for d in v.decides:
        delegated = []
        if d.get("default"):
            delegated.append("按默认值代决")
        if d.get("delegate_until"):
            du = d.get("delegate_until")
            if isinstance(du, (int, float)):
                import datetime
                du = datetime.datetime.fromtimestamp(du).astimezone().isoformat(timespec="minutes")
            delegated.append("委托至 %s" % du)
        rows.append(["#%s" % d.get("_seq"), d.get("gate") or "—", d.get("text", ""), d.get("quote") or "—",
                     "；".join(delegated) or "用户决定", d.get("_by") or ""])
    if not rows:
        return "（没有决策记录）"
    return md_table(["事件", "gate", "决定", "用户原话", "方式", "记录者"], rows)


def _pending(v: View) -> str:
    p = v.pending_gates()
    if not p:
        return ""
    return "\n**待用户回答的问题**：\n\n" + "\n".join("- #%s【%s】%s" % (b.get("_seq"), b.get("gate") or "—", b.get("text", ""))
                                                for b in p)


def _learn_index(task, v: View) -> str:
    rows = []
    seen = set()
    for d in v.learns:
        k = learn_round(d)
        p = d.get("path") or "reports/LEARN-R%s.md" % k
        if os.path.basename(p) in seen:
            continue
        seen.add(os.path.basename(p))
        rows.append(["R%s" % k, "[%s](%s)" % (os.path.basename(p), os.path.relpath(task.path(p), task.path("reports"))),
                     d.get("_t") or ""])
    for p in sorted(glob.glob(task.path("reports", "LEARN-R*.md"))):
        if os.path.basename(p) not in seen:
            rows.append([os.path.basename(p)[6:-3], "[%s](%s)（未记录 learn 事件）" % (os.path.basename(p), os.path.basename(p)), ""])
    return md_table(["轮次", "报告", "时间"], rows) if rows else "（还没有学习报告）"


def _verify_details(v: View) -> str:
    rows = []
    for vid in v.verify_order:
        d = v.verifies[vid]
        us = v.units_for(vid)
        ok = sum(1 for u in us if u.get("status", "ok") == "ok")
        rows.append([vid, d.get("kind", "inc"), "/".join(d.get("arms") or []), verdict_text(d.get("verdict"), bool(d.get("strong"))),
                     fmt_ratio(as_ratio(d.get("r"))), fmt_noise(d.get("noise")), fmt_noise(d.get("thr")).replace("±", ""),
                     "%s/%s (k_min %s)" % (d.get("n_pos"), d.get("n_blocks"), d.get("k_min")),
                     "%s/%s" % (d.get("units_ok", ok), d.get("units_void", len(us) - ok)),
                     ", ".join((c.get("key", "?") if isinstance(c, dict) else str(c)) for c in (d.get("regress_cases") or [])) or "—"])
    if not rows:
        return "（没有验收记录）"
    return md_table(["verify", "类型", "臂", "判定", "r", "噪声", "阈值", "同向块", "单元 ok/void", "逐 case 回退"], rows)


def _gates(v: View) -> str:
    rows = [["#%s" % g.get("_seq"), g.get("gate"), g.get("result"), g.get("level") or "—", g.get("verify_id") or "—",
             str(g.get("detail") or "")[:120]] for g in v.gates]
    return md_table(["事件", "gate", "结果", "级别", "verify", "详情"], rows) if rows else "（没有 gate 记录）"


def _moves(v: View) -> str:
    rows = []
    for s in v.sets:
        if s.get("class") in ("contract", "goalpost"):
            rows.append(["#%s" % s.get("_seq"), "set（%s）" % s.get("class"), "%s: %s → %s" % (s.get("key"), s.get("old"), s.get("new")),
                         s.get("why") or "—"])
    for d in v.deviations:
        rows.append(["#%s" % d.get("_seq"), d.get("_kind"), d.get("what") or "", d.get("why") or "—"])
    return md_table(["事件", "类型", "内容", "理由"], rows) if rows else "（没有目标变动或偏离）"


def build(task, mode: str = "brief", audit_fn: Optional[AuditFn] = None, out_path: Optional[str] = None,
          record: bool = False, html: bool = True) -> Dict[str, Any]:
    """Write ``reports/REPORT.md`` (and .html). ``audit_fn(task) -> (ok, problems)`` is injected by the caller."""
    if mode not in ("brief", "full"):
        raise ValueError("mode must be brief|full")
    v = make_view(task)
    ok, problems, audit_src = _audit(task, audit_fn)
    title = "%s 最终报告" % (task.cfg.get("title") or task.id)
    m = task.cfg.get("metric", {})
    lines = ["# " + title, "",
             "> 任务 `%s` · 状态 `%s` · 层级 %s · 指标 %s（%s）· %s · 生成于 %s" % (
                 task.id, v.state, m.get("level"), m.get("name"), "越小越好" if m.get("direction") == "min" else "越大越好",
                 "完整版" if mode == "full" else "简版", util.now_iso()),
             "> 所有数字来自 `events.jsonl`；`try` 的自测数字不进报告，只用 `ms prep` 的官方验收。", ""]
    if task.cfg.get("goal"):
        lines += ["**目标**：%s" % task.cfg["goal"], ""]
    lines += ["## 1. 最终数字", "", _final_numbers(v), "",
              "## 2. 审计", "",
              "%s：%s（%s）" % ("✅ 通过" if ok else "❌ 未通过", "无问题" if not problems else "%d 个问题" % len(problems), audit_src)]
    lines += ["- " + p for p in problems[:50]]
    lines += ["", "## 3. 全部里程碑", "", milestone_table(v, None, float(task.get("verify.review_ratio", 2.0) or 2.0)), "",
              "锚定等级：`local` = 链头只写进本地提交 trailer；`external` = 已推送到远端或拿到外部回执。", "",
              "## 4. 死路", "", deadend_table(v), "",
              "## 5. 决策（含代决）", "", _decisions(v), _pending(v), "",
              "## 6. 学习报告索引", "", _learn_index(task, v), ""]
    if mode == "full":
        out_dir = os.path.dirname(out_path) if out_path else task.mkdir("reports")
        pts = [{"label": "F", "value": 1.0}]
        for ms in v.ms_list():
            mc = v.ms_measured(ms["n"], "cum")
            if ms["status"] == "closed" and mc["r"] is not None:
                nz = float(mc.get("noise") or 0)
                pts.append({"label": "M%d" % ms["n"], "value": mc["r"], "lo": mc["r"] * (1 - nz), "hi": mc["r"] * (1 + nz),
                            "verdict": mc.get("verdict") or "accepted"})
        charts = []
        if len(pts) > 1:
            p = os.path.join(out_dir, "REPORT-trajectory.svg")
            util.write_text(p, svg.trajectory(pts))
            charts.append("![性能轨迹](%s)" % os.path.basename(p))
        lines += ["## 7. 验收明细", "", _verify_details(v), "",
                  "## 8. gate 结果", "", _gates(v), "",
                  "## 9. 目标变动与偏离", "", _moves(v), "",
                  "## 10. 用户 steer", "",
                  "\n".join("- #%s %s%s" % (s.get("_seq"), s.get("text", ""), "（停止）" if s.get("stop") else "") for s in v.steers)
                  or "（没有 steer）", "",
                  "## 11. 图", "", "\n\n".join(charts) or "（没有可画的累计数据）", ""]
    md = "\n".join(lines)
    path = out_path or os.path.join(task.mkdir("reports"), "REPORT.md")
    util.write_text(path, md)
    html_path = None
    if html:
        from drdoom.ship import html as H

        html_path = H.render_file(path, title=title)
    if record:
        task.events.append("report", {"round": None, "path": os.path.relpath(path, task.dir), "mode": mode,
                                      "audit_ok": ok}, by="drdoom")
    return {"path": path, "html": html_path, "audit_ok": ok, "problems": problems, "mode": mode}


def write(task, done: bool = False, audit_fn: Optional[AuditFn] = None, mode: Optional[str] = None) -> str:
    """CLI entry (``doom report [--done]``): full report for ``--done``, brief otherwise; returns the path.
    The caller records the ``report`` event."""
    return build(task, mode=mode or ("full" if done else "brief"), audit_fn=audit_fn)["path"]
