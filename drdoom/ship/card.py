"""Milestone card = the commit/tag message of a milestone (prompt v2 §7)."""
from __future__ import annotations

from typing import Any, Dict, Optional

from drdoom import util


def _pct(r: Optional[float]) -> str:
    return util.fmt_pct(r) if r is not None else "n/a"


def render(task, *, n: int, title: str, what: str, why: str, plan: Dict[str, Any],
           prep: Optional[Dict[str, Any]], tests: str, diff_summary: str, next_step: str,
           chain: Dict[str, Any], verdict: str) -> str:
    lines = ["[M%d] %s" % (n, title), ""]
    lines += ["做了什么：%s" % what.strip(), "为什么：%s" % why.strip()]
    if plan.get("deviation"):
        lines.append("与计划的差异：偏离上次承诺（%s）" % plan.get("promised"))
    else:
        lines.append("与计划的差异：无")
    if diff_summary.strip():
        lines += ["", "改动摘要（伪代码，≤20 行）："]
        lines += ["  " + ln for ln in diff_summary.strip().splitlines()[:20]]
    lines.append("")
    if prep:
        inc = prep["inc"]
        lines.append("性能（官方，%s，%d 块，噪声 ±%.1f%%）：对上一里程碑 %s，判定 %s%s" % (
            task.cfg["metric"]["level"], inc.get("n_blocks", 0), (inc.get("noise") or 0) * 100,
            _pct(inc.get("r")), inc.get("verdict"), "，strong" if inc.get("strong") else ""))
        if prep.get("cum"):
            lines.append("累计（实测，对冻结基线）：%s" % _pct(prep["cum"].get("r")))
        lines.append("预测：%s" % ("%+.1f%%" % (plan["expect"] * 100) if plan.get("expect") is not None else "n/a"))
        gl = ", ".join("%s=%s" % (g["gate"], g["result"]) for g in prep.get("gates", []))
        lines.append("Gates：%s" % gl)
        reg = inc.get("regress_cases") or []
        if reg:
            lines.append("逐 case 回退：%s" % ", ".join("%s %s" % (c["key"], _pct(c["r"])) for c in reg))
    else:
        lines.append("性能：功能性里程碑（bootstrap，无性能要求）")
    lines.append("覆盖 / 测试：%s" % (tests.strip() or "见正确性命令"))
    lines.append("下一步：%s" % next_step)
    lines += ["", "DrDoom-Task: %s" % task.id, "DrDoom-Chain: %d:%s" % (chain["seq"], chain["hash"])]
    return "\n".join(lines) + "\n"
