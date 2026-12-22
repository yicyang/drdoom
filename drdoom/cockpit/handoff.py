"""``doom status --handoff``: everything a fresh agent session needs to continue a task, from the ledger."""
from __future__ import annotations

import os
from typing import List

from drdoom.ledger import config


def _recent_notes(task) -> List[str]:
    d = task.path("notes")
    if not os.path.isdir(d):
        return []
    paths = [os.path.join(d, f) for f in os.listdir(d)]
    return sorted(paths, key=lambda p: -os.path.getmtime(p))[:5]


def handoff(task) -> str:
    from drdoom.ship import View, fmt_noise, fmt_ratio

    v = View(task.events.read(), task.cfg, task.id)
    cfg = task.cfg
    m = cfg["metric"]
    L: List[str] = ["# 交接：任务 %s" % task.id, "", "## 目标与现状", "",
                    "- 目标：%s" % (cfg.get("goal") or "（未写）"),
                    "- 类型 / 层级：%s / %s，指标 %s（%s），目标比值 %s" % (
                        cfg.get("kind"), m.get("level"), m.get("name"), m.get("direction"), m.get("target")),
                    "- 当前状态：`%s`%s" % (v.state, "（已停止）" if task.stopped() else "")]
    for ms in v.ms_list():
        r = v.ms_measured(ms["n"], "inc")
        L.append("- M%d %s：%s%s" % (ms["n"], ms.get("title", ""), ms["status"],
                                     "，增量 %s（%s）" % (fmt_ratio(r["r"]), r.get("verdict"))
                                     if r["r"] is not None else ""))
    L += ["", "## 环境", "",
          "- DRDOOM_HOME=%s；任务目录 %s" % (config.home(), task.dir),
          "- 仓库：" + "；".join("%s=%s（%s）" % (r["name"], r["path"], r["role"]) for r in cfg.get("repos", [])),
          "- GPU：%s 张；共享机器，必须通过 `doom run` / 租约使用" % cfg["gpu"].get("count")]
    if cfg.get("env"):
        L.append("- 任务环境变量：" + ", ".join("%s=%s" % kv for kv in sorted(cfg["env"].items())))
    L += ["", "## 测量", ""]
    fr, cv = v.freeze, v.latest_cum()
    if fr:
        L.append("- 冻结基线（freeze #%s）：噪声底 %s" % (fr.get("_seq"), fmt_noise(fr.get("noise_floor"))))
    if cv:
        L.append("- 最新累计验收 %s：%s（%s）" % (cv.get("verify_id"), fmt_ratio(cv.get("r")), cv.get("verdict")))
    if not fr and not cv:
        L.append("- 还没有冻结基线")
    L += ["", "## 已排除（死路）", ""]
    L += ["- %s" % d.get("text", "") for d in v.deadends()[-10:]] or ["- （无）"]
    L += ["", "## 待处理的 gate / 问题", ""]
    L += ["- #%s【%s】%s" % (b.get("_seq"), b.get("gate") or "—", b.get("text", ""))
          for b in v.pending_gates()] or ["- （无）"]
    acked = {n.get("ack") for n in v.notes}
    L += ["- 未确认的 steer #%s：%s" % (s.get("_seq"), s.get("text", ""))
          for s in v.steers if s.get("_seq") not in acked][-5:]
    L += ["", "## 下一步", "",
          "1. 使用 skill drdoom-orchestrator，运行 `doom next -t %s`，先处理输出末尾的“doom 提醒”。" % task.id,
          "2. 检查还在跑的作业（`doom lease status`）和各 worktree 的 `git status`，再决定续做还是重做。",
          "", "## 关键文件", ""]
    L += ["- %s" % p for p in [task.task_json, task.path("events.jsonl")] + _recent_notes(task)]
    return "\n".join(L) + "\n"
