"""``doom revive``: restart a task's orchestrator in a fresh non-interactive agent session (spec §8.3).

Checked every 5 minutes. A task is revived only when it is not done or stopped, no question to the user
is pending, no ``doom run`` is open, and it has been idle for ≥60 minutes. At most 6 revives per 24 h;
after 2 consecutive revives without progress the watcher stops and tells the user. The new session gets
a handoff (claude-skills ``handoff`` structure) generated from the event log.

State: ``$DRDOOM_HOME/revive/<task>.json``. Process launching goes through an injectable ``runner``.
"""
from __future__ import annotations

import os
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional

from drdoom import util
from drdoom.ledger import config

DAY = 86400.0
DEFAULTS = {"interval_min": 5.0, "idle_min": 60.0, "max_per_day": 6, "max_no_progress": 2, "run_grace_s": 300}
PROGRESS_KINDS = ("try", "verify", "gate", "freeze", "ms.plan", "ms.prep", "ms.review", "ms.close", "ms.push",
                  "ms.drop", "lane.new", "profile", "analyze", "triage", "learn", "report", "decide", "overlay.apply")

Runner = Callable[[List[str], str, str], Dict[str, Any]]


def _cfg(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = dict(DEFAULTS)
    if cfg is None:
        try:
            cfg = config.load().get("revive", {}) or {}
        except Exception:
            cfg = {}
    base.update({k: v for k, v in cfg.items() if k in DEFAULTS})
    return base


# ---------------------------------------------------------------- the decision (pure)
def decide(st: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Pure decision for one check.

    ``st``: {state, stopped, pending (list|bool), open_run (str|bool), idle_min, revives_24h, no_progress}.
    Returns {action: revive|skip|stop, reason, notify}. ``stop`` ends the watcher for this task.
    """
    c = dict(DEFAULTS)
    c.update({k: v for k, v in (cfg or {}).items() if k in DEFAULTS})
    if st.get("state") == "done":
        return {"action": "stop", "reason": "任务已完成", "notify": False}
    if st.get("stopped"):
        return {"action": "stop", "reason": "用户已要求停止（doom steer --stop）", "notify": False}
    if st.get("pending"):
        p = st["pending"]
        what = ""
        if isinstance(p, list) and p and isinstance(p[0], dict):
            what = p[0].get("gate") or p[0].get("text", "")[:40]
        return {"action": "skip", "reason": "在等用户回答%s" % ("【%s】" % what if what else ""), "notify": False}
    if st.get("open_run"):
        return {"action": "skip", "reason": "doom run %s 还在跑" % (st["open_run"] if isinstance(st["open_run"], str) else ""),
                "notify": False}
    if st.get("agent_pid"):
        return {"action": "skip", "reason": "上次续跑的 agent（pid %s）还在运行，不再启动第二个" % st["agent_pid"], "notify": False}
    idle = float(st.get("idle_min") or 0.0)
    if idle < float(c["idle_min"]):
        return {"action": "skip", "reason": "最后活动在 %.0f 分钟前（< %.0f）" % (idle, float(c["idle_min"])), "notify": False}
    if int(st.get("no_progress") or 0) >= int(c["max_no_progress"]):
        return {"action": "stop", "reason": "连续 %d 次续跑都没有进展，停止续跑" % int(st["no_progress"]), "notify": True}
    if int(st.get("revives_24h") or 0) >= int(c["max_per_day"]):
        return {"action": "skip", "reason": "24 小时内已续跑 %d 次（上限）" % int(st["revives_24h"]), "notify": False}
    return {"action": "revive", "reason": "空闲 %.0f 分钟，任务未完成、没有待答问题、没有运行中的 doom run" % idle,
            "notify": False}


def no_progress_streak(revives: List[Dict[str, Any]], progress_seq: int) -> int:
    """Number of trailing revives after which no progress event was recorded."""
    marks = [int(r.get("progress_seq") or 0) for r in revives] + [int(progress_seq or 0)]
    n = 0
    for i in range(len(revives) - 1, -1, -1):
        if marks[i + 1] > marks[i]:
            break
        n += 1
    return n


# ---------------------------------------------------------------- state from a task
def _proc_start(pid: int) -> Optional[str]:
    """Start time of a live, non-zombie process (distinguishes a reused pid)."""
    try:
        with open("/proc/%d/stat" % pid) as f:
            fields = f.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return None if fields[0] in ("Z", "X") else fields[19]


def pid_running(pid: int, start: Optional[str] = None) -> bool:
    now = _proc_start(pid)
    return now is not None and (start is None or now == start)


def _open_run(events: List[Dict[str, Any]], now: float, grace: float, default_timeout: float,
              runs_dir: Optional[str] = None) -> Optional[str]:
    """An open ``doom run`` that is not yet lost (age <= timeout + grace).

    Runs are open when ``runs/<id>/cmd.txt`` exists without ``meta.json`` (runner contract), or when a
    ``run.start`` event has no matching ``run`` event."""
    if runs_dir and os.path.isdir(runs_dir):
        for rid in sorted(os.listdir(runs_dir)):
            cmd = os.path.join(runs_dir, rid, "cmd.txt")
            if os.path.isfile(cmd) and not os.path.exists(os.path.join(runs_dir, rid, "meta.json")):
                owner = util.read_text(os.path.join(runs_dir, rid, "owner.pid")).strip()
                if owner.isdigit():  # the doom process that owns the run decides, however long it takes
                    if pid_running(int(owner)):
                        return rid
                    continue
                if now - os.path.getmtime(cmd) <= default_timeout + grace:
                    return rid
    ended = {(e.get("data") or {}).get("run_id") for e in events if e.get("kind") == "run"}
    for e in reversed(events):
        if e.get("kind") == "run.start":
            d = e.get("data") or {}
            if d.get("run_id") in ended:
                continue
            limit = float(d.get("timeout_s") or default_timeout) + grace
            if now - float(e.get("ts") or 0) <= limit:
                return str(d.get("run_id") or "?")
    return None


def task_state(task, rec: Optional[Dict[str, Any]] = None, now: Optional[float] = None,
               cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from drdoom.ship import View

    c = _cfg(cfg)
    now = time.time() if now is None else now
    rec = rec or {}
    events = task.events.read()
    v = View(events, task.cfg, task.id)
    last = max([float(e.get("ts") or 0) for e in events] + [float(r.get("ts") or 0) for r in rec.get("revives", [])] + [0.0])
    progress_seq = max([int(e.get("seq") or 0) for e in events if e.get("kind") in PROGRESS_KINDS] + [0])
    revives = rec.get("revives", [])
    prev = revives[-1] if revives else {}
    return {
        "agent_pid": prev.get("pid") if prev.get("pid_start") and pid_running(int(prev["pid"]), prev["pid_start"]) else None,
        "state": v.state,
        "stopped": task.stopped(),
        "pending": v.pending_gates(),
        "open_run": _open_run(events, now, float(c["run_grace_s"]), float(task.get("budget.timeout_s", 1800) or 1800),
                              task.path("runs")),
        "idle_min": (now - last) / 60.0 if last else 1e9,
        "revives_24h": sum(1 for r in revives if now - float(r.get("ts") or 0) < DAY),
        "no_progress": no_progress_streak(revives, progress_seq),
        "progress_seq": progress_seq,
    }


# ---------------------------------------------------------------- handoff / command
def handoff(task) -> str:
    """Chinese handoff for a fresh session (claude-skills ``handoff``: goal/status, environment,
    measurements, ruled out, open gates, next steps, key files, suggested skills)."""
    from drdoom.ship import View, fmt_noise, fmt_ratio

    v = View(task.events.read(), task.cfg, task.id)
    cfg = task.cfg
    L: List[str] = ["# 交接：任务 %s" % task.id, ""]
    L += ["## 目标与现状", "",
          "- 目标：%s" % (cfg.get("goal") or cfg.get("title") or "（未写）"),
          "- 类型 / 层级：%s / %s，指标 %s（%s），目标比值 %s" % (cfg.get("kind"), cfg["metric"].get("level"), cfg["metric"].get("name"),
                                                    cfg["metric"].get("direction"), cfg["metric"].get("target")),
          "- 当前状态：`%s`%s" % (v.state, "（已停止）" if task.stopped() else "")]
    for m in v.ms_list():
        meas = v.ms_measured(m["n"], "inc")
        L.append("- M%d %s：%s%s" % (m["n"], m.get("title", ""), m["status"],
                                     "，增量 %s（%s）" % (fmt_ratio(meas["r"]), meas.get("verdict")) if meas["r"] is not None else ""))
    L += ["", "## 环境（下一个 agent 猜不到的）", "",
          "- DRDOOM_HOME=%s；任务目录 %s" % (config.home(), task.dir),
          "- 仓库：" + "；".join("%s=%s（%s）" % (r["name"], r["path"], r["role"]) for r in cfg.get("repos", [])),
          "- GPU：%s 张，环境变量 %s；共享机器，必须通过 `doom run` / 租约使用" % (cfg["gpu"].get("count"), cfg["gpu"].get("env"))]
    if cfg.get("env"):
        L.append("- 任务环境变量：" + ", ".join("%s=%s" % kv for kv in sorted(cfg["env"].items())))
    L += ["", "## 测量", ""]
    fr = v.freeze
    if fr:
        L.append("- 冻结基线（freeze #%s）：噪声底 %s；bench 命令见 task.json `commands.bench`" % (fr.get("_seq"), fmt_noise(fr.get("noise_floor"))))
    cv = v.latest_cum()
    if cv:
        L.append("- 最新累计验收 %s：%s（%s）" % (cv.get("verify_id"), fmt_ratio(cv.get("r")), cv.get("verdict")))
    if not fr and not cv:
        L.append("- 还没有冻结基线")
    L += ["", "## 已排除（死路）", ""]
    L += ["- %s" % d.get("text", "") for d in v.deadends()[-10:]] or ["- （无）"]
    L += ["", "## 待处理的 gate / 问题", ""]
    pend = v.pending_gates()
    L += ["- #%s【%s】%s" % (b.get("_seq"), b.get("gate") or "—", b.get("text", "")) for b in pend] or ["- （无）"]
    unacked = [s for s in v.steers if not any(n.get("ack") == s.get("_seq") for n in v.notes)]
    L += ["- 未确认的 steer #%s：%s" % (s.get("_seq"), s.get("text", "")) for s in unacked[-5:]]
    L += ["", "## 下一步", "",
          "1. 运行 `doom status %s --json`，先处理输出末尾的“doom 提醒”。" % task.id,
          "2. 检查运行中的作业（`ps -ef`、`doom lease status`）和各 worktree 的 `git status`，再决定续做还是重做。",
          "3. 按 drdoom-orchestrator skill 的流程从状态 `%s` 继续；需要用户决定时 `doom brief --ask` 后结束本次运行。" % v.state]
    try:
        nxt = task.allowed_next()
    except Exception:
        nxt = []
    if nxt:
        L.append("4. 状态机允许的下一步：%s" % ", ".join(nxt))
    notes = sorted((os.path.join("notes", f) for f in os.listdir(task.path("notes"))), key=lambda p: -os.path.getmtime(task.path(p)))[:5] \
        if os.path.isdir(task.path("notes")) else []
    L += ["", "## 关键文件", "", "- %s" % task.task_json, "- %s" % task.path("events.jsonl"), "- %s" % task.path("STATUS.md")]
    L += ["- %s" % task.path(p) for p in notes]
    L += ["", "## 建议的 skill", "", "- drdoom-orchestrator（编排）；实现交给 drdoom-lane，验收交给 drdoom-measure，复核交给 drdoom-review。", ""]
    return "\n".join(L)


handoff_text = handoff  # `doom status --handoff`


PROMPT = ("你是 drdoom 任务 {task} 的编排者，现在接手继续（上一个会话停了：{reason}）。"
          "任务没有完成，也没有在等用户回答。使用 skill drdoom-orchestrator。"
          "你在非交互模式下运行，没有人看着：进展用 `doom brief` 汇报；需要用户决定时 `doom brief --ask` 记录后结束；"
          "不要直接 git push（doom 负责推送）。回复和文档用中文。\n\n{handoff}")


def build_command(runtime: str, prompt: str, cfg: Optional[Dict[str, Any]] = None) -> List[str]:
    """['claude', '-p', prompt, ...] or ['copilot', '-p', prompt, '--allow-all-tools'] (flags from config)."""
    from drdoom.cockpit import runtime as rt

    return rt.revive_command(runtime, prompt, cfg)


# ---------------------------------------------------------------- persistence
def state_dir() -> str:
    d = os.path.join(config.home(), "revive")
    os.makedirs(d, exist_ok=True)
    return d


def _rec_path(task_id: str) -> str:
    return os.path.join(state_dir(), "%s.json" % task_id)


def load_rec(task_id: str) -> Dict[str, Any]:
    rec = util.read_json(_rec_path(task_id), {}) or {}
    rec.setdefault("task", task_id)
    rec.setdefault("enabled", False)
    rec.setdefault("revives", [])
    rec.setdefault("checks", [])
    return rec


def save_rec(rec: Dict[str, Any]) -> None:
    rec["checks"] = rec.get("checks", [])[-50:]
    util.write_json(_rec_path(rec["task"]), rec)


def _tid(task: Any, home: Optional[str]):
    """Accept a task id or a Task object -> (id, tasks home)."""
    if hasattr(task, "id") and hasattr(task, "dir"):
        return task.id, home or os.path.dirname(task.dir)
    return str(task), home


def start(task_id: Any, runtime: str = "auto", home: Optional[str] = None) -> Dict[str, Any]:
    from drdoom.cockpit import runtime as rt
    from drdoom.ledger.core import Task

    task_id, home = _tid(task_id, home)
    Task(task_id, home=home)  # must exist
    rec = load_rec(task_id)
    rec.update(enabled=True, runtime=rt.resolve(runtime, config.load()), started_at=util.now_iso(), halted=None)
    save_rec(rec)
    return rec


def stop(task_id: Any, why: str = "user") -> Dict[str, Any]:
    task_id, _ = _tid(task_id, None)
    rec = load_rec(task_id)
    rec.update(enabled=False, stopped_at=util.now_iso(), stopped_why=why)
    save_rec(rec)
    return rec


def status(task_id: Any, home: Optional[str] = None, now: Optional[float] = None) -> Dict[str, Any]:
    from drdoom.ledger.core import DrDoomError, Task

    task_id, home = _tid(task_id, home)
    rec = load_rec(task_id)
    out = dict(rec)
    try:
        st = task_state(Task(task_id, home=home), rec, now)
        out["state"] = {k: v for k, v in st.items() if k != "pending"}
        out["pending"] = len(st["pending"])
        out["decision"] = decide(st, _cfg())
    except DrDoomError as e:
        out["error"] = str(e)
    return out


def default_runner(cmd: List[str], cwd: str, log_path: str) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log = open(log_path, "ab")
    p = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    return {"pid": p.pid, "pid_start": _proc_start(p.pid)}


def tick(task_id: str, now: Optional[float] = None, runner: Optional[Runner] = None,
         notifier: Optional[Callable[[str], Any]] = None, cfg: Optional[Dict[str, Any]] = None,
         home: Optional[str] = None) -> Dict[str, Any]:
    """One check of one task: decide, then launch / halt. Returns the decision (+ launch info)."""
    from drdoom.ledger.core import Task

    now = time.time() if now is None else now
    rec = load_rec(task_id)
    if not rec.get("enabled"):
        return {"action": "skip", "reason": "revive 未启用（doom revive start）", "notify": False}
    task = Task(task_id, home=home)
    c = _cfg(cfg)
    st = task_state(task, rec, now, c)
    d = decide(st, c)
    rec["checks"].append({"ts": now, "action": d["action"], "reason": d["reason"]})
    if d["action"] == "revive":
        prompt = PROMPT.format(task=task_id, reason=d["reason"], handoff=handoff(task))
        cmd = build_command(rec.get("runtime") or "claude", prompt)
        log = os.path.join(state_dir(), "%s.log" % task_id)
        res = (runner or default_runner)(cmd, task.dir, log)
        rec["revives"].append({"ts": now, "progress_seq": st["progress_seq"], "pid": (res or {}).get("pid"),
                               "pid_start": (res or {}).get("pid_start"),
                               "runtime": rec.get("runtime"), "argv0": cmd[0]})
        d = dict(d, cmd=cmd, launch=res)
    elif d["action"] == "stop":
        rec.update(enabled=False, halted=d["reason"], stopped_at=util.now_iso())
        if d.get("notify"):
            text = "doom revive 停止续跑任务 %s：%s。请人工查看（doom status %s）。" % (task_id, d["reason"], task_id)
            task.events.append("brief", {"text": text, "gate": None, "ask": False}, by="revive")
            try:
                (notifier or (lambda t: __import__("drdoom.cockpit.notify", fromlist=["send"]).send(t)))(text)
            except Exception:
                pass
    save_rec(rec)
    return d


def loop(task_ids: Optional[List[str]] = None, once: bool = False, sleep_fn: Callable[[float], None] = time.sleep,
         runner: Optional[Runner] = None, home: Optional[str] = None) -> List[Dict[str, Any]]:
    """Check enabled tasks every ``interval_min`` (default 5 min)."""
    c = _cfg()
    out = []
    while True:
        ids = task_ids or sorted(f[:-5] for f in os.listdir(state_dir()) if f.endswith(".json"))
        for tid in ids:
            if load_rec(tid).get("enabled"):
                try:
                    out.append(dict(tick(tid, runner=runner, home=home), task=tid))
                except Exception as e:  # one broken task must not kill the watcher
                    out.append({"task": tid, "action": "error", "reason": str(e)})
        if once:
            return out
        sleep_fn(float(c["interval_min"]) * 60)
