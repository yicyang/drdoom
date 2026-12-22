"""Guards (budgets, gates, steer acks) and evidence-based liveness (prompt v2 §8.3)."""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from drdoom import util
from drdoom.ledger.core import Refused

PROGRESS = ("try", "verify", "ms.plan", "ms.prep", "ms.close", "note", "freeze", "lane.new",
            "profile", "analyze", "triage", "learn", "report", "state")
# questions a delegation or a recommended default cannot answer
HUMAN_ONLY = ("rules", "revoke-remote")


def pending_gates(task) -> List[Dict[str, Any]]:
    evs = task.events.read()
    open_ = {}
    for e in evs:
        d = e.get("data", {})
        if e["kind"] == "brief" and d.get("ask"):
            open_[d.get("gate") or "q%d" % e["seq"]] = e
        elif e["kind"] == "decide":
            open_.pop(d.get("gate"), None)
            if d.get("gate") == "auto":
                open_.clear()
    return list(open_.values())


def decision(task, gate: str, since: int = -1) -> Optional[Dict[str, Any]]:
    """The user's latest answer to ``gate`` recorded after event ``since``."""
    return task.events.last("decide", pred=lambda e: e["data"].get("gate") == gate and e["seq"] > since)


def approved(task, gate: str, since: int = -1) -> bool:
    """An answer is not an approval: ``doom decide --reject`` records a no. Older answers have no field."""
    ev = decision(task, gate, since)
    return bool(ev and ev["data"].get("approved", True))


def rejected(task, gate: str, since: int = -1) -> bool:
    ev = decision(task, gate, since)
    return bool(ev and not ev["data"].get("approved", True))


def plan_rejected(task) -> bool:
    """The user said no to the current plan (a later plan starts afresh)."""
    pl = task.events.last("ms.plan")
    return bool(pl) and rejected(task, "plan", pl["seq"])


def ask_once(task, gate: str, text: str, **data: Any) -> None:
    """Ask the user unless the same question is already waiting."""
    if not any(g["data"].get("gate") == gate and g["data"].get("text") == text for g in pending_gates(task)):
        task.events.append("brief", dict(data, text=text, ask=True, gate=gate))


def delegation(task, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    now = now or time.time()
    ev = task.events.last("decide", pred=lambda e: e["data"].get("delegate_until"))
    if ev and ev["data"]["delegate_until"] > now:
        return ev["data"]
    return None


def unacked_steers(task) -> List[Dict[str, Any]]:
    evs = task.events.read()
    acked = set()
    for e in evs:
        if e["kind"] == "note" and e["data"].get("ack"):
            acked.add(int(e["data"]["ack"]))
    return [e for e in evs if e["kind"] == "steer" and e["seq"] not in acked]


def budget(task, lane: Optional[str] = None) -> Dict[str, Any]:
    b = task.cfg["budget"]
    evs = task.events.read()
    tries = [e for e in evs if e["kind"] == "try" and (lane is None or e.get("lane") == lane)]
    t0 = evs[0]["ts"] if evs else time.time()
    hours = (time.time() - t0) / 3600.0
    streak = 0
    for e in reversed(tries):
        if e["data"].get("status") == "ok":
            break
        streak += 1
    no_imp = 0
    best = None
    for e in tries:
        r = e["data"].get("self_r")
        if r is not None and (best is None or r > best * (1 + task.cfg["metric"]["min_improve"])):
            best = r
            no_imp = 0
        else:
            no_imp += 1
    exceeded = []
    if len([e for e in evs if e["kind"] == "try"]) >= b["max_attempts"]:
        exceeded.append("max_attempts")
    if hours >= b["max_hours"]:
        exceeded.append("max_hours")
    if lane and streak >= b["max_fail_streak"]:
        exceeded.append("max_fail_streak")
    if lane and no_imp >= b["max_no_improve"]:
        exceeded.append("max_no_improve")
    return {"attempts": len(tries), "hours": round(hours, 2), "fail_streak": streak,
            "no_improve": no_imp, "exceeded": exceeded}


def _latest_mtime(paths: List[str], limit: int = 5000) -> float:
    best = 0.0
    n = 0
    for root in paths:
        if not os.path.isdir(root):
            continue
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in (".git", "__pycache__", "node_modules")]
            for fn in fns:
                n += 1
                if n > limit:
                    return best
                try:
                    best = max(best, os.path.getmtime(os.path.join(dp, fn)))
                except OSError:
                    pass
    return best


def liveness(task, now: Optional[float] = None) -> Dict[str, Any]:
    now = now or time.time()
    b = task.cfg["budget"]
    evs = task.events.read()
    if not evs:
        return {"status": "ok"}
    hb = b["heartbeat_min"] * 60
    last = evs[-1]
    idle = now - last["ts"]
    runs_open = _open_runs(task, now)
    if runs_open:
        lost = [r for r in runs_open if r["lost"]]
        if lost:
            return {"status": "run_lost", "runs": lost}
        return {"status": "ok", "running": runs_open}
    if task.state() == "done" or task.stopped():
        return {"status": "ok", "final": True}
    if pending_gates(task) and idle > hb:
        return {"status": "await_user", "idle_min": round(idle / 60, 1)}
    progress = [e for e in evs if e["kind"] in PROGRESS]
    last_prog = progress[-1]["ts"] if progress else evs[0]["ts"]
    briefs = [e for e in evs if e["kind"] == "brief"]
    last_brief = briefs[-1]["ts"] if briefs else evs[0]["ts"]
    if idle > hb:
        mt = _latest_mtime([task.path("wt"), task.path("notes")])
        if mt > last["ts"]:
            return {"status": "no_record", "idle_min": round(idle / 60, 1)}
        sev = "crit" if idle > 3 * hb else "warn"
        return {"status": "stale", "severity": sev, "idle_min": round(idle / 60, 1)}
    if now - last_prog > b["spin_min"] * 60:
        mt = _latest_mtime([task.path("wt")])
        if mt < last_prog:
            return {"status": "spin", "since_progress_min": round((now - last_prog) / 60, 1)}
    if last_prog > last_brief and now - last_brief > b["report_min"] * 60:
        return {"status": "no_report", "since_report_min": round((now - last_brief) / 60, 1)}
    return {"status": "ok"}


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def _open_runs(task, now: float) -> List[Dict[str, Any]]:
    """Runs with a command but no recorded end. A run whose doom process is gone (or, for runs
    without an owner record, one far past its timeout) can never end: it is reported as lost once,
    closed with a meta.json and a ``run.lost`` event, and not reported again."""
    out = []
    root = task.path("runs")
    if not os.path.isdir(root):
        return out
    timeout = task.cfg["budget"]["timeout_s"]
    for rid in sorted(os.listdir(root)):
        p = os.path.join(root, rid)
        if not os.path.exists(os.path.join(p, "cmd.txt")) or os.path.exists(os.path.join(p, "meta.json")):
            continue
        started = os.path.getmtime(os.path.join(p, "cmd.txt"))
        try:
            owner = int(util.read_text(os.path.join(p, "owner.pid")).strip() or "0")
        except (OSError, ValueError):
            owner = 0
        owner_gone = bool(owner) and not _pid_alive(owner)
        # a live owner may run longer than budget.timeout_s (doom run --timeout); only runs without an
        # owner record fall back to the age rule
        lost = owner_gone or (not owner and now - started > timeout + 300)
        r = {"run_id": rid, "age_s": round(now - started), "lost": lost}
        if lost:
            r["why"] = "owner_gone" if owner_gone else "past_timeout"
            util.write_json(os.path.join(p, "meta.json"), {"rc": None, "timed_out": False, "lost": r["why"],
                                                           "run_id": rid})
            task.events.append("run.lost", r)
        out.append(r)
    return out


def reminders(task) -> List[str]:
    out = []
    for g in pending_gates(task):
        out.append("待人回答的 gate [%s]：%s（用 doom decide --gate %s 记录答复）" % (
            g["data"].get("gate"), g["data"].get("text", "")[:80], g["data"].get("gate")))
    for s in unacked_steers(task):
        out.append("未确认的 steer #%d：%s（处理后 doom note --ack %d）" % (s["seq"], s["data"].get("text", "")[:80],
                                                                  s["seq"]))
    if task.stopped():
        out.append("任务已被 steer --stop 停止：不要开始新的尝试，整理并收尾")
    bud = budget(task)
    if bud["exceeded"]:
        out.append("预算已用尽：%s" % ", ".join(bud["exceeded"]))
    lv = liveness(task)
    if lv["status"] not in ("ok",):
        out.append("活性：%s %s" % (lv["status"], {k: v for k, v in lv.items() if k != "status"}))
    ok, problems = task.events.audit()
    if not ok:
        out.append("事件日志完整性问题：%s" % "; ".join(problems[:3]))
    return out


def require_can_try(task, lane: str) -> None:
    if task.stopped():
        raise Refused("task is stopped (steer --stop)")
    pg = [g for g in pending_gates(task) if g["data"].get("gate") in ("spec", "plan", "ceiling")]
    if pg and not delegation(task):
        raise Refused("unanswered gate(s): %s" % ", ".join(g["data"]["gate"] for g in pg))
    if rejected(task, "spec") or plan_rejected(task):
        raise Refused("the user rejected the %s; change it and ask again"
                      % ("plan (doom ms drop --why ...)" if plan_rejected(task) else "spec"))
    bud = budget(task, lane)
    if bud["exceeded"]:
        raise Refused("budget exhausted: %s" % ", ".join(bud["exceeded"]), detail=bud)
    un = unacked_steers(task)
    if un:
        raise Refused("unacknowledged steer message(s): %s" % ", ".join("#%d" % s["seq"] for s in un))
