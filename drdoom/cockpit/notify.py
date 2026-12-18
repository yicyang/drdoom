"""Notifications (``doom notify`` / ``doom watch``).

``send(text, cfg)`` posts to a webhook in one of the formats json / slack / feishu / wecom / ntfy.
Webhook URLs and signing secrets come only from the config (``$DRDOOM_HOME/config.json`` ``notify.*`` or
``DRDOOM_NOTIFY__URL``-style env overrides), never from command-line text. ``dry_run`` returns the payload
without any network access.

``alerts(events, now, budget)`` is a pure function computing guard-like liveness alerts from the event log
(stale / no_report / run_lost / await_user); ``watch`` dedupes and sends them.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional

from drdoom import util

FORMATS = ("json", "slack", "feishu", "wecom", "ntfy")
PROGRESS_KINDS = ("try", "unit", "verify", "gate", "freeze", "ms.plan", "ms.prep", "ms.close", "ms.push", "ms.drop",
                  "lane.new", "profile", "analyze", "triage", "learn", "report", "overlay.apply")
REPORTED_KINDS = ("brief", "learn", "report")
DEFAULT_BUDGET = {"heartbeat_min": 30, "report_min": 60, "spin_min": 120, "timeout_s": 1800}


def payload(text: str, fmt: str = "json", title: str = "DrDoom", secret: str = "",
            ts: Optional[int] = None) -> Dict[str, Any]:
    """Build {'body': <bytes-able obj or str>, 'headers': {...}} for a webhook format."""
    if fmt not in FORMATS:
        raise ValueError("notify.format must be one of %s" % (FORMATS,))
    full = "[%s] %s" % (title, text) if title else text
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if fmt == "json":
        body: Any = {"title": title, "text": text, "source": "drdoom", "ts": ts or int(time.time())}
    elif fmt == "slack":
        body = {"text": full}
    elif fmt == "feishu":
        body = {"msg_type": "text", "content": {"text": full}}
        if secret:
            t = int(ts or time.time())
            string_to_sign = "%d\n%s" % (t, secret)
            sign = base64.b64encode(hmac.new(string_to_sign.encode("utf-8"), b"", hashlib.sha256).digest()).decode()
            body.update({"timestamp": str(t), "sign": sign})
    elif fmt == "wecom":
        body = {"msgtype": "text", "text": {"content": full}}
    else:  # ntfy: plain text body, metadata in headers
        body = text
        headers = {"Content-Type": "text/plain; charset=utf-8", "Title": title if title.isascii() else "DrDoom", "Tags": "drdoom"}
    return {"format": fmt, "body": body, "headers": headers}


def send(text: str, cfg: Optional[Dict[str, Any]] = None, title: str = "DrDoom", dry_run: Optional[bool] = None,
         timeout: float = 10.0) -> Dict[str, Any]:
    """Send ``text``. ``cfg`` is the ``notify`` section ({url, format, dry_run, secret, token}).

    Returns {ok, dry_run, format, payload, status, receipt}. ``receipt`` (response body) is what an
    ``external`` anchor can cite.
    """
    if cfg is None:
        from drdoom.ledger import config

        cfg = config.load().get("notify", {})
    fmt = cfg.get("format") or "json"
    dry = bool(cfg.get("dry_run")) if dry_run is None else dry_run
    p = payload(text, fmt, title, secret=str(cfg.get("secret") or ""))
    out: Dict[str, Any] = {"ok": True, "dry_run": dry, "format": fmt, "payload": p, "status": None, "receipt": None}
    url = cfg.get("url") or ""
    if dry:
        return out
    if not url:
        out.update(ok=False, error="notify.url 未配置（doom config notify.url=…）")
        return out
    import urllib.request

    data = p["body"] if isinstance(p["body"], str) else json.dumps(p["body"], ensure_ascii=False)
    headers = dict(p["headers"])
    if cfg.get("token"):
        headers["Authorization"] = "Bearer %s" % cfg["token"]
    req = urllib.request.Request(url, data=data.encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out["status"] = resp.status
            out["receipt"] = resp.read(4096).decode("utf-8", "replace")
            out["ok"] = 200 <= resp.status < 300
    except Exception as e:  # network errors are reported, never raised into the agent loop
        out.update(ok=False, error=str(e))
    return out


# ---------------------------------------------------------------- alerts
def _ts(e: Dict[str, Any]) -> float:
    return float(e.get("ts") or 0.0)


def alerts(events: List[Dict[str, Any]], now: Optional[float] = None, budget: Optional[Dict[str, Any]] = None,
           file_mtime: Optional[float] = None) -> List[Dict[str, Any]]:
    """Liveness alerts from an event list. ``file_mtime``: newest worktree/notes change (optional).

    kinds: await_user, stale (warn at 1× heartbeat, severe at 3×), no_report, run_lost.
    """
    now = time.time() if now is None else now
    b = dict(DEFAULT_BUDGET, **(budget or {}))
    hb = float(b["heartbeat_min"]) * 60
    out: List[Dict[str, Any]] = []
    evs = [e for e in events if e.get("kind") != "_malformed"]
    if not evs:
        return out
    state = next((e["data"].get("to") for e in reversed(evs) if e.get("kind") == "state"), "spec")
    stopped = next((e.get("kind") == "steer" for e in reversed(evs)
                    if e.get("kind") == "resume" or (e.get("kind") == "steer" and e["data"].get("stop"))), False)
    if state == "done" or stopped:
        return out
    last = _ts(evs[-1])
    # pending gates: brief --ask without a later decide for the same gate
    pending = []
    for i, e in enumerate(evs):
        if e.get("kind") == "brief" and e["data"].get("ask"):
            g = e["data"].get("gate")
            if not any(x.get("kind") == "decide" and x["data"].get("gate") in (g, "auto") for x in evs[i + 1:]):
                pending.append(e)
    if pending:
        age = now - _ts(pending[-1])
        if now - last > hb:
            out.append({"kind": "await_user", "severity": "warn", "seq": pending[-1].get("seq"),
                        "msg": "等用户回答【%s】已 %.0f 分钟：%s" % (pending[-1]["data"].get("gate") or "—", age / 60,
                                                         pending[-1]["data"].get("text", "")[:80])})
    else:
        idle = now - max(last, file_mtime or 0)
        if file_mtime and file_mtime > last and now - last > hb:
            out.append({"kind": "no_record", "severity": "warn",
                        "msg": "%.0f 分钟没有调用 doom，但文件在变化：记得用 doom 记录" % ((now - last) / 60)})
        elif idle > hb:
            sev = "severe" if idle > 3 * hb else "warn"
            out.append({"kind": "stale", "severity": sev, "msg": "%.0f 分钟没有任何活动" % (idle / 60)})
    # no_report: progress newer than the last report and the last report older than report_min
    last_prog = max((_ts(e) for e in evs if e.get("kind") in PROGRESS_KINDS), default=0.0)
    last_rep = max((_ts(e) for e in evs if e.get("kind") in REPORTED_KINDS), default=_ts(evs[0]))
    if last_prog > last_rep and now - last_rep > float(b["report_min"]) * 60:
        out.append({"kind": "no_report", "severity": "warn", "msg": "有进展但 %.0f 分钟没有汇报（doom brief）" % ((now - last_rep) / 60)})
    # run_lost: run.start without a matching run end after timeout + 300 s
    ended = {e["data"].get("run_id") for e in evs if e.get("kind") == "run"}
    for e in evs:
        if e.get("kind") == "run.start" and e["data"].get("run_id") not in ended:
            limit = float(e["data"].get("timeout_s") or b["timeout_s"]) + 300
            if now - _ts(e) > limit:
                out.append({"kind": "run_lost", "severity": "severe", "seq": e.get("seq"),
                            "msg": "运行 %s 已 %.0f 分钟没有结束记录" % (e["data"].get("run_id"), (now - _ts(e)) / 60)})
    return out


def task_alerts(task, now: Optional[float] = None) -> List[Dict[str, Any]]:
    """Alerts for a Task; merges drdoom.guard.liveness(task) when the lead's guard module provides it."""
    budget = task.cfg.get("budget", {})
    out = alerts(task.events.read(), now, budget)
    try:
        from drdoom.ledger import guard  # type: ignore

        live = getattr(guard, "liveness", None)
        if live is not None:
            res = live(task, now)
            items = res if isinstance(res, list) else [res]
            have = {a["kind"] for a in out}
            for a in items:
                if isinstance(a, dict) and a.get("status") and a.get("status") != "ok":
                    detail = {k: v for k, v in a.items() if k not in ("status", "severity")}
                    a = {"kind": a["status"], "severity": "severe" if a.get("severity") == "crit" or a["status"] == "run_lost"
                         else "warn", "msg": "guard: %s %s" % (a["status"], json.dumps(detail, ensure_ascii=False))}
                elif not isinstance(a, dict) or "kind" not in a:
                    continue
                if a.get("kind") not in have:
                    out.append(a)
                    have.add(a["kind"])
    except Exception:
        pass
    return out


def _state_path(task_id: str) -> str:
    from drdoom.ledger import config

    d = os.path.join(config.home(), "notify")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "%s.json" % task_id)


def watch(task_ids: Optional[List[str]] = None, interval: float = 300.0, once: bool = False,
          cfg: Optional[Dict[str, Any]] = None, sender: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
          now_fn: Callable[[], float] = time.time, sleep_fn: Callable[[float], None] = time.sleep,
          home: Optional[str] = None) -> List[Dict[str, Any]]:
    """Poll tasks and send each new alert once (dedup state in $DRDOOM_HOME/notify/<task>.json)."""
    from drdoom.ledger.core import DrDoomError, Task, list_tasks

    if cfg is None:
        from drdoom.ledger import config

        cfg = config.load().get("notify", {})
    sender = sender or (lambda text, c: send(text, c, title="doom watch"))
    sent_all: List[Dict[str, Any]] = []
    while True:
        for tid in (task_ids or list_tasks(home)):
            try:
                t = Task(tid, home=home)
            except DrDoomError:
                continue
            now = now_fn()
            st = util.read_json(_state_path(tid), {}) or {}
            seen = st.get("sent", {})
            fresh = []
            for a in task_alerts(t, now):
                key = "%s:%s:%s" % (a.get("kind"), a.get("severity"), a.get("seq", ""))
                if key in seen:
                    continue
                seen[key] = now
                fresh.append(a)
            if fresh:
                text = "任务 %s：\n" % tid + "\n".join("- [%s] %s" % (a.get("kind"), a.get("msg", "")) for a in fresh)
                res = sender(text, cfg)
                for a in fresh:
                    sent_all.append(dict(a, task=tid, result=res))
            # forget alerts that cleared so they can fire again later
            current = {"%s:%s:%s" % (a.get("kind"), a.get("severity"), a.get("seq", "")) for a in task_alerts(t, now)}
            st["sent"] = {k: v for k, v in seen.items() if k in current}
            util.write_json(_state_path(tid), st)
        if once:
            return sent_all
        sleep_fn(interval)
