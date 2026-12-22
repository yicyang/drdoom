"""Friction: where the harness itself got in the way. Two sources: what the CLI refused or failed
(``friction.jsonl`` in the task directory) and patterns already in the ledger (lost runs, void units,
re-verified plans). A pattern seen in several tasks is a candidate for a harness change."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

from drdoom import util
from drdoom.evolve import history

FILE = "friction.jsonl"
RECURRING_TASKS = 2


def normalize(text: str) -> str:
    """Drop the parts of a message that change between occurrences (numbers, ids, paths, quoted names)."""
    t = re.sub(r"(/[\w.@-]+)+", "<path>", str(text or ""))
    t = re.sub(r"'[^']*'|\"[^\"]*\"", "<q>", t)
    t = re.sub(r"\b[0-9a-f]{8,40}\b", "<id>", t)
    t = re.sub(r"[-+]?\d+(\.\d+)?", "<n>", t)
    return re.sub(r"\s+", " ", t).strip()[:140]


def record(task_dir: str, command: str, code: int, error: Optional[str], forced: bool) -> None:
    """Called by the CLI after a refused / failed command, or one pushed through with --force. Keeps the
    command name and the tool's own message, never the arguments (they can hold secrets)."""
    path = os.path.join(task_dir, FILE)
    row = {"t": util.now_iso(), "ts": round(util.now_ts(), 3), "command": command, "code": code,
           "error": (error or "")[:300], "forced": forced}
    with util.file_lock(path + ".lock"):
        with open(path, "a", encoding="utf-8") as f:
            f.write(util.canonical_json(row) + "\n")


def _logged(task_dir: str) -> List[Dict[str, Any]]:
    out = []
    for ln in util.read_text(os.path.join(task_dir, FILE)).splitlines():
        try:
            out.append(json.loads(ln))
        except ValueError:
            continue
    return out


def of_task(h: Dict[str, Any], task_dir: str) -> List[Dict[str, Any]]:
    """[{"sig", "example"}] for one task."""
    out: List[Dict[str, Any]] = []

    def add(sig: str, example: str) -> None:
        out.append({"sig": sig, "example": example[:200]})

    for r in _logged(task_dir):
        if r.get("forced"):
            add("强行通过守卫：%s --force" % r.get("command"), r.get("error") or r.get("command") or "")
        elif r.get("code") in (2, 3):
            add("%s：%s：%s" % ("被拒绝" if r["code"] == 3 else "报错", r.get("command"), normalize(r.get("error"))),
                r.get("error") or "")
    freezes = 0
    for e in h["events"]:
        d = e["data"]
        if e["kind"] == "run.lost":
            add("运行丢失：%s" % d.get("why"), "%s（%s 秒）" % (d.get("run_id"), d.get("age_s")))
        elif e["kind"] == "unit" and d.get("status") in ("void", "error"):
            add("单元作废：%s" % normalize(str(d.get("void_reason") or "").split(":")[0]), str(d.get("void_reason")))
        elif e["kind"] == "gate" and d.get("gate") == "engage" and d.get("result") in ("fail", "unvalidated"):
            why = str((d.get("detail") or {}).get("reason") or "")
            add("证据规则没有起作用：%s" % (normalize(re.split(r"[:;(]", why)[0]) or d["result"]), why)
        elif e["kind"] == "freeze":
            freezes += 1
            if freezes > 1:
                add("基线重复冻结", "第 %d 次冻结（事件 #%s）" % (freezes, e.get("seq")))
    for o in history.outcomes(h):
        if o["repeats"]:
            add("同一条 lane 重复立项验收", "%s（重复 %d 次，最后 %s）" % (o["title"], o["repeats"], o["verdict"]))
    return out


def clusters(rows: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Group by signature across tasks; most widespread first."""
    by: Dict[str, Dict[str, Any]] = {}
    for tid, items in rows.items():
        for it in items:
            c = by.setdefault(it["sig"], {"sig": it["sig"], "count": 0, "tasks": [], "example": it["example"]})
            c["count"] += 1
            if tid not in c["tasks"]:
                c["tasks"].append(tid)
    out = sorted(by.values(), key=lambda c: (-len(c["tasks"]), -c["count"], c["sig"]))
    for c in out:
        c["recurring"] = len(c["tasks"]) >= RECURRING_TASKS
        c["id"] = util.sha256_text(c["sig"], 8)
    return out
