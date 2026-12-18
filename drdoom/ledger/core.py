"""Tasks, task directories and the per-kind state machine."""
from __future__ import annotations

import os
import shutil
from typing import Any, Dict, List, Optional

from drdoom import util
from drdoom.ledger import config, schema
from drdoom.ledger.events import EventLog


class DrDoomError(Exception):
    """Exit codes: 1 check failed, 2 error, 3 refused by a guard."""

    code = 2

    def __init__(self, msg: str, code: Optional[int] = None, detail: Any = None):
        super().__init__(msg)
        if code is not None:
            self.code = code
        self.detail = detail


class CheckFailed(DrDoomError):
    code = 1


class Refused(DrDoomError):
    code = 3


SEQ_AUTO = ["spec", "preflight", "freeze", "profile", "analyze", "triage", "plan", "loop",
            "reprofile", "learn", "report", "done"]
SEQ_MANUAL = ["spec", "preflight", "freeze", "plan", "loop", "learn", "report", "done"]
SEQ_KERNEL = ["spec", "freeze", "survey", "plan", "loop", "learn", "report", "done"]

# Extra (non-sequential) edges allowed in addition to "advance to the next state".
EXTRA_EDGES = {
    "loop": {"plan", "reprofile", "report", "learn"},
    "reprofile": {"analyze", "profile"},
    "analyze": {"triage"},
    "triage": {"plan"},
    "plan": {"loop"},
    "learn": {"loop", "report", "plan"},
    "report": {"loop", "plan", "done"},
}


def sequence(kind: str, route: str) -> List[str]:
    if kind == "kernel":
        return SEQ_KERNEL
    return SEQ_MANUAL if route == "manual" else SEQ_AUTO


SUBDIRS = ("runs", "lanes", "wt", "milestones", "notes", "tools", "profile", "triage", "overlay",
           "reports", "cache", "telemetry")


class Task:
    def __init__(self, task_id: str, home: Optional[str] = None):
        self.id = task_id
        self.dir = os.path.join(home or config.tasks_dir(), task_id)
        if not os.path.isfile(self.task_json):
            raise DrDoomError("no such task: %s (looked in %s)" % (task_id, self.dir))
        self.events = EventLog(os.path.join(self.dir, "events.jsonl"))
        self._cfg: Optional[Dict[str, Any]] = None

    # ---- paths -------------------------------------------------------
    @property
    def task_json(self) -> str:
        return os.path.join(self.dir, "task.json")

    def path(self, *parts: str) -> str:
        p = os.path.join(self.dir, *parts)
        return p

    def mkdir(self, *parts: str) -> str:
        p = self.path(*parts)
        os.makedirs(p, exist_ok=True)
        return p

    # ---- config ------------------------------------------------------
    @property
    def cfg(self) -> Dict[str, Any]:
        if self._cfg is None:
            self._cfg = schema.normalize(util.read_json(self.task_json, {}))
        return self._cfg

    def reload(self) -> None:
        self._cfg = None

    def save(self) -> None:
        util.write_json(self.task_json, self.cfg)

    def get(self, dotted: str, default: Any = None) -> Any:
        return util.get_path(self.cfg, dotted, default)

    @property
    def kind(self) -> str:
        return self.cfg["kind"]

    @property
    def route(self) -> str:
        return self.cfg.get("triage", {}).get("route", "auto")

    def target_repos(self) -> List[Dict[str, Any]]:
        return [r for r in self.cfg["repos"] if r["role"] == "target"]

    def repo(self, name: str) -> Dict[str, Any]:
        for r in self.cfg["repos"]:
            if r["name"] == name:
                return r
        raise DrDoomError("no repo named %r" % name)

    # ---- state -------------------------------------------------------
    def state(self) -> str:
        ev = self.events.last("state")
        return ev["data"]["to"] if ev else "spec"

    def stopped(self) -> bool:
        st = self.events.last(pred=lambda e: e["kind"] in ("steer", "resume") and
                              (e["kind"] == "resume" or e["data"].get("stop")))
        return bool(st and st["kind"] == "steer")

    def allowed_next(self, cur: Optional[str] = None) -> List[str]:
        cur = cur or self.state()
        seq = sequence(self.kind, self.route)
        out = set(EXTRA_EDGES.get(cur, set()))
        if cur in seq and seq.index(cur) + 1 < len(seq):
            out.add(seq[seq.index(cur) + 1])
        return sorted(s for s in out if s in seq)

    def advance(self, to: str, why: str = "", by: str = "cli", force: bool = False) -> Dict[str, Any]:
        cur = self.state()
        if to == cur:
            return {"from": cur, "to": to, "noop": True}
        if not force and to not in self.allowed_next(cur):
            raise Refused("illegal transition %s -> %s (allowed: %s)" % (cur, to, ", ".join(self.allowed_next(cur))))
        ev = self.events.append("state", {"from": cur, "to": to, "why": why, "forced": force}, by=by)
        return ev["data"]

    # ---- creation ----------------------------------------------------
    @classmethod
    def create(cls, task_id: str, cfg: Dict[str, Any], home: Optional[str] = None,
               by: str = "cli") -> "Task":
        root = home or config.tasks_dir()
        d = os.path.join(root, task_id)
        if os.path.exists(os.path.join(d, "task.json")):
            raise DrDoomError("task %s already exists" % task_id)
        cfg = dict(cfg, id=task_id)
        norm = schema.normalize(cfg)
        errors, warnings = schema.validate(norm)
        if errors:
            raise DrDoomError("invalid task: " + "; ".join(errors))
        os.makedirs(d, exist_ok=True)
        for sd in SUBDIRS:
            os.makedirs(os.path.join(d, sd), exist_ok=True)
        util.write_json(os.path.join(d, "task.json"), norm)
        t = cls(task_id, home=root)
        t.events.append("task.new", {"kind": norm["kind"], "level": norm["metric"]["level"],
                                     "repos": [r["name"] for r in norm["repos"]],
                                     "parent": norm.get("parent"), "warnings": warnings}, by=by)
        if norm.get("parent"):
            try:
                parent = cls(norm["parent"], home=root)
                parent.events.append("child.new", {"child": task_id}, by=by)
            except DrDoomError:
                pass
        return t

    def delete(self) -> None:
        shutil.rmtree(self.dir)


def list_tasks(home: Optional[str] = None) -> List[str]:
    root = home or config.tasks_dir()
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "task.json")))
