"""Append-only event log with a hash chain.

Each line is canonical JSON with fields: seq, t, kind, by, lane, title, data, prev.
``prev`` is sha256(previous raw line)[:16]; the genesis prev is 16 zeros.
``.events.head`` stores the last seq and the hash of the last line so that an
edit followed by a new append is detected.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from drdoom import util

GENESIS = "0" * 16


class EventLog:
    def __init__(self, path: str):
        self.path = path
        self.head_path = os.path.join(os.path.dirname(path), ".events.head")
        self.lock_path = path + ".lock"

    def _raw_lines(self) -> List[str]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            return [ln.rstrip("\n") for ln in f if ln.strip()]

    def append(self, kind: str, data: Optional[Dict[str, Any]] = None, by: str = "cli",
               lane: Optional[str] = None, title: Optional[str] = None) -> Dict[str, Any]:
        with util.file_lock(self.lock_path):
            lines = self._raw_lines()
            head = util.read_json(self.head_path, None)
            warn = None
            if lines:
                last_hash = util.sha256_text(lines[-1])
                if head and (head.get("hash") != last_hash or head.get("seq") != len(lines)):
                    warn = "head mismatch: log was edited or truncated before this append"
                prev = last_hash
            else:
                prev = GENESIS
                if head and head.get("seq"):
                    warn = "head mismatch: log missing but head exists"
            ev = {
                "seq": len(lines) + 1,
                "t": util.now_iso(),
                "ts": round(util.now_ts(), 3),
                "kind": kind,
                "by": by,
                "lane": lane,
                "title": title,
                "data": data or {},
                "prev": prev,
            }
            if warn:
                ev["data"] = dict(ev["data"], _integrity_warning=warn)
            line = util.canonical_json(ev)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
            util.write_json(self.head_path, {"seq": ev["seq"], "hash": util.sha256_text(line)})
            return ev

    def read(self) -> List[Dict[str, Any]]:
        out = []
        for ln in self._raw_lines():
            try:
                out.append(json.loads(ln))
            except ValueError:
                out.append({"kind": "_malformed", "raw": ln})
        return out

    def last(self, kind: Optional[str] = None, pred=None) -> Optional[Dict[str, Any]]:
        for ev in reversed(self.read()):
            if (kind is None or ev.get("kind") == kind) and (pred is None or pred(ev)):
                return ev
        return None

    def filter(self, *kinds: str) -> List[Dict[str, Any]]:
        return [e for e in self.read() if e.get("kind") in kinds]

    def audit(self) -> Tuple[bool, List[str]]:
        problems: List[str] = []
        lines = self._raw_lines()
        prev = GENESIS
        for i, ln in enumerate(lines, 1):
            try:
                ev = json.loads(ln)
            except ValueError:
                problems.append("line %d: malformed JSON" % i)
                prev = util.sha256_text(ln)
                continue
            if ev.get("seq") != i:
                problems.append("line %d: seq %r != %d (reordered or deleted lines)" % (i, ev.get("seq"), i))
            if ev.get("prev") != prev:
                problems.append("line %d: prev hash mismatch (line %d was edited)" % (i, i - 1))
            if util.canonical_json(ev) != ln:
                problems.append("line %d: non-canonical encoding (hand edited)" % i)
            if (ev.get("data") or {}).get("_integrity_warning"):
                problems.append("line %d: %s" % (i, ev["data"]["_integrity_warning"]))
            prev = util.sha256_text(ln)
        head = util.read_json(self.head_path, None)
        if lines:
            if not head:
                problems.append("missing .events.head")
            elif head.get("seq") != len(lines) or head.get("hash") != util.sha256_text(lines[-1]):
                problems.append("head mismatch: last line edited, truncated, or appended outside doom")
        return (not problems), problems

    def head(self) -> Dict[str, Any]:
        lines = self._raw_lines()
        if not lines:
            return {"seq": 0, "hash": GENESIS}
        return {"seq": len(lines), "hash": util.sha256_text(lines[-1])}
