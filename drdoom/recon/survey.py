"""Prior-art survey: before optimizing a target, look for an implementation the task can use or
adapt in community repositories (ROCm/aiter, ROCm/mori, ... configurable per task).

Each source is a shallow clone under ``$DRDOOM_HOME/refs/<name>``, refreshed when older than
``survey.refresh_hours`` (offline: the existing clone is used and the report says so). Files are
ranked by query hits in their path (weighted) and contents; the report links each hit at the
surveyed commit. The conclusion — reuse, adapt or nothing usable — is a ``doom note --kind survey``.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from typing import Any, Dict, List, Optional

from drdoom import util
from drdoom.ledger import config

STOP = {"the", "and", "for", "with", "kernel", "kernels", "optimize", "optimise", "latency", "throughput",
        "faster", "speed", "speedup", "improve", "reduce", "root", "workspace", "doomsday", "exp", "repo",
        "github", "com", "http", "https", "www", "main", "tree", "blob", "gfx942", "gfx950", "mi300x",
        "mi308x", "mi355x", "amd", "rocm", "tp1", "tp2", "tp4", "tp8", "pr", "pull", "head", "base", "version",
        "current", "model", "models", "aiter", "mori", "sglang", "vllm"}


def default_sources() -> List[Dict[str, str]]:
    return [{"name": "aiter", "url": "https://github.com/ROCm/aiter", "subdir": "aiter"},
            {"name": "mori", "url": "https://github.com/ROCm/mori", "subdir": ""}]


def parse_source(spec: str) -> Dict[str, str]:
    """``name=URL[@subdir]``, e.g. ``ck=https://github.com/ROCm/composable_kernel@include``."""
    name, _, rest = spec.partition("=")
    if not name or not rest:
        raise ValueError("--source must look like name=URL[@subdir]")
    url, _, subdir = rest.partition("@") if not rest.startswith("git@") else (rest, "", "")
    return {"name": name, "url": url, "subdir": subdir.strip("/")}


def terms_from(text: str, extra: Optional[List[str]] = None) -> List[str]:
    """Identifier-like words of the goal (e.g. gdn, prefill, rmsnorm, allreduce), stop words removed."""
    words = []
    for w in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", text or ""):
        lw = w.lower()
        if lw not in STOP and not re.fullmatch(r"[0-9a-f]{7,40}", lw) and lw not in words:
            words.append(lw)
    for w in extra or []:
        if w.lower() not in words:
            words.append(w.lower())
    return words[:12]


def _git(args: List[str], cwd: Optional[str] = None, timeout: int = 900) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    return subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)


def fetch(src: Dict[str, str], refresh_hours: float = 24.0, force: bool = False) -> Dict[str, Any]:
    """Clone or refresh one source; returns {path, commit, status, note}."""
    root = os.path.join(config.home(), "refs")
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, src["name"])
    status, note = "ok", ""
    try:
        if not os.path.isdir(os.path.join(path, ".git")):
            r = _git(["clone", "-q", "--depth", "1", src["url"], path])
            if r.returncode != 0:
                return {"path": path, "commit": None, "status": "unavailable", "note": r.stderr.strip()[-300:]}
        else:
            stamp = os.path.join(path, ".git", "FETCH_HEAD")
            age_h = (time.time() - os.path.getmtime(stamp)) / 3600.0 if os.path.exists(stamp) else 1e9
            if force or age_h > refresh_hours:
                r = _git(["fetch", "-q", "--depth", "1", "origin", "HEAD"], cwd=path)
                if r.returncode == 0:
                    _git(["reset", "-q", "--hard", "FETCH_HEAD"], cwd=path)
                else:
                    status, note = "stale", "refresh failed, using the existing clone: " + r.stderr.strip()[-200:]
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"path": path, "commit": None, "status": "unavailable", "note": str(e)[:300]}
    commit = _git(["rev-parse", "HEAD"], cwd=path).stdout.strip() or None
    return {"path": path, "commit": commit, "status": status, "note": note}


def search(path: str, subdir: str, terms: List[str], limit: int = 8) -> List[Dict[str, Any]]:
    """Files ranked by term hits: a term in the path counts 5, each matching line 1 (capped at 20)."""
    if not terms:
        return []
    spec = [subdir] if subdir else []
    files = _git(["ls-files"] + spec, cwd=path).stdout.split("\n")
    score: Dict[str, Dict[str, Any]] = {}
    for f in files:
        if not f:
            continue
        lf = f.lower()
        hit = [t for t in terms if t in lf]
        if hit:
            score.setdefault(f, {"file": f, "score": 0.0, "terms": set(), "line": None, "sample": ""})
            score[f]["score"] += 5.0 * len(hit)
            score[f]["terms"].update(hit)
    args = ["grep", "-n", "-I", "-i", "--max-count=20"]
    for t in terms:
        args += ["-e", t]
    out = _git(args + ["--"] + spec, cwd=path, timeout=600).stdout
    for ln in out.split("\n"):
        m = re.match(r"^([^:]+):(\d+):(.*)$", ln)
        if not m:
            continue
        f, line, text = m.group(1), int(m.group(2)), m.group(3)
        e = score.setdefault(f, {"file": f, "score": 0.0, "terms": set(), "line": None, "sample": ""})
        lt = text.lower()
        new = {t for t in terms if t in lt}
        e["score"] += 1.0 + 0.5 * len(new - e["terms"])
        e["terms"].update(new)
        if e["line"] is None:
            e["line"], e["sample"] = line, text.strip()[:160]
    ranked = sorted(score.values(), key=lambda e: (-len(e["terms"]), -e["score"], e["file"]))[:limit]
    for e in ranked:
        e["terms"] = sorted(e["terms"])
    return ranked


def link(src: Dict[str, str], commit: Optional[str], f: str, line: Optional[int]) -> str:
    base = src["url"].rstrip("/")
    if base.startswith(("http://", "https://")) and "github.com" in base:
        return "%s/blob/%s/%s%s" % (base, commit or "HEAD", f, "#L%d" % line if line else "")
    return os.path.join(base, f) + (":%d" % line if line else "")


def run(task, query: Optional[List[str]] = None, sources: Optional[List[Dict[str, str]]] = None,
        refresh: bool = False, limit: Optional[int] = None) -> Dict[str, Any]:
    scfg = task.cfg.get("survey") or {}
    sources = sources or scfg.get("sources") or default_sources()
    terms = terms_from(" ".join([task.cfg.get("goal") or "", task.cfg.get("title") or ""]), query) \
        if not query else terms_from(" ".join(query))
    limit = limit or int(scfg.get("limit") or 8)
    rows: List[Dict[str, Any]] = []
    lines = ["# %s 复用调研" % task.id, "", "检索词：%s" % (", ".join(terms) or "（无）"), ""]
    for src in sources:
        st = fetch(src, float(scfg.get("refresh_hours", 24)), force=refresh)
        hits = search(st["path"], src.get("subdir", ""), terms, limit) if st["commit"] else []
        for h in hits:
            h["url"] = link(src, st["commit"], h["file"], h["line"])
        rows.append({"name": src["name"], "url": src["url"], "subdir": src.get("subdir", ""), "commit": st["commit"],
                     "status": st["status"], "note": st["note"], "hits": hits})
        lines += ["## %s（%s%s，%s）" % (src["name"], src["url"], "/" + src["subdir"] if src.get("subdir") else "",
                                       (st["commit"] or "")[:10] or st["status"]), ""]
        if st["note"]:
            lines += ["> %s" % st["note"], ""]
        lines += ["- [%s](%s) — 命中 %s%s" % (h["file"], h["url"], ", ".join(h["terms"]),
                                           "：`%s`" % h["sample"].replace("`", "'") if h["sample"] else "")
                  for h in hits] or ["- （没有命中）"]
        lines.append("")
    lines += ["## 结论", "", "用 `doom note --kind survey \"<直接复用 / 参考改写 / 没有可用实现：原因>\"` 记录。", ""]
    report = task.path("reports", "SURVEY.md")
    util.write_text(report, "\n".join(lines))
    data = {"terms": terms, "sources": [{k: r[k] for k in ("name", "url", "subdir", "commit", "status")}
                                        for r in rows],
            "hits": [{"source": r["name"], "file": h["file"], "url": h["url"], "terms": h["terms"]}
                     for r in rows for h in r["hits"][:5]], "report": report}
    task.events.append("survey", data)
    return dict(data, rows=rows)


def status(task) -> Dict[str, Any]:
    """Whether the survey requirement is met: a survey (or an explicit skip) plus a conclusion note."""
    ev = task.events.last("survey")
    if not ev:
        return {"done": False, "reason": "no survey yet"}
    if ev["data"].get("skipped"):
        return {"done": True, "skipped": True}
    note = task.events.last("note", pred=lambda e: e["data"].get("kind") == "survey" and e["seq"] > ev["seq"])
    if not note:
        return {"done": False, "reason": "survey has no conclusion note (doom note --kind survey ...)"}
    return {"done": True, "skipped": False}
