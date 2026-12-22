"""Admission of a change to DrDoom itself. The version already in use judges the candidate:

1. scope   — a change to the judge, the contract, the replay set or this file needs a human's words;
2. ability — the candidate's own tests, then the current versions of the guard tests, run on its code;
3. replay  — same verdicts on past tasks, no more false accepts, no loss of power; held-out tasks only
             ever report pass / fail.

Nothing is merged here: the result is a record a human (or ``git merge``) acts on, with the base commit to
return to. Follows SoL-Pi (acceptance rule out of the optimizing agent's reach, held-out results never fed
back) and StackEvolve (frozen verifier, incidents replayed offline)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

from drdoom import util
from drdoom.evolve import replay
from drdoom.ledger import config
from drdoom.ledger.core import DrDoomError

# Anything that decides what counts as an improvement. A trailing slash protects a directory.
PROTECTED = ("drdoom/judge/", "drdoom/ledger/", "drdoom/evolve/", "drdoom/campaign.py", "replay/",
             "tests/test_redteam.py", "tests/test_verify.py", "tests/test_gates.py", "tests/test_evolve.py",
             "tests/test_architecture.py", "tests/helpers.py")
MAX_FLAKY = 3
GUARD_TESTS = ("tests/test_redteam.py", "tests/test_verify.py", "tests/test_gates.py", "tests/test_architecture.py")


def log_path() -> str:
    return os.path.join(config.home(), "evolve", "admissions.jsonl")


def history() -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in util.read_text(log_path()).splitlines() if ln.strip()]


def _git(repo: str, *args: str) -> str:
    p = subprocess.run(["git", "-C", repo] + list(args), capture_output=True, text=True)
    if p.returncode != 0:
        raise DrDoomError("git %s: %s" % (" ".join(args), (p.stderr or p.stdout).strip()[-300:]))
    return p.stdout.strip()


def touched(paths: List[str]) -> List[str]:
    return [p for p in paths if any(p == x or (x.endswith("/") and p.startswith(x)) for x in PROTECTED)]


def _run_tests(root: str, home: str, modules: Optional[List[str]] = None) -> Dict[str, Any]:
    cmd = [sys.executable, "-W", "ignore", "-m", "unittest"]
    cmd += modules or ["discover", "-s", "tests", "-t", "."]
    env = {k: v for k, v in os.environ.items() if not k.startswith("DRDOOM_") and k != "PYTHONPATH"}
    env.update(DRDOOM_HOME=home, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=3600)
    text = p.stdout + p.stderr
    m = re.search(r"^Ran (\d+) tests?", text, re.M)
    sk = re.search(r"skipped=(\d+)", text)
    failed = re.findall(r"^(?:FAIL|ERROR): (.+)$", text, re.M)
    ran = int(m.group(1)) - (int(sk.group(1)) if sk else 0) if m else 0
    return {"ok": p.returncode == 0 and ran > 0, "ran": ran, "failed": failed}


def _test_id(label: str) -> str:
    """``test_x (tests.m.C)`` or, from Python 3.11, ``test_x (tests.m.C.test_x)`` -> ``tests.m.C.test_x``."""
    m = re.match(r"(\S+) \(([\w.]+)\)", label)
    if not m:
        return label
    return m.group(2) if m.group(2).endswith("." + m.group(1)) else "%s.%s" % (m.group(2), m.group(1))


def _run_suite(root: str, home: str, modules: Optional[List[str]] = None) -> Dict[str, Any]:
    """A few failures that pass twice on their own are timing noise of a busy machine: tolerated, but
    reported. Anything that fails again is a failure."""
    res = _run_tests(root, home, modules)
    if res["ok"] or not 0 < len(res["failed"]) <= MAX_FLAKY:
        return res
    ids = [_test_id(f) for f in res["failed"]]
    if all(_run_tests(root, home, ids)["ok"] for _ in range(2)):
        return dict(res, ok=True, failed=[], flaky=res["failed"])
    return res


def _count_tests(repo: str, rev: str) -> int:
    p = subprocess.run(["git", "-C", repo, "grep", "-hE", r"^\s+def test_", rev, "--", "tests"],
                       capture_output=True, text=True)
    return len(p.stdout.splitlines())


def admit(candidate: str, base: str = "HEAD", why: str = "", approve: str = "", repo: Optional[str] = None,
          skip_tests: bool = False) -> Dict[str, Any]:
    repo = repo or util.REPO_ROOT
    if not why.strip():
        raise DrDoomError("--why is required: which friction / evidence does this change answer", code=3)
    base_sha, cand_sha = _git(repo, "rev-parse", base + "^{commit}"), _git(repo, "rev-parse", candidate + "^{commit}")
    if base_sha == cand_sha:
        raise DrDoomError("candidate and base are the same commit")
    if _git(repo, "merge-base", base_sha, cand_sha) != base_sha:
        raise DrDoomError("candidate is not on top of %s: rebase it first" % base, code=3)
    if _git(repo, "rev-parse", "HEAD") != base_sha or _git(repo, "status", "--porcelain", "--", *PROTECTED):
        raise DrDoomError("the running checkout is the judge: it must be at %s with no local changes in "
                          "protected files" % base_sha[:10], code=3)
    seen = [r for r in history() if r["candidate"] == cand_sha]
    prior = [r for r in seen if r["verdict"] == "rejected"]
    if prior and not approve.strip():
        raise DrDoomError("%s was already rejected (%s); change it before asking again" % (
            cand_sha[:10], "；".join(prior[-1]["reasons"])), code=3)
    paths = _git(repo, "diff", "--name-only", "--no-renames", base_sha, cand_sha).splitlines()
    core = touched(paths)
    reasons: List[str] = []
    res: Dict[str, Any] = {"t": util.now_iso(), "base": base_sha, "candidate": cand_sha, "why": why, "files": paths,
                           "protected": core, "approved": approve.strip() or None, "tests": None, "guards": None}
    tmp = tempfile.mkdtemp(prefix="drdoom-admit-")
    wt = os.path.join(tmp, "wt")
    try:
        _git(repo, "worktree", "add", "--detach", "-q", wt, cand_sha)
        before, after = _count_tests(repo, base_sha), _count_tests(repo, cand_sha)
        if after < before:
            reasons.append("测试从 %d 个减少到 %d 个" % (before, after))
        corpus = replay.load(repo)
        if not corpus:
            reasons.append("没有回放样本（doom evolve freeze-replay）")
        else:
            try:
                diffs = replay.compare(corpus, replay.run_judge(wt, corpus))
            except (DrDoomError, subprocess.TimeoutExpired) as e:
                diffs = [{"task": "-", "split": "dev", "what": "error", "detail": str(e)[-300:]}]
            dev = [d for d in diffs if d["split"] == "dev"]
            held = any(d["split"] == "heldout" for d in diffs)
            res["replay"] = {"dev": dev, "heldout": "fail" if held else "pass", "samples": len(corpus)}
            changed = ["回放 %s：%s" % (d["task"], d["detail"]) for d in dev[:5]]
            if held:
                changed.append("留出集未通过（不提供细节）")
            if changed and core and approve.strip() and any((r.get("replay") or {}).get("dev") or
                                                            (r.get("replay") or {}).get("heldout") == "fail" for r in seen):
                res["accepted_differences"] = changed  # a deliberate change of the judge, shown to a human first
            else:
                reasons += changed
                if changed and approve.strip() and core:
                    reasons.append("判定发生变化：先不带 --approve 运行一次，把差异给人看过再批准")
        if not skip_tests and not reasons:
            res["tests"] = _run_suite(wt, os.path.join(tmp, "home1"))
            if not res["tests"]["ok"]:
                reasons.append("候选自己的测试失败：%s" % ", ".join(res["tests"]["failed"][:10] or ["没有跑起来"]))
            elif not (core and approve.strip()):
                # the current guard tests on the candidate's code: editing a test cannot buy a pass
                _git(wt, "checkout", "-q", base_sha, "--", "tests/helpers.py", *GUARD_TESTS)
                res["guards"] = _run_suite(wt, os.path.join(tmp, "home2"),
                                           [g[:-3].replace("/", ".") for g in GUARD_TESTS])
                if not res["guards"]["ok"]:
                    reasons.append("现行守卫测试在候选代码上失败：%s" % ", ".join(
                        res["guards"]["failed"][:10] or ["没有跑起来"]))
    finally:
        subprocess.run(["git", "-C", repo, "worktree", "remove", "--force", wt], capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)
    if reasons:
        res["verdict"] = "rejected"
    elif skip_tests:
        res["verdict"] = "incomplete"
    elif core and not approve.strip():
        res["verdict"] = "needs_human"
    else:
        res["verdict"] = "admitted"
    res["reasons"] = reasons
    os.makedirs(os.path.dirname(log_path()), exist_ok=True)
    with util.file_lock(log_path() + ".lock"):
        with open(log_path(), "a", encoding="utf-8") as f:
            f.write(util.canonical_json(res) + "\n")
    return res
