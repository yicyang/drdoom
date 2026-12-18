"""Git operations across the (possibly multiple) repositories of a task."""
from __future__ import annotations

import os
import subprocess
from typing import Dict, List, Optional

from drdoom import util
from drdoom.ledger.core import DrDoomError

GIT_ENV = {"GIT_TERMINAL_PROMPT": "0"}


def git(repo: str, *args: str, check: bool = True, timeout: float = 600) -> str:
    env = dict(os.environ, **GIT_ENV)
    r = subprocess.run(["git", "-C", repo] + list(args), capture_output=True, text=True, env=env,
                       timeout=timeout)
    if check and r.returncode != 0:
        raise DrDoomError("git %s failed in %s: %s" % (" ".join(args), repo, (r.stderr or r.stdout).strip()))
    return r.stdout.rstrip()


def is_repo(path: str) -> bool:
    return os.path.isdir(path) and subprocess.run(
        ["git", "-C", path, "rev-parse", "--git-dir"], capture_output=True).returncode == 0


def rev(repo: str, ref: str = "HEAD") -> str:
    return git(repo, "rev-parse", ref)


def ensure_identity(repo: str) -> None:
    if not git(repo, "config", "user.email", check=False):
        git(repo, "config", "user.email", "drdoom@localhost")
    if not git(repo, "config", "user.name", check=False):
        git(repo, "config", "user.name", "drdoom")


def status_porcelain(repo: str, ignored: bool = False) -> List[str]:
    args = ["status", "--porcelain", "--untracked-files=all"]
    if ignored:
        args.append("--ignored")
    out = git(repo, *args)
    return [ln for ln in out.splitlines() if ln.strip()]


def _in_scope(path: str, allow: List[str]) -> bool:
    if not allow:
        return True
    return any(path == a or path.startswith(a.rstrip("/") + "/") for a in allow)


def dirty_files(repo: str, allow: Optional[List[str]] = None) -> List[str]:
    """Modified or untracked (not ignored) files inside scope."""
    out = []
    for ln in status_porcelain(repo):
        p = ln[3:].split(" -> ")[-1].strip('"')
        if _in_scope(p, allow or []):
            out.append(p)
    return out


def ignored_files(repo: str, allow: Optional[List[str]] = None) -> List[str]:
    out = []
    for ln in status_porcelain(repo, ignored=True):
        if ln.startswith("!!"):
            p = ln[3:].strip('"')
            if "__pycache__" in p or p.endswith(".pyc"):
                continue
            if _in_scope(p, allow or []):
                out.append(p)
    return out


def snapshot(wt: str, message: str, allow: Optional[List[str]] = None) -> str:
    """Commit all in-scope changes of a worktree; return HEAD sha."""
    ensure_identity(wt)
    files = dirty_files(wt, allow)
    outside = [f for f in dirty_files(wt) if f not in files]
    if outside:
        raise DrDoomError("out-of-scope changes in %s: %s" % (wt, ", ".join(outside[:10])))
    if files:
        git(wt, "add", "-A", "--", *files)
        git(wt, "commit", "-q", "--no-verify", "-m", message)
    return rev(wt)


def worktree_add(repo: str, path: str, branch: Optional[str], base: str, submodules: str = "auto") -> str:
    """``submodules``: ``auto`` initializes them, borrowing objects from the source repo's own
    submodule checkout (``--reference``) so a fresh worktree does not re-clone them from the network;
    ``none`` leaves them uninitialized (e.g. when prebuilt artifacts make them unnecessary)."""
    if os.path.exists(path):
        raise DrDoomError("worktree path exists: %s" % path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if branch:
        git(repo, "worktree", "add", "-q", "-B", branch, path, base)
    else:
        git(repo, "worktree", "add", "-q", "--detach", path, base)
    if submodules != "none" and os.path.exists(os.path.join(repo, ".gitmodules")):
        _init_submodules(repo, path)
    return path


def _init_submodules(repo: str, path: str) -> None:
    subs = git(path, "config", "-f", ".gitmodules", "--get-regexp", r"^submodule\..*\.path$", check=False)
    for line in subs.splitlines():
        key, _, sub = line.partition(" ")
        name = key[len("submodule."):-len(".path")]
        local = os.path.join(repo, sub)
        pre: List[str] = []
        args = ["submodule", "update", "--init", "--recursive", "-q"]
        if is_repo(local) and os.path.realpath(git(local, "rev-parse", "--show-toplevel", check=False) or "") \
                == os.path.realpath(local):
            # the source checkout has this submodule: reuse its objects instead of the network
            git(path, "submodule", "init", "-q", "--", sub, check=False)
            git(path, "config", "submodule.%s.url" % name, local, check=False)
            args += ["--reference", local]
            pre = ["-c", "protocol.file.allow=always"]  # git >= 2.38 blocks local clones of submodules
        git(path, *(pre + args + ["--", sub]), check=False, timeout=3600)


def worktree_remove(repo: str, path: str) -> None:
    if os.path.exists(path):
        git(repo, "worktree", "remove", "--force", path, check=False)
    git(repo, "worktree", "prune", check=False)


def blob_hash_worktree(repo: str, relpath: str) -> Optional[str]:
    p = os.path.join(repo, relpath)
    if not os.path.isfile(p):
        return None
    return git(repo, "hash-object", "--", relpath)


def blob_hash_at(repo: str, commit: str, relpath: str) -> Optional[str]:
    out = git(repo, "rev-parse", "%s:%s" % (commit, relpath), check=False)
    return out or None


def diff_hash(repo: str, base: str, head: str) -> str:
    return util.sha256_text(git(repo, "diff", "--binary", base, head))


def diff_stat(repo: str, base: str, head: str) -> str:
    return git(repo, "diff", "--stat", base, head)


def tag(repo: str, name: str, commit: str, message: str) -> None:
    ensure_identity(repo)
    git(repo, "tag", "-f", "-a", name, commit, "-m", message)


def commit_message_at(repo: str, commit: str) -> str:
    return git(repo, "log", "-1", "--format=%B", commit)


def push(repo: str, remote: str, refspecs: List[str]) -> Dict[str, str]:
    """Push refspecs one by one; never force. Returns {refspec: ok|error message}."""
    out = {}
    for rs in refspecs:
        r = subprocess.run(["git", "-C", repo, "push", remote, rs], capture_output=True, text=True,
                           env=dict(os.environ, **GIT_ENV), timeout=600)
        out[rs] = "ok" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["error"])[-1]
    return out


def remote_ref(repo: str, remote: str, ref: str) -> Optional[str]:
    out = git(repo, "ls-remote", remote, ref, check=False)
    return out.split()[0] if out else None
