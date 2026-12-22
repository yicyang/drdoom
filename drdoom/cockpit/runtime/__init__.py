"""Agent runtimes (Claude Code, GitHub Copilot CLI): skill install paths and command builders.

Copilot paths/flags are unverified (spike S7) and therefore configurable:
``$DRDOOM_HOME/config.json`` → ``revive: {claude_flags: [...], copilot_flags: [...], claude_cmd, copilot_cmd, model}``.
"""
from __future__ import annotations

import os
import shutil
from typing import Any, Dict, List, Optional

from drdoom.cockpit.runtime import claude_code, copilot

RUNTIMES = {"claude": claude_code, "copilot": copilot}


def get(runtime: str):
    if runtime not in RUNTIMES:
        raise ValueError("runtime must be one of %s" % sorted(RUNTIMES))
    return RUNTIMES[runtime]


def detect() -> Optional[str]:
    for name, mod in RUNTIMES.items():
        if shutil.which(mod.BINARY):
            return name
    return None


def resolve(runtime: str = "auto", cfg: Optional[Dict[str, Any]] = None) -> str:
    """'auto' -> config ``runtime`` -> whichever CLI is on PATH -> 'claude'."""
    if runtime and runtime != "auto":
        get(runtime)
        return runtime
    want = (cfg or {}).get("runtime")
    if want in RUNTIMES:
        return want
    return detect() or "claude"


def _rcfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if cfg is None:
        try:
            from drdoom.ledger import config

            cfg = config.load()
        except Exception:
            cfg = {}
    return cfg.get("revive", {}) or {}


def skill_dir(runtime: str, scope: str = "user", project_root: Optional[str] = None,
              home: Optional[str] = None) -> str:
    mod = get(runtime)
    if scope == "user":
        return mod.user_skills_dir(home)
    if scope == "project":
        if not project_root:
            raise ValueError("project scope needs project_root")
        return mod.project_skills_dir(os.path.abspath(project_root))
    raise ValueError("scope must be user|project")


def list_skills(src_dir: str) -> List[str]:
    if not os.path.isdir(src_dir):
        return []
    return sorted(d for d in os.listdir(src_dir) if os.path.isfile(os.path.join(src_dir, d, "SKILL.md")))


def install(skills_src_dir: str, runtime: str = "claude", scope: str = "user", project_root: Optional[str] = None,
            dry_run: bool = False, home: Optional[str] = None) -> List[Dict[str, Any]]:
    """Copy every ``<skills_src_dir>/<name>/`` containing SKILL.md into the runtime's skill dir.

    ``runtime`` may be 'claude', 'copilot' or 'both'. Existing copies of the same skill are replaced.
    Returns one entry per (runtime, skill): {runtime, skill, src, dst, action: install|replace}.
    """
    runtimes = list(RUNTIMES) if runtime == "both" else [runtime]
    out: List[Dict[str, Any]] = []
    for rt in runtimes:
        dst_root = skill_dir(rt, scope, project_root, home)
        for name in list_skills(skills_src_dir):
            src = os.path.join(skills_src_dir, name)
            dst = os.path.join(dst_root, name)
            action = "replace" if os.path.exists(dst) else "install"
            out.append({"runtime": rt, "skill": name, "src": src, "dst": dst, "action": action, "dry_run": dry_run})
            if dry_run:
                continue
            os.makedirs(dst_root, exist_ok=True)
            if os.path.isdir(dst) and not os.path.islink(dst):
                shutil.rmtree(dst)
            elif os.path.lexists(dst):
                os.unlink(dst)
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return out


def stale_skills(skills_src_dir: str, home: Optional[str] = None) -> List[str]:
    """Runtimes whose installed copy of our skills differs from the repository: their agents still work by
    the old text. Runtimes without an installed copy are not reported."""
    out = []
    for rt in RUNTIMES:
        root = skill_dir(rt, "user", home=home)
        for name in list_skills(skills_src_dir):
            dst = os.path.join(root, name, "SKILL.md")
            if os.path.isfile(dst):
                with open(dst, encoding="utf-8") as a, open(os.path.join(skills_src_dir, name, "SKILL.md"),
                                                              encoding="utf-8") as b:
                    if a.read() != b.read():
                        out.append(rt)
                        break
    return out


def command(runtime: str, prompt: str, cfg: Optional[Dict[str, Any]] = None, model: Optional[str] = None) -> List[str]:
    """Non-interactive command line for a fresh agent session (used by revive and sub-agent launches)."""
    mod = get(runtime)
    rc = _rcfg(cfg)
    flags = rc.get("%s_flags" % runtime)
    return mod.command(prompt, flags=flags, model=model or rc.get("model") or None,
                       binary=rc.get("%s_cmd" % runtime) or None)


def revive_command(runtime: str, prompt: str, cfg: Optional[Dict[str, Any]] = None) -> List[str]:
    return command(runtime, prompt, cfg)


def subagent_command(runtime: str, prompt: str, cfg: Optional[Dict[str, Any]] = None,
                     model: Optional[str] = None) -> List[str]:
    """Command for a detached read-only/implementation sub-agent run (e.g. an independent reviewer)."""
    return command(runtime, prompt, cfg, model=model)


def install_commands(commands_src_dir: str, runtime: str = "claude", scope: str = "user",
                     project_root: Optional[str] = None, dry_run: bool = False,
                     home: Optional[str] = None) -> List[Dict[str, Any]]:
    """Install the ``/drdoom`` chat command.

    Claude Code: ``drdoom.md`` -> ``~/.claude/commands/`` (user) or ``<repo>/.claude/commands/`` (project).
    Copilot (VS Code prompt files): ``drdoom.prompt.md`` -> ``<repo>/.github/prompts/`` (project scope only;
    unverified, see spike S7). Copilot user scope is skipped because the user prompt folder is per VS Code profile.
    """
    runtimes = list(RUNTIMES) if runtime == "both" else [runtime]
    home = home or os.path.expanduser("~")
    out: List[Dict[str, Any]] = []
    for rt in runtimes:
        if rt == "claude":
            src = os.path.join(commands_src_dir, "drdoom.md")
            root = os.path.join(home, ".claude", "commands") if scope == "user" else \
                os.path.join(os.path.abspath(project_root or "."), ".claude", "commands")
            dst = os.path.join(root, "drdoom.md")
        else:
            src = os.path.join(os.path.dirname(commands_src_dir), "templates", "copilot", "drdoom.prompt.md")
            if scope != "project" or not project_root:
                out.append({"runtime": rt, "command": "/drdoom", "action": "skip",
                            "reason": "Copilot prompt files are installed per project: use --project <repo>"})
                continue
            dst = os.path.join(os.path.abspath(project_root), ".github", "prompts", "drdoom.prompt.md")
        out.append({"runtime": rt, "command": "/drdoom", "src": src, "dst": dst,
                    "action": "replace" if os.path.exists(dst) else "install", "dry_run": dry_run})
        if not dry_run:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
    return out
