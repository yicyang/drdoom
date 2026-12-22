"""Install the skills and the ``/drdoom`` command for Claude Code and GitHub Copilot.

The Copilot locations have not been verified against a real installation yet.
"""
from __future__ import annotations

import os
import shutil
from typing import Any, Dict, List, Optional

# runtime -> (user directory below $HOME, project directory below the repository)
SKILL_DIRS = {"claude": (".claude/skills", ".claude/skills"),
              "copilot": (".copilot/skills", ".github/skills")}


def skill_dir(runtime: str, project_root: Optional[str] = None, home: Optional[str] = None) -> str:
    user, project = SKILL_DIRS[runtime]
    if project_root:
        return os.path.join(os.path.abspath(project_root), project)
    return os.path.join(home or os.path.expanduser("~"), user)


def list_skills(src_dir: str) -> List[str]:
    if not os.path.isdir(src_dir):
        return []
    return sorted(d for d in os.listdir(src_dir) if os.path.isfile(os.path.join(src_dir, d, "SKILL.md")))


def _entry(runtime: str, src: str, dst: str, dry_run: bool, **kw: Any) -> Dict[str, Any]:
    return dict(kw, runtime=runtime, src=src, dst=dst, dry_run=dry_run,
                action="replace" if os.path.exists(dst) else "install")


def install(skills_src: str, runtime: str, project_root: Optional[str] = None, dry_run: bool = False,
            home: Optional[str] = None) -> List[Dict[str, Any]]:
    """Copy every skill into the runtime's directory, replacing older copies."""
    root = skill_dir(runtime, project_root, home)
    out = []
    for name in list_skills(skills_src):
        src, dst = os.path.join(skills_src, name), os.path.join(root, name)
        out.append(_entry(runtime, src, dst, dry_run, skill=name))
        if dry_run:
            continue
        if os.path.islink(dst) or os.path.isfile(dst):
            os.unlink(dst)
        elif os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return out


def stale_skills(skills_src: str, home: Optional[str] = None) -> List[str]:
    """Runtimes whose installed copy of our skills differs from the repository: their agents still work by
    the old text. Runtimes without an installed copy are not reported."""
    out = []
    for rt in SKILL_DIRS:
        for name in list_skills(skills_src):
            dst = os.path.join(skill_dir(rt, home=home), name, "SKILL.md")
            if os.path.isfile(dst):
                with open(dst, encoding="utf-8") as a, open(os.path.join(skills_src, name, "SKILL.md"),
                                                            encoding="utf-8") as b:
                    if a.read() != b.read():
                        out.append(rt)
                        break
    return out


def install_command(repo_root: str, runtime: str, project_root: Optional[str] = None, dry_run: bool = False,
                    home: Optional[str] = None) -> Dict[str, Any]:
    """Install ``/drdoom``. Copilot reads prompt files per project only, so it needs ``project_root``."""
    if runtime == "claude":
        src = os.path.join(repo_root, "commands", "drdoom.md")
        base = os.path.abspath(project_root) if project_root else home or os.path.expanduser("~")
        dst = os.path.join(base, ".claude", "commands", "drdoom.md")
    elif not project_root:
        return {"runtime": runtime, "action": "skip",
                "reason": "Copilot prompt files are installed per project: use --project <repo>"}
    else:
        src = os.path.join(repo_root, "templates", "copilot", "drdoom.prompt.md")
        dst = os.path.join(os.path.abspath(project_root), ".github", "prompts", "drdoom.prompt.md")
    e = _entry(runtime, src, dst, dry_run)
    if not dry_run:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    return e
