"""GitHub Copilot CLI runtime: skill locations and non-interactive command lines.

Skills: user scope ``~/.copilot/skills/<name>/SKILL.md``; project scope ``<repo>/.github/skills/<name>/SKILL.md``.
**unverified, see spike S7**: these locations and the CLI flags below have not been verified by a doomsday
spike yet; they are config (``$DOOM_HOME/config.json`` ``revive.copilot_flags``), not hard-coded behaviour.
Non-interactive runs: ``copilot -p <prompt> --allow-all-tools``. Prior art (myflow) additionally used
``--deny-tool "shell(git push)" --no-ask-user`` — add them through ``revive.copilot_flags`` once verified.
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence

NAME = "copilot"
BINARY = "copilot"
DEFAULT_FLAGS: List[str] = ["--allow-all-tools"]


def user_skills_dir(home: Optional[str] = None) -> str:
    return os.path.join(home or os.path.expanduser("~"), ".copilot", "skills")


def project_skills_dir(project_root: str) -> str:
    return os.path.join(project_root, ".github", "skills")


def command(prompt: str, flags: Optional[Sequence[str]] = None, model: Optional[str] = None,
            binary: Optional[str] = None) -> List[str]:
    cmd = [binary or BINARY, "-p", prompt]
    cmd += list(DEFAULT_FLAGS if flags is None else flags)
    if model:
        cmd += ["--model", model]
    return cmd


def subagent_hint() -> str:
    return "用 task 工具派子 agent（agent_type 按 skill 说明选择）"
