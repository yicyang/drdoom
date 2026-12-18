"""Claude Code runtime: skill locations and non-interactive command lines.

Skills: user scope ``~/.claude/skills/<name>/SKILL.md``; project scope ``<repo>/.claude/skills/<name>/SKILL.md``.
Non-interactive runs: ``claude -p <prompt> [flags]``. Flags are configurable via ``$DRDOOM_HOME/config.json``
``revive.claude_flags``; the default allows tools without prompts but denies ``git push`` (doom pushes).
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence

NAME = "claude"
BINARY = "claude"
# acceptEdits keeps shell commands behind permission rules; override with config revive.claude_flags.
DEFAULT_FLAGS: List[str] = ["--permission-mode", "acceptEdits", "--disallowedTools", "Bash(git push:*)"]


def user_skills_dir(home: Optional[str] = None) -> str:
    return os.path.join(home or os.path.expanduser("~"), ".claude", "skills")


def project_skills_dir(project_root: str) -> str:
    return os.path.join(project_root, ".claude", "skills")


def command(prompt: str, flags: Optional[Sequence[str]] = None, model: Optional[str] = None,
            binary: Optional[str] = None) -> List[str]:
    cmd = [binary or BINARY, "-p", prompt]
    cmd += list(DEFAULT_FLAGS if flags is None else flags)
    if model:
        cmd += ["--model", model]
    return cmd


def subagent_hint() -> str:
    return "用 Task 工具派子 agent（subagent_type 按 skill 说明选择）"
