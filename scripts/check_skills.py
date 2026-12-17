#!/usr/bin/env python3
"""Validate skills/*/SKILL.md for both Claude Code and Copilot.

Rules (aligned with yicyang/claude-skills scripts/check_skills.py, with shorter bodies):
- frontmatter fenced by '---' lines, only keys: name, description (allowed-tools optional)
- name == directory name, kebab-case
- description >= 200 chars and contains "Use when"
- body between MIN_BODY and MAX_BODY non-empty lines; claude-skills links pinned to a 40-hex commit
"""
import os
import re
import sys

MIN_BODY, MAX_BODY = 15, 300
ALLOWED = {"name", "description", "allowed-tools"}
LINK = re.compile(r"https://github\.com/yicyang/claude-skills/blob/([^/]+)/")


def parse(path):
    text = open(path, encoding="utf-8").read()
    if not text.startswith("---\n"):
        return None, None, ["missing frontmatter fence"]
    end = text.find("\n---\n", 4)
    if end < 0:
        return None, None, ["unterminated frontmatter"]
    fm = {}
    errs = []
    for ln in text[4:end].splitlines():
        if not ln.strip():
            continue
        if ":" not in ln:
            errs.append("bad frontmatter line: %r" % ln)
            continue
        k, v = ln.split(":", 1)
        fm[k.strip()] = v.strip().strip("'\"")
    return fm, text[end + 5:], errs


def check(root):
    problems = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d, "SKILL.md")
        if not os.path.isfile(p):
            continue
        fm, body, errs = parse(p)
        problems += ["%s: %s" % (d, e) for e in errs]
        if fm is None:
            continue
        for k in fm:
            if k not in ALLOWED:
                problems.append("%s: unsupported frontmatter key %r (not portable across runtimes)" % (d, k))
        if fm.get("name") != d:
            problems.append("%s: name %r != directory" % (d, fm.get("name")))
        if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", d):
            problems.append("%s: directory is not kebab-case" % d)
        desc = fm.get("description", "")
        if len(desc) < 200:
            problems.append("%s: description too short (%d < 200)" % (d, len(desc)))
        if "use when" not in desc.lower():
            problems.append("%s: description lacks 'Use when'" % d)
        n = len([ln for ln in body.splitlines() if ln.strip()])
        if not MIN_BODY <= n <= MAX_BODY:
            problems.append("%s: body has %d non-empty lines (allowed %d-%d)" % (d, n, MIN_BODY, MAX_BODY))
        for sha in LINK.findall(body):
            if not re.fullmatch(r"[0-9a-f]{40}", sha):
                problems.append("%s: claude-skills link not pinned to a commit (%s)" % (d, sha))
    return problems


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "skills")
    probs = check(root)
    for p in probs:
        print(p)
    print("check_skills: %s (%d skills)" % ("OK" if not probs else "%d problem(s)" % len(probs),
                                           len([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])))
    sys.exit(1 if probs else 0)
