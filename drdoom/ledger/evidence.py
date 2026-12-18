"""Engagement evidence collected from unit logs (judged later by judge.gates.engage)."""
from __future__ import annotations

import re
from typing import Any, Dict, List


def observe(text: str, patterns: List[str]) -> Dict[str, int]:
    """Count matches of each evidence regex in a log or kernel-name listing."""
    return {p: len(re.findall(p, text, flags=re.M)) for p in patterns}


def unit_evidence(output: str, declares: List[Dict[str, Any]], patterns: List[str]) -> Dict[str, Any]:
    vals: Dict[str, Any] = {}
    for d in declares:
        vals.update(d.get("values") or {})
    return {"declared": bool(declares), "paths": [d.get("path") for d in declares],
            "observed": observe(output, patterns), "values": vals}
