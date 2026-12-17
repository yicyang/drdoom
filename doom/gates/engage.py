"""Engagement gate: declared (DD_ENGAGE) < observed (tool-collected evidence) < value."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from . import result

LEVELS = ("declared", "observed", "value")


def observe(text: str, patterns: List[str]) -> Dict[str, int]:
    """Count matches of each evidence regex in a log or kernel-name listing."""
    return {p: len(re.findall(p, text, flags=re.M)) for p in patterns}


def evaluate(units: List[Dict[str, Any]], ref: str, cand: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    ecfg = cfg.get("gates", {}).get("engage", {})
    need = ecfg.get("level", "observed")
    patterns = ecfg.get("log_patterns") or []
    expect_values = ecfg.get("values") or {}
    cand_units = [u for u in units if u["arm"] == cand and u.get("status") == "ok"]
    ref_units = [u for u in units if u["arm"] == ref and u.get("status") == "ok"]
    if not cand_units:
        return result("engage", "unvalidated", {"reason": "no ok candidate units"})
    declared = all((u.get("engage") or {}).get("declared") for u in cand_units)
    detail: Dict[str, Any] = {"required": need, "declared": declared}
    if need == "declared":
        return result("engage", "pass" if declared else "fail", detail)
    if not patterns:
        return result("engage", "unvalidated", dict(detail, reason="no evidence patterns configured "
                                                    "(gates.engage.log_patterns)"))
    cand_hits = [sum((u.get("engage") or {}).get("observed", {}).values()) for u in cand_units]
    ref_hits = [sum((u.get("engage") or {}).get("observed", {}).values()) for u in ref_units]
    detail.update(cand_hits=cand_hits, ref_hits=ref_hits)
    if min(cand_hits) == 0:
        return result("engage", "fail", dict(detail, reason="not_engaged: evidence missing in some "
                                             "candidate units"))
    if ecfg.get("absent_in_ref", True) and ref_hits and max(ref_hits) > 0:
        return result("engage", "fail", dict(detail, reason="evidence also present in reference arm; "
                                             "patterns do not discriminate"))
    if declared is False and any((u.get("engage") or {}).get("declared_expected") for u in cand_units):
        return result("engage", "fail", dict(detail, reason="declared path missing"))
    if need == "value":
        mism = []
        for u in cand_units:
            got = (u.get("engage") or {}).get("values") or {}
            for k, v in expect_values.items():
                if str(got.get(k)) != str(v):
                    mism.append({"unit": u.get("block"), "key": k, "want": v, "got": got.get(k)})
        if not expect_values:
            return result("engage", "unvalidated", dict(detail, reason="value-level required but no "
                                                        "gates.engage.values configured"))
        if mism:
            return result("engage", "fail", dict(detail, reason="value mismatch", mismatches=mism[:10]))
    return result("engage", "pass", detail)


def unit_evidence(output: str, declares: List[Dict[str, Any]], patterns: List[str]) -> Dict[str, Any]:
    vals: Dict[str, Any] = {}
    for d in declares:
        vals.update(d.get("values") or {})
    return {"declared": bool(declares), "paths": [d.get("path") for d in declares],
            "observed": observe(output, patterns), "values": vals}
