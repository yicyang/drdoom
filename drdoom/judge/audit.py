"""Audit: verify the event hash chain and recompute every verdict from raw unit data and logs."""
from __future__ import annotations

import copy
import os
from typing import Any, Dict, List, Tuple

from drdoom import util
from drdoom.judge import verify
from drdoom.ledger import protocol


def _config_at(task, evs: List[Dict[str, Any]], seq: int) -> Dict[str, Any]:
    """The task configuration when event ``seq`` was written: today's, with later `doom set` changes undone."""
    cfg = copy.deepcopy(task.cfg)
    for e in reversed(evs):
        if e["seq"] <= seq:
            break
        if e["kind"] == "set" and e["data"].get("key"):
            util.set_path(cfg, e["data"]["key"], e["data"].get("old"))
    return cfg


def audit(task) -> Tuple[bool, List[str]]:
    ok, problems = task.events.audit()
    problems = list(problems)
    evs = task.events.read()
    units_by_vid: Dict[str, List[Dict[str, Any]]] = {}
    for e in evs:
        if e["kind"] == "unit":
            d = dict(e["data"], t=e["ts"])
            units_by_vid.setdefault(d.get("verify_id"), []).append(d)
            rid = d.get("run_id")
            if rid:
                meta = util.read_json(task.path("runs", rid, "meta.json"), None)
                log = task.path("runs", rid, "stdout.log")
                if meta and "lifecycle" in meta:
                    # drdoom-managed serving unit: verify the server log hash recorded as evidence
                    srv = sorted(f for f in os.listdir(task.path("runs", rid)) if f.startswith("server-")
                                 and f.endswith(".log"))
                    want = (d.get("evidence") or {}).get("server_log")
                    if not srv:
                        problems.append("serving unit %s: server log missing (evidence_pruned?)" % rid)
                    elif want and util.sha256_file(task.path("runs", rid, srv[-1])) != want:
                        problems.append("serving unit %s: server log hash mismatch (raw log edited)" % rid)
                    continue
                if not meta or not os.path.exists(log):
                    problems.append("unit %s/%s: raw log missing (evidence_pruned?)" % (d.get("verify_id"), rid))
                    continue
                h = util.sha256_file(log)
                if (d.get("evidence") or {}).get("log") not in (None, h):
                    problems.append("run %s: log hash mismatch (raw log edited)" % rid)
                if d.get("status") == "ok":
                    parsed = protocol.parse(util.read_text(log))
                    vals, _ = protocol.unit_values(parsed, task.cfg["metric"]["name"], task.cfg["metric"]["rank_agg"])
                    for k, v in (d.get("values") or {}).items():
                        if k not in vals or abs(vals[k] - v) > 1e-9 * max(1.0, abs(v)):
                            problems.append("run %s: value %s=%s not reproducible from raw log (%s)" % (
                                rid, k, v, vals.get(k)))
    for e in evs:
        if e["kind"] != "verify":
            continue
        d = e["data"]
        units = list(units_by_vid.get(d.get("units_from") or d.get("verify_id"), []))
        for pv in d.get("pooled_from") or []:
            for u in units_by_vid.get(pv, []):
                units.append(dict(u, block=(pv, u["block"])))
        ref, cand = ("F", "C") if d.get("kind") == "cum" else ("P", "C")
        if not units:
            problems.append("verify %s: no unit records" % d.get("verify_id"))
            continue
        cfg = d.get("settings") or _config_at(task, evs, e["seq"])
        max_noise = cfg["max_noise"] if "settings" in d else cfg["serving"]["max_noise"] \
            if cfg["metric"]["level"] == "serving" else cfg["verify"]["max_noise"]
        primary = [k for k in (d.get("per_case") or {}) if (d["per_case"][k] or {}).get("primary")] or None
        re_ = verify.decide(units, ref, cand, cfg, primary=primary, max_noise=max_noise)
        if re_.get("verdict") != d.get("verdict") and d.get("verdict") != "void":
            problems.append("verify %s: recomputed verdict %s != recorded %s" % (
                d.get("verify_id"), re_.get("verdict"), d.get("verdict")))
        if d.get("r") is not None and re_.get("r") is not None and abs(re_["r"] - d["r"]) > 1e-9:
            problems.append("verify %s: recomputed r %.6f != recorded %.6f" % (d.get("verify_id"), re_["r"], d["r"]))
    for e in evs:
        if e["kind"] == "ms.close" and e["data"].get("verify_id"):
            vid = e["data"]["verify_id"]
            v = next((x for x in evs if x["kind"] == "verify" and x["data"].get("verify_id") == vid
                      and x["data"].get("kind") == "inc"), None)
            if not v:
                problems.append("M%d: closing verify %s missing" % (e["data"]["n"], vid))
            elif v["data"].get("verdict") != "accepted":
                problems.append("M%d closed with verdict %s" % (e["data"]["n"], v["data"].get("verdict")))
            elif abs((v["data"].get("r") or 0) - (e["data"].get("measured_inc") or 0)) > 1e-9:
                problems.append("M%d: card number differs from verify record" % e["data"]["n"])
    return (not problems), problems
