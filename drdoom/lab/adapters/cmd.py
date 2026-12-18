"""Command adapter: one bench process = one unit (kernel / layer / step levels).

A bench script may also start and stop a server itself; then one invocation is one serving
lifecycle (``serving.lifecycle = external``) and the same verification algorithm applies.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from drdoom import util
from drdoom.lab import gitops, machine, runner
from drdoom.ledger import evidence as engage_gate
from drdoom.ledger import protocol

DEFAULT_JIT_PATTERNS = [
    r"(?i)\bstart(ing)? build\b",
    r"(?i)\bcompiling\b.*\b(kernel|module)\b",
    r"(?i)\btriton\b.*\bcompil",
    r"(?i)\bflydsl\b.*\bcompil",
    r"(?i)\bjit\b.*\bbuild",
]


def substitute(cmd: str, arm: Dict[str, Any]) -> str:
    repos = arm.get("repos", {})
    first = next(iter(repos.values()), "")

    def rep(m: "re.Match[str]") -> str:
        name = m.group(1)
        return repos.get(name, m.group(0)) if name else first

    return re.sub(r"\{wt(?::([A-Za-z0-9._-]+))?\}", rep, cmd)


def arm_env(task, arm: Dict[str, Any], seed: int, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env: Dict[str, str] = {}
    env.update({k: str(v) for k, v in task.cfg.get("env", {}).items()})
    env.update(arm.get("env") or {})
    env.update(extra or {})
    env["DRDOOM_SEED"] = str(seed)
    env["DRDOOM_ARM"] = arm.get("label", "")
    env["DRDOOM_TASK"] = task.id
    for name, path in (arm.get("repos") or {}).items():
        env["DRDOOM_WT_" + re.sub(r"[^A-Za-z0-9]", "_", name).upper()] = path
    cache = arm.get("cache_dir")
    if cache:
        os.makedirs(cache, exist_ok=True)
        for var, sub in (("TMPDIR", "tmp"), ("TRITON_CACHE_DIR", "triton"),
                         ("FLYDSL_RUNTIME_CACHE_DIR", "flydsl"), ("FLYDSL_DUMP_DIR", "flydsl-dump"),
                         ("FLYDSL_AUTOTUNE_CACHE_DIR", "flydsl-autotune"),
                         ("PYTHONPYCACHEPREFIX", "pycache")):
            env.setdefault(var, os.path.join(cache, sub))
            os.makedirs(env[var], exist_ok=True)
    return runner.build_env(extra=env)


def repo_states(arm: Dict[str, Any], allow: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
    out = {}
    for name, path in (arm.get("repos") or {}).items():
        if gitops.is_repo(path):
            out[name] = {"head": gitops.rev(path), "dirty": gitops.dirty_files(path, (allow or {}).get(name))}
        else:
            out[name] = {"head": None, "dirty": []}
    return out


def unit(task, arm: Dict[str, Any], seed: int, cmd: str, *, timeout_s: float,
         lease_env: Optional[Dict[str, str]] = None, gpus: Optional[List[int]] = None,
         neighbors: Optional[List[int]] = None, ref_clock: Optional[Dict[int, float]] = None,
         required: Optional[List[str]] = None, telemetry: bool = True,
         snap_fn=None, lane: Optional[str] = None) -> Dict[str, Any]:
    cfg = task.cfg
    env = arm_env(task, arm, seed, lease_env)
    cmd = substitute(cmd, arm)
    cwd = next(iter((arm.get("repos") or {}).values()), None)
    before = repo_states(arm)
    runner.purge_pycache(list((arm.get("repos") or {}).values()))
    sampler = None
    if telemetry and gpus:
        sampler = machine.Sampler(task.path("telemetry", "%s.jsonl" % runner.new_run_id("t")),
                                  interval_s=1.0, snap_fn=snap_fn).start()
    res = runner.record_run(task, cmd, cwd, env, timeout_s, lane=lane, tag="unit", log_event=False)
    samples = sampler.stop() if sampler else []
    after = repo_states(arm)
    parsed = protocol.parse(res.output)
    values, perr = protocol.unit_values(parsed, cfg["metric"]["name"], cfg["metric"]["rank_agg"], required)
    u: Dict[str, Any] = {"status": "ok", "values": values, "run_id": getattr(res, "run_id", None),
                         "duration_s": round(res.duration_s, 3), "artifact": arm.get("identity"),
                         "evidence": {"log": util.sha256_file(res.log)}}
    if sampler:
        u["evidence"]["telemetry"] = util.sha256_file(sampler.path)
        clk = machine.clock_reference(samples, gpus or [])
        u["clock"] = {str(i): v for i, v in clk.items()}
    patterns = cfg["gates"]["engage"].get("log_patterns") or []
    u["engage"] = engage_gate.unit_evidence(res.output, parsed.engages, patterns)
    u["refs"] = {r["impl"]: r["value"] for r in parsed.refs if "impl" in r}
    u["work"] = protocol.unit_work(parsed)
    u["intensity"] = protocol.unit_intensity(parsed, cfg["metric"]["name"])
    reasons: List[str] = []
    if res.timed_out:
        return dict(u, status="error", void_reason="timeout after %ss" % timeout_s)
    if res.rc != 0:
        return dict(u, status="error", void_reason="bench exit code %s" % res.rc)
    if perr:
        reasons.append("protocol_error: " + "; ".join(perr[:3]))
    if not values:
        reasons.append("protocol_error: no DD_METRIC values")
    jit = [p for p in (cfg.get("verify", {}).get("jit_patterns") or DEFAULT_JIT_PATTERNS)
           if re.search(p, res.output)]
    if jit:
        reasons.append("jit_in_window: %s" % jit[0])
    for name in after:
        if after[name]["dirty"]:
            reasons.append("dirty_run: %s has uncommitted changes %s" % (name, after[name]["dirty"][:3]))
        if before.get(name, {}).get("head") != after[name]["head"]:
            reasons.append("source_changed: %s HEAD moved during run" % name)
    if sampler:
        reasons.extend(machine.contamination(samples, gpus or [], neighbors or [], cfg["gpu"], ref_clock))
    if reasons:
        u.update(status="void", void_reason=reasons[0], void_reasons=reasons)
    return u
