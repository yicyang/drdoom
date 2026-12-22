"""Campaign: the conductor that walks one task through recon -> lab -> judge -> ship (freeze, lanes, try,
milestone plan/prep/close/push; prompt v2 §2.1, §5, §6.4)."""
from __future__ import annotations

import os
import re
import shutil
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from drdoom import util
from drdoom.judge import suspicion, verify
from drdoom.judge.gates import blocking as gates_blocking
from drdoom.judge.gates import correctness as g_correct
from drdoom.judge.gates import engage as g_engage
from drdoom.judge.gates import parity as g_parity
from drdoom.judge.gates import result as g_result
from drdoom.judge.gates import review as g_review
from drdoom.judge.gates import work as g_work
from drdoom.lab import arms as arms_mod
from drdoom.lab import gitops, lease, machine, runner
from drdoom.lab.adapters import cmd as cmd_adapter
from drdoom.ledger import guard, protocol, schema
from drdoom.ledger.core import CheckFailed, DrDoomError, Refused

# --------------------------------------------------------------------------- helpers


def _telemetry_enabled(task) -> bool:
    return task.cfg["gpu"]["count"] > 0 and os.environ.get("DRDOOM_NO_TELEMETRY") != "1"


def _with_lease(task, fn: Callable[[Optional[lease.Lease]], Any], exclusive: bool = True,
                machine_exclusive: bool = False) -> Any:
    n = task.cfg["gpu"]["count"]
    if n <= 0 and not machine_exclusive:
        return fn(None)
    explicit = task.cfg["gpu"].get("ids") or None
    with lease.acquire(n, exclusive=exclusive, machine_exclusive=machine_exclusive, gpus=explicit,
                       gpu_cfg=task.cfg["gpu"], owner=task.id) as ls:
        return fn(ls)


def _neighbors(indices: List[int]) -> List[int]:
    if not indices:
        return []
    snap = machine.snapshot(with_procs=False)
    return [g["index"] for g in snap.get("gpus", []) if g["index"] not in indices]


def frozen(task) -> Dict[str, Any]:
    ev = task.events.last("freeze")
    if not ev:
        raise Refused("task is not frozen yet (doom freeze)")
    return ev["data"]


def oracle_hashes(task, commits: Dict[str, str]) -> Dict[str, Dict[str, Optional[str]]]:
    out: Dict[str, Dict[str, Optional[str]]] = {}
    for r in task.cfg["repos"]:
        prot = r["scope"]["protect"]
        if not prot:
            continue
        out[r["name"]] = {p: gitops.blob_hash_at(r["path"], commits[r["name"]], p) for p in prot}
    return out


def check_oracle(task, commits: Dict[str, str]) -> List[str]:
    fr = frozen(task)
    now = oracle_hashes(task, commits)
    bad = []
    for repo, files in fr.get("oracle", {}).items():
        for p, h in files.items():
            if now.get(repo, {}).get(p) != h:
                bad.append("%s:%s" % (repo, p))
    return bad


_PATH_TOKEN = re.compile(r"""(?<![\w{}])(/[^\s'";|&<>(){}]+)""")


def command_files(cfg: Dict[str, Any], commands: Sequence[str] = ("bench", "bench_quick", "canary", "setup")
                  ) -> Dict[str, Optional[str]]:
    """sha256 of the files the given commands name by absolute path (scripts outside the target
    repos are not covered by the oracle hashes)."""
    out: Dict[str, Optional[str]] = {}
    for k in commands:
        for p in _PATH_TOKEN.findall(cfg["commands"].get(k) or ""):
            # interpreters and tools (executables under bin/) belong to the environment fingerprint
            if os.path.isfile(p) and not (os.access(p, os.X_OK) and "/bin/" in p):
                out[p] = util.sha256_file(p)
    return out


def check_contract(task) -> None:
    fr = frozen(task)
    if fr["contract_hash"] != schema.contract_hash(task.cfg):
        raise Refused("measurement contract changed since freeze (contract hash %s != %s); re-freeze "
                      "with `doom freeze --refreeze`" % (schema.contract_hash(task.cfg), fr["contract_hash"]))
    if "command_files" in fr:
        now = command_files(task.cfg)
        changed = sorted(p for p in set(fr["command_files"]) | set(now) if fr["command_files"].get(p) != now.get(p))
        if changed:
            raise Refused("measurement files changed since freeze: %s; re-freeze with `doom freeze --refreeze`"
                          % ", ".join(changed))


def rules_state(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """What decides whether a candidate passes: thresholds, required gates, and the checking scripts."""
    return {"values": schema.rules_view(cfg), "files": command_files(cfg, ("correctness", "parity", "accuracy"))}


def check_rules(task) -> None:
    """Acceptance rules are frozen with the baseline. Changing them keeps the measurements valid, but the new
    rules apply only after the user approved exactly them. Freezes made before this check carry no rules."""
    base = frozen(task).get("rules")
    now = rules_state(task.cfg)
    h = util.hash_obj(now)
    if not base or h == util.hash_obj(base):
        return
    ask = task.events.last("brief", pred=lambda e: e["data"].get("gate") == "rules" and e["data"].get("rules_hash") == h)
    if ask and guard.approved(task, "rules", ask["seq"]):
        return
    if ask and guard.rejected(task, "rules", ask["seq"]):
        raise Refused("the user rejected these acceptance rules; restore the frozen ones with doom set")
    diff = ["%s：%s → %s" % (k, base[part].get(k), now[part].get(k)) for part in ("values", "files")
            for k in sorted(set(base[part]) | set(now[part])) if base[part].get(k) != now[part].get(k)]
    guard.ask_once(task, "rules", "冻结后验收规则有改动，需要你批准：" + "；".join(diff), rules_hash=h)
    raise Refused("acceptance rules changed since freeze and need the user's approval (gate rules): %s"
                  % "; ".join(diff))


def milestones(task) -> List[Dict[str, Any]]:
    closed: Dict[int, Dict[str, Any]] = {}
    for e in task.events.read():
        d = e["data"]
        if e["kind"] == "ms.close":
            closed[d["n"]] = d
        elif e["kind"] == "ms.revoke":
            closed.pop(d["n"], None)
    return [closed[k] for k in sorted(closed)]


def latest_commits(task) -> Dict[str, str]:
    ms = milestones(task)
    if ms:
        return dict(ms[-1]["commits"])
    return dict(frozen(task)["baseline"])


def _vdir(task, vid: str) -> str:
    d = task.mkdir("wt", "_v", vid)
    owner = os.path.join(d, ".owner")
    if not os.path.exists(owner):
        util.write_text(owner, "%d\n" % os.getpid())
    return d


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


STALE_ARM_GRACE_S = 120


def prune_stale_arms(task) -> List[str]:
    """Remove verification worktrees left behind by a doom process that was killed before its
    cleanup ran (``wt/_v/<id>`` whose recorded owner is gone). Returns the removed ids."""
    root = task.path("wt", "_v")
    removed = []
    if not os.path.isdir(root):
        return removed
    for vid in sorted(os.listdir(root)):
        d = os.path.join(root, vid)
        try:
            pid = int(util.read_text(os.path.join(d, ".owner")).strip() or "0")
        except (OSError, ValueError):
            pid = 0
        if pid and _pid_alive(pid):
            continue
        if not pid and time.time() - os.path.getmtime(d) < STALE_ARM_GRACE_S:
            continue  # being created by another doom process right now
        for label in os.listdir(d) if os.path.isdir(d) else []:
            for r in task.cfg["repos"]:
                p = os.path.join(d, label, r["name"])
                if r["role"] == "target" and os.path.isdir(p):
                    gitops.worktree_remove(r["path"], p)
        shutil.rmtree(d, ignore_errors=True)
        removed.append(vid)
    if removed:
        task.events.append("cleanup", {"stale_arms": removed})
    return removed


def _dep_paths(task) -> Dict[str, str]:
    return {r["name"]: r["path"] for r in task.cfg["repos"] if r["role"] != "target"}


def run_setup(task, repos: Dict[str, str], lane: Optional[str] = None) -> None:
    """Run ``commands.setup`` once per fresh worktree set (arm or lane), e.g. to restore ignored build
    artifacts that a clean checkout lacks. ``{wt:<repo>}`` / ``$DRDOOM_WT_<REPO>`` name the worktrees."""
    cmd = task.cfg["commands"].get("setup")
    if not cmd:
        return
    arm = {"repos": repos}
    env = runner.build_env(extra={"DRDOOM_WT_" + re.sub(r"[^A-Za-z0-9]", "_", n).upper(): p
                                  for n, p in repos.items()})
    res = runner.record_run(task, cmd_adapter.substitute(cmd, arm), next(iter(repos.values()), None), env,
                            task.cfg["budget"]["timeout_s"], lane=lane, tag="setup")
    if res.rc != 0 or res.timed_out:
        raise CheckFailed("commands.setup failed (rc=%s, log %s): %s" % (res.rc, res.log, res.output[-300:]))


def build_arm(task, label: str, commits: Dict[str, str], vid: str, env: Optional[Dict[str, str]] = None,
              lane: Optional[str] = None) -> Dict[str, Any]:
    """Clean detached worktrees at the given commits for all target repos; deps use their path."""
    repos: Dict[str, str] = {}
    for r in task.cfg["repos"]:
        if r["role"] == "target":
            p = os.path.join(_vdir(task, vid), label, r["name"])
            gitops.worktree_add(r["path"], p, None, commits[r["name"]], r.get("submodules", "auto"))
            repos[r["name"]] = p
        else:
            repos[r["name"]] = r["path"]
    try:
        run_setup(task, repos, lane=lane)
    except Exception:
        for r in task.cfg["repos"]:
            if r["role"] == "target":
                gitops.worktree_remove(r["path"], repos[r["name"]])
        raise
    arm_env = dict(env or {})
    arm = {"label": label, "repos": repos, "commits": dict(commits), "env": arm_env,
           "file_hashes": arms_mod.env_files(arm_env),
           "cache_dir": task.path("cache", lane or "_verify", label)}
    declared = sorted(set(task.cfg.get("env", {})) | set(arm_env))
    arm["identity"] = arms_mod.identity(arm, declared)
    return arm


def cleanup_arms(task, vid: str, arms: List[Dict[str, Any]]) -> None:
    for arm in arms:
        for r in task.cfg["repos"]:
            if r["role"] == "target" and r["name"] in arm["repos"]:
                gitops.worktree_remove(r["path"], arm["repos"][r["name"]])
    shutil.rmtree(task.path("wt", "_v", vid), ignore_errors=True)


def _unit_fn(task, arms_by_label: Dict[str, Dict[str, Any]], required: Optional[List[str]],
             ref_clock: Optional[Dict[int, float]] = None, lane: Optional[str] = None,
             snap_fn=None):
    cfg = task.cfg
    level = cfg["metric"]["level"]
    serving_managed = level == "serving" and cfg["serving"].get("lifecycle", "drdoom") in ("drdoom", "doom")

    def fn(label: str, block: int, seed: int) -> Dict[str, Any]:
        arm = arms_by_label[label]

        def inner(ls: Optional[lease.Lease]) -> Dict[str, Any]:
            idx = ls.indices if ls else []
            lenv = ls.env(cfg["gpu"].get("env", "HIP_VISIBLE_DEVICES")) if ls else {}
            if ls and not ls.telemetry_ok and _telemetry_enabled(task):
                return {"status": "void", "void_reason": "telemetry_unknown", "values": {}}
            ref_idx = None
            if ref_clock and ls:
                # freeze stores clocks by physical GPU identity; map to this lease's visible indices
                ref_idx = {i: ref_clock[p] for i, p in zip(ls.indices, ls.phys) if p in ref_clock}
            if serving_managed:
                from drdoom.lab.adapters.serving import run_serving_unit  # type: ignore

                return run_serving_unit(task, arm, seed, lease_env=lenv, gpus=idx, required=required)
            return cmd_adapter.unit(task, arm, seed, cfg["commands"]["bench"],
                                    timeout_s=cfg["budget"]["timeout_s"], lease_env=lenv, gpus=idx,
                                    neighbors=_neighbors(idx) if (idx and cfg["gpu"].get("neighbors_idle")) else [],
                                    ref_clock=ref_idx, required=required,
                                    telemetry=_telemetry_enabled(task), snap_fn=snap_fn, lane=lane)

        def inner_phys(ls: Optional[lease.Lease]) -> Dict[str, Any]:
            u = inner(ls)
            if ls:
                u["gpus"] = list(ls.indices)
            if ls and u.get("clock"):
                u["clock_phys"] = {p: u["clock"].get(str(i)) for i, p in zip(ls.indices, ls.phys)
                                   if u["clock"].get(str(i))}
            return u

        return _with_lease(task, inner_phys)

    return fn


# --------------------------------------------------------------------------- freeze


def freeze(task, refreeze: bool = False, units: Optional[int] = None) -> Dict[str, Any]:
    if task.events.last("freeze") and not refreeze:
        raise Refused("already frozen; use --refreeze (re-freezing is recorded and invalidates baselines)")
    if refreeze and task.events.last("freeze"):
        check_rules(task)
    cfg = task.cfg
    if not cfg["commands"]["bench"]:
        raise DrDoomError("commands.bench is required before freeze")
    baseline: Dict[str, str] = {}
    for r in cfg["repos"]:
        if not gitops.is_repo(r["path"]):
            raise DrDoomError("repo %s is not a git repository: %s" % (r["name"], r["path"]))
        dirty = gitops.dirty_files(r["path"])
        if r["role"] == "dep" and dirty:
            raise Refused("dep repo %s has local changes: %s" % (r["name"], dirty[:5]))
        baseline[r["name"]] = gitops.rev(r["path"], r["base"] or "HEAD")
    prune_stale_arms(task)
    vid = "freeze-" + runner.new_run_id("f")
    arm = build_arm(task, "F", {k: v for k, v in baseline.items()}, vid)
    n = units or cfg["freeze"]["units"]
    try:
        fn = _unit_fn(task, {"F": arm}, None)
        us = []
        err_retries = int(cfg["verify"].get("max_error_retries", 1))
        consecutive_err = 0
        i = 0
        while i < n:
            u = fn("F", i + 1, 1000 + i)
            u.update(arm="F", block=i + 1, verify_id=vid, t=util.now_ts())
            task.events.append("unit", {k: u.get(k) for k in ("verify_id", "arm", "block", "status",
                                                              "void_reason", "values", "duration_s",
                                                              "run_id", "evidence", "refs", "clock_phys")})
            if u["status"] == "error":
                # retry a one-off failure in place; the same failure twice in a row is real
                consecutive_err += 1
                if consecutive_err > err_retries:
                    raise CheckFailed("baseline bench failed %d times in a row during freeze: %s"
                                      % (consecutive_err, u.get("void_reason")))
                continue
            consecutive_err = 0
            us.append(u)
            i += 1
        ok = [u for u in us if u["status"] == "ok"]
        if len(ok) < 2:
            raise CheckFailed("freeze needs >= 2 clean units, got %d (void: %s)" % (
                len(ok), [u.get("void_reason") for u in us if u["status"] != "ok"]))
        keys = sorted(set.intersection(*[set(u["values"]) for u in ok]))
        values = {k: util.median([u["values"][k] for u in ok]) for k in keys}
        noise = util.median([verify.half_range([u["values"][k] for u in ok]) or 0.0 for k in keys]) or 0.0
        canary = util.median([u.get("refs", {}).get("canary") for u in ok if u.get("refs", {}).get("canary")])
        ref_clock: Dict[str, float] = {}
        for u in ok:
            for phys, mhz in (u.get("clock_phys") or {}).items():
                ref_clock.setdefault(phys, [])
                ref_clock[phys].append(mhz)
        ref_clock = {p: util.median(v) for p, v in ref_clock.items()}
        durations = [u.get("duration_s") for u in ok if u.get("duration_s")]
    finally:
        cleanup_arms(task, vid, [arm])
    env_report = util.read_json(task.path("env_report.json"), {}) or {}
    data = {
        "baseline": baseline,
        "contract_hash": schema.contract_hash(cfg),
        "command_files": command_files(cfg),
        "rules": rules_state(cfg),
        "oracle": oracle_hashes(task, baseline),
        "invariant_hash": env_report.get("fingerprint_hash"),
        "noise_floor": noise,
        "units": len(ok),
        "values": values,
        "required_keys": keys,
        "canary": canary,
        "unit_s": util.median(durations),
        "ref_clock": ref_clock,
        "refreeze": refreeze,
        "verify_id": vid,
    }
    task.events.append("freeze", data)
    if task.state() in ("spec", "preflight"):
        task.advance("freeze", "frozen", force=task.state() == "spec" and task.kind != "kernel")
    return data


# --------------------------------------------------------------------------- lanes


def lane_path(task, lane: str) -> str:
    return task.path("lanes", "%s.json" % util.slug(lane))


def lane_info(task, lane: str) -> Dict[str, Any]:
    d = util.read_json(lane_path(task, lane), None)
    if not d:
        raise DrDoomError("no such lane %r (doom lane new)" % lane)
    return d


def lane_new(task, lane: str, repos: Optional[List[str]] = None, env: Optional[Dict[str, str]] = None,
             allowed_env: Optional[List[str]] = None, base: str = "latest",
             engage: Optional[List[str]] = None) -> Dict[str, Any]:
    frozen(task)
    if os.path.exists(lane_path(task, lane)):
        raise DrDoomError("lane %s exists" % lane)
    commits = latest_commits(task) if base == "latest" else dict(frozen(task)["baseline"])
    targets = [r for r in task.target_repos() if not repos or r["name"] in repos]
    wts = {}
    for r in targets:
        p = task.path("wt", util.slug(lane), r["name"])
        gitops.worktree_add(r["path"], p, "drdoom/%s/%s" % (task.id, util.slug(lane)), commits[r["name"]],
                           r.get("submodules", "auto"))
        gitops.ensure_identity(p)
        wts[r["name"]] = p
    run_setup(task, dict(_dep_paths(task), **wts), lane=lane)
    info = {"lane": lane, "repos": wts, "base": {k: commits[k] for k in wts}, "env": env or {},
            "allowed": {"repos": list(wts), "env": sorted(set(allowed_env or []) | set((env or {}).keys()))},
            "engage": engage or [],
            "cache": task.path("cache", util.slug(lane)), "created": util.now_iso()}
    util.write_json(lane_path(task, lane), info)
    task.events.append("lane.new", info, lane=lane)
    return info


def lane_set(task, lane: str, env: Optional[Dict[str, str]] = None, allowed_env: Optional[List[str]] = None,
             engage: Optional[List[str]] = None) -> Dict[str, Any]:
    info = lane_info(task, lane)
    if engage is not None:
        info["engage"] = list(engage)
    if env is not None:
        info["env"].update(env)
    if allowed_env:
        info["allowed"]["env"] = sorted(set(info["allowed"]["env"]) | set(allowed_env))
    info["allowed"]["env"] = sorted(set(info["allowed"]["env"]) | set(info["env"]))
    util.write_json(lane_path(task, lane), info)
    task.events.append("lane.set", {"lane": lane, "env": info["env"], "engage": info.get("engage", [])}, lane=lane)
    return info


def lanes(task) -> List[Dict[str, Any]]:
    d = task.path("lanes")
    return [util.read_json(os.path.join(d, f), {}) for f in sorted(os.listdir(d)) if f.endswith(".json")] \
        if os.path.isdir(d) else []


def lane_commits(task, lane: str) -> Dict[str, str]:
    info = lane_info(task, lane)
    commits = latest_commits(task)
    for name, wt in info["repos"].items():
        commits[name] = gitops.rev(wt)
    return commits


# --------------------------------------------------------------------------- try (self-test)


def _apply_lane_engage(task, info: Dict[str, Any]) -> None:
    if info.get("engage"):
        # lane-specific engagement evidence (in memory only; task.json is not rewritten)
        task.cfg["gates"]["engage"]["log_patterns"] = list(info["engage"])


def try_(task, lane: str, idea: str, expect: Optional[float], no_bench: bool = False,
         quick: bool = False) -> Dict[str, Any]:
    guard.require_can_try(task, lane)
    fr = frozen(task)
    check_contract(task)
    info = lane_info(task, lane)
    _apply_lane_engage(task, info)
    commits = {}
    with util.file_lock(task.path("lanes", ".%s.lock" % util.slug(lane)), blocking=False) as fd:
        if fd is None:
            raise Refused("another try/prep is running on lane %s" % lane)
        for r in task.target_repos():
            if r["name"] in info["repos"]:
                commits[r["name"]] = gitops.snapshot(info["repos"][r["name"]], "[doom try] %s" % idea[:60],
                                                     r["scope"]["allow"])
        bad = check_oracle(task, dict(latest_commits(task), **commits))
        data: Dict[str, Any] = {"lane": lane, "idea": idea, "expect": expect, "commits": commits}
        if bad:
            data.update(status="refused", reason="oracle_modified", files=bad)
            task.events.append("try", data, lane=lane)
            raise Refused("oracle_modified: protected files changed: %s" % ", ".join(bad))
        arm = {"label": "lane", "repos": {**{r["name"]: r["path"] for r in task.cfg["repos"]},
                                          **info["repos"]},
               "env": dict(info["env"]),
               "cache_dir": info["cache"]}
        corr = None
        if task.cfg["commands"]["correctness"]:
            def run_corr(ls):
                env = cmd_adapter.arm_env(task, arm, 1, ls.env() if ls else {})
                return runner.record_run(task, cmd_adapter.substitute(task.cfg["commands"]["correctness"], arm),
                                         next(iter(info["repos"].values()), None), env,
                                         task.cfg["budget"]["timeout_s"], lane=lane, tag="correctness")
            corr = _with_lease(task, run_corr, exclusive=False)
            data["correctness"] = "pass" if corr.ok else "fail"
        if corr is not None and not corr.ok:
            data["status"] = "fail"
            task.events.append("try", data, lane=lane)
            return data
        if not no_bench:
            bench = task.cfg["commands"]["bench_quick"] if quick and task.cfg["commands"]["bench_quick"] \
                else task.cfg["commands"]["bench"]
            saved = task.cfg["commands"]["bench"]
            task.cfg["commands"]["bench"] = bench
            try:
                u = _unit_fn(task, {"lane": arm}, None, lane=lane)("lane", 0, 4242)
            finally:
                task.cfg["commands"]["bench"] = saved
            data["metrics"] = u.get("values")
            pats = task.cfg["gates"]["engage"].get("log_patterns") or []
            hits = sum(((u.get("engage") or {}).get("observed") or {}).values())
            data["engage_hits"] = hits if pats else None
            if pats and not hits:
                data["engage_warning"] = ("none of the engagement patterns %s matched this lane's bench output; "
                                          "ms prep would end engage=fail/unvalidated" % pats)
            elif not pats:
                data["engage_warning"] = ("no engagement evidence pattern for this lane (doom lane set %s "
                                          "--engage <regex>)" % lane)
            data["bench"] = "bench_quick" if bench != saved else "bench"
            data["gpus"] = u.get("gpus")
            data["unit_status"] = u.get("status")
            data["void_reason"] = u.get("void_reason")
            data["run_id"] = u.get("run_id")
            if u.get("status") == "ok":
                rs = []
                for k, v in u["values"].items():
                    b = fr["values"].get(k)
                    if b and k.split("/", 1)[-1] == task.cfg["metric"]["name"]:
                        rs.append(verify.norm(v, task.cfg["metric"]["direction"]) /
                                  verify.norm(b, task.cfg["metric"]["direction"]))
                data["self_r"] = util.geomean(rs)
                if data["bench"] == "bench_quick":
                    data["warning"] = ("self_r compares bench_quick with the frozen bench; it is meaningful only "
                                       "if bench_quick measures each case the same way (a case subset)")
            data["status"] = "ok" if u.get("status") == "ok" else "fail"
        else:
            data["status"] = "ok"
        data["label"] = "self-test (unpaired; not an official number)"
        task.events.append("try", data, lane=lane)
        return data


# --------------------------------------------------------------------------- milestones


def _next_n(task) -> int:
    ms = milestones(task)
    plans = [e["data"]["n"] for e in task.events.filter("ms.plan")]
    closed = {m["n"] for m in ms}
    open_plans = [n for n in plans if n not in closed and not _dropped(task, n)]
    if open_plans:
        return max(open_plans)
    return (ms[-1]["n"] + 1) if ms else 1


def _dropped(task, n: int) -> bool:
    """The latest plan with this number was dropped, or closed and then revoked."""
    evs = [e for e in task.events.filter("ms.plan", "ms.drop", "ms.revoke") if e["data"].get("n") == n]
    return bool(evs) and evs[-1]["kind"] != "ms.plan"


def current_plan(task) -> Optional[Dict[str, Any]]:
    n = _next_n(task)
    ev = task.events.last("ms.plan", pred=lambda e: e["data"]["n"] == n)
    if ev and not _dropped(task, n) and n not in {m["n"] for m in milestones(task)}:
        return ev["data"]
    return None


def _same_step(promised: str, planned: str, min_overlap: float = 0.6) -> bool:
    """A plan keeps the promise when one text contains the other or their word / CJK-bigram
    sets overlap (|A&B| / min(|A|, |B|)) by at least ``min_overlap``: rewording is not a
    deviation, a different technique is."""
    from drdoom.recon.kb import tokens

    a, b = promised.strip(), planned.strip()
    if a in b or b in a:
        return True
    ta, tb = tokens(a), tokens(b)
    return bool(ta and tb) and len(ta & tb) / float(min(len(ta), len(tb))) >= min_overlap


def plan(task, title: str, expect: Optional[float], category: Optional[str] = None,
         lanes_: Optional[List[str]] = None, basis: str = "", ceiling: Optional[float] = None,
         bootstrap: bool = False, force: bool = False) -> Dict[str, Any]:
    frozen(task)
    if current_plan(task):
        raise Refused("milestone M%d is already planned (prep/close it or `doom ms drop`)" % _next_n(task))
    ms = milestones(task)
    if not ms and not bootstrap and (task.cfg.get("survey") or {}).get("required", True):
        from drdoom.recon import survey

        sv = survey.status(task)
        if not sv["done"]:
            raise Refused("look for a usable community implementation first (%s): doom survey "
                          "[--query <terms>], then doom note --kind survey \"<reuse / adapt / nothing usable: "
                          "why>\"; or doom survey --skip --why \"...\"" % sv["reason"])
    n = (ms[-1]["n"] + 1) if ms else (0 if bootstrap else 1)
    # dropped and revoked plans keep their number so every plan stays addressable in reports
    dropped = [e["data"]["n"] for e in task.events.filter("ms.drop", "ms.revoke")]
    if dropped:
        n = max(n, max(dropped) + 1)
    nf = frozen(task)["noise_floor"] or 0.0
    warn = []
    if expect is None and not bootstrap:
        raise DrDoomError("--expect is required (predicted relative gain, e.g. 0.08)")
    if expect is not None and expect < 2 * nf:
        warn.append("expect %.3f < 2 x noise floor %.3f: this A/B cannot answer the question; screen at "
                    "a lower level or justify with --force" % (expect, nf))
    min_imp = task.cfg["metric"].get("min_improve") or 0.0
    if expect is not None and expect < min_imp:
        warn.append("expect %.3f < metric.min_improve %.3f: even if the gain is real, the best verdict is flat"
                    % (expect, min_imp))
    if warn and not force:
        # refuse before recording, so the advised `--force` rerun is not blocked as "already planned"
        raise Refused("%s; rerun with --force and a justification in --basis" % "; ".join(warn))
    promised = ms[-1].get("next") if ms else None
    deviation = bool(promised and title.strip() and promised.strip() and not _same_step(promised, title))
    data = {"n": n, "title": title, "expect": expect, "category": category or task.cfg.get("category"),
            "lanes": lanes_ or [], "basis": basis, "ceiling": ceiling, "bootstrap": bootstrap,
            "deviation": deviation, "promised": promised, "warnings": warn}
    if not bootstrap:
        data.update(_experience(task, title, expect, data["category"], lanes_ or [], max(min_imp, 2 * nf)))
    task.events.append("ms.plan", data)
    gate_mode = task.cfg["gates"]["plan"]
    first = not ms and not bootstrap
    if (first or deviation) and gate_mode == "ask" and not guard.delegation(task):
        task.events.append("brief", {"text": "M%d 计划待批准：%s（预期 %+.1f%%%s）" % (
            n, title, (expect or 0) * 100, "；偏离上次承诺：%s" % promised if deviation else ""),
            "ask": True, "gate": "plan"})
        data["gate"] = "plan"
    if deviation:
        task.events.append("deviation", {"what": "plan differs from promised next step",
                                         "promised": promised, "planned": title})
    if task.state() in ("freeze", "triage", "learn", "report", "survey", "loop"):
        try:
            task.advance("plan", "ms.plan M%d" % n)
        except Refused:
            pass
    return data


def _experience(task, title: str, expect: Optional[float], category: Optional[str], lanes_: List[str],
                threshold: float) -> Dict[str, Any]:
    """What past tasks say about this plan: calibration of the prediction and similar failures. Advice
    recorded with the plan, so it can be scored later; never a reason to refuse one."""
    from drdoom.evolve import calibrate, history

    hist, _ = history.load()
    informed = any(e["data"].get("lane") in lanes_ and e["data"].get("status") == "ok" and e["data"].get("self_r")
                   for e in task.events.filter("try"))
    p = calibrate.prior(hist, expect, task.cfg["metric"]["level"], category, informed, threshold)
    return {"prior": p if p.get("ratio") is not None else None, "recall": history.recall(title, hist)}


def prep(task, lane: str, *, cum: Optional[bool] = None, force: bool = False,
         snap_fn=None, sleep=time.sleep) -> Dict[str, Any]:
    pl = current_plan(task)
    if not pl:
        raise Refused("no planned milestone (doom ms plan)")
    if task.stopped():
        raise Refused("task is stopped (steer --stop)")
    if guard.plan_rejected(task):
        raise Refused("the user rejected this plan; doom ms drop --why \"...\" and plan something else")
    if guard.rejected(task, "spec"):
        raise Refused("the user rejected the spec; change it and ask again")
    pend = [g for g in guard.pending_gates(task) if g["data"].get("gate") in ("plan", "spec")]
    if pend and not guard.delegation(task):
        raise Refused("plan gate not answered yet")
    check_contract(task)
    check_rules(task)
    cfg = task.cfg
    fr = frozen(task)
    info = lane_info(task, lane)
    P = latest_commits(task)
    C = dict(P)
    for name, wt in info["repos"].items():
        if gitops.dirty_files(wt):
            raise Refused("lane %s repo %s has uncommitted changes; run doom try first" % (lane, name))
        C[name] = gitops.rev(wt)
    bad = check_oracle(task, C)
    if bad:
        raise Refused("oracle_modified: %s" % ", ".join(bad))
    _apply_lane_engage(task, info)
    if not force and not cfg["gates"]["engage"].get("log_patterns") and \
            cfg["gates"]["engage"].get("level", "observed") != "declared" and \
            gates_blocking([{"gate": "engage", "result": "unvalidated"}], cfg["metric"]["level"], cfg):
        # fail before the expensive A/B instead of after it
        raise Refused("lane %s has no engagement evidence pattern, so this verification would end with "
                      "engage=unvalidated (blocking at level %s). Set one first: doom lane set %s --engage "
                      "'<regex seen only in the candidate's bench output>'; for a change inside a kernel "
                      "that keeps its name, print an ISA fingerprint (doom isa) from the bench"
                      % (lane, cfg["metric"]["level"], lane))
    # The reference arm carries the env that is already part of the last milestone.
    ms = milestones(task)
    ref_env = dict(ms[-1].get("env", {})) if ms else {}
    cand_env = dict(ref_env, **info["env"])
    prune_stale_arms(task)
    vid = "v" + runner.new_run_id("v")[1:]
    level = cfg["metric"]["level"]
    unit_s = fr.get("unit_s") or 0
    cheap = unit_s and unit_s < cfg["verify"]["cheap_unit_s"]
    if cum is None:
        cum = bool(cheap) or (len(ms) + 1) % cfg["verify"]["cum_every"] == 0
    three = bool(cheap) and bool(ms)  # F, P, C together when units are cheap and P != F
    arms_spec = {"P": (P, ref_env), "C": (C, cand_env)}
    if three:
        arms_spec["F"] = (dict(fr["baseline"]), {})
    arms: Dict[str, Dict[str, Any]] = {}
    try:
        for label, (commits, env) in arms_spec.items():
            arms[label] = build_arm(task, label, commits, vid, env=env, lane=lane)
        declared = sorted(set(info["allowed"]["env"]) | set(cand_env) | set(ref_env))
        differ = arms_mod.assert_legs_differ(arms["P"], arms["C"], declared)
        key = verify.verify_key(arms["C"]["identity"], fr["contract_hash"], "inc")
        prior = verify.prior_verdicts(task, key)
        if len(prior) >= cfg["verify"]["max_verdicts"] and not force:
            raise Refused("sampling cap: %d complete verdict(s) already exist for this candidate "
                          "(verify.max_verdicts=%d); results are pooled, do not re-roll" % (
                              len(prior), cfg["verify"]["max_verdicts"]))
        blocks = cfg["verify"]["blocks3"] if three else cfg["verify"]["blocks"]
        aa = bool(cfg["verify"].get("aa_control")) and not three
        n_units = blocks * (3 if (three or aa) else 2)
        est = verify.estimate_seconds(n_units, unit_s)
        bud_h = cfg["budget"]["max_hours"] - guard.budget(task)["hours"]
        if est and est / 3600.0 > bud_h and not force:
            raise Refused("estimated verification time %.1f h exceeds remaining budget %.1f h" % (est / 3600, bud_h))
        task.events.append("ms.prep", {"n": pl["n"], "lane": lane, "candidate": C, "verify_id": vid,
                                       "verify_ids": [vid, vid + "#cum"] if three else [vid],
                                       "key": key, "three_arm": three, "blocks": blocks, "aa_control": aa,
                                       "estimate_s": est, "differs_in": differ["differs_in"]}, lane=lane)
        gates_res: List[Dict[str, Any]] = []
        # correctness on candidate (shared lease) ------------------------------------
        ccmd = cfg["commands"]["correctness"]
        if ccmd:
            def run_corr(ls):
                env = cmd_adapter.arm_env(task, arms["C"], 7, ls.env() if ls else {})
                return runner.record_run(task, cmd_adapter.substitute(ccmd, arms["C"]),
                                         next(iter(arms["C"]["repos"].values()), None), env,
                                         cfg["budget"]["timeout_s"], lane=lane, tag="correctness")
            gates_res.append(g_correct.evaluate(_with_lease(task, run_corr, exclusive=False), ccmd))
        else:
            gates_res.append(g_correct.evaluate(None, ""))
        pcmd = cfg["commands"]["parity"]
        if level == "serving" and not pcmd and cfg["serving"].get("lifecycle", "drdoom") in ("drdoom", "doom"):
            gates_res.extend(serving_quality_gates(task, arms["P"], arms["C"], lane))
        else:
            pr = None
            if pcmd:
                def run_par(ls):
                    extra = {"DRDOOM_REF_" + k.upper().replace("-", "_"): v for k, v in arms["P"]["repos"].items()}
                    extra.update(ls.env() if ls else {})
                    env = cmd_adapter.arm_env(task, arms["C"], 7, extra)
                    return runner.record_run(task, cmd_adapter.substitute(pcmd, arms["C"]),
                                             next(iter(arms["C"]["repos"].values()), None), env,
                                             cfg["budget"]["timeout_s"], lane=lane, tag="parity")
                pr = _with_lease(task, run_par, exclusive=False)
            gates_res.append(_parity_gate(task, pr, pcmd))
        if cfg["commands"].get("accuracy"):
            gates_res.append(accuracy_gate(task, arms["C"], lane))
        # official measurement -------------------------------------------------------
        letters = {"F": "F", "P": "P", "C": "C"} if three else {"A": "P", "B": "C"}
        unit_arms = dict(arms)
        if aa:
            # A/A control: a second unit of the same reference arm in every block
            letters["R"] = verify.dup_label("P")
            unit_arms[verify.dup_label("P")] = arms["P"]
        ufn = _unit_fn(task, unit_arms, fr.get("required_keys"), ref_clock=fr.get("ref_clock") or None, lane=lane,
                       snap_fn=snap_fn)
        units = verify.run_design(task, vid, letters, blocks, ufn, cfg["verify"]["max_void_retries"],
                                  wait_s=cfg["verify"]["regime_wait_s"] if _telemetry_enabled(task) else 0,
                                  lane=lane, sleep=sleep)
        pooled = units + _prior_units(task, prior)
        max_noise = cfg["serving"]["max_noise"] if level == "serving" else cfg["verify"]["max_noise"]
        inc = verify.decide(pooled, "P", "C", cfg, primary=_primary(task), max_noise=max_noise,
                            expected_blocks=blocks)
        inc.update(verify_id=vid, key=key, kind="inc", arms=["P", "C"], design=letters, n=pl["n"],
                   pooled_from=[p["data"]["verify_id"] for p in prior], settings=verify.settings(cfg, max_noise))
        task.events.append("verify", inc, lane=lane)
        cumd = None
        if three:
            cumd = verify.decide(units, "F", "C", cfg, primary=_primary(task), max_noise=max_noise,
                                 expected_blocks=blocks)
            cumd.update(verify_id=vid + "#cum", units_from=vid, n=pl["n"],
                        key=verify.verify_key(arms["C"]["identity"], fr["contract_hash"], "cum"),
                        kind="cum", arms=["F", "C"], design=letters, measured=True,
                        settings=verify.settings(cfg, max_noise))
            task.events.append("verify", cumd, lane=lane)
        gates_res.append(g_engage.evaluate(units, "P", "C", cfg))
        gates_res.append(g_work.evaluate(units, "P", "C", cfg))
        findings = suspicions(task, units, info["repos"], P, C)
        gates_res.append(g_result("suspicion", "unvalidated" if findings else "pass", {"findings": findings}))
        why_review = []
        if g_review.needed(pl.get("expect"), inc.get("r"), cfg["verify"]["review_ratio"]):
            why_review.append("measured gain > %.1fx expected" % cfg["verify"]["review_ratio"])
        if findings:
            why_review.append("suspicious: " + ", ".join(sorted({f["kind"] for f in findings})))
        if why_review:
            gates_res.append({"gate": "review", "result": "unvalidated",
                              "detail": {"reason": "; ".join(why_review) + "; independent review required "
                                         "(doom ms review --outcome ...)", "findings": findings}})
        for g in gates_res:
            task.events.append("gate", dict(g, verify_id=vid, level=level), lane=lane)
        cfg_eff = dict(cfg, _review_triggered=any(g["gate"] == "review" for g in gates_res))
        block = gates_blocking(gates_res, level, cfg_eff)
        out = {"n": pl["n"], "verify_id": vid, "inc": inc, "cum": cumd, "gates": gates_res,
               "blocking": block, "candidate": C, "env": cand_env}
        util.write_json(task.path("milestones", "M%d" % pl["n"], "prep-%s.json" % vid), out)
        return out
    finally:
        cleanup_arms(task, vid, list(arms.values()))


def _hw_entry(task) -> Optional[Dict[str, Any]]:
    from drdoom.recon.hw import table

    rep = util.read_json(task.path("env_report.json"), {}) or {}
    name = (task.cfg.get("hw") or {}).get("gpu") or rep.get("device_name") or rep.get("gfx")
    return table.lookup(name, cu=rep.get("physical_cu_count")) if isinstance(name, str) and name else None


def suspicions(task, units: List[Dict[str, Any]], repos: Dict[str, str], P: Dict[str, str],
               C: Dict[str, str]) -> List[Dict[str, Any]]:
    """Speed-of-light violations and suspicious added lines in the candidate diff (docs/PRIOR-ART.md)."""
    from drdoom.recon.hw import table

    scfg = (task.cfg.get("gates") or {}).get("suspicion") or {}
    out = suspicion.implausible(units, "C", _hw_entry(task), float(scfg.get("sol_margin", 1.10)),
                                norm_dtype=table.norm_dtype)
    if scfg.get("scan_diff", True):
        for name, wt in repos.items():
            if P.get(name) and C.get(name) and P[name] != C[name]:
                try:
                    diff = gitops.git(wt, "diff", "--no-color", "-U1", P[name], C[name])
                except Exception:
                    continue
                for f in suspicion.scan_diff(diff, scfg.get("diff_patterns") or None):
                    out.append(dict(f, repo=name))
    return out


def serving_quality_gates(task, ref_arm: Dict[str, Any], cand_arm: Dict[str, Any],
                          lane: Optional[str] = None) -> List[Dict[str, Any]]:
    """Four-hash parity + 4-category smoke (+ gsm8k when required) on drdoom-managed servers."""
    from drdoom.judge.gates import accuracy, requirement, serving_parity
    from drdoom.lab.adapters.serving import get_adapter

    cfg = task.cfg
    s = cfg["serving"]
    outs: Dict[str, Any] = {}

    def lifecycle(arm: Dict[str, Any], label: str) -> None:
        def inner(ls):
            env = cmd_adapter.arm_env(task, arm, 11, ls.env() if ls else {})
            ad = get_adapter(s.get("framework", "sglang"))(
                {"port": s.get("port", 30000), "startup_s": s["startup_s"], "stall_s": s["stall_s"],
                 "stop_s": s["stop_s"]}, task.mkdir("runs", runner.new_run_id("q")), env=env,
                gpus=ls.indices if ls else [])
            ad.start(cmd_adapter.substitute(s["launch"], arm))
            try:
                if ad.wait_ready() != "READY":
                    outs[label] = {"error": "%s: %s" % (ad.outcome, ad.outcome_reason)}
                    return
                url = ad.base_url
                o = {"p1": serving_parity.collect(url, seed=0), "p2": serving_parity.collect(url, seed=0)}
                if label == "C":
                    o["smoke"] = accuracy.smoke(url)
                if requirement("gsm8k", "serving", cfg) == "R" or cfg["gates"]["accuracy"].get("gsm8k") is True:
                    o["gsm8k"] = accuracy.gsm8k(url, n=cfg["gates"]["accuracy"].get("gsm8k_n", 200),
                                                data_path=cfg["gates"]["accuracy"].get("gsm8k_data"))
                outs[label] = o
            finally:
                ad.stop()
        _with_lease(task, inner)

    lifecycle(ref_arm, "P")
    lifecycle(cand_arm, "C")
    res: List[Dict[str, Any]] = []
    from drdoom.judge.gates import result as gres

    if "error" in outs.get("P", {}) or "error" in outs.get("C", {}):
        err = outs.get("P", {}).get("error") or outs.get("C", {}).get("error")
        return [gres("parity", "unvalidated", {"reason": err}), gres("smoke", "unvalidated", {"reason": err})]
    par = serving_parity.parity(outs["P"]["p1"], outs["P"]["p2"], outs["C"]["p1"], outs["C"]["p2"])
    if par["result"] == "n/a":
        par.setdefault("detail", {})["na_ok"] = True
        task.cfg["gates"].setdefault("required", {})["smoke"] = True
    res.append(par)
    res.append(dict(outs["C"]["smoke"], gate="smoke"))
    if "gsm8k" in outs["C"]:
        res.append(accuracy.gate_gsm8k(outs["P"].get("gsm8k"), outs["C"]["gsm8k"],
                                       cfg["gates"]["accuracy"].get("gsm8k_tol", 0.01)))
    return res


def _primary(task) -> Optional[List[str]]:
    fr = frozen(task)
    name = task.cfg["metric"]["name"]
    keys = [k for k in fr.get("required_keys", []) if k.split("/", 1)[-1] == name]
    return keys or None


def _prior_units(task, prior: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    vids = {p["data"]["verify_id"] for p in prior}
    out = []
    for e in task.events.filter("unit"):
        d = e["data"]
        if d.get("verify_id") in vids:
            u = dict(d, t=e["ts"])
            u["block"] = (d["verify_id"], d["block"])
            # map design letters back to arm labels used by decide (P/C)
            out.append(u)
    return out


def last_prep(task, n: int) -> Optional[Dict[str, Any]]:
    d = task.path("milestones", "M%d" % n)
    if not os.path.isdir(d):
        return None
    files = sorted((os.path.getmtime(os.path.join(d, f)), f) for f in os.listdir(d) if f.startswith("prep-"))
    return util.read_json(os.path.join(d, files[-1][1])) if files else None


def _parity_gate(task, run_result: Any, pcmd: str) -> Dict[str, Any]:
    level = task.cfg["metric"]["level"]
    return g_parity.evaluate(run_result, pcmd, "step" if level == "serving" else level,
                             ((task.cfg["gates"].get("parity") or {}).get("numerics_change") or "forbid"),
                             bool(task.cfg["commands"].get("accuracy")))


def accuracy_gate(task, cand_arm: Dict[str, Any], lane: Optional[str]) -> Dict[str, Any]:
    """Task-provided accuracy command (e.g. external-lifecycle benches) on the candidate arm:
    exit 0 pass, 1 fail, anything else unvalidated."""
    from drdoom.judge.gates import result as _gres

    acmd = task.cfg["commands"]["accuracy"]

    def run_acc(ls):
        env = cmd_adapter.arm_env(task, cand_arm, 13, ls.env() if ls else {})
        return runner.record_run(task, cmd_adapter.substitute(acmd, cand_arm),
                                 next(iter(cand_arm["repos"].values()), None), env,
                                 task.cfg["budget"]["timeout_s"], lane=lane, tag="accuracy")
    ar = _with_lease(task, run_acc)
    res_ = "pass" if ar.ok else ("fail" if ar.rc == 1 else "unvalidated")
    return _gres("smoke", res_, {"rc": ar.rc, "log": ar.log, "tail": ar.output[-600:]})


def regate(task, lane: str, n: Optional[int] = None, accuracy: bool = False) -> Dict[str, Any]:
    """Re-evaluate the engagement and work-conservation gates of the last official verification
    from its recorded unit logs (hash-checked), engagement with the lane's current evidence
    patterns. No new samples: the verdict and the numbers stay as they are; only the gate results
    are re-derived. ``accuracy`` re-runs the task's accuracy command on a fresh candidate arm
    built from the verified commits (it does not depend on the A/B samples) and replaces the
    smoke gate, e.g. after a harness fix to that command's checker."""
    from drdoom.ledger import evidence as engage_gate

    pl = current_plan(task)
    n = n if n is not None else (pl or {}).get("n")
    prep_out = last_prep(task, n) if n is not None else None
    if not prep_out:
        raise Refused("no official verification to re-gate (doom ms prep first)")
    check_rules(task)
    patterns = lane_info(task, lane).get("engage") or task.cfg["gates"]["engage"].get("log_patterns") or []
    if not patterns:
        raise Refused("lane %s has no engagement evidence patterns (doom lane set %s --engage <regex>)"
                      % (lane, lane))
    vid = prep_out["verify_id"]
    units = []
    for e in task.events.filter("unit"):
        u = dict(e["data"])
        if u.get("verify_id") != vid or u.get("status") != "ok":
            continue
        log = task.path("runs", u["run_id"], "stdout.log")
        if not os.path.exists(log) or util.sha256_file(log) != (u.get("evidence") or {}).get("log"):
            raise CheckFailed("unit %s: recorded log missing or modified; cannot re-gate" % u.get("run_id"))
        text = util.read_text(log)
        parsed = protocol.parse(text)
        u["engage"] = engage_gate.unit_evidence(text, parsed.engages, patterns)
        u["work"] = protocol.unit_work(parsed)
        units.append(u)
    cfg = dict(task.cfg, gates=dict(task.cfg["gates"], engage=dict(task.cfg["gates"]["engage"],
                                                                    log_patterns=patterns)))
    level = task.cfg["metric"]["level"]
    new: Dict[str, Dict[str, Any]] = {}
    g = g_engage.evaluate(units, "P", "C", cfg)
    g["detail"] = dict(g.get("detail") or {}, regate=True, patterns=patterns, units=len(units))
    new["engage"] = g
    if any(x["gate"] == "work" for x in prep_out["gates"]):
        w = g_work.evaluate(units, "P", "C", task.cfg)
        w["detail"] = dict(w.get("detail") or {}, regate=True)
        new["work"] = w
    par = next((x for x in prep_out["gates"] if x["gate"] == "parity"), None)
    if par and not task.cfg["commands"].get("parity") and \
            (par.get("detail") or {}).get("reason") == "no parity command configured":
        p2 = _parity_gate(task, None, "")
        if p2["result"] != par["result"]:
            p2["detail"] = dict(p2.get("detail") or {}, regate=True)
            new["parity"] = p2
    if accuracy:
        if not task.cfg["commands"].get("accuracy"):
            raise Refused("task has no commands.accuracy to re-run")
        rvid = "r" + runner.new_run_id("r")[1:]
        prune_stale_arms(task)
        arm = build_arm(task, "C", prep_out["candidate"], rvid, env=prep_out.get("env") or {}, lane=lane)
        try:
            a = accuracy_gate(task, arm, lane)
        finally:
            cleanup_arms(task, rvid, [arm])
        a["detail"] = dict(a.get("detail") or {}, regate=True, commits=prep_out["candidate"])
        new["smoke"] = a
    for gname, gv in new.items():
        task.events.append("gate", dict(gv, verify_id=vid, level=level), lane=lane)
    gates_res = [new.get(x["gate"], x) for x in prep_out["gates"]]
    gates_res += [gv for gname, gv in new.items() if not any(x["gate"] == gname for x in prep_out["gates"])]
    cfg_eff = dict(task.cfg, _review_triggered=any(x["gate"] == "review" for x in gates_res))
    prep_out.update(gates=gates_res, blocking=gates_blocking(gates_res, level, cfg_eff))
    util.write_json(task.path("milestones", "M%d" % n, "prep-%s.json" % vid), prep_out)
    return prep_out


def review(task, n: int, reviewer: str, findings: str, outcome: Optional[str] = None) -> Dict[str, Any]:
    """Record a review of the latest verification of M<n>; it says nothing about later ones."""
    vid = (last_prep(task, n) or {}).get("verify_id")
    data = {"n": n, "reviewer": reviewer, "findings": findings, "outcome": outcome, "verify_id": vid}
    task.events.append("ms.review", data)
    if outcome:
        g = g_review.record(outcome, findings, reviewer)
        task.events.append("gate", dict(g, level=task.cfg["metric"]["level"], verify_id=vid))
    return data


def _prep_seq(task, prep_out: Dict[str, Any]) -> int:
    ev = task.events.last("ms.prep", pred=lambda e: e["data"].get("verify_id") == prep_out.get("verify_id"))
    return ev["seq"] if ev else -1


def _last_review(task, n: int, prep_out: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The latest review of this verification. Reviews recorded without a verify_id count if they came after it."""
    vid, seq = prep_out.get("verify_id"), _prep_seq(task, prep_out)
    ev = task.events.last("ms.review", pred=lambda e: e["data"]["n"] == n and e["data"].get("outcome") and (
        e["data"]["verify_id"] == vid if e["data"].get("verify_id") else e["seq"] > seq))
    return ev["data"] if ev else None


def review_state(task, n: int, prep_out: Dict[str, Any]) -> str:
    """ok | missing (required, not done) | rejected. A negative review blocks even if none was required."""
    rv = _last_review(task, n, prep_out)
    if rv and rv["outcome"] not in ("second-order", "confirmed"):
        return "rejected"
    return "ok" if rv or not any(g["gate"] == "review" for g in prep_out["gates"]) else "missing"


def close(task, n: Optional[int], what: str, why: str, next_step: Optional[str], terminal: bool = False,
          tests: str = "", diff_summary: str = "", bootstrap: bool = False) -> Dict[str, Any]:
    from drdoom.ship import card as card_mod

    pl = current_plan(task)
    if not pl:
        raise Refused("no planned milestone to close")
    n = pl["n"] if n is None else n
    if n != pl["n"]:
        raise Refused("milestone to close is M%d" % pl["n"])
    if not next_step and not terminal:
        raise Refused("a next-step promise (--next) or --terminal is required")
    if pl.get("bootstrap") or bootstrap:
        lane = pl["lanes"][0] if pl["lanes"] else None
        prep_out = None
        commits = lane_commits(task, lane) if lane else latest_commits(task)
        verdict = "bootstrap"
        env = {}
    else:
        prep_out = last_prep(task, n)
        if not prep_out:
            raise Refused("no official verification for M%d (doom ms prep)" % n)
        inc = prep_out["inc"]
        if inc.get("verdict") != "accepted":
            raise Refused("M%d verdict is %r (%s); only 'accepted' can close a performance milestone" % (
                n, inc.get("verdict"), inc.get("reason", "")))
        regress = [c for c in inc.get("regress_cases", [])]
        gate = "regress-M%d" % n
        since = _prep_seq(task, prep_out)
        if regress and guard.rejected(task, gate, since):
            raise Refused("the user did not accept the per-case regression of M%d" % n)
        if regress and not guard.approved(task, gate, since):
            guard.ask_once(task, gate, "M%d 有 case 回退：%s" % (n, [c["key"] for c in regress]))
            raise Refused("per-case regression needs a human decision (gate %s)" % gate)
        rv_state = review_state(task, n, prep_out)
        remaining = [g for g in prep_out["blocking"] if g["gate"] != "review"]
        if remaining:
            raise Refused("blocking gates: %s" % ", ".join("%s=%s" % (g["gate"], g["result"]) for g in remaining))
        if rv_state == "missing":
            raise Refused("independent review required before close (doom ms review --outcome ...)")
        if rv_state == "rejected":
            raise Refused("the latest independent review rejected this result; fix it and run doom ms prep again")
        check_rules(task)
        commits = prep_out["candidate"]
        verdict = inc["verdict"]
        env = prep_out.get("env", {})
    if prep_out:
        rv = _last_review(task, n, prep_out)
        if rv and any(g["gate"] == "review" for g in prep_out["gates"]):
            rg = g_review.record(rv["outcome"], rv["findings"], rv["reviewer"])
            prep_out = dict(prep_out, gates=[rg if g["gate"] == "review" else g for g in prep_out["gates"]])
    head = task.events.head()
    tag = "%s-M%d" % (task.id, n)
    card = card_mod.render(task, n=n, title=pl["title"], what=what, why=why, plan=pl, prep=prep_out,
                           tests=tests, diff_summary=diff_summary, next_step=next_step or "（终止）",
                           chain=head, verdict=verdict)
    for r in task.target_repos():
        sha = commits[r["name"]]
        gitops.tag(r["path"], tag, sha, card)
        gitops.git(r["path"], "branch", "-f", "drdoom/%s/milestones" % task.id, sha)
    util.write_text(task.path("milestones", "M%d" % n, "CARD.md"), card)
    data = {"n": n, "tag": tag, "title": pl["title"], "commits": commits, "expect": pl.get("expect"),
            "measured_inc": (prep_out or {}).get("inc", {}).get("r"),
            "measured_cum": ((prep_out or {}).get("cum") or {}).get("r"),
            "verdict": verdict, "strong": (prep_out or {}).get("inc", {}).get("strong"),
            "noise": (prep_out or {}).get("inc", {}).get("noise"),
            "verify_id": (prep_out or {}).get("verify_id"), "chain": head, "anchor": "local",
            "next": next_step, "terminal": terminal, "env": env,
            "what": what, "why": why, "category": pl.get("category")}
    task.events.append("ms.close", data)
    if task.state() == "plan":
        task.advance("loop", "M%d closed" % n)
    return data


def push(task, n: Optional[int] = None) -> Dict[str, Any]:
    ms = milestones(task)
    if not ms:
        raise Refused("no closed milestone")
    m = ms[-1] if n is None else next((x for x in ms if x["n"] == n), None)
    if not m:
        raise DrDoomError("no closed milestone M%s" % n)
    mode = task.cfg["git"]["push"]
    if mode == "never":
        raise Refused("this task does not push (git.push=never); milestones stay as local tags")
    spec_ok = bool(task.cfg["git"].get("url")) and guard.approved(task, "spec")
    if mode == "spec" and not spec_ok:
        raise Refused("push target comes from the spec, but the spec gate is not answered yet")
    if mode in ("ask", "first-ask") and not spec_ok:
        if guard.rejected(task, "push"):
            raise Refused("the user rejected pushing; milestones stay as local tags")
        if not guard.approved(task, "push"):
            guard.ask_once(task, "push", "推送前需要确认远端 URL 和分支（gate push）")
            raise Refused("push target not confirmed (gate push)")
    manifest_p = task.path("milestones", "M%d" % m["n"], "publish.json")
    man = util.read_json(manifest_p, None) or {"n": m["n"], "tag": m["tag"], "repos": {}}
    # a push target approved with the spec is used directly as the remote URL
    remote = task.cfg["git"].get("url") or task.cfg["git"].get("remote") or "origin"
    for r in task.target_repos():
        st = man["repos"].get(r["name"], {})
        if st.get("status") == "ok":
            continue
        branch = task.cfg["git"].get("branch") or "drdoom/%s/milestones" % task.id
        res = gitops.push(r["path"], remote, ["%s:refs/heads/%s" % (m["commits"][r["name"]], branch),
                                              "refs/tags/%s" % m["tag"]])
        status = "ok" if all(v == "ok" for v in res.values()) else "error"
        man["repos"][r["name"]] = {"status": status, "detail": res, "remote": remote, "branch": branch}
        util.write_json(manifest_p, man)
    allok = all(v["status"] == "ok" for v in man["repos"].values())
    task.events.append("ms.push", {"n": m["n"], "repos": man["repos"], "complete": allok})
    if allok:
        task.events.append("anchor", {"n": m["n"], "level": "external", "chain": m["chain"],
                                      "via": "git push"})
    return man


def drop(task, n: Optional[int] = None, why: str = "") -> Dict[str, Any]:
    pl = current_plan(task)
    if not pl or (n is not None and pl["n"] != n):
        raise Refused("no open milestone plan to drop")
    task.events.append("ms.drop", {"n": pl["n"], "title": pl["title"], "why": why})
    return {"dropped": pl["n"]}


def revoke(task) -> Dict[str, Any]:
    """Undo the last closed milestone. If it was pushed, the user must approve first; then the remote tag is
    deleted and the remote branch moved back, unless somebody pushed on top of it."""
    ms = milestones(task)
    if not ms:
        raise Refused("no closed milestone to revoke")
    m = ms[-1]
    prev = ms[-2]["commits"] if len(ms) > 1 else frozen(task)["baseline"]
    manifest_p = task.path("milestones", "M%d" % m["n"], "publish.json")
    man = util.read_json(manifest_p, None) or {"repos": {}}
    pushed = {name: st for name, st in man["repos"].items()
              if st.get("status") != "revoked" and "ok" in (st.get("detail") or {}).values()}
    if pushed:
        last_push = task.events.last("ms.push", pred=lambda e: e["data"]["n"] == m["n"])
        since = last_push["seq"] if last_push else -1
        if guard.rejected(task, "revoke-remote", since):
            raise Refused("the user rejected overwriting the remote; M%d stays" % m["n"])
        if not guard.approved(task, "revoke-remote", since):
            guard.ask_once(task, "revoke-remote", "M%d 已推送，撤回需要覆盖远端分支并删除远端 tag：%s（gate revoke-remote）" % (
                m["n"], "，".join("%s %s" % (st["remote"], st["branch"]) for st in pushed.values())))
            raise Refused("M%d was pushed; overwriting the remote needs approval (gate revoke-remote)" % m["n"])
        paths = {r["name"]: r["path"] for r in task.target_repos()}
        for name, st in pushed.items():
            res = gitops.unpush(paths[name], st["remote"], st["branch"], m["tag"], m["commits"][name], prev[name])
            if res != "ok":
                raise Refused("could not take back %s %s: %s" % (st["remote"], st["branch"], res))
            st["status"] = "revoked"
            util.write_json(manifest_p, man)
    for r in task.target_repos():
        gitops.git(r["path"], "tag", "-d", m["tag"], check=False)
        gitops.git(r["path"], "branch", "-f", "drdoom/%s/milestones" % task.id, prev[r["name"]])
    task.events.append("ms.revoke", {"n": m["n"], "tag": m["tag"], "remote": sorted(pushed)})
    return {"revoked": m["n"], "remote": sorted(pushed)}
