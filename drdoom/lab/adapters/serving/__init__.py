"""Serving adapters: drdoom-managed server lifecycle units (prompt v2 §6.2)."""
from __future__ import annotations

from drdoom.lab.adapters.serving.base import (  # noqa: F401
    CRASHED,
    HUNG,
    READY,
    TIMEOUT,
    ServingAdapter,
    make_request_file,
)


def get_adapter(framework: str):
    """Return the adapter class for a serving framework name."""
    name = (framework or "sglang").lower()
    if name == "sglang":
        from drdoom.lab.adapters.serving.sglang import SGLangAdapter

        return SGLangAdapter
    raise ValueError("unsupported serving framework: %s" % framework)


def run_serving_unit(task, arm, seed, lease_env=None, gpus=None, required=None):
    """One drdoom-managed server lifecycle for verify.run_design (unit dict, DESIGN §7)."""
    import os

    from drdoom import util
    from drdoom.lab import lease as lease_mod
    from drdoom.lab import runner
    from drdoom.lab.adapters import cmd as cmd_adapter

    s = task.cfg["serving"]
    cfg = {"port": s.get("port", 30000), "startup_s": s["startup_s"], "stall_s": s["stall_s"],
           "stop_s": s["stop_s"], "bench_s": s["bench_s"], "warmup": s["warmup_per_life"],
           "timed": s["timed_per_life"], "case": s.get("case", "serving"),
           "rank_agg": task.cfg["metric"]["rank_agg"], "watch_dirs": s.get("watch_dirs", [])}
    env = cmd_adapter.arm_env(task, arm, seed, lease_env)
    run_dir = task.mkdir("runs", runner.new_run_id("s"))
    Adapter = get_adapter(s.get("framework", "sglang"))
    ad = Adapter(cfg, run_dir, env=env, gpus=gpus)
    launch = cmd_adapter.substitute(s["launch"], arm)
    bench = cmd_adapter.substitute(s.get("bench") or task.cfg["commands"]["bench"], arm)
    # same record as `doom run`: liveness and revive can see that this unit is still being measured
    util.write_text(os.path.join(run_dir, "owner.pid"), "%d\n" % os.getpid())
    util.write_text(os.path.join(run_dir, "cmd.txt"), bench + "\n")
    u = ad.unit(launch, bench)
    for phys in (u.get("lifecycle") or {}).get("tainted", []) or []:
        lease_mod.set_tainted(str(phys), "device not released after server stop (%s)" % task.id)
    util.write_json(os.path.join(run_dir, "meta.json"), {"lifecycle": u.get("lifecycle"), "status": u.get("status")})
    u["run_id"] = os.path.basename(run_dir)
    u["duration_s"] = (u.get("lifecycle") or {}).get("duration_s")
    u["artifact"] = arm.get("identity")
    u["evidence"] = {"server_log": util.sha256_file(u.get("log") or "")}
    if u.get("status") == "error":
        u["void_reason"] = u.get("void_reason") or u.get("error")
    patterns = task.cfg["gates"]["engage"].get("log_patterns") or []
    from drdoom.ledger import evidence as engage_gate

    u["engage"] = {"declared": False, "observed": engage_gate.observe(util.read_text(u.get("log") or ""), patterns),
                   "values": {}}
    if required and u.get("status") == "ok":
        missing = [k for k in required if k not in u["values"]]
        if missing:
            u.update(status="void", void_reason="protocol_error: missing %s" % missing)
    return u
