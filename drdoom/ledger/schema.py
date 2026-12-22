"""task.json schema: defaults, validation, and which fields form the measurement contract."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from drdoom import util

KINDS = ("kernel", "layer", "pipeline")
LEVELS = ("kernel", "layer", "step", "serving")
CATEGORIES = ("kernel", "launch", "tuning", "comm-overlap", "sched",
              "quant", "task-parallel", "layout", "specdec")

DEFAULTS: Dict[str, Any] = {
    "id": "",
    "title": "",
    "goal": "",
    "kind": "kernel",
    "parent": None,
    "category": None,
    "repos": [],  # [{name, path, base, role: target|dep, submodules: auto|none, scope:{allow,protect}}]
    "metric": {
        "name": "latency_us",
        "direction": "min",  # min (latency) | max (throughput)
        "aggregate": "geomean",
        "weights": {},
        "target": 1.15,  # ratio vs frozen baseline (direction-normalized)
        "min_improve": 0.02,
        "level": "kernel",
        "screen_levels": [],
        "rank_agg": "auto",  # auto: max for min-direction, sum for max-direction
    },
    "commands": {
        "setup": "",
        "correctness": "",
        "bench": "",
        "bench_quick": "",
        "parity": "",
        "accuracy": "",
        "canary": "",
    },
    "env": {},
    "gpu": {"count": 0, "max_use": 5, "max_vram_gb": 20, "wait_s": 3600, "env": "HIP_VISIBLE_DEVICES",
            "neighbors_idle": True},
    "lease": {"dir": ""},
    "budget": {
        "max_attempts": 40,
        "max_hours": 24.0,
        "max_no_improve": 10,
        "max_fail_streak": 4,
        "heartbeat_min": 30,
        "report_min": 60,
        "spin_min": 120,
        "timeout_s": 1800,
    },
    "freeze": {"units": 4},
    "verify": {
        "blocks": 4,
        "blocks3": 6,
        "max_noise": 0.03,
        "max_case_regress": 0.03,
        "max_regime": 0.02,
        "regime_wait_s": 300,
        "max_void_retries": 8,
        "max_error_retries": 1,  # consecutive errored units (crash, exit != 0) retried per arm
        "max_verdicts": 2,
        "review_ratio": 2.0,
        "cheap_unit_s": 60,
        "cum_every": 3,
        "sign_p": 0.11,
        "aa_control": False,
    },
    "serving": {
        "framework": "sglang",
        "launch": "",
        "port": 30000,
        "startup_s": 1800,
        "stall_s": 300,
        "bench_s": 3600,
        "stop_s": 120,
        "warmup_per_life": 1,
        "timed_per_life": 3,
        "max_warmup": 3,
        "max_lifecycles": 60,
        "max_noise": 0.025,
        "prompts_per_concurrency": 4,
        "lifecycle": "drdoom",  # drdoom (legacy: doom) | external
    },
    "gates": {
        "spec": "ask",
        "plan": "ask",
        "integrate": "notify",
        "report": "notify",
        "engage": {"level": "observed", "log_patterns": [], "absent_in_ref": True, "kernel_regex": ""},
        "accuracy": {"smoke": "auto", "gsm8k": "auto", "gsm8k_tol": 0.01, "gsm8k_n": 200},
        "required": {},  # overrides of the level matrix: {gate: true|false}
        "work": {"rtol": 0.0},  # DD_WORK counters must match between arms (workload conservation)
        # numerics_change=allowed (a recorded user decision): levers may change rounding (kernel / tuning
        # swaps), so serving outputs need not be token-identical; with no parity command, parity is n/a and
        # acceptance rests on commands.accuracy (GSM8K tolerance + smoke). Default: forbid.
        "parity": {"numerics_change": "forbid"},
        # findings make the review gate required: speed-of-light violations (> margin x spec peak) and
        # suspicious added lines in the candidate diff (patterns: {name: regex}; empty = built-in set)
        "suspicion": {"sol_margin": 1.10, "diff_patterns": {}, "scan_diff": True},
    },
    "git": {"url": "", "branch": "", "push": "ask", "remote": "origin"},
    "tests": {"paths": []},
    "perf": {},
    "triage": {"route": "auto"},  # auto | manual
    # prior-art survey before the first milestone: community implementations to use or adapt
    "survey": {"required": True, "sources": [], "refresh_hours": 24, "limit": 8},
    # `doom report --done` waits until every lesson of the task is settled (doom evolve distill)
    "evolve": {"settle_lessons": True},
    "hw": {"gpu": ""},
    "workload": {},
}

# Changing any of these after freeze invalidates the baseline (re-freeze required).
CONTRACT_KEYS = (
    "kind", "repos", "metric.name", "metric.direction", "metric.aggregate", "metric.weights",
    "metric.level", "metric.rank_agg", "commands.bench", "commands.bench_quick", "commands.canary",
    "commands.setup", "env", "gpu.count", "workload", "serving.launch",
)
# Changing these is recorded as a goalpost move but does not invalidate measurements.
GOALPOST_KEYS = ("goal", "metric.target", "metric.min_improve", "budget", "gates", "title")
# What decides whether a candidate passes. Frozen with the baseline; a later change needs the user's approval
# (gate ``rules``). Engagement patterns are not here: they belong to each lane.
RULE_KEYS = ("metric.min_improve", "verify", "serving.max_noise", "commands.correctness", "commands.parity",
             "commands.accuracy", "gates.engage.level", "gates.required", "gates.work", "gates.parity",
             "gates.accuracy", "gates.suspicion")


def normalize(task: Dict[str, Any]) -> Dict[str, Any]:
    t = util.deep_merge(DEFAULTS, task)
    # myflow-style single repo compatibility
    if not t["repos"] and t.get("repo"):
        t["repos"] = [{"name": "main", "path": t["repo"], "base": t.get("base", ""), "role": "target",
                       "scope": t.get("scope", {"allow": [], "protect": []})}]
    for r in t["repos"]:
        r.setdefault("role", "target")
        r.setdefault("base", "")
        r.setdefault("scope", {})
        r["scope"].setdefault("allow", [])
        r["scope"].setdefault("protect", [])
        r.setdefault("name", r["path"].rstrip("/").split("/")[-1])
    if t["metric"]["rank_agg"] == "auto":
        t["metric"]["rank_agg"] = "max" if t["metric"]["direction"] == "min" else "sum"
    return t


def validate(task: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return (errors, warnings). Unknown keys warn, they do not fail."""
    errors: List[str] = []
    warnings: List[str] = []
    if not task.get("id"):
        errors.append("id is required")
    if task.get("kind") not in KINDS:
        errors.append("kind must be one of %s" % (KINDS,))
    m = task.get("metric", {})
    if m.get("level") not in LEVELS:
        errors.append("metric.level must be one of %s" % (LEVELS,))
    for lv in m.get("screen_levels", []):
        if lv not in LEVELS:
            errors.append("metric.screen_levels: bad level %r" % lv)
    if m.get("direction") not in ("min", "max"):
        errors.append("metric.direction must be min|max")
    if m.get("aggregate") not in ("geomean", "sum", "mean"):
        errors.append("metric.aggregate must be geomean|sum|mean")
    if task.get("category") and task["category"] not in CATEGORIES:
        errors.append("category must be one of %s" % (CATEGORIES,))
    names = set()
    for r in task.get("repos", []):
        if not r.get("path"):
            errors.append("repos[].path is required")
        if r.get("role") not in ("target", "dep"):
            errors.append("repos[%s].role must be target|dep" % r.get("name"))
        if r.get("submodules", "auto") not in ("auto", "none"):
            errors.append("repos[%s].submodules must be auto|none" % r.get("name"))
        if r.get("name") in names:
            errors.append("duplicate repo name %r" % r.get("name"))
        names.add(r.get("name"))
    v = task.get("verify", {})
    if v.get("blocks", 0) % 2 or v.get("blocks", 0) < 2:
        errors.append("verify.blocks must be an even number >= 2")
    if v.get("blocks3", 0) % 6 or v.get("blocks3", 0) < 6:
        errors.append("verify.blocks3 must be a multiple of 6")
    for k in task:
        if k not in DEFAULTS and k not in ("repo", "base", "scope") and not k.startswith("_"):
            warnings.append("unknown top-level key %r (kept)" % k)
    return errors, warnings


def contract_view(task: Dict[str, Any]) -> Dict[str, Any]:
    return {k: util.get_path(task, k) for k in CONTRACT_KEYS}


def contract_hash(task: Dict[str, Any]) -> str:
    return util.hash_obj(contract_view(task))


def classify_key(dotted: str) -> str:
    for k in CONTRACT_KEYS:
        if dotted == k or dotted.startswith(k + ".") or k.startswith(dotted + "."):
            return "contract"
    for k in GOALPOST_KEYS:
        if dotted == k or dotted.startswith(k + "."):
            return "goalpost"
    for k in RULE_KEYS:
        if dotted == k or dotted.startswith(k + "."):
            return "rule"
    return "other"


def rules_view(task: Dict[str, Any]) -> Dict[str, Any]:
    return {k: util.get_path(task, k) for k in RULE_KEYS}
