"""Replay set: real unit data from past tasks, frozen with the decisions they led to.

Two questions about a version of the judge:
- stability: does it reach the same verdict on every recorded comparison?
- calibration: on noise resampled from the same machines, how often does it accept a candidate that is no
  faster, and how often does it find one that is?

Tasks are split into ``dev`` (details shown) and ``heldout`` (admission reports pass / fail only, so a change
cannot be fitted to them; SoL-Pi keeps its final validation set apart for the same reason)."""
from __future__ import annotations

import glob
import json
import os
import random
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from drdoom import util
from drdoom.ledger.core import DrDoomError
from drdoom.util import REPO_ROOT, median

TRIALS = 200
MIN_POOL = 6             # same-arm units needed before a task's noise can be resampled
NULL_SLACK = 0.02        # tolerated rise of the false-accept rate
POWER_SLACK = 0.05       # tolerated loss of power
UNIT_KEYS = ("arm", "block", "status", "values", "work", "t")


def corpus_dir(root: Optional[str] = None) -> str:
    return os.path.join(root or REPO_ROOT, "replay")


def next_split(corpus: List[Dict[str, Any]]) -> str:
    """Every third sample is held out, by order of freezing: nobody chooses which tasks these are."""
    held = sum(1 for s in corpus if s["split"] == "heldout")
    return "heldout" if 3 * held < len(corpus) + 1 else "dev"


def freeze_order(ids: List[str]) -> List[str]:
    return sorted(ids, key=util.sha256_text)


def load(root: Optional[str] = None) -> List[Dict[str, Any]]:
    return [util.read_json(p) for p in sorted(glob.glob(os.path.join(corpus_dir(root), "*.json")))]


# ------------------------------------------------------------------ freeze
def build(h: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The replay sample of one task: numbers and verdicts only (no paths, commands or logs)."""
    cfg = h["cfg"]
    by_vid: Dict[str, List[Dict[str, Any]]] = {}
    for e in h["events"]:
        if e["kind"] == "unit":
            u = {k: v for k, v in dict(e["data"], t=e["ts"]).items() if k in UNIT_KEYS and v is not None}
            by_vid.setdefault(e["data"].get("verify_id"), []).append(u)
    cases = []
    for e in h["events"]:
        d = e["data"]
        if e["kind"] != "verify" or d.get("verdict") in (None, "void", "aborted"):
            continue
        units = [dict(u) for u in by_vid.get(d.get("units_from") or d.get("verify_id"), [])]
        for pv in d.get("pooled_from") or []:
            units += [dict(u, block=[pv, u["block"]]) for u in by_vid.get(pv, [])]
        if not units:
            continue
        ref, cand = ("F", "C") if d.get("kind") == "cum" else ("P", "C")
        cases.append({"id": d["verify_id"], "ref": ref, "cand": cand, "units": units,
                      "primary": sorted(k for k, c in (d.get("per_case") or {}).items() if (c or {}).get("primary")) or None,
                      "expect": {"verdict": d["verdict"], "r": d.get("r")}})
    freeze = [u for vid, us in by_vid.items() if str(vid).startswith("freeze-") for u in us if u.get("status") == "ok"]
    if not cases and len(freeze) < MIN_POOL:
        return None
    level = cfg["metric"]["level"]
    keep = {"metric": cfg["metric"], "verify": cfg["verify"], "gates": {"work": cfg["gates"].get("work") or {}}}
    return {"schema": 1, "task": h["id"], "split": None, "level": level, "cfg": keep,
            "max_noise": cfg["serving"]["max_noise"] if level == "serving" else cfg["verify"]["max_noise"],
            "cases": cases, "freeze_units": freeze}


def write(sample: Dict[str, Any], root: Optional[str] = None, accept: bool = False) -> str:
    """Freeze a sample. What the current judge says today becomes the reference for later versions; a sample
    whose recorded verdict it cannot reproduce is refused."""
    path = os.path.join(corpus_dir(root), sample["task"] + ".json")
    if os.path.exists(path) and not accept:
        raise DrDoomError("replay sample %s exists; replacing the reference needs --accept" % path, code=3)
    res = run_judge(REPO_ROOT, [sample])
    for c, r in zip(sample["cases"], res["cases"][sample["task"]]):
        if r.get("error") or r["verdict"] != c["expect"]["verdict"] or not _close(r.get("r"), c["expect"].get("r")):
            raise DrDoomError("%s %s: the current judge gives %s, the ledger says %s" % (
                sample["task"], c["id"], r, c["expect"]), code=1)
        c["expect"].update({k: r[k] for k in ("work", "regress") if k in r})
    sample["power"] = res["power"].get(sample["task"])
    old = util.read_json(path)
    sample["split"] = old["split"] if old else next_split(load(root))
    util.write_text(path, json.dumps(sample, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    return path


# ------------------------------------------------------------------ jobs
def _residuals(sample: Dict[str, Any]) -> Tuple[List[Dict[str, float]], List[str]]:
    """Each unit divided by the median of its own arm in its own run: what is left is machine noise."""
    groups: Dict[Tuple[str, str], Dict[float, Dict[str, float]]] = {}
    for c in sample["cases"]:
        for u in c["units"]:  # a unit shared by an inc and a cum case (same time stamp) counts once
            if u.get("status") == "ok" and not isinstance(u["block"], list):
                groups.setdefault((c["id"].split("#")[0], u["arm"]), {})[u["t"]] = u["values"]
    pools = [list(g.values()) for g in groups.values()]
    pools.append([u["values"] for u in sample["freeze_units"]])
    name = sample["cfg"]["metric"]["name"]
    keys = [set(v) for p in pools for v in p]
    common = sorted(k for k in set.intersection(*keys) if k.split("/", 1)[-1] == name) if keys else []
    out = []
    for p in pools:
        if len(p) >= 3 and common:
            med = {k: median([v[k] for v in p]) for k in common}
            out += [{k: v[k] / med[k] for k in common if med[k]} for v in p]
    return out, common


def _simulated(sample: Dict[str, Any], effect: float, trials: int) -> List[Dict[str, Any]]:
    pool, keys = _residuals(sample)
    if len(pool) < MIN_POOL or not keys:
        return []
    rng = random.Random("%s/%g" % (sample["task"], effect))
    scale = 1.0 / (1.0 + effect) if sample["cfg"]["metric"]["direction"] == "min" else 1.0 + effect
    jobs = []
    for _ in range(trials):
        units, t = [], 0
        for b in range(1, int(sample["cfg"]["verify"]["blocks"]) + 1):
            for arm in ("P", "C") if b % 2 else ("C", "P"):
                t += 1
                v = rng.choice(pool)
                units.append({"arm": arm, "block": b, "status": "ok", "t": t,
                              "values": {k: v[k] * (scale if arm == "C" else 1.0) for k in keys}})
        jobs.append({"ref": "P", "cand": "C", "units": units, "primary": keys})
    return jobs


def effect_of(sample: Dict[str, Any]) -> float:
    """The gain used to measure power: twice the smallest improvement the task cares about."""
    return round(2.0 * float(sample["cfg"]["metric"].get("min_improve") or 0.01), 4)


def run_judge(root: str, corpus: List[Dict[str, Any]], trials: int = TRIALS, timeout: float = 900) -> Dict[str, Any]:
    """Let the judge under ``root`` decide every case and simulation. {"cases": {task: [result]},
    "power": {task: {"null", "hit", "effect"}}}"""
    jobs: List[Dict[str, Any]] = []
    index: List[Tuple[str, str]] = []
    for s in corpus:
        for c in s["cases"]:
            jobs.append({"cfg": s["task"], "ref": c["ref"], "cand": c["cand"], "units": c["units"],
                         "primary": c["primary"], "max_noise": s["max_noise"], "work": True})
            index.append((s["task"], "case"))
        for what, eff in (("null", 0.0), ("hit", effect_of(s))):
            for j in _simulated(s, eff, trials):
                jobs.append(dict(j, cfg=s["task"], max_noise=s["max_noise"]))
                index.append((s["task"], what))
    with tempfile.TemporaryDirectory(prefix="drdoom-replay-") as td:
        src, dst = os.path.join(td, "jobs.json"), os.path.join(td, "out.json")
        util.write_json(src, {"cfgs": {s["task"]: s["cfg"] for s in corpus}, "jobs": jobs})
        env = dict(os.environ, PYTHONPATH=root, PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py"),
                            os.path.abspath(root), src, dst], env=env, cwd=td, capture_output=True, text=True,
                           timeout=timeout)
        if p.returncode != 0:
            raise DrDoomError("judge under %s failed to run: %s" % (root, (p.stderr or p.stdout).strip()[-600:]), code=1)
        results = util.read_json(dst)
    if not isinstance(results, list) or len(results) != len(jobs):
        raise DrDoomError("judge under %s returned an incomplete batch" % root, code=1)
    cases: Dict[str, List[Dict[str, Any]]] = {s["task"]: [] for s in corpus}
    acc: Dict[str, Dict[str, List[bool]]] = {}
    for (tid, what), r in zip(index, results):
        if what == "case":
            cases[tid].append(r)
        else:
            acc.setdefault(tid, {}).setdefault(what, []).append(r.get("verdict") == "accepted")
    eff = {s["task"]: effect_of(s) for s in corpus}
    power = {t: {"null": sum(a["null"]) / len(a["null"]), "hit": sum(a["hit"]) / len(a["hit"]), "effect": eff[t]}
             for t, a in acc.items()}
    return {"cases": cases, "power": power}


# ------------------------------------------------------------------ compare
def _close(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def compare(corpus: List[Dict[str, Any]], res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every difference from the frozen reference: [{"task", "split", "what", "detail"}]."""
    out: List[Dict[str, Any]] = []

    def bad(s: Dict[str, Any], what: str, detail: str) -> None:
        out.append({"task": s["task"], "split": s["split"], "what": what, "detail": detail})

    for s in corpus:
        for c, r in zip(s["cases"], res["cases"][s["task"]]):
            e = c["expect"]
            if r.get("error"):
                bad(s, "error", "%s：%s" % (c["id"], r["error"]))
                continue
            for k in ("verdict", "work", "regress"):
                if k in e and r.get(k) != e[k]:
                    bad(s, k, "%s：%s 从 %s 变成 %s" % (c["id"], k, e[k], r.get(k)))
            if not _close(r.get("r"), e.get("r")):
                bad(s, "r", "%s：收益从 %s 变成 %s" % (c["id"], util.fmt_pct(e.get("r")), util.fmt_pct(r.get("r"))))
        ref, now = s.get("power"), res["power"].get(s["task"])
        if ref and now:
            if now["null"] > ref["null"] + NULL_SLACK:
                bad(s, "null", "没有收益时的误接受率从 %.1f%% 升到 %.1f%%" % (ref["null"] * 100, now["null"] * 100))
            if now["hit"] < ref["hit"] - POWER_SLACK:
                bad(s, "power", "真实收益 %+.1f%% 的检出率从 %.0f%% 降到 %.0f%%" % (
                    ref["effect"] * 100, ref["hit"] * 100, now["hit"] * 100))
        elif ref:
            bad(s, "power", "缺少噪声重采样结果")
    return out
