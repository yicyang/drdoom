"""Unified acceptance algorithm for every level (prompt v2 §6.4).

A *unit* is one independent measurement: a bench process (kernel/layer/step) or a whole
server lifecycle (serving). Units are scheduled in pre-registered balanced blocks; the
decision uses block-paired ratios (median + one-sided sign test), never single runs.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from drdoom import util
from drdoom.ledger.core import Refused

WILLIAMS3 = ("FPC", "PCF", "CFP", "CPF", "PFC", "FCP")
# A/A control: a duplicate reference unit per block, recorded under ref + DUP
DUP = "~"


def dup_label(ref: str) -> str:
    return ref + DUP


def order(arms: Sequence[str], blocks: int, aa: bool = False) -> List[Tuple[int, str]]:
    """Pre-registered unit order. Two arms: AB BA AB BA...; three arms: Williams design.

    ``aa`` (arms = reference, candidate, reference duplicate): the candidate sits between the
    reference and its duplicate, A B A' / A' B A alternating, so a linear drift inside a block
    cancels in the candidate's ratio to the geometric mean of the two reference units, and
    A'/A measures the A/A difference at the same time as the comparison."""
    out: List[Tuple[int, str]] = []
    if aa:
        a, b, r = arms
        if blocks < 2 or blocks % 2:
            raise ValueError("A/A designs need an even number of blocks >= 2")
        for k in range(1, blocks + 1):
            out.extend((k, x) for x in ((a, b, r) if k % 2 else (r, b, a)))
        return out
    if len(arms) == 2:
        a, b = arms
        if blocks < 2 or blocks % 2:
            raise ValueError("two-arm designs need an even number of blocks >= 2")
        for k in range(1, blocks + 1):
            seq = (a, b) if k % 2 else (b, a)
            out.extend((k, x) for x in seq)
    elif len(arms) == 3:
        if blocks < 6 or blocks % 6:
            raise ValueError("three-arm designs need a multiple of 6 blocks")
        m = dict(zip("FPC", arms))
        for k in range(1, blocks + 1):
            out.extend((k, m[c]) for c in WILLIAMS3[(k - 1) % 6])
    else:
        raise ValueError("1 < arms <= 3")
    return out


def k_min(n: int, p: float = 0.11) -> int:
    """Smallest k with P(Binom(n, 1/2) >= k) <= p (one-sided sign test)."""
    if n <= 0:
        return 1
    for k in range(0, n + 1):
        tail = sum(math.comb(n, j) for j in range(k, n + 1)) / 2.0 ** n
        if tail <= p:
            return k
    return n + 1


def norm(value: float, direction: str) -> float:
    """Direction-normalize so that larger is always better."""
    if direction == "min":
        return 1.0 / value if value else float("inf")
    return value


def half_range(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = util.median(xs)
    return (max(xs) - min(xs)) / (2.0 * m) if m else None


def _agg(vals: List[float], how: str, weights: Optional[List[float]] = None) -> Optional[float]:
    if how == "geomean" and weights is None:
        return util.geomean(vals)
    pairs = [(v, w) for v, w in zip(vals, weights or [1.0] * len(vals)) if v is not None]
    tw = sum(w for _, w in pairs)
    if not pairs or not tw:
        return None
    if how == "geomean":
        return math.exp(sum(w * math.log(v) for v, w in pairs) / tw)
    return sum(w * v for v, w in pairs) / tw


def settings(cfg: Dict[str, Any], max_noise: float) -> Dict[str, Any]:
    """The configuration :func:`decide` depends on, recorded with every verdict so an audit applies the rules
    of that day."""
    return {"metric": {k: cfg["metric"].get(k) for k in ("name", "direction", "aggregate", "weights", "min_improve")},
            "verify": {k: cfg["verify"].get(k) for k in ("max_noise", "sign_p", "max_case_regress")
                       if k in cfg["verify"]},
            "max_noise": max_noise}


def decide(units: List[Dict[str, Any]], ref: str, cand: str, cfg: Dict[str, Any],
           primary: Optional[List[str]] = None, max_noise: Optional[float] = None,
           expected_blocks: Optional[int] = None) -> Dict[str, Any]:
    """Decide one comparison cand vs ref from unit records.

    units: [{arm, block, status, values{"case/metric": v}, t}] — blocks may be tuples (pooled).
    cfg: normalized task config. primary: keys deciding the verdict (default: metric.name keys).
    """
    metric = cfg["metric"]
    vcfg = cfg["verify"]
    direction = metric["direction"]
    max_noise = vcfg["max_noise"] if max_noise is None else max_noise
    ok = [u for u in units if u.get("status") == "ok" and u["arm"] in (ref, cand)]
    void = [u for u in units if u.get("status") == "void" and u["arm"] in (ref, cand)]
    # latest ok unit per (block, arm)
    slot: Dict[Tuple[Any, str], Dict[str, Any]] = {}
    for u in sorted(ok, key=lambda u: u.get("t", 0)):
        slot[(u["block"], u["arm"])] = u
    dup = dup_label(ref)
    for u in units:
        if u.get("status") == "ok" and u["arm"] == dup:
            slot[(u["block"], dup)] = u
    blocks = sorted({b for (b, _a) in slot}, key=lambda b: str(b))
    paired = [b for b in blocks if (b, ref) in slot and (b, cand) in slot]

    def ref_norm(b: Any, k: str, dk: str) -> float:
        """The block's reference: the geometric mean of the reference and its duplicate."""
        va = norm(slot[(b, ref)]["values"][k], dk)
        d = slot.get((b, dup))
        if d is not None and k in d["values"]:
            return math.sqrt(va * norm(d["values"][k], dk))
        return va
    res: Dict[str, Any] = {"ref": ref, "cand": cand, "units_ok": len(ok), "units_void": len(void),
                           "n_blocks": len(paired)}
    if expected_blocks and len(paired) < expected_blocks:
        res.update(verdict="void", reason="only %d/%d complete blocks (void units: %s)" % (
            len(paired), expected_blocks, sorted({u.get("void_reason") for u in void})))
        return res
    if len(paired) < 2:
        res.update(verdict="void", reason="fewer than 2 complete blocks")
        return res
    keys = sorted(set.intersection(*[set(slot[(b, a)]["values"]) for b in paired for a in (ref, cand)]))
    if primary is None:
        primary = [k for k in keys if k.split("/", 1)[-1] == metric["name"]] or keys
    primary = [k for k in primary if k in keys]
    if not primary:
        res.update(verdict="void", reason="no common primary case/metric between arms")
        return res
    weights_cfg = metric.get("weights") or {}
    w = [float(weights_cfg.get(k.split("/")[0], weights_cfg.get(k, 1.0))) for k in primary]
    per_case: Dict[str, Dict[str, Any]] = {}
    block_r: List[float] = []
    def total(b: Any, arm: str) -> float:
        """metric.aggregate=sum: one number per unit, e.g. the summed time of all cases."""
        return norm(sum(wk * slot[(b, arm)]["values"][k] for k, wk in zip(primary, w)), direction)

    for b in paired:
        if metric["aggregate"] == "sum":
            va = total(b, ref)
            if (b, dup) in slot and all(k in slot[(b, dup)]["values"] for k in primary):
                va = math.sqrt(va * total(b, dup))
            block_r.append(total(b, cand) / va)
            continue
        rs = []
        for k in primary:
            va = ref_norm(b, k, direction)
            vb = norm(slot[(b, cand)]["values"][k], direction)
            rs.append(vb / va if va else None)
        block_r.append(_agg(rs, metric["aggregate"], w))
    for k in keys:
        dk = direction if k in primary else _dir_for(k, metric)
        rk = []
        for b in paired:
            va = ref_norm(b, k, dk)
            vb = norm(slot[(b, cand)]["values"][k], dk)
            rk.append(vb / va if va else None)
        noise_k = max(filter(None, [half_range([slot[(b, a)]["values"][k] for b in paired])
                                    for a in (ref, cand)]), default=0.0)
        per_case[k] = {"r": util.median([x for x in rk if x is not None]), "noise": noise_k,
                       "primary": k in primary}
    noise = max([util.median([half_range([slot[(b, a)]["values"][k] for b in paired]) or 0.0
                              for k in primary]) or 0.0 for a in (ref, cand)])
    aa_blocks = [b for b in paired if (b, dup) in slot]
    if aa_blocks:
        aa_r = [_agg([norm(slot[(b, dup)]["values"][k], direction) / norm(slot[(b, ref)]["values"][k], direction)
                      for k in primary if k in slot[(b, dup)]["values"]], "geomean") for b in aa_blocks]
        aa_r = [x for x in aa_r if x is not None]
        if aa_r:
            dev = [abs(x - 1.0) for x in aa_r]
            res["aa"] = {"n": len(aa_r), "bias": util.median(aa_r) - 1.0, "spread": util.median(dev),
                         "max_abs": max(dev), "ratios": aa_r}
            # the A/A difference measured alongside the comparison bounds what the comparison can resolve
            noise = max(noise, res["aa"]["spread"], abs(res["aa"]["bias"]))
    r = util.median(block_r)
    thr = max(metric["min_improve"], 2 * noise)
    n_pos = sum(1 for x in block_r if x > 1.0)
    kmin = k_min(len(block_r), vcfg.get("sign_p", 0.11))
    ref_vals = [_agg([norm(slot[(b, ref)]["values"][k], direction) for k in primary], "geomean")
                for b in sorted(paired, key=lambda b: slot[(b, ref)].get("t", 0))]
    cand_vals = [_agg([norm(slot[(b, cand)]["values"][k], direction) for k in primary], "geomean")
                 for b in sorted(paired, key=lambda b: slot[(b, cand)].get("t", 0))]
    strong = min(cand_vals) > max(ref_vals)
    drift_a = (ref_vals[-1] - ref_vals[0]) / (util.median(ref_vals) or 1.0)
    drift_b = (cand_vals[-1] - cand_vals[0]) / (util.median(cand_vals) or 1.0)
    regress = []
    for k, pc in per_case.items():
        lim = max(cfg["verify"]["max_case_regress"], 2 * (pc["noise"] or 0.0))
        if pc["r"] is not None and pc["r"] <= 1 - lim:
            regress.append({"key": k, "r": pc["r"], "limit": 1 - lim, "primary": pc["primary"]})
    res.update(r=r, noise=noise, thr=thr, n_pos=n_pos, k_min=kmin, strong=strong,
               block_r=block_r, per_case=per_case, regress_cases=regress,
               drift={"ref": drift_a, "cand": drift_b})
    mono = _monotone(ref_vals)
    drift_lim = max(metric["min_improve"], noise)
    if mono and abs(drift_a) > drift_lim and drift_b and (drift_a > 0) == (drift_b > 0):
        res.update(verdict="drift", reason="reference arm trends monotonically %+.2f%% over the run "
                   "(candidate %+.2f%%)" % (drift_a * 100, drift_b * 100))
    elif noise > max_noise:
        res.update(verdict="noisy", reason="noise %.4f > max %.4f" % (noise, max_noise))
    elif r >= 1 + thr and n_pos >= kmin:
        res.update(verdict="accepted")
    elif r >= 1 + thr:
        res.update(verdict="stack", reason="sign test %d/%d < %d" % (n_pos, len(block_r), kmin))
    elif r <= 1 - max(0.01, 2 * noise):
        res.update(verdict="regressed")
    else:
        res.update(verdict="flat")
    return res


def _monotone(xs: List[float]) -> bool:
    if len(xs) < 3:
        return False
    d = [b - a for a, b in zip(xs, xs[1:])]
    return all(x > 0 for x in d) or all(x < 0 for x in d)


def _dir_for(key: str, metric: Dict[str, Any]) -> str:
    """Secondary metrics: guess direction from the name (throughput-like = max)."""
    name = key.split("/", 1)[-1].lower()
    if any(s in name for s in ("throughput", "tok_s", "qps", "tflops", "gbps", "bw", "rps")):
        return "max"
    if any(s in name for s in ("latency", "ttft", "tpot", "itl", "_us", "_ms", "time", "e2e")):
        return "min"
    return metric["direction"]


def verify_key(artifact: Dict[str, Any], contract_hash: str, comparison: str) -> str:
    return util.hash_obj({"artifact": artifact, "contract": contract_hash, "cmp": comparison})


def prior_verdicts(task, key: str) -> List[Dict[str, Any]]:
    return [e for e in task.events.filter("verify")
            if e["data"].get("key") == key and e["data"].get("verdict") not in ("void", "aborted")]


def estimate_seconds(n_units: int, unit_s: Optional[float], retries: int = 2) -> Optional[float]:
    if not unit_s:
        return None
    return (n_units + retries) * unit_s


UnitFn = Callable[[str, int, int], Dict[str, Any]]


def run_design(task, verify_id: str, arms: Dict[str, str], blocks: int, unit_fn: UnitFn,
               max_void_retries: int, wait_s: float = 0.0, lane: Optional[str] = None,
               sleep: Callable[[float], None] = time.sleep, base_seed: int = 1000) -> List[Dict[str, Any]]:
    """Execute the pre-registered order; void units are retried (bounded) in place.

    arms maps a design letter (A/B or F/P/C) to an arm label used in unit records.
    """
    letters = list(arms.keys())
    units: List[Dict[str, Any]] = []
    retries = 0
    err_retries = int(((task.cfg.get("verify") or {}).get("max_error_retries", 1)) if task is not None else 1)
    consecutive_err: Dict[str, int] = {}
    for block, letter in order(letters, blocks, aa="R" in arms):
        arm = arms[letter]
        if task is not None and task.stopped():
            raise Refused("stopped by the user (steer --stop); finished units are kept")
        while True:
            seed = base_seed + block
            u = unit_fn(arm, block, seed)
            u.update(arm=arm, block=block, seed=seed, verify_id=verify_id, t=util.now_ts())
            task.events.append("unit", {k: u.get(k) for k in (
                "verify_id", "arm", "block", "seed", "status", "void_reason", "values", "artifact",
                "evidence", "duration_s", "run_id", "engage", "clock_phys", "work", "intensity")}, lane=lane)
            units.append(u)
            if u.get("status") == "ok":
                consecutive_err[arm] = 0
                break
            if u.get("status") == "error":
                # one-off failures (a startup crash, a port race on a shared host) are retried; the same
                # arm failing again in a row is a real failure
                consecutive_err[arm] = consecutive_err.get(arm, 0) + 1
                if consecutive_err[arm] > err_retries:
                    raise Refused("unit failed %d times in a row (%s); not retried further: %s" % (
                        consecutive_err[arm], arm, u.get("void_reason") or u.get("error")), code=1)
            retries += 1
            if retries > max_void_retries:
                return units
            if wait_s:
                sleep(wait_s)
    return units


def real_but_small(d: Dict[str, Any]) -> bool:
    """A flat verdict whose gain is consistent (sign test passes) and well above the noise:
    real, only below metric.min_improve."""
    r, noise = d.get("r"), d.get("noise") or 0.0
    return (d.get("verdict") == "flat" and r is not None and r > 1.0 and (r - 1.0) > 2 * noise
            and (d.get("n_pos") or 0) >= (d.get("k_min") or 1 << 30))


SMALL_GAIN_HINT = ("真实但低于 metric.min_improve：不要重测，也不要事后降门槛。两条正路：1）撤回本计划"
                   "（ms drop --why），保留 lane，和下一项改动合并成一个里程碑再验收；2）如果这个量级本来就是目标，"
                   "下一个计划之前用 doom set metric.min_improve=<值> --why 记一次球门变动（报告会列出）")
