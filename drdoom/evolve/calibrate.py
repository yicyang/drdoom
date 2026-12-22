"""Calibration from past tasks: how much of a predicted gain materializes, how often a direction is
accepted, how far self-tests sit from official numbers. Advice only: nothing here changes a verdict."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from drdoom.evolve import history
from drdoom.util import median

PRIOR_WEIGHT = 4.0  # pseudo-observations at "the prediction is right" (StackEvolve uses nu0 = 4)
MIN_GROUP = 3
MIN_BACKTEST = 5
CLIP = 3.0


def _ratio(o: Dict[str, Any]) -> float:
    return max(-CLIP, min(CLIP, o["gain"] / o["expect"]))


def shrink(ratios: List[float]) -> float:
    """Median realized / predicted, pulled toward 1.0 when there are few observations."""
    w = len(ratios) / (len(ratios) + PRIOR_WEIGHT)
    return w * median(ratios) + (1.0 - w)


def wilson(k: int, n: int, z: float = 1.645) -> Tuple[float, float]:
    """90% interval of a success rate; honest at the sample sizes we have."""
    if not n:
        return 0.0, 1.0
    p, d = k / float(n), 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _group(obs: List[Dict[str, Any]], level: str, category: Optional[str], informed: bool
           ) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Most specific group with enough data from at least two tasks (repeats inside one task are not
    independent). Predictions made after a self-test never mix with blind ones."""
    same = [o for o in obs if o["informed"] == informed]
    kind = "自测后填写" if informed else "未自测的预测"
    tiers = [("%s / %s" % (category, kind), [o for o in same if category and o["category"] == category]),
             ("%s 级 / %s" % (level, kind), [o for o in same if o["level"] == level]),
             ("全部 / %s" % kind, same)]
    return next(((name, g) for name, g in tiers
                 if len(g) >= MIN_GROUP and len({o["task"] for o in g}) >= 2), (None, []))


def backtest(obs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Leave one task out: would the correction have beaten the raw prediction? It must earn its use."""
    raw, cal = [], []
    for o in obs:
        _, g = _group([x for x in obs if x["task"] != o["task"]], o["level"], o["category"], o["informed"])
        if g:
            raw.append(abs(o["expect"] - o["gain"]))
            cal.append(abs(o["expect"] * shrink([_ratio(x) for x in g]) - o["gain"]))
    n = len(raw)
    res: Dict[str, Any] = {"n": n, "mae_raw": sum(raw) / n if n else None,
                           "mae_calibrated": sum(cal) / n if n else None}
    # a real improvement: at least a tenth of the error, and more than 0.1 percentage points
    res["trusted"] = n >= MIN_BACKTEST and res["mae_raw"] - res["mae_calibrated"] > max(0.1 * res["mae_raw"], 0.001)
    return res


def observations(hist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [o for h in hist for o in history.outcomes(h) if history.usable(o)]


def prior(hist: List[Dict[str, Any]], expect: Optional[float], level: str, category: Optional[str],
          informed: bool, threshold: float = 0.0) -> Dict[str, Any]:
    """What history says about a prediction. ``threshold`` is the gain needed for ``accepted``."""
    obs = observations(hist)
    scope, g = _group(obs, level, category, informed)
    if not g or not expect or expect <= 0:
        return {"n": len(g), "scope": scope}
    ratio = shrink([_ratio(o) for o in g])
    k = sum(1 for o in g if o["verdict"] == "accepted")
    lo, hi = wilson(k, len(g))
    bt = backtest(obs)
    return {"n": len(g), "scope": scope, "ratio": ratio, "calibrated": expect * ratio,
            "accepted": k, "accept_lo": lo, "accept_hi": hi, "backtest": bt, "trusted": bt["trusted"],
            "below_threshold": bool(bt["trusted"] and expect >= threshold > expect * ratio)}


def self_test_bias(hist: List[Dict[str, Any]]) -> Dict[str, Any]:
    """log(self-test / official), both against the frozen baseline."""
    rows = [{"task": o["task"], "n": o["n"], "bench": o["self_bench"], "self_r": o["self_r"],
             "official": o["official_cum"], "dev": math.log(o["self_r"] / o["official_cum"])}
            for h in hist for o in history.outcomes(h) if o.get("self_r") and o.get("official_cum")]
    dev = [r["dev"] for r in rows]
    return {"n": len(rows), "rows": rows, "median": median(dev) if dev else None,
            "median_abs": median([abs(x) for x in dev]) if dev else None,
            "worst": max(rows, key=lambda r: abs(r["dev"])) if rows else None}


def prior_text(p: Dict[str, Any]) -> str:
    if p.get("ratio") is None:
        return ""
    s = "历史校准（%s，%d 次）：实测约为预测的 %.2f×，按此修正后约 %+.1f%%；通过验收 %d/%d（90%% 区间 %.0f–%.0f%%）" % (
        p["scope"], p["n"], p["ratio"], p["calibrated"] * 100, p["accepted"], p["n"],
        p["accept_lo"] * 100, p["accept_hi"] * 100)
    if not p["trusted"]:
        s += "\n  仅供参考：留一任务回测 %d 次，样本不足，或修正后的误差没有小于原预测" % p["backtest"]["n"]
    elif p["below_threshold"]:
        s += "\n  注意：修正后低于验收门槛，建议先在 lane 上自测，或换更便宜的层级筛选，再做官方验收"
    return s
