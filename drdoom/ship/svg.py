"""Hand-written SVG charts (stdlib only, no matplotlib).

Five chart types used by the reports (spec §7):
  stacked_bars  per-round mutually exclusive time partition
  trajectory    official milestone numbers with a noise band
  ab_dots       per-unit A/B distribution (accepted vs stack is visible from the block pairing lines)
  timeline      per-stream intervals of one representative step (overlap before/after)
  scatter       expected vs measured with the y = x line

Every function returns a complete, standalone SVG document as a string.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948", "#b07aa1",
           "#ff9da7", "#9c755f", "#bab0ac"]
CAT_COLORS = {"compute": "#4e79a7", "comm": "#e15759", "exposed_comm": "#e15759", "sdma": "#59a14f",
              "copy": "#76b7b2", "idle": "#bab0ac", "launch": "#edc948", "other": "#9c755f"}
VERDICT_COLORS = {"accepted": "#2e7d32", "stack": "#ef6c00", "regressed": "#c62828", "flat": "#616161",
                  "noisy": "#8e24aa", "drift": "#8e24aa", "void": "#9e9e9e"}
FONT = "font-family=\"sans-serif\""


def esc(text: Any) -> str:
    return escape(str(text), {'"': "&quot;"})


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1000:
        return "%.0f" % v
    if a >= 10:
        return "%.1f" % v
    if a >= 1:
        return "%.2f" % v
    return "%.3g" % v


def nice_ticks(lo: float, hi: float, n: int = 5) -> List[float]:
    if hi < lo:
        lo, hi = hi, lo
    if hi - lo < 1e-12:
        pad = abs(hi) * 0.05 or 1.0
        lo, hi = lo - pad, hi + pad
    raw = (hi - lo) / max(1, n)
    mag = 10 ** math.floor(math.log10(raw))
    step = mag
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            step = m * mag
            break
    start = math.floor(lo / step) * step
    ticks: List[float] = []
    v = start
    while len(ticks) < 50:
        ticks.append(round(v, 10))
        if v >= hi - 1e-12:
            break
        v += step
    return ticks


def _doc(w: int, h: int, body: List[str], title: Optional[str] = None) -> str:
    head = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" %s font-size="12">'
            % (w, h, w, h, FONT), '<rect x="0" y="0" width="%d" height="%d" fill="#ffffff"/>' % (w, h)]
    if title:
        head.append('<text x="%d" y="20" text-anchor="middle" font-size="14" font-weight="bold">%s</text>'
                    % (w // 2, esc(title)))
    return "\n".join(head + body + ["</svg>"]) + "\n"


def _empty(title: Optional[str], msg: str = "无数据", w: int = 480, h: int = 120) -> str:
    return _doc(w, h, ['<text x="%d" y="%d" text-anchor="middle" fill="#757575">%s</text>'
                       % (w // 2, h // 2 + 10, esc(msg))], title)


class _Axis:
    """Linear mapping of a value range onto pixel coordinates."""

    def __init__(self, lo: float, hi: float, p0: float, p1: float):
        if hi - lo < 1e-12:
            pad = abs(hi) * 0.05 or 1.0
            lo, hi = lo - pad, hi + pad
        self.lo, self.hi, self.p0, self.p1 = lo, hi, p0, p1

    def __call__(self, v: float) -> float:
        return self.p0 + (v - self.lo) / (self.hi - self.lo) * (self.p1 - self.p0)


def tick_fmt(ticks: Sequence[float]):
    """Formatter with just enough decimals to tell the ticks apart (1.025 not 1.02)."""
    for d in range(0, 7):
        if all(abs(float("%.*f" % (d, t)) - t) < 1e-9 * max(1.0, abs(t)) for t in ticks):
            return lambda t, d=d: "%.*f" % (d, t)
    return _fmt


def _y_axis(body: List[str], ax: _Axis, x0: float, x1: float, ticks: Sequence[float], label: str = "",
            fmt=None) -> None:
    fmt = fmt or tick_fmt(ticks)
    for t in ticks:
        if t < ax.lo - 1e-9 or t > ax.hi + 1e-9:
            continue
        y = ax(t)
        body.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#e0e0e0"/>' % (x0, y, x1, y))
        body.append('<text x="%.1f" y="%.1f" text-anchor="end" fill="#424242">%s</text>' % (x0 - 4, y + 4, esc(fmt(t))))
    if label:
        ym = (ax.p0 + ax.p1) / 2
        body.append('<text x="14" y="%.1f" text-anchor="middle" transform="rotate(-90 14 %.1f)" fill="#424242">%s</text>'
                    % (ym, ym, esc(label)))


def _legend(body: List[str], items: Sequence[Tuple[str, str]], x: float, y: float, max_w: float) -> float:
    cx, cy = x, y
    for name, color in items:
        wlen = 18 + 7 * len(str(name))
        if cx + wlen > x + max_w and cx > x:
            cx, cy = x, cy + 16
        body.append('<rect x="%.1f" y="%.1f" width="10" height="10" fill="%s"/>' % (cx, cy - 9, color))
        body.append('<text x="%.1f" y="%.1f" fill="#212121">%s</text>' % (cx + 14, cy, esc(name)))
        cx += wlen + 10
    return cy


# ---------------------------------------------------------------- 1. stacked bars
def stacked_bars(rounds: Sequence[Dict[str, Any]], title: Optional[str] = "各轮时间分解",
                 width: int = 640, height: int = 360, tolerance: float = 0.05) -> str:
    """rounds: [{label, parts: {name: frac}}]; parts must be a mutually exclusive partition (sum <= 1)."""
    if not rounds:
        return _empty(title)
    names: List[str] = []
    for r in rounds:
        s = sum(float(v) for v in (r.get("parts") or {}).values())
        if s > 1.0 + tolerance:
            raise ValueError("round %r: parts sum to %.3f > 1 (not a mutually exclusive partition)"
                             % (r.get("label"), s))
        for k in (r.get("parts") or {}):
            if k not in names:
                names.append(k)
    rest = "未归类"
    if any(sum(float(v) for v in (r.get("parts") or {}).values()) < 0.98 for r in rounds):
        rounds = [dict(r, parts=dict(r.get("parts") or {}, **{rest: max(0.0, 1.0 - sum(float(v) for v in (r.get("parts") or {}).values()))}))
                  for r in rounds]
        names.append(rest)
    colors = {n: CAT_COLORS.get(n, PALETTE[i % len(PALETTE)]) for i, n in enumerate(names)}
    colors[rest] = "#eeeeee"
    left, right, top, bottom = 60, 20, 36, 70
    ax = _Axis(0.0, 1.0, height - bottom, top)
    body: List[str] = []
    _y_axis(body, ax, left, width - right, [0, 0.25, 0.5, 0.75, 1.0], "占比", fmt=lambda t: "%d%%" % round(t * 100))
    slot = (width - left - right) / len(rounds)
    bw = min(60.0, slot * 0.6)
    for i, r in enumerate(rounds):
        x = left + slot * i + (slot - bw) / 2
        acc = 0.0
        for n in names:
            v = float((r.get("parts") or {}).get(n, 0.0))
            if v <= 0:
                continue
            y1, y0 = ax(acc + v), ax(acc)
            body.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s"><title>%s: %.1f%%</title></rect>'
                        % (x, y1, bw, max(0.0, y0 - y1), colors[n], esc(n), v * 100))
            if y0 - y1 >= 14:
                body.append('<text x="%.1f" y="%.1f" text-anchor="middle" fill="%s" font-size="10">%d%%</text>'
                            % (x + bw / 2, (y0 + y1) / 2 + 4, "#616161" if n == rest else "#ffffff", round(v * 100)))
            acc += v
        body.append('<text x="%.1f" y="%.1f" text-anchor="middle">%s</text>'
                    % (x + bw / 2, height - bottom + 16, esc(r.get("label", ""))))
    _legend(body, [(n, colors[n]) for n in names], left, height - bottom + 40, width - left - right)
    return _doc(width, height, body, title)


# ---------------------------------------------------------------- 2. trajectory
def trajectory(points: Sequence[Dict[str, Any]], title: Optional[str] = "性能轨迹",
               ylabel: str = "相对基线（越大越好）", baseline: Optional[float] = 1.0,
               width: int = 640, height: int = 340, as_pct: Optional[bool] = None) -> str:
    """points: [{label, value, lo, hi}] (lo/hi optional: the noise band).

    With ``baseline == 1.0`` values are ratios and point labels are shown as gains (+10.4%)."""
    as_pct = (baseline == 1.0) if as_pct is None else as_pct
    lab = (lambda r: "%+.1f%%" % ((r - 1.0) * 100)) if as_pct else _fmt
    pts = [p for p in points if p.get("value") is not None]
    if not pts:
        return _empty(title)
    vals: List[float] = []
    for p in pts:
        vals += [float(p["value"]), float(p.get("lo", p["value"])), float(p.get("hi", p["value"]))]
    if baseline is not None:
        vals.append(baseline)
    ticks = nice_ticks(min(vals), max(vals))
    left, right, top, bottom = 70, 20, 36, 50
    ax = _Axis(ticks[0], ticks[-1], height - bottom, top)
    body: List[str] = []
    _y_axis(body, ax, left, width - right, ticks, ylabel)
    slot = (width - left - right) / len(pts)
    xs = [left + slot * (i + 0.5) for i in range(len(pts))]
    upper = ["%.1f,%.1f" % (x, ax(float(p.get("hi", p["value"])))) for x, p in zip(xs, pts)]
    lower = ["%.1f,%.1f" % (x, ax(float(p.get("lo", p["value"])))) for x, p in zip(xs, pts)]
    body.append('<polygon points="%s" fill="#4e79a7" fill-opacity="0.15" stroke="none"/>'
                % " ".join(upper + list(reversed(lower))))
    if baseline is not None:
        y = ax(baseline)
        body.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#9e9e9e" stroke-dasharray="4,3"/>'
                    % (left, y, width - right, y))
    body.append('<polyline points="%s" fill="none" stroke="#4e79a7" stroke-width="2"/>'
                % " ".join("%.1f,%.1f" % (x, ax(float(p["value"]))) for x, p in zip(xs, pts)))
    for x, p in zip(xs, pts):
        v = float(p["value"])
        lo, hi = float(p.get("lo", v)), float(p.get("hi", v))
        body.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#4e79a7"/>' % (x, ax(lo), x, ax(hi)))
        color = VERDICT_COLORS.get(str(p.get("verdict", "")), "#4e79a7")
        body.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s"><title>%s: %s</title></circle>'
                    % (x, ax(v), color, esc(p.get("label", "")), esc(_fmt(v))))
        body.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-size="10">%s</text>' % (x + 4, ax(v) - 8, esc(lab(v))))
        body.append('<text x="%.1f" y="%.1f" text-anchor="middle">%s</text>' % (x, height - bottom + 18, esc(p.get("label", ""))))
    return _doc(width, height, body, title)


# ---------------------------------------------------------------- 3. A/B dots
def ab_dots(units: Sequence[Dict[str, Any]], title: Optional[str] = "A/B 单元分布",
            verdict: Optional[str] = None, ylabel: str = "相对参考臂（越大越好）",
            arm_order: Optional[Sequence[str]] = None, width: int = 520, height: int = 340) -> str:
    """units: [{arm, block, value, status}]. One dot per unit; void units are hollow grey.

    Units of the same block are connected (paired design): all lines rising = consistent sign (accepted),
    mixed rising/falling lines with a positive median = ``stack``.
    """
    if not units:
        return _empty(title)
    arms: List[str] = list(arm_order or [])
    for u in units:
        if u.get("arm") not in arms:
            arms.append(u.get("arm"))
    vals = [float(u["value"]) for u in units if u.get("value") is not None]
    if not vals:
        return _empty(title)
    ticks = nice_ticks(min(vals), max(vals))
    left, right, top, bottom = 70, 20, 44, 46
    ax = _Axis(ticks[0], ticks[-1], height - bottom, top)
    body: List[str] = []
    _y_axis(body, ax, left, width - right, ticks, ylabel)
    slot = (width - left - right) / max(1, len(arms))
    xarm = {a: left + slot * (i + 0.5) for i, a in enumerate(arms)}
    blocks = sorted({u.get("block") for u in units}, key=lambda b: (str(type(b)), b))
    nb = max(1, len(blocks))
    jit = {b: (i - (nb - 1) / 2.0) * min(10.0, slot * 0.5 / nb) for i, b in enumerate(blocks)}
    # block pairing lines between consecutive arms (ok units only)
    by_block: Dict[Any, Dict[str, List[float]]] = {}
    for u in units:
        if u.get("status", "ok") == "ok" and u.get("value") is not None:
            by_block.setdefault(u.get("block"), {}).setdefault(u.get("arm"), []).append(float(u["value"]))
    up = down = 0
    for b, per in by_block.items():
        for a0, a1 in zip(arms, arms[1:]):
            if a0 in per and a1 in per:
                v0 = sum(per[a0]) / len(per[a0])
                v1 = sum(per[a1]) / len(per[a1])
                rising = v1 > v0
                up += rising
                down += not rising
                body.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-opacity="0.6"/>'
                            % (xarm[a0] + jit[b], ax(v0), xarm[a1] + jit[b], ax(v1), "#43a047" if rising else "#e53935"))
    for u in units:
        if u.get("value") is None:
            continue
        x, y = xarm[u.get("arm")] + jit.get(u.get("block"), 0), ax(float(u["value"]))
        tip = "%s 块%s %s %s" % (u.get("arm"), u.get("block"), _fmt(float(u["value"])), u.get("status", "ok"))
        if u.get("status", "ok") == "ok":
            body.append('<circle cx="%.1f" cy="%.1f" r="4.5" fill="#4e79a7"><title>%s</title></circle>' % (x, y, esc(tip)))
        else:
            body.append('<circle cx="%.1f" cy="%.1f" r="4.5" fill="none" stroke="#9e9e9e" stroke-width="1.5">'
                        '<title>%s</title></circle>' % (x, y, esc(tip)))
    for a in arms:
        body.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-weight="bold">%s</text>'
                    % (xarm[a], height - bottom + 18, esc(a)))
    if verdict:
        color = VERDICT_COLORS.get(verdict, "#616161")
        body.append('<rect x="%d" y="28" width="%d" height="16" rx="3" fill="%s"/>' % (width - 150, 130, color))
        body.append('<text x="%d" y="40" text-anchor="middle" fill="#ffffff">%s</text>' % (width - 85, esc(verdict)))
    body.append('<text x="%d" y="%d" fill="#616161" font-size="10">块配对：%d 升 / %d 降（空心 = void）</text>'
                % (left, height - 8, up, down))
    return _doc(width, height, body, title)


# ---------------------------------------------------------------- 4. timeline
def timeline(rows: Sequence[Dict[str, Any]], title: Optional[str] = "时间线（代表性 step）",
             unit: str = "us", width: int = 760, row_h: int = 26) -> str:
    """rows: [{stream, intervals: [(start, dur, name, cat)]}]."""
    spans = [(float(iv[0]), float(iv[0]) + float(iv[1])) for r in rows for iv in r.get("intervals", [])]
    if not spans:
        return _empty(title)
    t0, t1 = min(s for s, _ in spans), max(e for _, e in spans)
    left, right, top = 120, 20, 36
    height = top + row_h * len(rows) + 60
    ax = _Axis(t0, t1, left, width - right)
    body: List[str] = []
    cats: List[str] = []
    for i, r in enumerate(rows):
        y = top + i * row_h
        body.append('<text x="%d" y="%.1f" text-anchor="end">%s</text>' % (left - 6, y + row_h * 0.65, esc(r.get("stream", ""))))
        body.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#eeeeee"/>' % (left, y + row_h, width - right, y + row_h))
        for iv in r.get("intervals", []):
            start, dur = float(iv[0]), float(iv[1])
            name = iv[2] if len(iv) > 2 else ""
            cat = iv[3] if len(iv) > 3 else "other"
            if cat not in cats:
                cats.append(cat)
            color = CAT_COLORS.get(cat, PALETTE[cats.index(cat) % len(PALETTE)])
            x0, x1 = ax(start), ax(start + dur)
            body.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s"><title>%s (%s) %s%s</title></rect>'
                        % (x0, y + 3, max(0.5, x1 - x0), row_h - 6, color, esc(name), esc(cat), esc(_fmt(dur)), esc(unit)))
    ya = top + row_h * len(rows)
    xt = [t for t in nice_ticks(t0, t1, 6) if t0 - 1e-9 <= t <= t1 + 1e-9]
    tf = tick_fmt([t - t0 for t in xt])
    for t in xt:
        body.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-size="10" fill="#616161">%s</text>'
                    % (ax(t), ya + 14, esc(tf(t - t0))))
    body.append('<text x="%d" y="%.1f" text-anchor="end" font-size="10" fill="#616161">%s</text>' % (width - right, ya + 28, esc(unit)))
    _legend(body, [(c, CAT_COLORS.get(c, PALETTE[i % len(PALETTE)])) for i, c in enumerate(cats)], left, ya + 44,
            width - left - right)
    return _doc(width, height, body, title)


# ---------------------------------------------------------------- 5. scatter
def scatter(points: Sequence[Dict[str, Any]], title: Optional[str] = "预测 vs 实测",
            xlabel: str = "预测收益 %", ylabel: str = "实测收益 %", width: int = 480, height: int = 420) -> str:
    """points: [{label, expect, measured}]; the dashed diagonal is y = x."""
    pts = [p for p in points if p.get("expect") is not None and p.get("measured") is not None]
    if not pts:
        return _empty(title)
    vals = [float(p["expect"]) for p in pts] + [float(p["measured"]) for p in pts] + [0.0]
    ticks = nice_ticks(min(vals), max(vals))
    left, right, top, bottom = 70, 24, 36, 50
    ay = _Axis(ticks[0], ticks[-1], height - bottom, top)
    ax = _Axis(ticks[0], ticks[-1], left, width - right)
    body: List[str] = []
    _y_axis(body, ay, left, width - right, ticks, ylabel)
    tf = tick_fmt(ticks)
    for t in ticks:
        body.append('<text x="%.1f" y="%d" text-anchor="middle" fill="#424242">%s</text>' % (ax(t), height - bottom + 16, esc(tf(t))))
    body.append('<text x="%.1f" y="%d" text-anchor="middle" fill="#424242">%s</text>'
                % ((left + width - right) / 2, height - 10, esc(xlabel)))
    body.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#9e9e9e" stroke-dasharray="5,4"><title>y = x</title></line>'
                % (ax(ticks[0]), ay(ticks[0]), ax(ticks[-1]), ay(ticks[-1])))
    for p in pts:
        x, y = ax(float(p["expect"])), ay(float(p["measured"]))
        color = VERDICT_COLORS.get(str(p.get("verdict", "")), "#4e79a7")
        body.append('<circle cx="%.1f" cy="%.1f" r="5" fill="%s"><title>%s 预测 %s 实测 %s</title></circle>'
                    % (x, y, color, esc(p.get("label", "")), esc(_fmt(float(p["expect"]))), esc(_fmt(float(p["measured"])))))
        body.append('<text x="%.1f" y="%.1f" font-size="11">%s</text>' % (x + 7, y - 6, esc(p.get("label", ""))))
    return _doc(width, height, body, title)


def write(path: str, svg_text: str) -> str:
    from drdoom import util

    util.write_text(path, svg_text)
    return path


__all__ = ["stacked_bars", "trajectory", "ab_dots", "timeline", "scatter", "nice_ticks", "esc", "write"]
