"""Stage learning report ``LEARN-R<k>.md`` (spec §7).

Numbers and charts come from the event log; the agent only writes the narrative
(``notes/learn-R<k>.md``, sections 1-7). Experimental result numbers in the narrative must be typed
placeholders, e.g. ``{{M3:serving:c16:tpot_ms:r_inc}}``, rendered as ``+10.4%（accepted, strong）``.

Placeholder grammar: ``{{[task:]scope:level:case:metric:stat}}``
  scope  ``M<n>`` milestone | ``R<k>`` round | ``F`` frozen baseline
  case   case name or ``*`` (aggregate);  metric  metric name or ``*``
  stat   M: r_inc r_cum noise_inc noise_cum thr_inc thr_cum npos_inc npos_cum expect med_<ARM>[_inc|_cum]
         R: r_cum noise_cum r_chain        F: value noise_floor
"""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from drdoom import util
from drdoom.ship import (
    WARN_VERDICTS,
    View,
    as_ratio,
    fmt_noise,
    fmt_ratio,
    fmt_value,
    gain_pct,
    learn_round,
    md_table,
    svg,
    unit_of,
    verdict_text,
)
from drdoom.ship import view as make_view

REPO_ROOT = util.REPO_ROOT
TEMPLATE = os.path.join(REPO_ROOT, "templates", "LEARN.md")

PLACEHOLDER = re.compile(r"\{\{\s*([^{}@\s][^{}]*?)\s*\}\}")
SLOT = re.compile(r"\{\{@([\w:.-]+)\}\}")
SECTION_TITLES = {1: "一句话结论", 2: "问题画像", 3: "做了什么、为什么有效", 4: "试过但没用的（死路）",
                  5: "预测 vs 实测", 6: "可迁移的结论", 7: "延伸阅读"}
LIMITS = {1: 80, 2: 400, 3: 400, 4: 400, 5: 400, 6: 400}
DEADEND_LIMIT = 150

# ---------------------------------------------------------------- placeholder parsing / rendering
_SCOPE = re.compile(r"^(M\d+|R\d+|F)$")
_STAT = re.compile(r"^(r_inc|r_cum|noise_inc|noise_cum|thr_inc|thr_cum|npos_inc|npos_cum|expect|r_chain|value|"
                   r"noise_floor|med_[A-Z](?:_inc|_cum)?)$")


def parse_ref(body: str) -> Dict[str, str]:
    """Parse the inside of ``{{...}}``; raises ValueError with a Chinese message when malformed."""
    parts = [p.strip() for p in body.split(":")]
    if len(parts) == 5:
        parts = [""] + parts
    if len(parts) != 6 or not all(parts[1:]):
        raise ValueError("占位符应为 {{[任务:]M<n>|R<k>|F:层级:case:指标:统计量}}，得到 {{%s}}" % body)
    task, scope, level, case, metric, stat = parts
    if not _SCOPE.match(scope):
        raise ValueError("占位符范围 %r 无效（应为 M<n> / R<k> / F）" % scope)
    if not _STAT.match(stat):
        raise ValueError("占位符统计量 %r 无效" % stat)
    return {"task": task, "scope": scope, "level": level, "case": case, "metric": metric, "stat": stat, "raw": body}


def _per_case(v: Dict[str, Any], case: str, metric: str) -> Optional[Dict[str, Any]]:
    if case == "*" and metric in ("*", ""):
        return {"r": v.get("r"), "noise": v.get("noise"), "verdict": v.get("verdict"), "strong": v.get("strong")}
    pc = v.get("per_case") or {}
    x: Any = None
    if case == "*":
        x = pc.get(metric)
    elif "%s/%s" % (case, metric) in pc:
        x = pc["%s/%s" % (case, metric)]
    elif isinstance(pc.get(case), dict) and metric in pc[case]:
        x = pc[case][metric]
    elif metric == "*" and case in pc:
        x = pc[case]
    if x is None:
        return None
    if isinstance(x, (int, float)):
        x = {"r": float(x)}
    if not isinstance(x, dict) or x.get("r") is None:
        return None
    out = dict(x)
    keys = {c.get("key") for c in v.get("regress_cases") or [] if isinstance(c, dict)}
    out["regress"] = bool(keys & {"%s/%s" % (case, metric), case})
    if len(pc) > 1 or out["regress"]:
        # one case among several has no verdict of its own: never borrow the aggregate one
        out["per_case"] = True
    else:
        out.setdefault("verdict", v.get("verdict"))
        out.setdefault("strong", v.get("strong"))
    return out


class Resolver:
    """Resolve typed placeholders against a View. ``loader(task_id) -> View`` resolves cross-task refs."""

    def __init__(self, v: View, loader: Optional[Callable[[str], Optional[View]]] = None):
        self.v = v
        self.loader = loader

    def _levels(self, v: View) -> List[str]:
        m = (v.cfg or {}).get("metric") or {}
        lv = [m.get("level")] + list(m.get("screen_levels") or [])
        return [x for x in lv if x]

    def resolve(self, ref: Dict[str, str]) -> Tuple[str, bool]:
        """Return (text, warn). Raises ValueError (Chinese reason) when the value cannot be found."""
        v = self.v
        if ref["task"] and ref["task"] != v.task_id:
            other = self.loader(ref["task"]) if self.loader else None
            if other is None:
                raise ValueError("找不到任务 %s" % ref["task"])
            v = other
        levels = self._levels(v)
        scope, level, case, metric, stat = ref["scope"], ref["level"], ref["case"], ref["metric"], ref["stat"]
        if levels and level not in levels:
            raise ValueError("层级 %s 不是该任务的测量层级（%s）" % (level, "/".join(levels)))
        key = "%s/%s" % (case, metric)
        if scope == "F":
            fr = v.freeze
            if not fr:
                raise ValueError("任务尚未 freeze")
            if stat == "noise_floor":
                return fmt_noise(fr.get("noise_floor")) + "（基线噪声底）", False
            if stat == "value":
                val = (fr.get("values") or {}).get(key)
                if val is None:
                    raise ValueError("freeze 里没有 %s" % key)
                return fmt_value(float(val), unit_of(key, fr.get("units"))) + "（冻结基线）", False
            raise ValueError("F 范围只支持 value / noise_floor")
        if scope.startswith("R"):
            k = int(scope[1:])
            end = v.round_seq(k)
            if stat in ("r_cum", "noise_cum"):
                cv = v.latest_cum(end)
                if not cv:
                    raise ValueError("第 %d 轮没有累计验收（verify kind=cum）" % k)
                self._check_level(cv, level)
                pc = _per_case(cv, case, metric)
                if not pc:
                    raise ValueError("累计验收 %s 里没有 %s" % (cv.get("verify_id"), key))
                return self._fmt_r(pc, stat)
            if stat == "r_chain":
                r, used = v.chain_inc(end)
                if r is None:
                    raise ValueError("第 %d 轮没有已接受的增量验收" % k)
                return "%s（推算：%s 增量连乘）" % (fmt_ratio(r), "×".join("M%d" % n for n in used)), False
            raise ValueError("R 范围只支持 r_cum / noise_cum / r_chain")
        n = int(scope[1:])
        ms = v.milestones.get(n)
        if not ms:
            raise ValueError("没有里程碑 M%d" % n)
        if stat == "expect":
            r = as_ratio(ms.get("expect"))
            if r is None:
                raise ValueError("M%d 没有登记预测（--expect）" % n)
            return "%s（预测）" % fmt_ratio(r), False
        if stat.startswith("med_"):
            parts = stat.split("_")
            arm = parts[1]
            kinds = [parts[2]] if len(parts) > 2 else (["inc", "cum"] if arm != "F" else ["cum", "inc"])
            for kd in kinds:
                vv = v.ms_verify(n, kd)
                if not vv:
                    continue
                self._check_level(vv, level)
                med = v.arm_median(str(vv.get("verify_id")), arm, key)
                if med is not None:
                    unit = unit_of(key, (v.freeze or {}).get("units"))
                    warn = vv.get("verdict") in WARN_VERDICTS
                    return "%s%s（%s 臂中位数，%s）" % ("⚠️" if warn else "", fmt_value(med, unit), arm,
                                                   verdict_text(vv.get("verdict"), bool(vv.get("strong"))) or "无判定"), warn
            raise ValueError("M%d 的验收单元里没有 %s 臂的 %s" % (n, arm, key))
        if stat not in ("r_inc", "r_cum", "noise_inc", "noise_cum", "thr_inc", "thr_cum", "npos_inc", "npos_cum"):
            raise ValueError("M 范围不支持统计量 %s" % stat)
        kind = stat.rsplit("_", 1)[1]
        vv = v.ms_verify(n, kind)
        if vv:
            self._check_level(vv, level)
            pc = _per_case(vv, case, metric)
            if not pc:
                raise ValueError("M%d 的 %s 验收里没有 %s" % (n, kind, key))
            if stat.startswith("npos"):
                return "%s/%s 块同向（k_min=%s）" % (vv.get("n_pos"), vv.get("n_blocks"), vv.get("k_min")), False
            return self._fmt_r(pc, stat, thr=vv.get("thr"))
        meas = v.ms_measured(n, kind)
        if meas["r"] is None or case != "*":
            raise ValueError("M%d 没有 %s 验收数据（%s）" % (n, kind, key))
        return self._fmt_r(meas, stat)

    @staticmethod
    def _check_level(vv: Dict[str, Any], level: str) -> None:
        if vv.get("level") and vv.get("level") != level:
            raise ValueError("验收 %s 的层级是 %s，不是 %s" % (vv.get("verify_id"), vv.get("level"), level))

    @staticmethod
    def _fmt_r(pc: Dict[str, Any], stat: str, thr: Any = None) -> Tuple[str, bool]:
        verdict = pc.get("verdict")
        warn = verdict in WARN_VERDICTS
        if stat.startswith("noise"):
            return fmt_noise(pc.get("noise")), warn
        if stat.startswith("thr"):
            return ("+%.1f%%（判定阈值）" % (float(thr) * 100)) if thr is not None else "n/a", False
        r = as_ratio(pc.get("r"))
        if pc.get("per_case"):
            tag = "逐 case 回退" if pc.get("regress") else "逐 case"
        else:
            tag = verdict_text(verdict, bool(pc.get("strong"))).replace("⚠️ ", "")
        text = "%s（%s）" % (fmt_ratio(r), tag) if tag else fmt_ratio(r)
        if verdict == "stack":
            text = "⚠️%s（stack：未确认的假设，不是收益）" % fmt_ratio(r)
        elif warn:
            text = "⚠️" + text
        return text, warn


def render(text: str, resolver: Resolver) -> Tuple[str, List[Dict[str, Any]]]:
    """Replace placeholders; returns (rendered, problems). Unresolved refs are rendered visibly."""
    problems: List[Dict[str, Any]] = []

    def sub(m: "re.Match[str]") -> str:
        body = m.group(1)
        try:
            ref = parse_ref(body)
            out, warn = resolver.resolve(ref)
            if warn:
                problems.append({"ref": body, "rule": "warn_verdict", "msg": "引用了 stack/void 等未确认的值：%s" % out})
            return out
        except ValueError as e:
            problems.append({"ref": body, "rule": "unresolved", "msg": str(e)})
            return "⟦未解析：%s — %s⟧" % (body, e)

    return PLACEHOLDER.sub(sub, text), problems


# ---------------------------------------------------------------- check (bare numbers, word limits)
_NUM = r"(?<![A-Za-z0-9_.])[+\-−±~～]?\d+(?:\.\d+)?"
_RULES = [
    ("percent", re.compile(_NUM + r"\s*(?:%|％|个百分点)")),
    ("multiplier", re.compile(_NUM + r"\s*(?:[x×]|倍)(?![A-Za-z0-9])")),
    ("multiplier", re.compile(r"(?<![A-Za-z0-9_])(?:×\s?\d+(?:\.\d+)?|x\d+\.\d+)(?![\w.])")),
    ("unit", re.compile(_NUM + r"\s*[KkMG]?\s*(?:µs|μs|us|ns|ms|sec|secs|s|min|GB/s|TB/s|MB/s|GiB/s|TFLOPS|TFLOP/s|"
                               r"GFLOPS|tok/s|tokens/s|token/s|req/s|qps|QPS|毫秒|微秒|纳秒|秒|分钟|小时)(?![A-Za-z/])")),
    ("cn_number", re.compile(r"[零一二三四五六七八九十百千万两半几]+(?:点[零一二三四五六七八九]+)?\s*"
                             r"(?:倍|个百分点|毫秒|微秒|纳秒|秒钟|秒|分钟|小时)")),
    ("cn_number", re.compile(r"百分之[零一二三四五六七八九十百点几]+")),
]
_CITE = re.compile(r"\[[^\[\]]+\]")
_SENT_SPLIT = re.compile(r"[。！？；!?;|]|\.\s")
_INLINE_CODE = re.compile(r"`+[^`]*`+")


def _mask(line: str) -> str:
    line = _INLINE_CODE.sub(lambda m: " " * len(m.group(0)), line)
    line = PLACEHOLDER.sub(lambda m: "§" * len(m.group(0)), line)
    line = SLOT.sub(lambda m: "§" * len(m.group(0)), line)
    line = re.sub(r"!\[[^\]]*\]\([^)]*\)", lambda m: " " * len(m.group(0)), line)
    return re.sub(r"\]\([^)]*\)", lambda m: "]" + " " * (len(m.group(0)) - 1), line)


def _strip_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)


def count_words(text: str) -> int:
    """'字数': CJK characters count one each; latin/number runs and placeholders count one each."""
    text = re.sub(r"```.*?```", " ", _strip_comments(text), flags=re.S)
    n = len(PLACEHOLDER.findall(text))
    text = PLACEHOLDER.sub(" ", text)
    n += len(re.findall(r"[\u3400-\u9fff\uf900-\ufaff]", text))
    n += len(re.findall(r"[A-Za-z0-9_][A-Za-z0-9_.+\-/]*", text))
    return n


def bare_numbers(text: str, first_line: int = 1) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    in_code = False
    for i, raw in enumerate(_strip_comments(text).split("\n")):
        st = raw.strip()
        if st.startswith("```") or st.startswith("~~~"):
            in_code = not in_code
            continue
        if in_code:
            continue
        line = _mask(raw)
        for sent in _SENT_SPLIT.split(line):
            for rule, rx in _RULES:
                for m in rx.finditer(sent):
                    if _CITE.search(sent, m.end()):
                        continue
                    out.append({"line": first_line + i, "rule": "bare_number", "kind": rule, "text": m.group(0).strip(),
                                "msg": "裸结果数字 %r（%s）：改用占位符，或放进代码 / 带 [来源] 引用" % (m.group(0).strip(), rule)})
    # de-duplicate overlapping matches (e.g. '1.3 倍' hit by two rules)
    seen = set()
    uniq = []
    for v in out:
        k = (v["line"], v["text"])
        if k not in seen:
            seen.add(k)
            uniq.append(v)
    return uniq


def parse_sections(text: str) -> Dict[int, Dict[str, Any]]:
    """Split the narrative on '## <n>.' headings -> {n: {title, body, line}} (line = 1-based first body line)."""
    secs: Dict[int, Dict[str, Any]] = {}
    cur: Optional[int] = None
    for i, ln in enumerate(text.split("\n"), 1):
        m = re.match(r"^##\s*(\d+)\s*[.、．:：]?\s*(.*)$", ln)
        if m:
            cur = int(m.group(1))
            secs[cur] = {"title": m.group(2).strip(), "body": [], "line": i + 1}
            continue
        if cur is not None:
            secs[cur]["body"].append(ln)
    for s in secs.values():
        s["body"] = "\n".join(s["body"]).strip("\n")
    return secs


def deadend_items(body: str) -> List[Tuple[int, str]]:
    """Top-level list items or '###' sub-headings of section 4 -> [(line offset, text)]."""
    items: List[Tuple[int, str]] = []
    for i, ln in enumerate(body.split("\n")):
        if re.match(r"^([-*+]|\d+[.)])\s+", ln) or ln.startswith("### "):
            items.append((i, re.sub(r"^([-*+]|\d+[.)]|###)\s+", "", ln)))
        elif items and ln.strip() and not ln.startswith("#"):
            items[-1] = (items[-1][0], items[-1][1] + "\n" + ln.strip())
    return items


def check(narrative: str, resolver: Optional[Resolver] = None) -> List[Dict[str, Any]]:
    """Violations of the narrative rules (spec §7). Empty list == OK."""
    out = bare_numbers(narrative)
    for i, ln in enumerate(_strip_comments(narrative).split("\n"), 1):
        for m in re.finditer(r"\{\{([^{}]*)\}\}", ln):
            body = m.group(1).strip()
            if body.startswith("@"):
                continue
            try:
                ref = parse_ref(body)
            except ValueError as e:
                out.append({"line": i, "rule": "placeholder_syntax", "text": m.group(0), "msg": str(e)})
                continue
            if resolver is not None:
                try:
                    resolver.resolve(ref)
                except ValueError as e:
                    out.append({"line": i, "rule": "placeholder_unresolved", "text": m.group(0), "msg": str(e)})
    secs = parse_sections(narrative)
    for n, lim in LIMITS.items():
        if n in secs:
            c = count_words(secs[n]["body"])
            if c > lim:
                out.append({"line": secs[n]["line"], "rule": "word_limit", "text": "第 %d 节" % n,
                            "msg": "第 %d 节 %d 字，超过上限 %d 字" % (n, c, lim)})
    if 4 in secs:
        for off, item in deadend_items(secs[4]["body"]):
            c = count_words(item)
            if c > DEADEND_LIMIT:
                out.append({"line": secs[4]["line"] + off, "rule": "word_limit", "text": item.split("\n")[0][:30],
                            "msg": "死路条目 %d 字，超过上限 %d 字" % (c, DEADEND_LIMIT)})
    return sorted(out, key=lambda v: v["line"])


def _task_for_path(path: str):
    """Find the Task owning a notes file (…/tasks/<id>/notes/x.md), or None."""
    from drdoom.ledger.core import DrDoomError, Task

    d = os.path.dirname(os.path.abspath(path))
    for _ in range(3):
        if os.path.isfile(os.path.join(d, "task.json")):
            try:
                return Task(os.path.basename(d), home=os.path.dirname(d))
            except DrDoomError:
                return None
        d = os.path.dirname(d)
    return None


def _loader(home: Optional[str]) -> Callable[[str], Optional[View]]:
    def load(tid: str) -> Optional[View]:
        from drdoom.ledger.core import DrDoomError, Task

        try:
            return make_view(Task(tid, home=home))
        except DrDoomError:
            return None

    return load


def check_file(path: str, task=None) -> List[Dict[str, Any]]:
    """`doom learn --check`: rules on a narrative file; resolves placeholders when the owning task is known."""
    if not os.path.isfile(path):
        return [{"line": 0, "rule": "missing", "text": path, "msg": "叙述文件不存在：%s（先运行 doom learn 生成骨架）" % path}]
    text = util.read_text(path)
    task = task or _task_for_path(path)
    resolver = Resolver(make_view(task), _loader(os.path.dirname(task.dir))) if task is not None else None
    return check(text, resolver)


def format_violations(vs: List[Dict[str, Any]], path: str = "") -> str:
    return "\n".join("%s:%d: [%s] %s" % (path, v["line"], v["rule"], v["msg"]) for v in vs)


# ---------------------------------------------------------------- narrative skeleton
def narrative_skeleton(k: int) -> str:
    hints = {
        1: "一句话（≤80 字）：结论 + 关键收益占位符，如 {{M1:<层级>:*:*:r_inc}}。",
        2: "≤400 字：优化前时间花在哪里（引用分解图），用通俗语言说清是哪种瓶颈。",
        3: "≤400 字：每个有效改动的原理，为什么能变快；收益一律用占位符。",
        4: "每条死路一个列表项（≤150 字）：做法、预期、实测（占位符）、原因。",
        5: "≤400 字：预测与实测偏差大的里程碑，写清“我们对它的理解错在哪”。",
        6: "≤400 字：换模型 / 换硬件后哪些结论还成立，写明适用条件（gfx、框架、阶段、并行布局、规模）。",
        7: "经验卡链接（knowledge/cards/…）与 claude-skills 方法论链接（带 commit）。",
    }
    lines = ["# 第 %d 轮学习报告：叙述" % k, "",
             "<!-- 规则：实验结果数字只能用占位符 {{M<n>:层级:case:指标:统计量}}；外部数字带 [来源]；"
             "代码放反引号。写完运行 doom learn --check。 -->", ""]
    for n in range(1, 8):
        lines += ["## %d. %s" % (n, SECTION_TITLES[n]), "", "<!-- %s -->" % hints[n], ""]
    return "\n".join(lines)


def next_round(v: View) -> int:
    rounds = [r for r in (learn_round(d) for d in v.learns) if r is not None]
    return (max(rounds) + 1) if rounds else 1


def narrative_path(task, k: Optional[int] = None) -> str:
    """``notes/learn-R<k>.md``; without k: the round the next ``doom learn`` will build."""
    return task.path("notes", "learn-R%d.md" % int(k or next_round(make_view(task))))


def write(task, round_k: Optional[int] = None, **kw: Any) -> str:
    """CLI entry (``doom learn``): build LEARN-R<k>.md and return its path (the caller records the event)."""
    return build(task, k=round_k, **kw)["path"]


# ---------------------------------------------------------------- charts
def _signals_partition(task, d: Dict[str, Any]) -> Optional[Dict[str, float]]:
    paths = d.get("paths") if isinstance(d.get("paths"), dict) else {}
    p = d.get("signals_path") or paths.get("signals")
    if not p:
        return None
    path = p if os.path.isabs(p) else task.path(p)
    sig = util.read_json(path, None)
    if not isinstance(sig, dict):
        return None
    for key in ("partition", "time_partition", "breakdown"):
        part = sig.get(key)
        if isinstance(part, dict) and isinstance(part.get("frac"), dict):
            part = part["frac"]
        if isinstance(part, dict) and part:
            out = {}
            for k, val in part.items():
                if isinstance(val, dict):
                    val = val.get("frac", val.get("pct_gpu"))
                if isinstance(val, (int, float)):
                    out[k] = float(val) / (100.0 if float(val) > 1.0 else 1.0)
            return out or None
    return None


def charts(task, v: View, k: int, out_dir: str, window: Tuple[int, int]) -> Dict[str, Dict[str, Any]]:
    """Write chart SVGs next to the report; returns {name: {path, title} | {missing: reason}}."""
    res: Dict[str, Dict[str, Any]] = {}
    lo, hi = window
    prefix = "LEARN-R%d" % k

    def put(name: str, title: str, text: str) -> None:
        path = os.path.join(out_dir, "%s-%s.svg" % (prefix, name))
        util.write_text(path, text)
        res.setdefault(name, {"items": []})["items"].append({"path": path, "title": title})

    # 1. stacked time partition per round
    rounds = []
    for d in v.signals:
        if d.get("_kind") != "analyze" or (d.get("_seq") or 0) > hi:
            continue
        part = _signals_partition(task, d)
        if part:
            rounds.append({"label": d.get("label") or "#%d" % (len(rounds) + 1), "parts": part})
    if rounds:
        try:
            put("breakdown", "各轮时间分解（互斥分区）", svg.stacked_bars(rounds))
        except ValueError as e:
            res["breakdown"] = {"missing": "signals 的分区不互斥：%s" % e}
    else:
        res["breakdown"] = {"missing": "没有带互斥时间分区（partition）的 signals.json"}
    # 2. trajectory: cumulative official numbers per closed milestone
    pts = [{"label": "F", "value": 1.0}]
    for m in v.ms_list():
        c = m.get("close")
        if m["status"] != "closed" or not c or (c.get("_seq") or 0) > hi:
            continue
        cum = v.ms_measured(m["n"], "cum")
        r = cum["r"]
        inferred = False
        if r is None:
            r, _ = v.chain_inc(c.get("_seq"))
            inferred = True
        if r is None:
            continue
        noise = float(cum.get("noise") or 0.0)
        pts.append({"label": "M%d%s" % (m["n"], "*" if inferred else ""), "value": r, "lo": r * (1 - noise),
                    "hi": r * (1 + noise), "verdict": cum.get("verdict") or "accepted"})
    if len(pts) > 1:
        put("trajectory", "性能轨迹（* = 增量连乘推算）", svg.trajectory(pts))
    else:
        res["trajectory"] = {"missing": "还没有关闭的里程碑"}
    # 3. A/B dots per milestone of this round
    for m in v.ms_list():
        vv = v.ms_verify(m["n"], "inc")
        if not vv or not (lo < (vv.get("_seq") or 0) <= hi):
            continue
        points = v.unit_points(str(vv.get("verify_id")))
        if points:
            put("ab-M%d" % m["n"], "M%d 增量验收 A/B 分布" % m["n"],
                svg.ab_dots(points, title="M%d 增量验收（%s）" % (m["n"], vv.get("verify_id")),
                            verdict=vv.get("verdict"),
                            arm_order=(list(vv["arms"].values()) if isinstance(vv.get("arms"), dict)
                                       else vv.get("arms"))))
    ab = [n for n in res if n.startswith("ab-")]
    if ab:
        res["ab"] = {"items": [it for n in ab for it in res.pop(n)["items"]]}
    else:
        res["ab"] = {"missing": "本轮没有带单元记录的增量验收"}
    # 4. timeline (before/after overlap) from a representative step, if the agent/profile exported one
    tl = None
    for cand in (task.path("profile", "timeline-R%d.json" % k), task.path("notes", "timeline-R%d.json" % k)):
        tl = util.read_json(cand, None)
        if tl:
            break
    if isinstance(tl, list):
        tl = {"": tl}
    if isinstance(tl, dict) and tl:
        for name, rows in tl.items():
            if isinstance(rows, list) and rows:
                put("timeline-%s" % (util.slug(name) if name else "step"), "时间线 %s" % name,
                    svg.timeline(rows, title="代表性 step 时间线 %s" % name))
        tls = [n for n in res if n.startswith("timeline-")]
        res["timeline"] = {"items": [it for n in tls for it in res.pop(n)["items"]]} if tls else {"missing": "时间线文件为空"}
    else:
        res["timeline"] = {"missing": "没有 profile/timeline-R%d.json（代表性 step 的分 stream 时间线）" % k}
    # 5. expect vs measured
    sc = []
    for m in v.ms_list():
        meas = v.ms_measured(m["n"], "inc")
        e = as_ratio(m.get("expect"))
        c = m.get("close") or {}
        if e is None or meas["r"] is None or (c and (c.get("_seq") or 0) > hi):
            continue
        sc.append({"label": "M%d" % m["n"], "expect": gain_pct(e), "measured": gain_pct(meas["r"]), "verdict": meas.get("verdict")})
    if sc:
        put("scatter", "预测 vs 实测", svg.scatter(sc))
    else:
        res["scatter"] = {"missing": "没有同时有预测和实测的里程碑"}
    return res


# ---------------------------------------------------------------- tool-generated tables
def key_numbers(v: View, window: Tuple[int, int]) -> str:
    lo, hi = window
    rows: List[List[Any]] = []
    fr = v.freeze or {}
    units = fr.get("units") or {}
    for key, val in list((fr.get("values") or {}).items())[:8]:
        rows.append(["冻结基线 %s" % key, fmt_value(float(val), unit_of(key, units)), "freeze #%s" % fr.get("_seq")])
    if fr:
        rows.append(["基线噪声底", fmt_noise(fr.get("noise_floor")), "freeze #%s" % fr.get("_seq")])
    cv = v.latest_cum(hi)
    if cv:
        rows.append(["累计收益（直接实测）", "%s（%s）噪声 %s" % (fmt_ratio(cv.get("r")), verdict_text(cv.get("verdict"), bool(cv.get("strong"))),
                                                     fmt_noise(cv.get("noise"))), "verify %s" % cv.get("verify_id")])
    r, used = v.chain_inc(hi)
    if r is not None:
        rows.append(["累计收益（增量连乘推算）", fmt_ratio(r), "×".join("M%d" % n for n in used)])
    closed = [m for m in v.ms_list() if m["status"] == "closed" and lo < ((m.get("close") or {}).get("_seq") or 0) <= hi]
    rows.append(["本轮关闭的里程碑", len(closed), ", ".join("M%d" % m["n"] for m in closed) or "—"])
    tries = [t for t in v.tries if lo < (t.get("_seq") or 0) <= hi]
    rows.append(["本轮尝试（try，自测数字不进报告）", len(tries), "%d 次失败" % sum(1 for t in tries if t.get("status") != "ok")])
    de = [d for d in v.deadends() if d.get("_seq") is None or lo < d["_seq"] <= hi]
    rows.append(["本轮死路", len(de), "note --kind deadend / ms drop"])
    return md_table(["项目", "数值", "出处"], rows)


def milestone_table(v: View, window: Optional[Tuple[int, int]] = None, review_ratio: float = 2.0) -> str:
    rows = []
    for m in v.ms_list():
        c = m.get("close") or {}
        seq = c.get("_seq") or m.get("plan_seq") or 0
        if window and not (window[0] < seq <= window[1]):
            continue
        inc = v.ms_measured(m["n"], "inc")
        cum = v.ms_measured(m["n"], "cum")
        e = as_ratio(m.get("expect"))
        dev = ""
        if e is not None and inc["r"] is not None and e != 1.0:
            ratio = (inc["r"] - 1.0) / (e - 1.0)
            dev = "%.2f×预测" % ratio
            if ratio < 0.5 or ratio > review_ratio:
                dev = "**偏差大** " + dev
        rows.append(["M%d" % m["n"], m.get("title", ""), m.get("category", ""), fmt_ratio(e) if e else "—",
                     fmt_ratio(inc["r"]) if inc["r"] is not None else "—", verdict_text(inc.get("verdict"), inc.get("strong")) or "—",
                     fmt_noise(inc.get("noise")) if inc.get("noise") is not None else "—",
                     fmt_ratio(cum["r"]) if cum["r"] is not None else "—",
                     m["status"], m.get("anchor") or "—", dev or "—"])
    if not rows:
        return "（本轮没有里程碑）"
    return md_table(["里程碑", "标题", "类别", "预测", "实测增量", "判定", "噪声", "实测累计", "状态", "锚定", "实测/预测"], rows)


def deadend_table(v: View, window: Optional[Tuple[int, int]] = None) -> str:
    rows = []
    for d in v.deadends():
        if window and d.get("_seq") is not None and not (window[0] < d["_seq"] <= window[1]):
            continue
        rows.append(["#%s" % d["_seq"] if d.get("_seq") else "ms", d.get("_lane") or d.get("lane") or "—", d.get("text", "")])
    if not rows:
        return "（没有记录死路：用 `doom note --kind deadend` 记录）"
    return md_table(["事件", "lane", "记录"], rows)


def _chart_md(info: Dict[str, Any], rel_to: str) -> str:
    if "missing" in info:
        return "> 图缺失：%s" % info["missing"]
    return "\n\n".join("![%s](%s)" % (it["title"], os.path.relpath(it["path"], rel_to)) for it in info["items"])


def _fill(template: str, slots: Dict[str, str]) -> str:
    return SLOT.sub(lambda m: slots.get(m.group(1), ""), template)


def build(task, k: Optional[int] = None, narrative_path: Optional[str] = None, out_dir: Optional[str] = None,
          record: bool = False, html: bool = True) -> Dict[str, Any]:
    """Generate ``reports/LEARN-R<k>.md`` (+ charts, + .html). Creates the narrative skeleton when missing."""
    v = make_view(task)
    k = int(k or next_round(v))
    out_dir = out_dir or task.mkdir("reports")
    narrative_path = narrative_path or task.path("notes", "learn-R%d.md" % k)
    missing = not os.path.exists(narrative_path)
    if missing:
        util.write_text(narrative_path, narrative_skeleton(k))
    narrative = util.read_text(narrative_path)
    prev = v.round_seq(k - 1) if k > 1 else 0
    end = v.round_seq(k)
    window = (prev or 0, end if end is not None else 10 ** 12)
    resolver = Resolver(v, _loader(os.path.dirname(task.dir)))
    secs = parse_sections(narrative)
    problems: List[Dict[str, Any]] = []
    slots: Dict[str, str] = {}
    for n in range(1, 8):
        body = secs.get(n, {}).get("body", "")
        body = re.sub(r"<!--.*?-->", "", body, flags=re.S).strip()
        if not body:
            slots["narrative:%d" % n] = "> （叙述缺失：在 `%s` 的第 %d 节补写）" % (os.path.relpath(narrative_path, task.dir), n)
            continue
        text, probs = render(body, resolver)
        problems += probs
        slots["narrative:%d" % n] = text
    ch = charts(task, v, k, out_dir, window)
    violations = check(narrative)
    review_path = task.path("notes", "learn-R%d-review.md" % k)
    footer = ["- 叙述文件：`%s`%s" % (os.path.relpath(narrative_path, task.dir), "（本次新建骨架，待 agent 填写）" if missing else "")]
    if problems:
        footer.append("- 占位符问题 %d 处：" % len(problems))
        footer += ["  - `{{%s}}`：%s" % (p["ref"], p["msg"]) for p in problems]
    else:
        footer.append("- 占位符全部解析成功。")
    if violations:
        footer.append("- `doom learn --check` 违规 %d 处：" % len(violations))
        footer += ["  - 第 %d 行 [%s] %s" % (x["line"], x["rule"], x["msg"]) for x in violations]
    else:
        footer.append("- `doom learn --check`：通过。")
    footer.append("- 占位符只保证数字有出处，不保证选对了数字（累计/增量、workload）；见下方复核结论。")
    review = util.read_text(review_path).strip()
    footer += ["", "### 复核 agent 结论", "", review or "（尚未复核：独立 reviewer agent 核对因果叙述后写入 `notes/learn-R%d-review.md`）" % k]
    title = "%s 第 %d 轮学习报告" % (task.cfg.get("title") or task.id, k)
    slots.update({
        "title": title, "round": str(k), "narrative_path": os.path.relpath(narrative_path, task.dir),
        "key_numbers": key_numbers(v, window),
        "milestones": milestone_table(v, window, float(task.get("verify.review_ratio", 2.0) or 2.0)),
        "deadends": deadend_table(v, window), "footer": "\n".join(footer),
    })
    for name in ("breakdown", "trajectory", "ab", "timeline", "scatter"):
        slots["chart:%s" % name] = _chart_md(ch.get(name, {"missing": "未生成"}), out_dir)
    tpl = util.read_text(TEMPLATE) or "# {{@title}}\n\n" + "\n\n".join("{{@narrative:%d}}" % n for n in range(1, 8))
    md = _fill(tpl, slots)
    path = os.path.join(out_dir, "LEARN-R%d.md" % k)
    util.write_text(path, md)
    html_path = None
    if html:
        from drdoom.ship import html as H

        html_path = H.render_file(path, title=title)
    rel = os.path.relpath(path, task.dir)
    if record:
        task.events.append("learn", {"round": k, "path": rel}, by="drdoom")
    return {"round": k, "path": path, "html": html_path, "narrative": narrative_path, "narrative_missing": missing,
            "charts": {n: [it["path"] for it in c.get("items", [])] for n, c in ch.items()},
            "missing_charts": {n: c["missing"] for n, c in ch.items() if "missing" in c},
            "problems": problems, "violations": violations}
