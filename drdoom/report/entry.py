"""Entry design document ``ENTRY.md`` (spec §7): 是什么 → 用法 → 设计 → 性能与精度 → 测试覆盖 → 风险, ≤150 lines.

The skeleton is generated once; afterwards only the tool-filled perf table between the
``<!-- drdoom:perf:begin -->`` / ``<!-- drdoom:perf:end -->`` markers is refreshed.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from .. import util
from . import View, as_ratio, fmt_noise, fmt_ratio, md_table, verdict_text, view as make_view

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEMPLATE = os.path.join(REPO_ROOT, "templates", "ENTRY.md")
SECTIONS = ["是什么", "用法", "设计", "性能与精度", "测试覆盖", "风险"]
BEGIN, END = "<!-- drdoom:perf:begin -->", "<!-- drdoom:perf:end -->"


def perf_table(v: View) -> str:
    rows: List[List[Any]] = []
    for m in v.ms_list():
        if m["status"] not in ("closed",):
            continue
        inc = v.ms_measured(m["n"], "inc")
        cum = v.ms_measured(m["n"], "cum")
        gates = {}
        for g in v.gates:
            if g.get("verify_id") and g.get("verify_id") in m["verify_ids"]:
                gates[g.get("gate")] = g.get("result")
        rows.append(["M%d %s" % (m["n"], m.get("title", "")), fmt_ratio(as_ratio(m.get("expect"))) if m.get("expect") is not None else "—",
                     "%s %s" % (fmt_ratio(inc["r"]), verdict_text(inc.get("verdict"), inc.get("strong"))) if inc["r"] is not None else "—",
                     fmt_noise(inc.get("noise")) if inc.get("noise") is not None else "—",
                     fmt_ratio(cum["r"]) if cum["r"] is not None else "—",
                     ", ".join("%s=%s" % kv for kv in sorted(gates.items())) or "—", m.get("anchor") or "—"])
    cv = v.latest_cum()
    lines = []
    if rows:
        lines.append(md_table(["里程碑", "预测", "实测增量（判定）", "噪声", "实测累计", "gate", "锚定"], rows))
    else:
        lines.append("（还没有关闭的里程碑）")
    if cv:
        lines.append("\n最新累计验收 `%s`：%s（%s），噪声 %s。" % (cv.get("verify_id"), fmt_ratio(as_ratio(cv.get("r"))),
                                                         verdict_text(cv.get("verdict"), bool(cv.get("strong"))), fmt_noise(cv.get("noise"))))
    acc = [g for g in v.gates if g.get("gate") in ("accuracy", "parity", "gsm8k")]
    if acc:
        last: Dict[str, Dict[str, Any]] = {}
        for g in acc:
            last[g["gate"]] = g
        lines.append("\n精度：" + "；".join("%s = %s" % (k, g.get("result")) for k, g in sorted(last.items())) + "。")
    lines.append("\n_表格由 doom 从 events.jsonl 生成于 %s。_" % util.now_iso())
    return "\n".join(lines)


def skeleton(task, v: Optional[View] = None) -> str:
    v = v or make_view(task)
    tpl = util.read_text(TEMPLATE) or "# {{@title}}\n\n" + "\n\n".join("## " + s for s in SECTIONS)
    slots = {"title": task.cfg.get("title") or task.id, "perf": perf_table(v),
             "max_lines": str(task.get("doc.max_lines", 150) or 150)}
    return re.sub(r"\{\{@(\w+)\}\}", lambda m: slots.get(m.group(1), ""), tpl)


def update_perf(text: str, table: str) -> str:
    if BEGIN in text and END in text:
        pre, rest = text.split(BEGIN, 1)
        _, post = rest.split(END, 1)
        return pre + BEGIN + "\n" + table + "\n" + END + post
    marker = re.search(r"^##\s*性能与精度.*$", text, re.M)
    block = "\n\n%s\n%s\n%s\n" % (BEGIN, table, END)
    if marker:
        return text[:marker.end()] + block + text[marker.end():]
    return text.rstrip("\n") + "\n\n## 性能与精度" + block


def generate(task, path: Optional[str] = None, write: bool = True) -> Dict[str, Any]:
    """Create ENTRY.md from the template, or refresh only its perf table when it exists."""
    path = path or task.get("doc.entry") or task.path("reports", "ENTRY.md")
    if not os.path.isabs(path):
        path = task.path(path)
    v = make_view(task)
    if os.path.exists(path):
        text = update_perf(util.read_text(path), perf_table(v))
        created = False
    else:
        text = skeleton(task, v)
        created = True
    if write:
        util.write_text(path, text)
    return {"path": path, "created": created, "text": text,
            "violations": check_text(text, int(task.get("doc.max_lines", 150) or 150))}


def check_text(text: str, max_lines: int = 150) -> List[str]:
    out = []
    body = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    n = len([ln for ln in body.split("\n") if ln.strip()])
    if n > max_lines:
        out.append("正文 %d 行（不含空行和注释），超过上限 %d 行" % (n, max_lines))
    heads = [m.group(1).strip() for m in re.finditer(r"^##\s+(.+)$", text, re.M)]
    pos = []
    for s in SECTIONS:
        idx = next((i for i, h in enumerate(heads) if h.startswith(s)), None)
        if idx is None:
            out.append("缺少章节：%s" % s)
        else:
            pos.append(idx)
    if pos != sorted(pos):
        out.append("章节顺序应为：" + " → ".join(SECTIONS))
    return out


def check(path: str, max_lines: int = 150) -> List[str]:
    return check_text(util.read_text(path), max_lines)
