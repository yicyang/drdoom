"""Knowledge cards: ``knowledge/cards/*.md`` with YAML-ish frontmatter (spec §7 知识回流).

Frontmatter fields: name, kind (technique|dead-end|measurement|pitfall), summary (≤140 chars),
applies {gfx, framework, category, regime}, confidence, confirms, last_seen, evidence, source;
optional contradicts (refuting attestations) and lifecycle (active|retracted).
Body ≤40 lines and relative numbers only (%, ×); ``check`` regenerates ``knowledge/INDEX.md``.

Trust is derived, not declared: ``stars`` is ★★★ for ≥2 confirmations and no open contradiction,
★★ for one, ★ when contradicted or never confirmed, and 0 once retracted. ``attest`` records the
outcome of reusing a card on a new task; ``retract`` takes a card out of search without deleting it.
"""
from __future__ import annotations

import datetime
import glob
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from drdoom import util

REPO_ROOT = util.REPO_ROOT
TEMPLATE = os.path.join(REPO_ROOT, "templates", "card.md")
KINDS = ("technique", "dead-end", "measurement", "pitfall")
# dead-end cards: repairable (engineering failure: OOM, crash, wiring bug) vs falsified (paired A/B refuted
# the mechanism); retest_when lists the changes that reopen it (StackEvolve / EvoServe failure records)
FAILURES = ("repairable", "falsified")
KIND_TITLES = {"technique": "technique（做法）", "dead-end": "dead-end（死路）", "measurement": "measurement（测量）",
               "pitfall": "pitfall（陷阱）"}
REQUIRED = ("name", "kind", "summary", "applies", "confidence", "confirms", "last_seen", "evidence", "source")
APPLIES_KEYS = ("gfx", "framework", "category", "regime")
CONFIDENCE = ("low", "medium", "high")
LIFECYCLE = ("active", "retracted")
# outcomes of reusing a card. ``misleading``: true, but it sent this task the wrong way, so its scope is too
# wide; ``not-applicable``: it should not have been shown. Two misleading grades mean: narrow ``applies``
# (ASPIRE grades library entries the same way and repairs the trigger instead of adding a caveat).
OUTCOMES = ("confirm", "refute", "misleading", "not-applicable")
MAX_MISLEADING = 1
MAX_SUMMARY = 140
MAX_BODY = 40
DUP_JACCARD = 0.8
ABS_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?\s*[KkMG]?\s*(?:µs|μs|us|ns|ms|GB/s|TB/s|MB/s|GiB/s|TFLOPS|"
                        r"TFLOP/s|GFLOPS|GHz|MHz|tok/s|tokens/s)(?![A-Za-z/])")


def kb_root() -> str:
    try:
        from drdoom.ledger import config

        d = config.load().get("kb_dir")
        if d:
            return d
    except Exception:
        pass
    return os.path.join(REPO_ROOT, "knowledge")


# ---------------------------------------------------------------- frontmatter
def _scalar(s: str) -> Any:
    s = s.strip()
    if not s:
        return ""
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [_scalar(x) for x in _split_inline(inner)] if inner else []
    low = s.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "none", "~"):
        return None
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?\d+\.\d*", s):
        return float(s)
    return s


def _split_inline(s: str) -> List[str]:
    out, cur, q = [], "", ""
    for ch in s:
        if q:
            cur += ch
            if ch == q:
                q = ""
        elif ch in "\"'":
            q = ch
            cur += ch
        elif ch == ",":
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [x.strip() for x in out if x.strip()]


def _kv(line: str) -> Optional[Tuple[str, str]]:
    m = re.match(r"^([A-Za-z_][\w-]*)\s*:(?:\s+(.*)|\s*)$", line)
    return (m.group(1), m.group(2) or "") if m else None


def parse_frontmatter(text: str) -> Tuple[Dict[str, Any], str, int]:
    """Return (meta, body, body_first_line). Supports scalars, inline lists, one nested mapping level,
    block lists (``- x``) and list items that are small mappings (``- task: x`` + indented ``k: v``)."""
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text, 1
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        return {}, text, 1
    meta: Dict[str, Any] = {}
    i = 1
    while i < end:
        ln = lines[i]
        if not ln.strip() or ln.lstrip().startswith("#") or ln.startswith((" ", "\t")):
            i += 1
            continue
        kv = _kv(ln)
        if not kv:
            i += 1
            continue
        key, val = kv
        i += 1
        if val.strip():
            meta[key] = _scalar(val)
            continue
        block = []
        while i < end and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
            if lines[i].strip():
                block.append(lines[i])
            i += 1
        if not block:
            meta[key] = ""
        elif block[0].strip().startswith("- ") or block[0].strip() == "-":
            items: List[Any] = []
            base = len(block[0]) - len(block[0].lstrip())
            for b in block:
                ind = len(b) - len(b.lstrip())
                st = b.strip()
                if ind == base and st.startswith("-"):
                    item = st[1:].strip()
                    sub = _kv(item)
                    items.append({sub[0]: _scalar(sub[1])} if sub and not re.match(r"^https?:", item) else _scalar(item))
                elif items and isinstance(items[-1], dict):
                    sub = _kv(st)
                    if sub:
                        items[-1][sub[0]] = _scalar(sub[1])
            meta[key] = items
        else:
            d: Dict[str, Any] = {}
            for b in block:
                sub = _kv(b.strip())
                if sub:
                    d[sub[0]] = _scalar(sub[1])
            meta[key] = d
    body = "\n".join(lines[end + 1:])
    return meta, body, end + 2


def _fmt_scalar(v: Any) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(_fmt_scalar(x) for x in v) + "]"
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    s = str(v)
    if s != s.strip() or s.startswith(("[", "{", "\"", "'")) or s.lower() in ("true", "false", "null", "yes", "no"):
        return '"%s"' % s.replace('"', "'")
    return s


def dump_frontmatter(meta: Dict[str, Any]) -> str:
    out = ["---"]
    for k, v in meta.items():
        if isinstance(v, dict):
            out.append("%s:" % k)
            out += ["  %s: %s" % (kk, _fmt_scalar(vv)) for kk, vv in v.items()]
        elif isinstance(v, list) and v and not all(isinstance(x, (str, int, float)) and len(str(x)) < 40 for x in v):
            out.append("%s:" % k)
            for x in v:
                if isinstance(x, dict):
                    first = True
                    for kk, vv in x.items():
                        out.append(("  - " if first else "    ") + "%s: %s" % (kk, _fmt_scalar(vv)))
                        first = False
                else:
                    out.append("  - %s" % _fmt_scalar(x))
        else:
            out.append("%s: %s" % (k, _fmt_scalar(v)))
    out.append("---")
    return "\n".join(out)


# ---------------------------------------------------------------- loading
def load_card(path: str) -> Dict[str, Any]:
    text = util.read_text(path)
    meta, body, first = parse_frontmatter(text)
    return {"path": path, "file": os.path.splitext(os.path.basename(path))[0], "meta": meta, "body": body,
            "body_line": first, "has_frontmatter": bool(meta) or text.startswith("---")}


def load_cards(root: Optional[str] = None) -> List[Dict[str, Any]]:
    root = root or kb_root()
    return [load_card(p) for p in sorted(glob.glob(os.path.join(root, "cards", "*.md")))]


def tokens(text: str) -> set:
    text = str(text or "").lower()
    toks = set(re.findall(r"[a-z0-9][a-z0-9_.+-]*", text))
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        if len(run) == 1:
            toks.add(run)
        toks.update(run[i:i + 2] for i in range(len(run) - 1))
    return toks


def jaccard(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def _body_lines(body: str) -> List[str]:
    b = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    lines = b.strip("\n").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    return lines


# ---------------------------------------------------------------- check / index
def check_card(card: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    name = card["file"]

    def bad(rule: str, msg: str) -> None:
        out.append({"card": name, "path": card["path"], "rule": rule, "msg": msg})

    m = card["meta"]
    if not m:
        bad("frontmatter", "缺少 frontmatter（--- … ---）")
        return out
    for f in REQUIRED:
        if f not in m or m[f] in (None, "", [], {}):
            bad("missing_field", "缺少字段 %s" % f)
    if m.get("name") and m.get("name") != card["file"]:
        bad("name_mismatch", "name %r 与文件名 %r 不一致" % (m.get("name"), card["file"]))
    if m.get("kind") and m.get("kind") not in KINDS:
        bad("kind", "kind %r 不是 %s 之一" % (m.get("kind"), "/".join(KINDS)))
    if len(str(m.get("summary") or "")) > MAX_SUMMARY:
        bad("summary_long", "summary %d 字符，超过 %d" % (len(str(m.get("summary"))), MAX_SUMMARY))
    ap = m.get("applies")
    if "applies" in m:
        if not isinstance(ap, dict):
            bad("applies", "applies 必须是结构化映射（gfx / framework / category / regime）")
        else:
            miss = [k for k in APPLIES_KEYS if k not in ap]
            if miss:
                bad("applies", "applies 缺少 %s" % ", ".join(miss))
    if m.get("confidence") and m.get("confidence") not in CONFIDENCE:
        bad("confidence", "confidence 应为 %s" % "/".join(CONFIDENCE))
    if "confirms" in m and not (isinstance(m["confirms"], int) and not isinstance(m["confirms"], bool) and m["confirms"] >= 0):
        bad("confirms", "confirms 必须是非负整数")
    if m.get("confidence") == "high" and (not isinstance(m.get("confirms"), int) or m.get("confirms", 0) < 2
                                          or m.get("contradicts")):
        bad("confidence", "confidence high 需要至少 2 次确认且没有未处理的反例（现在 confirms=%s）"
            % m.get("confirms"))
    if m.get("kind") == "dead-end":
        if m.get("failure") not in FAILURES:
            bad("failure", "dead-end 卡需要 failure: %s（工程失败可修 / 配对 A/B 证伪）" % "/".join(FAILURES))
        rw = m.get("retest_when")
        if not (isinstance(rw, list) and rw and all(isinstance(x, str) and x.strip() for x in rw)):
            bad("retest_when", "dead-end 卡需要 retest_when：什么变化后值得重测（列表，例如 ROCm 版本、aiter 版本、gfx）")
    elif m.get("failure") or m.get("retest_when"):
        bad("failure", "failure / retest_when 只用于 dead-end 卡")
    if len(m.get("misleading") or []) > MAX_MISLEADING and m.get("lifecycle") != "retracted":
        bad("misleading", "被 %d 个任务标为误导：收窄 applies 或改写 summary，然后清空 misleading" % len(m["misleading"]))
    if m.get("lifecycle") and m.get("lifecycle") not in LIFECYCLE:
        bad("lifecycle", "lifecycle 应为 %s" % "/".join(LIFECYCLE))
    if m.get("last_seen") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(m.get("last_seen"))):
        bad("last_seen", "last_seen 应为 YYYY-MM-DD")
    n = len(_body_lines(card["body"]))
    if n > MAX_BODY:
        bad("body_long", "正文 %d 行，超过 %d 行" % (n, MAX_BODY))
    for where, text, first in (("summary", str(m.get("summary") or ""), None), ("body", card["body"], card["body_line"])):
        for i, ln in enumerate(text.split("\n")):
            for hit in ABS_NUMBER.finditer(ln):
                loc = "summary" if first is None else "第 %d 行" % (first + i)
                bad("absolute_number", "%s 出现绝对数字 %r：只用相对数字（%%、×）" % (loc, hit.group(0)))
    return out


def check(root: Optional[str] = None, write_index: bool = True) -> List[Dict[str, Any]]:
    """`doom kb check`: per-card rules + duplicates; regenerates INDEX.md. Returns violations."""
    root = root or kb_root()
    cards = load_cards(root)
    out: List[Dict[str, Any]] = []
    for c in cards:
        out += check_card(c)
    for i, a in enumerate(cards):
        for b in cards[i + 1:]:
            na, nb = a["meta"].get("name"), b["meta"].get("name")
            if na and na == nb:
                out.append({"card": b["file"], "path": b["path"], "rule": "duplicate", "msg": "与 %s 同名 %r" % (a["file"], na)})
                continue
            j = jaccard(a["meta"].get("summary", ""), b["meta"].get("summary", ""))
            if j > DUP_JACCARD:
                out.append({"card": b["file"], "path": b["path"], "rule": "duplicate",
                            "msg": "summary 与 %s 相似度 %.2f > %.1f：更新旧卡而不是新建" % (a["file"], j, DUP_JACCARD)})
    if write_index:
        write_index_file(root, cards)
    return out


def _applies_text(ap: Any) -> str:
    if not isinstance(ap, dict):
        return str(ap or "")
    parts = []
    for k in APPLIES_KEYS:
        v = ap.get(k)
        if v in (None, "", []):
            continue
        parts.append("/".join(str(x) for x in v) if isinstance(v, list) else str(v))
    return " · ".join(parts)


def stars(meta: Dict[str, Any]) -> int:
    if meta.get("lifecycle") == "retracted":
        return 0
    if meta.get("contradicts"):
        return 1
    n = meta.get("confirms") if isinstance(meta.get("confirms"), int) else 0
    return 3 if n >= 2 else (2 if n == 1 else 1)


def star_text(meta: Dict[str, Any]) -> str:
    s = stars(meta)
    return "已作废" if s == 0 else "★" * s + ("（有反例）" if meta.get("contradicts") else "")


def index_text(cards: List[Dict[str, Any]]) -> str:
    live = [c for c in cards if c["meta"].get("lifecycle") != "retracted"]
    gone = [c for c in cards if c["meta"].get("lifecycle") == "retracted"]
    lines = ["# 经验卡索引", "", "> 由 `doom kb check` 自动生成，不要手改。共 %d 张（另有 %d 张已作废）。" % (
        len(live), len(gone)), ""]
    groups: Dict[str, List[Dict[str, Any]]] = {}
    cards = live
    for c in cards:
        groups.setdefault(str(c["meta"].get("kind") or "未分类"), []).append(c)
    for kind in list(KINDS) + sorted(k for k in groups if k not in KINDS):
        if kind not in groups:
            continue
        lines += ["## " + KIND_TITLES.get(kind, kind), ""]
        for c in sorted(groups[kind], key=lambda c: c["file"]):
            m = c["meta"]
            lines.append("- %s [%s](cards/%s.md) — %s（%s；confirms %s）" % (
                star_text(m), m.get("name") or c["file"], c["file"], m.get("summary", ""),
                _applies_text(m.get("applies")) or "适用范围未写", m.get("confirms", 0)))
        lines.append("")
    if gone:
        lines += ["## 已作废", ""]
        lines += ["- [%s](cards/%s.md) — %s" % (c["meta"].get("name") or c["file"], c["file"],
                                              c["meta"].get("retracted", "")) for c in gone]
        lines.append("")
    return "\n".join(lines)


def write_index_file(root: Optional[str] = None, cards: Optional[List[Dict[str, Any]]] = None) -> str:
    root = root or kb_root()
    cards = load_cards(root) if cards is None else cards
    path = os.path.join(root, "INDEX.md")
    util.write_text(path, index_text(cards))
    return path


# ---------------------------------------------------------------- search / new
def _looks_like_dir(s: Any) -> bool:
    return isinstance(s, str) and (os.path.isdir(s) or os.sep in s)


def search(query: str, root: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
    """Cards ranked by token overlap (name ×3, summary/applies ×2, body ×1, small confirms bonus).
    ``search(root, query)`` (directory first) is accepted too."""
    if root is not None and _looks_like_dir(query) and not _looks_like_dir(root):
        query, root = root, query
    q = tokens(query)
    if not q:
        return []
    res = []
    for c in load_cards(root):
        m = c["meta"]
        if m.get("lifecycle") == "retracted":
            continue
        score = 3.0 * len(q & tokens(m.get("name", "").replace("-", " ")))
        score += 2.0 * len(q & tokens(m.get("summary", "")))
        score += 2.0 * len(q & tokens(_applies_text(m.get("applies")) + " " + str(m.get("kind", ""))))
        score += 1.0 * len(q & tokens(c["body"]))
        if score > 0:
            score *= 1.0 + 0.1 * min(int(m.get("confirms") or 0) if isinstance(m.get("confirms"), int) else 0, 5)
            score *= 0.6 ** len(m.get("misleading") or [])
            res.append({"name": m.get("name") or c["file"], "kind": m.get("kind"), "summary": m.get("summary", ""),
                        "score": round(score, 2), "path": c["path"], "stars": stars(m),
                        "contradicted": bool(m.get("contradicts")), "failure": m.get("failure"),
                        "retest_when": m.get("retest_when") or []})
    res.sort(key=lambda r: (-r["score"], r["name"]))
    return res[:limit]


def new(name: str, *args: Any, kind: Optional[str] = None, summary: str = "", applies: Optional[Dict[str, Any]] = None,
        source: str = "", evidence: Optional[List[Any]] = None, confidence: str = "low", root: Optional[str] = None,
        body: Optional[str] = None) -> str:
    """``new(name, kind, ...)``: create ``cards/<name>.md`` from templates/card.md; refuses to overwrite.
    ``new(root, name, kind=...)`` (directory first) is accepted too."""
    if args and _looks_like_dir(name):
        root, name, args = name, args[0], args[1:]
    if args:
        kind = args[0]
    kind = kind or "technique"
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        raise ValueError("card name must be kebab-case [a-z0-9-]: %r" % name)
    if kind not in KINDS:
        raise ValueError("kind must be one of %s" % (KINDS,))
    root = root or kb_root()
    path = os.path.join(root, "cards", name + ".md")
    if os.path.exists(path):
        raise FileExistsError(path)
    ap = {k: "" for k in APPLIES_KEYS}
    ap.update(applies or {})
    meta = {"name": name, "kind": kind, "summary": summary or "一句话结论（≤140 字符，写成可以直接用的判断）",
            "applies": ap, "confidence": confidence, "confirms": 1,
            "last_seen": datetime.date.today().isoformat(), "evidence": list(evidence or ["<任务 id>:M<n> 或 #<事件 seq>"]),
            "source": source or "<来源任务与日期>"}
    tpl = util.read_text(TEMPLATE)
    if body is None:
        if "\n---" in tpl and tpl.startswith("---"):
            _, body, _ = parse_frontmatter(tpl)
        else:
            body = "\n**场景**：\n\n**做法 / 结论**：\n\n**怎么验证**：\n"
    text = dump_frontmatter(meta) + "\n" + body.lstrip("\n")
    util.write_text(path, text if text.endswith("\n") else text + "\n")
    return path


# ---------------------------------------------------------------- attest / retract
def _card_path(root: Optional[str], name: str) -> str:
    path = os.path.join(root or kb_root(), "cards", name + ".md")
    if not os.path.exists(path):
        raise FileNotFoundError("no card %r under %s" % (name, os.path.dirname(path)))
    return path


def rewrite(path: str, meta: Dict[str, Any], body: str) -> None:
    text = dump_frontmatter(meta) + "\n" + body.lstrip("\n")
    util.write_text(path, text if text.endswith("\n") else text + "\n")


def locked(root: Optional[str]):
    """Two agents finishing at once must not lose each other's update."""
    return util.file_lock(os.path.join(root or kb_root(), ".kb.lock"))


def attest(root: Optional[str], name: str, outcome: str, note: str, task: str = "") -> Dict[str, Any]:
    with locked(root):
        return _attest(root, name, outcome, note, task)


def retract(root: Optional[str], name: str, why: str) -> Dict[str, Any]:
    with locked(root):
        return _retract(root, name, why)


def _attest(root: Optional[str], name: str, outcome: str, note: str, task: str = "") -> Dict[str, Any]:
    """Record what happened when a card was reused: ``confirm`` adds a confirmation and evidence,
    ``refute`` adds a contradiction (the card drops to ★ until its scope is fixed by hand)."""
    if outcome not in OUTCOMES:
        raise ValueError("outcome must be one of %s" % ", ".join(OUTCOMES))
    if not note.strip():
        raise ValueError("an attestation needs a note (what was tried, what was measured)")
    path = _card_path(root, name)
    card = load_card(path)
    meta = dict(card["meta"])
    if meta.get("lifecycle") == "retracted":
        raise ValueError("card %s is retracted" % name)
    entry = "%s%s: %s" % (datetime.date.today().isoformat(), " " + task if task else "", note.strip())
    if outcome == "confirm" and task:
        # a task cannot confirm what it wrote itself, or the same card twice
        said = " ".join(str(x) for x in (meta.get("evidence") or [])) + " " + str(meta.get("source") or "")
        if re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(task), said):
            raise ValueError("%s already cites %s: a confirmation must come from another task" % (name, task))
    if outcome == "not-applicable":
        return {"card": name, "outcome": outcome, "note": note.strip(), "confirms": meta.get("confirms"),
                "contradicts": len(meta.get("contradicts") or []), "stars": stars(meta)}
    if outcome == "misleading":
        ms = meta.get("misleading") or []
        meta["misleading"] = (ms if isinstance(ms, list) else [ms]) + [entry]
    elif outcome == "confirm":
        meta["confirms"] = int(meta.get("confirms") or 0) + 1
        ev = meta.get("evidence") or []
        meta["evidence"] = (ev if isinstance(ev, list) else [ev]) + [entry]
    else:
        cs = meta.get("contradicts") or []
        meta["contradicts"] = (cs if isinstance(cs, list) else [cs]) + [entry]
        if meta.get("confidence") == "high":
            meta["confidence"] = "medium"
    meta["last_seen"] = datetime.date.today().isoformat()
    rewrite(path, meta, card["body"])
    return {"card": name, "outcome": outcome, "confirms": meta.get("confirms"),
            "contradicts": len(meta.get("contradicts") or []), "stars": stars(meta)}


def _retract(root: Optional[str], name: str, why: str) -> Dict[str, Any]:
    """Take a card out of search and spec suggestions; the file stays as history."""
    if not why.strip():
        raise ValueError("retracting a card needs a reason")
    path = _card_path(root, name)
    card = load_card(path)
    meta = dict(card["meta"])
    meta["lifecycle"] = "retracted"
    meta["retracted"] = "%s: %s" % (datetime.date.today().isoformat(), why.strip())
    rewrite(path, meta, card["body"])
    return {"card": name, "retracted": meta["retracted"]}


# ---------------------------------------------------------------- promote: cards -> skills
PROMOTED_HEAD = "## 已验证经验（由 doom kb promote 维护，不要手改）"
SKILL_OF = {"kernel": "playbook-kernel", "comm-overlap": "playbook-comm-overlap", "tuning": "playbook-tuning",
            "launch": "playbook-launch", "sched": "playbook-sched", "measurement": "drdoom-measure"}


def skills_root(root: Optional[str] = None) -> str:
    """The skills fed by a knowledge base: the repository's for its own cards, ``<kb>/skills`` for any other
    (a private or test knowledge base must not rewrite the shipped skills)."""
    root = root or kb_root()
    own = os.path.realpath(root) == os.path.realpath(os.path.join(REPO_ROOT, "knowledge"))
    return os.path.join(REPO_ROOT if own else root, "skills")


def promotable(meta: Dict[str, Any]) -> str:
    """Empty when a card may shape what agents do by default, else the reason it may not."""
    if meta.get("lifecycle") == "retracted":
        return "已作废"
    if meta.get("contradicts"):
        return "有未处理的反例"
    if meta.get("misleading"):
        return "有任务标为误导"
    if not isinstance(meta.get("confirms"), int) or meta["confirms"] < 2:
        return "需要至少 2 次独立验证（现在 %s）" % meta.get("confirms")
    return ""


def promote(root: Optional[str], name: str, skill: str = "", skills: Optional[str] = None) -> Dict[str, Any]:
    """Make a verified card part of a skill, so every later agent works by it without searching."""
    skills = skills or skills_root(root)
    with locked(root):
        path = _card_path(root, name)
        card = load_card(path)
        meta = dict(card["meta"])
        why = promotable(meta)
        if why:
            raise ValueError("%s 不能进 skill：%s" % (name, why))
        skill = skill or SKILL_OF.get(str((meta.get("applies") or {}).get("category") or ""), "")
        if not skill or not os.path.isfile(os.path.join(skills, skill, "SKILL.md")):
            raise ValueError("--skill is required: one of %s" % ", ".join(
                sorted(os.listdir(skills)) if os.path.isdir(skills) else ["(no skills under %s)" % skills]))
        meta["promoted"] = skill
        rewrite(path, meta, card["body"])
    return {"card": name, "skill": skill, "changed": sync_skills(root, skills)}


def sync_skills(root: Optional[str] = None, skills: Optional[str] = None) -> List[str]:
    """Regenerate the managed section of every skill from the cards. A card that is refuted, retracted or
    called misleading later drops out by itself. Returns the skills whose text changed."""
    skills = skills or skills_root(root)
    if not os.path.isdir(skills):
        return []
    lines: Dict[str, List[str]] = {}
    for c in load_cards(root):
        m = c["meta"]
        if m.get("promoted") and not promotable(m):
            lines.setdefault(m["promoted"], []).append("- %s `%s`：%s（适用：%s；验证 %d 次；详见 knowledge/cards/%s.md）" % (
                star_text(m), c["file"], m.get("summary", ""), _applies_text(m.get("applies")), m["confirms"], c["file"]))
    changed = []
    for skill in sorted(os.listdir(skills)):
        path = os.path.join(skills, skill, "SKILL.md")
        if not os.path.isfile(path):
            continue
        old = util.read_text(path)
        body = re.sub(r"\n*%s\n.*?(?=\n## |\Z)" % re.escape(PROMOTED_HEAD), "\n", old, flags=re.S).rstrip("\n") + "\n"
        if skill in lines:
            body += "\n%s\n%s\n" % (PROMOTED_HEAD, "\n".join(sorted(lines[skill])))
        if body != old:
            util.write_text(path, body)
            changed.append(skill)
    return changed
