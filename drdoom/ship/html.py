"""Minimal Markdown -> HTML converter (stdlib only) used by the dashboard and the static report pages.

Supports: ATX headings, paragraphs, fenced code, inline code, bold/italic, links, images (incl. .svg),
pipe tables, (nested) bullet/numbered lists, blockquotes, horizontal rules. Raw HTML is escaped, HTML
comments are dropped.
"""
from __future__ import annotations

import html
import re
from typing import List, Optional, Tuple

CSS = """
body{font-family:-apple-system,"Segoe UI","PingFang SC","Noto Sans CJK SC",sans-serif;max-width:1100px;margin:24px auto;
padding:0 16px;color:#212121;line-height:1.55}
table{border-collapse:collapse;margin:8px 0}th,td{border:1px solid #ccc;padding:3px 8px;text-align:left;vertical-align:top}
th{background:#f5f5f5}code{background:#f3f3f3;padding:1px 4px;border-radius:3px}
pre{background:#f6f8fa;padding:10px;overflow:auto}pre code{background:none;padding:0}
blockquote{border-left:4px solid #ddd;margin:8px 0;padding:2px 12px;color:#555}
img{max-width:100%}.warn{color:#c62828;font-weight:bold}.ok{color:#2e7d32}.muted{color:#757575}
nav a{margin-right:12px}
"""

_COMMENT = re.compile(r"<!--.*?-->", re.S)
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_LIST = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_HR = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")


def _safe_url(url: str) -> str:
    u = url.strip()
    if re.match(r"^\s*(javascript|vbscript|data):", u, re.I) and not u.lower().startswith("data:image/"):
        return "#"
    return u


def inline(text: str) -> str:
    """Render inline Markdown of one line (input is raw text, output is escaped HTML)."""
    parts = re.split(r"(`+[^`]*?`+)", text)
    out: List[str] = []
    for i, p in enumerate(parts):
        if i % 2 == 1 and p.startswith("`"):
            out.append("<code>%s</code>" % html.escape(p.strip("`")))
            continue
        s = html.escape(p, quote=True)
        s = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+&quot;([^&]*)&quot;)?\)",
                   lambda m: '<img src="%s" alt="%s"%s>' % (_safe_url(m.group(2)), m.group(1),
                                                           ' title="%s"' % m.group(3) if m.group(3) else ""), s)
        s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda m: '<a href="%s">%s</a>' % (_safe_url(m.group(2)), m.group(1)), s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", s)
        out.append(s)
    return "".join(out)


def _split_row(line: str) -> List[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells = re.split(r"(?<!\\)\|", s)
    return [c.strip().replace("\\|", "|") for c in cells]


def _render_list(items: List[Tuple[int, bool, str]]) -> str:
    """items: (indent, ordered, text) -> nested <ul>/<ol>."""
    out: List[str] = []
    stack: List[Tuple[int, str]] = []
    for indent, ordered, text in items:
        tag = "ol" if ordered else "ul"
        if not stack or indent > stack[-1][0]:
            out.append("<%s>" % tag)
            stack.append((indent, tag))
        else:
            while len(stack) > 1 and indent < stack[-1][0]:
                out.append("</li></%s>" % stack.pop()[1])
            out.append("</li>")
        out.append("<li>" + inline(text))
    while stack:
        out.append("</li></%s>" % stack.pop()[1])
    return "".join(out)


def md_to_html(md: str) -> str:
    md = _COMMENT.sub("", md.replace("\r\n", "\n"))
    lines = md.split("\n")
    out: List[str] = []
    para: List[str] = []
    i = 0

    def flush() -> None:
        if para:
            out.append("<p>%s</p>" % "<br>\n".join(inline(p) for p in para))
            para.clear()

    while i < len(lines):
        ln = lines[i]
        st = ln.strip()
        if st.startswith("```") or st.startswith("~~~"):
            flush()
            fence = st[:3]
            lang = st[3:].strip()
            body = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(fence):
                body.append(lines[i])
                i += 1
            cls = ' class="language-%s"' % html.escape(lang) if lang else ""
            out.append("<pre><code%s>%s</code></pre>" % (cls, html.escape("\n".join(body))))
            i += 1
            continue
        if not st:
            flush()
            i += 1
            continue
        m = _HEADING.match(st)
        if m:
            flush()
            lvl = len(m.group(1))
            text = m.group(2)
            anchor = re.sub(r"[^\w\u4e00-\u9fff-]+", "-", text).strip("-").lower()
            out.append('<h%d id="%s">%s</h%d>' % (lvl, html.escape(anchor), inline(text), lvl))
            i += 1
            continue
        if _HR.match(st):
            flush()
            out.append("<hr>")
            i += 1
            continue
        if st.startswith("|") and i + 1 < len(lines) and _TABLE_SEP.match(lines[i + 1]):
            flush()
            head = _split_row(st)
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            t = ["<table><thead><tr>" + "".join("<th>%s</th>" % inline(c) for c in head) + "</tr></thead><tbody>"]
            for r in rows:
                r = r + [""] * (len(head) - len(r))
                t.append("<tr>" + "".join("<td>%s</td>" % inline(c) for c in r) + "</tr>")
            t.append("</tbody></table>")
            out.append("".join(t))
            continue
        if st.startswith(">"):
            flush()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            out.append("<blockquote>%s</blockquote>" % md_to_html("\n".join(quote)))
            continue
        if _LIST.match(ln):
            flush()
            items: List[Tuple[int, bool, str]] = []
            while i < len(lines):
                lm = _LIST.match(lines[i])
                if lm:
                    items.append((len(lm.group(1).expandtabs(4)), lm.group(2)[0].isdigit(), lm.group(3)))
                elif lines[i].strip() and items and lines[i].startswith((" ", "\t")):
                    ind, ordd, txt = items[-1]
                    items[-1] = (ind, ordd, txt + " " + lines[i].strip())
                else:
                    break
                i += 1
            out.append(_render_list(items))
            continue
        para.append(st)
        i += 1
    flush()
    return "\n".join(out)


def page(title: str, body_html: str, nav: Optional[List[Tuple[str, str]]] = None, refresh: int = 0) -> str:
    links = ""
    if nav:
        links = "<nav>%s</nav>" % "".join('<a href="%s">%s</a>' % (html.escape(h, quote=True), html.escape(t))
                                          for t, h in nav)
    meta = '<meta http-equiv="refresh" content="%d">' % refresh if refresh else ""
    return ("<!DOCTYPE html>\n<html lang=\"zh\"><head><meta charset=\"utf-8\">%s<title>%s</title><style>%s</style>"
            "</head><body>%s\n%s\n</body></html>\n" % (meta, html.escape(title), CSS, links, body_html))


def render_file(md_path: str, out_path: Optional[str] = None, title: Optional[str] = None) -> str:
    """Render a Markdown file to a standalone HTML page next to it; returns the output path."""
    import os

    from drdoom import util

    md = util.read_text(md_path)
    out_path = out_path or os.path.splitext(md_path)[0] + ".html"
    util.write_text(out_path, page(title or os.path.basename(md_path), md_to_html(md)))
    return out_path
