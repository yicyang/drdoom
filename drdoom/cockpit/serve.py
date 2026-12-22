"""``doom serve``: a read-mostly web dashboard (stdlib http.server).

Pages: ``/`` task list; ``/task/<id>`` state, pending gates, waiting reasons, milestones, verify verdicts
with A/B dot plots, reports, recent events; ``/task/<id>/r/<path>`` renders Markdown under the task dir
(SVG/HTML served as-is). ``POST /steer`` appends a ``steer`` event, which agents act on, so it must come
from this dashboard: the Host must be ours (config ``serve_hosts`` adds names, e.g. a tunnel), a browser Origin
must match it, and a form carries a per-process csrf value (or ``serve_token`` when configured).
Binds 127.0.0.1 by default. All numbers come from ``events.jsonl``.
"""
from __future__ import annotations

import glob
import hmac
import html
import ipaddress
import json
import os
import secrets
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from drdoom import util
from drdoom.ledger import config
from drdoom.ship import View, fmt_noise, fmt_ratio, svg, verdict_text
from drdoom.ship import html as H
from drdoom.ship.learn import milestone_table

VIEWABLE_DIRS = ("reports", "notes", "triage", "milestones", "profile", "lanes")
VIEWABLE_FILES = ("STATUS.md", "SPEC.md", "task.json", "env_report.json")
PROGRESS = ("try", "unit", "verify", "gate", "ms.plan", "ms.prep", "ms.close", "run", "freeze", "profile", "decide")
WAIT_PREFIX = ("lease", "machine", "wait", "await")
e = html.escape


def _short(d: Any, n: int = 140) -> str:
    s = json.dumps(d, ensure_ascii=False, sort_keys=True) if not isinstance(d, str) else d
    return s if len(s) <= n else s[:n - 1] + "…"


def waiting_reasons(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Wait-type events (lease / machine / wait / await) after the last progress event."""
    out = []
    for ev in reversed(events):
        k = str(ev.get("kind", ""))
        if k in PROGRESS:
            break
        d = ev.get("data") or {}
        if k.startswith(WAIT_PREFIX) or d.get("wait_reason") or d.get("waiting"):
            out.append({"seq": ev.get("seq"), "kind": k, "t": ev.get("t"),
                        "reason": d.get("reason") or d.get("wait_reason") or d.get("why") or d.get("detail") or _short(d, 100)})
    return list(reversed(out))


class _Handler(BaseHTTPRequestHandler):
    server_version = "doom-serve/1"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        pass

    @property
    def root(self) -> str:
        return self.server.tasks_root  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    def _send(self, code: int, body: str, ctype: str = "text/html; charset=utf-8", headers: Optional[Dict[str, str]] = None) -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _task(self, tid: str):
        from drdoom.ledger.core import DrDoomError, Task

        if not tid or "/" in tid or tid.startswith("."):
            return None
        try:
            return Task(tid, home=self.root)
        except DrDoomError:
            return None

    def _host_ok(self) -> bool:
        """Refuse foreign Host names: DNS rebinding would make this server same-origin with another site.
        IP literals cannot be rebound."""
        name = urllib.parse.urlsplit("//" + (self.headers.get("Host") or "")).hostname or ""
        if name in self.server.allowed_hosts:  # type: ignore[attr-defined]
            return True
        try:
            ipaddress.ip_address(name)
            return True
        except ValueError:
            return False

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        return not origin or urllib.parse.urlsplit(origin).netloc == (self.headers.get("Host") or "")

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._send(403, "unknown Host (config serve_hosts)", "text/plain; charset=utf-8")
        path = urllib.parse.urlparse(self.path).path
        parts = [urllib.parse.unquote(p) for p in path.split("/") if p]
        try:
            if not parts:
                return self._send(200, self.index_page())
            if parts[0] == "task" and len(parts) >= 2:
                t = self._task(parts[1])
                if t is None:
                    return self._send(404, H.page("not found", "<p>没有任务 %s</p>" % e(parts[1])))
                if len(parts) == 2:
                    return self._send(200, self.task_page(t))
                if parts[2] == "r" and len(parts) > 3:
                    return self.file_page(t, "/".join(parts[3:]))
                if parts[2] == "events.json":
                    return self._send(200, json.dumps(t.events.read()[-200:], ensure_ascii=False), "application/json; charset=utf-8")
            if parts == ["health"]:
                return self._send(200, "ok", "text/plain; charset=utf-8")
            return self._send(404, H.page("not found", "<p>404</p>"))
        except Exception as ex:  # keep the dashboard alive
            return self._send(500, H.page("error", "<pre>%s</pre>" % e(repr(ex))))

    def do_POST(self) -> None:
        if not self._host_ok() or not self._same_origin():
            return self._send(403, "cross-site request refused", "text/plain; charset=utf-8")
        path = urllib.parse.urlparse(self.path).path
        if path != "/steer":
            return self._send(404, "not found", "text/plain")
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(min(n, 1 << 16)).decode("utf-8", "replace")
        is_json = "json" in (self.headers.get("Content-Type") or "")
        if is_json:
            try:
                form = json.loads(raw or "{}")
            except ValueError:
                return self._send(400, json.dumps({"error": "bad json"}), "application/json")
        else:
            form = {k: v[0] for k, v in urllib.parse.parse_qs(raw).items()}
        want = self.server.token  # type: ignore[attr-defined]
        got = str(form.get("token") or self.headers.get("X-Doom-Token") or "")
        if want and not hmac.compare_digest(str(want), got):
            return self._send(403, json.dumps({"error": "bad token"}) if is_json else H.page("forbidden", "<p>token 不对</p>"),
                              "application/json" if is_json else "text/html; charset=utf-8")
        if not want and not is_json and not hmac.compare_digest(self.server.csrf, str(form.get("csrf") or "")):  # type: ignore[attr-defined]
            return self._send(403, H.page("forbidden", "<p>页面已过期，请刷新后重试</p>"))
        t = self._task(str(form.get("task") or ""))
        text = str(form.get("text") or "").strip()
        if t is None or not text:
            return self._send(400, json.dumps({"error": "task and text are required"}), "application/json")
        stop = str(form.get("stop") or "").lower() in ("1", "true", "on", "yes")
        ev = t.events.append("steer", {"text": text, "stop": stop}, by="serve")
        if is_json:
            return self._send(200, json.dumps({"ok": True, "seq": ev["seq"]}), "application/json")
        return self._send(303, "", headers={"Location": "/task/%s" % urllib.parse.quote(t.id)})

    # ------------------------------------------------------------------
    def index_page(self) -> str:
        from drdoom.ledger.core import DrDoomError, Task, list_tasks

        rows = []
        for tid in list_tasks(self.root):
            try:
                t = Task(tid, home=self.root)
            except DrDoomError:
                continue
            v = View(t.events.read(), t.cfg, tid)
            closed = sum(1 for m in v.ms_list() if m["status"] == "closed")
            last = v.events[-1].get("t") if v.events else ""
            rows.append("<tr><td><a href=\"/task/%s\">%s</a></td><td>%s</td><td>%s%s</td><td>%d / %d</td><td>%s</td><td>%s</td></tr>" % (
                urllib.parse.quote(tid), e(tid), e(t.cfg.get("title") or ""), e(v.state), "（已停止）" if t.stopped() else "",
                closed, len(v.milestones), ("<span class=warn>%d</span>" % len(v.pending_gates())) if v.pending_gates() else "0",
                e(last or "")))
        body = ["<h1>DrDoom 看板</h1>", "<p class=muted>任务目录 %s</p>" % e(self.root),
                "<table><thead><tr><th>任务</th><th>标题</th><th>状态</th><th>里程碑（关闭/全部）</th><th>待答问题</th><th>最后事件</th></tr></thead><tbody>",
                "".join(rows) or "<tr><td colspan=6>（没有任务）</td></tr>", "</tbody></table>"]
        return H.page("DrDoom", "\n".join(body), refresh=60)

    def task_page(self, t) -> str:
        from drdoom.cockpit import notify

        events = t.events.read()
        v = View(events, t.cfg, t.id)
        q = urllib.parse.quote(t.id)
        b: List[str] = ['<p><a href="/">← 全部任务</a></p>', "<h1>%s</h1>" % e(t.cfg.get("title") or t.id)]
        m = t.cfg.get("metric", {})
        b.append("<p>任务 <code>%s</code> · 状态 <b>%s</b>%s · %s / %s · 指标 %s（%s）· 目标 %s</p>" % (
            e(t.id), e(v.state), " <span class=warn>已停止</span>" if t.stopped() else "", e(t.cfg.get("kind")),
            e(str(m.get("level"))), e(str(m.get("name"))), e(str(m.get("direction"))), e(str(m.get("target")))))
        if t.cfg.get("goal"):
            b.append("<p>目标：%s</p>" % e(t.cfg["goal"]))
        # pending gates
        pend = v.pending_gates()
        b.append("<h2>待处理的 gate</h2>")
        b.append("<ul>%s</ul>" % "".join("<li class=warn>#%s【%s】%s</li>" % (x.get("_seq"), e(str(x.get("gate") or "—")), e(x.get("text", "")))
                                         for x in pend) if pend else "<p class=ok>没有待答问题</p>")
        # waiting / liveness
        waits = waiting_reasons(events)
        try:
            al = notify.task_alerts(t)
        except Exception:
            al = []
        b.append("<h2>等待与活性</h2>")
        items = ["<li>#%s %s：%s</li>" % (w["seq"], e(w["kind"]), e(str(w["reason"]))) for w in waits]
        items += ["<li class=warn>[%s] %s</li>" % (e(a.get("kind", "")), e(a.get("msg", ""))) for a in al]
        b.append("<ul>%s</ul>" % "".join(items) if items else "<p class=ok>没有等待（租约 / 机器）或活性告警</p>")
        # milestones
        b.append("<h2>里程碑</h2>")
        b.append(H.md_to_html(milestone_table(v, None, float(t.get("verify.review_ratio", 2.0) or 2.0))))
        # verifies with A/B dots
        b.append("<h2>验收</h2>")
        if not v.verify_order:
            b.append("<p class=muted>还没有验收</p>")
        for vid in v.verify_order[-8:][::-1]:
            d = v.verifies[vid]
            b.append("<h3>%s（%s）：%s</h3><p>r = %s，噪声 %s，同向块 %s/%s（k_min %s）%s</p>" % (
                e(vid), e(str(d.get("kind", "inc"))), e(verdict_text(d.get("verdict"), bool(d.get("strong")))),
                e(fmt_ratio(d.get("r"))), e(fmt_noise(d.get("noise"))), e(str(d.get("n_pos"))), e(str(d.get("n_blocks"))),
                e(str(d.get("k_min"))), ("，逐 case 回退：%s" % e(", ".join("%s %s" % (c.get("key", c) if isinstance(c, dict) else c,
                                                    fmt_ratio(c.get("r")) if isinstance(c, dict) else "")
                                         for c in d.get("regress_cases") or []))) if d.get("regress_cases") else ""))
            pts = v.unit_points(vid)
            if pts:
                b.append(svg.ab_dots(pts, title="%s 单元分布" % vid, verdict=d.get("verdict"), arm_order=d.get("arms")))
        # reports
        files = []
        for p in ["STATUS.md", "SPEC.md"] + sorted(os.path.relpath(x, t.dir) for x in glob.glob(t.path("reports", "*.md"))) + \
                sorted(os.path.relpath(x, t.dir) for x in glob.glob(t.path("notes", "*.md"))):
            if os.path.isfile(t.path(p)):
                files.append('<li><a href="/task/%s/r/%s">%s</a></li>' % (q, urllib.parse.quote(p), e(p)))
        b.append("<h2>报告与笔记</h2><ul>%s</ul>" % ("".join(files) or "<li class=muted>（无）</li>"))
        # recent events
        b.append("<h2>最近事件</h2><table><thead><tr><th>seq</th><th>时间</th><th>kind</th><th>by</th><th>lane</th><th>data</th></tr></thead><tbody>")
        for ev in events[-30:][::-1]:
            b.append("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td><code>%s</code></td></tr>" % (
                ev.get("seq"), e(str(ev.get("t", ""))), e(str(ev.get("kind", ""))), e(str(ev.get("by", ""))),
                e(str(ev.get("lane") or "")), e(_short(ev.get("data")))))
        b.append("</tbody></table>")
        # steer
        tok = '<input name="token" type="password" placeholder="serve_token"> ' if self.server.token else ""  # type: ignore[attr-defined]
        b.append('<h2>steer</h2><form method="post" action="/steer"><input type="hidden" name="task" value="%s">'
                 '<input type="hidden" name="csrf" value="%s">'
                 '<textarea name="text" rows="3" cols="80" placeholder="给编排者的指示"></textarea><br>%s'
                 '<label><input type="checkbox" name="stop" value="1"> 停止任务</label> <button type="submit">发送</button></form>'
                 % (e(t.id, quote=True), self.server.csrf, tok))  # type: ignore[attr-defined]
        return H.page("%s · DrDoom" % t.id, "\n".join(b), refresh=60)

    def file_page(self, t, rel: str) -> None:
        rel = rel.strip("/")
        full = os.path.realpath(t.path(rel))
        base = os.path.realpath(t.dir)
        rel = os.path.relpath(full, base)  # what is really opened, after ".." and links
        top = rel.split("/")[0]
        if not full.startswith(base + os.sep) or not (top in VIEWABLE_DIRS or rel in VIEWABLE_FILES) or not os.path.isfile(full):
            return self._send(404, H.page("not found", "<p>不可查看：%s</p>" % e(rel)))
        ext = os.path.splitext(full)[1].lower()
        if ext == ".svg":
            return self._send(200, util.read_text(full), "image/svg+xml; charset=utf-8")
        if ext == ".md":
            nav = [("← 任务", "/task/%s" % urllib.parse.quote(t.id))]
            return self._send(200, H.page(rel, H.md_to_html(util.read_text(full)), nav=nav))
        if ext in (".json", ".jsonl", ".txt", ".log", ".csv"):
            return self._send(200, util.read_text(full)[-(1 << 20):], "text/plain; charset=utf-8")
        if ext == ".html":
            return self._send(200, util.read_text(full), "text/html; charset=utf-8",
                              headers={"Content-Security-Policy": "script-src 'none'"})
        return self._send(415, H.page("unsupported", "<p>不支持的文件类型</p>"))


def make_server(host: str = "127.0.0.1", port: int = 0, home: Optional[str] = None,
                token: Optional[str] = None) -> ThreadingHTTPServer:
    """Create (not start) the dashboard server. ``home`` = tasks dir (default config.tasks_dir()).
    ``token`` defaults to config ``serve_token``; when set, POST /steer must carry it."""
    srv = ThreadingHTTPServer((host, port), _Handler)
    srv.daemon_threads = True
    srv.tasks_root = home or config.tasks_dir()  # type: ignore[attr-defined]
    if token is None:
        try:
            token = config.load().get("serve_token") or ""
        except Exception:
            token = ""
    srv.token = token  # type: ignore[attr-defined]
    srv.csrf = secrets.token_urlsafe(24)  # type: ignore[attr-defined]
    extra = config.load().get("serve_hosts") or []
    srv.allowed_hosts = {"localhost", host} | set([extra] if isinstance(extra, str) else extra)  # type: ignore[attr-defined]
    return srv


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    srv = make_server(host, port)
    print("doom serve: http://%s:%d/  （Ctrl-C 退出）" % (host, srv.server_address[1]))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
