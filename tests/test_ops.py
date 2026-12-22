"""Tests for ops modules: serve (dashboard), notify (payloads, alerts, watch), revive (decision table), runtime."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_report import HomeCase, drop_scratch, make_task, scratch_dir  # noqa: E402

from drdoom.cockpit import notify, revive, runtime  # noqa: E402


def ev(seq, kind, ts, **data):
    return {"seq": seq, "kind": kind, "ts": ts, "data": data}


class TestServe(HomeCase):
    def setUp(self):
        super().setUp()
        from drdoom import util
        from drdoom.cockpit import serve

        self.t = make_task()
        util.write_text(self.t.path("reports", "LEARN-R1.md"), "# 学习报告\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
        self.t.events.append("lease.wait", {"reason": "GPU 2,3 被其他进程占用"})
        self.t.events.append("verify", {"verify_id": "V9", "kind": "inc", "verdict": "accepted", "r": 1.3, "n": 3,
                                        "arms": ["A", "B"], "regress_cases": [{"key": "c64/tpot_ms", "r": 0.88}]})
        self.srv = serve.make_server("127.0.0.1", 0, token="s3cret")
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()
        self.base = "http://127.0.0.1:%d" % self.srv.server_address[1]

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        super().tearDown()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, r.read().decode("utf-8")

    def post(self, data, ctype="application/x-www-form-urlencoded"):
        body = urllib.parse.urlencode(data).encode() if "form" in ctype else json.dumps(data).encode()
        req = urllib.request.Request(self.base + "/steer", data=body, headers={"Content-Type": ctype}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8")

    def test_pages(self):
        code, html = self.get("/")
        self.assertEqual(code, 200)
        self.assertIn('href="/task/pilot-a"', html)
        code, html = self.get("/task/pilot-a")
        self.assertEqual(code, 200)
        for s in ("SDMA AR overlap", "是否推送到上游", "GPU 2,3 被其他进程占用", "<svg", "accepted, strong", "stack",
                  "reports/LEARN-R1.md", 'action="/steer"', "逐 case 回退：c64/tpot_ms -12.0%"):
            self.assertIn(s, html)
        self.assertNotIn("M2 是否换方向", html.split("待处理的 gate")[1].split("等待与活性")[0])  # answered by decide
        code, html = self.get("/task/pilot-a/r/reports/LEARN-R1.md")
        self.assertIn("<table>", html)
        with self.assertRaises(urllib.error.HTTPError):
            self.get("/task/pilot-a/r/..%2F..%2Fconfig.json")
        with self.assertRaises(urllib.error.HTTPError):
            self.get("/task/nope")

    def test_steer_requires_token(self):
        code, _ = self.post({"task": "pilot-a", "text": "先做 M3", "token": "wrong"})
        self.assertEqual(code, 403)
        self.assertIsNone(self.t.events.last("steer"))
        code, body = self.post({"task": "pilot-a", "text": "先做 M3", "token": "s3cret", "stop": "1"}, "application/json")
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body)["ok"])
        st = self.t.events.last("steer")
        self.assertEqual(st["data"], {"text": "先做 M3", "stop": True})
        self.assertEqual(st["by"], "serve")
        code, html = self.post({"task": "pilot-a", "text": "继续", "token": "s3cret"})
        self.assertEqual(code, 200)  # 303 followed to the task page
        self.assertIn("继续", html)


class TestNotify(unittest.TestCase):
    def test_payloads(self):
        out = {}
        for fmt in notify.FORMATS:
            res = notify.send("任务 t1 停滞", {"format": fmt, "url": "https://example.invalid/hook", "dry_run": True,
                                            "secret": "k"}, title="DrDoom")
            self.assertTrue(res["ok"] and res["dry_run"])
            out[fmt] = res["payload"]
        self.assertEqual(out["slack"]["body"], {"text": "[DrDoom] 任务 t1 停滞"})
        self.assertEqual(out["wecom"]["body"], {"msgtype": "text", "text": {"content": "[DrDoom] 任务 t1 停滞"}})
        self.assertEqual(out["feishu"]["body"]["msg_type"], "text")
        self.assertIn("sign", out["feishu"]["body"])
        self.assertEqual(out["json"]["body"]["text"], "任务 t1 停滞")
        self.assertEqual(out["ntfy"]["body"], "任务 t1 停滞")
        self.assertEqual(out["ntfy"]["headers"]["Title"], "DrDoom")
        with self.assertRaises(ValueError):
            notify.payload("x", "carrier-pigeon")
        res = notify.send("x", {"format": "json", "url": ""}, dry_run=False)
        self.assertFalse(res["ok"])

    def test_alerts(self):
        now = 100000.0
        hb = {"heartbeat_min": 30, "report_min": 60, "timeout_s": 600}
        kinds = lambda evs, **kw: sorted(a["kind"] for a in notify.alerts(evs, now, hb, **kw))  # noqa: E731
        fresh = [ev(1, "task.new", now - 60), ev(2, "brief", now - 30, text="ok")]
        self.assertEqual(kinds(fresh), [])
        stale = [ev(1, "task.new", now - 4000), ev(2, "brief", now - 3000, text="x")]
        a = notify.alerts(stale, now, hb)
        self.assertEqual([x["kind"] for x in a], ["stale"])
        self.assertEqual(a[0]["severity"], "warn")
        self.assertEqual(notify.alerts([ev(1, "brief", now - 6000)], now, hb)[0]["severity"], "severe")
        self.assertEqual(kinds(stale, file_mtime=now - 10), ["no_record"])
        asked = [ev(1, "task.new", now - 9000), ev(2, "brief", now - 4000, text="批准 plan？", gate="plan", ask=True)]
        self.assertEqual(kinds(asked), ["await_user"])
        answered = asked + [ev(3, "decide", now - 100, gate="plan", text="ok")]
        self.assertEqual(kinds(answered), [])
        noreport = [ev(1, "brief", now - 5000), ev(2, "try", now - 60, status="ok")]
        self.assertEqual(kinds(noreport), ["no_report"])
        lost = [ev(1, "brief", now - 100), ev(2, "run.start", now - 1000, run_id="r1")]
        self.assertEqual(kinds(lost), ["run_lost"])
        self.assertEqual(kinds(lost + [ev(3, "run", now - 50, run_id="r1", rc=0)]), [])
        done = stale + [ev(3, "state", now - 2900, to="done")]
        self.assertEqual(kinds(done), [])

    def test_watch_dedups(self):
        home = scratch_dir()
        old = os.environ.get("DRDOOM_HOME")
        os.environ["DRDOOM_HOME"] = home
        try:
            t = make_task("w1")
            sent = []
            later = lambda: time.time() + 7200  # noqa: E731
            r1 = notify.watch(["w1"], once=True, cfg={"format": "json"}, sender=lambda text, c: sent.append(text) or {"ok": True},
                              now_fn=later)
            self.assertTrue(r1)
            self.assertIn("await_user", sent[0])
            r2 = notify.watch(["w1"], once=True, cfg={}, sender=lambda text, c: sent.append(text), now_fn=later)
            self.assertEqual(r2, [])
            self.assertEqual(len(sent), 1)
            self.assertTrue(t.id)
        finally:
            if old is None:
                os.environ.pop("DRDOOM_HOME", None)
            else:
                os.environ["DRDOOM_HOME"] = old
            drop_scratch(home)


class TestServeWithoutToken(HomeCase):
    """The default setup: no serve_token. Only this dashboard's own page may post instructions."""

    def setUp(self):
        super().setUp()
        from drdoom.cockpit import serve

        self.t = make_task()
        self.t.mkdir("runs", "r1")
        with open(self.t.path("runs", "r1", "stdout.log"), "w") as f:
            f.write("private log")
        self.srv = serve.make_server("127.0.0.1", 0, token="")
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        super().tearDown()

    def req(self, method, path, body=None, **headers):
        import http.client

        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=10)
        c.request(method, path, body=body, headers={k.replace("_", "-"): v for k, v in headers.items()})
        r = c.getresponse()
        return r.status, r.read().decode()

    def test_other_sites_cannot_steer_or_read(self):
        form = {"Content_Type": "application/x-www-form-urlencoded"}
        body = "task=%s&text=hi" % self.t.id
        self.assertEqual(self.req("POST", "/steer", body, **form)[0], 403)                      # no csrf value
        good = body + "&csrf=" + self.srv.csrf
        self.assertEqual(self.req("POST", "/steer", good, Origin="http://evil.example", **form)[0], 403)
        self.assertEqual(self.req("POST", "/steer", good, Host="evil.example", **form)[0], 403)
        self.assertEqual(self.req("GET", "/", Host="evil.example")[0], 403)                     # DNS rebinding
        self.assertIsNone(self.t.events.last("steer"))
        self.assertIn(self.srv.csrf, self.req("GET", "/task/" + self.t.id)[1])
        self.assertEqual(self.req("POST", "/steer", good, **form)[0], 303)
        self.assertEqual(self.t.events.last("steer")["data"]["text"], "hi")

    def test_dot_dot_does_not_leave_the_viewable_directories(self):
        self.t.mkdir("reports")
        for p in ("runs/r1/stdout.log", "reports/../runs/r1/stdout.log", "reports/%2e%2e/runs/r1/stdout.log"):
            self.assertEqual(self.req("GET", "/task/%s/r/%s" % (self.t.id, p))[0], 404, p)


class TestRevivePids(HomeCase):
    def test_live_owner_or_agent_blocks_a_second_agent(self):
        import subprocess

        from drdoom.cockpit import revive

        t = make_task()
        d = t.mkdir("runs", "r9")
        for name, text in (("cmd.txt", "x"), ("owner.pid", str(os.getpid()))):
            with open(os.path.join(d, name), "w") as f:
                f.write(text)
        late = time.time() + 10 ** 6
        self.assertEqual(revive.task_state(t, {}, late)["open_run"], "r9")   # far past the timeout, still owned
        with open(os.path.join(d, "owner.pid"), "w") as f:
            f.write("999999999")
        self.assertIsNone(revive.task_state(t, {}, late)["open_run"])
        p = subprocess.Popen(["sleep", "60"])
        try:
            rec = {"revives": [{"ts": 1, "progress_seq": 0, "pid": p.pid, "pid_start": revive._proc_start(p.pid)}]}
            st = revive.task_state(t, rec, late)
            self.assertEqual((st["agent_pid"], revive.decide(st)["action"]), (p.pid, "skip"))
        finally:
            p.kill()
        st = revive.task_state(t, rec, late)  # exited but not reaped: a zombie is not a working agent
        self.assertIsNone(st["agent_pid"])
        p.wait()


class TestReviveDecide(unittest.TestCase):
    BASE = {"state": "loop", "stopped": False, "pending": [], "open_run": None, "idle_min": 90.0, "revives_24h": 0,
            "no_progress": 0}

    def act(self, **kw):
        return revive.decide(dict(self.BASE, **kw))

    def test_table(self):
        cases = [
            ({}, "revive"),
            ({"state": "done"}, "stop"),
            ({"stopped": True}, "stop"),
            ({"pending": [{"gate": "plan", "text": "?"}]}, "skip"),
            ({"open_run": "r7"}, "skip"),
            ({"idle_min": 59.0}, "skip"),
            ({"idle_min": 60.0}, "revive"),
            ({"revives_24h": 5}, "revive"),
            ({"revives_24h": 6}, "skip"),
            ({"no_progress": 1}, "revive"),
            ({"no_progress": 2}, "stop"),
            ({"no_progress": 2, "idle_min": 10}, "skip"),
            ({"pending": [{"gate": "plan"}], "no_progress": 5}, "skip"),
        ]
        for kw, want in cases:
            d = self.act(**kw)
            self.assertEqual(d["action"], want, kw)
            self.assertTrue(d["reason"])
        self.assertTrue(self.act(no_progress=2)["notify"])
        self.assertIn("plan", self.act(pending=[{"gate": "plan"}])["reason"])
        self.assertEqual(revive.decide(dict(self.BASE, idle_min=20), {"idle_min": 15})["action"], "revive")

    def test_no_progress_streak(self):
        self.assertEqual(revive.no_progress_streak([], 10), 0)
        self.assertEqual(revive.no_progress_streak([{"progress_seq": 10}], 10), 1)
        self.assertEqual(revive.no_progress_streak([{"progress_seq": 10}], 12), 0)
        self.assertEqual(revive.no_progress_streak([{"progress_seq": 5}, {"progress_seq": 10}, {"progress_seq": 10}], 10), 2)
        self.assertEqual(revive.no_progress_streak([{"progress_seq": 5}, {"progress_seq": 8}, {"progress_seq": 10}], 10), 1)


class TestReviveRun(HomeCase):
    def test_build_command(self):
        self.assertEqual(revive.build_command("copilot", "go", cfg={}), ["copilot", "-p", "go", "--allow-all-tools"])
        cmd = revive.build_command("claude", "go", cfg={})
        self.assertEqual(cmd[:3], ["claude", "-p", "go"])
        self.assertEqual(revive.build_command("copilot", "go", cfg={"revive": {"copilot_flags": ["--x"], "copilot_cmd": "/opt/c"}}),
                         ["/opt/c", "-p", "go", "--x"])

    def test_tick_lifecycle(self):
        t = make_task("rv")
        t.events.append("decide", {"text": "推送", "gate": "integrate", "quote": "推", "default": False})
        launched = []

        def runner(cmd, cwd, log):
            launched.append((cmd, cwd))
            return {"pid": 4242}

        self.assertEqual(revive.tick("rv", runner=runner)["action"], "skip")  # not enabled
        rec = revive.start(t, runtime="copilot")  # Task object or id
        self.assertTrue(rec["enabled"])
        self.assertTrue(os.path.isfile(os.path.join(self.home, "revive", "rv.json")))
        now = time.time()
        self.assertEqual(revive.tick("rv", now=now + 600, runner=runner)["action"], "skip")  # idle 10 min
        d = revive.tick("rv", now=now + 3 * 3600, runner=runner)
        self.assertEqual(d["action"], "revive")
        cmd, cwd = launched[0]
        self.assertEqual(cmd[0], "copilot")
        self.assertEqual(cwd, t.dir)
        for s in ("目标与现状", "下一步", "待处理的 gate", "关键文件", "rv"):
            self.assertIn(s, cmd[2])
        # second revive without progress -> streak 1, still revives; third check -> stop + brief
        self.assertEqual(revive.tick("rv", now=now + 6 * 3600, runner=runner)["action"], "revive")
        notes = []
        d = revive.tick("rv", now=now + 9 * 3600, runner=runner, notifier=notes.append)
        self.assertEqual(d["action"], "stop")
        self.assertEqual(len(launched), 2)
        self.assertTrue(notes)
        self.assertEqual(t.events.last("brief")["by"], "revive")
        st = revive.status("rv")
        self.assertFalse(st["enabled"])
        self.assertEqual(len(st["revives"]), 2)
        revive.stop(t)
        self.assertFalse(revive.load_rec("rv")["enabled"])
        self.assertIs(revive.handoff_text, revive.handoff)

    def test_pending_question_blocks(self):
        make_task("rq")  # has a pending integrate question
        revive.start("rq", runtime="claude")
        d = revive.tick("rq", now=time.time() + 3 * 3600, runner=lambda *a: {"pid": 1})
        self.assertEqual(d["action"], "skip")
        self.assertIn("integrate", d["reason"])

    def test_open_run_blocks_until_lost(self):
        t = make_task("ro")
        t.events.append("decide", {"text": "推送", "gate": "integrate", "quote": "推", "default": False})
        os.makedirs(t.path("runs", "r1"))
        with open(t.path("runs", "r1", "cmd.txt"), "w") as f:
            f.write("sleep 1000\n")
        old = time.time() - 3 * 3600
        os.utime(t.path("runs", "r1", "cmd.txt"), (old, old))
        revive.start("ro", runtime="claude")
        st = revive.task_state(t, revive.load_rec("ro"), now=old + 600)
        self.assertEqual(st["open_run"], "r1")
        self.assertEqual(revive.decide(dict(st, idle_min=999))["action"], "skip")
        st = revive.task_state(t, revive.load_rec("ro"), now=time.time() + 3 * 3600)
        self.assertIsNone(st["open_run"])  # older than timeout + 300 s: lost, no longer explains the silence

    def test_handoff(self):
        t = make_task("ho")
        text = revive.handoff(t)
        for s in ("# 交接：任务 ho", "## 目标与现状", "## 环境", "## 测量", "## 已排除", "## 待处理的 gate", "## 下一步", "## 关键文件",
                  "FP8 传输", "是否推送到上游"):
            self.assertIn(s, text)


class TestRuntime(unittest.TestCase):
    def setUp(self):
        self.d = scratch_dir()
        self.src = os.path.join(self.d, "skills")
        for name in ("drdoom-orchestrator", "drdoom-lane"):
            os.makedirs(os.path.join(self.src, name))
            with open(os.path.join(self.src, name, "SKILL.md"), "w") as f:
                f.write("---\nname: %s\n---\n" % name)
        os.makedirs(os.path.join(self.src, "not-a-skill"))

    def tearDown(self):
        drop_scratch(self.d)

    def test_paths(self):
        home = os.path.join(self.d, "home")
        self.assertEqual(runtime.skill_dir("claude", "user", home=home), os.path.join(home, ".claude", "skills"))
        self.assertEqual(runtime.skill_dir("copilot", "user", home=home), os.path.join(home, ".copilot", "skills"))
        self.assertEqual(runtime.skill_dir("claude", "project", "/r"), "/r/.claude/skills")
        self.assertEqual(runtime.skill_dir("copilot", "project", "/r"), "/r/.github/skills")
        self.assertIn("unverified, see spike S7", runtime.copilot.__doc__)
        with self.assertRaises(ValueError):
            runtime.skill_dir("claude", "project")

    def test_install(self):
        home = os.path.join(self.d, "home")
        plan = runtime.install(self.src, "both", "user", home=home, dry_run=True)
        self.assertEqual(len(plan), 4)
        self.assertFalse(os.path.exists(home))
        res = runtime.install(self.src, "claude", "user", home=home)
        self.assertEqual(sorted(r["skill"] for r in res), ["drdoom-lane", "drdoom-orchestrator"])
        self.assertTrue(os.path.isfile(os.path.join(home, ".claude", "skills", "drdoom-lane", "SKILL.md")))
        res = runtime.install(self.src, "copilot", "project", project_root=os.path.join(self.d, "repo"))
        self.assertTrue(os.path.isfile(os.path.join(self.d, "repo", ".github", "skills", "drdoom-orchestrator", "SKILL.md")))
        self.assertEqual(runtime.install(self.src, "claude", "user", home=home)[0]["action"], "replace")


if __name__ == "__main__":
    unittest.main()
