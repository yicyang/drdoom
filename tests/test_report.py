"""Tests for drdoom/report: svg, placeholders + check, LEARN / REPORT / ENTRY generation, html."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRATCH = os.path.join(HERE, "_scratch")

from drdoom.report import View, as_ratio, svg  # noqa: E402
from drdoom.report import entry as E  # noqa: E402
from drdoom.report import final as F  # noqa: E402
from drdoom.report import html as H  # noqa: E402
from drdoom.report import learn as L  # noqa: E402


def scratch_dir() -> str:
    os.makedirs(SCRATCH, exist_ok=True)
    return tempfile.mkdtemp(dir=SCRATCH)


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def drop_scratch(d: str) -> None:
    shutil.rmtree(d, ignore_errors=True)
    try:
        os.rmdir(SCRATCH)
    except OSError:
        pass


class HomeCase(unittest.TestCase):
    """Sets DRDOOM_HOME to a scratch dir for the duration of each test."""

    def setUp(self) -> None:
        self.home = scratch_dir()
        self._old = os.environ.get("DRDOOM_HOME")
        os.environ["DRDOOM_HOME"] = self.home

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("DRDOOM_HOME", None)
        else:
            os.environ["DRDOOM_HOME"] = self._old
        drop_scratch(self.home)


def _units(t, vid, a_vals, b_vals, key="c16/tpot_ms"):
    for blk, (a, b) in enumerate(zip(a_vals, b_vals), 1):
        order = [("A", a), ("B", b)] if blk % 2 else [("B", b), ("A", a)]
        for i, (arm, val) in enumerate(order):
            t.events.append("unit", {"verify_id": vid, "arm": arm, "block": blk, "idx": i, "status": "ok", "void_reason": None,
                                     "values": {key: val}, "artifact": "x", "evidence": {}, "duration_s": 600})


def make_task(tid: str = "pilot-a"):
    """A synthetic serving task: M1 accepted (strong), M2 stack, a dead end, decisions, one pending gate."""
    from drdoom.core import Task

    t = Task.create(tid, {"title": "试点 A", "goal": "复现 SDMA AR overlap", "kind": "pipeline",
                          "repos": [{"name": "sglang", "path": "/nonexistent/sglang", "role": "target"}],
                          "metric": {"name": "tpot_ms", "direction": "min", "level": "serving", "target": 1.08}})
    ap = t.events.append
    ap("state", {"from": "spec", "to": "preflight", "why": "", "forced": False})
    ap("brief", {"text": "spec 请确认", "gate": "spec", "ask": True})
    ap("decide", {"text": "按 spec 执行", "gate": "spec", "quote": "可以", "default": False, "delegate_until": None})
    ap("freeze", {"baseline": {"sglang": "abc"}, "contract_hash": "h", "oracle": {}, "invariant_hash": "i", "noise_floor": 0.006,
                  "units": {"c16/tpot_ms": "ms"}, "values": {"c16/tpot_ms": 12.16}, "required_keys": ["c16/tpot_ms"]})
    ap("ms.plan", {"n": 1, "title": "SDMA AR overlap", "category": "comm-overlap", "expect": 1.10, "basis": "profile AR 28%",
                   "ceiling": 1.25, "lanes": ["sdma"], "deviation": None})
    _units(t, "V1", [12.2, 12.1, 12.15, 12.2], [11.0, 10.95, 11.02, 11.0])
    ap("verify", {"verify_id": "V1", "key": "k1", "arms": ["A", "B"], "kind": "inc", "verdict": "accepted", "r": 1.104,
                  "noise": 0.004, "thr": 0.02, "n_blocks": 4, "n_pos": 4, "k_min": 4, "strong": True,
                  "per_case": {"c16/tpot_ms": {"r": 1.104, "noise": 0.004}}, "regress_cases": [], "units_ok": 8, "units_void": 0})
    ap("verify", {"verify_id": "V2", "key": "k1c", "arms": ["F", "C"], "kind": "cum", "verdict": "accepted", "r": 1.104,
                  "noise": 0.005, "thr": 0.02, "n_blocks": 4, "n_pos": 4, "k_min": 4, "strong": True,
                  "per_case": {"c16/tpot_ms": 1.104}, "regress_cases": []})
    ap("ms.prep", {"n": 1, "lane": "sdma", "candidate": {"sglang": "def"}, "verify_ids": ["V1", "V2"]})
    ap("gate", {"gate": "parity", "result": "n/a", "level": "serving", "detail": "baseline_nondeterministic", "verify_id": "V1"})
    ap("ms.close", {"n": 1, "tag": "doom/pilot-a/M1", "commits": {"sglang": "def"}, "expect": 1.10, "measured_inc": 1.104,
                    "measured_cum": 1.104, "verdict": "accepted", "chain": {"seq": 10, "hash": "x"}, "anchor": "local"})
    ap("ms.push", {"n": 1, "repos": {"sglang": "pushed"}})
    ap("note", {"text": "FP8 传输：量化 kernel 占 CU，收益低于 bf16", "kind": "deadend"}, lane="fp8")
    ap("ms.plan", {"n": 2, "title": "chunk 数调优", "category": "tuning", "expect": 1.03})
    _units(t, "V3", [11.0, 11.0, 11.0, 11.0], [10.4, 11.2, 10.5, 11.1])
    ap("verify", {"verify_id": "V3", "key": "k2", "arms": ["A", "B"], "kind": "inc", "verdict": "stack", "r": 1.05,
                  "noise": 0.01, "thr": 0.02, "n_blocks": 4, "n_pos": 2, "k_min": 4, "strong": False,
                  "per_case": {"c16/tpot_ms": {"r": 1.05, "noise": 0.01}}, "regress_cases": []})
    ap("ms.prep", {"n": 2, "lane": "chunks", "candidate": {"sglang": "fed"}, "verify_ids": ["V3"]})
    ap("brief", {"text": "M2 是否换方向", "gate": "plan", "ask": True})
    ap("decide", {"text": "继续", "gate": "plan", "quote": "", "default": True, "delegate_until": "2026-12-31"})
    ap("brief", {"text": "是否推送到上游？", "gate": "integrate", "ask": True})
    return t


NARRATIVE = """# 叙述

## 1. 一句话结论

SDMA 分块推送把 all-reduce 藏到计算后面，TPOT 收益 {{M1:serving:c16:tpot_ms:r_inc}}。

## 2. 问题画像

prefill 的通信在关键路径上，基线噪声底 {{F:serving:*:*:noise_floor}}。

## 3. 做了什么、为什么有效

分块后对端逐块求和，累计 {{R1:serving:c16:tpot_ms:r_cum}}，chunk 调优 {{M2:serving:c16:tpot_ms:r_inc}}。

## 4. 试过但没用的（死路）

- FP8 传输：量化 kernel 占 CU，[GEAK] 报告过 +26.9% [GEAK]。

## 5. 预测 vs 实测

M1 预测 {{M1:serving:*:*:expect}}，实测 {{M1:serving:*:*:r_inc}}；裸数字 12% 会被抓。

## 6. 可迁移的结论

gfx942、TP2、Qwen3.5-35B 的 16x12K prefill。

## 7. 延伸阅读

- knowledge/cards/sdma-ar-overlap-chunked-prefill.md
"""


class TestSvg(unittest.TestCase):
    def parse(self, text: str) -> ET.Element:
        root = ET.fromstring(text)
        self.assertTrue(root.tag.endswith("svg"))
        return root

    def test_all_charts_are_valid_xml(self):
        self.parse(svg.stacked_bars([{"label": "R1 <base>", "parts": {"compute": 0.5, "exposed_comm": 0.3, "idle": 0.2}},
                                     {"label": "R2 & co", "parts": {"compute": 0.7, "idle": 0.1}}]))
        self.parse(svg.trajectory([{"label": "F", "value": 1.0}, {"label": "M1", "value": 1.1, "lo": 1.09, "hi": 1.11}]))
        self.parse(svg.ab_dots([{"arm": "A", "block": 1, "value": 1.0, "status": "ok"},
                                {"arm": "B", "block": 1, "value": 1.1, "status": "ok"},
                                {"arm": "B", "block": 2, "value": 0.9, "status": "void"}], verdict="stack"))
        self.parse(svg.timeline([{"stream": "compute", "intervals": [(0, 10, "gemm<1>", "compute"), (10, 5, "moe", "compute")]},
                                 {"stream": "sdma", "intervals": [(2, 6, "push \"x\"", "sdma")]}]))
        self.parse(svg.scatter([{"label": "M1", "expect": 10, "measured": 10.4}, {"label": "M2", "expect": 3, "measured": -1}]))
        for fn in (svg.stacked_bars, svg.trajectory, svg.ab_dots, svg.timeline, svg.scatter):
            self.parse(fn([]))

    def test_escaping_and_diagonal(self):
        root = self.parse(svg.scatter([{"label": "<M1&>", "expect": 5, "measured": 6}]))
        texts = [t.text for t in root.iter() if t.tag.endswith("text")]
        self.assertIn("<M1&>", texts)
        self.assertTrue(any(el.tag.endswith("line") and (el.findtext("{http://www.w3.org/2000/svg}title") == "y = x")
                            for el in root.iter()))

    def test_stacked_bars_rejects_overlapping_parts(self):
        with self.assertRaises(ValueError):
            svg.stacked_bars([{"label": "R1", "parts": {"compute": 0.8, "dispatch_floor": 0.6}}])

    def test_ab_dots_shows_pairing_direction(self):
        stack = svg.ab_dots([{"arm": "A", "block": 1, "value": 1.0}, {"arm": "B", "block": 1, "value": 1.2},
                             {"arm": "A", "block": 2, "value": 1.0}, {"arm": "B", "block": 2, "value": 0.95}], verdict="stack")
        self.assertIn("1 升 / 1 降", stack)
        self.assertIn("#e53935", stack)


class TestCheck(unittest.TestCase):
    def rules(self, text):
        return [v["rule"] for v in L.check(text)]

    def test_bare_number_rules(self):
        self.assertEqual(self.rules("收益 12%。"), ["bare_number"])
        self.assertEqual(self.rules("收益 {{M3:serving:c16:tpot_ms:r_inc}}。"), [])
        self.assertEqual(self.rules("运行 `code 12%` 即可"), [])
        self.assertEqual(self.rules("模型 Qwen3.5-35B，shape 16x12K，ROCm 6.4，c16，TP2"), [])
        self.assertEqual(self.rules("GEAK 报告 +26.9% [GEAK]。"), [])
        for bad in ("快了 1.3x", "快了 1.3×", "TPOT 降 8 ms", "吞吐 46.0K tok/s", "带宽 52 GB/s", "快了三倍", "省了两毫秒",
                    "每次 2.45 µs", "算力 300 TFLOPS"):
            self.assertEqual(self.rules(bad), ["bare_number"], bad)

    def test_code_block_and_comment_ignored(self):
        self.assertEqual(self.rules("```\nspeedup 1.3x 12%\n```\n<!-- 12% -->\n"), [])

    def test_citation_must_follow_in_same_sentence(self):
        self.assertEqual(self.rules("GEAK 的收益是 +26.9%。来源见 [GEAK]"), ["bare_number"])

    def test_placeholder_syntax(self):
        self.assertEqual(self.rules("{{M3:serving}}"), ["placeholder_syntax"])
        self.assertEqual(self.rules("{{X3:serving:c16:tpot_ms:r_inc}}"), ["placeholder_syntax"])

    def test_word_limits(self):
        long1 = "## 1. 结论\n\n" + "很" * 81 + "\n"
        self.assertIn("word_limit", self.rules(long1))
        self.assertEqual(self.rules("## 1. 结论\n\n" + "很" * 80 + "\n"), [])
        sec4 = "## 4. 死路\n\n- " + "慢" * 151 + "\n- 短的一条\n"
        vs = [v for v in L.check(sec4) if v["rule"] == "word_limit"]
        self.assertEqual(len(vs), 1)
        self.assertIn("死路条目", vs[0]["msg"])
        self.assertIn("word_limit", self.rules("## 3. 做法\n\n" + "字" * 401))


class TestPlaceholders(HomeCase):
    def setUp(self):
        super().setUp()
        self.t = make_task()
        self.v = View(self.t.events.read(), self.t.cfg, self.t.id)
        self.r = L.Resolver(self.v)

    def res(self, body):
        return self.r.resolve(L.parse_ref(body))

    def test_render_accepted_with_unit_and_verdict(self):
        self.assertEqual(self.res("M1:serving:c16:tpot_ms:r_inc"), ("+10.4%（accepted, strong）", False))
        self.assertEqual(self.res("M1:serving:*:*:expect")[0], "+10.0%（预测）")
        self.assertEqual(self.res("F:serving:c16:tpot_ms:value")[0], "12.16 ms（冻结基线）")
        self.assertIn("ms（A 臂中位数", self.res("M1:serving:c16:tpot_ms:med_A")[0])
        self.assertEqual(self.res("pilot-a:R1:serving:*:*:r_cum")[0], "+10.4%（accepted, strong）")
        self.assertIn("推算", self.res("R1:serving:*:*:r_chain")[0])

    def test_stack_is_marked(self):
        text, warn = self.res("M2:serving:c16:tpot_ms:r_inc")
        self.assertTrue(warn)
        self.assertTrue(text.startswith("⚠️"))
        self.assertIn("stack", text)

    def test_unresolved(self):
        for bad in ("M9:serving:*:*:r_inc", "M1:kernel:c16:tpot_ms:r_inc", "M1:serving:c99:tpot_ms:r_inc", "M2:serving:*:*:r_cum"):
            with self.assertRaises(ValueError, msg=bad):
                self.res(bad)
        out, probs = L.render("x {{M9:serving:*:*:r_inc}}", self.r)
        self.assertIn("⟦未解析", out)
        self.assertEqual(probs[0]["rule"], "unresolved")

    def test_case_among_several_does_not_borrow_aggregate_verdict(self):
        vv = {"verdict": "accepted", "strong": True, "regress_cases": [{"key": "c64/tpot_ms", "r": 0.88}],
              "per_case": {"c16/tpot_ms": {"r": 1.5}, "c64/tpot_ms": {"r": 0.88}}}
        self.assertEqual(L.Resolver._fmt_r(L._per_case(vv, "c64", "tpot_ms"), "r_inc")[0], "-12.0%（逐 case 回退）")
        self.assertEqual(L.Resolver._fmt_r(L._per_case(vv, "c16", "tpot_ms"), "r_inc")[0], "+50.0%（逐 case）")

    def test_as_ratio(self):
        self.assertAlmostEqual(as_ratio("+10%"), 1.10)
        self.assertAlmostEqual(as_ratio(0.1), 1.10)
        self.assertAlmostEqual(as_ratio("1.2x"), 1.2)
        self.assertAlmostEqual(as_ratio({"r": 1.05}), 1.05)


class TestLearnBuild(HomeCase):
    def test_build_from_events(self):
        t = make_task()
        from drdoom import util

        util.write_text(t.path("notes", "learn-R1.md"), NARRATIVE)
        util.write_json(t.path("profile", "timeline-R1.json"),
                        {"before": [{"stream": "compute", "intervals": [[0, 10, "gemm", "compute"]]},
                                    {"stream": "comm", "intervals": [[10, 4, "ar", "comm"]]}],
                         "after": [{"stream": "compute", "intervals": [[0, 10, "gemm", "compute"]]},
                                   {"stream": "sdma", "intervals": [[2, 4, "push", "sdma"]]}]})
        util.write_json(t.path("triage", "signals.json"), {"partition": {"compute": 0.6, "exposed_comm": 0.28, "idle": 0.12}})
        t.events.append("analyze", {"paths": {}, "signals_path": "triage/signals.json", "candidates_path": None})
        res = L.build(t, record=True)
        self.assertEqual(res["round"], 1)
        md = _read(res["path"])
        self.assertIn("+10.4%（accepted, strong）", md)
        self.assertIn("⚠️+5.0%（stack", md)
        self.assertIn("| M1 | SDMA AR overlap", md)
        self.assertIn("FP8 传输", md)  # dead end from note kind=deadend
        self.assertIn("冻结基线 c16/tpot_ms", md)
        self.assertNotIn("{{@", md)
        for name in ("breakdown", "trajectory", "ab", "timeline", "scatter"):
            self.assertTrue(res["charts"][name], name)
            for p in res["charts"][name]:
                self.assertTrue(os.path.isfile(p))
                ET.parse(p)
                self.assertEqual(os.path.dirname(p), os.path.dirname(res["path"]))
                self.assertIn("](%s)" % os.path.basename(p), md)
        self.assertEqual([v["text"] for v in res["violations"]], ["12%"])
        self.assertTrue(os.path.isfile(res["html"]))
        self.assertEqual(t.events.last("learn")["data"]["round"], 1)
        self.assertEqual(L.next_round(View(t.events.read(), t.cfg, t.id)), 2)
        # check_file finds the owning task and resolves placeholders
        vs = L.check_file(t.path("notes", "learn-R1.md"))
        self.assertEqual([v["rule"] for v in vs], ["bare_number"])

    def test_cli_entry_points(self):
        t = make_task()
        self.assertEqual(L.check_file(L.narrative_path(t))[0]["rule"], "missing")
        p = L.write(t)
        t.events.append("learn", {"round": None, "path": p})  # round recovered from the path
        self.assertEqual(L.next_round(View(t.events.read(), t.cfg, t.id)), 2)
        self.assertTrue(L.narrative_path(t).endswith("learn-R2.md"))
        self.assertIn("## 7. 验收明细", _read(F.write(t, done=True)))
        self.assertNotIn("## 7. 验收明细", _read(F.write(t)))

    def test_missing_narrative_creates_skeleton(self):
        t = make_task()
        res = L.build(t, k=1)
        self.assertTrue(res["narrative_missing"])
        self.assertTrue(os.path.isfile(t.path("notes", "learn-R1.md")))
        self.assertIn("叙述缺失", _read(res["path"]))
        self.assertEqual(L.check_file(t.path("notes", "learn-R1.md")), [])


class TestFinalAndEntry(HomeCase):
    def test_final_brief_and_full(self):
        t = make_task()
        calls = []

        def audit_fn(task):
            calls.append(task.id)
            return False, ["runs/x: 数字与日志不符"]

        res = F.build(t, mode="brief", audit_fn=audit_fn)
        md = _read(res["path"])
        self.assertEqual(calls, ["pilot-a"])
        self.assertFalse(res["audit_ok"])
        self.assertIn("数字与日志不符", md)
        for s in ("## 3. 全部里程碑", "| M1 |", "| M2 |", "external", "FP8 传输", "按默认值代决", "委托至 2026-12-31",
                  "是否推送到上游", "累计收益（直接实测", "+10.4%", "## 6. 学习报告索引"):
            self.assertIn(s, md)
        self.assertNotIn("## 7. 验收明细", md)
        full = F.build(t, mode="full", record=True)
        md = _read(full["path"])
        self.assertTrue(full["audit_ok"])  # fallback: hash chain only
        self.assertIn("仅事件哈希链", md)
        self.assertIn("## 7. 验收明细", md)
        self.assertIn("baseline_nondeterministic", md)
        self.assertTrue(os.path.isfile(full["html"]))
        self.assertEqual(t.events.last("report")["data"]["mode"], "full")

    def test_entry_generate_and_refresh(self):
        t = make_task()
        res = E.generate(t)
        self.assertTrue(res["created"])
        self.assertEqual(res["violations"], [])
        text = res["text"]
        for s in E.SECTIONS:
            self.assertIn("## " + s, text)
        self.assertIn("M1 SDMA AR overlap", text)
        with open(res["path"], "a", encoding="utf-8") as f:
            f.write("\n手写的风险说明\n")
        t.events.append("ms.close", {"n": 2, "measured_inc": 1.05, "verdict": "accepted", "anchor": "local"})
        res2 = E.generate(t)
        self.assertFalse(res2["created"])
        self.assertIn("手写的风险说明", res2["text"])
        self.assertIn("M2 chunk 数调优", res2["text"])
        self.assertIn("超过上限", E.check_text("## 是什么\n" + "x\n" * 151)[0])


class TestHtml(unittest.TestCase):
    def test_md_to_html(self):
        md = ("# 标题 <x>\n\n段落 **粗** 和 `a<b`，[链接](http://e.com) ![图](c.svg)\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"
              "- 一\n  - 二\n- 三\n\n1. x\n2. y\n\n```py\nif a < b:\n```\n\n> 引用\n\n<script>alert(1)</script>\n")
        out = H.md_to_html(md)
        for s in ("<h1", "&lt;x&gt;", "<strong>粗</strong>", "<code>a&lt;b</code>", '<a href="http://e.com">', '<img src="c.svg"',
                  "<table>", "<td>1</td>", "<ul><li>一<ul><li>二", "<ol>", "if a &lt; b:", "<blockquote>", "&lt;script&gt;"):
            self.assertIn(s, out)
        self.assertNotIn("<script>", out)
        self.assertNotIn("javascript", H.md_to_html("[x](javascript:alert(1))"))
        self.assertIn("<!DOCTYPE html>", H.page("t", out))


if __name__ == "__main__":
    unittest.main()


class TestDroppedPlanCum(HomeCase):
    def test_cum_of_a_dropped_plan_is_not_the_task_cumulative(self):
        t = make_task("dp")
        t.events.append("ms.plan", {"n": 3, "title": "tiny", "expect": 1.02})
        t.events.append("verify", {"verify_id": "V9", "kind": "cum", "verdict": "accepted", "r": 1.5, "n": 3,
                                   "noise": 0.001, "arms": ["F", "C"], "per_case": {}, "regress_cases": []})
        t.events.append("ms.drop", {"n": 3, "title": "tiny", "why": "below threshold"})
        v = View(t.events.read(), t.cfg, t.id)
        self.assertEqual(v.latest_cum()["verify_id"], "V2")
