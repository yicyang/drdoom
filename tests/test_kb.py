"""Tests for drdoom/recon/kb.py: frontmatter, check rules, INDEX regeneration, search, new."""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_report import drop_scratch, scratch_dir  # noqa: E402

from drdoom.recon import kb  # noqa: E402

GOOD = """---
name: {name}
kind: {kind}
summary: {summary}
applies:
  gfx: [gfx942, gfx950]
  framework: sglang
  category: comm-overlap
  regime: TP2 prefill
confidence: medium
confirms: 2
last_seen: 2026-11-27
evidence:
  - task: pilot-a
    ref: M1
  - qwen35/summary.md
source: 试点 A，2026-11-27
---
**场景**：通信在关键路径上。

**效果**：QPS +11~15%，TPOT 约 1.1×。
{extra}
"""


DEAD_END_FIELDS = "failure: falsified\nretest_when:\n  - ROCm 或 aiter 版本变化\n"


def card(name, summary="分块 SDMA 推送把 all-reduce 藏到计算后面", kind="technique", extra=""):
    text = GOOD.format(name=name, summary=summary, kind=kind, extra=extra)
    if kind == "dead-end":
        text = text.replace("source: ", DEAD_END_FIELDS + "source: ", 1)
    return text


class TestKb(unittest.TestCase):
    def setUp(self):
        self.root = scratch_dir()
        os.makedirs(os.path.join(self.root, "cards"))

    def tearDown(self):
        drop_scratch(self.root)

    def put(self, fname, text):
        with open(os.path.join(self.root, "cards", fname + ".md"), "w", encoding="utf-8") as f:
            f.write(text)

    def rules(self, card_name=None):
        return sorted(v["rule"] for v in kb.check(self.root) if card_name is None or v["card"] == card_name)

    def test_frontmatter_parse(self):
        meta, body, first = kb.parse_frontmatter(card("a"))
        self.assertEqual(meta["applies"]["gfx"], ["gfx942", "gfx950"])
        self.assertEqual(meta["confirms"], 2)
        self.assertEqual(meta["evidence"][0], {"task": "pilot-a", "ref": "M1"})
        self.assertEqual(meta["evidence"][1], "qwen35/summary.md")
        self.assertTrue(body.lstrip().startswith("**场景**"))
        self.assertEqual(first, 19)
        again, _, _ = kb.parse_frontmatter(kb.dump_frontmatter(meta) + "\nbody")
        self.assertEqual(again, meta)

    def test_dead_end_needs_failure_kind_and_retest_triggers(self):
        bare = GOOD.format(name="d1", summary="x 没有收益", kind="dead-end", extra="")
        self.put("d1", bare)
        self.assertEqual({p["rule"] for p in kb.check(self.root)}, {"failure", "retest_when"})
        self.put("d1", card("d1", "x 没有收益", kind="dead-end"))
        self.assertEqual(kb.check(self.root), [])
        hit = kb.search("x 没有收益", self.root)[0]
        self.assertEqual((hit["failure"], hit["retest_when"]), ("falsified", ["ROCm 或 aiter 版本变化"]))

    def test_good_card_passes_and_index(self):
        self.put("sdma-overlap", card("sdma-overlap"))
        self.put("fp8-transport", card("fp8-transport", "fp8 传输让量化 kernel 占 CU，收益反而更低", kind="dead-end"))
        self.assertEqual(kb.check(self.root), [])
        with open(os.path.join(self.root, "INDEX.md"), encoding="utf-8") as f:
            idx = f.read()
        self.assertIn("共 2 张", idx)
        self.assertLess(idx.index("## technique"), idx.index("## dead-end"))
        self.assertIn("[sdma-overlap](cards/sdma-overlap.md)", idx)
        self.assertIn("gfx942/gfx950 · sglang", idx)

    def test_long_card_and_long_summary(self):
        self.put("long", card("long", extra="\n".join("- 第 %d 行" % i for i in range(45))))
        self.assertEqual(self.rules("long"), ["body_long"])
        self.put("long", card("long", summary="长" * 141))
        self.assertEqual(self.rules("long"), ["summary_long"])

    def test_duplicates(self):
        self.put("a", card("a"))
        self.put("b", card("b"))  # same summary
        self.assertEqual(self.rules(), ["duplicate"])
        self.put("b", card("a"))  # same name (also != filename)
        self.assertIn("duplicate", self.rules("b"))
        self.assertIn("name_mismatch", self.rules("b"))

    def test_absolute_numbers(self):
        self.put("abs", card("abs", extra="RCCL 每次 2.45 ms，带宽约 52 GB/s，算力 300 TFLOPS，主频 2100 MHz"))
        hits = [v for v in kb.check(self.root) if v["rule"] == "absolute_number"]
        self.assertEqual(len(hits), 4)
        self.put("abs", card("abs", summary="每次省 300 µs"))
        self.assertEqual(self.rules("abs"), ["absolute_number"])

    def test_missing_fields(self):
        self.put("bad", "---\nname: bad\nkind: magic\nsummary: x\napplies: gfx942\n---\nbody\n")
        r = self.rules("bad")
        for rule in ("missing_field", "kind", "applies"):
            self.assertIn(rule, r)
        self.put("nofm", "just text\n")
        self.assertEqual(self.rules("nofm"), ["frontmatter"])

    def test_search_and_new(self):
        self.put("sdma-overlap", card("sdma-overlap"))
        self.put("fp8-transport", card("fp8-transport", "fp8 传输让量化 kernel 占 CU", kind="dead-end"))
        res = kb.search("sdma all-reduce", self.root)
        self.assertEqual(res[0]["name"], "sdma-overlap")
        self.assertEqual(kb.search("完全无关的词 zzz", self.root), [])
        p = kb.new("new-card", "pitfall", summary="graph 捕获后 workspace 重分配会让指针表失效",
                   applies={"gfx": ["gfx942"], "framework": "sglang", "category": "launch", "regime": "decode"},
                   source="test", evidence=["t1:M2"], root=self.root)
        c = kb.load_card(p)
        self.assertEqual(c["meta"]["kind"], "pitfall")
        self.assertEqual(c["meta"]["applies"]["gfx"], ["gfx942"])
        self.assertEqual([v for v in kb.check_card(c)], [])
        self.assertEqual(kb.search(self.root, "sdma")[0]["name"], "sdma-overlap")  # directory-first order
        self.assertTrue(kb.new(self.root, "legacy-order", kind="measurement").endswith("legacy-order.md"))
        with self.assertRaises(FileExistsError):
            kb.new("new-card", "pitfall", root=self.root)
        with self.assertRaises(ValueError):
            kb.new("Bad Name", "pitfall", root=self.root)

    def test_attest_retract_and_stars(self):
        self.put("sdma", card("sdma"))
        self.assertEqual(kb.stars(kb.load_card(os.path.join(self.root, "cards", "sdma.md"))["meta"]), 3)
        r = kb.attest(self.root, "sdma", "confirm", "TP4 prefill, +9%", task="t9")
        self.assertEqual((r["confirms"], r["stars"]), (3, 3))
        r = kb.attest(self.root, "sdma", "refute", "decode-heavy mix: flat", task="t10")
        self.assertEqual((r["contradicts"], r["stars"]), (1, 1))
        meta = kb.load_card(os.path.join(self.root, "cards", "sdma.md"))["meta"]
        self.assertEqual(len(meta["contradicts"]), 1)
        self.assertEqual(self.rules("sdma"), [])               # rewritten card still passes the rules
        self.assertTrue(kb.search(self.root, "SDMA all-reduce")[0]["contradicted"])
        with self.assertRaises(ValueError):
            kb.attest(self.root, "sdma", "confirm", "")         # an attestation needs a note
        kb.retract(self.root, "sdma", "superseded by the fused path")
        self.assertEqual(kb.search(self.root, "SDMA all-reduce"), [])
        with self.assertRaises(ValueError):
            kb.attest(self.root, "sdma", "confirm", "late")
        kb.check(self.root)
        idx = open(os.path.join(self.root, "INDEX.md"), encoding="utf-8").read()
        self.assertIn("已作废", idx)

    def test_high_confidence_needs_two_confirmations(self):
        self.put("one", card("one").replace("confidence: medium", "confidence: high").replace("confirms: 2", "confirms: 1"))
        self.assertIn("confidence", self.rules("one"))

    def test_repo_knowledge_is_clean(self):
        repo_kb = os.path.join(ROOT, "knowledge")
        self.assertEqual(kb.check(repo_kb, write_index=False), [])
        cards = kb.load_cards(repo_kb)
        self.assertIn("sdma-ar-overlap-chunked-prefill", [c["file"] for c in cards])


if __name__ == "__main__":
    unittest.main()
