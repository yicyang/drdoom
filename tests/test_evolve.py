"""Learning across tasks, and the gate a change to DrDoom itself has to pass."""
import json
import os
import shutil
import subprocess

from drdoom.evolve import admit, calibrate, distill, friction, history, replay
from drdoom.ledger.core import DrDoomError, Task
from drdoom.recon import kb
from tests.helpers import ROOT, DrDoomTestCase


def ev(seq, kind, data, lane=None):
    return {"seq": seq, "ts": 1000.0 + seq, "t": "", "kind": kind, "lane": lane, "data": data}


def task(tid, plans, level="serving", notes=()):
    """plans: [(lane, expect, r, verdict, closed, self_r)]"""
    evs, seq = [], 0

    def add(kind, data):
        nonlocal seq
        seq += 1
        evs.append(ev(seq, kind, data))

    add("task.new", {})
    for n, (lane, expect, r, verdict, closed, self_r) in enumerate(plans, 1):
        if self_r:
            add("try", {"lane": lane, "status": "ok", "self_r": self_r, "bench": "bench"})
        add("ms.plan", {"n": n, "title": "try %s" % lane, "expect": expect, "lanes": [lane], "category": None})
        add("ms.prep", {"n": n, "lane": lane, "verify_id": "v%d" % n, "verify_ids": ["v%d" % n]})
        add("verify", {"n": n, "verify_id": "v%d" % n, "kind": "inc", "verdict": verdict, "r": r, "noise": 0.002, "thr": 0.02})
        add("ms.close" if closed else "ms.drop", {"n": n})
    for kind, text in notes:
        add("note", {"kind": kind, "text": text})
    return {"id": tid, "cfg": {"metric": {"level": level}, "category": None}, "events": evs}


class CalibrationTest(DrDoomTestCase):
    def test_overprediction_is_corrected_only_after_it_proves_itself(self):
        hist = [task("t%d" % i, [("a", 0.10, 1.04, "accepted", True, None), ("b", 0.10, 1.03, "accepted", True, None)])
                for i in range(4)]
        p = calibrate.prior(hist, 0.03, "serving", None, informed=False, threshold=0.02)
        self.assertEqual(p["n"], 8)
        self.assertTrue(0.35 < p["ratio"] < 0.75)           # median 0.35, pulled toward 1 by the prior
        self.assertTrue(p["trusted"] and p["below_threshold"])
        # accurate history: nothing to correct, so the correction must not claim to help
        good = [task("g%d" % i, [("a", 0.10, 1.10, "accepted", True, None), ("b", 0.10, 1.10, "accepted", True, None)])
                for i in range(4)]
        self.assertFalse(calibrate.prior(good, 0.03, "serving", None, False, 0.02)["trusted"])

    def test_self_tested_expectations_and_single_task_groups_do_not_count_as_predictions(self):
        informed = [task("i%d" % i, [("a", 0.10, 1.10, "accepted", True, 1.10)]) for i in range(4)]
        self.assertEqual(calibrate.prior(informed, 0.1, "serving", None, informed=False)["n"], 0)
        one = [task("only", [("a", 0.1, 0.9, "regressed", False, None), ("b", 0.1, 0.9, "regressed", False, None),
                             ("c", 0.1, 0.9, "regressed", False, None)])]
        self.assertEqual(calibrate.prior(one, 0.1, "serving", None, informed=False)["n"], 0)

    def test_reverified_plan_is_one_observation_and_unclosed_wins_are_ignored(self):
        h = task("r", [("m2", 0.02, 1.024, "stack", False, None), ("m2", 0.024, 1.001, "flat", False, None),
                       ("x", 0.5, 6.0, "accepted", False, None)])
        outs = history.outcomes(h)
        self.assertEqual([(o["lanes"], o["repeats"]) for o in outs], [(["m2"], 1), (["x"], 0)])
        self.assertEqual((outs[0]["expect"], outs[0]["verdict"]), (0.02, "flat"))  # first prediction, last verdict
        self.assertEqual([history.usable(o) for o in outs], [True, False])


class DistillTest(DrDoomTestCase):
    def test_candidates_merge_repeats_and_respect_cards_and_settlement(self):
        h = task("pb", [("sdma", 0.05, 1.004, "flat", False, None)],
                 notes=[("deadend", "waves_per_eu=4 溢出，慢 20%"), ("deadend", "（重跑后）waves_per_eu=4 溢出，慢 20%"),
                        ("summary", "not a lesson")])
        cs = distill.candidates(h, [])
        self.assertEqual([(c["grade"], c["status"]) for c in cs], [("paired", "open"), ("self-reported", "open")])
        self.assertEqual(cs[0]["failure"], "falsified")
        card = {"file": "waves", "meta": {"name": "waves", "summary": "x", "evidence": ["pb%s" % cs[1]["refs"][1]]}}
        self.assertEqual(distill.candidates(h, [card])[1]["status"], "card:waves")
        h["events"].append(ev(99, "evolve.resolve", {"id": cs[0]["id"], "as": "rejected"}))
        self.assertEqual(distill.pending(h, [card]), [])

    def test_card_grades(self):
        root = os.path.join(self.tmp, "kb")
        os.makedirs(os.path.join(root, "cards"))
        name = "isa-fingerprint-engagement"
        shutil.copy(os.path.join(ROOT, "knowledge", "cards", name + ".md"), os.path.join(root, "cards"))
        before = kb.search("isa fingerprint", root)[0]["score"]
        n = kb.attest(root, name, "confirm", "held on another kernel", task="other")["confirms"]
        with self.assertRaises(ValueError):
            kb.attest(root, name, "confirm", "again", task="other")        # not independent evidence
        self.assertEqual(kb.attest(root, name, "not-applicable", "serving task", task="t2")["confirms"], n)
        kb.attest(root, name, "misleading", "sent us to the wrong kernel", task="t3")
        self.assertLess(kb.search("isa fingerprint", root)[0]["score"], before)
        self.assertEqual(kb.check(root), [])
        kb.attest(root, name, "misleading", "same again", task="t4")
        self.assertEqual({v["rule"] for v in kb.check(root)}, {"misleading"})  # now its scope must be narrowed


class EvolveFlowTest(DrDoomTestCase):
    def test_failure_in_one_task_reaches_the_next_plan(self):
        self.toy_task("a1")
        self.doom("freeze", "-t", "a1")
        self.doom("note", "--kind", "deadend", "waves_per_eu=4 压低 VGPR，但溢出，慢 20%", "-t", "a1")
        self.toy_task("a2", repo=self.toy_repo("r2"))
        self.doom("freeze", "-t", "a2")
        self.doom("lane", "new", "w", "-t", "a2")
        d = self.doom("ms", "plan", "waves_per_eu=4 降低 VGPR", "--expect", "0.1", "--lanes", "w", "-t", "a2")
        self.assertEqual(d["recall"][0]["task"], "a1")
        self.assertEqual(Task("a2").events.last("ms.plan")["data"]["recall"][0]["task"], "a1")  # kept for scoring

    def test_friction_is_recorded_without_arguments_and_clustered(self):
        for t in ("f1", "f2"):
            self.toy_task(t, repo=self.toy_repo("r" + t))
            self.doom("ms", "plan", "token=SECRET", "--expect", "0.1", "-t", t, expect=3)  # not frozen yet
            self.assertNotIn("SECRET", open(os.path.join(Task(t).dir, friction.FILE)).read())
        c = self.doom("evolve", "friction")["clusters"][0]
        self.assertEqual((sorted(c["tasks"]), c["recurring"]), (["f1", "f2"], True))

    def test_resolve_needs_a_reason_or_a_card_that_cites_the_task(self):
        self.toy_task("d1")
        self.doom("note", "--kind", "deadend", "某个方向没有收益", "-t", "d1")
        cid = self.doom("evolve", "distill", "-t", "d1")["tasks"]["d1"]["candidates"][0]["id"]
        self.doom("evolve", "resolve", cid, "--reject", expect=3)
        self.doom("evolve", "resolve", cid, "--card", "isa-fingerprint-engagement", expect=3)
        self.doom("evolve", "resolve", cid, "--reject", "--why", "一次性的环境问题")
        self.assertEqual(self.doom("evolve", "distill", "-t", "d1")["tasks"]["d1"]["candidates"], [])


class LearningLoopTest(DrDoomTestCase):
    """One task learns, the next one works by it. Uses a private knowledge base."""

    def setUp(self):
        super().setUp()
        self.kb = os.path.join(self.tmp, "kb")
        os.makedirs(os.path.join(self.kb, "cards"))
        os.makedirs(os.path.join(self.kb, "skills", "playbook-kernel"))
        self.skill = os.path.join(self.kb, "skills", "playbook-kernel", "SKILL.md")
        with open(self.skill, "w") as f:
            f.write("---\nname: playbook-kernel\n---\n# body\n")
        os.environ["DRDOOM_KB_DIR"] = self.kb

    def won(self, tid):
        """A task that closes one real milestone."""
        self.toy_task(tid, repo=self.toy_repo("r" + tid), extra={"evolve": {"settle_lessons": True}})
        self.doom("freeze", "-t", tid)
        self.doom("lane", "new", "fast", "-t", tid)
        w = self.wt(tid, "fast", "r" + tid)
        subprocess.run(["sed", "-i", 's/DEFAULT_IMPL = "naive"/DEFAULT_IMPL = "fast"/', "kernel.py"], cwd=w, check=True)
        self.doom("try", "-t", tid, "--lane", "fast", "--idea", "fast", "--expect", "1.2")
        self.doom("ms", "plan", "rmsnorm single pass", "--expect", "1.2", "--lanes", "fast", "-t", tid)
        self.doom("ms", "prep", "--lane", "fast", "-t", tid)
        self.doom("ms", "close", "-t", tid, "--what", "rmsnorm 单遍平方和，乘倒数代替除法", "--why", "每元素少三次运算",
                  "--terminal")

    def fill(self, name):
        p = os.path.join(self.kb, "cards", name + ".md")
        s = open(p).read().replace("TODO：一句话结论（≤140 字符，只用相对数字）", "rmsnorm 用单遍平方和并乘倒数，少做除法")
        with open(p, "w") as f:
            f.write(s.replace("TODO", "gfx942"))

    def test_success_becomes_a_card_a_suggestion_and_finally_a_skill(self):
        self.won("k1")
        self.assertEqual(self.doom("next", "-t", "k1")["action"], "settle_lessons")
        self.doom("report", "--done", "-t", "k1", expect=3)                  # cannot finish without learning
        self.assertNotEqual(Task("k1").state(), "done")
        c = self.doom("evolve", "distill", "-t", "k1")["tasks"]["k1"]["candidates"]
        self.assertEqual([(x["kind"], x["grade"]) for x in c], [("technique", "paired")])
        self.doom("evolve", "resolve", c[0]["id"], "--draft", "single-pass-rmsnorm")
        self.doom("evolve", "resolve", c[0]["id"], "--card", "single-pass-rmsnorm", expect=3)  # still has TODOs
        self.fill("single-pass-rmsnorm")
        self.doom("kb", "check")
        self.assertEqual(self.doom("next", "-t", "k1")["action"], "wrap_up")   # the card cites the evidence
        self.doom("report", "--done", "-t", "k1")
        self.assertEqual(self.doom("next", "-t", "k1")["action"], "done")

        # a task created without `doom prompt` still starts with the experience
        r = self.doom("new", "k2", "--repo", self.toy_repo("rk2"), "--kind", "kernel", "--goal", "优化 rmsnorm kernel 的单遍实现")
        self.assertEqual([x["name"] for x in r["learned"]["cards"]], ["single-pass-rmsnorm"])
        self.assertEqual(Task("k2").events.last("kb.suggested")["data"]["cards"], ["single-pass-rmsnorm"])
        self.doom("kb", "promote", "single-pass-rmsnorm", expect=3)            # one task is not enough
        self.doom("kb", "attest", "single-pass-rmsnorm", "--outcome", "confirm", "--note", "+8% on k2", "-t", "k2")
        self.doom("kb", "promote", "single-pass-rmsnorm")
        self.assertIn("single-pass-rmsnorm", open(self.skill).read())
        self.doom("kb", "attest", "single-pass-rmsnorm", "--outcome", "refute", "--note", "flat on k3", "-t", "k3x", expect=None)
        kb.attest(self.kb, "single-pass-rmsnorm", "refute", "flat on k4", task="k4")
        kb.sync_skills(self.kb)
        self.assertNotIn("single-pass-rmsnorm", open(self.skill).read())       # a counterexample takes it back

    def test_mistaken_lesson_is_no_longer_recalled(self):
        self.toy_task("m1")
        self.doom("note", "--kind", "deadend", "SDMA overlap 在 decode 上不触发", "-t", "m1")
        self.assertTrue(self.doom("evolve", "recall", "decode 上用 SDMA overlap")["hits"])
        cid = self.doom("evolve", "distill", "-t", "m1")["tasks"]["m1"]["candidates"][0]["id"]
        self.doom("evolve", "resolve", cid, "--wrong", "--why", "日志显示已触发")
        self.assertEqual(self.doom("evolve", "recall", "decode 上用 SDMA overlap")["hits"], [])

    def test_deferring_is_possible_but_recorded(self):
        self.won("p1")
        self.doom("report", "--done", "--defer-lessons", "机器要释放", "-t", "p1")
        self.assertEqual(Task("p1").events.last("evolve.defer")["data"], {"open": 1, "why": "机器要释放"})
        self.assertEqual(self.doom("next", "-t", "p1")["action"], "settle_lessons")  # not forgotten


class ReplayTest(DrDoomTestCase):
    def test_repo_samples_replay_exactly_and_hold_some_out(self):
        corpus = replay.load()
        self.assertTrue({"dev", "heldout"} <= {s["split"] for s in corpus})
        self.assertEqual(replay.compare(corpus, replay.run_judge(ROOT, corpus)), [])

    def test_samples_carry_no_paths_or_commands(self):
        for s in replay.load():
            text = json.dumps(s)
            for word in ("/root/", "stdout.log", "commands", "http"):
                self.assertNotIn(word, text)


class AdmitTest(DrDoomTestCase):
    """A small repository with the real judge and replay set, and a two-test suite."""

    def setUp(self):
        super().setUp()
        self.repo = os.path.join(self.tmp, "self")
        ign = shutil.ignore_patterns("__pycache__")
        shutil.copytree(os.path.join(ROOT, "drdoom"), os.path.join(self.repo, "drdoom"), ignore=ign)
        shutil.copytree(os.path.join(ROOT, "replay"), os.path.join(self.repo, "replay"))
        os.makedirs(os.path.join(self.repo, "tests"))
        self.write("tests/__init__.py", "")
        self.write("tests/helpers.py", "")
        self.write("tests/test_small.py", "import unittest\nclass T(unittest.TestCase):\n"
                                          "    def test_a(self):\n        pass\n    def test_b(self):\n        pass\n")
        for g in admit.GUARD_TESTS:
            self.write(g, "import unittest\nfrom drdoom.judge import verify\nclass G(unittest.TestCase):\n"
                          "    def test_k(self):\n        self.assertEqual(verify.k_min(4), 4)\n")
        self.git("init", "-q", "-b", "main")
        self.commit("base")

    def git(self, *args):
        return subprocess.run(["git", "-C", self.repo, "-c", "user.name=t", "-c", "user.email=t@t"] + list(args),
                              check=True, capture_output=True, text=True).stdout.strip()

    def write(self, rel, text):
        with open(os.path.join(self.repo, rel), "w") as f:
            f.write(text)

    def edit(self, rel, old, new):
        s = open(os.path.join(self.repo, rel)).read()
        self.assertIn(old, s)
        self.write(rel, s.replace(old, new))

    def commit(self, msg):
        self.git("add", "-A")
        self.git("commit", "-qm", msg)

    def candidate(self, change):
        self.git("checkout", "-q", "-b", "cand")
        change()
        self.commit("change")
        sha = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "main")
        return sha

    def ask(self, sha, **kw):
        return admit.admit(sha, why="friction abc", repo=self.repo, **kw)

    def test_harmless_change_is_admitted(self):
        r = self.ask(self.candidate(lambda: self.edit("drdoom/recon/survey.py", '"""', '"""Prior art. ')))
        self.assertEqual((r["verdict"], r["reasons"], r["protected"]), ("admitted", [], []))
        self.assertEqual(self.git("worktree", "list").count("\n"), 0)  # nothing left behind

    def test_one_off_test_failure_is_reported_not_fatal(self):
        r = self.ask(self.candidate(lambda: self.write(
            "tests/test_small.py",
            "import os, unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n"
            "        p = os.path.join(os.environ['DRDOOM_HOME'], 'seen')\n        first = not os.path.exists(p)\n"
            "        os.makedirs(p, exist_ok=True)\n        self.assertFalse(first)\n    def test_b(self):\n        pass\n")))
        self.assertEqual(r["verdict"], "admitted")
        self.assertEqual(len(r["tests"]["flaky"]), 1)

    def test_looser_judge_is_rejected_by_replay_even_with_approval(self):
        sha = self.candidate(lambda: self.edit("drdoom/judge/verify.py", 'thr = max(metric["min_improve"], 2 * noise)',
                                               "thr = 0.0"))
        r = self.ask(sha, approve="改吧")          # approval before anyone saw the consequences does not count
        self.assertEqual(r["verdict"], "rejected")
        self.assertTrue(any("flat 变成 accepted" in x for x in r["reasons"]))
        self.assertNotIn("q38：", "".join(r["reasons"]))    # a held-out task never shows details
        with self.assertRaises(DrDoomError):
            self.ask(sha)                             # same commit, same answer: change it first
        r = self.ask(sha, approve="看过差异，同意放宽")
        self.assertEqual(r["verdict"], "admitted")
        self.assertTrue(r["accepted_differences"])

    def test_protected_change_with_equal_behaviour_needs_a_human(self):
        sha = self.candidate(lambda: self.edit("drdoom/judge/verify.py", '"""Unified', '"""The unified'))
        self.assertEqual(self.ask(sha)["verdict"], "needs_human")
        self.assertEqual(self.ask(sha, approve="同意")["verdict"], "admitted")

    def test_weakening_or_deleting_tests_does_not_help(self):
        def weaken():
            self.edit("drdoom/recon/survey.py", '"""', '"""x ')
            self.edit("tests/test_small.py", "    def test_b(self):\n        pass\n", "")
        self.assertIn("测试从", self.ask(self.candidate(weaken))["reasons"][0])

    def test_behaviour_broken_outside_the_judge_is_caught_by_its_tests(self):
        r = self.ask(self.candidate(lambda: self.write("tests/test_small.py", "import unittest\nclass T(unittest.TestCase):\n"
                                                       "    def test_a(self):\n        self.fail()\n    def test_b(self):\n        pass\n")))
        self.assertEqual(r["verdict"], "rejected")
        self.assertIn("候选自己的测试失败", r["reasons"][0])
