"""Who may decide what: acceptance rules, reviews, refusals, stop and revoke cannot be worked around."""
import glob
import json
import os
import subprocess

from drdoom.judge import audit, verify
from drdoom.ledger.core import Refused, Task
from tests.helpers import DrDoomTestCase

CLOSE = ("ms", "close", "--what", "x", "--why", "y", "--next", "z")


def git(cwd, *args):
    return subprocess.run(("git", "-C", cwd) + args, check=True, capture_output=True, text=True).stdout.strip()


class DecisionTest(DrDoomTestCase):
    def _planned(self, tid, expect="1.5", **kw):
        repo = self.toy_task(tid, **kw)
        os.environ["DRDOOM_TASK"] = tid
        self.doom("freeze")
        self.doom("lane", "new", "f", "--env", "TOY_IMPL=fast")
        self.doom("ms", "plan", "fast", "--expect", expect, "--lanes", "f")
        return repo

    def _prep(self, expect=0):
        return self.doom("ms", "prep", "--lane", "f", expect=expect)

    def test_rules_loosened_after_freeze_need_the_users_words(self):
        self._planned("a1")
        self.doom("set", "metric.min_improve=0.001", "--why", "closer")
        self.assertIn("acceptance rules changed", self._prep(expect=3)["error"])
        self.assertEqual(self.doom("next")["action"], "await_user")
        self.doom("freeze", "--refreeze", expect=3)                                     # no way around it
        self.doom("decide", "ok", "--gate", "rules", "--default", expect=2)
        self.doom("decide", "ok", "--gate", "rules", "--quote", "可以降到 0.1%")
        self._prep()
        noise = Task("a1").cfg["verify"]["max_noise"]
        self.doom("set", "verify.max_noise=0.9", "--why", "again")                      # approval covers one change
        self.doom(*CLOSE, expect=3)
        self.doom("set", "verify.max_noise=%s" % noise, "--why", "restore")
        self.doom(*CLOSE)

    def test_an_audit_applies_the_rules_of_that_day(self):
        self._planned("a2")
        self._prep()
        self.doom("set", "metric.min_improve=9", "--why", "later change")
        self.doom("audit")
        t = Task("a2")
        self.assertEqual(audit._config_at(t, t.events.read(), t.events.last("verify")["seq"])["metric"]["min_improve"],
                         t.events.last("freeze")["data"]["rules"]["values"]["metric.min_improve"])

    def test_a_review_covers_one_verification_and_a_negative_one_blocks(self):
        self._planned("a3", expect="0.3")                                               # gain >> prediction
        self._prep(expect=1)
        self.doom("ms", "review", "--n", "1", "--outcome", "confirmed", "--findings", "ok")
        self.assertEqual(self.doom("next")["action"], "close")
        self._prep(expect=1)
        self.assertEqual(self.doom("next")["action"], "review")
        self.doom(*CLOSE, expect=3)
        self.doom("ms", "review", "--n", "1", "--outcome", "measurement", "--findings", "cache effect")
        self.assertIn("rejected", self.doom(*CLOSE, expect=3)["error"])

    def test_a_negative_review_blocks_even_if_none_was_required(self):
        self._planned("a4")
        self.assertNotIn("review", [g["gate"] for g in self._prep()["gates"]])
        self.doom("ms", "review", "--n", "1", "--outcome", "corrupt", "--findings", "wrong output")
        self.doom(*CLOSE, expect=3)

    def test_a_recorded_no_is_not_an_approval(self):
        self._planned("a5", gates_plan="ask")
        self.doom("decide", "用户不同意", "--gate", "plan", "--quote", "不同意，换个方向", expect=2)
        self.doom("decide", "换个方向", "--gate", "plan", "--quote", "不同意，换个方向", "--reject")
        self.assertIn("rejected", self._prep(expect=3)["error"])
        self.assertEqual(self.doom("next")["action"], "replan")
        self.doom("ms", "drop", "--why", "user said no")
        self.doom("ms", "plan", "other", "--expect", "1.5", "--lanes", "f")
        self.doom("decide", "ok", "--gate", "plan", "--quote", "不错，就这样")
        self._prep()

    def test_a_regression_is_accepted_only_after_seeing_it(self):
        self._planned("a6")
        self.doom("decide", "ok", "--gate", "regress-M1", "--quote", "fine")
        self._prep()
        p = glob.glob(Task("a6").path("milestones", "M1", "prep-*.json"))[0]
        with open(p) as f:
            d = json.load(f)
        d["inc"]["regress_cases"] = [{"key": "n256/latency_us", "r": 0.8}]
        with open(p, "w") as f:
            json.dump(d, f)
        self.doom(*CLOSE, expect=3)
        self.doom("decide", "ok", "--gate", "regress-M1", "--quote", "可以接受")
        self.doom(*CLOSE)

    def test_stop_ends_official_measurements_between_units(self):
        self._planned("a7")
        t = Task("a7")
        ran = []

        def unit(arm, block, seed):
            ran.append(arm)
            t.events.append("steer", {"text": "stop", "stop": True}, by="user")
            return {"status": "ok", "values": {}}

        with self.assertRaises(Refused):
            verify.run_design(t, "v1", {"A": "P", "B": "C"}, 2, unit, 0)
        self.assertEqual(ran, ["P"])
        self.assertIn("stopped", self._prep(expect=3)["error"])

    def test_revoking_a_pushed_milestone(self):
        bare = os.path.join(self.tmp, "remote.git")
        subprocess.run(["git", "init", "-q", "--bare", bare], check=True)
        repo = self._planned("a8", extra={"git": {"push": "auto", "url": bare, "branch": "perf"}})
        base = git(repo, "rev-parse", "HEAD")
        with open(os.path.join(self.wt("a8", "f"), "kernel.py"), "a") as f:
            f.write("# change\n")
        self.doom("try", "--lane", "f", "--idea", "x", "--expect", "1.5")
        self._prep()
        self.doom(*CLOSE)
        self.doom("ms", "push")
        pushed = git(bare, "rev-parse", "perf")
        self.assertNotEqual(pushed, base)
        self.doom("ms", "revoke", expect=3)
        self.doom("decide", "ok", "--gate", "revoke-remote", "--quote", "撤掉吧")
        top = git(repo, "commit-tree", pushed + "^{tree}", "-p", pushed, "-m", "someone else")
        git(repo, "push", "-q", bare, top + ":refs/heads/perf")
        self.doom("ms", "revoke", expect=3)                                             # never overwrite others' work
        self.assertEqual(git(bare, "rev-parse", "perf"), top)
        git(repo, "push", "-q", "-f", bare, pushed + ":refs/heads/perf")
        self.doom("ms", "revoke")
        self.assertEqual(git(bare, "rev-parse", "perf"), base)
        self.assertEqual(git(bare, "tag"), "")
        self.assertEqual(self.doom("ms", "plan", "again", "--expect", "1.5", "--lanes", "f")["n"], 2)
