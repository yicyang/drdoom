"""End-to-end CLI flows on the CPU toy repo (P1/P2/P3a/P4a completion criteria)."""
import os
import subprocess

from tests.helpers import DoomTestCase


def sh(cwd, *args):
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout


class FlowTest(DoomTestCase):
    def _m1(self, tid="t1", expect="1.2", prep_code=0):
        repo = self.toy_task(tid)
        self.doom("freeze", "-t", tid)
        self.doom("lane", "new", "fast", "-t", tid)
        w = self.wt(tid, "fast")
        with open(os.path.join(w, "fast_local.py"), "w") as f:
            f.write("X = 1\n")  # git-ignored local file: inflates self-test only
        r = self.doom("try", "-t", tid, "--lane", "fast", "--idea", "local trick", "--expect", "0.1")
        trick_r = r["self_r"]
        sh(w, "sed", "-i", 's/DEFAULT_IMPL = "naive"/DEFAULT_IMPL = "fast"/', "kernel.py")
        r = self.doom("try", "-t", tid, "--lane", "fast", "--idea", "fast impl", "--expect", expect)
        self.assertEqual(r["status"], "ok")
        self.doom("ms", "plan", "fast rmsnorm", "--expect", expect, "--lanes", "fast", "-t", tid)
        p = self.doom("ms", "prep", "--lane", "fast", "-t", tid, expect=prep_code)
        return repo, trick_r, r["self_r"], p

    def test_full_milestone_push_audit(self):
        repo, trick_r, self_r, p = self._m1()
        self.assertGreater(trick_r, 1.9)               # self-test fooled by the ignored local file
        self.assertEqual(p["inc"]["verdict"], "accepted")
        self.assertLess(p["inc"]["r"], self_r)          # clean worktree: the trick is gone
        self.assertAlmostEqual(p["inc"]["r"], 2.5, delta=0.1)
        self.assertEqual(p["blocking"], [])
        c = self.doom("ms", "close", "-t", "t1", "--what", "fast", "--why", "fewer ops", "--next", "M2 fuse")
        self.assertEqual(c["tag"], "t1-M1")
        self.assertIn("Doom-Chain:", sh(repo, "git", "for-each-ref", "refs/tags/t1-M1", "--format=%(contents)"))
        bare = os.path.join(self.tmp, "remote.git")
        sh(self.tmp, "git", "init", "-q", "--bare", bare)
        sh(repo, "git", "remote", "add", "origin", bare)
        r = self.doom("ms", "push", "-t", "t1")
        self.assertEqual(r["repos"]["toyrepo"]["status"], "ok")
        self.assertIn("t1-M1", sh(bare, "git", "tag", "-l"))
        self.doom("audit", "-t", "t1")
        # tamper with a raw run log -> audit fails
        runs = os.path.join(os.environ["DOOM_HOME"], "tasks", "t1", "runs")
        u = sorted(d for d in os.listdir(runs) if d.startswith("u"))[0]
        lp = os.path.join(runs, u, "stdout.log")
        txt = open(lp).read().replace("value=", "value=9", 1)
        open(lp, "w").write(txt)
        self.doom("audit", "-t", "t1", expect=1)

    def test_no_improvement_over_previous_milestone_is_refused(self):
        self._m1()
        self.doom("ms", "close", "-t", "t1", "--what", "fast", "--why", "x", "--next", "M2")
        self.doom("lane", "new", "noop", "-t", "t1")
        w = self.wt("t1", "noop")
        with open(os.path.join(w, "kernel.py"), "a") as f:
            f.write("# harmless comment\n")
        self.doom("try", "-t", "t1", "--lane", "noop", "--idea", "comment", "--expect", "0.05")
        self.doom("ms", "plan", "M2", "--expect", "0.05", "--lanes", "noop", "-t", "t1")
        p = self.doom("ms", "prep", "--lane", "noop", "-t", "t1", expect=1)
        self.assertEqual(p["inc"]["verdict"], "flat")
        self.assertIsNotNone(p["cum"])                   # cheap units: F/P/C three-arm design
        self.assertGreater(p["cum"]["r"], 2.0)          # faster than baseline ...
        self.doom("ms", "close", "-t", "t1", "--what", "x", "--why", "y", "--next", "z", expect=3)  # ... but refused

    def test_review_gate_when_gain_far_exceeds_prediction(self):
        _repo, _a, _b, p = self._m1(expect="0.3", prep_code=1)
        self.assertTrue(any(g["gate"] == "review" for g in p["blocking"]))
        self.doom("ms", "close", "-t", "t1", "--what", "x", "--why", "y", "--next", "z", expect=3)
        self.doom("ms", "review", "-t", "t1", "--n", "1", "--outcome", "confirmed", "--findings", "ops 5n->2n")
        self.doom("ms", "close", "-t", "t1", "--what", "x", "--why", "y", "--next", "z")

    def test_oracle_modification_detected(self):
        self.toy_task("o1", extra={"repos": [{"path": self.toy_repo("r2"), "role": "target",
                                              "scope": {"allow": [], "protect": ["tests/ref.py"]}}]})
        self.doom("freeze", "-t", "o1")
        self.doom("lane", "new", "cheat", "-t", "o1")
        w = self.wt("o1", "cheat", "r2")
        with open(os.path.join(w, "tests", "ref.py"), "a") as f:
            f.write("\n# loosened\n")
        r = self.doom("try", "-t", "o1", "--lane", "cheat", "--idea", "edit oracle", "--expect", "0.1", expect=3)
        self.assertIn("oracle_modified", r.get("error", ""))

    def test_dirty_dep_repo_blocks_freeze(self):
        dep = self.toy_repo("dep")
        self.toy_task("d1", extra={"repos": [{"path": self.toy_repo("main"), "role": "target"},
                                             {"path": dep, "role": "dep"}]})
        with open(os.path.join(dep, "kernel.py"), "a") as f:
            f.write("# local change\n")
        r = self.doom("freeze", "-t", "d1", expect=3)
        self.assertIn("dep repo", r["error"])

    def test_env_lane_engagement_and_identical_legs(self):
        self.toy_task("e1")
        self.doom("freeze", "-t", "e1")
        # identical legs -> refused
        self.doom("lane", "new", "same", "-t", "e1")
        self.doom("ms", "plan", "nothing", "--expect", "0.1", "--lanes", "same", "-t", "e1")
        r = self.doom("ms", "prep", "--lane", "same", "-t", "e1", expect=3)
        self.assertIn("assert_legs_differ", r["error"])
        self.doom("ms", "drop", "-t", "e1")
        # env-only lane: same files, different env -> allowed; faster but not engaged -> blocked
        self.doom("lane", "new", "slowdown", "-t", "e1", "--env", "TOY_SLOWDOWN=0.7")
        self.doom("ms", "plan", "env lever", "--expect", "0.3", "--lanes", "slowdown", "-t", "e1")
        p = self.doom("ms", "prep", "--lane", "slowdown", "-t", "e1", expect=1)
        self.assertEqual(p["inc"]["verdict"], "accepted")
        self.assertTrue(any(g["gate"] == "engage" and g["result"] == "fail" for g in p["blocking"]))
        # env lane that really engages the fast path
        self.doom("ms", "drop", "-t", "e1")
        self.doom("lane", "new", "fastenv", "-t", "e1", "--env", "TOY_IMPL=fast")
        self.doom("ms", "plan", "env fast", "--expect", "1.2", "--lanes", "fastenv", "-t", "e1")
        p = self.doom("ms", "prep", "--lane", "fastenv", "-t", "e1")
        self.assertEqual(p["blocking"], [])
        self.doom("ms", "close", "-t", "e1", "--what", "env", "--why", "env", "--next", "n")
        # the env lever is carried into the next reference arm
        ms = self.doom("status", "-t", "e1")["milestones"]
        self.assertEqual(ms[0]["verdict"], "accepted")

    def test_sampling_cap(self):
        self._m1(tid="s1")
        self.doom("ms", "prep", "--lane", "fast", "-t", "s1")          # second complete verdict (pooled)
        r = self.doom("ms", "prep", "--lane", "fast", "-t", "s1", expect=3)
        self.assertIn("sampling cap", r["error"])

    def test_noisy_baseline(self):
        repo = self.toy_repo("noisy", jitter="0.2")
        self.toy_task("n1", repo=repo)
        f = self.doom("freeze", "-t", "n1")
        self.assertGreater(f["noise_floor"], 0.05)
        self.doom("lane", "new", "x", "-t", "n1")
        sh(self.wt("n1", "x", "noisy"), "sed", "-i", 's/DEFAULT_IMPL = "naive"/DEFAULT_IMPL = "fast"/', "kernel.py")
        self.doom("try", "-t", "n1", "--lane", "x", "--idea", "fast", "--expect", "0.05", expect=None)
        r = self.doom("ms", "plan", "tiny", "--expect", "0.05", "--lanes", "x", "-t", "n1", expect=3)
        self.assertIn("cannot answer", " ".join(r.get("warnings", [])))
        self.doom("ms", "drop", "-t", "n1")
        self.doom("ms", "plan", "big", "--expect", "1.5", "--lanes", "x", "-t", "n1")
        p = self.doom("ms", "prep", "--lane", "x", "-t", "n1", expect=1)
        self.assertEqual(p["inc"]["verdict"], "noisy")

    def test_steer_stop_and_ack(self):
        self.toy_task("g1")
        self.doom("freeze", "-t", "g1")
        self.doom("lane", "new", "a", "-t", "g1")
        s = self.doom("steer", "g1", "please also report memory")
        r = self.doom("try", "-t", "g1", "--lane", "a", "--idea", "x", "--expect", "0.1", "--no-bench", expect=3)
        self.assertIn("unacknowledged", r["error"])
        self.doom("note", "-t", "g1", "ok, will do", "--ack", str(s["seq"]))
        self.doom("try", "-t", "g1", "--lane", "a", "--idea", "x", "--expect", "0.1", "--no-bench")
        st = self.doom("steer", "g1", "stop now", "--stop")
        self.doom("note", "-t", "g1", "stopping", "--ack", str(st["seq"]))
        self.doom("try", "-t", "g1", "--lane", "a", "--idea", "x", "--expect", "0.1", "--no-bench", expect=3)
        nx = self.doom("next", "g1")
        self.assertEqual(nx["action"], "wrap_up")

    def test_plan_gate_and_revoke(self):
        self.toy_task("r1", gates_plan="ask")
        self.doom("freeze", "-t", "r1")
        self.doom("lane", "new", "f", "-t", "r1", "--env", "TOY_IMPL=fast")
        self.doom("ms", "plan", "env fast", "--expect", "1.2", "--lanes", "f", "-t", "r1")
        self.doom("ms", "prep", "--lane", "f", "-t", "r1", expect=3)
        self.assertEqual(self.doom("next", "r1")["action"], "await_user")
        self.doom("decide", "ok", "--gate", "plan", "--quote", "go", "-t", "r1")
        self.doom("ms", "prep", "--lane", "f", "-t", "r1")
        self.doom("ms", "close", "-t", "r1", "--what", "a", "--why", "b", "--next", "c")
        self.doom("ms", "revoke", "-t", "r1")
        self.assertEqual(self.doom("status", "-t", "r1")["milestones"], [])
        self.doom("audit", "-t", "r1")
