"""End-to-end CLI flows on the CPU toy repo (P1/P2/P3a/P4a completion criteria)."""
import os
import subprocess

from drdoom.ledger.core import Task
from tests.helpers import DrDoomTestCase


def sh(cwd, *args):
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout


class FlowTest(DrDoomTestCase):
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
        self.assertIn("DrDoom-Chain:", sh(repo, "git", "for-each-ref", "refs/tags/t1-M1", "--format=%(contents)"))
        bare = os.path.join(self.tmp, "remote.git")
        sh(self.tmp, "git", "init", "-q", "--bare", bare)
        sh(repo, "git", "remote", "add", "origin", bare)
        r = self.doom("ms", "push", "-t", "t1")
        self.assertEqual(r["repos"]["toyrepo"]["status"], "ok")
        self.assertIn("t1-M1", sh(bare, "git", "tag", "-l"))
        self.doom("audit", "-t", "t1")
        # tamper with the raw log of an official unit (self-test runs from `try` are not audited) -> audit fails
        rid = next(e["data"]["run_id"] for e in Task("t1").events.read()
                   if e["kind"] == "unit" and e["data"].get("run_id"))
        lp = os.path.join(os.environ["DRDOOM_HOME"], "tasks", "t1", "runs", rid, "stdout.log")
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
        self.assertIn("cannot answer", r["error"])
        self.assertEqual(Task("n1").events.filter("ms.plan"), [])          # refused = nothing recorded
        f = self.doom("ms", "plan", "tiny", "--expect", "0.05", "--lanes", "x", "--force", "-t", "n1")
        self.assertIn("cannot answer", " ".join(f["warnings"]))           # the advised rerun works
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


class ExternalBenchFileTest(DrDoomTestCase):
    def test_editing_an_external_bench_script_needs_refreeze(self):
        import shutil

        repo = self.toy_repo()
        ext = os.path.join(self.tmp, "harness")
        os.makedirs(ext)
        bench = os.path.join(ext, "bench_ext.py")
        shutil.copy(os.path.join(repo, "bench.py"), bench)
        self.toy_task("x1", repo=repo, extra={"commands": {"bench": "PYTHONPATH={wt} python3 %s" % bench,
                                                          "correctness": "python3 tests/test_kernel.py"}})
        self.doom("freeze", "-t", "x1")
        self.doom("lane", "new", "a", "-t", "x1")
        self.doom("try", "-t", "x1", "--lane", "a", "--idea", "same", "--expect", "0.1", "--no-bench")
        with open(bench, "a") as f:
            f.write("# measurement method changed\n")
        self.doom("try", "-t", "x1", "--lane", "a", "--idea", "same", "--expect", "0.1", "--no-bench", expect=3)
        self.doom("freeze", "-t", "x1", "--refreeze")
        self.doom("try", "-t", "x1", "--lane", "a", "--idea", "same", "--expect", "0.1", "--no-bench")


class SetupCommandTest(DrDoomTestCase):
    def test_setup_runs_in_every_fresh_worktree(self):
        # commands.setup restores ignored artifacts a clean checkout lacks (e.g. prebuilt JIT .so files)
        marker = "setup_marker.txt"
        repo = self.toy_repo()
        with open(os.path.join(repo, ".gitignore"), "a") as f:
            f.write(marker + "\n")
        sh(repo, "git", "add", ".gitignore")
        sh(repo, "git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "ignore marker")
        bench = ("test -f %s && python3 bench.py" % marker)
        self.toy_task("s1", repo=repo, extra={"commands": {"bench": bench, "setup": "touch {wt}/%s" % marker,
                                                          "correctness": "python3 tests/test_kernel.py"}})
        self.doom("freeze", "-t", "s1")  # the frozen arm's worktree only has the file via setup
        self.doom("lane", "new", "a", "-t", "s1")
        self.assertTrue(os.path.exists(os.path.join(self.wt("s1", "a"), marker)))

    def test_failing_setup_stops_the_freeze(self):
        self.toy_task("s2", extra={"commands": {"bench": "python3 bench.py", "setup": "false"}})
        self.doom("freeze", "-t", "s2", expect=1)


class EngagementEvidenceFlowTest(DrDoomTestCase):
    def test_missing_pattern_refused_early_then_regate_from_logs(self):
        self.toy_task("e1", extra={"gates": {"spec": "notify", "plan": "notify",
                                             "engage": {"level": "observed", "log_patterns": []}}})
        self.doom("freeze", "-t", "e1")
        self.doom("lane", "new", "fast", "-t", "e1")
        sh(self.wt("e1", "fast"), "sed", "-i", 's/DEFAULT_IMPL = "naive"/DEFAULT_IMPL = "fast"/', "kernel.py")
        r = self.doom("try", "-t", "e1", "--lane", "fast", "--idea", "fast", "--expect", "1.2")
        self.assertIn("no engagement evidence pattern", r["engage_warning"])
        self.doom("ms", "plan", "fast", "--expect", "1.2", "--lanes", "fast", "-t", "e1")
        self.doom("ms", "prep", "--lane", "fast", "-t", "e1", expect=3)      # refused before any A/B
        info = self.doom("lane", "set", "fast", "-t", "e1", "--engage", "no such line")
        self.assertEqual(info["engage"], ["no such line"])                   # lane set keeps --engage
        r = self.doom("try", "-t", "e1", "--lane", "fast", "--idea", "fast", "--expect", "1.2")
        self.assertIn("matched", r["engage_warning"])
        p = self.doom("ms", "prep", "--lane", "fast", "-t", "e1", expect=1)
        self.assertEqual(p["inc"]["verdict"], "accepted")
        self.doom("ms", "close", "-t", "e1", "--what", "a", "--why", "b", "--next", "c", expect=3)
        self.doom("lane", "set", "fast", "-t", "e1", "--engage", r"\[toy\] impl=fast")
        runs = os.path.join(os.environ["DRDOOM_HOME"], "tasks", "e1", "runs")
        log = os.path.join(runs, sorted(d for d in os.listdir(runs) if d.startswith("u"))[-1], "stdout.log")
        orig = open(log).read()
        with open(log, "a") as f:
            f.write("[toy] impl=fast\n")
        self.doom("ms", "regate", "--lane", "fast", "-t", "e1", expect=1)   # tampered log: refused
        with open(log, "w") as f:
            f.write(orig)
        g = self.doom("ms", "regate", "--lane", "fast", "-t", "e1")
        self.assertEqual([x["result"] for x in g["gates"] if x["gate"] == "engage"], ["pass"])
        self.assertEqual(g["blocking"], [])
        self.doom("ms", "close", "-t", "e1", "--what", "a", "--why", "b", "--next", "c")

    def test_regate_accuracy_reruns_only_the_accuracy_command(self):
        flag = os.path.join(os.environ["DRDOOM_HOME"], "acc_ok")
        acc = "python3 -c \"import os,sys; sys.exit(0 if os.path.exists('%s') else 1)\"" % flag
        self.toy_task("e2", extra={"gates": {"spec": "notify", "plan": "notify"},
                                   "commands": {"bench": "python3 bench.py", "accuracy": acc,
                                                "correctness": "python3 tests/test_kernel.py"}})
        self.doom("freeze", "-t", "e2")
        self.doom("lane", "new", "fast", "-t", "e2", "--engage", r"\[toy\] impl=fast")
        sh(self.wt("e2", "fast"), "sed", "-i", 's/DEFAULT_IMPL = "naive"/DEFAULT_IMPL = "fast"/', "kernel.py")
        self.doom("try", "-t", "e2", "--lane", "fast", "--idea", "fast", "--expect", "1.2")
        self.doom("ms", "plan", "fast", "--expect", "1.2", "--lanes", "fast", "-t", "e2")
        p = self.doom("ms", "prep", "--lane", "fast", "-t", "e2", expect=1)
        self.assertEqual(p["inc"]["verdict"], "accepted")
        self.assertEqual([g["gate"] for g in p["blocking"]], ["smoke"])
        units_before = len(Task("e2").events.filter("unit"))
        open(flag, "w").close()                                  # the accuracy checker was fixed
        self.doom("ms", "regate", "--lane", "fast", "-t", "e2", "--accuracy", expect=3)   # a changed checker is a rule
        self.doom("decide", "ok", "--gate", "rules", "--quote", "checker 的修复没问题", "-t", "e2")
        g = self.doom("ms", "regate", "--lane", "fast", "-t", "e2", "--accuracy")
        self.assertEqual([x["result"] for x in g["gates"] if x["gate"] == "smoke"], ["pass"])
        self.assertEqual(g["blocking"], [])
        self.assertEqual(len(Task("e2").events.filter("unit")), units_before)   # no new A/B samples
        vdir = os.path.join(os.environ["DRDOOM_HOME"], "tasks", "e2", "wt", "_v")
        self.assertEqual([d for d in os.listdir(vdir) if d.startswith("r")] if os.path.isdir(vdir) else [], [])
        self.doom("ms", "close", "-t", "e2", "--what", "a", "--why", "b", "--next", "c")

    def test_reworded_promise_is_not_a_deviation(self):
        from drdoom.campaign import _same_step

        self.assertTrue(_same_step("conv 和平方和改用 FMA（v_pk_fma_f32），rsqrt 直接用 v_rsq_f32",
                                   "conv 与平方和用 FMA（v_pk_fma_f32），rsqrt 用 v_rsq_f32"))
        self.assertFalse(_same_step("把多个短序列打包进一个 WG", "L2 norm 用 rsqrt"))


class AAControlFlowTest(DrDoomTestCase):
    def test_prep_runs_a_duplicate_reference_unit_per_block(self):
        import json

        self.toy_task("aa1", extra={"verify": {"aa_control": True}})
        self.doom("freeze", "-t", "aa1")
        self.doom("lane", "new", "fast", "-t", "aa1")
        sh(self.wt("aa1", "fast"), "sed", "-i", 's/DEFAULT_IMPL = "naive"/DEFAULT_IMPL = "fast"/', "kernel.py")
        self.doom("try", "-t", "aa1", "--lane", "fast", "--idea", "fast", "--expect", "1.2")
        self.doom("ms", "plan", "fast", "--expect", "1.2", "--lanes", "fast", "-t", "aa1")
        p = self.doom("ms", "prep", "--lane", "fast", "-t", "aa1")
        self.assertEqual(p["inc"]["verdict"], "accepted")
        self.assertEqual(p["inc"]["aa"]["n"], 4)
        ev = os.path.join(os.environ["DRDOOM_HOME"], "tasks", "aa1", "events.jsonl")
        arms = [json.loads(l)["data"]["arm"] for l in open(ev) if '"kind": "unit"' in l or '"kind":"unit"' in l]
        arms = [a for a in arms if a]
        self.assertEqual(arms[-12:], ["P", "C", "P~", "P~", "C", "P", "P", "C", "P~", "P~", "C", "P"])


class SurveyTest(DrDoomTestCase):
    def _community_repo(self):
        repo = os.path.join(self.tmp, "community")
        os.makedirs(os.path.join(repo, "ops", "norm"))
        with open(os.path.join(repo, "ops", "norm", "rmsnorm_fused.py"), "w") as f:
            f.write("def rmsnorm_quant(x):\n    # fused rmsnorm + fp8 quant\n    return x\n")
        with open(os.path.join(repo, "ops", "unrelated.py"), "w") as f:
            f.write("def gemm():\n    pass\n")
        for args in (("init", "-q"), ("add", "-A"), ("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x")):
            sh(repo, "git", *args)
        return repo

    def test_plan_requires_a_survey_conclusion(self):
        self.toy_task("s1", extra={"survey": {"required": True, "sources": [
            {"name": "community", "url": self._community_repo(), "subdir": "ops"}]}})
        self.doom("freeze", "-t", "s1")
        self.doom("lane", "new", "fast", "-t", "s1")
        self.assertEqual(self.doom("next", "-t", "s1")["action"], "survey")
        self.doom("ms", "plan", "fast", "--expect", "1.2", "--lanes", "fast", "-t", "s1", expect=3)
        r = self.doom("survey", "--query", "rmsnorm", "quant", "-t", "s1")
        self.assertEqual(r["hits"][0]["file"], "ops/norm/rmsnorm_fused.py")
        self.assertTrue(os.path.exists(r["report"]))
        self.doom("ms", "plan", "fast", "--expect", "1.2", "--lanes", "fast", "-t", "s1", expect=3)  # no conclusion
        self.doom("note", "--kind", "survey", "参考 ops/norm/rmsnorm_fused.py 的融合方式，改写到本任务", "-t", "s1")
        self.doom("ms", "plan", "fast", "--expect", "1.2", "--lanes", "fast", "-t", "s1")

    def test_skip_needs_a_reason(self):
        self.toy_task("s2", extra={"survey": {"required": True}})
        self.doom("freeze", "-t", "s2")
        self.doom("survey", "--skip", "-t", "s2", expect=3)
        self.doom("survey", "--skip", "--why", "new op, no counterpart", "-t", "s2")
        self.doom("lane", "new", "fast", "-t", "s2")
        self.doom("ms", "plan", "fast", "--expect", "1.2", "--lanes", "fast", "-t", "s2")


class WorktreeHygieneTest(DrDoomTestCase):
    def _repo_with_submodule(self):
        sub = os.path.join(self.tmp, "subsrc")
        os.makedirs(sub)
        sh(sub, "git", "init", "-q")
        with open(os.path.join(sub, "f.txt"), "w") as f:
            f.write("x\n")
        sh(sub, "git", "add", "f.txt")
        sh(sub, "git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "s")
        repo = self.toy_repo()
        sh(repo, "git", "-c", "protocol.file.allow=always", "submodule", "add", "-q", sub, "third/sub")
        sh(repo, "git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "add sub")
        # the submodule's recorded URL now points nowhere: only the local checkout can serve it
        sh(repo, "git", "config", "-f", ".gitmodules", "submodule.third/sub.url", "https://invalid.example/sub.git")
        sh(repo, "git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "unreachable url")
        return repo

    def test_submodules_reuse_the_local_checkout_or_are_skipped(self):
        from drdoom.lab import gitops

        repo = self._repo_with_submodule()
        wt = os.path.join(self.tmp, "wt_auto")
        gitops.worktree_add(repo, wt, None, "HEAD")
        self.assertTrue(os.path.exists(os.path.join(wt, "third", "sub", "f.txt")))
        wt2 = os.path.join(self.tmp, "wt_none")
        gitops.worktree_add(repo, wt2, None, "HEAD", submodules="none")
        self.assertFalse(os.path.exists(os.path.join(wt2, "third", "sub", "f.txt")))

    def test_stale_arms_of_a_killed_process_are_pruned(self):
        from drdoom import campaign
        from drdoom.lab import gitops

        self.toy_task("w1")
        t = Task("w1")
        repo = t.cfg["repos"][0]["path"]
        mine = campaign._vdir(t, "v-live")
        dead = t.mkdir("wt", "_v", "v-dead")
        with open(os.path.join(dead, ".owner"), "w") as f:
            f.write("999999999\n")
        gitops.worktree_add(repo, os.path.join(dead, "P", t.cfg["repos"][0]["name"]), None, "HEAD")
        self.assertEqual(campaign.prune_stale_arms(t), ["v-dead"])
        self.assertFalse(os.path.exists(dead))
        self.assertTrue(os.path.exists(mine))
        self.assertNotIn(dead, sh(repo, "git", "worktree", "list"))


class UnitLifetimeTest(DrDoomTestCase):
    """A unit (e.g. a bench that started a GPU server) must not outlive the doom process."""

    def _wait_for(self, path, timeout=20.0):
        import time

        t0 = time.time()
        while time.time() - t0 < timeout:
            if os.path.exists(path):
                with open(path) as f:
                    if f.read().strip():
                        return True
            time.sleep(0.2)
        return False

    def _child_cmd(self, started, cleaned):
        return ("trap 'echo cleaned > %s; exit 0' TERM; echo up > %s; sleep 300 & wait" % (cleaned, started))

    def test_unit_gets_sigterm_when_doom_is_killed(self):
        import signal
        import sys

        started, cleaned = os.path.join(self.tmp, "up"), os.path.join(self.tmp, "cleaned")
        code = ("from drdoom.lab import runner; runner.run(%r, timeout_s=300)" % self._child_cmd(started, cleaned))
        p = subprocess.Popen([sys.executable, "-c", code], cwd=os.path.dirname(os.path.dirname(__file__)))
        self.assertTrue(self._wait_for(started))
        p.send_signal(signal.SIGKILL)  # no handler can run: only PR_SET_PDEATHSIG reaches the unit
        p.wait()
        self.assertTrue(self._wait_for(cleaned), "unit survived a SIGKILLed doom")

    def test_sigterm_to_doom_run_stops_the_unit(self):
        import signal
        import sys

        self.toy_task("u1")
        started, cleaned = os.path.join(self.tmp, "up"), os.path.join(self.tmp, "cleaned")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        p = subprocess.Popen([sys.executable, os.path.join(root, "bin", "doom"), "run", "-t", "u1", "--",
                              "bash", "-c", self._child_cmd(started, cleaned)],
                             env=dict(os.environ), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertTrue(self._wait_for(started))
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=60)
        self.assertTrue(self._wait_for(cleaned), "doom exited on SIGTERM but left its unit running")


class TransientUnitErrorTest(DrDoomTestCase):
    def _flaky_bench(self, fail_runs):
        # fails on the listed invocation numbers (1-based, counted across the whole task)
        counter = os.path.join(self.tmp, "bench_calls")
        script = os.path.join(self.tmp, "flaky_bench.sh")
        with open(script, "w") as f:
            f.write("n=$(( $(cat %s 2>/dev/null || echo 0) + 1 )); echo $n > %s\n" % (counter, counter))
            f.write("case \" %s \" in *\" $n \"*) echo 'startup crash' >&2; exit 4;; esac\n" % " ".join(map(str, fail_runs)))
            f.write("exec python3 bench.py\n")
        return "bash %s" % script

    def test_one_off_errors_are_retried_in_freeze_and_prep(self):
        repo = self.toy_task("e1", extra={"commands": {"bench": self._flaky_bench([2, 9]),
                                                      "correctness": "python3 tests/test_kernel.py"}})
        r = self.doom("freeze", "-t", "e1")
        units = [e["data"] for e in Task("e1").events.filter("unit")]
        self.assertEqual([u["status"] for u in units].count("error"), 1)
        self.doom("lane", "new", "fast", "-t", "e1")
        sh(self.wt("e1", "fast"), "sed", "-i", 's/DEFAULT_IMPL = "naive"/DEFAULT_IMPL = "fast"/', "kernel.py")
        self.doom("try", "-t", "e1", "--lane", "fast", "--idea", "fast impl", "--expect", "1.2", "--no-bench")
        self.doom("ms", "plan", "fast", "--expect", "1.2", "--lanes", "fast", "-t", "e1")
        p = self.doom("ms", "prep", "--lane", "fast", "-t", "e1", expect=None)
        self.assertNotIn("not retried further", str(p))
        self.assertIn(p["_code"], (0, 1))
        prep_units = [e["data"] for e in Task("e1").events.filter("unit")
                      if not e["data"]["verify_id"].startswith("freeze")]
        self.assertEqual([u["status"] for u in prep_units].count("error"), 1)  # call 9 failed, was retried
        self.assertEqual(len([u for u in prep_units if u["status"] == "ok"]), 8)

    def test_repeated_errors_still_stop_the_freeze(self):
        self.toy_task("e2", extra={"commands": {"bench": self._flaky_bench([1, 2, 3, 4, 5, 6]),
                                               "correctness": "python3 tests/test_kernel.py"}})
        r = self.doom("freeze", "-t", "e2", expect=1)
        self.assertIn("2 times in a row", r.get("error", ""))
