"""doom prompt: natural-language request -> draft task + spec gate (+ agent launch preview)."""
from drdoom.cockpit import intent
from tests.helpers import DrDoomTestCase


class IntentParseTest(DrDoomTestCase):
    def test_serving_tpot_request(self):
        it = intent.parse("把 Qwen3.5-35B 在 TP2、ISL 1024/OSL 256、并发 16 下的 TPOT 降 15%，"
                          "模型 /models/Qwen3.5-35B-A3B-PTPC-FP8")
        self.assertEqual(it["metric"], {"name": "median_tpot_ms", "direction": "min"})
        self.assertAlmostEqual(it["target"], 1 / 0.85, places=4)  # 15% less time = 1.176x
        self.assertEqual((it["tp"], it["isl"], it["osl"], it["concurrency"]), (2, 1024, 256, 16))
        self.assertEqual((it["kind"], it["level"]), ("pipeline", "serving"))
        self.assertNotIn("category_hints", it)  # "FP8" inside the model path is not a quant request

    def test_kernel_and_throughput_requests(self):
        k = intent.parse("优化 %s 里的 rmsnorm kernel，延迟降低 30%%" % self.toy_repo())
        self.assertEqual((k["kind"], k["level"], k["metric"]["name"]), ("kernel", "kernel", "latency_us"))
        self.assertEqual(len(k["repos"]), 1)
        p = intent.parse("MI355X 8卡 vllm 上 DeepSeek-V3 prefill 吞吐提升 20%，考虑 FP8 量化")
        self.assertEqual((p["metric"]["direction"], p["target"], p["gpus"], p["framework"], p["gpu_type"],
                          p["phase"]), ("max", 1.2, 8, "vllm", "MI355X", "prefill"))
        self.assertIn("quant", p["category_hints"])
        self.assertEqual(intent.parse("decode 通信 overlap，TP4，step 时间快 10%")["level"], "step")

    def test_english_targets_with_by(self):
        it = intent.parse("Cut TPOT of Qwen3.5-35B by 15% at TP2, ISL 1024/OSL 256, concurrency 16")
        self.assertAlmostEqual(it["target"], 1 / 0.85, places=4)
        self.assertEqual((it["tp"], it["isl"], it["osl"], it["concurrency"]), (2, 1024, 256, 16))
        self.assertAlmostEqual(intent.parse("improve decode throughput by 20% on MI355X")["target"], 1.2)

    def test_questions_cover_missing_fields(self):
        cfg, qs = intent.draft_config(intent.parse("TTFT 1.2x"))
        keys = [q["key"] for q in qs]
        for k in ("repos", "workload.model_path", "workload.isl", "workload.concurrency", "gpu.count"):
            self.assertIn(k, keys)
        cfg, qs = intent.draft_config(intent.parse("量化 FP8 后吞吐提升 10%，并发 8"))
        self.assertIn("gates.accuracy", [q["key"] for q in qs])
        self.assertTrue(cfg["gates"]["accuracy"]["gsm8k"])


class PromptCliTest(DrDoomTestCase):
    def test_create_spec_gate_followup_and_agent_preview(self):
        repo = self.toy_repo()
        r = self.doom("prompt", "优化 %s 里的 rmsnorm kernel，延迟降低 30%%" % repo, "--id", "k1")
        self.assertEqual(r["task"], "k1")
        nx = self.doom("next", "k1")
        self.assertEqual(nx["action"], "await_user")       # one spec gate with all questions
        self.doom("decide", "按推荐", "--gate", "spec", "--quote", "按推荐", "-t", "k1")
        self.assertEqual(self.doom("next", "k1")["action"], "write_bench")
        f = self.doom("prompt", "-t", "k1", "优先看访存合并", "--run", "--dry-run", "--runtime", "claude")
        self.assertTrue(f["follow_up"])
        self.assertEqual(f["agent_cmd"][:2], ["claude", "-p"])
        self.assertIn("drdoom-orchestrator", f["agent_cmd"][2])
        y = self.doom("prompt", "把 TPOT 降 10%，TP2，并发 8", "--id", "s1", "--yes")
        self.assertNotEqual(self.doom("next", "s1")["action"], "await_user")
        d = self.doom("prompt", "TTFT 1.2x", "--dry-run")
        self.assertIn("questions", d)
        self.assertEqual(self.doom("status")["tasks"].__len__(), 2)  # dry-run created nothing


class OneSentenceContractTest(DrDoomTestCase):
    """做什么、对标什么、推到哪里：spec 批准即批准推送目标。"""

    def test_reference_and_push_target_parsed(self):
        it = intent.parse("把 TPOT 降 15%，TP2，并发 16，对标 aiter_ptpc，推送到 github.com/me/sglang 的 doom/q35 分支")
        self.assertEqual(it["reference"], "aiter_ptpc")
        self.assertEqual((it["push_url"], it["push_branch"]), ("https://github.com/me/sglang", "doom/q35"))
        cfg, qs = intent.draft_config(it)
        self.assertEqual(cfg["git"], {"url": "https://github.com/me/sglang", "branch": "doom/q35", "push": "spec"})
        self.assertNotIn("git", [q["key"] for q in qs])
        text = intent.spec_text(it, cfg, qs)
        for part in ("1. 理解与假设", "2. 待回答的问题", "3. 性能目标与对照来源", "4. 精度参考", "5. 推送目标"):
            self.assertIn(part, text)

    def test_spec_approval_covers_push(self):
        import os
        import subprocess

        repo = self.toy_repo()
        bare = os.path.join(self.tmp, "remote.git")
        subprocess.run(["git", "init", "-q", "--bare", bare], check=True)
        r = self.doom("prompt", "优化 %s 里的 rmsnorm kernel，延迟降低 30%%，对标 naive，推送到 %s 的 doom/k 分支" % (repo, bare),
                      "--id", "k2")
        self.assertEqual(r["config"]["git"]["url"], bare)
        self.doom("decide", "按推荐", "--gate", "spec", "--quote", "按推荐", "-t", "k2")
        self.doom("set", "commands.bench=python3 bench.py", "commands.correctness=python3 tests/test_kernel.py",
                  'gates.engage.log_patterns=["\\\\[toy\\\\] impl=fast"]', "--why", "spec 答复", "-t", "k2")
        self.doom("freeze", "-t", "k2")
        self.doom("survey", "--skip", "--why", "toy kernel", "-t", "k2")
        self.doom("lane", "new", "f", "-t", "k2", "--env", "TOY_IMPL=fast")
        self.doom("ms", "plan", "fast", "--expect", "1.4", "--lanes", "f", "-t", "k2")
        self.doom("decide", "批准", "--gate", "plan", "--quote", "可以", "-t", "k2")   # first plan is asked once
        self.doom("ms", "prep", "--lane", "f", "-t", "k2")
        self.doom("ms", "close", "--what", "a", "--why", "b", "--next", "c", "-t", "k2")
        p = self.doom("ms", "push", "-t", "k2")               # no separate push gate
        self.assertEqual(p["repos"]["toyrepo"]["branch"], "doom/k")
        out = subprocess.run(["git", "-C", bare, "branch", "--list", "doom/k"], capture_output=True, text=True).stdout
        self.assertIn("doom/k", out)

    def test_no_push_sentence_disables_push(self):
        it = intent.parse("优化 aiter 里的 decode kernel，延迟再降 5%，对标 PR 当前版本 f8ed2d4，不推送")
        self.assertEqual(it["reference"], "PR 当前版本 f8ed2d4")
        cfg, qs = intent.draft_config(it)
        self.assertEqual(cfg["git"]["push"], "never")
        self.assertNotIn("git", [q["key"] for q in qs])
        self.assertIn("5. 推送目标：不推送", intent.spec_text(it, cfg, qs))

    def test_never_push_refused_and_drop_reason_and_plan_warning(self):
        repo = self.toy_repo()
        self.doom("prompt", "优化 %s 里的 rmsnorm kernel，延迟降低 30%%，只是实验，不要推送" % repo, "--id", "k3")
        self.doom("config", "commands.bench=x", "-t", "k3", expect=3)    # task fields are not global config
        self.doom("decide", "按推荐", "--gate", "spec", "--quote", "按推荐", "-t", "k3")
        self.doom("set", "commands.bench=python3 bench.py", "commands.correctness=python3 tests/test_kernel.py",
                  'gates.engage.log_patterns=["\\\\[toy\\\\] impl=fast"]', "--why", "spec 答复", "-t", "k3")
        self.doom("freeze", "-t", "k3")
        self.doom("survey", "--skip", "--why", "toy kernel", "-t", "k3")
        self.doom("lane", "new", "f", "-t", "k3", "--env", "TOY_IMPL=fast")
        p = self.doom("ms", "plan", "tiny", "--expect", "0.01", "--lanes", "f", "--force", "--basis", "实验", "-t", "k3")
        self.assertTrue(any("min_improve" in w for w in p["warnings"]))
        self.doom("ms", "drop", "--why", "预期低于门槛", "-t", "k3")
        self.doom("ms", "plan", "fast", "--expect", "1.4", "--lanes", "f", "-t", "k3")
        self.doom("decide", "批准", "--gate", "plan", "--quote", "可以", "-t", "k3")
        self.doom("ms", "prep", "--lane", "f", "-t", "k3")
        self.doom("ms", "close", "--what", "a", "--why", "b", "--next", "c", "-t", "k3")
        self.doom("ms", "push", "-t", "k3", expect=3)
        self.doom("report", "-t", "k3")
        import os
        rep = open(os.path.join(os.environ["DRDOOM_HOME"], "tasks", "k3", "reports", "REPORT.md"), encoding="utf-8").read()
        self.assertIn("dropped（预期低于门槛）", rep)

    def test_spec_lists_scoped_knowledge_cards(self):
        it = intent.parse("优化 /x/aiter 里的 prefill front kernel（gfx942，MI308X），kernel 延迟降 10%")
        cfg, qs = intent.draft_config(it)
        names = [h["name"] for h in intent.related_cards(it, cfg)]
        self.assertIn("memset-evictor-downclocks-gfx", names)
        self.assertNotIn("sdma-ar-overlap-chunked-prefill", names)      # comm-overlap card, sglang only
        self.assertIn("6. 相关经验", intent.spec_text(it, cfg, qs, intent.related_cards(it, cfg)))
        it = intent.parse("优化 sglang 的 all-reduce overlap，TP2 prefill 吞吐提升 10%")
        cfg, _ = intent.draft_config(it)
        self.assertIn("sdma-ar-overlap-chunked-prefill", [h["name"] for h in intent.related_cards(it, cfg)])
