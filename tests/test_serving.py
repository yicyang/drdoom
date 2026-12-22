"""Serving lifecycle tests against tests/fixtures/servers/fake_server.py (fast: small stall/startup)."""
from __future__ import annotations

import os
import random
import shutil
import socket
import sys
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from drdoom.lab.adapters.serving import (
    base,  # noqa: E402
    sglang,  # noqa: E402
)
from drdoom.lab.adapters.serving.base import (  # noqa: E402
    CRASHED,
    HUNG,
    READY,
    TIMEOUT,
    ServingAdapter,
    make_request_file,
    parse_bench_output,
)
from drdoom.lab.adapters.serving.sglang import SGLangAdapter  # noqa: E402

FAKE = os.path.join(ROOT, "tests", "fixtures", "servers", "fake_server.py")
BENCH = os.path.join(ROOT, "tests", "fixtures", "servers", "fake_bench.py")
SCRATCH = os.path.join(ROOT, "tests", ".scratch-serving")

FAST = {"poll_s": 0.05, "stall_s": 1.0, "startup_s": 8.0, "stop_s": 1.0, "release_s": 0.3,
        "snapshot_interval_s": 0.1, "health_timeout_s": 1.0, "default_watch_dirs": False}


def free_port() -> int:
    """Below the ephemeral range: outgoing connections of other processes cannot take it before the server does."""
    while True:
        p = random.randint(20000, 32000)
        if base.port_free("127.0.0.1", p):
            return p


def no_snap():
    return {"ok": False, "gpus": []}


class Base(unittest.TestCase):
    cls = ServingAdapter

    def setUp(self):
        self.dir = os.path.join(SCRATCH, self.id().rsplit(".", 1)[-1])
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir)
        self.port = free_port()
        self.adapters = []

    def tearDown(self):
        for a in self.adapters:
            if a.proc is not None and a.proc.poll() is None:
                a.cfg["release_s"] = 0
                a.stop()
        shutil.rmtree(self.dir, ignore_errors=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def make(self, mode="ready", cls=None, snapshot_fn=no_snap, env=None, gpus=None, **cfg):
        e = {"FAKE_MODE": mode}
        e.update(env or {})
        c = dict(FAST, port=self.port, ready_regex=sglang.READY_LINE, **cfg)
        a = (cls or self.cls)(c, self.dir, env=e, gpus=gpus or [], snapshot_fn=snapshot_fn)
        self.adapters.append(a)
        return a

    def launch(self, *extra):
        return [sys.executable, FAKE, "--port", str(self.port)] + list(extra)

    def bench(self, *extra):
        return [sys.executable, BENCH, "--port", str(self.port)] + list(extra)


class TestLifecycle(Base):
    def test_ready(self):
        a = self.make("ready")
        a.start(self.launch())
        self.assertEqual(a.wait_ready(), READY)
        self.assertIsNotNone(a.ready_s)
        st = a.stop()
        self.assertTrue(st["stopped"])
        self.assertFalse(st["killed"])
        self.assertIsNone(st["released"])  # no telemetry -> unverified, not tainted
        self.assertEqual(st["tainted"], [])

    def test_crashed(self):
        a = self.make("crash")
        a.start(self.launch())
        self.assertEqual(a.wait_ready(), CRASHED)
        self.assertRegex(a.outcome_reason, "Traceback|HIP error|RuntimeError")

    def test_hung(self):
        a = self.make("hang", stall_s=0.8)
        a.start(self.launch())
        t0 = time.time()
        self.assertEqual(a.wait_ready(), HUNG)
        self.assertLess(time.time() - t0, 5)

    def test_timeout(self):
        a = self.make("timeout", startup_s=1.2)
        a.start(self.launch())
        self.assertEqual(a.wait_ready(), TIMEOUT)

    def test_slow_jit_not_hung(self):
        # Silent log but busy CPU for longer than stall_s: must not be judged HUNG.
        a = self.make("slow_jit", env={"FAKE_JIT_S": "2.2", "FAKE_JIT_QUIET": "1"}, stall_s=0.8)
        a.start(self.launch())
        self.assertEqual(a.wait_ready(), READY, a.outcome_reason)

    def test_gpu_util_is_progress(self):
        snap = lambda: {"ok": True, "gpus": [{"index": 0, "util": 50.0, "vram_gb": 1.0, "pids": []}]}
        a = self.make("hang", snapshot_fn=snap, gpus=[0], stall_s=0.6, startup_s=1.6)
        a.start(self.launch())
        self.assertEqual(a.wait_ready(), TIMEOUT)

    def test_cache_dir_change_is_progress(self):
        wd = os.path.join(self.dir, "jitcache")
        os.makedirs(wd)
        stop = threading.Event()

        def writer():
            i = 0
            while not stop.is_set():
                with open(os.path.join(wd, "k%d.bin" % i), "w") as f:
                    f.write("x" * i)
                i += 1
                time.sleep(0.15)

        th = threading.Thread(target=writer)
        th.start()
        try:
            a = self.make("hang", watch_dirs=[wd], stall_s=0.6, startup_s=1.6)
            a.start(self.launch())
            self.assertEqual(a.wait_ready(), TIMEOUT)
        finally:
            stop.set()
            th.join()

    def test_old_flag_crashes_when_launched(self):
        a = self.make("old_flag")
        a.start(self.launch("--disable-cuda-graph"))
        self.assertEqual(a.wait_ready(), CRASHED)


class TestDryRun(Base):
    def test_old_flag_rejected(self):
        a = self.make(cls=SGLangAdapter)
        probs = a.dry_run(self.launch("--disable-cuda-graph", "--enable-dp-attention"))
        self.assertTrue(any(p.startswith("removed_flag: --disable-cuda-graph") for p in probs), probs)
        self.assertTrue(any(p.startswith("removed_flag: --enable-dp-attention") for p in probs), probs)
        # Generic adapter has no removed-flag table: the --help probe alone catches it.
        g = self.make()
        self.assertIn("unknown_flag: --disable-cuda-graph", g.dry_run(self.launch("--disable-cuda-graph")))
        self.assertEqual(g.dry_run(self.launch("--tp-size", "1", "--disable-decode-cuda-graph")), [])

    def test_port_conflict(self):
        s = socket.socket()
        s.bind(("127.0.0.1", self.port))
        s.listen(1)
        try:
            probs = self.make().dry_run(self.launch())
        finally:
            s.close()
        self.assertIn("port_busy: %d" % self.port, probs)

    def test_model_path_and_busy_device(self):
        snap = lambda: {"ok": True, "gpus": [{"index": 3, "util": 90.0, "vram_gb": 100.0, "pids": []}]}
        a = self.make(snapshot_fn=snap, gpus=[3])
        probs = a.dry_run(self.launch("--model-path", os.path.join(self.dir, "nope")))
        self.assertTrue(any(p.startswith("model_path_missing") for p in probs), probs)
        self.assertTrue(any(p.startswith("device_busy") for p in probs), probs)


class TestStopRelease(Base):
    def _snap_for(self, holder, sticky):
        def snap():
            a = holder[0]
            running = a.pgid is not None and bool(base.group_procs(a.pgid))
            busy = (sticky and a.proc is not None) or running
            return {"ok": True, "gpus": [{"index": 0, "util": 0.0, "vram_gb": 40.0 if busy else 1.0,
                                          "pids": [{"pid": a.proc.pid}] if busy else []}]}
        return snap

    def test_not_released_is_tainted(self):
        holder = []
        a = self.make("no_release", snapshot_fn=self._snap_for(holder, sticky=True), gpus=[0], stop_s=0.5)
        holder.append(a)
        a.start(self.launch())
        self.assertEqual(a.wait_ready(), READY)
        st = a.stop()
        self.assertTrue(st["killed"])  # server and child ignore SIGTERM
        self.assertTrue(st["stopped"])
        self.assertFalse(st["released"])
        self.assertEqual(st["tainted"], [0])

    def test_released(self):
        holder = []
        a = self.make("ready", snapshot_fn=self._snap_for(holder, sticky=False), gpus=[0])
        holder.append(a)
        a.start(self.launch())
        self.assertEqual(a.wait_ready(), READY)
        st = a.stop()
        self.assertTrue(st["released"])
        self.assertEqual(st["tainted"], [])


class TestArmFiles(unittest.TestCase):
    def test_a_changed_table_behind_the_same_path_is_a_different_candidate(self):
        import tempfile

        from drdoom.lab import arms
        from drdoom.ledger.core import Refused

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "tuned.csv")

            def arm(text):
                with open(p, "w") as f:
                    f.write(text)
                env = {"AITER_CONFIG_GEMM_BF16": p, "N": "1"}
                return {"commits": {"r": "abc"}, "env": env, "file_hashes": arms.env_files(env)}

            a, b, c = arm("old"), arm("new"), arm("new")
        self.assertEqual(arms.assert_legs_differ(a, b, list(a["env"]))["differs_in"], ["files"])
        with self.assertRaises(Refused):
            arms.assert_legs_differ(b, c, list(b["env"]))


class TestBenchWork(unittest.TestCase):
    def test_counters_come_from_dd_work_or_the_client_record(self):
        from drdoom.lab.adapters.serving.base import parse_bench_work

        rec = '{"completed": 16, "total_output_tokens": 4096, "request_throughput": 1.5}'
        self.assertEqual(parse_bench_work("noise", "c1", rec)[0], {"c1/completed": 16.0, "c1/total_output_tokens": 4096.0})
        self.assertEqual(parse_bench_work("DD_WORK case=c1 key=completed value=8", "c1", rec)[0], {"c1/completed": 8.0})
        self.assertEqual(parse_bench_work("nothing", "c1")[0], {})


class TestUnit(Base):
    def test_unit_values_median(self):
        a = self.make("ready", env={"FAKE_SPEED": "2"})
        r = a.unit(self.launch(), self.bench("--case", "c1"), warmup=1, timed=2)
        self.assertEqual(r["status"], "ok", r)
        self.assertAlmostEqual(r["values"]["c1/output_throughput"], 2000.0)
        self.assertAlmostEqual(r["values"]["c1/median_tpot_ms"], 5.0)
        lc = r["lifecycle"]
        self.assertEqual(lc["outcome"], READY)
        self.assertEqual(len(lc["benches"]), 3)
        self.assertEqual([b["timed"] for b in lc["benches"]], [False, True, True])
        self.assertTrue(os.path.isfile(r["log"]))
        self.assertIsNotNone(a.proc.poll())  # stopped after the unit

    def test_jit_in_timed_window_voids(self):
        a = self.make("ready", env={"FAKE_JIT_ON_REQUEST": "1"})
        r = a.unit(self.launch(), self.bench(), warmup=0, timed=1)
        self.assertEqual(r["status"], "void")
        self.assertEqual(r["void_reason"], "jit_in_window")
        # The same JIT absorbed by a warmup bench leaves the timed window clean.
        self.port = free_port()
        b = self.make("ready", env={"FAKE_JIT_ON_REQUEST": "1"})
        r2 = b.unit(self.launch(), self.bench(), warmup=1, timed=1)
        self.assertEqual(r2["status"], "ok", r2)

    def test_error_not_retried(self):
        a = self.make("crash")
        r = a.unit(self.launch(), self.bench(), warmup=0, timed=1)
        self.assertEqual(r["status"], "error")
        self.assertEqual(r["lifecycle"]["outcome"], CRASHED)
        self.assertEqual(a.lifecycles, 1)

    def test_dry_run_failure_is_error(self):
        a = self.make("ready", cls=SGLangAdapter)
        r = a.unit(self.launch("--disable-cuda-graph"), self.bench(), warmup=0, timed=1)
        self.assertEqual(r["status"], "error")
        self.assertEqual(r["lifecycle"]["outcome"], "DRY_RUN_FAILED")
        self.assertEqual(a.lifecycles, 0)

    def test_bench_failure_is_error(self):
        a = self.make("ready")
        r = a.unit(self.launch(), self.bench("--fail"), warmup=0, timed=1)
        self.assertEqual(r["status"], "error")
        self.assertIn("bench_failed", r["error"])

    def test_atom_plugin_evidence_required(self):
        a = self.make("ready", cls=SGLangAdapter, env={"SGLANG_EXTERNAL_MODEL_PACKAGE": "atom"})
        r = a.unit(self.launch(), self.bench(), warmup=0, timed=1)
        self.assertEqual(r["status"], "error")
        self.assertIn("plugin_not_engaged", r["error"])
        self.assertFalse(r["lifecycle"]["evidence"]["atom_plugin"])


class TestParsingAndHelpers(unittest.TestCase):
    def test_parse_sglang_console(self):
        text = "\n".join([
            "{:<40} {:<10.2f}".format("Request throughput (req/s):", 3.5),
            "{:<40} {:<10.2f}".format("Input token throughput (tok/s):", 7000),
            "{:<40} {:<10.2f}".format("Output token throughput (tok/s):", 1234.5),
            "{:<40} {:<10.2f}".format("Peak output token throughput (tok/s):", 9999),
            "{:<40} {:<10.2f}".format("Median TTFT (ms):", 80.25),
            "{:<40} {:<10.2f}".format("Median TPOT (ms):", 12.5),
        ])
        v = parse_bench_output(text, "s")
        self.assertEqual(v["s/output_throughput"], 1234.5)
        self.assertEqual(v["s/median_ttft_ms"], 80.25)
        self.assertEqual(v["s/request_throughput"], 3.5)
        self.assertEqual(v["s/input_throughput"], 7000.0)

    def test_parse_jsonl_and_dd(self):
        jl = '{"median_ttft_ms": 1.0, "output_throughput": 2.0, "backend": "sglang"}\n' \
             '{"median_ttft_ms": 3.0, "median_tpot_ms": 4.0, "output_throughput": 5.0}\n'
        v = parse_bench_output("noise", "k", jl)
        self.assertEqual(v, {"k/median_ttft_ms": 3.0, "k/median_tpot_ms": 4.0, "k/output_throughput": 5.0})
        dd = "DD_METRIC case=a metric=tps value=10\nDD_METRIC case=a metric=tps value=30\n"
        self.assertEqual(parse_bench_output(dd, "k", jl), {"a/tps": 20.0})

    def test_request_file_deterministic(self):
        os.makedirs(SCRATCH, exist_ok=True)
        p1, p2, p3 = (os.path.join(SCRATCH, "req%d.jsonl" % i) for i in range(3))
        try:
            h1 = make_request_file(p1, 4, 16, 8, seed=7)
            h2 = make_request_file(p2, 4, 16, 8, seed=7)
            h3 = make_request_file(p3, 4, 16, 8, seed=8)
            self.assertEqual(h1, h2)
            self.assertNotEqual(h1, h3)
            import json
            with open(p1) as f:
                rows = [json.loads(x) for x in f]
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(len(r["input_ids"]) == 16 and r["output_len"] == 8 for r in rows))
            self.assertTrue(all(100 <= t < 32000 for r in rows for t in r["input_ids"]))
        finally:
            shutil.rmtree(SCRATCH, ignore_errors=True)

    def test_bench_module_detection(self):
        root = os.path.join(SCRATCH, "sgl")
        try:
            pkg = os.path.join(root, "python", "sglang")
            os.makedirs(os.path.join(pkg, "benchmark"))
            open(os.path.join(pkg, "__init__.py"), "w").close()
            open(os.path.join(pkg, "bench_serving.py"), "w").close()
            self.assertEqual(sglang.bench_module(root=root), "sglang.bench_serving")
            open(os.path.join(pkg, "benchmark", "serving.py"), "w").close()
            self.assertEqual(sglang.bench_module(root=root), "sglang.benchmark.serving")
            a = SGLangAdapter({"port": 31000, "sglang_root": root}, os.path.join(SCRATCH, "run"),
                              snapshot_fn=no_snap)
            cmd = a.bench_cmd(isl=128, osl=32, n=16, c=4, seed=1)
            self.assertEqual(cmd[1:3], ["-m", "sglang.benchmark.serving"])
            for f in ("--random-range-ratio", "--max-concurrency", "--num-prompts", "--seed"):
                self.assertIn(f, cmd)
            self.assertEqual(cmd[cmd.index("--port") + 1], "31000")
        finally:
            shutil.rmtree(SCRATCH, ignore_errors=True)

    @unittest.skipUnless(os.path.isdir("/root/workspace/sglang/python/sglang"), "local sglang absent")
    def test_local_sglang_bench_module(self):
        self.assertEqual(sglang.bench_module(root="/root/workspace/sglang"), "sglang.benchmark.serving")


if __name__ == "__main__":
    unittest.main()
