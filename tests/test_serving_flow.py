"""drdoom-managed serving lifecycles through freeze / prep / audit (fake SGLang server, CPU only)."""
import json
import os
import socket
import sys

from tests.helpers import ROOT, DrDoomTestCase

FAKE = os.path.join(ROOT, "tests", "fixtures", "servers", "fake_server.py")
BENCH = os.path.join(ROOT, "tests", "fixtures", "servers", "fake_bench.py")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class ServingFlowTest(DrDoomTestCase):
    def test_freeze_prep_quality_gates_and_audit(self):
        port = free_port()
        dep = self.toy_repo("dep")
        cfg = {"kind": "pipeline", "triage": {"route": "manual"}, "category": "sched",
               "repos": [{"path": dep, "role": "dep"}],
               "metric": {"name": "median_tpot_ms", "direction": "min", "level": "serving", "target": 1.2},
               "commands": {"bench": "%s %s --port %d --case serving" % (sys.executable, BENCH, port)},
               "env": {"FAKE_MODE": "ready"},
               "serving": {"framework": "sglang", "lifecycle": "drdoom", "port": port,
                           "launch": "%s %s --port %d" % (sys.executable, FAKE, port),
                           "startup_s": 30, "stall_s": 10, "stop_s": 5, "warmup_per_life": 1, "timed_per_life": 1},
               "freeze": {"units": 2},
               "survey": {"required": False},
               "gates": {"spec": "notify", "plan": "notify",
                         "engage": {"level": "observed", "log_patterns": ["FAKE_SPEED=2"]}},
               "git": {"push": "auto"}}
        path = os.path.join(self.tmp, "s.json")
        with open(path, "w") as f:
            json.dump(cfg, f)
        self.doom("new", "srv", "--from-json", path, "--kind", "pipeline", "--level", "serving")
        fr = self.doom("freeze", "-t", "srv")
        self.assertEqual(fr["units"], 2)
        self.assertTrue(fr["unit_s"])  # serving units record their lifecycle duration
        self.doom("lane", "new", "fast", "-t", "srv", "--env", "FAKE_SPEED=2")
        self.doom("ms", "plan", "faster", "--expect", "1.0", "--lanes", "fast", "-t", "srv")
        p = self.doom("ms", "prep", "--lane", "fast", "-t", "srv", expect=None)
        self.assertEqual(p["inc"]["verdict"], "accepted")
        self.assertAlmostEqual(p["inc"]["r"], 2.0, places=3)
        gates = {g["gate"]: g["result"] for g in p["gates"]}
        self.assertEqual(gates.get("parity"), "pass")   # four-hash parity on drdoom-managed servers
        self.assertIn("smoke", gates)
        self.doom("audit", "-t", "srv")
