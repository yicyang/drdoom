"""Shared test helpers: isolated DRDOOM_HOME, toy repos, in-process CLI."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

TOY = os.path.join(ROOT, "examples", "toy-kernel", "make_repo.py")


class DrDoomTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="drdoomtest-")
        self._env = dict(os.environ)
        os.environ["DRDOOM_HOME"] = os.path.join(self.tmp, "home")
        os.environ["DRDOOM_NO_TELEMETRY"] = "1"
        os.environ.pop("DRDOOM_TASK", None)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._env)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def toy_repo(self, name: str = "toyrepo", jitter: str = "0.004") -> str:
        p = os.path.join(self.tmp, name)
        subprocess.run([sys.executable, TOY, p, "--jitter", jitter], check=True, capture_output=True)
        return p

    def doom(self, *args: str, expect: int = 0) -> dict:
        from drdoom.cockpit import cli

        buf = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = cli.main(list(args) + ["--json"])
        out = buf.getvalue()
        try:
            payload = json.loads(out[out.index("{"):]) if "{" in out else {}
        except ValueError:
            payload = {"raw": out}
        if expect is not None and code != expect:
            self.fail("doom %s -> exit %s (expected %s)\nstdout:%s\nstderr:%s" % (
                " ".join(args), code, expect, out[-3000:], err.getvalue()[-2000:]))
        payload["_code"] = code
        return payload

    def toy_task(self, tid: str = "t1", repo: str = None, extra: dict = None, gates_plan: str = "notify") -> str:
        repo = repo or self.toy_repo()
        cfg = {"repos": [{"path": repo, "role": "target",
                          "scope": {"allow": ["kernel.py"], "protect": ["tests/ref.py", "tests/test_kernel.py",
                                                                        "bench.py"]}}],
               "commands": {"bench": "python3 bench.py", "correctness": "python3 tests/test_kernel.py"},
               "metric": {"name": "latency_us", "direction": "min", "target": 1.5},
               "gates": {"spec": "notify", "plan": gates_plan,
                         "engage": {"level": "observed", "log_patterns": [r"\[toy\] impl=fast"]}},
               "git": {"push": "auto"}, "survey": {"required": False}, "evolve": {"settle_lessons": False}}
        for k, v in (extra or {}).items():
            cfg[k] = v
        path = os.path.join(self.tmp, tid + ".json")
        with open(path, "w") as f:
            json.dump(cfg, f)
        self.doom("new", tid, "--from-json", path, "--kind", "kernel", "--goal", "toy")
        return repo

    def wt(self, tid: str, lane: str, repo: str = "toyrepo") -> str:
        return os.path.join(os.environ["DRDOOM_HOME"], "tasks", tid, "wt", lane, repo)
