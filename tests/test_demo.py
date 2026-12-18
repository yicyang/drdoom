"""P12: the CPU two-level demo must run end to end (triage, lever, overlap, sub-task, backfill, negative)."""
import os
import subprocess
import tempfile
import unittest

from tests.helpers import ROOT


class DemoTest(unittest.TestCase):
    def test_toy_pipeline_demo(self):
        work = tempfile.mkdtemp(prefix="drdoomdemo-")
        env = dict(os.environ, DEMO_WORK=os.path.join(work, "demo"))
        env.pop("DRDOOM_TASK", None)
        r = subprocess.run(["bash", os.path.join(ROOT, "examples", "toy-pipeline", "demo.sh")], env=env,
                           capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-2000:])
        self.assertIn("demo OK", r.stdout)
        self.assertIn("verdict flat", r.stdout + r.stderr)  # negative example refused at the parent level
        rep = os.path.join(work, "demo", "home", "tasks", "pipe", "reports")
        self.assertTrue(os.path.exists(os.path.join(rep, "LEARN-R1.md")))
        self.assertTrue(os.path.exists(os.path.join(rep, "REPORT.md")))
        subprocess.run(["rm", "-rf", work])
