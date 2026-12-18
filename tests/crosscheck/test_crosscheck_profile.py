"""Cross-check doom per-call Top-N against GEAK parse_profile.py (optional; skipped when unavailable).

Differences above 5% must be explained. Known, expected difference: doom only counts GPU events
inside step windows, while GEAK sums every kernel in the trace, so totals may differ slightly.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest

from drdoom.recon.profile import load
from drdoom.recon.triage import analyzers

HERE = os.path.dirname(os.path.abspath(__file__))
TRACE = os.environ.get("DRDOOM_XC_TRACE",
                       "/root/workspace/qwen35_35b_tp2_ar_overlap/traces_5k100/PR_2646d67bd9_bf16_3072in_TP0.trace.json.gz")


def _geak_script():
    cands = [os.environ.get("DRDOOM_GEAK_DIR", ""), "/tmp/repos/GEAK", "/models/avo/avo_workspace/GEAK"]
    for d in cands:
        p = os.path.join(d, "e2e_workflow", "scripts", "parse_profile.py") if d else ""
        if p and os.path.isfile(p):
            return p
    return None


GEAK = _geak_script()


@unittest.skipUnless(GEAK and os.path.exists(TRACE), "GEAK parse_profile.py or reference trace not available")
class TestCrosscheckGeak(unittest.TestCase):
    def setUp(self):
        self.out = os.path.join(HERE, ".xc_out")
        os.makedirs(self.out, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)

    def test_topn_matches(self):
        prefix = os.path.join(self.out, "topN")
        subprocess.run([sys.executable, GEAK, "--torch-trace", TRACE, "--top", "10", "--out", prefix],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
        with open(prefix + ".json") as f:
            ref = json.load(f)
        s = analyzers.analyze(load.load_any(TRACE), None, {"phase": "all", "top_n": 50})
        ours = {r["name"]: r for r in s["per_call"]["top_kernels"]}
        for r in ref["top_kernels"][:10]:
            name = r["name"]
            mine = ours.get(name) or next((v for k, v in ours.items() if k.startswith(name)), None)
            self.assertIsNotNone(mine, name)
            self.assertEqual(mine["calls"], r["calls"], name)
            self.assertLess(abs(mine["total_ms"] - r["total_ms"]) / r["total_ms"], 0.05, name)
        # totals: doom excludes kernels outside step windows (warmup / between steps)
        rel = abs(s["per_call"]["total_gpu_time_ms"] - ref["total_gpu_time_ms"]) / ref["total_gpu_time_ms"]
        self.assertLess(rel, 0.05)


if __name__ == "__main__":
    unittest.main()
