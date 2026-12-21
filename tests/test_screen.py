"""doom run records its GPUs and can pin them (D17, D19); doom screen interleaves variants on one lease."""
import os
import sys

from drdoom.lab import machine, screen
from tests.helpers import DrDoomTestCase
from tests.test_machine import write_fake_amdsmi

# Prints the primary metric and a latency that both depend on the variant's environment.
UNIT = (
    "import os; c=int(os.environ.get('CONC','14')); "
    "print('DD_METRIC case=c metric=qps value=%g' % (c * 0.1)); "
    "print('DD_INFO key=mean_tpot_ms value=%g' % (c * 1.2)); "
    "print('gpus', os.environ.get('HIP_VISIBLE_DEVICES'))"
)


class ScreenPureTest(DrDoomTestCase):
    def test_parse_variant(self):
        self.assertEqual(screen.parse_variant("c16:CONC=16,X=a=b"), ("c16", {"CONC": "16", "X": "a=b"}))
        self.assertEqual(screen.parse_variant("CONC=16"), ("CONC=16", {"CONC": "16"}))
        self.assertEqual(screen.parse_variant("base:"), ("base", {}))
        with self.assertRaises(ValueError):
            screen.parse_variant("bad:CONC")

    def test_schedule_alternates_direction(self):
        self.assertEqual([n for _, n in screen.schedule(["A", "B"], 2)], ["A", "B", "B", "A"])

    def test_best_feasible_under_constraint(self):
        units = [{"variant": n, "round": 0, "ok": True, "values": {"qps": q, "tpot": t}}
                 for n, q, t in (("c14", 1.0, 18), ("c18", 1.1, 20.5), ("c24", 1.2, 23))]
        units.append({"variant": "c24", "round": 1, "ok": False, "values": {}})
        s = screen.summarize(units, ["c14", "c18", "c24"], "qps", "max", ["tpot<=21"])
        self.assertEqual(s["best"], "c18")
        self.assertFalse(s["variants"]["c24"]["feasible"])
        self.assertEqual(s["variants"]["c24"]["failed"], 1)
        self.assertAlmostEqual(s["variants"]["c18"]["vs_first"], 1.1)
        with self.assertRaises(ValueError):
            screen.parse_require("tpot=21")


class RunAndScreenCliTest(DrDoomTestCase):
    def doom(self, *args, expect=0):
        # The helper appends --json last, where run/screen would pass it to the command after "--".
        if "--" in args:
            i = args.index("--")
            args = args[:i] + ("--json",) + args[i:]
        return super().doom(*args, expect=expect)

    def setUp(self):
        super().setUp()
        os.environ["DRDOOM_AMDSMI_CMD"] = write_fake_amdsmi(self.tmp)
        machine._ID_CACHE.clear()
        self.toy_task("t1")
        os.environ["DRDOOM_TASK"] = "t1"

    def test_run_pins_and_records_gpus(self):
        d = self.doom("run", "--on", "3,0", "--", sys.executable, "-c", UNIT)
        self.assertEqual(d["gpus"]["indices"], [0, 3])
        self.assertEqual(len(d["gpus"]["phys"]), 2)
        meta = os.path.join(os.environ["DRDOOM_HOME"], "tasks", "t1", "runs", d["run_id"], "meta.json")
        with open(meta) as f:
            self.assertIn('"indices"', f.read())
        self.doom("run", "--on", "0,0", "--", "true", expect=2)

    def test_screen_one_lease_interleaved_with_constraint(self):
        # --metric differs from the toy task's latency metric (min), so the direction must be given
        self.doom("screen", "--metric", "qps", "--variant", "a:X=1", "--variant", "b:X=2", "--", "true",
                  expect=2)
        d = self.doom("screen", "--on", "0,3", "--rounds", "2", "--metric", "qps", "--direction", "max",
                      "--require", "mean_tpot_ms<=21",
                      "--variant", "c14:CONC=14", "--variant", "c16:CONC=16", "--variant", "c18:CONC=18",
                      "--", sys.executable, "-c", UNIT)
        self.assertEqual([u["variant"] for u in d["units"]], ["c14", "c16", "c18", "c18", "c16", "c14"])
        self.assertTrue(all(u["ok"] for u in d["units"]))
        self.assertEqual({tuple(d["gpus"]["indices"])}, {(0, 3)})
        self.assertEqual(d["best"], "c16")  # c18 has the best qps but tpot 21.6 > 21
        self.assertFalse(d["variants"]["c18"]["feasible"])
        self.assertTrue(os.path.isfile(os.path.join(os.environ["DRDOOM_HOME"], "tasks", "t1", "runs",
                                                    d["screen_id"] + ".json")))

    def test_screen_needs_two_distinct_variants(self):
        self.doom("screen", "--metric", "qps", "--direction", "max", "--variant", "a:X=1", "--", "true",
                  expect=2)
        self.doom("screen", "--metric", "qps", "--direction", "max", "--variant", "a:X=1", "--variant",
                  "a:X=2", "--", "true", expect=2)


class ReapAndPartialTest(DrDoomTestCase):
    """D21: processes a unit moved into their own session die with the unit; D22: an interrupted
    screen keeps its finished units."""

    def _leak_cmd(self, marker, tail="true"):
        # the server pattern of the q38 bench: setsid'd child outliving its parent shell
        return "setsid bash -c 'sleep 300; : %s' >/dev/null 2>&1 < /dev/null & sleep 0.5; %s" % (marker, tail)

    def _alive_with(self, marker):
        import subprocess as sp

        return sp.run(["pgrep", "-f", "sleep 300; : %s" % marker], capture_output=True).returncode == 0

    def test_setsid_child_is_reaped_on_exit_and_timeout(self):
        from drdoom.lab import runner

        res = runner.run(self._leak_cmd("dd21a"), timeout_s=30)
        self.assertEqual(res.rc, 0)
        self.assertFalse(self._alive_with("dd21a"))
        res = runner.run(self._leak_cmd("dd21b", "sleep 60"), timeout_s=1)
        self.assertTrue(res.timed_out)
        self.assertFalse(self._alive_with("dd21b"))

    def test_interrupted_screen_writes_partial_summary(self):
        import json

        from drdoom.lab import runner

        os.environ["DRDOOM_AMDSMI_CMD"] = write_fake_amdsmi(self.tmp)
        machine._ID_CACHE.clear()
        self.toy_task("t2")
        real = runner.record_run
        calls = []

        def flaky(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(*args, **kwargs)

        runner.record_run = flaky
        try:
            self.doom("screen", "-t", "t2", "--on", "0,3", "--metric", "qps", "--direction", "max",
                      "--variant", "a:CONC=14", "--variant", "b:CONC=16", "--json", "--",
                      sys.executable, "-c", UNIT, expect=None)
        finally:
            runner.record_run = real
        runs = os.path.join(os.environ["DRDOOM_HOME"], "tasks", "t2", "runs")
        summaries = [f for f in os.listdir(runs) if f.startswith("s") and f.endswith(".json")]
        self.assertEqual(len(summaries), 1)
        with open(os.path.join(runs, summaries[0])) as f:
            s = json.load(f)
        self.assertFalse(s["complete"])
        self.assertEqual([u["variant"] for u in s["units"]], ["a"])
        self.assertEqual(s["planned_units"], 2)
