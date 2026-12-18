import json
import os
import stat
import sys

from drdoom.lab import machine
from tests.helpers import DrDoomTestCase

METRIC = {"gpu_data": [
    {"gpu": i, "usage": {"gfx_activity": {"value": u, "unit": "%"}},
     "clock": {"gfx_0": {"clk": {"value": c, "unit": "MHz"}}},
     "power": {"socket_power": {"value": 300, "unit": "W"}},
     "mem_usage": {"used_vram": {"value": vr, "unit": "MB"}}}
    for i, (u, c, vr) in enumerate([(0, 2100, 700), (98, 1800, 164000), (0, 2100, 800), (0, 2100, 700)])]}
PROCS = [{"gpu": i, "process_list": [{"process_info": {"pid": 77, "memory_usage": {"vram_mem": {"value": 2 << 20}}}}]}
         for i in range(4)]
LIST = [{"gpu": i, "bdf": "0000:%02x:00.0" % (i + 10), "uuid": "u%d" % i} for i in range(4)]


def write_fake_amdsmi(dirpath, metric=METRIC):
    p = os.path.join(dirpath, "fake-amd-smi")
    data = {"metric": metric, "process": PROCS, "list": LIST}
    with open(os.path.join(dirpath, "amdsmi.json"), "w") as f:
        json.dump(data, f)
    with open(p, "w") as f:
        f.write("#!%s\nimport json,sys,os\nd=json.load(open(os.path.join(os.path.dirname(__file__),"
                "'amdsmi.json')))\nprint(json.dumps(d[sys.argv[1]]))\n" % sys.executable)
    os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
    return p


class MachineTest(DrDoomTestCase):
    def test_snapshot_from_fake_and_idle(self):
        os.environ["DRDOOM_AMDSMI_CMD"] = write_fake_amdsmi(self.tmp)
        machine._ID_CACHE.clear()
        s = machine.snapshot()
        self.assertTrue(s["ok"])
        self.assertEqual(s["gpus"][1]["util"], 98)
        self.assertEqual(s["gpus"][2]["bdf"], "0000:0c:00.0")
        self.assertEqual(s["gpus"][0]["pids"], [])  # 2 MB footprints are ignored
        chk = machine.idle_check([0, 1], {"max_use": 5, "max_vram_gb": 20}, s)
        self.assertFalse(chk["ok"])
        self.assertIn(1, chk["reasons"])
        self.assertEqual(machine.pick_idle(2, {"max_use": 5, "max_vram_gb": 20}, snap=s), [0, 2])
        self.assertEqual(machine.physical_ids([3], s), ["0000:0d:00.0"])

    def test_unavailable_telemetry_is_not_idle(self):
        os.environ["DRDOOM_AMDSMI_CMD"] = os.path.join(self.tmp, "missing-binary")
        machine._ID_CACHE.clear()
        s = machine.snapshot()
        self.assertFalse(s["ok"])
        self.assertFalse(machine.idle_check([0], {}, s)["ok"])
        self.assertEqual(machine.contamination([], [0], [], {}), ["telemetry_unknown"])

    def test_contamination_rules(self):
        def samp(clk, nb_util, load=1.0):
            return {"ok": True, "gpus": [{"index": 0, "gfx_mhz": clk, "util": 90},
                                         {"index": 1, "gfx_mhz": 2000, "util": nb_util}],
                    "host": {"load1": load, "ncpu": 10, "mem_avail_frac": 0.5}}
        clean = [samp(2000, 0) for _ in range(20)]
        self.assertEqual(machine.contamination(clean, [0], [1], {"max_use": 5}, {0: 2000}), [])
        slow = [samp(1500, 0) for _ in range(5)] + clean[:15]
        self.assertTrue(any("clock_low" in r for r in machine.contamination(slow, [0], [1], {"max_use": 5}, {0: 2000})))
        nb = [samp(2000, 80) for _ in range(5)] + clean[:15]
        self.assertTrue(any("neighbor_load" in r for r in machine.contamination(nb, [0], [1], {"max_use": 5})))
        hot = [samp(2000, 0, load=9.5) for _ in range(5)] + clean[:15]
        self.assertTrue(any("host_load" in r for r in machine.contamination(hot, [0], [], {"max_use": 5})))
