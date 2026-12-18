"""Tests for drdoom.hw: peak table lookup, achievable bandwidth, calibration storage, calibrate fallback."""
from __future__ import annotations

import os
import shutil
import sys
import unittest
from unittest import mock

from drdoom.recon.hw import calibrate, table

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.join(HERE, ".hw_scratch")


class TestTable(unittest.TestCase):
    def test_lookup(self):
        self.assertEqual(table.lookup("MI300X", calibration={})["cu"], 304)
        self.assertEqual(table.lookup("AMD Instinct MI308X", calibration={})["name"], "MI308X")
        self.assertEqual(table.lookup("gfx950", calibration={})["name"], "MI355X")
        self.assertEqual(table.lookup("gfx942", cu=80, calibration={})["name"], "MI308X")
        self.assertEqual(table.lookup("gfx942", calibration={})["name"], "MI300X")
        self.assertIsNone(table.lookup("H100", calibration={}))
        self.assertIsNone(table.lookup(None, calibration={}))

    def test_values_and_sources(self):
        m3 = table.lookup("MI300X", calibration={})
        self.assertEqual((m3["hbm_bw"]["value"], m3["hbm_bw"]["kind"]), (5.3e12, "spec"))
        self.assertEqual(m3["peak_flops"]["bf16"]["value"], 1307e12)
        self.assertIn("GEAK", m3["peak_flops"]["bf16"]["source"])
        m5 = table.lookup("MI355X", calibration={})
        self.assertEqual((m5["gfx"], m5["cu"], m5["hbm_bw"]["value"]), ("gfx950", 256, 8.0e12))
        self.assertEqual([m5["peak_flops"][k]["value"] for k in ("bf16", "fp8", "fp4")], [2.5e15, 5e15, 1e16])
        m8 = table.lookup("MI308X", calibration={})
        self.assertEqual(m8["status"], "uncalibrated")
        self.assertAlmostEqual(m8["peak_flops"]["bf16"]["value"], 1307e12 * 80 / 304)
        self.assertEqual(m8["peak_flops"]["bf16"]["kind"], "inferred")
        self.assertEqual((m8["hbm_bw"]["value"], m8["hbm_bw"]["kind"]), (5.3e12, "inferred"))

    def test_achievable_bw_and_peaks(self):
        m3 = table.lookup("MI300X", calibration={})
        bw = table.achievable_bw(m3)
        self.assertEqual(bw["source"], "inferred")
        self.assertAlmostEqual(bw["value"], 5.3e12 * 0.8)
        cal = table.lookup("MI300X", calibration={"MI300X": {"copy_bw_Bps": 4.0e12, "empty_kernel_us": 2.1}})
        self.assertEqual(cal["status"], "calibrated")
        self.assertEqual(table.achievable_bw(cal), {"value": 4.0e12, "source": "measured",
                                                    "basis": "doom hw calibrate copy bandwidth"})
        self.assertEqual(table.empty_kernel_us(cal), 2.1)
        self.assertIsNone(table.empty_kernel_us(m3))
        self.assertEqual(table.peak_flops(m3, "c10::BFloat16")["value"], 1307e12)
        self.assertEqual(table.peak_flops(m3, "Float8_e4m3fnuz")["value"], 2615e12)
        self.assertIsNone(table.peak_flops(m3, "fp4"))

    def test_from_device_properties(self):
        props = [{"id": 0, "name": "AMD Instinct MI308X", "numSms": 80, "computeMajor": 9, "computeMinor": 4}]
        self.assertEqual(table.from_device_properties(props)["name"], "MI308X")
        anon = [{"name": "AMD Radeon Graphics", "numSms": 80, "computeMajor": 9, "computeMinor": 4}]
        self.assertEqual(table.from_device_properties(anon)["name"], "MI308X")
        self.assertIsNone(table.from_device_properties([]))


class TestCalibrationStore(unittest.TestCase):
    def setUp(self):
        os.makedirs(SCRATCH, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def test_save_and_lookup(self):
        with mock.patch.dict(os.environ, {"DRDOOM_HOME": SCRATCH}):
            p = table.save_calibration("AMD Instinct MI308X", {"copy_bw_Bps": 3.9e12, "empty_kernel_us": 2.5})
            self.assertEqual(p, os.path.join(SCRATCH, "hw_calibration.json"))
            e = table.lookup("MI308X")
            self.assertEqual(e["calibration"]["copy_bw_Bps"], 3.9e12)
            self.assertIn("ts", e["calibration"])
            self.assertEqual(table.achievable_bw(e)["source"], "measured")
            self.assertEqual(table.load_calibration()["MI308X"]["empty_kernel_us"], 2.5)


class TestCalibrate(unittest.TestCase):
    def test_no_torch(self):
        with mock.patch.dict(sys.modules, {"torch": None}):
            out = calibrate.run(0, quick=True)
        self.assertFalse(out["ok"])
        self.assertIn("torch not importable", out["reason"])

    def test_no_gpu(self):
        fake = mock.MagicMock()
        fake.cuda.is_available.return_value = False
        with mock.patch.dict(sys.modules, {"torch": fake}):
            out = calibrate.run(3)
        self.assertFalse(out["ok"])
        self.assertIn("no GPU", out["reason"])

    def test_runtime_error_degrades(self):
        fake = mock.MagicMock()
        fake.cuda.is_available.return_value = True
        fake.cuda.device_count.return_value = 1
        fake.cuda.set_device.side_effect = RuntimeError("HIP error: busy")
        with mock.patch.dict(sys.modules, {"torch": fake}):
            out = calibrate.run(0)
        self.assertFalse(out["ok"])
        self.assertIn("HIP error", out["reason"])


if __name__ == "__main__":
    unittest.main()


class IsaExtractionTest(unittest.TestCase):
    """Code objects are found in raw ELF, MLIR gpu.binary text and zlib'd FlyDSL cache pickles."""

    def test_code_objects_from_mlir_and_pickled_zlib(self):
        import pickle
        import zlib

        from drdoom.recon.hw import isa

        elf = b"\x7fELF\x02\x01\x01" + bytes(range(9)) + b'"\\q'
        esc = "".join("\\%02X" % c for c in elf).encode()
        mlir = b'gpu.binary @kernels [#gpu.object<#rocdl.target, bin = "' + esc + b'">]'
        self.assertEqual(list(isa.code_objects(mlir)), [elf])
        self.assertEqual(list(isa.code_objects(elf)), [elf])
        pk = pickle.dumps({"ir_zlib": zlib.compress(mlir)})
        self.assertEqual(list(isa.code_objects(pk)), [elf])
        self.assertEqual(list(isa.code_objects(b"no code object here")), [])

    def test_lines_carry_every_opcode(self):
        from drdoom.recon.hw import isa

        ln = isa.lines({"k": {"instructions": 3, "valu": 2, "vgpr": 10, "v_rsq_f32": 1,
                              "hist": {"v_perm_b32": 1, "v_rsq_f32": 1, "s_endpgm": 1}}})
        self.assertEqual(ln, ["ISA kernel=k instructions=3 valu=2 vgpr=10 s_endpgm=1 v_perm_b32=1 v_rsq_f32=1"])
