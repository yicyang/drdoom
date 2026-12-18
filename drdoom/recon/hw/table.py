"""GPU peak table with source tags, plus measured calibration overlay ($DRDOOM_HOME/hw_calibration.json)."""
from __future__ import annotations

import copy
import os
import re
from typing import Any, Dict, Optional

from drdoom import util

SPEC_ACHIEVABLE_BW_FRAC = 0.8  # [inferred] achievable/spec HBM ratio until calibrated

_SRC_MI300 = "[GEAK perf_knowledge/hardware/cdna3_mi300/peak_tables.md; gfx942-flydsl-tutorials roofline_101]"
_SRC_MI355 = "[GEAK perf_knowledge/hardware/cdna4_mi350/peak_tables.md]"
_MI308_SCALE = 80.0 / 304.0


def _v(value: float, kind: str, source: str) -> Dict[str, Any]:
    return {"value": value, "kind": kind, "source": source}


GPUS: Dict[str, Dict[str, Any]] = {
    "MI300X": {
        "name": "MI300X", "gfx": "gfx942", "cu": 304, "status": "spec",
        "aliases": ["mi300x", "instinct mi300x"],
        "hbm_bw": _v(5.3e12, "spec", _SRC_MI300),
        "peak_flops": {
            "bf16": _v(1307e12, "spec", _SRC_MI300),
            "fp16": _v(1307e12, "spec", _SRC_MI300),
            "fp8": _v(2615e12, "spec", _SRC_MI300),
        },
    },
    "MI355X": {
        "name": "MI355X", "gfx": "gfx950", "cu": 256, "status": "spec",
        "aliases": ["mi355x", "mi350x", "instinct mi355x"],
        "hbm_bw": _v(8.0e12, "spec", _SRC_MI355),
        "peak_flops": {
            "bf16": _v(2.5e15, "spec", _SRC_MI355),
            "fp16": _v(2.5e15, "spec", _SRC_MI355),
            "fp8": _v(5e15, "spec", _SRC_MI355),
            "fp4": _v(1e16, "spec", _SRC_MI355),
        },
    },
    "MI308X": {
        "name": "MI308X", "gfx": "gfx942", "cu": 80, "status": "uncalibrated",
        "aliases": ["mi308x", "instinct mi308x"],
        "hbm_bw": _v(5.3e12, "inferred", "[inferred] assumed same HBM3 as MI300X; calibrate with `doom hw calibrate`"),
        "peak_flops": {
            "bf16": _v(1307e12 * _MI308_SCALE, "inferred", "[inferred] MI300X spec x 80/304 CU; calibrate"),
            "fp16": _v(1307e12 * _MI308_SCALE, "inferred", "[inferred] MI300X spec x 80/304 CU; calibrate"),
            "fp8": _v(2615e12 * _MI308_SCALE, "inferred", "[inferred] MI300X spec x 80/304 CU; calibrate"),
        },
    },
}

_DTYPE_ALIASES = {
    "bfloat16": "bf16", "c10::bfloat16": "bf16", "bf16": "bf16",
    "half": "fp16", "c10::half": "fp16", "float16": "fp16", "fp16": "fp16",
    "float": "fp32", "float32": "fp32", "fp32": "fp32",
    "fp8": "fp8", "float8_e4m3fnuz": "fp8", "float8_e4m3fn": "fp8", "float8_e5m2": "fp8",
    "float8_e5m2fnuz": "fp8", "fp4": "fp4", "mxfp4": "fp4", "float4_e2m1fn_x2": "fp4",
}


def norm_dtype(dt: Optional[str]) -> Optional[str]:
    if not dt:
        return None
    k = str(dt).strip().lower()
    if k.startswith("c10::"):
        k = k[5:]
    return _DTYPE_ALIASES.get(k) or _DTYPE_ALIASES.get("c10::" + k) or (
        "fp8" if "float8" in k else None)


def calibration_path() -> str:
    from drdoom.ledger import config

    return os.path.join(config.home(), "hw_calibration.json")


def load_calibration(path: Optional[str] = None) -> Dict[str, Any]:
    try:
        return util.read_json(path or calibration_path(), {}) or {}
    except (OSError, ValueError):
        return {}


def save_calibration(name: str, results: Dict[str, Any], path: Optional[str] = None) -> str:
    """Store measured values (copy_bw_Bps, bf16_gemm_flops, empty_kernel_us, ...) under a GPU name."""
    p = path or calibration_path()
    data = load_calibration(p)
    entry = dict(results)
    entry.setdefault("ts", util.now_iso())
    data[canonical_name(name) or name] = entry
    util.write_json(p, data)
    return p


def canonical_name(name_or_gfx: Optional[str], cu: Optional[int] = None) -> Optional[str]:
    if not name_or_gfx:
        return None
    s = str(name_or_gfx).strip().lower()
    for key, e in GPUS.items():
        if s == key.lower() or s in e["aliases"]:
            return key
    for key in sorted(GPUS, key=len, reverse=True):
        if re.search(r"\b%s\b" % key.lower(), s):
            return key
    m = re.search(r"gfx\d+[a-z]?", s)
    if m:
        gfx = m.group(0)
        hits = [k for k, e in GPUS.items() if e["gfx"] == gfx]
        if cu is not None:
            exact = [k for k in hits if GPUS[k]["cu"] == cu]
            if exact:
                return exact[0]
        if gfx == "gfx942":
            return "MI300X"
        return hits[0] if hits else None
    return None


def lookup(name_or_gfx: Optional[str], cu: Optional[int] = None,
           calibration: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Return a copy of the table entry with `calibration` (measured values) attached, or None."""
    key = canonical_name(name_or_gfx, cu)
    if key is None:
        return None
    e = copy.deepcopy(GPUS[key])
    cal = calibration if calibration is not None else load_calibration()
    meas = cal.get(key) if isinstance(cal, dict) else None
    e["calibration"] = dict(meas) if isinstance(meas, dict) else {}
    if e["calibration"]:
        e["status"] = "calibrated"
    return e


def from_device_properties(props: Any) -> Optional[Dict[str, Any]]:
    """Kineto deviceProperties -> table entry (name + numSms disambiguate gfx942 parts)."""
    if not props:
        return None
    p = props[0] if isinstance(props, list) else props
    if not isinstance(p, dict):
        return None
    name = p.get("name")
    cu = p.get("numSms")
    e = lookup(name, cu)
    if e is None and p.get("computeMajor") == 9 and p.get("computeMinor") == 4:
        e = lookup("gfx942", cu)
    return e


def achievable_bw(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Measured copy bandwidth if calibrated, else spec x 0.8 (inferred)."""
    cal = entry.get("calibration") or {}
    if cal.get("copy_bw_Bps"):
        return {"value": float(cal["copy_bw_Bps"]), "source": "measured",
                "basis": "doom hw calibrate copy bandwidth"}
    spec = entry["hbm_bw"]
    return {"value": spec["value"] * SPEC_ACHIEVABLE_BW_FRAC, "source": "inferred",
            "basis": "%s HBM %s x %.2f [inferred]" % (entry["name"], spec["kind"], SPEC_ACHIEVABLE_BW_FRAC)}


def peak_flops(entry: Dict[str, Any], dtype: Optional[str] = "bf16") -> Optional[Dict[str, Any]]:
    dt = norm_dtype(dtype) or "bf16"
    pk = entry.get("peak_flops", {}).get(dt)
    if pk is None:
        return None
    return {"value": pk["value"], "source": pk["kind"], "basis": pk["source"], "dtype": dt}


def empty_kernel_us(entry: Optional[Dict[str, Any]]) -> Optional[float]:
    if not entry:
        return None
    v = (entry.get("calibration") or {}).get("empty_kernel_us")
    return float(v) if v else None
