"""Machine-state telemetry and contamination rules for a shared multi-GPU host.

Facts verified on the dev box (MI308X, ROCm 7.14, inside a container):
- ``amd-smi process --json`` lists processes of *other* containers (host PIDs, name "N/A"),
  and every process appears on every GPU with ~2 MB VRAM, so occupancy must be judged by
  VRAM / utilization thresholds, never by PID identity.
- ``amd-smi metric -u -c -p -m --json`` takes ~0.4 s, a full ``metric --json`` ~1.2 s.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
from typing import Any, Callable, Dict, List, Optional

from drdoom import util
from drdoom.ledger import config

SIG_VRAM_BYTES = 256 << 20  # a process "uses" a GPU only above this VRAM footprint


def _num(x: Any) -> Optional[float]:
    if isinstance(x, dict):
        x = x.get("value")
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _run_json(cmd: List[str], timeout: float = 30) -> Any:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout)
    except ValueError:
        return None


def _amdsmi_cmd() -> List[str]:
    return shlex.split(str(config.load().get("amdsmi_cmd") or "amd-smi"))


def host_stats() -> Dict[str, Any]:
    out: Dict[str, Any] = {"ncpu": os.cpu_count() or 1}
    try:
        out["load1"] = os.getloadavg()[0]
    except OSError:
        out["load1"] = None
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for ln in f:
                k, v = ln.split(":", 1)
                info[k] = float(v.strip().split()[0])
        out["mem_avail_frac"] = info.get("MemAvailable", 0) / max(info.get("MemTotal", 1), 1)
    except OSError:
        out["mem_avail_frac"] = None
    return out


def parse_amdsmi(metric: Any, procs: Any, listing: Any) -> List[Dict[str, Any]]:
    gl = metric.get("gpu_data") if isinstance(metric, dict) else metric
    gpus: Dict[int, Dict[str, Any]] = {}
    for g in gl or []:
        idx = int(g.get("gpu"))
        usage = g.get("usage") or {}
        clock = g.get("clock") or {}
        gfx_clk = None
        if isinstance(clock.get("gfx_0"), dict):
            gfx_clk = _num((clock["gfx_0"] or {}).get("clk"))
        mem = g.get("mem_usage") or {}
        used = _num(mem.get("used_vram"))
        gpus[idx] = {
            "index": idx,
            "util": _num(usage.get("gfx_activity")),
            "vram_gb": (used / 1024.0) if used is not None else None,
            "gfx_mhz": gfx_clk,
            "power_w": _num((g.get("power") or {}).get("socket_power")),
            "pids": [],
            "bdf": None,
            "uuid": None,
        }
    for q in procs or []:
        idx = int(q.get("gpu", -1))
        if idx not in gpus:
            continue
        for p in q.get("process_list") or []:
            pi = p.get("process_info") if isinstance(p, dict) else None
            if not isinstance(pi, dict):
                continue
            vram = _num((pi.get("memory_usage") or {}).get("vram_mem")) or 0
            if vram >= SIG_VRAM_BYTES:
                gpus[idx]["pids"].append({"pid": pi.get("pid"), "vram_gb": round(vram / 2 ** 30, 2)})
    for l in listing or []:
        idx = int(l.get("gpu", -1))
        if idx in gpus:
            gpus[idx]["bdf"] = l.get("bdf")
            gpus[idx]["uuid"] = l.get("uuid")
    return [gpus[k] for k in sorted(gpus)]


def snapshot(with_procs: bool = True) -> Dict[str, Any]:
    base = _amdsmi_cmd()
    metric = _run_json(base + ["metric", "-u", "-c", "-p", "-m", "--json"])
    if metric is None:
        metric = _run_json(base + ["metric", "--json"])
    if metric is None:
        return {"source": "unknown", "ok": False, "gpus": [], "host": host_stats(), "t": util.now_ts()}
    procs = _run_json(base + ["process", "--json"]) if with_procs else []
    listing = _identity_cache(base)
    return {"source": "amd-smi", "ok": True, "gpus": parse_amdsmi(metric, procs, listing),
            "host": host_stats(), "t": util.now_ts()}


_ID_CACHE: Dict[str, Any] = {}


def _identity_cache(base: List[str]) -> Any:
    key = " ".join(base)
    if key not in _ID_CACHE:
        _ID_CACHE[key] = _run_json(base + ["list", "--json"]) or []
    return _ID_CACHE[key]


def physical_ids(indices: List[int], snap: Optional[Dict[str, Any]] = None) -> List[str]:
    """Map visible indices to physical identities (BDF, else UUID, else index)."""
    snap = snap or snapshot(with_procs=False)
    by = {g["index"]: g for g in snap.get("gpus", [])}
    out = []
    for i in indices:
        g = by.get(i) or {}
        out.append(g.get("bdf") or g.get("uuid") or "gpu%d" % i)
    return out


def gpu_busy(g: Dict[str, Any], max_use: float, max_vram_gb: float) -> List[str]:
    reasons = []
    if g.get("util") is None:
        reasons.append("util unknown")
    elif g["util"] > max_use:
        reasons.append("util %.0f%% > %s%%" % (g["util"], max_use))
    if g.get("vram_gb") is not None and g["vram_gb"] > max_vram_gb:
        reasons.append("vram %.1f GB > %s GB" % (g["vram_gb"], max_vram_gb))
    # Per-process VRAM from amd-smi is unreliable across containers (observed per-process values
    # larger than the device total), so process lists are informational only.
    return reasons


def idle_check(indices: List[int], gpu_cfg: Dict[str, Any], snap: Optional[Dict[str, Any]] = None
               ) -> Dict[str, Any]:
    snap = snap or snapshot()
    if not snap.get("ok"):
        return {"ok": False, "unknown": True, "reasons": {"*": ["telemetry unknown"]}}
    by = {g["index"]: g for g in snap["gpus"]}
    reasons = {}
    for i in indices:
        g = by.get(i)
        if g is None:
            reasons[i] = ["gpu not found"]
            continue
        r = gpu_busy(g, gpu_cfg.get("max_use", 5), gpu_cfg.get("max_vram_gb", 20))
        if r:
            reasons[i] = r
    return {"ok": not reasons, "unknown": False, "reasons": reasons}


def pick_idle(count: int, gpu_cfg: Dict[str, Any], exclude: Optional[List[int]] = None,
              snap: Optional[Dict[str, Any]] = None) -> List[int]:
    snap = snap or snapshot()
    if not snap.get("ok"):
        return []
    free = [g["index"] for g in snap["gpus"]
            if g["index"] not in (exclude or [])
            and not gpu_busy(g, gpu_cfg.get("max_use", 5), gpu_cfg.get("max_vram_gb", 20))]
    return free[:count] if len(free) >= count else []


class Sampler:
    """Background telemetry sampler for the timed window of one unit."""

    def __init__(self, path: str, interval_s: float = 2.0,
                 snap_fn: Callable[[], Dict[str, Any]] = None):
        self.path = path
        self.interval = interval_s
        self.snap_fn = snap_fn or (lambda: snapshot(with_procs=False))
        self.samples: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None

    def start(self) -> "Sampler":
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(self.snap_fn())
            except Exception as e:  # telemetry must never break a measurement
                self.samples.append({"ok": False, "error": str(e), "t": util.now_ts()})
            self._stop.wait(self.interval)

    def stop(self) -> List[Dict[str, Any]]:
        self._stop.set()
        if self._th:
            self._th.join(timeout=30)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            for s in self.samples:
                f.write(json.dumps(s) + "\n")
        return self.samples


BUSY_UTIL = 50.0  # clock comparisons only use samples where the GPU is actually busy


def contamination(samples: List[Dict[str, Any]], leased: List[int], neighbors: List[int],
                  gpu_cfg: Dict[str, Any], ref_clock_mhz: Optional[Dict[int, float]] = None,
                  frac: float = 0.10, clock_frac: float = 0.20) -> List[str]:
    """Return void reasons (empty list = clean). Thresholds are [inferred], see prompt v2 §6.5."""
    reasons: List[str] = []
    good = [s for s in samples if s.get("ok")]
    if not samples or not good:
        return ["telemetry_unknown"]
    n = len(good)
    if ref_clock_mhz:
        for i in leased:
            ref = ref_clock_mhz.get(i)
            if not ref:
                continue
            busy = [g for s in good for g in s["gpus"] if g["index"] == i and g.get("gfx_mhz")
                    and (g.get("util") or 0) >= BUSY_UTIL]
            low = sum(1 for g in busy if g["gfx_mhz"] < 0.9 * ref)
            if busy and low > clock_frac * len(busy):
                reasons.append("clock_low gpu%d (%d/%d busy samples < 90%% of freeze median)" % (i, low, len(busy)))
    for i in neighbors:
        busy = 0
        for s in good:
            g = next((x for x in s["gpus"] if x["index"] == i), None)
            if g and (g.get("util") or 0) > gpu_cfg.get("max_use", 5):
                busy += 1
        if busy > frac * n:
            reasons.append("neighbor_load gpu%d (%d/%d samples busy)" % (i, busy, n))
    hot = sum(1 for s in good if (s["host"].get("load1") or 0) > 0.8 * s["host"].get("ncpu", 1))
    if hot > frac * n:
        reasons.append("host_load (%d/%d samples load1 > 0.8*ncpu)" % (hot, n))
    lowmem = sum(1 for s in good if s["host"].get("mem_avail_frac") is not None
                 and s["host"]["mem_avail_frac"] < 0.10)
    if lowmem > frac * n:
        reasons.append("host_mem (%d/%d samples < 10%% available)" % (lowmem, n))
    return reasons


def clock_reference(samples: List[Dict[str, Any]], leased: List[int]) -> Dict[int, float]:
    out = {}
    for i in leased:
        vals = [g["gfx_mhz"] for s in samples if s.get("ok") for g in s["gpus"]
                if g["index"] == i and g.get("gfx_mhz") and (g.get("util") or 0) >= BUSY_UTIL]
        if vals:
            out[i] = util.median(vals)
    return out
