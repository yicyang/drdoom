"""GPU leases: flock per physical GPU, all-or-nothing for multi-GPU jobs, machine-exclusive mode.

Timing jobs hold an exclusive lock per GPU; correctness jobs a shared one. Every job also
holds the machine lock shared, so a machine-exclusive job (PMC/ATT) waits for all of them.
Locks only coordinate doom processes; foreign tenants are detected by machine.idle_check.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional

from drdoom import util
from drdoom.lab import machine
from drdoom.ledger import config
from drdoom.ledger.core import Refused


def _lock_dir() -> str:
    return config.lease_dir()


def _key(phys: str) -> str:
    return util.slug(phys.replace(":", "_"), 64)


def tainted() -> Dict[str, Any]:
    return util.read_json(os.path.join(_lock_dir(), "tainted.json"), {}) or {}


def set_tainted(phys: str, reason: Optional[str]) -> None:
    path = os.path.join(_lock_dir(), "tainted.json")
    with util.file_lock(path + ".lock"):
        t = util.read_json(path, {}) or {}
        if reason:
            t[phys] = {"reason": reason, "since": util.now_iso()}
        else:
            t.pop(phys, None)
        util.write_json(path, t)


class Lease:
    def __init__(self) -> None:
        self.indices: List[int] = []
        self.phys: List[str] = []
        self.fds: List[int] = []
        self.mode = "none"
        self.machine_exclusive = False
        self.waited_s = 0.0
        self.telemetry_ok = True

    def env(self, var: str = "HIP_VISIBLE_DEVICES") -> Dict[str, str]:
        if not self.indices:
            return {}
        v = ",".join(str(i) for i in self.indices)
        return {var: v, "CUDA_VISIBLE_DEVICES": v} if var == "HIP_VISIBLE_DEVICES" else {var: v}

    def release(self) -> None:
        for fd in self.fds:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            except OSError:
                pass
        self.fds = []
        for p in self.phys:
            info = os.path.join(_lock_dir(), "gpu-%s.json" % _key(p))
            try:
                d = util.read_json(info, {}) or {}
                d.pop(str(os.getpid()), None)
                util.write_json(info, d)
            except OSError:
                pass

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()

    def to_dict(self) -> Dict[str, Any]:
        return {"indices": self.indices, "phys": self.phys, "mode": self.mode,
                "machine_exclusive": self.machine_exclusive, "waited_s": round(self.waited_s, 1),
                "telemetry_ok": self.telemetry_ok}


def _try_lock(path: str, exclusive: bool) -> Optional[int]:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        return None


def acquire(count: int, exclusive: bool = True, machine_exclusive: bool = False,
            gpus: Optional[List[int]] = None, gpu_cfg: Optional[Dict[str, Any]] = None,
            wait_s: Optional[float] = None, owner: str = "",
            snap_fn: Optional[Callable[[], Dict[str, Any]]] = None,
            poll_s: float = 5.0, on_wait: Optional[Callable[[str], None]] = None) -> Lease:
    """Acquire ``count`` GPUs (or the explicit ``gpus``). Raises Refused after ``wait_s``."""
    gpu_cfg = gpu_cfg or {}
    wait_s = gpu_cfg.get("wait_s", 3600) if wait_s is None else wait_s
    snap_fn = snap_fn or machine.snapshot
    d = _lock_dir()
    lease = Lease()
    lease.machine_exclusive = machine_exclusive
    lease.mode = "exclusive" if exclusive else "shared"
    t0 = time.time()
    last_reason = ""
    while True:
        mfd = _try_lock(os.path.join(d, "machine.lock"), machine_exclusive)
        if mfd is not None:
            chosen: List[int] = []
            snap = snap_fn() if (count or gpus) else {"ok": True, "gpus": []}
            lease.telemetry_ok = bool(snap.get("ok"))
            taint = tainted()
            if gpus:
                chosen = list(gpus)
                if snap.get("ok") and exclusive:
                    chk = machine.idle_check(chosen, gpu_cfg, snap)
                    if not chk["ok"]:
                        last_reason = "busy: %s" % chk["reasons"]
                        chosen = []
            elif count:
                if snap.get("ok"):
                    cands = [g["index"] for g in snap["gpus"]
                             if not exclusive or not machine.gpu_busy(g, gpu_cfg.get("max_use", 5),
                                                                      gpu_cfg.get("max_vram_gb", 20))]
                    chosen = cands
                    if len(chosen) < count:
                        last_reason = "only %d idle GPU(s), need %d" % (len(chosen), count)
                        chosen = []
                else:
                    last_reason = "telemetry unknown and no explicit gpus"
            if chosen or not (count or gpus):
                phys = machine.physical_ids(chosen, snap) if chosen else []
                fds: List[int] = []
                ok_idx: List[int] = []
                ok_phys: List[str] = []
                for i, p in sorted(zip(chosen, phys), key=lambda x: x[1]):
                    if p in taint:
                        continue
                    fd = _try_lock(os.path.join(d, "gpu-%s.lock" % _key(p)), exclusive)
                    if fd is None:
                        continue
                    fds.append(fd)
                    ok_idx.append(i)
                    ok_phys.append(p)
                    if len(ok_idx) == (len(gpus) if gpus else count):
                        break
                need = len(gpus) if gpus else count
                if len(ok_idx) == need:
                    lease.fds = [mfd] + fds
                    order = sorted(range(len(ok_idx)), key=lambda k: ok_idx[k])
                    lease.indices = [ok_idx[k] for k in order]
                    lease.phys = [ok_phys[k] for k in order]
                    lease.waited_s = time.time() - t0
                    for p in lease.phys:
                        info = os.path.join(d, "gpu-%s.json" % _key(p))
                        cur = util.read_json(info, {}) or {}
                        cur[str(os.getpid())] = {"owner": owner, "mode": lease.mode, "since": util.now_iso()}
                        util.write_json(info, cur)
                    return lease
                for fd in fds:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    os.close(fd)
                last_reason = last_reason or "GPU lock held by another doom job"
            fcntl.flock(mfd, fcntl.LOCK_UN)
            os.close(mfd)
        else:
            last_reason = "machine lock held (machine-exclusive job running or requested)"
        if time.time() - t0 >= wait_s:
            raise Refused("gpu lease not available after %.0fs: %s" % (time.time() - t0, last_reason),
                          detail={"reason": last_reason})
        if on_wait:
            on_wait(last_reason)
        time.sleep(poll_s)


def status() -> Dict[str, Any]:
    d = _lock_dir()
    out: Dict[str, Any] = {"locks": {}, "tainted": tainted()}
    for fn in sorted(os.listdir(d)):
        if fn.startswith("gpu-") and fn.endswith(".json"):
            holders = util.read_json(os.path.join(d, fn), {}) or {}
            alive = {pid: h for pid, h in holders.items() if _alive(int(pid))}
            out["locks"][fn[4:-5]] = alive
    return out


def release_stale() -> List[str]:
    """Drop holder records of dead processes (flock itself is released by the kernel)."""
    d = _lock_dir()
    dropped = []
    for fn in os.listdir(d):
        if fn.startswith("gpu-") and fn.endswith(".json"):
            p = os.path.join(d, fn)
            holders = util.read_json(p, {}) or {}
            keep = {pid: h for pid, h in holders.items() if _alive(int(pid))}
            if keep != holders:
                dropped.extend("%s:%s" % (fn, pid) for pid in holders if pid not in keep)
                util.write_json(p, keep)
    return dropped


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def dump(obj: Any) -> str:
    return json.dumps(obj, indent=2)
