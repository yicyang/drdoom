"""Torch-based micro-benchmarks for hw calibration. Optional dependency; degrades when missing.

Measures: device copy bandwidth (read+write bytes), bf16 GEMM throughput, and the
back-to-back duration of a 1-element kernel (dispatch floor per kernel).
Keep runs short: the machine is shared. Callers must hold a GPU lease.
"""
from __future__ import annotations

from typing import Any, Dict


def _timed(torch: Any, fn: Any, iters: int) -> float:
    """Average milliseconds per iteration measured with device events."""
    fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _copy_bw(torch: Any, dev: Any, nbytes: int, iters: int) -> float:
    """Device-to-device copy; counts read + write bytes."""
    a = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    b = torch.empty_like(a)
    ms = _timed(torch, lambda: b.copy_(a), iters)
    return 2.0 * nbytes / (ms / 1000.0)


def _gemm_flops(torch: Any, dev: Any, n: int, iters: int) -> float:
    x = torch.randn(n, n, dtype=torch.bfloat16, device=dev)
    y = torch.randn(n, n, dtype=torch.bfloat16, device=dev)
    ms = _timed(torch, lambda: torch.matmul(x, y), iters)
    return 2.0 * n * n * n / (ms / 1000.0)


def run(device_index: int = 0, quick: bool = True) -> Dict[str, Any]:
    out: Dict[str, Any] = {"ok": False, "source": "measured", "device_index": device_index, "quick": quick}
    try:
        import torch  # type: ignore
    except Exception as ex:  # ImportError or a broken install
        out["reason"] = "torch not importable: %s" % ex
        return out
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() <= device_index:
            out["reason"] = "no GPU visible to torch (device %d)" % device_index
            return out
        dev = torch.device("cuda", device_index)
        torch.cuda.set_device(dev)
        props = torch.cuda.get_device_properties(dev)
        out["device_name"] = getattr(props, "name", "")
        out["gfx"] = getattr(props, "gcnArchName", "")
        out["cu"] = getattr(props, "multi_processor_count", None)

        tiny = torch.zeros(1, device=dev)
        n_launch = 2000 if quick else 20000
        ms = _timed(torch, lambda: tiny.add_(1.0), n_launch)
        out["empty_kernel_us"] = ms * 1000.0

        out["copy_bw_Bps"] = _copy_bw(torch, dev, (256 if quick else 1024) << 20, 10 if quick else 50)
        n = 4096 if quick else 8192
        out["bf16_gemm_flops"] = _gemm_flops(torch, dev, n, 10 if quick else 50)
        out["gemm_n"] = n
        torch.cuda.empty_cache()
        out["ok"] = True
    except Exception as ex:  # any runtime failure degrades to a reason
        out["reason"] = "%s: %s" % (type(ex).__name__, ex)
    return out
