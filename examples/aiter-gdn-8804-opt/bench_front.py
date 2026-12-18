"""DrDoom bench for aiter PR #8804 (GDN prefill front, gfx942): one bench for both arms.

Usage: bench_front.py <aiter worktree>
The arm that has ``aiter.ops.flydsl.gdn_prefill`` times the fused front kernel; the arm
without it (the PR's base) times the path it replaces: HIP causal_conv1d_split_qkv on the
channel-last in_proj view + l2norm_fwd on q and on k. Same shapes, metadata, cold-cache
method and median-of-device-time as the PR reproducer; warm-up mirrors the timed loop.
Env: FRONT_EVICT=flush+gemm|flush|none, FRONT_CASES=comma list, FRONT_PADS=pad MB per placement (median over placements), FRONT_N (default 30), FRONT_WARM (default 10),
FRONT_REF=1 also times the HIP path in the candidate process (DD_REF).
"""
import glob
import itertools
import os
import sys

wt = os.path.abspath(sys.argv[1])
here = os.path.dirname(os.path.abspath(__file__))
for so in glob.glob("/opt/aiter/aiter/jit/*.so") + glob.glob(os.path.join(here, "*.so")):
    dst = os.path.join(wt, "aiter", "jit", os.path.basename(so))
    if not os.path.lexists(dst):
        os.symlink(so, dst)
sys.path.insert(0, wt)

import contextlib  # noqa: E402
import io  # noqa: E402

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import aiter  # noqa: F401,E402
    from aiter.ops.causal_conv1d_fwd_split_qkv import causal_conv1d_split_qkv_hip_fn  # noqa: E402
    from aiter.ops.prefill_batch_metadata import build_causal_conv_prefill_metadata  # noqa: E402
    from aiter.ops.triton._triton_kernels.gated_delta_net.utils.l2norm import l2norm_fwd  # noqa: E402
    try:
        from aiter.ops.flydsl.gdn_prefill import flydsl_gdn_prefill_front  # noqa: E402
    except ImportError:
        flydsl_gdn_prefill_front = None
assert aiter.__file__.startswith(wt), aiter.__file__

D, dev = 128, "cuda"
N = int(os.environ.get("FRONT_N", "30"))
WARM = int(os.environ.get("FRONT_WARM", "10"))
REF = os.environ.get("FRONT_REF", "0") == "1" and flydsl_gdn_prefill_front is not None
CASES = {
    "tp2_1x12000": (2, [12000]),
    "tp2_12000+4384": (2, [12000, 4384]),
    "tp2_8x1000": (2, [1000] * 8),
    "tp2_8192+63x128": (2, [8192] + [128] * 63),
    "tp2_12000+64x1": (2, [12000] + [1] * 64),
    "tp2_12000+300x1": (2, [12000] + [1] * 300),
    "tp1_1x12000": (1, [12000]),
    "tp1_8192+63x128": (1, [8192] + [128] * 63),
}
sel = [c for c in os.environ.get("FRONT_CASES", ",".join(CASES)).split(",") if c]
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
# A memset-only evictor makes the SMU drop the GFX clock to ~1.1 GHz (memory-bound activity),
# at random with hysteresis; a GEMM after the evictor (as in_proj precedes this op in the
# model) keeps the clock at ~1.7 GHz. EVICT=flush reproduces the PR reproducer's method.
EVICT = os.environ.get("FRONT_EVICT", "flush+gemm")
_A = torch.randn(4096, 4096, device=dev).to(torch.bfloat16)
_B = torch.randn(4096, 4096, device=dev).to(torch.bfloat16)


def pre():
    if EVICT in ("flush", "flush+gemm"):
        flush.zero_()
    if EVICT == "flush+gemm":
        torch.mm(_A, _B)
    torch.cuda._sleep(20000)


KEYS = ("gdn_prefill_front", "conv1d_split", "l2norm")


def kernel_us(fn, reset):
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(WARM):
            reset()
            pre()
            fn()
        torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(N):
            pre()
            fn()
        torch.cuda.synchronize()
    t = {}
    spin = []
    for e in p.events():
        if e.device_type.name != "CUDA":
            continue
        if any(k in e.name for k in KEYS):
            t.setdefault(e.name, []).append(e.device_time)
        elif "spin" in e.name:
            spin.append(e.device_time)
    spin.sort()
    global last_mhz
    last_mhz = 20000 / spin[len(spin) // 2] if spin else 0.0
    return sum(sorted(v)[len(v) // 2] * len(v) / N for v in t.values()), sorted(t)


PADS_MB = [int(x) for x in os.environ.get("FRONT_PADS", "0,8,21").split(",")]
last_mhz = 0.0


def run_once(tp, lens, impl, pad):
    """Fresh inputs after a pad allocation of ``pad`` MB (moves every buffer's placement)."""
    H, HV = 16 // tp, 48 // tp
    C = (2 * H + HV) * D
    T, NS = sum(lens), len(lens)
    padbuf = torch.empty(pad << 20, dtype=torch.uint8, device=dev)

    def g(*s):
        return torch.randn(*s, dtype=torch.float32, device=dev).to(torch.bfloat16)

    qkvz, w, cs0 = g(T, C + HV * D), g(C, 4) * 0.5, g(NS + 2, C, 3)
    cu = torch.tensor([0] + list(itertools.accumulate(lens)), dtype=torch.int32, device=dev)
    idx = torch.arange(1, NS + 1, dtype=torch.int32, device=dev)
    hi = torch.arange(NS, device=dev) % 2 == 1
    cs = cs0.clone()

    def reset():
        cs.copy_(cs0)

    md = build_causal_conv_prefill_metadata(lens, query_start_loc=cu, block_sizes=(8, 16, 32, 64, 128))

    def hip_path():
        q, k, v = causal_conv1d_split_qkv_hip_fn(
            x=qkvz[:, :C].t(), weight=w, bias=None, conv_states=cs, query_start_loc=cu,
            k_dim=H * D, v_dim=HV * D, cache_indices=idx, has_initial_state=hi, activation="silu",
            metadata=md)
        return l2norm_fwd(q.view(1, T, H, D)), l2norm_fwd(k.view(1, T, H, D)), v

    def front():
        return flydsl_gdn_prefill_front(qkvz, w, cs, idx, hi, cu, H, HV, md, qkvz_layout="flat")

    us, names = kernel_us(front if impl == "front" else hip_path, reset)
    del padbuf, qkvz, cs, cs0
    return us, names, last_mhz


impl = "front" if flydsl_gdn_prefill_front is not None else "hip"
torch.manual_seed(0)
# the first placement of a process is often slow for both paths: discard one
run_once(*CASES[sel[0]], impl, 0)
for case in sel:
    tp, lens = CASES[case]
    res = [run_once(tp, lens, impl, pad) for pad in PADS_MB]
    vals = sorted(r[0] for r in res)
    med = vals[len(vals) // 2]
    print("DD_METRIC case=%s metric=latency_us value=%.3f unit=us" % (case, med), flush=True)
    print("DD_INFO key=%s.placements value=\"%s\"" % (case, " ".join("%.1f@%.0fMHz" % (r[0], r[2]) for r in res)),
          flush=True)
    print("DD_ENGAGE case=%s path=%s" % (case, "+".join(n.split("(")[0].replace(" ", "_")[:60] for n in res[0][1])),
          flush=True)
    if REF:
        rv = sorted(run_once(tp, lens, "hip", pad)[0] for pad in PADS_MB)
        print("DD_REF case=%s impl=hip_split+l2norm value=%.3f" % (case, rv[len(rv) // 2]), flush=True)
    torch.cuda.empty_cache()


def _isa_fingerprint():
    """ISA of the front kernels this process ran (engagement evidence for in-kernel
    changes that keep the kernel name): one ``ISA kernel=...`` line per kernel."""
    if flydsl_gdn_prefill_front is None:
        return
    import aiter.ops.flydsl.gdn_prefill as gp

    sys.path.insert(0, here)
    import isa_stats

    dev = torch.cuda.current_device()
    seen = {}
    for tp in sorted({c[0] for c in CASES.values()}):
        for args in ((True, False), (True, True), (True,)):
            try:
                exe = gp._launcher(dev, 16 // tp, 48 // tp, *args)
            except TypeError:
                continue
            art = getattr(getattr(exe, "_cf", None), "_keepalive", None)
            if art is None:
                continue
            for elf in isa_stats.elves(art._ir_text.encode()):
                seen.update(isa_stats.stats(elf))
    for name, st in sorted(seen.items()):
        if "gdn_prefill_front" in name:
            print("ISA kernel=%s %s" % (name, " ".join("%s=%s" % kv for kv in sorted(st.items()))), flush=True)


_isa_fingerprint()
