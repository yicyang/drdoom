"""DrDoom bench for aiter PR #8792 (fused GDN decode / MTP verify, gfx942).

Usage: bench_gdn.py <aiter worktree>
Prints one DD_METRIC per case (median device time of the fused kernel, us; cold L2/MALL
like the PR reproducer) and DD_ENGAGE with the kernel name the profiler saw.
Env: GDN_CASES=comma list (default: all), GDN_N=calls per case, GDN_WARM=warm-up calls, GDN_REF=1 also times the
pre-PR two-kernel path (DD_REF), COLD=0 for hot cache.
"""
import glob
import os
import sys

wt = os.path.abspath(sys.argv[1])
for so in glob.glob("/opt/aiter/aiter/jit/*.so"):
    dst = os.path.join(wt, "aiter", "jit", os.path.basename(so))
    if not os.path.lexists(dst):
        os.symlink(so, dst)
sys.path.insert(0, wt)

import contextlib  # noqa: E402
import io  # noqa: E402

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    import aiter  # noqa: F401,E402
    from aiter.ops.flydsl.gdn_decode import (  # noqa: E402
        fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl as fdec,
    )
    from aiter.ops.flydsl.gdn_decode import (
        fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl as fver,
    )
assert aiter.__file__.startswith(wt), aiter.__file__

D, T, dev = 128, 4, "cuda"
N = int(os.environ.get("GDN_N", "100"))
WARM = int(os.environ.get("GDN_WARM", "30"))
COLD = os.environ.get("COLD", "1") == "1"
REF = os.environ.get("GDN_REF", "0") == "1"
ALL = [f"{m}_tp{tp}_b{b}" for m in ("dec", "ver") for tp in (2, 4) for b in (8, 12, 32)]
CASES = [c for c in os.environ.get("GDN_CASES", ",".join(ALL)).split(",") if c]
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
torch.manual_seed(0)


def g(*s):
    return torch.randn(*s, dtype=torch.float32, device=dev).to(torch.bfloat16)


def kernel_us(fn, keys):
    # warm-up mirrors the timed loop so the GPU clock has ramped before the profiler starts
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(WARM):
            if COLD:
                flush.zero_()
            torch.cuda._sleep(10000)
            fn()
        torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(N):
            if COLD:
                flush.zero_()
            torch.cuda._sleep(10000)
            fn()
        torch.cuda.synchronize()
    t = {}
    for e in p.events():
        if e.device_type.name == "CUDA" and any(k in e.name for k in keys):
            t.setdefault(e.name, []).append(e.device_time)
    return sum(sorted(v)[len(v) // 2] for v in t.values()), sorted(t)


for case in CASES:
    mode, tp, b = case.split("_")
    tp, B = int(tp[2:]), int(b[1:])
    H, HV = 16 // tp, 48 // tp
    C = 2 * H * D + HV * D
    w, A, dt = g(C, 4) * 0.5, torch.rand(HV, device=dev), g(HV)
    idx = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
    st, cs = torch.randn(64, HV, D, D, device=dev) * 0.1, g(64, C, 3)
    if mode == "dec":
        qkvz, ba = g(B, C + HV * D), g(B, 2 * HV)
        out = torch.empty(B, 1, HV, D, dtype=torch.bfloat16, device=dev)
        z = torch.empty(B, HV, D, dtype=torch.bfloat16, device=dev)

        def after():
            fdec(qkvz, ba, cs, w, A, dt, st, out, idx, H, z_out=z, qkvz_layout="flat")

        mixed = qkvz[:, :C].contiguous()
        a = ba[:, HV:].reshape(B, 1, HV).contiguous()
        bb = ba[:, :HV].reshape(B, 1, HV).contiguous()

        def before():
            from aiter.ops.flydsl.causal_conv1d_update_kernels import causal_conv1d_update_sglang_flydsl as conv
            from aiter.ops.flydsl.linear_attention_kernels import flydsl_gdr_decode
            q, k, v = conv(mixed, cs, w, None, "silu", conv_state_indices=idx).split([H * D, H * D, HV * D], -1)
            flydsl_gdr_decode(q.view(B, 1, H, D), k.view(B, 1, H, D), v.view(B, 1, HV, D), a, bb, dt, A, idx, st,
                              out, True, False)
    else:
        qkvz, ba = g(B * T, C + HV * D), g(B * T, 2 * HV)
        rows = torch.arange(B, dtype=torch.int32, device=dev)
        ist = torch.zeros(B, T, HV, D, D, device=dev)
        win = torch.zeros(B, T, C, 3, dtype=torch.bfloat16, device=dev)
        out = torch.empty(B * T, HV, D, dtype=torch.bfloat16, device=dev)
        z = torch.empty(B * T, HV, D, dtype=torch.bfloat16, device=dev)

        def after():
            fver(qkvz, ba, cs, w, A, dt, st, out, idx, ist, rows, win, H, T, z, qkvz_layout="flat")

        mixed = qkvz[:, :C].contiguous().view(B, T, C)
        a = ba[:, HV:].contiguous().view(B, T, HV)
        bb = ba[:, :HV].contiguous().view(B, T, HV)

        def before():
            from aiter.ops.flydsl.causal_conv1d_update_kernels import causal_conv1d_update_sglang_flydsl as conv
            from aiter.ops.flydsl.linear_attention_kernels import flydsl_gdr_mtp_sglang
            m = conv(mixed.transpose(1, 2), cs, w, None, "silu", conv_state_indices=idx,
                     intermediate_conv_window=win, intermediate_state_indices=rows)
            q, k, v = m.transpose(1, 2).split([H * D, H * D, HV * D], -1)
            flydsl_gdr_mtp_sglang(q.reshape(B, T, H, D), k.reshape(B, T, H, D), v.reshape(B, T, HV, D), a, bb, dt,
                                  A, st, out.view(B, T, HV, D), idx, ist, rows, disable_state_update=True,
                                  use_qk_l2norm=True)

    us, names = kernel_us(after, ("gdn_",))
    print("DD_METRIC case=%s metric=latency_us value=%.3f unit=us" % (case, us), flush=True)
    print("DD_ENGAGE case=%s path=%s" % (case, "+".join(names)), flush=True)
    if REF:
        rus, _ = kernel_us(before, ("gdr_", "update_kernel"))
        print("DD_REF case=%s impl=two_kernel value=%.3f" % (case, rus), flush=True)
    del st, cs
    torch.cuda.empty_cache()
