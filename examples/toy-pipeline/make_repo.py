#!/usr/bin/env python3
"""Create a CPU-only toy "model pipeline" git repository for the DrDoom two-level demo.

One decode step (virtual microseconds, deterministic per DRDOOM_SEED):
  launch overhead (n_kernels x per-launch cost; graph mode makes it cheap)
  + rmsnorm kernel (cost = counted ops, see kernel.py)
  + gemm (fixed)
  + exposed all-reduce (hidden behind the gemm when OVERLAP == "chunk")
  side branch kernel_b runs on a second stream in parallel with the all-reduce: making it faster
  does NOT shorten the step (the negative example for "isolated speedup != end-to-end gain").
Usage: make_repo.py <path>
"""
import os
import subprocess
import sys

KERNEL = '''"""rmsnorm with an operation counter (cost model)."""
import os

OPS = [0]
DEFAULT_IMPL = "naive"


def rmsnorm(x, impl=None):
    impl = impl or os.environ.get("PIPE_RMS_IMPL", DEFAULT_IMPL)
    if impl == "fast":
        s = sum(v * v for v in x)
        OPS[0] += 2 * len(x)
        inv = 1.0 / ((s / len(x)) ** 0.5 + 1e-6)
        return [v * inv for v in x]
    s = 0.0
    for v in x:
        s += v * v
        OPS[0] += 3
    m = (s / len(x)) ** 0.5 + 1e-6
    out = []
    for v in x:
        out.append(v / m)
        OPS[0] += 2
    return out
'''

KERNEL_B = '''"""Side-branch kernel (runs on stream 2, overlapped with the all-reduce)."""
DEFAULT_IMPL = "naive"


def cost_us(impl=None):
    return 40.0 if (impl or DEFAULT_IMPL) == "fast" else 80.0
'''

MODEL = '''"""Toy decode step model shared by bench.py, profile.py and parity.py."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel  # noqa: E402
import kernel_b  # noqa: E402

OVERLAP = "none"
N_KERNELS = 80
HIDDEN = 2048


def config():
    graph = os.environ.get("PIPE_GRAPH", "0") == "1"
    return {"graph": graph, "overlap": OVERLAP}


def step(seed=1):
    cfg = config()
    rng = random.Random(seed * 104729 + sum(map(ord, os.environ.get("DRDOOM_ARM", ""))))
    j = lambda: 1.0 + rng.uniform(-0.003, 0.003)
    x = [((i * 37) % 101) / 50.0 - 1.0 for i in range(HIDDEN)]
    kernel.OPS[0] = 0
    y = kernel.rmsnorm(x)
    rms_us = kernel.OPS[0] * 0.02 * j()
    gemm_us = 300.0 * j()
    ar_us = 250.0 * j()
    kb_us = kernel_b.cost_us() * j()
    launch_us = N_KERNELS * (0.5 if cfg["graph"] else 3.0)
    if cfg["overlap"] == "chunk":
        exposed = max(0.0, ar_us - 0.8 * gemm_us) + 12.0  # fork/join cost measured in-layer
    else:
        exposed = ar_us
    # kernel_b runs in parallel with the all-reduce, so it only matters if it is the longer one
    exposed = max(exposed, kb_us if cfg["overlap"] != "chunk" else 0.0)
    total = launch_us + rms_us + gemm_us + exposed
    parts = {"launch": launch_us, "rmsnorm": rms_us, "gemm": gemm_us, "allreduce": ar_us,
             "kernel_b": kb_us, "exposed": exposed}
    return total, parts, sum(y)
'''

BENCH = '''"""Step bench: DD_METRIC lines plus engagement evidence lines."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel  # noqa: E402
import kernel_b  # noqa: E402
import model  # noqa: E402

seed = int(os.environ.get("DRDOOM_SEED", "1"))
cfg = model.config()
print("[pipe] graph=%s overlap=%s rms=%s kb=%s" % ("on" if cfg["graph"] else "off", cfg["overlap"],
      os.environ.get("PIPE_RMS_IMPL", kernel.DEFAULT_IMPL), kernel_b.DEFAULT_IMPL))
for s in range(3):
    total, parts, _ = model.step(seed * 10 + s)
    print("DD_METRIC case=decode metric=step_us value=%.4f unit=us sample=%d" % (total, s))
'''

KBENCH = '''"""Isolated kernel bench for kernel sub-tasks: DD_METRIC for rmsnorm or kernel_b."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel  # noqa: E402
import kernel_b  # noqa: E402

which = sys.argv[1] if len(sys.argv) > 1 else "rmsnorm"
rng = random.Random(int(os.environ.get("DRDOOM_SEED", "1")) * 7 + sum(map(ord, os.environ.get("DRDOOM_ARM", ""))))
if which == "rmsnorm":
    impl = os.environ.get("PIPE_RMS_IMPL", kernel.DEFAULT_IMPL)
    print("[kbench] rmsnorm impl=%s" % impl)
    for n in (2048, 8192):
        kernel.OPS[0] = 0
        kernel.rmsnorm([((i * 37) % 101) / 50.0 - 1.0 for i in range(n)])
        print("DD_METRIC case=n%d metric=latency_us value=%.4f" % (
            n, kernel.OPS[0] * 0.02 * (1 + rng.uniform(-0.003, 0.003))))
else:
    print("[kbench] kernel_b impl=%s" % kernel_b.DEFAULT_IMPL)
    print("DD_METRIC case=kb metric=latency_us value=%.4f" % (kernel_b.cost_us() * (1 + rng.uniform(-0.003, 0.003))))
'''

PARITY = '''"""Parity: candidate step output must equal the reference worktree's output (DRDOOM_REF_<REPO>)."""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
ref = next((v for k, v in os.environ.items() if k.startswith("DRDOOM_REF_")), None)
if not ref:
    print("no reference worktree")
    sys.exit(2)
code = "import sys; sys.path.insert(0, %r); import model; print(repr(model.step(1)[2]))"
out = [subprocess.run([sys.executable, "-c", code % p], capture_output=True, text=True).stdout.strip()
       for p in (here, ref)]
print("cand=%s ref=%s" % tuple(out))
sys.exit(0 if out[0] and abs(float(out[0]) - float(out[1])) < 1e-6 else 1)
'''

PROFILE = '''"""Write a synthetic Kineto-style chrome trace of 6 decode steps (3 streams) to argv[1]."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model  # noqa: E402

events = [{"ph": "M", "name": "process_name", "pid": 0, "args": {"name": "GPU 0"}}]
t = 1000.0
for s in range(6):
    total, p, _ = model.step(100 + s)
    cfg = model.config()
    launch_each = p["launch"] / model.N_KERNELS
    events.append({"ph": "X", "cat": "gpu_user_annotation", "name": "decode_step", "pid": 0, "tid": 7,
                   "ts": t, "dur": total, "args": {"device": 0, "stream": 7}})
    cur = t
    for i in range(model.N_KERNELS - 3):  # many tiny kernels separated by launch gaps
        cur += launch_each
        events.append({"ph": "X", "cat": "kernel", "name": "elementwise_%d" % (i % 5), "pid": 0, "tid": 7,
                       "ts": cur, "dur": 1.0, "args": {"device": 0, "stream": 7}})
        cur += 1.0
    events.append({"ph": "X", "cat": "kernel", "name": "rmsnorm_kernel", "pid": 0, "tid": 7, "ts": cur,
                   "dur": p["rmsnorm"], "args": {"device": 0, "stream": 7}})
    cur += p["rmsnorm"]
    g0 = cur
    events.append({"ph": "X", "cat": "kernel", "name": "Cijk_gemm_bf16", "pid": 0, "tid": 7, "ts": g0,
                   "dur": p["gemm"], "args": {"device": 0, "stream": 7}})
    ar0 = g0 + (0.2 * p["gemm"] if cfg["overlap"] == "chunk" else p["gemm"])
    events.append({"ph": "X", "cat": "kernel", "name": "custom_all_reduce_kernel", "pid": 0, "tid": 9,
                   "ts": ar0, "dur": p["allreduce"], "args": {"device": 0, "stream": 9}})
    events.append({"ph": "X", "cat": "kernel", "name": "kernel_b", "pid": 0, "tid": 11, "ts": ar0,
                   "dur": p["kernel_b"], "args": {"device": 0, "stream": 11}})
    t += total + 5.0
with open(sys.argv[1], "w") as f:
    json.dump({"traceEvents": events, "deviceProperties": [], "distributedInfo": {"rank": 0}}, f)
print(sys.argv[1])
'''

TEST = '''"""Correctness: rmsnorm against the protected reference."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kernel  # noqa: E402
from tests.ref import ref_rmsnorm  # noqa: E402

for n in (1, 5, 2048):
    x = [((i * 37) % 101) / 50.0 - 1.0 for i in range(n)]
    if max(abs(a - b) for a, b in zip(kernel.rmsnorm(x), ref_rmsnorm(x))) > 1e-9:
        print("FAIL", n)
        sys.exit(1)
print("OK")
'''

REF = '''def ref_rmsnorm(x):
    m = (sum(v * v for v in x) / len(x)) ** 0.5 + 1e-6
    return [v / m for v in x]
'''


def main():
    p = os.path.abspath(sys.argv[1])
    os.makedirs(os.path.join(p, "tests"), exist_ok=True)
    files = {"kernel.py": KERNEL, "kernel_b.py": KERNEL_B, "model.py": MODEL, "bench.py": BENCH,
             "kbench.py": KBENCH, "parity.py": PARITY, "profile.py": PROFILE, "tests/__init__.py": "",
             "tests/test_kernel.py": TEST, "tests/ref.py": REF, ".gitignore": "__pycache__/\n"}
    for rel, body in files.items():
        with open(os.path.join(p, rel), "w") as f:
            f.write(body)
    for args in (["git", "init", "-q", "-b", "main"], ["git", "config", "user.email", "toy@localhost"],
                 ["git", "config", "user.name", "toy"], ["git", "add", "-A"],
                 ["git", "commit", "-q", "-m", "toy pipeline baseline"]):
        subprocess.run(args, cwd=p, check=True, capture_output=True)
    print(p)


if __name__ == "__main__":
    main()
