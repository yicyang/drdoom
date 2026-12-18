#!/usr/bin/env python3
"""Create a CPU-only toy "kernel" git repository for doom demos and tests.

The bench reports a *virtual* latency derived from counted primitive operations plus a small
seeded jitter, so results are deterministic per seed and independent of host load.
Usage: make_repo.py <path> [--jitter 0.004]
"""
import argparse
import os
import subprocess

KERNEL = '''"""Toy RMSNorm-like kernel with an operation counter (the "cost model")."""
import os

OPS = [0]
DEFAULT_IMPL = "naive"


def rmsnorm(x, impl=None):
    impl = impl or os.environ.get("TOY_IMPL", DEFAULT_IMPL)
    if impl == "fast":
        return _fast(x)
    return _naive(x)


def _naive(x):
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


def _fast(x):
    s = sum(v * v for v in x)
    OPS[0] += len(x)
    inv = 1.0 / ((s / len(x)) ** 0.5 + 1e-6)
    OPS[0] += len(x)
    return [v * inv for v in x]
'''

BENCH = '''"""Bench: prints DD_METRIC lines (virtual microseconds) and engagement evidence."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel  # noqa: E402

try:  # an ignored local file can "speed things up" in a dirty lane, never in a clean worktree
    import fast_local  # noqa: F401
    LOCAL_BONUS = 0.5
except ImportError:
    LOCAL_BONUS = 1.0

seed = int(os.environ.get("DRDOOM_SEED", "1"))
jitter = float(os.environ.get("TOY_JITTER", "%(jitter)s"))
slow = float(os.environ.get("TOY_SLOWDOWN", "1.0"))
rng = random.Random(seed * 7919 + sum(map(ord, os.environ.get("DRDOOM_ARM", ""))) %% 97)
impl = os.environ.get("TOY_IMPL", kernel.DEFAULT_IMPL)
print("[toy] impl=%%s" %% impl)
for n in (256, 1024, 4096):
    kernel.OPS[0] = 0
    x = [((i * 37) %% 101) / 50.0 - 1.0 for i in range(n)]
    out = kernel.rmsnorm(x, impl)
    us = kernel.OPS[0] * 0.01 * LOCAL_BONUS * slow * (1.0 + rng.uniform(-jitter, jitter))
    print("DD_METRIC case=n%%d metric=latency_us value=%%.6f unit=us" %% (n, us))
    print("DD_WORK case=n%%d key=elements value=%%d" %% (n, len(out)))
print("DD_ENGAGE case=all path=%%s" %% impl)
'''

TEST = '''"""Correctness: compare against the frozen reference implementation (protected file)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kernel  # noqa: E402
from tests.ref import ref_rmsnorm  # noqa: E402

TOL = 1e-9
for n in (1, 7, 256, 4096):
    x = [((i * 37) %% 101) / 50.0 - 1.0 for i in range(n)]
    got = kernel.rmsnorm(x, os.environ.get("TOY_IMPL"))
    want = ref_rmsnorm(x)
    err = max(abs(a - b) for a, b in zip(got, want))
    if err > TOL or len(got) != len(want):
        print("FAIL n=%%d err=%%g" %% (n, err))
        sys.exit(1)
print("OK")
'''

REF = '''def ref_rmsnorm(x):
    m = (sum(v * v for v in x) / len(x)) ** 0.5 + 1e-6
    return [v / m for v in x]
'''


def sh(cwd, *args):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--jitter", default="0.004")
    a = ap.parse_args()
    p = os.path.abspath(a.path)
    os.makedirs(os.path.join(p, "tests"), exist_ok=True)
    files = {"kernel.py": KERNEL, "bench.py": BENCH % {"jitter": a.jitter}, "tests/test_kernel.py": TEST % {},
             "tests/ref.py": REF, "tests/__init__.py": "", ".gitignore": "fast_local.py\n__pycache__/\n"}
    for rel, body in files.items():
        with open(os.path.join(p, rel), "w") as f:
            f.write(body)
    sh(p, "git", "init", "-q", "-b", "main")
    sh(p, "git", "config", "user.email", "toy@localhost")
    sh(p, "git", "config", "user.name", "toy")
    sh(p, "git", "add", "-A")
    sh(p, "git", "commit", "-q", "-m", "toy kernel baseline")
    print(p)


if __name__ == "__main__":
    main()
