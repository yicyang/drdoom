"""SGLang serving adapter (facts verified against /root/workspace/sglang, prompt v2 §6.3)."""
from __future__ import annotations

import importlib.util
import os
from typing import Any, Dict, List, Optional, Tuple

from drdoom.lab.adapters.serving.base import DEFAULT_JIT_PATTERNS, ServingAdapter, cmd_flags, split_launcher

READY_LINE = r"The server is fired up and ready to roll!"
GRAPH_FAIL = r"Capture cuda graph failed"
ATOM_EVIDENCE = r"\[atom\] ATOM model class"

# srt/server_args.py REMOVED_FLAGS (SGLang 1.0): still registered with help=SUPPRESS so that
# a launch stops with a message; `--help` therefore does not list them.
REMOVED_FLAGS: Dict[str, str] = {
    "--disable-cuda-graph": "use --disable-decode-cuda-graph --disable-prefill-cuda-graph",
    "--enable-dp-attention": "use --attn-dp-size <N> instead of --dp-size <N> --enable-dp-attention",
    "--monokernel-backend": "use --enable-amd-monokernel / --enable-nvidia-megakernel",
    "--enable-flashinfer-allreduce-fusion": "use --flashinfer-allreduce-fusion-backend auto",
    "--disable-fast-image-processor": "use --image-processor-backend pil",
    "--disable-outlines-disk-cache": "it had no effect, drop it",
    "--show-time-cost": "it had no effect, drop it",
    "--triton-attention-reduce-in-fp32": "it had no effect, drop it",
}

# Bench client module: `python/sglang/benchmark/serving.py` in the current tree; older trees
# shipped `python/sglang/bench_serving.py`.
BENCH_MODULES = [("benchmark/serving.py", "sglang.benchmark.serving"),
                 ("bench_serving.py", "sglang.bench_serving")]

BENCH_TEMPLATE = ("--backend sglang --dataset-name random --random-input-len {isl} "
                  "--random-output-len {osl} --random-range-ratio 1.0 --num-prompts {n} "
                  "--max-concurrency {c} --port {port} --seed {seed}")


def sglang_pkg_dir(env: Optional[Dict[str, str]] = None, root: Optional[str] = None) -> Optional[str]:
    """Locate the ``sglang`` package dir without importing it (``root`` = repo or package dir)."""
    cands = []
    if root:
        cands += [os.path.join(root, "python", "sglang"), os.path.join(root, "sglang"), root]
    for p in ((env or {}).get("PYTHONPATH") or "").split(os.pathsep):
        if p:
            cands.append(os.path.join(p, "sglang"))
    for c in cands:
        if os.path.isfile(os.path.join(c, "__init__.py")):
            return c
    try:
        spec = importlib.util.find_spec("sglang")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        return list(spec.submodule_search_locations)[0]
    return None


def bench_module(env: Optional[Dict[str, str]] = None, root: Optional[str] = None) -> str:
    pkg = sglang_pkg_dir(env, root)
    if pkg:
        for rel, mod in BENCH_MODULES:
            if os.path.isfile(os.path.join(pkg, rel)):
                return mod
    return BENCH_MODULES[0][1]


class SGLangAdapter(ServingAdapter):
    name = "sglang"
    launcher = ["python3", "-m", "sglang.launch_server"]
    ready_regex = READY_LINE
    health_path = "/health_generate"
    error_regexes = [
        r"Traceback \(most recent call last\)",
        r"RuntimeError",
        r"CUDA error",
        r"HIP error",
        r"(?i)out of memory",
    ]
    removed_flags = REMOVED_FLAGS
    jit_patterns = DEFAULT_JIT_PATTERNS
    graph_fail_regex = GRAPH_FAIL
    atom_regex = ATOM_EVIDENCE

    def watch_dirs(self) -> List[str]:
        env = self.full_env()
        dirs = list(self.cfg.get("watch_dirs") or [])
        if self.cfg.get("default_watch_dirs", True):
            dirs.append(env.get("TRITON_CACHE_DIR") or "~/.triton/cache")
            dirs.append(env.get("FLYDSL_RUNTIME_CACHE_DIR") or "~/.flydsl/cache")
            for k in ("AITER_JIT_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                if env.get(k):
                    dirs.append(env[k])
        seen, out = set(), []
        for d in dirs:
            if d not in seen:
                seen.add(d)
                out.append(d)
        return out

    def ready_evidence(self, log_text: str) -> Tuple[Dict[str, Any], List[str]]:
        import re

        ev: Dict[str, Any] = {"graph_capture_failed": bool(re.search(self.graph_fail_regex, log_text))}
        problems: List[str] = []
        if self.full_env().get("SGLANG_EXTERNAL_MODEL_PACKAGE"):
            ev["atom_plugin"] = bool(re.search(self.atom_regex, log_text))
            if not ev["atom_plugin"]:
                problems.append("plugin_not_engaged: SGLANG_EXTERNAL_MODEL_PACKAGE set but no "
                                "'[atom] ATOM model class' line in the server log")
        return ev, problems

    def launch_cmd(self, model_path: str, extra: Optional[List[str]] = None,
                   python: str = "python3") -> List[str]:
        cmd = [python, "-m", "sglang.launch_server", "--model-path", model_path,
               "--host", str(self.cfg.get("host") or "127.0.0.1"), "--port", str(self.port)]
        return cmd + list(extra or [])

    def bench_cmd(self, isl: int, osl: int, n: int, c: int, seed: int = 0,
                  output_file: Optional[str] = None, extra: Optional[List[str]] = None,
                  python: str = "python3") -> List[str]:
        mod = self.cfg.get("bench_module") or bench_module(self.full_env(), self.cfg.get("sglang_root"))
        args = BENCH_TEMPLATE.format(isl=isl, osl=osl, n=n, c=c, port=self.port, seed=seed).split()
        cmd = [python, "-m", mod] + args
        if self.cfg.get("host"):
            cmd += ["--host", self.client_host()]
        if output_file:
            cmd += ["--output-file", output_file]
        return cmd + list(extra or [])

    def check_bench_cmd(self, bench_cmd: List[str]) -> List[str]:
        """Probe the bench client's ``--help`` and reject flags it does not know."""
        supported = self.probe_flags(bench_cmd)
        if not supported:
            return ["flag_probe_failed: `%s --help`" % " ".join(split_launcher(bench_cmd)[0])]
        return ["unknown_flag: %s" % f for f in cmd_flags(bench_cmd) if f not in supported]
