"""doom preflight: env_report.json (GEAK-compatible fields + environment fingerprint)."""
from __future__ import annotations

import json
import os
import platform
import re
import socket
import subprocess
from typing import Any, Dict, List, Optional

from drdoom import util
from drdoom.lab import gitops, machine

KEY_ENV = ("SGLANG_USE_AITER", "SGLANG_EXTERNAL_MODEL_PACKAGE", "HIP_VISIBLE_DEVICES", "AITER_LOG_MORE",
           "AITER_LOG_TUNED_CONFIG", "FLYDSL_RUNTIME_ENABLE_CACHE", "PYTORCH_TUNABLEOP_ENABLED",
           "VLLM_ROCM_USE_AITER", "NCCL_MIN_NCHANNELS", "TORCH_BLAS_PREFER_HIPBLASLT")

PROBE_MODULES = ("torch", "triton", "sglang", "vllm", "aiter", "flydsl", "atom", "mori")


def _sh(cmd: List[str], timeout: float = 60) -> Optional[str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def rocm_version() -> Optional[str]:
    for p in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
        if os.path.exists(p):
            return util.read_text(p).strip()
    return None


def module_versions(python: str = "python3") -> Dict[str, Optional[str]]:
    code = (
        "import json,importlib\n"
        "out={}\n"
        "for m in %r:\n"
        "    try:\n"
        "        from importlib import metadata as md\n"
        "        try: out[m]=md.version(m)\n"
        "        except Exception:\n"
        "            spec=importlib.util.find_spec(m); out[m]='present' if spec else None\n"
        "    except Exception: out[m]=None\n"
        "print(json.dumps(out))\n" % (PROBE_MODULES,))
    out = _sh([python, "-c", "import importlib.util\n" + code], timeout=120)
    try:
        return json.loads(out) if out else {m: None for m in PROBE_MODULES}
    except ValueError:
        return {m: None for m in PROBE_MODULES}


def gpu_static() -> Dict[str, Any]:
    out = _sh(["amd-smi", "static", "--asic", "--json"], timeout=60)
    info: Dict[str, Any] = {"gpus": []}
    if not out:
        return info
    try:
        d = json.loads(out)
    except ValueError:
        return info
    gl = d.get("gpu_data") if isinstance(d, dict) else d
    for g in gl or []:
        a = g.get("asic") or {}
        info["gpus"].append({"index": g.get("gpu"), "name": a.get("market_name"),
                             "gfx": a.get("target_graphics_version"),
                             "cu": a.get("num_compute_units")})
    return info


def model_info(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    cfgp = os.path.join(path, "config.json")
    c = util.read_json(cfgp, None)
    if not c:
        return {"path": path, "error": "config.json not found"}
    tc = c.get("text_config") or c
    arch = (c.get("architectures") or ["?"])[0]
    experts = tc.get("num_experts") or tc.get("n_routed_experts") or tc.get("num_local_experts")
    q = c.get("quantization_config") or tc.get("quantization_config") or {}
    return {"path": path, "arch": arch, "layers": tc.get("num_hidden_layers"),
            "hidden": tc.get("hidden_size"), "heads": tc.get("num_attention_heads"),
            "kv_heads": tc.get("num_key_value_heads"), "experts": experts,
            "experts_per_tok": tc.get("num_experts_per_tok"),
            "moe": bool(experts), "mla": bool(tc.get("kv_lora_rank")),
            "gqa": bool(tc.get("num_key_value_heads") and tc.get("num_attention_heads")
                        and tc["num_key_value_heads"] < tc["num_attention_heads"]),
            "linear_attention": bool(re.search(r"linear|gdn|delta", json.dumps(tc).lower()) and
                                     "layer_types" in tc),
            "dtype": tc.get("torch_dtype") or c.get("torch_dtype"),
            "quant": q.get("quant_method")}


def run(task) -> Dict[str, Any]:
    cfg = task.cfg
    st = gpu_static()
    snap = machine.snapshot(with_procs=False)
    names = sorted({g.get("name") for g in st["gpus"] if g.get("name")})
    gfx = sorted({g.get("gfx") for g in st["gpus"] if g.get("gfx")})
    mods = module_versions(cfg.get("workload", {}).get("python", "python3"))
    repos = {}
    for r in cfg["repos"]:
        repos[r["name"]] = {"role": r["role"], "path": r["path"],
                            "head": gitops.rev(r["path"]) if gitops.is_repo(r["path"]) else None,
                            "dirty": gitops.dirty_files(r["path"]) if gitops.is_repo(r["path"]) else None}
    backends = [b for b in ("aiter", "triton", "flydsl") if mods.get(b)]
    if os.path.exists("/opt/rocm/lib/libhipblaslt.so") or any(
            os.path.exists(p) for p in ("/opt/rocm/lib/libhipblaslt.so.0", "/opt/rocm/lib/libhipblaslt.so.1")):
        backends.append("hipblaslt")
    absent = {b: {"probe": "import %s" % b, "remedy": "pip install / PYTHONPATH", "mandated_by": None}
              for b in ("aiter", "triton", "flydsl") if not mods.get(b)}
    rep: Dict[str, Any] = {
        "backend": cfg["serving"].get("framework") if cfg["metric"]["level"] == "serving" else None,
        "backend_version": mods.get(cfg["serving"].get("framework") or "sglang"),
        "model": cfg.get("workload", {}).get("model_path"),
        "model_info": model_info(cfg.get("workload", {}).get("model_path")),
        "gfx": gfx[0] if len(gfx) == 1 else gfx,
        "device_name": names[0] if len(names) == 1 else names,
        "physical_cu_count": (st["gpus"][0].get("cu") if st["gpus"] else None),
        "gpu_ids": [g["index"] for g in snap.get("gpus", [])],
        "gpu_identity": machine.physical_ids([g["index"] for g in snap.get("gpus", [])], snap),
        "available_backends": backends,
        "absent_backends": absent,
        "port": cfg["serving"].get("port"),
        "rocm": rocm_version(),
        "python": platform.python_version(),
        "modules": mods,
        "repos": repos,
        "env": {k: os.environ.get(k) for k in KEY_ENV if os.environ.get(k) is not None},
        "host": socket.gethostname(),
        "image": os.environ.get("DOCKER_IMAGE") or os.environ.get("CONTAINER_IMAGE"),
        "telemetry": snap.get("source"),
        "limitations": [],
    }
    if not snap.get("ok"):
        rep["limitations"].append("GPU telemetry unavailable (amd-smi): timing gates will be unvalidated")
    if not st["gpus"]:
        rep["limitations"].append("amd-smi static unavailable: GPU model unknown")
    blockers = []
    for name, r in repos.items():
        if r["head"] is None:
            blockers.append("repo %s is not a git repository" % name)
        elif r["role"] == "dep" and r["dirty"]:
            blockers.append("dep repo %s has local changes" % name)
    rep["verdict"] = "block" if blockers else ("degrade" if rep["limitations"] else "ok")
    rep["blockers"] = blockers
    invariant = {k: rep.get(k) for k in ("rocm", "device_name", "gfx", "host", "image", "python")}
    invariant["modules"] = mods
    invariant["deps"] = {n: r["head"] for n, r in repos.items() if r["role"] == "dep"}
    rep["fingerprint"] = invariant
    rep["fingerprint_hash"] = util.hash_obj(invariant)
    util.write_json(task.path("env_report.json"), rep)
    task.events.append("preflight", {"verdict": rep["verdict"], "fingerprint_hash": rep["fingerprint_hash"],
                                     "blockers": blockers, "limitations": rep["limitations"]})
    if task.state() == "spec" and task.kind != "kernel":
        task.advance("preflight", "preflight %s" % rep["verdict"])
    return rep
