"""ISA fingerprint of AMDGPU kernels: engagement evidence for changes inside a kernel.

A change that keeps a kernel's name (an instruction choice, a cache policy, a register
budget) leaves no log line that only the candidate prints. The candidate's code object
does differ: count the instructions that the change adds or removes and print them from
the bench, e.g. ``ISA kernel=foo v_div_scale_f32=0 ...``, then match that line with the
lane's ``--engage`` regex.

Sources: ``.co`` / ``.hsaco`` / ELF files, FlyDSL runtime-cache pickles (zlib-compressed
MLIR with the code object embedded in ``gpu.binary``), MLIR text, or directories of them.
Needs ``llvm-objdump`` and ``llvm-readelf`` from ROCm (``$ROCM_PATH/llvm/bin``).
"""
from __future__ import annotations

import os
import pickletools
import re
import subprocess
import tempfile
import zlib
from typing import Any, Dict, Iterable, Iterator, List, Optional

WATCH = ("v_rsq_f32", "v_sqrt_f32", "v_rcp_f32", "v_exp_f32", "v_div_scale_f32", "v_fma_f32", "v_fmac_f32",
         "v_pk_fma_f32", "v_pk_mul_f32", "v_pk_add_f32", "v_mfma", "ds_read", "ds_write", "buffer_load_dwordx4",
         "buffer_store_dwordx4", "global_load_dwordx4", "s_waitcnt", "s_barrier")
_SUFFIX = re.compile(r"_(e32|e64|sdwa|dpp)$")


def _tool(name: str) -> str:
    for d in (os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "llvm", "bin"), "/opt/rocm/llvm/bin"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return name


def _mlir_string(body: bytes) -> bytes:
    out, i = bytearray(), 0
    while i < len(body):
        c = body[i]
        if c == 0x5C and i + 1 < len(body):
            nxt = body[i + 1:i + 3]
            if re.fullmatch(rb"[0-9A-Fa-f]{2}", nxt):
                out.append(int(nxt, 16))
                i += 3
                continue
            out.append(body[i + 1])
            i += 2
            continue
        out.append(c)
        i += 1
    return bytes(out)


def _blobs(raw: bytes) -> Iterator[bytes]:
    """The raw bytes, plus byte strings inside a pickle (never unpickled), zlib-inflated."""
    yield raw
    if not raw.startswith(b"\x80"):
        return
    try:
        ops = list(pickletools.genops(raw))
    except Exception:
        return
    for _op, arg, _pos in ops:
        if isinstance(arg, bytes) and len(arg) > 64:
            yield arg
            try:
                yield zlib.decompress(arg)
            except zlib.error:
                pass


def code_objects(raw: bytes) -> Iterator[bytes]:
    for blob in _blobs(raw):
        if blob.startswith(b"\x7fELF"):
            yield blob
            continue
        for m in re.finditer(rb'bin\s*=\s*"((?:[^"\\]|\\.)*)"', blob):
            co = _mlir_string(m.group(1))
            if co.startswith(b"\x7fELF"):
                yield co


def stats(code_object: bytes, hist: bool = True) -> Dict[str, Dict[str, Any]]:
    """{kernel: {valu, vgpr, instructions, <watched op>: count, hist: {op: count}}} for one
    code object. The full histogram is what a lane's evidence regex should match: any
    opcode the change adds or removes, without changing the bench."""
    with tempfile.NamedTemporaryFile(suffix=".co", delete=False) as f:
        f.write(code_object)
        path = f.name
    try:
        dis = subprocess.run([_tool("llvm-objdump"), "-d", path], capture_output=True, text=True).stdout
        notes = subprocess.run([_tool("llvm-readelf"), "--notes", path], capture_output=True, text=True).stdout
    finally:
        os.unlink(path)
    out: Dict[str, Dict[str, Any]] = {}
    cur: Optional[Dict[str, Any]] = None
    for ln in dis.splitlines():
        m = re.match(r"^[0-9a-f]+ <([^>]+)>:", ln)
        if m:
            cur = out.setdefault(m.group(1), {"valu": 0, "instructions": 0, **{w: 0 for w in WATCH}})
            if hist:
                cur["hist"] = {}
            continue
        m = re.match(r"^\s+([a-z][a-z0-9_]+)\b", ln)
        if cur is None or not m:
            continue
        op = _SUFFIX.sub("", m.group(1))
        if op == "s_nop" or op == "s_code_end":
            continue  # alignment padding after s_endpgm is not executed
        cur["instructions"] += 1
        if op.startswith("v_"):
            cur["valu"] += 1
        for w in WATCH:
            if op == w or (w.endswith(("mfma", "ds_read", "ds_write")) and op.startswith(w)):
                cur[w] += 1
        if hist:
            cur["hist"][op] = cur["hist"].get(op, 0) + 1
    for name, vg in re.findall(r"\.name:\s+(\S+)[\s\S]*?\.vgpr_count:\s+(\d+)", notes):
        if name in out:
            out[name]["vgpr"] = int(vg)
    return out


def _files(paths: Iterable[str]) -> List[str]:
    files: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, _dirs, names in os.walk(p):
                files += [os.path.join(root, n) for n in names
                          if n.endswith((".pkl", ".co", ".hsaco", ".mlir", ".o", ".bin"))]
        elif os.path.isfile(p):
            files.append(p)
    return sorted(files, key=os.path.getmtime)


def fingerprint(paths: Iterable[str], kernel: str = "", hist: bool = True) -> Dict[str, Dict[str, Any]]:
    """Kernel stats from files / directories; a kernel seen twice keeps the newest file's stats."""
    seen: Dict[str, Dict[str, Any]] = {}
    for f in _files(paths):
        with open(f, "rb") as fh:
            raw = fh.read()
        for co in code_objects(raw):
            try:
                for name, st in stats(co, hist=hist).items():
                    if kernel in name:
                        seen[name] = st
            except OSError:
                continue
    return seen


def lines(seen: Dict[str, Dict[str, Any]]) -> List[str]:
    """``ISA kernel=<name> instructions=N valu=N vgpr=N <op>=<count> ...`` lines with every
    opcode (sorted), ready for a bench's stdout; match them with a lane's ``--engage``."""
    out = []
    for name, st in sorted(seen.items()):
        kv = {k: st[k] for k in ("instructions", "valu", "vgpr") if k in st}
        kv.update(st.get("hist") or {k: v for k, v in st.items() if k not in kv and k != "hist"})
        head = " ".join("%s=%s" % (k, kv.pop(k)) for k in ("instructions", "valu", "vgpr") if k in kv)
        out.append(("ISA kernel=%s %s %s" % (name, head, " ".join("%s=%s" % x for x in sorted(kv.items())))).rstrip())
    return out


def fingerprint_bytes(raw: bytes, kernel: str = "") -> Dict[str, Dict[str, Any]]:
    """Same as :func:`fingerprint` for bytes in memory, e.g. a FlyDSL ``CompiledArtifact``'s
    IR text (``art._ir_text.encode()``) taken from the launcher the bench just ran."""
    seen: Dict[str, Dict[str, Any]] = {}
    for co in code_objects(raw):
        for name, st in stats(co).items():
            if kernel in name:
                seen[name] = st
    return seen
