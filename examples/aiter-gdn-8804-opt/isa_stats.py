"""ISA fingerprint of FlyDSL kernels in a runtime cache dir (engagement evidence for doom).

Usage: isa_stats.py <FLYDSL_RUNTIME_CACHE_DIR> [kernel-name-substring]
Prints one line per kernel:  ISA kernel=<name> vgpr=<n> valu=<n> v_rsq_f32=<n> ...
"""
import glob
import json
import os
import re
import subprocess
import sys
import pickletools
import tempfile
import zlib

OBJDUMP = "/opt/rocm/llvm/bin/llvm-objdump"
READELF = "/opt/rocm/llvm/bin/llvm-readelf"
WATCH = ("v_rsq_f32", "v_sqrt_f32", "v_div_scale_f32", "v_fma_f32", "v_pk_fma_f32", "v_exp_f32", "v_rcp_f32",
         "buffer_load_dwordx4", "buffer_load_dword", "s_buffer_load_dword")


def _blobs(raw: bytes):
    """Byte strings inside a pickle (without unpickling), zlib-inflated when compressed."""
    yield raw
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


def _mlir_string(body: bytes) -> bytes:
    out, i = bytearray(), 0
    while i < len(body):
        c = body[i]
        if c == 0x5C and i + 1 < len(body):  # backslash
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


def elves(raw: bytes):
    for blob in _blobs(raw):
        # gpu.binary embeds the code object as an escaped MLIR string: bin = "\7FELF..."
        for m in re.finditer(rb'bin\s*=\s*"((?:[^"\\]|\\.)*)"', blob):
            yield _mlir_string(m.group(1))
        i = blob.find(b"\x7fELF")
        while i >= 0:
            yield blob[i:]
            i = blob.find(b"\x7fELF", i + 4)


def stats(elf: bytes):
    with tempfile.NamedTemporaryFile(suffix=".co", delete=False) as f:
        f.write(elf)
        path = f.name
    try:
        dis = subprocess.run([OBJDUMP, "-d", path], capture_output=True, text=True).stdout
        notes = subprocess.run([READELF, "--notes", path], capture_output=True, text=True).stdout
    finally:
        os.unlink(path)
    out = {}
    cur = None
    for ln in dis.splitlines():
        m = re.match(r"^[0-9a-f]+ <([^>]+)>:", ln)
        if m:
            cur = out.setdefault(m.group(1), {"valu": 0, **{w: 0 for w in WATCH}})
            continue
        m = re.match(r"^\s+([sv]_[a-z0-9_]+|buffer_[a-z0-9_]+)\b", ln)
        if cur is not None and m:
            op = re.sub(r"_(e32|e64|sdwa|dpp)$", "", m.group(1))
            if os.environ.get("ISA_HIST"):
                cur.setdefault("hist", {}).setdefault(op, 0)
                cur["hist"][op] += 1
            if op.startswith("v_"):
                cur["valu"] += 1
            if op in cur:
                cur[op] += 1
    for name, vg in re.findall(r"\.name:\s+(\S+)[\s\S]*?\.vgpr_count:\s+(\d+)", notes):
        if name in out:
            out[name]["vgpr"] = int(vg)
    return out


def main():
    root, sub = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
    seen = {}
    for p in sorted(glob.glob(os.path.join(root, "**", "*.pkl"), recursive=True), key=os.path.getmtime):
        blob = open(p, "rb").read()
        for elf in elves(blob):
            try:
                for name, st in stats(elf).items():
                    if sub in name:
                        seen[name] = st
            except Exception:
                continue
    for name, st in sorted(seen.items()):
        hist = st.pop("hist", None)
        print("ISA kernel=%s %s" % (name, " ".join("%s=%s" % kv for kv in sorted(st.items()))))
        if hist:
            top = sorted(hist.items(), key=lambda kv: -kv[1])[:28]
            print("  " + " ".join("%s:%d" % kv for kv in top))
    if os.environ.get("ISA_JSON"):
        print(json.dumps(seen))


if __name__ == "__main__":
    main()
