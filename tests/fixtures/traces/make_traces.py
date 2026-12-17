"""Deterministic synthetic profile fixtures for doom profile/triage tests.

Run `python3 tests/fixtures/traces/make_traces.py` to (re)generate the files next to this script.
Every number below is chosen so the expected signals can be computed by hand (see tests).
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import sqlite3
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = 1_000_000.0  # trace-local origin (us)
BASE_NS = 1_790_000_000_000_000_000
HOST = "fixture-host"
STEP = "step[DECODE bs=1]"


class _B:
    """Tiny Kineto chrome-trace builder."""

    def __init__(self, rank: int = 0, device: int = 0, host: Optional[str] = HOST,
                 base_ns: Optional[int] = BASE_NS, shift_us: float = 0.0) -> None:
        self.rank, self.device, self.host, self.base_ns, self.shift = rank, device, host, base_ns, shift_us
        self.ev: List[Dict[str, Any]] = []
        self.corr = 0
        self.ext = 1000 * (rank + 1)

    def t(self, x: float) -> float:
        return round(T0 + x + self.shift, 3)

    def kernel(self, name: str, start: float, dur: float, stream: int = 7, args: Optional[Dict[str, Any]] = None,
               op: Optional[Dict[str, Any]] = None, launch_at: Optional[float] = None) -> None:
        self.corr += 1
        self.ext += 1
        a = {"External id": self.ext, "device": self.device, "stream": stream, "correlation": self.corr,
             "kind": "Dispatch Kernel"}
        a.update(args or {})
        self.ev.append({"ph": "X", "cat": "kernel", "name": name, "pid": self.device, "tid": stream,
                        "ts": self.t(start), "dur": dur, "args": a})
        lt = start - 5.0 if launch_at is None else launch_at
        self.ev.append({"ph": "X", "cat": "cuda_runtime", "name": "hipLaunchKernel", "pid": 4242, "tid": 4242,
                        "ts": self.t(lt), "dur": 1.0, "args": {"External id": self.ext, "correlation": self.corr}})
        self.ev.append({"ph": "s", "id": self.corr, "pid": 4242, "tid": 4242, "ts": self.t(lt), "cat": "ac2g",
                        "name": "ac2g"})
        if op:
            self.ev.append({"ph": "X", "cat": "cpu_op", "name": op["name"], "pid": 4242, "tid": 4242,
                            "ts": self.t(lt - 1.0), "dur": 3.0,
                            "args": {"External id": self.ext, "Input Dims": op["dims"], "Input type": op["types"]}})

    def memcpy(self, name: str, start: float, dur: float, stream: int = 0) -> None:
        self.corr += 1
        self.ev.append({"ph": "X", "cat": "gpu_memcpy", "name": name, "pid": self.device, "tid": stream,
                        "ts": self.t(start), "dur": dur,
                        "args": {"device": self.device, "stream": stream, "correlation": self.corr, "kind": "HtoD"}})

    def gpu_marker(self, name: str, start: float, dur: float, stream: int = 7) -> None:
        self.ev.append({"ph": "X", "cat": "gpu_user_annotation", "name": name, "pid": self.device, "tid": stream,
                        "ts": self.t(start), "dur": dur, "args": {"External id": 1}})

    def cpu_marker(self, name: str, start: float, dur: float) -> None:
        self.ev.append({"ph": "X", "cat": "user_annotation", "name": name, "pid": 4242, "tid": 4242,
                        "ts": self.t(start), "dur": dur, "args": {"External id": 2}})

    def noise(self) -> None:
        self.ev.append({"ph": "X", "cat": "python_function", "name": "threading.py(1): run", "pid": 4242,
                        "tid": 4242, "ts": self.t(-10.0), "dur": 5.0, "args": {"Python id": 1}})
        self.ev.append({"ph": "i", "s": "g", "name": "Iteration Start", "pid": "Traces", "tid": "x",
                        "ts": self.t(-10.0)})

    def doc(self) -> Dict[str, Any]:
        meta = [
            {"ph": "M", "name": "process_name", "pid": self.device, "tid": 0, "ts": self.t(-20),
             "args": {"name": "fixture_TP%d" % self.rank}},
            {"ph": "M", "name": "process_labels", "pid": self.device, "tid": 0, "ts": self.t(-20),
             "args": {"labels": "GPU %d" % self.device}},
        ]
        d: Dict[str, Any] = {
            "schemaVersion": 1,
            "deviceProperties": [{"id": self.device, "name": "AMD Instinct MI300X", "numSms": 304,
                                  "computeMajor": 9, "computeMinor": 4}],
            "distributedInfo": {"backend": "nccl", "rank": self.rank, "world_size": 2},
            "record_shapes": 1,
        }
        if self.host is not None:
            d["host_name"] = self.host
        d["displayTimeUnit"] = "ms"
        if self.base_ns is not None:
            d["baseTimeNanoseconds"] = self.base_ns
        d["traceEvents"] = meta + self.ev
        d["traceName"] = "fixture"
        return d


def single_rank() -> Dict[str, Any]:
    """3 decode steps of 1000 us; idle 0.348, floor 2 us x 4 kernels."""
    b = _B()
    b.noise()
    mm = {"name": "aten::mm", "dims": [[128, 4096], [4096, 4096]], "types": ["c10::BFloat16", "c10::BFloat16"]}
    for s in range(3):
        o = s * 2000.0
        b.gpu_marker(STEP, o, 1000.0)
        b.cpu_marker(STEP, o - 50.0, 900.0)
        b.kernel("gemm_a_kernel", o + 0, 300.0, op=mm)
        b.kernel("rmsnorm_kernel", o + 400, 50.0)
        b.kernel("gemm_a_kernel", o + 500, 300.0, op=mm)
        b.kernel("tiny_fill_kernel", o + 900, 2.0)
    b.memcpy("Memcpy HtoD (Host -> Device)", 5000.0, 4.0)  # outside any step window
    return b.doc()


def two_rank(shared: bool) -> List[Dict[str, Any]]:
    """Rank 1 file has a shifted origin (ts -1000 us, base +1000 us). AR entry skew 50 us."""
    docs = []
    for r in range(2):
        if r == 0:
            b = _B(rank=0, device=0)
        else:
            b = _B(rank=1, device=1, host=HOST if shared else "other-host",
                   base_ns=BASE_NS + 1_000_000, shift_us=-1000.0)
        for s in range(2):
            o = s * 2000.0
            b.gpu_marker(STEP, o, 1000.0)
            cend = 500.0 if r == 0 else 550.0
            b.kernel("moe_gemm_kernel", o, cend)
            b.kernel("tiny_fill_kernel", o + cend, 1.0)
            b.kernel("_ZN5aiter26cross_device_reduce_1stageIDF16bLi2ELb0EEEvPNS_8RankDataE.kd", o + cend + 1.0,
                     600.0 - cend, stream=7)
            b.kernel("tail_kernel", o + 700.0, 300.0)
        docs.append(b.doc())
    return docs


def multi_stream() -> Dict[str, Any]:
    """Overlapping streams: sum(dur)=800 but union=600; exclusive K1=200, K2=100, K3=100."""
    b = _B()
    b.gpu_marker(STEP, 0.0, 1000.0)
    b.kernel("k1_kernel", 0.0, 400.0, stream=7)
    b.kernel("k2_kernel", 200.0, 300.0, stream=8)
    b.kernel("k3_kernel", 600.0, 100.0, stream=7)
    return b.doc()


def exposed_comm() -> Dict[str, Any]:
    """AR on a side stream half-hidden by compute: exposed 0.399, overlapped 0.101, idle 0."""
    b = _B()
    for s in range(2):
        o = s * 2000.0
        b.gpu_marker(STEP, o, 1000.0)
        b.kernel("gemm_kernel", o, 600.0, stream=7)
        b.kernel("tiny_fill_kernel", o + 600.0, 1.0, stream=7)
        b.kernel("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", o + 500.0, 500.0, stream=8)
    return b.doc()


def launch_bound() -> Dict[str, Any]:
    """100 x 2 us kernels every 10 us per 1000 us step: idle 0.8, floor_frac 0.2."""
    b = _B()
    for s in range(2):
        o = s * 2000.0
        b.gpu_marker(STEP, o, 1000.0)
        for i in range(100):
            b.kernel("vectorized_elementwise_kernel", o + i * 10.0, 2.0)
    return b.doc()


def memory_bound() -> Dict[str, Any]:
    """MI300X: mem kernel ratio 100/90 (memory bound); bad kernel ratio 5 (compute bound)."""
    b = _B()
    bw = 5.3e12 * 0.8
    for s in range(3):
        o = s * 1000.0
        b.gpu_marker(STEP, o, 210.0)
        b.kernel("copy_like_kernel", o, 100.0, args={"bytes": bw * 90e-6, "flops": 0, "dtype": "bf16"})
        b.kernel("slow_mfma_kernel", o + 100.0, 100.0, args={"flops": 1307e12 * 20e-6, "bytes": 0, "dtype": "bf16"})
        b.kernel("tiny_fill_kernel", o + 200.0, 1.0)
    return b.doc()


def no_marker() -> Dict[str, Any]:
    """No markers: 3 bursts separated by ~5000 us; intra-burst gaps 10 us -> 3 inferred steps."""
    b = _B()
    for s in range(3):
        o = s * 5500.0
        for i in range(5):
            b.kernel("burst_kernel", o + i * 110.0, 100.0)
    return b.doc()


def cpu_marker_only() -> Dict[str, Any]:
    """Host-side markers only; kernels map to steps through runtime correlation."""
    b = _B()
    for s in range(2):
        o = s * 2000.0
        b.cpu_marker("step[EXTEND bs=1 toks=128]", o, 200.0)
        b.kernel("prefill_gemm_kernel", o + 300.0, 400.0, launch_at=o + 50.0)
        b.kernel("prefill_norm_kernel", o + 750.0, 50.0, launch_at=o + 60.0)
    return b.doc()


def _dump(doc: Any) -> bytes:
    return (json.dumps(doc, indent=1) + "\n").encode("utf-8")


def _kernel_csv() -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Thread_Id", "Dispatch_Id", "Kernel_Id", "Kernel_Name",
                "Correlation_Id", "Start_Timestamp", "End_Timestamp", "Workgroup_Size_X", "Grid_Size_X"])
    t = 5_000_000_000
    rows = [("gemm_kernel", 0, 300_000), ("rmsnorm_kernel", 400_000, 450_000),
            ("custom_all_reduce_kernel", 450_000, 650_000), ("gemm_kernel", 1_000_000, 1_300_000)]
    for i, (n, s, e) in enumerate(rows):
        w.writerow(["KERNEL_DISPATCH", "Agent 2", 1, 0, 77, i + 1, 3, n, i + 1, t + s, t + e, 256, 1024])
    return buf.getvalue().encode("utf-8")


def render() -> Dict[str, bytes]:
    """name -> file bytes for all text/gz fixtures (deterministic)."""
    out: Dict[str, bytes] = {
        "single_rank_TP0.trace.json": _dump(single_rank()),
        "multi_stream.trace.json": _dump(multi_stream()),
        "exposed_comm.trace.json": _dump(exposed_comm()),
        "launch_bound.trace.json": _dump(launch_bound()),
        "memory_bound.trace.json": _dump(memory_bound()),
        "no_marker.trace.json": _dump(no_marker()),
        "cpu_marker.trace.json": _dump(cpu_marker_only()),
        # bare chrome-trace array form (no header object)
        "array_format.json": _dump(multi_stream()["traceEvents"]),
    }
    for shared in (True, False):
        d = "two_rank_shared" if shared else "two_rank_noclock"
        for r, doc in enumerate(two_rank(shared)):
            out["%s/TP-%d.trace.json.gz" % (d, r)] = gzip.compress(_dump(doc), mtime=0)
    full = gzip.compress(_dump(single_rank()), mtime=0)
    out["truncated_TP0.trace.json.gz"] = full[: int(len(full) * 0.6)]
    out["rocprof/run_kernel_trace.csv"] = _kernel_csv()
    return out


def make_rocpd(path: str, known_schema: bool = True) -> None:
    """Minimal rocpd-shaped SQLite db: a `kernels` view + `memory_copies` view, ns timestamps."""
    if os.path.exists(path):
        os.unlink(path)
    con = sqlite3.connect(path)
    if known_schema:
        con.executescript("""
            CREATE TABLE rocpd_kernel_dispatch_x (id INTEGER PRIMARY KEY, name TEXT, start INTEGER, end INTEGER,
                agent_type_index INTEGER, stream_id INTEGER, corr_id INTEGER, pid INTEGER);
            CREATE VIEW kernels AS SELECT id, name, start, end, agent_type_index, stream_id, corr_id, pid
                FROM rocpd_kernel_dispatch_x;
            CREATE TABLE rocpd_memory_copy_x (id INTEGER PRIMARY KEY, name TEXT, start INTEGER, end INTEGER,
                dst_agent_type_index INTEGER, stream_id INTEGER, pid INTEGER);
            CREATE VIEW memory_copies AS SELECT * FROM rocpd_memory_copy_x;
        """)
        rows = []
        for pid, dev, skew in ((100, 0, 0), (200, 1, 30_000)):
            for s in range(2):
                o = s * 2_000_000
                rows.append(("gemm_kernel", o, o + 500_000 + skew, dev, 1, 1, pid))
                rows.append(("cross_device_reduce_2stage", o + 500_000 + skew, o + 600_000, dev, 1, 2, pid))
        con.executemany("INSERT INTO rocpd_kernel_dispatch_x (name,start,end,agent_type_index,stream_id,corr_id,pid)"
                        " VALUES (?,?,?,?,?,?,?)", rows)
        con.execute("INSERT INTO rocpd_memory_copy_x (name,start,end,dst_agent_type_index,stream_id,pid) "
                    "VALUES ('MEMORY_COPY_HOST_TO_DEVICE', 700000, 710000, 0, 2, 100)")
    else:
        con.execute("CREATE TABLE something_else (a INTEGER, b TEXT)")
    con.commit()
    con.close()


def write_all(out_dir: str = HERE) -> Dict[str, str]:
    paths = {}
    for name, data in render().items():
        p = os.path.join(out_dir, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
        paths[name] = p
    for name, known in (("rocprof/merged_results.db", True), ("rocprof/unknown_schema.db", False)):
        p = os.path.join(out_dir, name)
        make_rocpd(p, known)
        paths[name] = p
    return paths


if __name__ == "__main__":
    for k, v in sorted(write_all().items()):
        print(v)
