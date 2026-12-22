"""DrDoom-managed serving lifecycle (prompt v2 §6.2, DESIGN §7).

One *unit* = one server lifecycle: dry-run -> start -> wait_ready -> warmup benches
(discarded) -> timed benches (median per key) -> stop -> device-release check.
Concrete frameworks (``sglang.py``) only supply the launcher, ready / error patterns,
the removed-flag table and evidence checks.  Failures are reported, never retried.
"""
from __future__ import annotations

import errno
import json
import os
import random
import re
import shlex
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from drdoom import util

READY = "READY"
CRASHED = "CRASHED"
HUNG = "HUNG"
TIMEOUT = "TIMEOUT"

Cmd = Union[str, Sequence[str]]

DEFAULTS: Dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 30000,
    "startup_s": 1800.0,
    "stall_s": 300.0,
    "stop_s": 60.0,
    "bench_s": 3600.0,
    "release_s": 120.0,
    "poll_s": 1.0,
    "snapshot_interval_s": 5.0,
    "health_timeout_s": 5.0,
    "help_timeout_s": 300.0,
    "vram_tol_gb": 2.0,
    "util_progress": 0.0,
    "warmup": 1,
    "timed": 1,
    "dry_run": True,
    "watch_dirs": [],
    "jit_patterns": None,
    "case": "serving",
    "rank_agg": "max",
    "set_visible_devices": True,
}

# Build / JIT lines from triton, aiter, FlyDSL and torch inductor.  A hit inside a timed
# bench window means the measurement includes compilation -> unit is void.
DEFAULT_JIT_PATTERNS = [
    r"start build",
    r"(?i)\bcompiling\b",
    r"(?i)\bjit\b",
]

# SGLang bench_serving console labels -> metric names (anchored at line start so that
# e.g. "Peak output token throughput" does not shadow "Output token throughput").
CONSOLE_METRICS = [
    (r"^\s*Request throughput \(req/s\):\s*([-+0-9.eE]+)", "request_throughput"),
    (r"^\s*Input token throughput \(tok/s\):\s*([-+0-9.eE]+)", "input_throughput"),
    (r"^\s*Output token throughput \(tok/s\):\s*([-+0-9.eE]+)", "output_throughput"),
    (r"^\s*Total token throughput \(tok/s\):\s*([-+0-9.eE]+)", "total_throughput"),
    (r"^\s*Median E2E Latency \(ms\):\s*([-+0-9.eE]+)", "median_e2e_latency_ms"),
    (r"^\s*Median TTFT \(ms\):\s*([-+0-9.eE]+)", "median_ttft_ms"),
    (r"^\s*Median TPOT \(ms\):\s*([-+0-9.eE]+)", "median_tpot_ms"),
    (r"^\s*Median ITL \(ms\):\s*([-+0-9.eE]+)", "median_itl_ms"),
]
JSONL_METRICS = [
    "request_throughput", "input_throughput", "output_throughput", "total_throughput",
    "median_e2e_latency_ms", "median_ttft_ms", "median_tpot_ms", "median_itl_ms",
]
WORK_KEYS = ["completed", "total_output_tokens"]

_FLAG_RE = re.compile(r"(?:^|[\s,\[(|{])(--[A-Za-z0-9][A-Za-z0-9_-]*)")
_FLAG_CACHE: Dict[Tuple[Any, ...], Set[str]] = {}


def as_cmd(cmd: Cmd) -> List[str]:
    if isinstance(cmd, str):
        return shlex.split(cmd)
    return [str(c) for c in cmd]


def split_launcher(cmd: Cmd) -> Tuple[List[str], List[str]]:
    """Split ``python3 -m pkg.mod --a 1`` into (launcher, args) at the first ``--`` token."""
    c = as_cmd(cmd)
    for i, tok in enumerate(c):
        if tok.startswith("--"):
            return c[:i], c[i:]
    return c, []


def cmd_flags(cmd: Cmd) -> List[str]:
    _, args = split_launcher(cmd)
    return [a.split("=", 1)[0] for a in args if a.startswith("--") and len(a) > 2]


def cmd_value(cmd: Cmd, flag: str) -> Optional[str]:
    c = as_cmd(cmd)
    for i, tok in enumerate(c):
        if tok == flag and i + 1 < len(c):
            return c[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def make_request_file(path: str, n: int, isl: int, osl: int, seed: int,
                      vocab: int = 32000) -> str:
    """Freeze a workload: ``n`` requests of exactly ``isl`` random token ids / ``osl`` outputs.

    Uses only ``getrandbits`` of the Mersenne Twister (stable across Python versions), so
    the same arguments always produce the same bytes.  Returns the file hash.
    """
    low = 100 if vocab > 1000 else 0  # keep clear of special / control token ids
    span = vocab - low
    if span <= 0:
        raise ValueError("vocab too small")
    rng = random.Random(seed)
    lines = []
    for i in range(n):
        ids = [low + rng.getrandbits(32) % span for _ in range(isl)]
        lines.append(json.dumps({"idx": i, "input_ids": ids, "input_len": isl, "output_len": osl},
                                separators=(",", ":")))
    util.write_text(path, "\n".join(lines) + "\n")
    return util.sha256_file(path) or ""


def port_free(host: str, port: int) -> bool:
    """True when nothing listens on ``port`` and we could bind it ourselves."""
    for h in {"127.0.0.1", host or "127.0.0.1"}:
        if h == "0.0.0.0":
            h = "127.0.0.1"
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.5)
        try:
            if s.connect_ex((h, port)) == 0:
                return False
        except OSError:
            pass
        finally:
            s.close()
    for h in ("0.0.0.0", host or "0.0.0.0"):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # Servers bind with SO_REUSEADDR, so TIME_WAIT leftovers must not count as busy.
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((h, port))
        except OSError as e:
            if e.errno == errno.EADDRINUSE:
                return False
        finally:
            s.close()
    return True


def _proc_stat(pid: int) -> Optional[Tuple[str, int, int, int]]:
    """(state, pgrp, session, cpu ticks incl. reaped children) from /proc/<pid>/stat."""
    try:
        with open("/proc/%d/stat" % pid) as f:
            data = f.read()
    except OSError:
        return None
    rest = data.rpartition(")")[2].split()
    try:
        # rest[0] = state(3), rest[2] = pgrp(5), rest[3] = session(6), rest[11..14] = utime..cstime
        return rest[0], int(rest[2]), int(rest[3]), sum(int(x) for x in rest[11:15])
    except (IndexError, ValueError):
        return None


def group_procs(pgid: int) -> Dict[int, int]:
    """Live (non-zombie) processes in process group / session ``pgid`` -> cpu ticks."""
    out: Dict[int, int] = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for name in names:
        if not name.isdigit():
            continue
        st = _proc_stat(int(name))
        if st is None:
            continue
        state, pgrp, sess, ticks = st
        if state == "Z":
            continue
        if pgrp == pgid or sess == pgid:
            out[int(name)] = ticks
    return out


def dir_signature(paths: Iterable[str], cap: int = 20000) -> Tuple[Any, ...]:
    """Cheap change detector for JIT / compile cache dirs: (files, bytes, newest mtime)."""
    sig = []
    for p in paths:
        p = os.path.expanduser(p)
        if not os.path.exists(p):
            sig.append((p, None))
            continue
        n = size = 0
        newest = 0.0
        for root, dirs, files in os.walk(p):
            try:
                newest = max(newest, os.stat(root).st_mtime)
            except OSError:
                pass
            for fn in files:
                n += 1
                try:
                    st = os.stat(os.path.join(root, fn))
                except OSError:
                    continue
                size += st.st_size
                newest = max(newest, st.st_mtime)
                if n >= cap:
                    break
            if n >= cap:
                break
        sig.append((p, n, size, newest))
    return tuple(sig)


def _pid_of(entry: Any) -> Optional[int]:
    if isinstance(entry, dict):
        entry = entry.get("pid")
    try:
        return int(entry)
    except (TypeError, ValueError):
        return None


def _last_record(text: str, jsonl_text: str, keys: Sequence[str]) -> Optional[Dict[str, Any]]:
    """The last JSON object with one of ``keys``: from the client's output file, else from its console."""
    for src in (jsonl_text, text):
        rec = None
        for line in (src or "").splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict) and any(k in obj for k in keys):
                    rec = obj
        if rec is not None:
            return rec
    return None


def parse_bench_work(text: str, case: str, jsonl_text: str = "", default_metric: str = "value"
                     ) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]]]:
    """(work counters, declared intensity) of one bench run. DD_WORK lines win; else the request and token
    counts SGLang's client reports, so a server that drops requests is caught without extra setup."""
    from drdoom.ledger import protocol

    res = protocol.parse(text)
    work = protocol.unit_work(res)
    if not work:
        rec = _last_record(text, jsonl_text, WORK_KEYS) or {}
        work = {"%s/%s" % (case, k): float(rec[k]) for k in WORK_KEYS
                if isinstance(rec.get(k), (int, float)) and not isinstance(rec.get(k), bool)}
    return work, protocol.unit_intensity(res, default_metric)


def parse_bench_output(text: str, case: str, jsonl_text: str = "", default_metric: str = "value",
                       rank_agg: str = "max") -> Dict[str, float]:
    """DD_METRIC lines win; else the last SGLang JSONL record; else the console summary."""
    from drdoom.ledger import protocol

    res = protocol.parse(text)
    if res.metrics:
        vals, _errs = protocol.unit_values(res, default_metric, rank_agg)
        return vals
    rec = _last_record(text, jsonl_text, JSONL_METRICS) or {}
    out = {"%s/%s" % (case, k): float(rec[k]) for k in JSONL_METRICS
           if isinstance(rec.get(k), (int, float)) and not isinstance(rec.get(k), bool)}
    if out:
        return out
    for pat, name in CONSOLE_METRICS:
        m = re.search(pat, text, re.M)
        if m:
            try:
                out["%s/%s" % (case, name)] = float(m.group(1))
            except ValueError:
                pass
    return out


class ServingAdapter:
    """Framework-neutral server lifecycle.  Subclasses override the class attributes."""

    name = "generic"
    launcher: List[str] = []
    ready_regex = r"ready"
    health_path = "/health_generate"
    error_regexes: List[str] = [r"Traceback \(most recent call last\)"]
    removed_flags: Dict[str, str] = {}
    jit_patterns: List[str] = DEFAULT_JIT_PATTERNS
    make_request_file = staticmethod(make_request_file)

    def __init__(self, cfg: Dict[str, Any], run_dir: str, env: Optional[Dict[str, str]] = None,
                 gpus: Optional[List[Any]] = None, snapshot_fn: Optional[Callable[[], Any]] = None,
                 clock: Any = time) -> None:
        self.cfg = util.deep_merge(DEFAULTS, cfg or {})
        self.run_dir = run_dir
        self.env = dict(env or {})
        self.gpus = list(gpus or [])
        self._snapshot_fn = snapshot_fn
        self.clock = clock
        self.port = int(self.cfg["port"])
        self.proc: Optional[subprocess.Popen] = None
        self.pgid: Optional[int] = None
        self.log_path: Optional[str] = None
        self.lifecycles = 0
        self.group_pids: Set[int] = set()
        self.baseline_vram: Dict[Any, float] = {}
        self.ready_s: Optional[float] = None
        self.outcome: Optional[str] = None
        self.outcome_reason: Optional[str] = None
        self.last_bench: Dict[str, Any] = {}
        self.last_stop: Dict[str, Any] = {}
        self._bench_n = 0
        self._t_start = 0.0
        self._log_off = 0
        self._log_partial = ""
        self._ready_line = False
        self._error_line: Optional[str] = None
        os.makedirs(run_dir, exist_ok=True)

    # ------------------------------------------------------------------ helpers
    def _now(self) -> float:
        return self.clock.time()

    def _sleep(self, s: float) -> None:
        self.clock.sleep(s)

    def snapshot(self) -> Optional[Dict[str, Any]]:
        """Machine snapshot (DESIGN §5) or None when telemetry is unavailable."""
        fn = self._snapshot_fn
        if fn is None:
            try:
                from drdoom.lab import machine

                fn = machine.snapshot
            except Exception:  # machine telemetry is optional for the lifecycle
                return None
        try:
            snap = fn()
        except Exception:
            return None
        if not isinstance(snap, dict) or not snap.get("ok"):
            return None
        return snap

    def leased_gpus(self, snap: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not snap:
            return []
        keys = set()
        for g in self.gpus:
            if isinstance(g, dict):
                keys.update(str(g[k]) for k in ("index", "bdf", "uuid") if g.get(k) is not None)
            else:
                keys.add(str(g))
        return [g for g in snap.get("gpus", [])
                if any(str(g.get(k)) in keys for k in ("index", "bdf", "uuid") if g.get(k) is not None)]

    @staticmethod
    def _gpu_key(g: Dict[str, Any]) -> Any:
        return g.get("bdf") or g.get("uuid") or g.get("index")

    def full_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        env.update({k: str(v) for k, v in self.env.items()})
        env.setdefault("PYTHONUNBUFFERED", "1")
        if (self.cfg.get("set_visible_devices") and self.gpus and "HIP_VISIBLE_DEVICES" not in self.env
                and all(isinstance(g, int) for g in self.gpus)):
            env["HIP_VISIBLE_DEVICES"] = ",".join(str(g) for g in self.gpus)
        return env

    def client_host(self) -> str:
        h = str(self.cfg.get("host") or "127.0.0.1")
        return "127.0.0.1" if h in ("0.0.0.0", "::", "") else h

    @property
    def base_url(self) -> str:
        return "http://%s:%d" % (self.client_host(), self.port)

    def health_ok(self) -> bool:
        path = self.cfg.get("health_path") or self.health_path
        try:
            with urllib.request.urlopen(self.base_url + path,
                                        timeout=float(self.cfg["health_timeout_s"])) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def watch_dirs(self) -> List[str]:
        return list(self.cfg.get("watch_dirs") or [])

    def jit_regexes(self) -> List[str]:
        return list(self.cfg.get("jit_patterns") or self.jit_patterns)

    # ------------------------------------------------------------------ dry run
    def probe_flags(self, launcher_cmd: Cmd) -> Set[str]:
        """Flags supported by ``<launcher> --help`` (cached per launcher + PYTHONPATH)."""
        launcher, _ = split_launcher(launcher_cmd)
        env = self.full_env()
        key = (tuple(launcher), env.get("PYTHONPATH", ""))
        if key in _FLAG_CACHE:
            return set(_FLAG_CACHE[key])
        try:
            r = subprocess.run(launcher + ["--help"], capture_output=True, text=True, env=env,
                               timeout=float(self.cfg["help_timeout_s"]))
            text = (r.stdout or "") + "\n" + (r.stderr or "")
            flags = set(_FLAG_RE.findall(text)) if r.returncode == 0 else set()
        except (OSError, subprocess.TimeoutExpired):
            flags = set()
        if flags:
            _FLAG_CACHE[key] = flags
        return set(flags)

    def dry_run(self, launch_cmd: Cmd) -> List[str]:
        """Problems that would make the launch fail or the measurement wrong (empty = ok)."""
        problems: List[str] = []
        supported = self.probe_flags(launch_cmd)
        flags = cmd_flags(launch_cmd)
        for f in flags:
            if f in self.removed_flags:
                problems.append("removed_flag: %s (%s)" % (f, self.removed_flags[f]))
        if not supported:
            problems.append("flag_probe_failed: `%s --help` listed no flags"
                            % " ".join(split_launcher(launch_cmd)[0]))
        else:
            for f in flags:
                if f not in supported and f not in self.removed_flags and f != "--help":
                    problems.append("unknown_flag: %s" % f)
        port = cmd_value(launch_cmd, "--port")
        ports = [int(port) if port and port.isdigit() else self.port]
        ports += [int(p) for p in self.cfg.get("extra_ports") or []]
        for p in ports:
            if not port_free(str(self.cfg.get("host")), p):
                problems.append("port_busy: %d" % p)
        for mf in ("--model-path", "--model"):
            mp = cmd_value(launch_cmd, mf)
            if mp and (mp.startswith(("/", "./", "../", "~"))) and not os.path.exists(os.path.expanduser(mp)):
                problems.append("model_path_missing: %s" % mp)
        snap = self.snapshot()
        if snap:
            tol = float(self.cfg.get("idle_vram_gb", 4.0))
            for g in self.leased_gpus(snap):
                if (g.get("util") or 0) > float(self.cfg.get("idle_util", 5.0)) or \
                        (g.get("vram_gb") or 0) > tol:
                    problems.append("device_busy: gpu %s util=%s vram_gb=%s"
                                    % (g.get("index"), g.get("util"), g.get("vram_gb")))
        return problems

    # ------------------------------------------------------------------ start / ready
    def start(self, launch_cmd: Cmd) -> subprocess.Popen:
        if self.proc is not None and self.proc.poll() is None:
            raise RuntimeError("server already running (pid %d)" % self.proc.pid)
        cmd = as_cmd(launch_cmd)
        port = cmd_value(cmd, "--port")
        if port and port.isdigit():
            self.port = int(port)
        self.lifecycles += 1
        n = self.lifecycles
        self.log_path = os.path.join(self.run_dir, "server-%02d.log" % n)
        util.write_text(os.path.join(self.run_dir, "server-%02d.cmd.txt" % n),
                        " ".join(shlex.quote(c) for c in cmd) + "\n")
        snap = self.snapshot()
        self.baseline_vram = {self._gpu_key(g): float(g.get("vram_gb") or 0.0)
                              for g in self.leased_gpus(snap)}
        self._log_off = 0
        self._log_partial = ""
        self._ready_line = False
        self._error_line = None
        self.ready_s = None
        self.outcome = None
        self.outcome_reason = None
        self.group_pids = set()
        logf = open(self.log_path, "wb")
        try:
            self.proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, env=self.full_env(),
                                         cwd=self.cfg.get("cwd") or None, start_new_session=True)
        finally:
            logf.close()
        self.pgid = self.proc.pid
        self.group_pids.add(self.proc.pid)
        self._t_start = self._now()
        return self.proc

    def _scan_log(self) -> int:
        """Consume new complete log lines; returns current log size."""
        assert self.log_path
        try:
            size = os.path.getsize(self.log_path)
        except OSError:
            return 0
        if size > self._log_off:
            with open(self.log_path, "rb") as f:
                f.seek(self._log_off)
                data = f.read(size - self._log_off)
            self._log_off += len(data)
            text = self._log_partial + data.decode("utf-8", "replace")
            lines = text.split("\n")
            self._log_partial = lines.pop()
            self._check_lines(lines)
        return size

    def _check_lines(self, lines: List[str]) -> None:
        ready = re.compile(self.cfg.get("ready_regex") or self.ready_regex)
        errs = [re.compile(p, re.M) for p in (self.cfg.get("error_regexes") or self.error_regexes)]
        for line in lines:
            if not self._ready_line and ready.search(line):
                self._ready_line = True
            if self._error_line is None and any(p.search(line) for p in errs):
                self._error_line = line.strip()[:300]

    def _group_ticks(self) -> int:
        if self.pgid is None:
            return 0
        procs = group_procs(self.pgid)
        self.group_pids.update(procs)
        return sum(procs.values())

    def wait_ready(self) -> str:
        """Poll until READY / CRASHED / HUNG / TIMEOUT.  Never restarts the server."""
        assert self.proc is not None, "start() first"
        poll = float(self.cfg["poll_s"])
        stall = float(self.cfg["stall_s"])
        startup = float(self.cfg["startup_s"])
        snap_iv = float(self.cfg["snapshot_interval_s"])
        util_thr = float(self.cfg["util_progress"])
        watch = self.watch_dirs()
        last_size = -1
        last_ticks = -1
        last_sig: Any = None
        last_progress = self._t_start
        next_slow = self._t_start  # snapshot / dir walk are throttled
        progress: Dict[str, float] = {}
        while True:
            now = self._now()
            size = self._scan_log()
            exited = self.proc.poll()
            if exited is not None:
                if self._log_partial:
                    self._check_lines([self._log_partial])
                    self._log_partial = ""
                return self._finish(CRASHED, self._error_line or "process exited rc=%s" % exited)
            if self._error_line is not None:
                return self._finish(CRASHED, self._error_line)
            if self._ready_line and self.health_ok():
                self.ready_s = round(now - self._t_start, 3)
                return self._finish(READY, None)
            # Progress signals: any one moving resets the stall clock.
            if size != last_size:
                last_size = size
                last_progress = now
                progress["log"] = now
            ticks = self._group_ticks()
            if ticks != last_ticks:
                last_ticks = ticks
                last_progress = now
                progress["cpu"] = now
            if now >= next_slow:
                next_slow = now + snap_iv
                snap = self.snapshot()
                if any((g.get("util") or 0) > util_thr for g in self.leased_gpus(snap)):
                    last_progress = now
                    progress["gpu"] = now
                if watch:
                    sig = dir_signature(watch)
                    if sig != last_sig:
                        if last_sig is not None:
                            last_progress = now
                            progress["cache"] = now
                        last_sig = sig
            if now - self._t_start >= startup:
                return self._finish(TIMEOUT, "startup_s=%s exceeded" % startup)
            if now - last_progress >= stall:
                return self._finish(HUNG, "no progress for %.1fs (log, cpu, gpu, cache dirs); last: %s"
                                    % (now - last_progress,
                                       {k: round(v - self._t_start, 2) for k, v in progress.items()}))
            self._sleep(poll)

    def _finish(self, outcome: str, reason: Optional[str]) -> str:
        self.outcome = outcome
        self.outcome_reason = reason
        return outcome

    def ready_evidence(self, log_text: str) -> Tuple[Dict[str, Any], List[str]]:
        """Framework hook after READY: (evidence, problems).  Problems make the unit an error."""
        return {}, []

    # ------------------------------------------------------------------ bench
    def _server_log_size(self) -> int:
        try:
            return os.path.getsize(self.log_path) if self.log_path else 0
        except OSError:
            return 0

    def _read_range(self, path: str, start: int, end: int) -> str:
        if end <= start:
            return ""
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(end - start).decode("utf-8", "replace")

    def run_bench(self, bench_cmd: Cmd, timeout: Optional[float] = None,
                  case: Optional[str] = None) -> Dict[str, float]:
        """Run one bench client; returns {"case/metric": value}.  Details in ``last_bench``."""
        cmd = as_cmd(bench_cmd)
        case = case or str(self.cfg.get("case") or "serving")
        timeout = float(timeout if timeout is not None else self.cfg["bench_s"])
        self._bench_n += 1
        log = os.path.join(self.run_dir, "bench-%02d-%02d.log" % (self.lifecycles, self._bench_n))
        out_file = cmd_value(cmd, "--output-file")
        if out_file and not os.path.isabs(out_file):
            out_file = os.path.join(self.cfg.get("cwd") or os.getcwd(), out_file)
        out_off = os.path.getsize(out_file) if out_file and os.path.exists(out_file) else 0
        srv0 = self._server_log_size()
        t0 = self._now()
        timed_out = False
        with open(log, "wb") as f:
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 env=self.full_env(), cwd=self.cfg.get("cwd") or None,
                                 start_new_session=True)
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
                rc = p.wait()
        dur = self._now() - t0
        srv1 = self._server_log_size()
        window = self._read_range(self.log_path, srv0, srv1) if self.log_path else ""
        pats = [re.compile(x) for x in self.jit_regexes()]
        jit = [ln.strip()[:200] for ln in window.splitlines() if any(p.search(ln) for p in pats)]
        text = util.read_text(log)
        jsonl = ""
        if out_file and os.path.exists(out_file):
            jsonl = self._read_range(out_file, out_off, os.path.getsize(out_file))
        values = parse_bench_output(text, case, jsonl, str(self.cfg.get("default_metric") or "value"),
                                    str(self.cfg.get("rank_agg") or "max"))
        work, intensity = parse_bench_work(text, case, jsonl, str(self.cfg.get("default_metric") or "value"))
        self.last_bench = {"rc": rc, "timed_out": timed_out, "duration_s": round(dur, 3), "log": log,
                           "work": work, "intensity": intensity,
                           "jit_in_window": jit[:20], "values": values}
        return values

    # ------------------------------------------------------------------ stop / release
    def stop(self) -> Dict[str, Any]:
        """SIGTERM the group, SIGKILL after stop_s, then confirm the devices were released."""
        info: Dict[str, Any] = {"stopped": False, "killed": False, "survivors": [],
                                "released": None, "tainted": []}
        if self.proc is None or self.pgid is None:
            self.last_stop = info
            return info
        self._group_ticks()
        t0 = self._now()
        stop_s = float(self.cfg["stop_s"])
        poll = min(float(self.cfg["poll_s"]), 0.2)

        def alive() -> Dict[int, int]:
            self.proc.poll()  # reap the leader so it does not linger as a zombie
            return group_procs(self.pgid)  # type: ignore[arg-type]

        try:
            os.killpg(self.pgid, signal.SIGTERM)
        except OSError:
            pass
        while alive() and self._now() - t0 < stop_s:
            self._sleep(poll)
        if alive():
            info["killed"] = True
            try:
                os.killpg(self.pgid, signal.SIGKILL)
            except OSError:
                pass
            t1 = self._now()
            while alive() and self._now() - t1 < 10:
                self._sleep(poll)
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        info["survivors"] = sorted(alive())
        info["stopped"] = not info["survivors"]
        info["stop_s"] = round(self._now() - t0, 3)
        rel = self.check_release()
        info.update(rel)
        if info["survivors"] and self.gpus and not info["tainted"]:
            info["tainted"] = list(self.gpus)
            info["released"] = False
        self.last_stop = info
        return info

    def check_release(self) -> Dict[str, Any]:
        """Wait up to release_s for leased GPUs to drop our pids and return to baseline VRAM."""
        deadline = self._now() + float(self.cfg["release_s"])
        tol = float(self.cfg["vram_tol_gb"])
        poll = float(self.cfg["poll_s"])
        while True:
            snap = self.snapshot()
            if snap is None:
                return {"released": None, "tainted": [], "release_detail": "telemetry unavailable"}
            bad = []
            for g in self.leased_gpus(snap):
                pids = {_pid_of(p) for p in g.get("pids") or []}
                ours = sorted(p for p in pids & self.group_pids if p is not None)
                base = self.baseline_vram.get(self._gpu_key(g))
                vram = g.get("vram_gb")
                high = base is not None and vram is not None and float(vram) > base + tol
                if ours or high:
                    bad.append((g, ours, vram, base))
            if not bad:
                return {"released": True, "tainted": []}
            if self._now() >= deadline:
                tainted = [g.get("index") if g.get("index") is not None else self._gpu_key(g)
                           for g, _, _, _ in bad]
                detail = ["gpu %s pids=%s vram_gb=%s baseline=%s" % (g.get("index"), o, v, b)
                          for g, o, v, b in bad]
                return {"released": False, "tainted": tainted, "release_detail": detail}
            self._sleep(poll)

    # ------------------------------------------------------------------ unit
    def unit(self, launch_cmd: Cmd, bench_cmd: Cmd, warmup: Optional[int] = None,
             timed: Optional[int] = None, case: Optional[str] = None) -> Dict[str, Any]:
        """One lifecycle -> unit result shaped like the cmd adapter's (DESIGN §7)."""
        warmup = int(self.cfg["warmup"] if warmup is None else warmup)
        timed = int(self.cfg["timed"] if timed is None else timed)
        lc: Dict[str, Any] = {"ready_s": None, "outcome": None, "tainted": [], "benches": []}
        res: Dict[str, Any] = {"status": "error", "void_reason": None, "error": None, "values": {},
                               "work": {}, "intensity": {},
                               "log": None, "lifecycle": lc}
        if self.cfg.get("dry_run"):
            problems = self.dry_run(launch_cmd)
            if problems:
                lc["outcome"] = "DRY_RUN_FAILED"
                lc["problems"] = problems
                res["error"] = "dry_run: " + "; ".join(problems)
                return res
        t0 = self._now()
        self.start(launch_cmd)
        res["log"] = self.log_path
        try:
            outcome = self.wait_ready()
            lc["outcome"] = outcome
            lc["ready_s"] = self.ready_s
            if outcome != READY:
                res["error"] = "%s: %s" % (outcome, self.outcome_reason)
                return res
            evidence, problems = self.ready_evidence(util.read_text(self.log_path or ""))
            lc["evidence"] = evidence
            if problems:
                res["error"] = "evidence: " + "; ".join(problems)
                return res
            runs: List[Dict[str, float]] = []
            jit_hits: List[str] = []
            for i in range(warmup + timed):
                is_timed = i >= warmup
                vals = self.run_bench(bench_cmd, case=case)
                b = dict(self.last_bench, timed=is_timed)
                b.pop("values", None)
                lc["benches"].append(b)
                if self.proc is not None and self.proc.poll() is not None:
                    res["error"] = "server_died during bench (rc=%s)" % self.proc.returncode
                    return res
                if b["timed_out"] or b["rc"] != 0 or not vals:
                    res["error"] = "bench_failed: rc=%s timed_out=%s values=%d log=%s" % (
                        b["rc"], b["timed_out"], len(vals), b["log"])
                    return res
                if is_timed:
                    runs.append(vals)
                    for k, v in b["work"].items():
                        res["work"][k] = res["work"].get(k, 0.0) + v
                    res["intensity"].update(b["intensity"])
                    jit_hits += b["jit_in_window"]
            keys = sorted({k for r in runs for k in r})
            res["values"] = {k: util.median([r.get(k) for r in runs]) for k in keys}
            if jit_hits:
                res["status"] = "void"
                res["void_reason"] = "jit_in_window"
                lc["jit_lines"] = jit_hits[:20]
            else:
                res["status"] = "ok"
            return res
        finally:
            st = self.stop()
            lc["tainted"] = st.get("tainted", [])
            lc["stop"] = st
            lc["duration_s"] = round(self._now() - t0, 3)
