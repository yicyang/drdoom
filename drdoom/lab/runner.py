"""Run commands with process-group timeouts, clean bytecode, and recorded logs."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from typing import Dict, List, Optional

from drdoom import util

KILL_GRACE_S = float(os.environ.get("DRDOOM_KILL_GRACE_S", "15"))


def _die_with_parent() -> None:
    """Child-side (preexec): ask the kernel to SIGTERM this process when doom dies, even by SIGKILL,
    so a unit (a bench that owns a GPU server) never outlives the doom process holding its lease."""
    try:
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGTERM), 0, 0, 0)  # PR_SET_PDEATHSIG
    except Exception:
        pass


class RunResult:
    def __init__(self, rc: Optional[int], timed_out: bool, duration_s: float, log: str, output: str):
        self.rc = rc
        self.timed_out = timed_out
        self.duration_s = duration_s
        self.log = log
        self.output = output

    @property
    def ok(self) -> bool:
        return self.rc == 0 and not self.timed_out

    def to_dict(self) -> Dict[str, object]:
        return {"rc": self.rc, "timed_out": self.timed_out, "duration_s": round(self.duration_s, 3),
                "log": self.log}


def purge_pycache(roots: List[str]) -> int:
    n = 0
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, _files in os.walk(root):
            if ".git" in dirnames:
                dirnames.remove(".git")
            if "__pycache__" in dirnames:
                shutil.rmtree(os.path.join(dirpath, "__pycache__"), ignore_errors=True)
                dirnames.remove("__pycache__")
                n += 1
    return n


def kill_group(proc: subprocess.Popen, grace_s: float = KILL_GRACE_S) -> None:
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        return
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 5)):
        try:
            os.killpg(pgid, sig)
        except OSError:
            return
        try:
            proc.wait(timeout=wait)
            # children may outlive the leader; make sure the group is gone
            try:
                os.killpg(pgid, 0)
            except OSError:
                return
        except subprocess.TimeoutExpired:
            continue


RUN_TOKEN_VAR = "DRDOOM_RUN_TOKEN"


def _marked_pids(token: str) -> List[int]:
    """Processes whose environment carries ``DRDOOM_RUN_TOKEN=token``. The variable is inherited by
    every descendant, including ones that left the unit's session (``setsid`` servers), which the
    process-group kill and PR_SET_PDEATHSIG do not reach."""
    needle = ("%s=%s" % (RUN_TOKEN_VAR, token)).encode()
    me = os.getpid()
    out: List[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return out
    for e in entries:
        if not e.isdigit() or int(e) == me:
            continue
        try:
            with open("/proc/%s/environ" % e, "rb") as f:
                if needle in f.read().split(b"\0"):
                    out.append(int(e))
        except OSError:
            continue
    return out


def reap_marked(token: str, grace_s: float = KILL_GRACE_S) -> List[int]:
    """SIGTERM every process marked with ``token``, SIGKILL the survivors after ``grace_s``."""
    pids = _marked_pids(token)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not pids:
            break
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        if sig == signal.SIGTERM:
            t0 = time.time()
            while time.time() - t0 < grace_s:
                pids = [p for p in pids if _alive(p)]
                if not pids:
                    break
                time.sleep(0.2)
    return pids


def _alive(pid: int) -> bool:
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().split(") ", 1)[1][:1] not in ("Z", "X")
    except (OSError, IndexError):
        return False


def build_env(base: Optional[Dict[str, str]] = None, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ if base is None else base)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for k, v in (extra or {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    return env


def run(cmd: str, cwd: Optional[str] = None, env: Optional[Dict[str, str]] = None,
        timeout_s: Optional[float] = None, log_path: Optional[str] = None,
        tee: bool = False) -> RunResult:
    """Run a shell command in a new session; on timeout kill the whole process group. Every process
    the command started, even one in its own session, is reaped when the command ends or is
    interrupted, so nothing outlives the lease that covered it."""
    env = dict(os.environ if env is None else env)
    token = env.setdefault(RUN_TOKEN_VAR, "%d-%s" % (os.getpid(), os.urandom(6).hex()))
    try:
        return _run(cmd, cwd, env, timeout_s, log_path, tee)
    finally:
        reap_marked(token)


def _run(cmd: str, cwd: Optional[str], env: Dict[str, str], timeout_s: Optional[float],
         log_path: Optional[str], tee: bool) -> RunResult:
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
    t0 = time.time()
    logf = open(log_path, "w", encoding="utf-8") if log_path else None
    proc = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True, text=True,
                            errors="replace", bufsize=1, preexec_fn=_die_with_parent)
    chunks: List[str] = []
    timed_out = False
    import threading

    def _reader() -> None:
        for line in proc.stdout:
            chunks.append(line)
            if logf:
                logf.write(line)
                logf.flush()
            if tee:
                print(line, end="")

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_group(proc)
    except KeyboardInterrupt:
        # also SIGTERM / SIGHUP to doom (cli.main maps them here): give the unit's own cleanup
        # (e.g. a bench's EXIT trap stopping its server) the normal grace before SIGKILL
        kill_group(proc)
        raise
    finally:
        th.join(timeout=10)
        if logf:
            logf.close()
        try:
            proc.stdout.close()
        except OSError:
            pass
    try:
        rc = proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        kill_group(proc, grace_s=1)
        rc = proc.poll()
    if timed_out:
        rc = None
    return RunResult(rc, timed_out, time.time() - t0, log_path or "", "".join(chunks))


def new_run_id(prefix: str = "r") -> str:
    return "%s%s-%04x" % (prefix, time.strftime("%Y%m%d-%H%M%S"), int.from_bytes(os.urandom(2), "big"))


def record_run(task, cmd: str, cwd: Optional[str], env: Dict[str, str], timeout_s: Optional[float],
               lane: Optional[str] = None, purge: Optional[List[str]] = None, tag: str = "run",
               log_event: bool = True, gpus: Optional[Dict[str, object]] = None,
               extra_meta: Optional[Dict[str, object]] = None) -> RunResult:
    """Run inside the task's runs/ directory and append a ``run`` event. ``gpus`` (the lease's
    indices and physical ids) is recorded in meta.json and the event, so a result can be traced
    to the GPUs that produced it."""
    if purge:
        purge_pycache(purge)
    rid = new_run_id(tag[0])
    rdir = task.mkdir("runs", rid)
    util.write_text(os.path.join(rdir, "owner.pid"), "%d\n" % os.getpid())
    util.write_text(os.path.join(rdir, "cmd.txt"), cmd + "\n")
    try:
        res = run(cmd, cwd=cwd, env=env, timeout_s=timeout_s, log_path=os.path.join(rdir, "stdout.log"))
    except BaseException:
        # interrupted (Ctrl-C / SIGTERM): close the run so liveness does not report it forever
        util.write_json(os.path.join(rdir, "meta.json"), dict({"rc": None, "timed_out": False, "interrupted": True,
                                                               "run_id": rid, "cmd": cmd, "cwd": cwd, "tag": tag,
                                                               "gpus": gpus}, **(extra_meta or {})))
        raise
    meta = dict(res.to_dict(), run_id=rid, cmd=cmd, cwd=cwd, tag=tag,
                log_hash=util.sha256_file(res.log))
    if gpus:
        meta["gpus"] = gpus
    if extra_meta:
        meta.update(extra_meta)
    util.write_json(os.path.join(rdir, "meta.json"), meta)
    res.run_id = rid  # type: ignore[attr-defined]
    res.gpus = gpus  # type: ignore[attr-defined]
    if log_event:
        task.events.append("run", meta, lane=lane)
    return res
