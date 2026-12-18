"""Small stdlib helpers shared by all doom modules."""
from __future__ import annotations

import contextlib
import copy
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from typing import Any, Dict, Iterator, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def now_iso() -> str:
    import datetime

    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def now_ts() -> float:
    return time.time()


def sha256_bytes(data: bytes, n: int = 16) -> str:
    return hashlib.sha256(data).hexdigest()[:n]


def sha256_text(text: str, n: int = 16) -> str:
    return sha256_bytes(text.encode("utf-8"), n)


def sha256_file(path: str, n: int = 16) -> Optional[str]:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_obj(obj: Any, n: int = 16) -> str:
    return sha256_text(canonical_json(obj), n)


def read_json(path: str, default: Any = None) -> Any:
    if not os.path.exists(path):
        return copy.deepcopy(default)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj: Any) -> None:
    write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n")


def write_text(path: str, text: str) -> None:
    """Atomic write: temp file in the same directory, then rename."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-", suffix=os.path.basename(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def read_text(path: str, default: str = "") -> str:
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _step(cur: Any, part: str) -> Any:
    """One path component: dict key, or integer index into a list."""
    if isinstance(cur, dict):
        return cur.get(part, _MISSING)
    if isinstance(cur, list) and re.fullmatch(r"-?\d+", part):
        i = int(part)
        return cur[i] if -len(cur) <= i < len(cur) else _MISSING
    return _MISSING


_MISSING = object()


def get_path(obj: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = obj
    for part in dotted.split("."):
        cur = _step(cur, part)
        if cur is _MISSING:
            return default
    return cur


def set_path(obj: Dict[str, Any], dotted: str, value: Any) -> None:
    """Set ``a.b.0.c``: dict keys are created as needed, list items are addressed by index.
    Never replaces an existing non-container value or list on the way (that would drop data)."""
    parts = dotted.split(".")
    cur: Any = obj
    for n, part in enumerate(parts[:-1]):
        nxt = _step(cur, part)
        if nxt is _MISSING:
            if not isinstance(cur, dict):
                raise ValueError("%s: no item %r in %s" % (dotted, part, type(cur).__name__))
            nxt = cur[part] = {}
        elif not isinstance(nxt, (dict, list)):
            raise ValueError("%s: %s is a %s, not an object or list" % (
                dotted, ".".join(parts[:n + 1]), type(nxt).__name__))
        cur = nxt
    last = parts[-1]
    if isinstance(cur, list):
        if not re.fullmatch(r"-?\d+", last) or not -len(cur) <= int(last) < len(cur):
            raise ValueError("%s: %r is not an index of a %d-item list" % (dotted, last, len(cur)))
        cur[int(last)] = value
    else:
        cur[last] = value


def parse_value(text: str) -> Any:
    """Parse a CLI value: JSON if possible, else the raw string."""
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text


@contextlib.contextmanager
def file_lock(path: str, exclusive: bool = True, blocking: bool = True) -> Iterator[Optional[int]]:
    """flock-based lock; released automatically when the process dies."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    flags = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    if not blocking:
        flags |= fcntl.LOCK_NB
    try:
        try:
            fcntl.flock(fd, flags)
        except BlockingIOError:
            os.close(fd)
            yield None
            return
        yield fd
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(fd)


_SLUG = re.compile(r"[^A-Za-z0-9._-]+")


def slug(text: str, maxlen: int = 48) -> str:
    s = _SLUG.sub("-", text.strip()).strip("-")
    return (s or "x")[:maxlen]


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    m = n // 2
    return xs[m] if n % 2 else (xs[m - 1] + xs[m]) / 2.0


def percentile(xs, q: float):
    xs = sorted(xs)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def geomean(xs):
    import math

    xs = [x for x in xs if x is not None and x > 0]
    if not xs:
        return None
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def fmt_pct(r: Optional[float]) -> str:
    if r is None:
        return "n/a"
    return "%+.1f%%" % ((r - 1.0) * 100.0)
