"""Bounded transient filesystem retry utilities and atomic JSON writers."""
from pathlib import Path as BasePath
import errno
import hashlib
import json
import os
import threading
import time

TRANSIENT = {errno.EIO, errno.ESTALE, errno.EAGAIN, errno.ETIMEDOUT}
EVENTS = []
LOCAL = threading.local()
LOCK = threading.Lock()
SERIAL = 0
PROGRESS = {}


def event(kind, path, exc, attempt=None):
    with LOCK:
        EVENTS.append(
            dict(
                kind=kind,
                path=str(path),
                errno=getattr(exc, "errno", None),
                error=str(exc),
                attempt=attempt,
                time=time.time(),
            )
        )


def retry(fn, label):
    if getattr(LOCAL, "retrying", False):
        return fn()
    LOCAL.retrying = True
    try:
        for i in range(6):
            try:
                return fn()
            except OSError as exc:
                if exc.errno not in TRANSIENT:
                    raise
                event("bounded_transient_io", label, exc, i + 1)
                if i == 5:
                    raise
                time.sleep(min(2, 0.1 * 2**i))
    finally:
        LOCAL.retrying = False


class SafePath(type(BasePath())):
    def read_bytes(self):
        return retry(lambda: BasePath.read_bytes(self), self)

    def read_text(self, *a, **k):
        return retry(lambda: BasePath.read_text(self, *a, **k), self)

    def stat(self, *a, **k):
        return retry(lambda: BasePath.stat(self, *a, **k), self)

    def exists(self):
        return retry(lambda: BasePath.exists(self), self)

    def open(self, *a, **k):
        return retry(lambda: BasePath.open(self, *a, **k), self)


def read_json(p):
    return retry(lambda: json.loads(SafePath(p).read_bytes()), p)


def sha(p):
    def run():
        h = hashlib.sha256()
        with BasePath(p).open("rb") as f:
            for b in iter(lambda: f.read(4 << 20), b""):
                h.update(b)
        return h.hexdigest()

    return retry(run, p)


def write_bytes(p, data, immutable=False, replace=None, fsync=None):
    global SERIAL
    p = SafePath(p)
    replace = replace or os.replace
    fsync = fsync or os.fsync

    def commit():
        global SERIAL
        p.parent.mkdir(exist_ok=True, parents=True)
        if p.exists():
            old = p.read_bytes()
            if old == data:
                return
            assert not immutable, ("immutable target differs; never overwrite accepted answer", str(p))
        with LOCK:
            SERIAL += 1
            seq = SERIAL
        q = p.with_name(p.name + ".%d.%d.pending" % (os.getpid(), seq))
        with q.open("xb") as f:
            assert f.write(data) == len(data)
            f.flush()
            fsync(f.fileno())
        replace(q, p)

    return retry(commit, p)


def json_bytes(v):
    return (json.dumps(v, ensure_ascii=False, allow_nan=False) + "\n").encode()


def put(p, v):
    p = SafePath(p)
    try:
        return write_bytes(
            p,
            json_bytes(v),
            immutable=any(
                x in p.parts for x in ["responses", "CPU_CASES", "rows", "cache_retired", "audit_records"]
            ),
        )
    except OSError as exc:
        if p.name != "CURRENT.json" or exc.errno not in TRANSIENT:
            raise
        event("optional_progress_write_deferred", p, exc)


def progress(p):
    p = SafePath(p)
    try:
        value = read_json(p) if p.exists() else {}
        PROGRESS[str(p)] = value
        return value
    except (OSError, json.JSONDecodeError) as exc:
        if isinstance(exc, OSError) and exc.errno not in TRANSIENT:
            raise
        event("optional_progress_read_unavailable", p, exc)
        return PROGRESS.get(str(p), {})


def flush(root):
    if not EVENTS:
        return
    p = SafePath(root) / "IO_RECOVERY_EVENTS" / ("%d.json" % os.getpid())
    try:
        write_bytes(p, json_bytes(dict(events=list(EVENTS), time=time.time())))
    except OSError:
        pass


def required_json(p):
    for attempt in range(31):
        try:
            return read_json(p)
        except FileNotFoundError:
            if attempt == 30:
                raise
            time.sleep(2)
