"""Local navigation from the passive pendant to a supervised wake host.

No commands, live-session IDs or gesture credentials cross between servers.
Only advertise a window while its owner holds the file lock. A dead process
can leave a file behind but cannot leave a live link.
"""

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from .bench_jaw import JAW_STEP_COUNTS


def _path(root: Path) -> Path:
    return root / "runs" / "sync-button" / "stationary-wake.window"


def publish_window(root: Path, port: int, trial):
    path = _path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    stream = os.fdopen(fd, "r+")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.truncate(0)
        extra = {"jaw_step_counts": JAW_STEP_COUNTS} if trial.jaw_step else {}
        json.dump({"port": port, "expires": trial.expires_at, **extra,
                   "key": hashlib.sha256(trial.id.encode()).hexdigest()}, stream)
        stream.flush()
        return stream
    except Exception:
        stream.close()
        raise


def available_window(root: Path) -> dict | None:
    try:
        fd = os.open(_path(root), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd) as stream:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                return None  # No live publisher.
            except BlockingIOError:
                record = json.loads(stream.read(256))
        port, key, expires = record["port"], record["key"], record["expires"]
        if (type(port) is int and 1024 <= port <= 65535
                and isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key)
                and type(expires) in (int, float) and math.isfinite(expires)
                and (remaining := expires - time.monotonic()) > 0):
            result = {"port": port, "key": key, "remaining_s": remaining}
            if "jaw_step_counts" in record:
                if record["jaw_step_counts"] != JAW_STEP_COUNTS:
                    return None
                result["jaw_step_counts"] = JAW_STEP_COUNTS
            return result
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    return None
