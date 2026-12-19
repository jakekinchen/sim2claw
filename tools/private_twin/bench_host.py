"""Mac foreground host. No listener, no credentials, no queued work, no device reads at startup."""

from __future__ import annotations

import fcntl
import hashlib
import os
import socket
import subprocess
import time
import uuid
from pathlib import Path

from grab_service import HERE, JOBS, ROOT, read


def run(job: Path, action: str):
    env = {
        k: v
        for k, v in os.environ.items()
        if k in ("HOME", "TMPDIR", "USER", "LANG", "LOGNAME")
    }
    env.update(
        PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
    )
    command = [
        str(ROOT / ".venv/bin/python"),
        str(HERE / "grab_worker.py"),
        job.name,
    ]
    if action == "scan":
        command = [
            str(Path.home() / ".local/bin/training-ram"),
            "run",
            "--gib",
            "5",
            "--",
        ] + command
    with (job / "log").open("xb") as f:
        p = subprocess.run(
            command,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env,
            close_fds=True,
            check=False,
        )

    return p.returncode


def receive():
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
        stream.settimeout(2)
        stream.connect(str(JOBS / "dispatch.sock"))
        ticket = stream.makefile("rb").readline(160)
        if len(ticket) != 101:
            raise ValueError("Invalid dispatch.")
        job = JOBS / str(uuid.UUID(ticket[:36].decode()))
        request = job / "request.json"
        data = read(request)
        if (
            not 0 <= time.time() - data["issued"] < 4
            or data["action"] not in ("scan", "transfer", "park", "look")
            or data["id"] != job.name
            or job.is_symlink()
            or request.is_symlink()
            or hashlib.sha256(request.read_bytes()).hexdigest().encode()
            != ticket[36:-1]
        ):
            raise ValueError("Stale or mismatched dispatch.")
        print(data["action"], job.name, flush=True)
        rc = run(job, data["action"])
        stream.sendall(str(rc).encode() + b"\n")


def main():
    JOBS.mkdir(exist_ok=True, parents=True, mode=0o700)
    if JOBS.stat().st_uid != os.getuid() or JOBS.stat().st_mode & 0o077:
        raise SystemExit("Expected an owner-private working directory.")
    with (JOBS / "foreground.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Pawn lab is already running.") from None
        print(
            "Pawn lab is available. Keep this window open for phone scans and supervised moves.",
            flush=True,
        )
        while True:
            if (JOBS / "dispatch.sock").exists():
                try:
                    receive()
                except (OSError, ValueError, KeyError) as e:
                    print(type(e).__name__, str(e)[:140], flush=True)
            time.sleep(0.15)


if __name__ == "__main__":
    main()
