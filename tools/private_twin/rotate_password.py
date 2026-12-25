#!/usr/bin/env python3
"""Set a new gateway password in its LaunchAgent file. Run it yourself, in a terminal.

It asks for the password twice without showing it, keeps a private backup and
changes nothing else. The running gateway keeps its old password until you
restart it with the commands printed at the end. The arm controller is a separate
service and is not touched.
"""

from __future__ import annotations

import getpass
import hashlib
import os
import plistlib
import sys
import tempfile
from pathlib import Path

DEFAULT_PLIST = Path.home() / "Library/LaunchAgents/com.sim2claw.private-twin.plist"
VARIABLE = "SIM2CLAW_TWIN_PASSWORD"
MIN_LENGTH = 16


def _published_digest() -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from gateway import PUBLISHED_PASSWORD_SHA256
    finally:
        sys.path.pop(0)
    return PUBLISHED_PASSWORD_SHA256


def check_password(password: str, again: str) -> str | None:
    """Return what is wrong with the new password, or None."""
    if password != again:
        return "The two entries differ."
    if hashlib.sha256(password.encode("utf-8")).hexdigest() == _published_digest():
        return "That is the old published password."
    if len(password) < MIN_LENGTH:
        return f"Use at least {MIN_LENGTH} characters."
    if password != password.strip() or not password.isprintable():
        return "Leave out leading or trailing spaces and control characters."
    return None


def _write_private(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")  # created with mode 0600
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def set_password(plist: Path, password: str) -> Path:
    """Replace only the password, and return the backup's path."""
    original = plist.read_bytes()
    service = plistlib.loads(original)
    environment = service.get("EnvironmentVariables")
    if not isinstance(environment, dict) or VARIABLE not in environment:
        raise ValueError(f"{plist} does not set {VARIABLE}, so it is not the gateway's file.")
    backup = plist.with_name(plist.name + ".before-rotation")
    _write_private(backup, original)
    environment[VARIABLE] = password
    _write_private(plist, plistlib.dumps(service))
    return backup


def main() -> int:
    plist = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else DEFAULT_PLIST
    if not plist.is_file():
        print(f"No such file: {plist}", file=sys.stderr)
        return 2
    password = getpass.getpass("New gateway password: ")
    problem = check_password(password, getpass.getpass("Again: "))
    if problem is None:
        try:
            backup = set_password(plist, password)
        except (OSError, ValueError, plistlib.InvalidFileException) as exc:
            problem = str(exc)
    if problem is not None:
        print(f"Nothing changed. {problem}", file=sys.stderr)
        return 1
    service = f'launchctl bootout gui/$(id -u) "{plist}"; sleep 2; launchctl bootstrap gui/$(id -u) "{plist}"'
    print(f"\nSaved. Restart only the gateway to use it (this signs out every browser):\n  {service}")
    print(f"\nTo go back, restore the backup and run the same command:\n  cp -p \"{backup}\" \"{plist}\"")
    print(f"\nOnce you have signed in with the new password, delete the backup:\n  rm \"{backup}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
