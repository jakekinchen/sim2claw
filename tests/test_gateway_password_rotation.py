"""The gateway password helper, on throwaway files. It never talks to launchctl."""

from __future__ import annotations

import hashlib
import importlib.util
import plistlib
import stat
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "private_twin" / "rotate_password.py"
GOOD = "correct-horse-battery"


@pytest.fixture()
def tool():
    spec = importlib.util.spec_from_file_location("rotate_password_under_test", TOOL)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def plist(tmp_path: Path) -> Path:
    path = tmp_path / "gateway.plist"
    path.write_bytes(plistlib.dumps({
        "Label": "gateway", "KeepAlive": True,
        "EnvironmentVariables": {"SIM2CLAW_TWIN_PASSWORD": "old-value", "OTHER": "kept"},
    }))
    path.chmod(0o600)
    return path


def _run(tool, monkeypatch, plist: Path, *entries: str) -> int:
    answers = iter(entries)
    monkeypatch.setattr(tool.getpass, "getpass", lambda _prompt: next(answers))
    monkeypatch.setattr(sys, "argv", ["rotate_password.py", str(plist)])
    return tool.main()


def test_changes_only_the_password_and_keeps_a_private_backup(tool, monkeypatch, plist, capsys) -> None:
    before = plist.read_bytes()
    assert _run(tool, monkeypatch, plist, GOOD, GOOD) == 0
    after = plistlib.loads(plist.read_bytes())
    expected = plistlib.loads(before)
    expected["EnvironmentVariables"]["SIM2CLAW_TWIN_PASSWORD"] = GOOD
    assert after == expected
    backup = plist.with_name(plist.name + ".before-rotation")
    assert backup.read_bytes() == before
    assert {stat.S_IMODE(p.stat().st_mode) for p in (plist, backup)} == {0o600}
    assert sorted(p.name for p in plist.parent.iterdir()) == sorted([plist.name, backup.name])
    shown = "".join(capsys.readouterr())
    assert GOOD not in shown and "old-value" not in shown


@pytest.mark.parametrize("entries", [(GOOD, GOOD + "x"), ("short", "short"), ("", ""), (GOOD + " ", GOOD + " ")])
def test_a_bad_entry_changes_nothing(tool, monkeypatch, plist, entries) -> None:
    before = plist.read_bytes()
    assert _run(tool, monkeypatch, plist, *entries) == 1
    assert plist.read_bytes() == before
    assert [p.name for p in plist.parent.iterdir()] == [plist.name]


def test_the_published_password_is_refused(tool, monkeypatch, plist) -> None:
    monkeypatch.setattr(tool, "_published_digest", lambda: hashlib.sha256(GOOD.encode()).hexdigest())
    before = plist.read_bytes()
    assert _run(tool, monkeypatch, plist, GOOD, GOOD) == 1
    assert plist.read_bytes() == before


def test_another_services_file_is_left_alone(tool, monkeypatch, tmp_path) -> None:
    other = tmp_path / "other.plist"
    other.write_bytes(plistlib.dumps({"Label": "other"}))
    before = other.read_bytes()
    assert _run(tool, monkeypatch, other, GOOD, GOOD) == 1
    assert other.read_bytes() == before
