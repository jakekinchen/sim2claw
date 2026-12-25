"""CI regression guard preventing re-introduction of artificial supervision/authorization gates."""

from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_RE = re.compile(
    r"physical_authorization"
    r"|PhysicalTestAuthorization"
    r"|GYROID_PHYSICAL_AUTHORIZATION_FILE"
    r"|gyroid\.physical_test_authorization"
    r"|osascript"
    r"|HIDIdleTime"
    r"|reviewed\.sha256"
)


def test_control_physical_authorization_file_stays_removed() -> None:
    assert not (REPO_ROOT / "src" / "sim2claw" / "control" / "physical_authorization.py").exists()


def test_no_artificial_gates_in_control_package() -> None:
    control_dir = REPO_ROOT / "src" / "sim2claw" / "control"
    violations: list[str] = []
    for path in sorted(control_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits = sorted(set(_FORBIDDEN_RE.findall(text)))
        if hits:
            violations.append(f"{path.relative_to(REPO_ROOT)}: {hits}")
    assert not violations, "Forbidden artificial gate symbols in sim2claw.control:\n" + "\n".join(violations)
