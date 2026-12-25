"""Offline replay of known control failures. See evals/control_regressions/README.md."""

import subprocess
import sys
from pathlib import Path

import pytest

from evals.control_regressions import run as replay

PAIRS = [(case, run) for case in replay.CASES for run in case["runs"]]


def _params(worktree: bool):
    params = []
    for case, run in PAIRS:
        if (run["revision"] == replay.WORKTREE) != worktree:
            continue
        # Strict: fixing an open defect fails this test until cases.json says so.
        marks = () if run["meets_contract"] or not worktree else pytest.mark.xfail(
            strict=True, raises=AssertionError, reason=f"open defect: {case['summary']}"
        )
        params.append(pytest.param(case, run, id=f"{case['id']}-{run['revision'][:8]}", marks=marks))
    return params


@pytest.fixture(scope="module")
def results():
    return replay.collect()


def _observed(results, case, run):
    result = results[run["revision"]]
    if isinstance(result, replay.CommitUnavailable):
        pytest.skip(f"{run['revision']} is not in this clone; run: git fetch origin {run['revision']}")
    if isinstance(result, Exception):
        raise result
    return result[case["probe"]]


@pytest.mark.parametrize("case, run", _params(worktree=False))
def test_history_reproduces(results, case, run):
    observed = _observed(results, case, run)
    assert observed == run["observed"]
    assert (not replay.violations(case, observed)) is run["meets_contract"]


@pytest.mark.parametrize("case, run", _params(worktree=True))
def test_working_tree_meets_contract(results, case, run):
    observed = _observed(results, case, run)
    assert not replay.violations(case, observed), observed


@pytest.mark.parametrize("case", replay.CASES, ids=lambda case: case["id"])
def test_open_defects_have_not_spread(results, case):
    """An xfail above must not hide a check that used to pass."""
    for run in case["runs"]:
        if run["revision"] == replay.WORKTREE:
            assert replay.violations(case, _observed(results, case, run)) <= replay.known_violations(case)


def test_dropped_check_is_an_error():
    case = replay.CASES[0]
    partial = dict(list(case["runs"][1]["observed"].items())[:-1])
    with pytest.raises(RuntimeError):
        replay.violations(case, partial)


@pytest.mark.parametrize("call", [
    "import socket; socket.create_connection(('127.0.0.1', 9))",
    "import subprocess; subprocess.run(['true'])",
    "open('/dev/ttyACM0')",
])
def test_probes_cannot_reach_live_systems(call):
    here = Path(replay.__file__).parent
    code = f"import sys, probes; sys.addaudithook(probes._block_live_access); {call}"
    done = subprocess.run([sys.executable, "-c", code], cwd=here, capture_output=True, text=True)
    assert "offline eval blocked" in done.stderr
