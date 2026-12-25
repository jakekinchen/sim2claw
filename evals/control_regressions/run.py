"""Replay known control failures against historical commits and the working tree.

    uv run python -m evals.control_regressions.run
    uv run python -m evals.control_regressions.run --worktree-only

Exit codes: 0 every case matches its declared status, 1 a mismatch,
3 a historical commit is not in this clone (nothing is fetched).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASES = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))["cases"]
WORKTREE = "worktree"


class CommitUnavailable(RuntimeError):
    pass


def violations(case: dict, observed: dict[str, str]) -> set[str]:
    """Checks outside the contract. A probe that drops or adds a check is an error."""
    contract = case["contract"]
    if observed.keys() != contract.keys():
        raise RuntimeError(f"{case['id']}: checks {sorted(observed)} != {sorted(contract)}")
    return {name for name, allowed in contract.items() if observed[name] not in allowed}


def known_violations(case: dict) -> set[str]:
    """Checks that already failed in a recorded historical run of this case."""
    return set().union(*(violations(case, r["observed"]) for r in case["runs"] if "observed" in r))


def _extract(commit: str, target: Path) -> None:
    present = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=ROOT, capture_output=True
    )
    if present.returncode:
        raise CommitUnavailable(commit)
    archive = target / "tree.tar"
    subprocess.run(
        ["git", "archive", "-o", str(archive), commit, "--",
         "src/sim2claw", ":(exclude)src/sim2claw/studio_web"],
        cwd=ROOT, check=True, capture_output=True,
    )
    subprocess.run(["tar", "-xf", str(archive), "-C", str(target)], check=True)
    archive.unlink()


def observe(revision: str, probes: list[str]) -> dict[str, dict[str, str]]:
    """Run probes against one tree in a clean subprocess with an empty HOME."""
    with tempfile.TemporaryDirectory(prefix="control-regressions-") as tmp:
        tree = ROOT
        if revision != WORKTREE:
            tree = Path(tmp) / "tree"
            tree.mkdir()
            _extract(revision, tree)
        home = Path(tmp) / "home"
        home.mkdir()
        done = subprocess.run(
            [sys.executable, "-P", "-B", str(Path(__file__).with_name("probes.py")), *probes],
            cwd=home, capture_output=True, text=True, timeout=180,
            env={"PATH": os.environ.get("PATH", ""), "HOME": str(home),
                 "PYTHONPATH": str(tree / "src"), "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"},
        )
        if done.returncode:
            raise RuntimeError(f"probe failed at {revision[:12]}:\n{done.stderr[-2000:]}")
        report = json.loads(done.stdout.splitlines()[-1])
        # The editable install also provides sim2claw. Prove the right tree was imported.
        if Path(report["package"]) != (tree / "src" / "sim2claw").resolve():
            raise RuntimeError(f"wrong tree imported for {revision[:12]}: {report['package']}")
        return report["observed"]


def collect(*, worktree_only: bool = False) -> dict[str, dict | Exception]:
    wanted: dict[str, list[str]] = defaultdict(list)
    for case in CASES:
        for run in case["runs"]:
            if not worktree_only or run["revision"] == WORKTREE:
                wanted[run["revision"]].append(case["probe"])

    def one(revision: str):
        try:
            return observe(revision, wanted[revision])
        except Exception as error:  # Reported per revision by main().
            return error

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(wanted, pool.map(one, wanted), strict=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worktree-only", action="store_true")
    parser.add_argument("--json", type=Path, help="also write observations to this file")
    args = parser.parse_args(argv)
    results = collect(worktree_only=args.worktree_only)
    rows, code = [], 0
    for case in CASES:
        for run in case["runs"]:
            revision = run["revision"]
            if revision not in results:
                continue
            result = results[revision]
            if isinstance(result, CommitUnavailable):
                status, observed, code = "UNAVAILABLE", None, max(code, 3) if code != 1 else 1
            elif isinstance(result, Exception):
                status, observed, code = f"ERROR {result}", None, 1
            else:
                observed = result[case["probe"]]
                failed = violations(case, observed)
                as_declared = (
                    (not failed) == run["meets_contract"]
                    and observed == run.get("observed", observed)
                    and failed <= known_violations(case)
                )
                status = "VIOLATES contract" if failed else "meets contract"
                if not as_declared:
                    status, code = status + " (NOT AS DECLARED)", 1
                if failed:
                    status += f" {({name: observed[name] for name in sorted(failed)})}"
            rows.append({"case": case["id"], "revision": revision, "role": run["role"],
                         "status": status, "observed": observed})
            print(f"{case['id']:34} {revision[:9]:9} {run['role']:12} {status}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
