# Control failure regressions

Replays seven known control failures against the commits that had them, the
commits that fixed them, and the current working tree.

```sh
uv sync --frozen --group dev
uv run python -m evals.control_regressions.run                  # all revisions
uv run python -m evals.control_regressions.run --worktree-only  # no Git history needed
uv run python -m pytest -q tests/test_control_regressions_eval.py
```

The runner extracts each commit from local Git into a temporary folder and runs
that commit's own code in a subprocess. It never fetches. Four of the six commits
are only on unmerged branches. If any are missing from your clone, fetch them first:

```sh
git fetch --unshallow origin main   # shallow clones only
git fetch origin codex/publish-action-harness-20261212 codex/neon-chess-precision-20261214
```

Exit code 3 means a commit was missing. The pytest version skips those cases.

## Cases

| Theme | What went wrong | Failing commit | Corrected commit | Current main |
|---|---|---|---|---|
| Wrist recovery | Shade hid the lower claw and the pawn position came out wrong | `4850132e` | `7da73064` (unmerged branch) | This detector is not on main |
| Wrist recovery | Shaded lower pad makes a held pawn read as empty | `b6eaf977` | None found | **Open** |
| Dim sample | Overhead jaw tip lost in a dim frame | `1459db97` | `531cc796` (unmerged branch) | This detector is not on main |
| Dim sample | Dim, empty gripper reads as a held pawn | `b6eaf977` | None found | **Open** |
| Interrupted vote | One frame decides when the two-frame vote runs out of attempts | `b6eaf977` | The December 24 controller sync | Corrected |
| False success | Session passed although the elbow drifted 66 counts after release | `1459db97` | `531cc796`, on main since `b6eaf977` | Corrected |
| False success | Snapshot endpoint returned 200 with a minute-old image | `b6eaf977` | `5cb4fb24` | Corrected |

`b6eaf977` is a snapshot commit, so it marks where the code first appears in
this repository. The defect may be older.

The two open cases are strict expected failures. Fixing one makes its test
fail until its `worktree` entry in `cases.json` says `"meets_contract": true`.
A separate test fails if an open case breaks in a new way.

## What this does and does not show

These are **component regression proxies**. They run real functions from each
commit on fixed inputs. They do not run an agent, a policy, a model, a full
transfer or a robot, and say nothing about how often a failure happens.

- **Synthetic input:** every camera frame is drawn in `probes.py`. No recorded
  wrist or overhead frame from these failures is in Git.
- **Rebuilt from written numbers:** the release case uses the elbow readings
  published in `docs/research/2026-12-12-physical-reversal-boundary.md` at
  `531cc796`: 2984 until 787 ms, changed by 820 ms, 3050 at 1.079 s, over 40
  reads. Values between those points, the other joints and the 121-read version
  are assumed.
- **Physical evidence:** none is produced here. The case file names the physical
  session where the history gives one. Those recordings are not in Git and were
  not checked.
- **Contracts for the open cases are a judgment.** They allow "abstain" and only
  forbid a confident wrong answer.
- **The vote case** must still answer when two frames in a row agree. A timeout or
  a disagreement may abstain. Its frames carry drawn sensor grain, because the
  verifier rejects a perfectly smooth image as blurred.

On main, `tests/test_release_evidence.py` and `tests/test_bench_release_guard.py`
cannot be collected because they import modules that were not published. The
release case here runs without them.

The dim case depends on the background. With this drawing, an empty gripper reads
as held at 55–61% brightness on wood of value 185, at 55–84% on wood of value
133, and never on wood of value 220.
