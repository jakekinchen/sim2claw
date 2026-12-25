"""Buffered observations of recorded SO-101 trajectory writes and encoder reads.

Only a returned write_goal_raw call is a returned goal. Sync writes have no
per-motor acknowledgement. A failed call may have partially reached the bus.
Keep the sparse telemetry stream unchanged and serialize after motion.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .poses import JointCalibration, pose_raw_to_user


class GoalEvents:
    """One recording, using the same monotonic origin as telemetry.jsonl."""

    def __init__(
        self, telemetry: Path, origin: float, mode: str, calibration: Mapping[str, JointCalibration]
    ) -> None:
        self.telemetry = telemetry
        self.origin = origin
        self.calibration = calibration
        self.rows: list[dict[str, Any]] = []
        self.segment = 0
        self.phase: str | None = None
        self.trimming = False
        self.outcome = "failed"
        self.add(
            "start",
            schema="sim2claw.goal_events.v1",
            mode=mode,
            origin_monotonic_s=origin,
            run_id=telemetry.parent.name,
            telemetry_file=telemetry.name,
            calibration={j: asdict(c) for j, c in calibration.items()},
        )

    def add(self, kind: str, *, clock: tuple[float, float] | None = None, **fields: Any) -> dict[str, Any]:
        stamp, mono = clock if clock is not None else (time.time(), time.monotonic())
        row = dict(
            seq=len(self.rows) + 1,
            kind=kind,
            t=mono - self.origin,
            timestamp=stamp,
            phase=self.phase,
            segment=self.segment,
            **fields,
        )
        self.rows.append(row)
        return row

    def begin(self, phase: str, requested: Mapping[str, float], duration_s: float, hz: float) -> None:
        self.phase = phase
        self.segment += 1
        self.current = self.add(
            "segment_start",
            requested_deg=dict(requested),
            duration_s=duration_s,
            hz=hz,
            start_raw={},
            goal_raw={},
            steps=0,
        )

    def end_segment(self, outcome: str) -> None:
        if self.trimming:
            self.add("trim_end", outcome=outcome)
            self.trimming = False
        self.add("segment_end", outcome=outcome)
        self.phase = None

    def goal(
        self,
        stage: str,
        index: int,
        cmd: Mapping[str, int],
        outcome: str,
        started: tuple[float, float] | None = None,
    ) -> None:
        end = (time.time(), time.monotonic()) if started is not None else None
        self.add(
            "goal",
            clock=started,
            stage=stage,
            index=index,
            outcome=outcome,
            goal_raw=dict(cmd),
            end_timestamp=end[0] if end else None,
            end_t=end[1] - self.origin if end else None,
        )

    def save(self) -> None:
        """Keep write/encoder exceptions and emergency-stop handling authoritative."""
        try:
            if self.phase is not None:
                self.end_segment(self.outcome)
            self.segment = 0
            returned_writes = sum(row["kind"] == "goal" and row["outcome"] == "returned" for row in self.rows)
            end = self.add("end", outcome=self.outcome, returned_writes=returned_writes)
            with self.telemetry.open("rb") as fh:
                end["telemetry_sha256"] = hashlib.file_digest(fh, "sha256").hexdigest()
            with self.telemetry.with_name("goal_events.jsonl").open("x", encoding="utf-8") as out:
                for row in self.rows:
                    if row["kind"] == "goal":
                        row["goal_deg"] = pose_raw_to_user(row["goal_raw"], self.calibration)
                    elif row["kind"] == "encoder":
                        row["measured_deg"] = pose_raw_to_user(row["raw"], self.calibration)
                    out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        except Exception:
            logging.getLogger(__name__).exception("Incomplete goal events for %s", self.telemetry)
