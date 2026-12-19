"""Plan and check an unloaded two-view inspection. No hardware entry point."""
from __future__ import annotations

import json
import math
from pathlib import Path

WRIST = "innomaker_312"
VIEWS = ("wide", "near")
CLEARANCE = (
    "I am at the cutoff. The mount is secure, the gripper is empty and the full sweep "
    "of the arm, wrist camera and cable is clear of people, walls and obstacles. "
    "I approve one powered board inspection with two pauses and a return to park. "
    "No grasp or transfer. The arm may settle after release."
)
MEASURED_CLEARANCE = (
    "I am at the cutoff. The mount is secure, the empty arm is supported through release "
    "and the arm, wrist camera and cable have a clear sweep away from people, walls and obstacles. "
    "I approve matching motor goals to the measured pose, holding, inspecting from two views "
    "and finishing at the previewed park. The first write can power the arm. No grasp or transfer."
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def approved_start(scene, clearance):
    """Bind the operator's text to the startup policy of this specific scan."""
    look = scene.get("look") or {}
    startup = scene.get("startup")
    align = startup == "goal_mismatch"
    return (startup in ("exact_match", "within_tolerance", "goal_mismatch") and
            look.get("startup") == startup and look.get("align_goals") is align and
            (not align or scene.get("ready") is False) and
            clearance == look.get("clearance") == (MEASURED_CLEARANCE if align else CLEARANCE))


class InspectionRoute:
    """Permit departure from folded rest once. Never use it to re-enter the fold."""

    def __init__(self, profile, start, *, allow_departure):
        from sim2claw.robot_bench import SyncRoute

        self.strict = SyncRoute(profile, allow_folded_rest_departure=False)
        self.active = self.strict
        if allow_departure:
            self.active = SyncRoute(profile, allow_folded_rest_departure=True)
        self.check_observation(start)

    @property
    def departing(self):
        return self.active is not self.strict

    def check_observation(self, measured):
        self.active.check_observation(measured)
        if self.departing:
            # The folded route has already checked the full pose including
            # the one-way housing constraint. Latch strict mode on exit.
            try:
                self.strict.check_observation(measured)
            except ValueError:
                return
            self.active = self.strict

    def check(self, previous, target, check_alive):
        self.active.check(previous, target, check_alive)


class InspectionGuard:
    """Add a check of the encoder target at dispatch, after any rate limiting."""

    def __init__(self, gateway, route, cal):
        self.base = gateway.sync_route
        self.counts = gateway._sync_hold_goal_counts
        self.route = route
        self.cal = cal

    def check(self, previous, target, check_alive):
        from sim2claw import robot_bench as b

        # Keep the gateway's continuous check. Compare measured positions
        # with the goal the bus encodes, never a fractional encoder count.
        self.base.check(previous, target, check_alive)
        encoded = self.counts(target)
        goal = b.raw_to_units(self.cal, [encoded[j] for j in b.ROBOT_JOINTS])
        self.route.check(previous, goal, check_alive)

    def check_observation(self, actual):
        self.base.check_observation(actual)
        self.route.check_observation(actual)


def plan(state, cal):
    """Reuse the high part of the recorded C1 approach. No descent or gripper change."""
    import numpy as np
    from sim2claw import robot_bench as b

    r, profile = state["passive"], state["profile_sha256"]
    assessment = b.startup_assessment(r)
    align = assessment["state"] == "goal_mismatch"
    require(profile == b.RECALIBRATED_FOLLOWER_PROFILE and r["goal_feedback_raw"] == r["raw"] and
            r["all_six_torque_off"] is True and r["motion_commands_sent"] == r["register_writes_sent"] == 0 and
            b.evaluate_runner_startup(r, sync_stale_goals=align)["admitted"],
            "Need a consistent torque-off reading for inspection.")
    start = b.raw_to_units(cal, r["raw"])
    require(np.allclose(start, state["q_deg"], rtol=0, atol=1e-6), "Arm calibration changed.")
    park = b.raw_to_units(cal, b.UNLOADED_PARK_RAW)
    require(np.all(abs(start-park) <= [8., 7., 5., 5., 8., 4.]), "Outside the inspected folded start range.")
    route = InspectionRoute(profile, start, allow_departure=True)
    folded = route.departing
    if align or folded:
        _, park = b.recovery_poses(start, cal)
        park[5] = start[5]
    else:
        park = start.copy()
    hold = start if align else b.raw_to_units(cal, r["retained_goal_raw"])
    route.active.check_power_transition(start, hold, lambda: None)
    route.strict.check_power_transition(park, park, lambda: None)
    # Recorded approach 924e1ebb, before any jaw opening. The camera points
    # toward the ceiling at park. Both holds precede the grasp waypoint.
    via = np.array([-10., -52., 50., -15., -35., start[5]])
    approach = np.array([-14.289, -17.815, 15.607, 76.325, -15., start[5]])
    wide = via + .75*(approach - via)
    near = via + .90*(approach - via)
    steps = [b.Waypoint(name, pose.tolist(), hold_s=hold, max_speed_deg_s=16.) for name, pose, hold in (
        ("stationary", start, .6), ("unfold", via, .4), ("wide", wide, 1.6),
        ("near", near, 1.6), ("withdraw", via, .4), ("park", park, 1.5))]
    preview = b.preview_plan(start, steps, calibration=cal, follower_profile=profile)
    require(preview["ok"], "Inspection route refused. Check the starting pose.")
    # The measured arm can leave the fold a tick before the smooth path.
    # Validate each trajectory independently and latch each exit only once.
    encoded_route = InspectionRoute(profile, start, allow_departure=folded)
    kin = b.RobotKinematics(profile, calibration=cal)
    low = math.inf
    prev = prev_encoded = start
    for q, phase in zip(preview["compiled"]["q_des"], preview["compiled"]["labels"], strict=True):
        route.check(prev, q, lambda: None)
        route.check_observation(q)
        encoded = b.raw_to_units(cal, b.units_to_raw(cal, q))
        encoded_route.check(prev_encoded, encoded, lambda: None)
        encoded_route.check_observation(encoded)
        require(not (route.departing or encoded_route.departing) or
                phase in ("start", "stationary", "stationary_hold", "unfold"),
                "Inspection did not clear the folded start.")
        for pose in (q, encoded):
            fk = kin.fk(pose)
            low = min(low, fk["lowest_jaw_above_table_mm"] - 1000*(fk["board_top_z_m"]-fk["table_top_z_m"]))
        prev, prev_encoded = q, encoded
    travel = preview["max_excursion_deg"]
    require(low > 65. and preview["min_table_clearance_mm"] > 2. and
            preview["duration_s"] < 50. and travel[5] == 0. and max(travel[:5]) < 165.,
            "Inspection cannot maintain the high, unloaded route.")
    return steps, dict(clearance=MEASURED_CLEARANCE if align else CLEARANCE,
                       startup=assessment["state"], align_goals=align, folded_departure=folded,
                       start_raw=r["raw"], retained_raw=r["retained_goal_raw"],
                       duration=preview["duration_s"], travel=travel,
                       path=[[wp.label, wp.target_deg] for wp in steps],
                       min_jaw_above_board_mm=round(low, 2))


def select_views(rows, frames, preview):
    """Only use images acquired AND delivered inside a settled measured hold."""
    import numpy as np
    out = {}
    for i, f in enumerate(frames):
        require(f["frame"] == i and all(math.isfinite(f[k]) and (not i or f[k] > frames[i-1][k])
                for k in ("source_pts_s", "host_monotonic_s")), "Invalid wrist frame index.")
    for view in VIEWS:
        held = [r for r in rows if r["phase"] == view + "_hold"]
        require(len(held) >= 10, "Incomplete inspection hold.")
        times = np.array([r["host_monotonic_s"] for r in held])
        target = np.array(dict(preview["path"])[view])
        actual = np.array([r["measured_deg"] for r in held])
        require(np.isfinite(times).all() and np.all((np.diff(times)>0) & (np.diff(times)<.2)),
                "Unverified inspection timing.")
        candidates = []
        for f in frames:
            t, arrival = f["source_pts_s"], f["host_monotonic_s"]
            if not times[0]+.35 <= t <= arrival <= times[-1]-.1 or arrival-t > .25:
                continue
            mask = abs(times-t) <= .16
            if mask.sum() < 4 or not np.all(abs(actual[mask]-target) <= 3.) or not np.all(
                    np.ptp(actual[mask],axis=0) <= 1.):
                continue
            i = int(np.argmin(abs(times-t)))
            if abs(times[i]-t) <= .06:
                candidates.append((abs(t-times.mean()), f, held[i]))
        require(candidates, "No current, settled wrist frame for " + view)
        _, frame, row = min(candidates, key=lambda x:x[0])
        out[view] = dict(frame, measured_deg=row["measured_deg"], encoder_time_s=row["host_monotonic_s"])
    return out


def save_views(job: Path, bundle: Path, preview):
    """Preserve the two original inspection frames instead of the parked ceiling view."""
    import cv2
    def rows(p):
        return [json.loads(x) for x in p.read_bytes().splitlines()]
    camera = bundle / WRIST
    index = rows(camera / "frames.jsonl")
    views = select_views(rows(job / "telemetry.jsonl"), index, preview)
    cap = cv2.VideoCapture(str(camera / "video.mov"))
    try:
        for i in range(len(index)):
            require(cap.grab(), "Truncated wrist recording.")
            for name, row in views.items():
                if row["frame"] == i:
                    ok, image = cap.retrieve()
                    require(ok and image.shape == (1080, 1920, 3) and
                            cv2.imwrite(str(job / (name + ".jpg")), image), "Missing inspection image.")
        require(not cap.grab(), "Wrist recording and index disagree.")
    finally:
        cap.release()
    return views


# Approximate search windows in the two recorded high views at 960 x 540.
# Rows are rank boundaries 1/2 through 3/4. Columns are D/C, C/B, B/A.
# Anchors seed a checker fit, never a pixel-to-robot transform.
_GRID_SEEDS = {
    "wide": [[(433, 207), (570, 162), (720, 116)],
             [(486, 342), (622, 308), (765, 268)],
             [(533, 455), (661, 433), (792, 404)]],
    "near": [[(454, 261), (596, 221), (750, 182)],
             [(501, 397), (638, 371), (781, 335)],
             [(541, 515), (669, 497), (800, 479)]],
}


def wrist_square(image, view):
    """Local C1/C2 dark pawn evidence only. No distance or empty-square claims."""
    import cv2
    import numpy as np

    require(image is not None and image.shape == (1080, 1920, 3), "Missing wrist image.")
    gray = cv2.cvtColor(cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(gray, 240, .01, 10, blockSize=7)
    require(points is not None, "No checker corners.")
    points = cv2.cornerSubPix(gray, points, (6, 6), (-1, -1),
                              (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, .05))[:, 0]
    squares, pixels = [], []
    for i, row in enumerate(_GRID_SEEDS[view]):
        for j, seed in enumerate(row):
            distances = np.linalg.norm(points - seed, axis=1)
            for index in np.argsort(distances):
                if distances[index] > 46:
                    break
                x, y = np.rint(points[index]).astype(int)
                if not 12 <= y < gray.shape[0] - 12:
                    continue
                # Reject non-checker corners, including the arm and pawn edges.
                patch = gray[np.ix_([y - 10, y + 10], [x - 10, x + 10])].astype(float)
                if (i + j) % 2:
                    patch = patch[:, ::-1]
                if min(patch[0, 0], patch[1, 1]) - max(patch[0, 1], patch[1, 0]) >= 24:
                    squares.append((.5 - j, i - .5))
                    pixels.append(points[index])
                    break
    require(len(pixels) >= 6, "Insufficient wrist grid.")
    board = np.asarray(squares, np.float32)
    H, mask = cv2.findHomography(board, np.asarray(pixels), cv2.RANSAC, 6.)
    require(H is not None and mask is not None, "No wrist grid fit.")
    fitted = board[mask.ravel() == 1]
    require(len(fitted) >= 6 and np.count_nonzero(fitted[:, 1] == -.5) >= 2
            and np.ptp(fitted[:, 0]) == np.ptp(fitted[:, 1]) == 2,
            "Wrist grid too narrow.")
    # Sample the interior of each square under a separately fitted projection.
    y, x = np.mgrid[-.32:.33:.02, -.32:.33:.02].astype(np.float32)
    ratios = {}
    for k, rank in (("C1", -1), ("C2", 0)):
        uv = cv2.perspectiveTransform(np.stack([x, y + rank], axis=2), H)
        require(np.all((uv > 0) & (uv < [959, 539])), "Partial wrist view.")
        patch = cv2.remap(gray, uv, None, cv2.INTER_LINEAR)
        ratios[k] = round(float(np.mean(patch < 45)), 3)
    source = max(ratios, key=ratios.get)
    if ratios[source] < .27 or min(ratios.values()) > .05:
        source = None
    return dict(source=source, grid_inliers=len(fitted), dark_fraction=ratios,
                H_board_to_half_wrist=H.tolist())
