"""Offline unit & integration tests for tools/pinch_score.py and tools/pinch_capture.py.

Strictly offline: sockets/network are explicitly forbidden, transport/clock are mocked,
frames are synthetic, and side-view PnP / wrist estimators are monkeypatched as needed.
"""
from __future__ import annotations

import hashlib
import json
import math
import socket
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

wc = pytest.importorskip("gyroid.vision.wrist_capture", reason="requires sibling Gyroid/src on PYTHONPATH")
from sim2claw.control import board_observer as bo
from sim2claw.control import chess_transfer as ct
from sim2claw.control import wrist_lowlight as low
from sim2claw.control import wrist_observer as wo
from tools import pinch_capture as cap
from tools import pinch_reference as ref
from tools import pinch_score as ps

WRIST_UID = json.loads(wo.DEFAULT_WRIST_CALIBRATION_PATH.read_bytes())["unique_id"]
SIDE_UID = "uid-side-833"
OVERHEAD_UID = "uid-overhead-c922"
WALL_BASE = 1_700_000_000.0


@pytest.fixture(autouse=True)
def _forbid_sockets(monkeypatch):
    def _blocked(*args, **kwargs):
        raise AssertionError(f"Offline test forbade socket/network call: {args!r}")

    monkeypatch.setattr(socket, "socket", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)


class _FakeClock:
    def __init__(self, mono: float = 1000.0, wall_offset: float = WALL_BASE):
        self.mono = float(mono)
        self.wall_offset = float(wall_offset)
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.mono

    def time(self) -> float:
        return self.mono + self.wall_offset

    def sleep(self, dt: float) -> None:
        self.sleeps.append(float(dt))
        self.mono += float(dt)


_JPEG_CACHE: dict[tuple[int, int], bytes] = {}


def _jpeg_bytes(luma: int, marker_id: int) -> bytes:
    """Create a 1280x720 synthetic JPEG with exact background luma and recoverable marker_id."""
    key = (int(luma), int(marker_id))
    if key in _JPEG_CACHE:
        return _JPEG_CACHE[key]
    img = np.full((720, 1280, 3), int(luma), dtype=np.uint8)
    # Encode marker_id (0..3374) into a tiny 16x16 top-left block (0.03% of pixels; preserves p90).
    b = ((marker_id % 15) * 16) + 8
    g = (((marker_id // 15) % 15) * 16) + 8
    r = (((marker_id // 225) % 15) * 16) + 8
    img[:16, :16] = (b, g, r)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    # Append unique marker comment inside JPEG stream so distinct IDs never collide on SHA-256.
    raw = buf.tobytes()
    tag = f"tag:{luma}:{marker_id}".encode()
    com = b"\xff\xfe" + (len(tag) + 2).to_bytes(2, "big") + tag
    out = raw[:2] + com + raw[2:]
    _JPEG_CACHE[key] = out
    return out


def _decode_marker_id(bgr: np.ndarray) -> int:
    patch = bgr[4:12, 4:12].mean(axis=(0, 1))
    b = int(round((float(patch[0]) - 8.0) / 16.0))
    g = int(round((float(patch[1]) - 8.0) / 16.0))
    r = int(round((float(patch[2]) - 8.0) / 16.0))
    return b + 15 * g + 225 * r


def _pose(gripper: float = 24.0, delta: float = 0.0) -> dict[str, float]:
    base = {
        "shoulder_pan": -10.0,
        "shoulder_lift": -18.0,
        "elbow_flex": 20.0,
        "wrist_flex": 72.0,
        "wrist_roll": -8.0,
        "gripper": float(gripper),
    }
    return {j: (base[j] + delta if j != "gripper" else base[j]) for j in wc.JOINTS}


def _make_history(
    t0: float,
    t1: float,
    *,
    step: float = 0.1,
    pose: dict[str, float] | None = None,
    session: str = "enc-session-1",
    wall_offset: float = WALL_BASE,
    mutator=None,
) -> dict:
    samples = []
    t = float(t0)
    idx = 0
    while t <= t1 + 1e-9:
        p = dict(pose or _pose())
        ts = t + wall_offset
        item = {"monotonic": round(t, 6), "timestamp": round(ts, 6), "positions": p}
        if mutator is not None:
            item = mutator(idx, item)
        if item is not None:
            samples.append(item)
        t += step
        idx += 1
    return {"session": session, "samples": samples}


def _square_center(square: str) -> tuple[float, float]:
    board = ct.load_board_calibration()
    return bo.square_center_mm(square, (board.pitch_file_mm, board.pitch_rank_mm))


def _make_rig(
    root: Path,
    squares: tuple[str, ...] = ("F1",),
    *,
    stereo: bool = False,
    camera_uid: str = SIDE_UID,
    overhead_uid: str = OVERHEAD_UID,
    jaw_bound: float = 0.4,
    pawn_bound: float = 0.3,
    height_mm: float = 48.0,
    height_tol: float = 2.0,
    max_view_skew_s: float = 0.15,
    start_marker: int = 100,
) -> tuple[dict, dict[int, dict]]:
    """Build rig config + real gauge JPEGs on disk; return (rig, marker_id -> measure dict)."""
    gdir = root / "gauges"
    gdir.mkdir(parents=True, exist_ok=True)
    checks = []
    truth: dict[int, dict] = {}
    mid = start_marker
    offsets = ((0.0, 0.0), (2.5, 0.0), (0.0, 2.5))
    for sq in squares:
        cx, cy = _square_center(sq)
        for light in ("bright", "dim"):
            luma = 150 if light == "bright" else 62
            for k, (dx, dy) in enumerate(offsets):
                pawn = [cx, cy, 0.0]
                jaw = [cx + dx, cy + dy, height_mm]
                mid += 1
                img_bytes = _jpeg_bytes(luma, mid)
                rel_img = f"gauges/{sq}_{light}_{k}_side.jpg"
                (root / rel_img).write_bytes(img_bytes)
                truth[mid] = {"jaw": jaw, "pawn": pawn, "max_corner_px": 0.2}
                row = {
                    "square": sq,
                    "light": light,
                    "image": rel_img,
                    "sha256": hashlib.sha256(img_bytes).hexdigest(),
                    "jaw": jaw,
                    "pawn": pawn,
                    "gauge_bound_mm": 0.1,
                }
                if stereo:
                    mid += 1
                    ov_bytes = _jpeg_bytes(luma, mid)
                    rel_ov = f"gauges/{sq}_{light}_{k}_over.jpg"
                    (root / rel_ov).write_bytes(ov_bytes)
                    row["overhead"] = rel_ov
                    row["overhead_sha256"] = hashlib.sha256(ov_bytes).hexdigest()
                checks.append(row)
    rig = {
        "survey_id": "survey-20261221",
        "camera_uid": camera_uid,
        "overhead_uid": overhead_uid,
        "jaw_bound_mm": jaw_bound,
        "pawn_bound_mm": pawn_bound,
        "height_mm": height_mm,
        "height_tolerance_mm": height_tol,
        "max_view_skew_s": max_view_skew_s,
        "checks": checks,
    }
    if stereo:
        rig["stereo"] = {"K": [[1000, 0, 640], [0, 1000, 360], [0, 0, 1]]}
    return rig, truth


def _make_est(
    df: float = 2.0,
    dr: float = -1.0,
    *,
    ok: bool = True,
    pawn_detected: bool = True,
    uncertainty_mm: float = 0.5,
    reasons: list[str] | None = None,
) -> low.ShadowPrecloseResult:
    return low.ShadowPrecloseResult(
        ok=ok,
        pawn_detected=pawn_detected,
        mode="shadow_multiframe" if ok else "rejected",
        df_err_mm=df if ok and pawn_detected else None,
        dr_err_mm=dr if ok and pawn_detected else None,
        uncertainty_mm=uncertainty_mm,
        rejection_reason=(reasons[0] if reasons else None),
        rejection_reasons=list(reasons or []),
        frames_input=cap.COUNT,
        frames_used=cap.COUNT if ok else 0,
    )


def _write_trial_capture(
    root: Path,
    trial: dict,
    rig: dict,
    truth_by_marker: dict[int, dict],
    *,
    plan_sha256: str | None = None,
    marker_start: int = 500,
    phase_lumas: dict[str, int] | None = None,
    jaw_rel_mm: tuple[float, float, float] = (2.0, -1.0, 48.0),
    pawn_rel_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    t0: float = 1000.0,
    interval: float = 4.0,
    history_mutator=None,
    side_meas_override=None,
    camera_uids: dict[str, str] | None = None,
    pose: dict[str, float] | None = None,
) -> tuple[Path, dict]:
    """Write a complete valid B-D-B trial capture folder and return (folder, manifest)."""
    board = ct.load_board_calibration()
    cal = wo.load_wrist_calibration()
    cx, cy = _square_center(trial["square"])
    folder = root / trial["id"]
    folder.mkdir(parents=True, exist_ok=True)
    lumas = phase_lumas or {"bright1": 150, "dim": 62, "bright2": 152}
    uids = camera_uids if camera_uids is not None else {
        wc.WRIST: WRIST_UID,
        cap.SIDE: rig["camera_uid"],
        wc.OVERHEAD: rig["overhead_uid"],
    }
    frames = []
    mid = marker_start
    seq = {c: 10 + marker_start for c in cap.CAMERAS}
    for pi, phase in enumerate(cap.PHASES):
        base_t = t0 + 0.5 + pi * interval
        for n in range(cap.COUNT):
            views = {}
            for ci, cam in enumerate(cap.CAMERAS):
                mid += 1
                seq[cam] += 1
                mono = round(base_t + n * 0.15 + ci * 0.01, 6)
                wall = round(mono + WALL_BASE, 6)
                recv = round(wall + 0.02, 6)
                data = _jpeg_bytes(lumas[phase], mid)
                (folder / f"{phase}-{n}-{cam}.jpg").write_bytes(data)
                if cam == cap.SIDE:
                    m_val = (
                        side_meas_override(phase, n, cx, cy)
                        if side_meas_override is not None
                        else {
                            "jaw": [cx + jaw_rel_mm[0], cy + jaw_rel_mm[1], jaw_rel_mm[2]],
                            "pawn": [cx + pawn_rel_mm[0], cy + pawn_rel_mm[1], pawn_rel_mm[2]],
                            "max_corner_px": 0.2,
                        }
                    )
                    truth_by_marker[mid] = m_val
                views[cam] = {
                    "camera": cam,
                    "camera_unique_id": uids[cam],
                    "seq": seq[cam],
                    "wall": wall,
                    "mono": mono,
                    "received_wall": recv,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            frames.append({"phase": phase, "views": views})
    last_mono = t0 + 0.5 + 2 * interval + cap.COUNT * 0.15 + 0.6
    history = _make_history(t0, last_mono + 0.3, step=0.1, pose=pose, mutator=history_mutator)
    manifest = {
        "trial": trial,
        "plan_sha256": plan_sha256,
        "calibrations": cap.calibration_hashes(),
        "wrist": cal.calibration_id,
        "identity": {
            "boot": "boot-001",
            "epoch": 7,
            "board": board.calibration_id,
            "cameras": {
                c: {"uid": uids[c], "restarts": 0, "backend": "avfoundation"} for c in cap.CAMERAS
            },
        },
        "frames": frames,
        "history": history,
        "hardware_authority": False,
        "complete": True,
    }
    (folder / "capture.json").write_text(json.dumps(manifest, allow_nan=False, indent=2))
    return folder, manifest


def _patch_scoring_deps(
    monkeypatch,
    truth_by_marker: dict[int, dict],
    *,
    fk_rel: tuple[float, float, float] = (2.1, -0.9, 40.0),
    est_fn=None,
    stereo_calls: list | None = None,
):
    monkeypatch.setattr(ct, "_pinch_rel_square_mm", lambda q, sq, b: fk_rel)
    monkeypatch.setattr(ct, "pawn_alignment", lambda q, b: {"yaw_deg": 0.1, "tilt_deg": 0.2, "aligned": True})

    def _measure(image, rig):
        return truth_by_marker[_decode_marker_id(image)]

    def _stereo(side, overhead, rig):
        if stereo_calls is not None:
            stereo_calls.append((side.shape, overhead.shape))
        return truth_by_marker[_decode_marker_id(side)]

    monkeypatch.setattr(ref, "measure", _measure)
    monkeypatch.setattr(ref, "stereo", _stereo)
    if est_fn is None:
        monkeypatch.setattr(low, "estimate_preclose_multiframe", lambda poses, cal=None: _make_est())
    else:
        monkeypatch.setattr(low, "estimate_preclose_multiframe", est_fn)


def _write_plan(root: Path, trials: list[dict], rig: dict, *, holdout=None, extra=None) -> tuple[Path, str]:
    plan = {
        "rig": rig,
        "holdout": holdout if holdout is not None else {"session": [], "square": ["D2"], "approach": []},
        "trials": trials,
    }
    if extra:
        plan.update(extra)
    raw = json.dumps(plan, indent=2).encode()
    path = root / "plan.json"
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Explicit offline socket guard
# ---------------------------------------------------------------------------


def test_sockets_explicitly_forbidden():
    with pytest.raises(AssertionError, match="forbade socket"):
        socket.socket()
    with pytest.raises(AssertionError, match="forbade socket"):
        wc.get("/api/status")


# ---------------------------------------------------------------------------
# 2. Sign / direction & threshold ambiguity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("xy", "bound", "expected"),
    [
        ([1.5, 0.0], 0.0, "inside"),
        ([1.501, 0.0], 0.0, "outside"),
        ([1.0, 0.0], 0.5, "inside"),      # radius + bound == LIMIT -> inside
        ([1.01, 0.0], 0.5, "uncertain"),  # crosses LIMIT
        ([2.0, 0.0], 0.5, "uncertain"),   # radius - bound == LIMIT -> uncertain
        ([2.01, 0.0], 0.5, "outside"),    # radius - bound > LIMIT -> outside
        ([0.0, 0.0], 2.0, "uncertain"),   # bound alone exceeds LIMIT
    ],
)
def test_decision_threshold_boundaries_and_ambiguity(xy, bound, expected):
    assert ps.decision(xy, bound) == expected


def test_compare_sign_direction_and_ambiguity():
    # Residual is jaw - pawn; correction is negative residual.
    same = ps.compare([2.0, -3.0], [2.5, -2.5], 0.5)
    assert same["correction_sign"] == [-1, 1]
    assert same["reference_sign"] == [-1, 1]
    assert same["direction"] == "same_half_plane"
    assert same["decision"] == "outside"
    assert same["reference_decision"] == "outside"
    assert same["error_interval_mm"][0] == pytest.approx(max(0.0, same["radial_error_mm"] - 0.5))
    assert same["error_interval_mm"][1] == pytest.approx(same["radial_error_mm"] + 0.5)

    # Opposite half-plane when dot < -bound * norm.
    opp = ps.compare([2.0, 0.0], [-1.0, 0.0], 0.5)
    assert opp["direction"] == "opposite"
    assert opp["correction_sign"] == [-1, 0]
    assert opp["reference_sign"] == [1, None]

    # Exact half-plane boundary (dot == -bound * norm) and zero estimate are uncertain.
    bnd = ps.compare([2.0, 0.0], [-0.5, 0.5], 0.5)
    assert bnd["direction"] == "uncertain"
    assert bnd["reference_sign"] == [None, None]
    assert ps.compare([0.0, 0.0], [3.0, 0.0], 0.1)["direction"] == "uncertain"
    assert ps.compare([1.0, 1.0], [1.0, -1.0], 0.1)["direction"] == "uncertain"


# ---------------------------------------------------------------------------
# 3. pinch_capture: identity, mocked HTTP transport, cache header, record
# ---------------------------------------------------------------------------


def _status_payload(
    *,
    boot: str = "boot-1",
    epoch: int = 3,
    board: str | None = None,
    restarts: int = 0,
    uids: dict[str, str] | None = None,
    overrides: dict[str, dict] | None = None,
) -> dict:
    board_id = board or ct.load_board_calibration().calibration_id
    u = uids or {wc.WRIST: WRIST_UID, cap.SIDE: SIDE_UID, wc.OVERHEAD: OVERHEAD_UID}
    streams = {}
    for name in cap.CAMERAS:
        s = {
            "camera_id": name,
            "running": True,
            "shared_stream": True,
            "unique_id": u[name],
            "restart_count": restarts,
            "backend": "avfoundation",
            "last_age_s": 0.02,
            "backend_config": {"unique_id": u[name]},
        }
        if overrides and name in overrides:
            s.update(overrides[name])
        streams[name] = s
    return {
        "boot_id": boot,
        "command_owner": {"epoch": epoch, "active": False},
        "release_profile": {"board_id": board_id},
        "arm": {"mode": "live", "connected": True, "estop_triggered": False},
        "powered_hold": {"active": False},
        "camera_streams": streams,
    }


def test_capture_identity_accepts_and_rejects():
    st = _status_payload()
    ident = cap.identity(st)
    assert ident["boot"] == "boot-1"
    assert ident["epoch"] == 3
    assert set(ident["cameras"]) == set(cap.CAMERAS)

    for bad in (
        {"running": False},
        {"shared_stream": False},
        {"camera_id": "wrong"},
        {"unique_id": ""},
        {"backend_config": {"unique_id": "different-uid"}},
    ):
        with pytest.raises(ValueError, match="need identified shared stream"):
            cap.identity(_status_payload(overrides={cap.SIDE: bad}))


def _install_mock_http(
    monkeypatch,
    clock: _FakeClock,
    *,
    fps: float = 20.0,
    status_fn=None,
    on_camera=None,
    headers_seen: list[dict] | None = None,
    truth_by_marker: dict[int, dict] | None = None,
    square: str = "F1",
):
    """Mock wc.HTTPConnection so zero sockets open while exercising wc.get/status/capture."""
    cx, cy = _square_center(square)
    phase_start = clock.monotonic() + 0.5
    enc_samples: list[dict] = []
    marker_counter = [700]
    cam_state = {c: {"slot": -1, "seq": 100, "mono": 0.0, "wall": 0.0, "data": b""} for c in cap.CAMERAS}

    def _ensure_enc():
        now = clock.monotonic()
        t = enc_samples[-1]["monotonic"] + 0.05 if enc_samples else now - 0.2
        while t <= now + 1e-9:
            enc_samples.append({
                "monotonic": round(t, 6),
                "timestamp": round(t + clock.wall_offset, 6),
                "positions": _pose(),
            })
            t += 0.05

    class _Resp:
        def __init__(self, status: int, body: bytes, hdrs: dict):
            self.status = status
            self._body = body
            self.headers = hdrs

        def read(self, _n: int = -1) -> bytes:
            return self._body

    class _FakeHTTPConnection:
        def __init__(self, host, port, timeout=3):
            assert (host, port) == ("127.0.0.1", 4174)
            self._resp = None

        def request(self, method, path, headers=None):
            assert method == "GET"
            if headers_seen is not None:
                headers_seen.append(dict(headers or {}))
            if path == "/api/status":
                st = status_fn() if status_fn else _status_payload()
                self._resp = _Resp(200, json.dumps(st).encode(), {})
            elif path == "/api/encoder-history":
                _ensure_enc()
                body = json.dumps({"session": "enc-mock", "samples": enc_samples[-200:]}).encode()
                self._resp = _Resp(200, body, {})
            elif path.startswith("/api/camera/") and path.endswith(".jpg"):
                cam = path[len("/api/camera/") : -len(".jpg")]
                if on_camera is not None:
                    on_camera(cam, clock)
                now = clock.monotonic()
                slot = int(math.floor((now - 900.0) * fps))
                st = cam_state[cam]
                if slot != st["slot"]:
                    marker_counter[0] += 1
                    # Bright1 at [phase_start, +3), dim at [+3, +6), bright2 at [+6, ...).
                    elapsed = now - phase_start
                    luma = 62 if 2.5 <= elapsed < 5.5 else 150
                    data = _jpeg_bytes(luma, marker_counter[0])
                    if cam == cap.SIDE and truth_by_marker is not None:
                        truth_by_marker[marker_counter[0]] = {
                            "jaw": [cx + 2.0, cy - 1.0, 48.0],
                            "pawn": [cx, cy, 0.0],
                            "max_corner_px": 0.2,
                        }
                    st.update(
                        slot=slot,
                        seq=st["seq"] + 1,
                        mono=round(900.0 + slot / fps, 6),
                        wall=round(900.0 + slot / fps + clock.wall_offset, 6),
                        data=data,
                    )
                uid_map = {wc.WRIST: WRIST_UID, cap.SIDE: SIDE_UID, wc.OVERHEAD: OVERHEAD_UID}
                hdrs = {
                    "X-Camera-Id": cam,
                    "X-Stream-Shared": "1",
                    "X-Camera-Unique-Id": uid_map[cam],
                    "X-Frame-Seq": str(st["seq"]),
                    "X-Frame-Exposure-Mono": f"{st['mono']:.6f}",
                    "X-Frame-Wall": f"{st['wall']:.6f}",
                }
                self._resp = _Resp(200, st["data"], hdrs)
            else:
                self._resp = _Resp(404, b"", {})

        def getresponse(self):
            return self._resp

        def close(self):
            pass

    monkeypatch.setattr(wc, "HTTPConnection", _FakeHTTPConnection)
    monkeypatch.setattr(cap, "time", clock)
    monkeypatch.setattr(wc, "time", clock)


def test_capture_record_mocked_http_no_cache_and_scores_end_to_end(tmp_path, monkeypatch):
    clock = _FakeClock(mono=1000.0)
    rig, truth = _make_rig(tmp_path, ("F1",))
    trial = {"id": "t_cap", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)
    headers_seen: list[dict] = []
    _install_mock_http(monkeypatch, clock, fps=20.0, headers_seen=headers_seen, truth_by_marker=truth)
    _patch_scoring_deps(monkeypatch, truth)

    cap.record(tmp_path / trial["id"], trial, interval=3.0, plan_sha256=plan_sha)

    assert headers_seen and all(h.get("Cache-Control") == "no-cache" for h in headers_seen)
    manifest = json.loads((tmp_path / trial["id"] / "capture.json").read_text())
    assert manifest["complete"] is True
    assert manifest["hardware_authority"] is False
    assert manifest["plan_sha256"] == plan_sha
    assert len(manifest["frames"]) == len(cap.PHASES) * cap.COUNT

    scored = ps.score(plan_path)
    assert scored["overall"]["paired"] == 1
    assert scored["trials"][0]["accepted"] is True
    json.dumps(scored, allow_nan=False)


def test_capture_record_rejections_and_failure_manifest(tmp_path, monkeypatch):
    trial = {"id": "t_bad", "session": "s1", "square": "F1", "approach": "left"}
    for bad_interval in (2.9, 60.1, float("nan")):
        with pytest.raises(ValueError, match="phase interval"):
            cap.record(tmp_path / "unused", trial, bad_interval)

    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        cap.record(existing, trial, 3.0)

    # Controller identity change mid-capture writes failure manifest and raises.
    clock = _FakeClock(mono=1000.0)
    calls = [0]

    def _changing_status():
        calls[0] += 1
        return _status_payload(epoch=3 if calls[0] < 4 else 4)

    _install_mock_http(monkeypatch, clock, status_fn=_changing_status)
    folder = tmp_path / "t_changed"
    with pytest.raises(ValueError, match="controller, owner or camera changed"):
        cap.record(folder, trial, 3.0)
    manifest = json.loads((folder / "capture.json").read_text())
    assert manifest["complete"] is False
    assert "changed" in manifest["failure"]

    # Burst overrunning phase before next shot fails cleanly.
    clock2 = _FakeClock(mono=2000.0)
    shot = [0]

    def _slow_cam(cam, clk):
        if cam == wc.WRIST:
            shot[0] += 1
            if shot[0] == 2:
                clk.mono += 4.0

    _install_mock_http(monkeypatch, clock2, on_camera=_slow_cam)
    folder2 = tmp_path / "t_overrun"
    with pytest.raises(ValueError, match="burst overran phase"):
        cap.record(folder2, trial, 3.0)
    assert json.loads((folder2 / "capture.json").read_text())["complete"] is False


# ---------------------------------------------------------------------------
# 4. score(plan_path): full pipeline, heldout, matched approaches, stereo, overhead
# ---------------------------------------------------------------------------


def test_score_end_to_end_heldout_matched_approaches_and_serialization(tmp_path, monkeypatch):
    rig, truth = _make_rig(tmp_path, ("F1", "D2"))
    optics = tmp_path / "optics.json"
    optics.write_bytes(b'{"profile": "mock"}')
    optics_sha = hashlib.sha256(optics.read_bytes()).hexdigest()

    trials = [
        {"id": "dev_left", "session": "s1", "square": "F1", "approach": "left"},
        {"id": "dev_right", "session": "s1", "square": "F1", "approach": "right"},
        {"id": "ho_d2", "session": "s2", "square": "D2", "approach": "left"},
    ]
    plan_path, plan_sha = _write_plan(
        tmp_path,
        trials,
        rig,
        holdout={"session": ["s2"], "square": ["D2"], "approach": ["right"]},
        extra={"optics": "optics.json", "optics_sha256": optics_sha},
    )
    # dev_left: jaw=[2,-1], dev_right: jaw=[2.4,-1.0] (matched approach backlash delta=[+0.4, 0]).
    _write_trial_capture(tmp_path, trials[0], rig, truth, plan_sha256=plan_sha, marker_start=500, jaw_rel_mm=(2.0, -1.0, 48.0), t0=1000.0)
    _write_trial_capture(tmp_path, trials[1], rig, truth, plan_sha256=plan_sha, marker_start=600, jaw_rel_mm=(2.4, -1.0, 48.0), t0=2000.0)
    # ho_d2: truth near threshold (radius=1.4, bound=0.7 -> reference_decision="uncertain") + dim flip.
    _write_trial_capture(tmp_path, trials[2], rig, truth, plan_sha256=plan_sha, marker_start=700, jaw_rel_mm=(1.4, 0.0, 48.0), t0=3000.0)

    # Mock GyroidBoardObserver: succeed on all 5 frames for F1, fail 1 frame on D2 (overhead_mm=None).
    ov_calls = {"F1": 0, "D2": 0}

    class _FakeObserver:
        def __init__(self, *, optics_path, use_world_state_fast_path, frame_provider):
            assert optics_path == optics
            assert use_world_state_fast_path is False
            assert frame_provider("1280x720") is None

        def _observe_single_frame(self, image, squares, from_sq=None):
            sq = squares[0]
            ov_calls[sq] += 1
            if sq == "D2" and ov_calls[sq] == 1:
                return {"reg_valid": False, "squares": {}}
            return {
                "reg_valid": True,
                "squares": {sq: {"status": "occupied", "foot_refined": True, "df_mm": 0.1, "dr_mm": -0.1}},
            }

    monkeypatch.setattr(bo, "GyroidBoardObserver", _FakeObserver)

    # Return opposite dim estimate on ho_d2 so decision_changed and direction_flip are exercised.
    phase_idx = [0]

    def _est(poses, cal=None):
        phase_idx[0] += 1
        # Trial 3 is phases 7, 8, 9 (bright1, dim, bright2).
        if phase_idx[0] == 8:
            return _make_est(df=-0.5, dr=0.0, uncertainty_mm=0.5)
        if phase_idx[0] in (7, 9):
            return _make_est(df=1.8, dr=0.0, uncertainty_mm=0.5)
        return _make_est(df=2.0, dr=-1.0, uncertainty_mm=0.5)

    _patch_scoring_deps(monkeypatch, truth, est_fn=_est)
    result = ps.score(plan_path)
    raw_json = json.dumps(result, allow_nan=False)
    assert raw_json

    assert result["hardware_authority"] is False
    assert result["optical_latency_verified"] is False
    assert result["plan_sha256"] == plan_sha
    assert result["overall"]["planned"] == 3
    assert result["overall"]["paired"] == 3
    assert result["development"]["paired"] == 1
    assert result["held_out"]["paired"] == 2
    assert result["trials"][0]["held_out"] == []
    assert result["trials"][1]["held_out"] == ["approach"]
    assert result["trials"][2]["held_out"] == ["session", "square"]
    assert result["trials"][2]["decision_changed"] is True
    assert result["trials"][2]["direction_flip"] is True
    assert result["overall"]["decision_changes"] == 1
    assert result["overall"]["direction_flips"] == 1
    # Overhead present for F1 (5/5), absent for D2 bright1 (4/5).
    assert result["trials"][0]["phases"]["bright1"]["overhead_views"] == 5
    assert "fk_minus_overhead" in result["trials"][0]["phases"]["bright1"]
    assert result["trials"][2]["phases"]["bright1"]["overhead_views"] == 4
    assert result["trials"][2]["phases"]["bright1"]["overhead_mm"] is None
    assert "fk_minus_overhead" not in result["trials"][2]["phases"]["bright1"]
    # Threshold ambiguity tracked for ho_d2 (radius=1.4, bound=0.7 -> uncertain, not wrong_decision).
    assert result["held_out"]["bright1"]["wrist"]["ambiguous"] == 1
    assert result["held_out"]["bright1"]["wrist"]["wrong_decisions"] == 0
    # Matched approaches between dev_left and dev_right.
    assert len(result["matched_approaches"]) == 1
    pair = result["matched_approaches"][0]
    assert (pair["first"], pair["second"]) == ("dev_left", "dev_right")
    assert pair["jaw_delta_mm"] == pytest.approx([0.4, 0.0])
    assert pair["bound_mm"] == pytest.approx(2 * rig["jaw_bound_mm"])
    # by_axis covers all sessions, squares, approaches including holdout entries.
    assert set(result["by_axis"]["square"]) == {"D2", "F1"}
    assert set(result["by_axis"]["approach"]) == {"left", "right"}


def test_score_stereo_rig_dispatches_ref_stereo(tmp_path, monkeypatch):
    rig, truth = _make_rig(tmp_path, ("F1",), stereo=True)
    trial = {"id": "t_stereo", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)
    _write_trial_capture(tmp_path, trial, rig, truth, plan_sha256=plan_sha)
    stereo_calls: list = []
    _patch_scoring_deps(monkeypatch, truth, stereo_calls=stereo_calls)

    result = ps.score(plan_path)
    assert result["overall"]["paired"] == 1
    # 6 gauge checks + 15 trial frames = 21 stereo calls.
    assert len(stereo_calls) == 21


# ---------------------------------------------------------------------------
# 5. Missing/repeated data, plan/calibration integrity, cache & rejection
# ---------------------------------------------------------------------------


def test_score_plan_level_rejections(tmp_path):
    rig, _ = _make_rig(tmp_path, ("F1",))
    t1 = {"id": "t1", "session": "s1", "square": "F1", "approach": "left"}

    # Empty trials
    p, _ = _write_plan(tmp_path, [], rig)
    with pytest.raises(ValueError, match="empty plan"):
        ps.score(p)

    # Duplicate trial IDs
    p, _ = _write_plan(tmp_path, [t1, dict(t1)], rig)
    with pytest.raises(ValueError, match="duplicate trials"):
        ps.score(p)

    # Missing D2 holdout reservation
    p, _ = _write_plan(tmp_path, [t1], rig, holdout={"session": [], "square": ["F1"], "approach": []})
    with pytest.raises(ValueError, match="reserve D2"):
        ps.score(p)

    # Bad optics hash
    (tmp_path / "optics.json").write_bytes(b"{}")
    p, _ = _write_plan(tmp_path, [t1], rig, extra={"optics": "optics.json", "optics_sha256": "0" * 64})
    with pytest.raises(ValueError, match="wrong overhead profile"):
        ps.score(p)

    # Bad trial IDs / squares
    for bad_trial in (
        {**t1, "id": ".."},
        {**t1, "id": "."},
        {**t1, "id": "sub/t1"},
        {**t1, "id": "  "},
        {**t1, "square": "I9"},
        {**t1, "square": "f1"},
    ):
        p, _ = _write_plan(tmp_path, [bad_trial], rig)
        with pytest.raises(ValueError, match="bad trial"):
            ps.score(p)


@pytest.mark.parametrize(
    ("mutation", "expected_substr"),
    [
        ("missing_capture", "missing evidence"),
        ("missing_jpg", "missing evidence"),
        ("incomplete_false", "aborted early"),
        ("incomplete_int", "incomplete capture"),
        ("trial_mismatch", "trial differs from plan"),
        ("plan_sha_mismatch", "plan changed since capture"),
        ("cal_hash_mismatch", "calibration changed since capture"),
        ("board_id_mismatch", "calibration mismatch"),
        ("incomplete_triplet", "incomplete triplet"),
        ("tampered_jpg", "changed or duplicate frame"),
        ("duplicate_in_trial", "changed or duplicate frame"),
        ("reordered_seq", "reordered exposure"),
        ("repeated_seq", "reordered exposure"),
        ("stale_delivery", "invalid exposure or delivery time"),
        ("future_wall", "invalid exposure or delivery time"),
        ("view_skew", "view skew"),
    ],
)
def test_score_missing_repeated_and_corrupt_data_rejections(tmp_path, monkeypatch, mutation, expected_substr):
    rig, truth = _make_rig(tmp_path, ("F1",))
    trial = {"id": "t1", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)
    folder, manifest = _write_trial_capture(tmp_path, trial, rig, truth, plan_sha256=plan_sha)
    _patch_scoring_deps(monkeypatch, truth)

    if mutation == "missing_capture":
        (folder / "capture.json").unlink()
    elif mutation == "missing_jpg":
        (folder / f"bright1-0-{wc.WRIST}.jpg").unlink()
    elif mutation == "incomplete_false":
        manifest["complete"] = False
        manifest["failure"] = "aborted early"
    elif mutation == "incomplete_int":
        manifest["complete"] = 1
    elif mutation == "trial_mismatch":
        manifest["trial"] = {**trial, "approach": "right"}
    elif mutation == "plan_sha_mismatch":
        manifest["plan_sha256"] = "f" * 64
    elif mutation == "cal_hash_mismatch":
        manifest["calibrations"]["wrist_calibration.json"] = "0" * 64
    elif mutation == "board_id_mismatch":
        manifest["identity"]["board"] = "other-board"
    elif mutation == "incomplete_triplet":
        manifest["frames"].pop()
    elif mutation == "tampered_jpg":
        p = folder / f"bright1-0-{wc.WRIST}.jpg"
        p.write_bytes(p.read_bytes() + b"\x00")
    elif mutation == "duplicate_in_trial":
        src = (folder / f"bright1-0-{wc.WRIST}.jpg").read_bytes()
        (folder / f"bright1-1-{wc.WRIST}.jpg").write_bytes(src)
        manifest["frames"][1]["views"][wc.WRIST]["sha256"] = hashlib.sha256(src).hexdigest()
    elif mutation == "reordered_seq":
        manifest["frames"][1]["views"][wc.WRIST]["seq"] = manifest["frames"][0]["views"][wc.WRIST]["seq"] - 1
    elif mutation == "repeated_seq":
        manifest["frames"][1]["views"][wc.WRIST]["seq"] = manifest["frames"][0]["views"][wc.WRIST]["seq"]
    elif mutation == "stale_delivery":
        m = manifest["frames"][0]["views"][wc.WRIST]
        m["received_wall"] = m["wall"] + wc.MAX_FRAME_AGE_S + 0.1
    elif mutation == "future_wall":
        m = manifest["frames"][0]["views"][wc.WRIST]
        m["received_wall"] = m["wall"] - wc.MAX_FUTURE_WALL_S - 0.05
    elif mutation == "view_skew":
        manifest["frames"][0]["views"][wc.OVERHEAD]["mono"] += 0.5
        manifest["frames"][0]["views"][wc.OVERHEAD]["wall"] += 0.5
        manifest["frames"][0]["views"][wc.OVERHEAD]["received_wall"] += 0.5

    if mutation != "missing_capture":
        (folder / "capture.json").write_text(json.dumps(manifest))

    res = ps.score(plan_path)
    assert res["overall"]["paired"] == 0
    assert res["trials"][0]["accepted"] is False
    assert expected_substr in res["trials"][0]["failure"]


def test_score_duplicate_frame_across_trials_rejected(tmp_path, monkeypatch):
    rig, truth = _make_rig(tmp_path, ("F1",))
    t1 = {"id": "t1", "session": "s1", "square": "F1", "approach": "left"}
    t2 = {"id": "t2", "session": "s1", "square": "F1", "approach": "right"}
    plan_path, plan_sha = _write_plan(tmp_path, [t1, t2], rig)
    f1, _ = _write_trial_capture(tmp_path, t1, rig, truth, plan_sha256=plan_sha, marker_start=500, t0=1000.0)
    f2, m2 = _write_trial_capture(tmp_path, t2, rig, truth, plan_sha256=plan_sha, marker_start=600, t0=2000.0)
    # Plant exact bytes of t1's frame into t2 with updated sha256.
    reused = (f1 / f"bright1-0-{wc.WRIST}.jpg").read_bytes()
    (f2 / f"bright1-0-{wc.WRIST}.jpg").write_bytes(reused)
    m2["frames"][0]["views"][wc.WRIST]["sha256"] = hashlib.sha256(reused).hexdigest()
    (f2 / "capture.json").write_text(json.dumps(m2))
    _patch_scoring_deps(monkeypatch, truth)

    res = ps.score(plan_path)
    assert res["trials"][0]["accepted"] is True
    assert res["trials"][1]["accepted"] is False
    assert "changed or duplicate frame" in res["trials"][1]["failure"]


def test_score_same_square_gauge_validated_across_multiple_trials(tmp_path, monkeypatch):
    rig, truth = _make_rig(tmp_path, ("F1",))
    t1 = {"id": "t1", "session": "s1", "square": "F1", "approach": "left"}
    t2 = {"id": "t2", "session": "s1", "square": "F1", "approach": "right"}
    plan_path, plan_sha = _write_plan(tmp_path, [t1, t2], rig)
    _write_trial_capture(tmp_path, t1, rig, truth, plan_sha256=plan_sha, marker_start=500, t0=1000.0)
    _write_trial_capture(tmp_path, t2, rig, truth, plan_sha256=plan_sha, marker_start=600, t0=2000.0)
    validate_calls = [0]
    real_validate = ref.validate

    def _counting_validate(*args, **kwargs):
        validate_calls[0] += 1
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(ref, "validate", _counting_validate)
    _patch_scoring_deps(monkeypatch, truth)

    res = ps.score(plan_path)
    assert res["overall"]["paired"] == 2
    assert validate_calls[0] == 2  # uncached per-trial validation, without false gauge reuse errors


# ---------------------------------------------------------------------------
# 6. Gap, drift, clock step & gripper across transitions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "expected_substr"),
    [
        ("gap", "encoder history gap"),
        ("drift", "motion across triplet"),
        ("gripper_closed", "not open preclose"),
        ("clock_step", "clock step"),
    ],
)
def test_score_gap_drift_clock_and_gripper_across_transitions(tmp_path, monkeypatch, kind, expected_substr):
    rig, truth = _make_rig(tmp_path, ("F1",))
    trial = {"id": "t_trans", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)

    # Transitions lie around t in [1002.0, 1003.5] (between bright1 and dim).
    def _mutate(_idx, item):
        t = item["monotonic"]
        if kind == "gap" and 1002.1 <= t <= 1002.9:
            return None  # 0.9 s gap strictly during bright1 -> dim transition
        if kind == "drift" and 1002.4 <= t <= 1002.6:
            item["positions"]["shoulder_pan"] += wc.MAX_JOINT_DRIFT_DEG + 0.15
        if kind == "clock_step" and 1002.5 <= t <= 1003.0:
            item["timestamp"] += wc.MAX_CLOCK_SKEW_S + 0.03
        return item

    pose = _pose(gripper=17.5) if kind == "gripper_closed" else _pose()
    _write_trial_capture(
        tmp_path, trial, rig, truth, plan_sha256=plan_sha, pose=pose, history_mutator=_mutate
    )
    _patch_scoring_deps(monkeypatch, truth)

    res = ps.score(plan_path)
    assert res["trials"][0]["accepted"] is False
    assert expected_substr in res["trials"][0]["failure"]


def test_score_unbracketed_non_wrist_exposure_rejected(tmp_path, monkeypatch):
    rig, truth = _make_rig(tmp_path, ("F1",))
    trial = {"id": "t_unbr", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)
    folder, manifest = _write_trial_capture(tmp_path, trial, rig, truth, plan_sha256=plan_sha)
    # Trim encoder history right after last wrist mono but BEFORE last overhead mono.
    last_wrist_mono = manifest["frames"][-1]["views"][wc.WRIST]["mono"]
    last_ov_mono = manifest["frames"][-1]["views"][wc.OVERHEAD]["mono"]
    assert last_ov_mono > last_wrist_mono
    mid_cut = round((last_wrist_mono + last_ov_mono) / 2, 6)
    samples = [s for s in manifest["history"]["samples"] if s["monotonic"] < last_wrist_mono]
    samples.append({"monotonic": mid_cut, "timestamp": round(mid_cut + WALL_BASE, 6), "positions": _pose()})
    manifest["history"]["samples"] = samples
    (folder / "capture.json").write_text(json.dumps(manifest))
    _patch_scoring_deps(monkeypatch, truth)

    res = ps.score(plan_path)
    assert res["trials"][0]["accepted"] is False


# ---------------------------------------------------------------------------
# 7. Physical camera ID checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_cam", ["side_uid", "wrist_uid", "overhead_uid", "frame_uid", "frame_cam"])
def test_score_physical_camera_id_checks(tmp_path, monkeypatch, bad_cam):
    rig, truth = _make_rig(tmp_path, ("F1",))
    trial = {"id": "t_uid", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)
    uids = {wc.WRIST: WRIST_UID, cap.SIDE: SIDE_UID, wc.OVERHEAD: OVERHEAD_UID}
    if bad_cam == "side_uid":
        uids[cap.SIDE] = "wrong-side"
    elif bad_cam == "wrist_uid":
        uids[wc.WRIST] = "wrong-wrist"
    elif bad_cam == "overhead_uid":
        uids[wc.OVERHEAD] = "wrong-overhead"
    folder, manifest = _write_trial_capture(tmp_path, trial, rig, truth, plan_sha256=plan_sha, camera_uids=uids)
    if bad_cam == "frame_uid":
        manifest["frames"][0]["views"][cap.SIDE]["camera_unique_id"] = "spoofed-uid"
        (folder / "capture.json").write_text(json.dumps(manifest))
    elif bad_cam == "frame_cam":
        manifest["frames"][0]["views"][cap.SIDE]["camera"] = wc.WRIST
        (folder / "capture.json").write_text(json.dumps(manifest))
    _patch_scoring_deps(monkeypatch, truth)

    res = ps.score(plan_path)
    assert res["trials"][0]["accepted"] is False
    assert res["trials"][0]["failure"] in ("wrong camera", "capture camera mismatch")


# ---------------------------------------------------------------------------
# 8. Gauge failures & trial-level perception/geometry rejections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "expected_substr"),
    [
        ("exceeds_bound", "gauge exceeds declared bound"),
        ("tampered_gauge", "changed or reused gauge image"),
        ("reused_in_same_trial", "changed or reused gauge image"),
        ("collinear_gauges", "missing independent two-axis"),
        ("missing_dim_check", "missing independent two-axis"),
        ("blank_survey_id", "missing survey identity"),
        ("gauge_outside_site", "gauge outside surveyed site or height"),
        ("gauge_wrong_height", "gauge outside surveyed site or height"),
    ],
)
def test_score_gauge_failures(tmp_path, monkeypatch, mode, expected_substr):
    rig, truth = _make_rig(tmp_path, ("F1",))
    trial = {"id": "t_g", "session": "s1", "square": "F1", "approach": "left"}
    if mode == "collinear_gauges":
        # Make dim gauge jaw offsets collinear along file axis only.
        dim_checks = [c for c in rig["checks"] if c["light"] == "dim"]
        dim_checks[2]["jaw"][0] = dim_checks[0]["jaw"][0] + 5.0
        dim_checks[2]["jaw"][1] = dim_checks[0]["jaw"][1]
        # Keep mocked measure matching the updated check so only rank fails.
        m_img = cv2.imread(str(tmp_path / dim_checks[2]["image"]))
        truth[_decode_marker_id(m_img)]["jaw"] = list(dim_checks[2]["jaw"])
    elif mode == "missing_dim_check":
        rig["checks"] = [c for c in rig["checks"] if not (c["light"] == "dim" and c["image"].endswith("_2_side.jpg"))]
    elif mode == "blank_survey_id":
        rig["survey_id"] = "   "
    elif mode == "gauge_outside_site":
        c0 = rig["checks"][0]
        c0["pawn"][0] += 25.0
        m_img = cv2.imread(str(tmp_path / c0["image"]))
        truth[_decode_marker_id(m_img)]["pawn"] = list(c0["pawn"])
    elif mode == "gauge_wrong_height":
        c0 = rig["checks"][0]
        c0["jaw"][2] += 10.0
        m_img = cv2.imread(str(tmp_path / c0["image"]))
        truth[_decode_marker_id(m_img)]["jaw"] = list(c0["jaw"])

    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)
    folder, manifest = _write_trial_capture(tmp_path, trial, rig, truth, plan_sha256=plan_sha)

    if mode == "exceeds_bound":
        c0 = rig["checks"][0]
        m_img = cv2.imread(str(tmp_path / c0["image"]))
        truth[_decode_marker_id(m_img)]["jaw"][0] += rig["jaw_bound_mm"] + 0.5
    elif mode == "tampered_gauge":
        gp = tmp_path / rig["checks"][0]["image"]
        gp.write_bytes(gp.read_bytes() + b"\x00")
    elif mode == "reused_in_same_trial":
        gbytes = (tmp_path / rig["checks"][0]["image"]).read_bytes()
        (folder / f"bright1-0-{cap.SIDE}.jpg").write_bytes(gbytes)
        manifest["frames"][0]["views"][cap.SIDE]["sha256"] = hashlib.sha256(gbytes).hexdigest()
        (folder / "capture.json").write_text(json.dumps(manifest))

    _patch_scoring_deps(monkeypatch, truth)
    res = ps.score(plan_path)
    assert res["trials"][0]["accepted"] is False
    assert expected_substr in res["trials"][0]["failure"]


@pytest.mark.parametrize(
    ("mode", "expected_substr"),
    [
        ("dim_too_bright", "wrong lighting"),
        ("dim_too_dark", "wrong lighting"),
        ("bright_too_dark", "wrong lighting"),
        ("jaw_moved", "jaw moved or inconsistent"),
        ("pawn_moved", "pawn moved or inconsistent"),
        ("pawn_outside_sq", "pawn outside trial square"),
        ("pawn_off_board", "pawn outside trial square"),
        ("jaw_wrong_z", "outside surveyed working height"),
        ("wrist_rejected", "wrist rejected"),
        ("bright_disagree", "bright disagreement"),
    ],
)
def test_score_trial_level_rejections(tmp_path, monkeypatch, mode, expected_substr):
    rig, truth = _make_rig(tmp_path, ("F1",))
    trial = {"id": "t_rej", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)

    lumas = {"bright1": 150, "dim": 62, "bright2": 152}
    jaw_rel = (2.0, -1.0, 48.0)
    pawn_rel = (0.0, 0.0, 0.0)
    side_override = None

    if mode == "dim_too_bright":
        lumas["dim"] = 75
    elif mode == "dim_too_dark":
        lumas["dim"] = 50
    elif mode == "bright_too_dark":
        lumas["bright1"] = 80
    elif mode == "jaw_moved":
        side_override = lambda ph, n, cx, cy: {
            "jaw": [cx + (4.0 if ph == "dim" else 2.0), cy - 1.0, 48.0],
            "pawn": [cx, cy, 0.0],
            "max_corner_px": 0.2,
        }
    elif mode == "pawn_moved":
        side_override = lambda ph, n, cx, cy: {
            "jaw": [cx + 2.0, cy - 1.0, 48.0],
            "pawn": [cx + (1.5 if ph == "bright2" else 0.0), cy, 0.0],
            "max_corner_px": 0.2,
        }
    elif mode == "pawn_outside_sq":
        pawn_rel = (21.0, 0.0, 0.0)
    elif mode == "pawn_off_board":
        pawn_rel = (0.0, 0.0, 1.0)
    elif mode == "jaw_wrong_z":
        jaw_rel = (2.0, -1.0, 52.0)

    _write_trial_capture(
        tmp_path, trial, rig, truth, plan_sha256=plan_sha,
        phase_lumas=lumas, jaw_rel_mm=jaw_rel, pawn_rel_mm=pawn_rel,
        side_meas_override=side_override,
    )

    call = [0]

    def _est(poses, cal=None):
        call[0] += 1
        if mode == "wrist_rejected" and call[0] == 2:
            return _make_est(ok=False, pawn_detected=False, reasons=["low_head_cnr"])
        if mode == "bright_disagree" and call[0] == 3:
            return _make_est(df=5.0, dr=-1.0, uncertainty_mm=0.5)
        return _make_est(df=2.0, dr=-1.0, uncertainty_mm=0.5)

    _patch_scoring_deps(monkeypatch, truth, est_fn=_est)
    res = ps.score(plan_path)
    assert res["trials"][0]["accepted"] is False
    assert expected_substr in res["trials"][0]["failure"]
    if mode == "wrist_rejected":
        assert res["overall"]["dim"]["wrist_rejections"] == {"low_head_cnr": 1}


# ---------------------------------------------------------------------------
# 9. Capture and scoring regressions
# ---------------------------------------------------------------------------


def test_capture_waits_for_fresh_10hz_camera_frame(tmp_path, monkeypatch):
    clock = _FakeClock(mono=1000.0)
    rig, truth = _make_rig(tmp_path, ("F1",))
    trial = {"id": "t_10hz", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)
    _install_mock_http(monkeypatch, clock, fps=10.0, truth_by_marker=truth)
    _patch_scoring_deps(monkeypatch, truth)

    cap.record(tmp_path / trial["id"], trial, interval=3.0, plan_sha256=plan_sha)
    scored = ps.score(plan_path)
    assert scored["trials"][0]["accepted"] is True, scored["trials"][0].get("failure")


def test_reject_cross_square_gauge_as_capture_frame(tmp_path, monkeypatch):
    rig, truth = _make_rig(tmp_path, ("F1", "D1"))
    t1 = {"id": "t1", "session": "s1", "square": "F1", "approach": "left"}
    t2 = {"id": "t2", "session": "s1", "square": "D1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [t1, t2], rig)
    _write_trial_capture(tmp_path, t1, rig, truth, plan_sha256=plan_sha, marker_start=500, t0=1000.0)
    f2, m2 = _write_trial_capture(tmp_path, t2, rig, truth, plan_sha256=plan_sha, marker_start=600, t0=2000.0)
    # Reuse F1's first gauge image as a wrist capture frame in D1's trial.
    f1_gauge = next(c for c in rig["checks"] if c["square"] == "F1")
    gbytes = (tmp_path / f1_gauge["image"]).read_bytes()
    (f2 / f"bright1-0-{wc.WRIST}.jpg").write_bytes(gbytes)
    m2["frames"][0]["views"][wc.WRIST]["sha256"] = hashlib.sha256(gbytes).hexdigest()
    (f2 / "capture.json").write_text(json.dumps(m2))
    _patch_scoring_deps(monkeypatch, truth)

    res = ps.score(plan_path)
    assert res["trials"][0]["accepted"] is True
    assert res["trials"][1]["accepted"] is False


def test_reject_blank_overhead_uid(tmp_path, monkeypatch):
    rig, truth = _make_rig(tmp_path, ("F1",), overhead_uid="")
    trial = {"id": "t_blank_ov", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)
    _write_trial_capture(tmp_path, trial, rig, truth, plan_sha256=plan_sha)
    _patch_scoring_deps(monkeypatch, truth)

    res = ps.score(plan_path)
    assert res["trials"][0]["accepted"] is False


def test_reject_holdout_strings(tmp_path, monkeypatch):
    rig, truth = _make_rig(tmp_path, ("F1",))
    trial = {"id": "t_str_ho", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(
        tmp_path, [trial], rig, holdout={"session": "s10", "square": ["D2"], "approach": []}
    )
    _write_trial_capture(tmp_path, trial, rig, truth, plan_sha256=plan_sha)
    _patch_scoring_deps(monkeypatch, truth)

    with pytest.raises(ValueError):
        ps.score(plan_path)


def test_strict_json_on_nonfinite_estimator_output(tmp_path, monkeypatch):
    rig, truth = _make_rig(tmp_path, ("F1",))
    trial = {"id": "t_nan", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)
    _write_trial_capture(tmp_path, trial, rig, truth, plan_sha256=plan_sha)
    _patch_scoring_deps(
        monkeypatch,
        truth,
        est_fn=lambda poses, cal=None: _make_est(ok=False, pawn_detected=False, uncertainty_mm=float("nan"), reasons=["bad"]),
    )

    res = ps.score(plan_path)
    json.dumps(res, allow_nan=False)


def test_exclude_wrong_lighting_from_dim_availability(tmp_path, monkeypatch):
    rig, truth = _make_rig(tmp_path, ("F1",))
    trial = {"id": "t_lit", "session": "s1", "square": "F1", "approach": "left"}
    plan_path, plan_sha = _write_plan(tmp_path, [trial], rig)
    _write_trial_capture(
        tmp_path, trial, rig, truth, plan_sha256=plan_sha,
        phase_lumas={"bright1": 150, "dim": 150, "bright2": 150},
    )
    _patch_scoring_deps(monkeypatch, truth)

    res = ps.score(plan_path)
    assert res["trials"][0]["accepted"] is False
    assert res["trials"][0]["failure"] == "wrong lighting"
    assert res["overall"]["dim"]["wrist_available"] == 0


def test_reject_capture_overrun_during_final_shot(tmp_path, monkeypatch):
    clock = _FakeClock(mono=1000.0)
    trial = {"id": "t_last_overrun", "session": "s1", "square": "F1", "approach": "left"}
    shots = [0]

    def _slow_fifth_overhead(cam, clk):
        if cam == wc.OVERHEAD:
            shots[0] += 1
            if shots[0] == cap.COUNT:
                clk.mono += 4.0  # pushes past target + interval on the final shot of bright1

    _install_mock_http(monkeypatch, clock, on_camera=_slow_fifth_overhead)
    with pytest.raises(ValueError, match="burst overran phase"):
        cap.record(tmp_path / trial["id"], trial, interval=3.0)
