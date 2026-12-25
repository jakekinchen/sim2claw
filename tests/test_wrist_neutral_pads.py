"""Offline tests for pad-agnostic neutral-jaw (white jaw + black silicone pad) wrist detection."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from sim2claw.control import wrist_observer as wo

B2_DIR = (Path.home() / "Developer/sim2claw/runs/control/transfers/587BD7A7-7EA2-47FB-ABC2-109A3D56034C")
D1_DIR = (Path.home() / "Developer/sim2claw/runs/control/transfers/28AEF4C5-2E3B-45A4-9A46-E02BA79F6EAB")
NIGHT_CLOSED_DIR = Path(
    str(Path.home()) + "/Developer/Gyroid/outputs/pawn-agent-phase4-live-1222/"
    "v7_night_roundtrip/leg1_D1_F1/controller_evidence"
)


def _make_synthetic_neutral_open(
    *,
    u_head: float = 540.0,
    v_head: float = 408.0,
    bg_bgr: tuple[int, int, int] = (182, 184, 188),
    jaw_bgr: tuple[int, int, int] = (152, 148, 146),
    include_jaw: bool = True,
    include_pawn: bool = True,
) -> np.ndarray:
    """Synthetic 1280x720 open neutral-jaw frame with white jaw body + thin black silicone pad."""
    img = np.full((720, 1280, 3), bg_bgr, dtype=np.uint8)
    # Dark edge border on far left so p10 < p90 - 45 like real camera shroud
    img[:, :120] = (24, 24, 24)
    if include_jaw:
        # Unpainted fixed finger ref [246:290, 254:340] and fixed jaw tip body [320:350, 415:495]
        img[220:356, 230:506] = jaw_bgr
        # Thin black silicone grip pad along bottom tip edge (y=356..369)
        img[356:369, 410:506] = (18, 18, 20)
    if include_pawn:
        s = 1.08
        cv2.circle(img, (int(round(u_head)), int(round(v_head))), int(round(33 * s)), (24, 28, 38), -1)
        cv2.rectangle(
            img,
            (int(round(u_head + 20 * s)), int(round(v_head - 27 * s))),
            (int(round(u_head + 82 * s)), int(round(v_head + 27 * s))),
            (24, 28, 38),
            -1,
        )
        cv2.ellipse(
            img,
            (int(round(u_head + 106 * s)), int(round(v_head))),
            (int(round(42 * s)), int(round(50 * s))),
            0,
            0,
            360,
            (24, 28, 38),
            -1,
        )
    assert wo.is_bgr_frame_clean(img)
    return img


def _make_synthetic_neutral_closed(
    *,
    held: bool = True,
    touching: bool = False,
    pawn_gap_px: int = 114,
    u_edge: float = 610.0,
    bg_val: int = 165,
    jaw_bgr: tuple[int, int, int] = (148, 146, 144),
    occlude_rim: bool = False,
    base_radius_y: int = 62,
) -> np.ndarray:
    """Synthetic 1280x720 closed neutral-jaw frame with white jaws + black silicone pads."""
    img = np.full((720, 1280, 3), bg_val, dtype=np.uint8)
    img[:, :140] = (24, 24, 24)
    # Add light wood texture so blur gate (lap_var >= 4.5) passes realistically
    rng = np.random.default_rng(7578)
    tex = rng.integers(-6, 7, size=(470, 380, 1), dtype=np.int16)
    img[200:670, 340:720] = np.clip(img[200:670, 340:720].astype(np.int16) + tex, 0, 255).astype(np.uint8)

    cy_mid = 414
    if touching:
        img[235:595, 245:505] = jaw_bgr
        img[405:423, 355:505] = (18, 18, 20)
        return img

    y_top = cy_mid - pawn_gap_px // 2
    y_bot = cy_mid + pawn_gap_px // 2
    # Fixed upper white jaw body + reference patch
    img[230:y_top - 6, 245:505] = jaw_bgr
    img[y_top - 6 : y_top, 355:505] = (18, 18, 20)
    # Moving lower white jaw body + reference patch
    img[y_bot + 6 : 605, 310:505] = jaw_bgr
    img[y_bot : y_bot + 6, 355:505] = (18, 18, 20)

    if held:
        cv2.rectangle(img, (365, y_top), (min(505, int(round(u_edge - 25))), y_bot), (14, 16, 18), -1)
        if base_radius_y < 52:
            # Keep pinch corridor dark under jaw tips while shaping a narrower plinth/waist at the rim.
            cv2.rectangle(
                img,
                (505, cy_mid - base_radius_y),
                (int(round(u_edge - 10)), cy_mid + base_radius_y),
                (14, 16, 18),
                -1,
            )
            cv2.ellipse(
                img,
                (int(round(u_edge - 36)), cy_mid),
                (36, base_radius_y),
                0.0,
                0.0,
                360.0,
                (14, 16, 18),
                -1,
            )
        else:
            cv2.rectangle(img, (365, y_top), (int(round(u_edge - 25)), y_bot), (14, 16, 18), -1)
            cv2.ellipse(
                img,
                (int(round(u_edge - 46)), cy_mid),
                (46, base_radius_y),
                0.0,
                0.0,
                360.0,
                (14, 16, 18),
                -1,
            )
    if occlude_rim:
        img[320:520, 505:700] = (120, 120, 122)

    img[246:290, 254:340] = jaw_bgr
    img[555:590, 320:400] = jaw_bgr
    assert wo.is_bgr_frame_clean(img)
    return img


def _pose(gripper_pct: float = 7.578) -> dict[str, float]:
    return {
        "shoulder_pan": -6.11,
        "shoulder_lift": -7.692,
        "elbow_flex": -6.549,
        "wrist_flex": 94.33,
        "wrist_roll": 25.978,
        "gripper": float(gripper_pct),
    }


def _attach_frames(
    obs: wo.WristObserver,
    items: list[tuple[int, float, np.ndarray, dict, str]],
) -> None:
    it = iter(items)

    def _cap(*args, **kwargs):
        nxt = next(it, None)
        if nxt is None:
            return None, None, {"ok": False, "reason": "wrist_frame_timeout"}, "wrist_frame_timeout"
        seq, t_exp, bgr, pm, err = nxt
        return SimpleNamespace(seq=seq, t_exposure_mono=t_exp), bgr, pm, err

    obs.capture_matched_frame = _cap  # type: ignore[method-assign]


def test_synthetic_neutral_open_positive_and_negatives() -> None:
    cal = wo.load_wrist_calibration()
    pos = _make_synthetic_neutral_open()
    bal = wo._wrist_white_reference(pos, cal)
    sample, gain, light = wo._wrist_sample(bal, cal, closed=False)
    assert light is None, f"Expected synthetic neutral open frame to pass: {light}"
    res = wo._analyze_preclose_frame_clean(sample, fk_z_mm=40.0, cal=cal)
    assert res.ok and res.pawn_detected
    assert res.diagnostics.get("jaw_detector") == "neutral_pad"

    # Negative: bright blank with zero jaws
    bright_blank = np.full((720, 1280, 3), 200, dtype=np.uint8)
    assert wo._detect_neutral_open_fixed_jaw(bright_blank) is None
    assert wo._wrist_sample(bright_blank, cal, closed=False)[2] is not None

    # Negative: no jaw in view
    no_jaw = _make_synthetic_neutral_open(include_jaw=False)
    assert wo._detect_neutral_open_fixed_jaw(no_jaw) is None
    assert wo._wrist_sample(no_jaw, cal, closed=False)[2] is not None

    # Negative: dim (p90 < 90)
    too_dim = cv2.convertScaleAbs(pos, alpha=0.4)
    assert wo._wrist_sample(too_dim, cal, closed=False)[2] is not None

    # Negative: occluded upper jaw
    occ = pos.copy()
    occ[200:395, 300:560] = 40
    assert wo._detect_neutral_open_fixed_jaw(occ) is None
    assert wo._wrist_sample(occ, cal, closed=False)[2] is not None

    # Negative: torn frame
    torn = pos.copy()
    torn[:360, :] = 230
    torn[360:, :] = 20
    assert wo._detect_neutral_open_fixed_jaw(torn) is None
    assert wo._wrist_sample(torn, cal, closed=False)[2] is not None


def test_synthetic_neutral_closed_positive_and_negatives() -> None:
    cal = wo.load_wrist_calibration()
    opening = 7.578
    pos = _make_synthetic_neutral_closed(held=True, pawn_gap_px=114)
    sample, gain, fail, contacts = wo._closed_wrist_sample(pos, cal, opening)
    assert fail is None and contacts is not None and contacts.get("pad_mode") == "neutral"
    gv = wo.analyze_grasp_verify_frame(sample, cal=cal, _contacts=contacts)
    assert gv.ok and gv.held and gv.grip_type == "plinth"
    ih = wo.analyze_held_pawn_frame(sample, cal=cal, _contacts=contacts, held_gripper_pct=opening)
    assert ih.ok and ih.pawn_detected and not ih.occluded

    # Negatives: empty corridor, touching jaws, narrow slip, occluded tips, occluded rim, blur, dim, bad aperture
    negatives = [
        ("empty_corridor", _make_synthetic_neutral_closed(held=False), opening),
        ("touching", _make_synthetic_neutral_closed(touching=True), opening),
        ("narrow_slip", _make_synthetic_neutral_closed(held=True, pawn_gap_px=64), opening),
        ("rim_occluded", _make_synthetic_neutral_closed(held=True, occlude_rim=True), opening),
        ("blurred", cv2.GaussianBlur(pos, (31, 31), 9.0), opening),
        ("dim", cv2.convertScaleAbs(pos, alpha=0.45), opening),
        ("aperture_low_6.10", pos, 6.10),
        ("aperture_high_9.50", pos, 9.50),
    ]
    for name, img, op in negatives:
        s_n, _, f_n, c_n = wo._closed_wrist_sample(img, cal, op)
        if f_n is not None:
            continue
        gv_n = wo.analyze_grasp_verify_frame(s_n, cal=cal, _contacts=c_n)
        assert not gv_n.held, f"Negative {name} falsely reported held=True: {gv_n}"

    for name, sl in [
        ("upper_tip_occ", (slice(200, 395), slice(300, 560))),
        ("lower_tip_occ", (slice(395, 670), slice(300, 560))),
        ("pinch_occ", (slice(310, 510), slice(370, 460))),
    ]:
        m = pos.copy()
        m[sl] = 40
        _, _, f_m, c_m = wo._closed_wrist_sample(m, cal, opening)
        assert f_m is not None and c_m is None, f"Mask {name} should fail closed"


def test_neutral_lift_reference_aperture_and_pink_default() -> None:
    cal = wo.load_wrist_calibration()
    pink_contact = wo.WristGraspVerification(
        ok=True, held=True, grip_type="plinth", gap_px=112.0, frame_seq=10,
        diagnostics={"detector": "shadow", "method_gaps": {"shadow": 112.0}},
    )
    pink_ref = wo.LiftReference.from_contact(_pose(6.631), pink_contact, cal=cal)
    assert pink_ref.aperture_min_pct == 6.5 and pink_ref.aperture_max_pct == 6.8
    assert pink_ref.matches(_pose(6.631))
    assert not pink_ref.matches(_pose(7.578))

    neutral_contact = wo.WristGraspVerification(
        ok=True, held=True, grip_type="plinth", gap_px=118.0, frame_seq=20,
        diagnostics={"detector": "shadow", "pad_mode": "neutral", "method_gaps": {"shadow": 118.0}},
    )
    neutral_ref = wo.LiftReference.from_contact(_pose(7.578), neutral_contact, cal=cal)
    assert neutral_ref.matches(_pose(7.578))
    assert not neutral_ref.matches(_pose(6.834))
    assert not neutral_ref.matches(_pose(6.10))
    assert not neutral_ref.matches(_pose(9.50))


def test_release_profile_exposes_neutral_and_pink_held_gripper_pct() -> None:
    from sim2claw.control import chess_transfer

    prof = chess_transfer._release_profile_for_route(
        "pawn-first-rank-1218-v2",
        "D1",
        "F1",
        "board_calibration_v3_trim_20261218T012243Z",
        "wrist_calibration_v2_20261218",
    )
    assert prof["held_gripper_pct"] == 6.5
    assert prof["neutral_held_gripper_pct"] == 7.58


@pytest.mark.skipif(
    not (B2_DIR.is_dir() and D1_DIR.is_dir() and NIGHT_CLOSED_DIR.is_dir()),
    reason="Local black-pad wrist evidence frames not present",
)
def test_replay_real_black_pad_open_and_closed_frames() -> None:
    cal = wo.load_wrist_calibration()

    # 1. Open B2 dim (19:16 failed run 587BD7A7)
    b2_paths = [B2_DIR / "wrist_preclose_light_s17987.jpg", B2_DIR / "wrist_preclose_light_s17988.jpg"]
    b2_res = []
    for p in b2_paths:
        bgr = cv2.imread(str(p))
        assert bgr is not None
        bal = wo._wrist_white_reference(bgr, cal)
        sample, gain, light = wo._wrist_sample(bal, cal, closed=False)
        assert light is None, f"{p.name} rejected: {light}"
        r0 = wo._analyze_preclose_frame_clean(sample, fk_z_mm=42.0, cal=cal)
        assert r0.ok and r0.pawn_detected
        assert r0.diagnostics.get("jaw_detector") == "neutral_pad"
        assert (r0.diagnostics.get("edge_head") or {}).get("ok") is True
        for f in (0.94, 1.07):
            rp = wo._analyze_preclose_frame_clean(
                cv2.convertScaleAbs(bal, alpha=gain * f), fk_z_mm=42.0, cal=cal
            )
            assert rp.ok, f"{p.name} probe {f} failed: {rp.reason}"
            # B2 overlaps neighbor C2 in the wrist view, producing a broader dark correlation plateau
            # (~0.56 score); allow <= 1.1 mm on exposure probe while enforcing < 0.5 mm frame-to-frame.
            assert math.hypot(rp.df_err_mm - r0.df_err_mm, rp.dr_err_mm - r0.dr_err_mm) < 1.1
        b2_res.append(r0)
    assert math.hypot(b2_res[1].df_err_mm - b2_res[0].df_err_mm, b2_res[1].dr_err_mm - b2_res[0].dr_err_mm) < 0.5

    # 2. Open D1 dim (19:17 failed run 28AEF4C5)
    d1_paths = [D1_DIR / "wrist_preclose_light_s19259.jpg", D1_DIR / "wrist_preclose_light_s19266.jpg"]
    d1_res = []
    for p in d1_paths:
        bgr = cv2.imread(str(p))
        assert bgr is not None
        bal = wo._wrist_white_reference(bgr, cal)
        sample, gain, light = wo._wrist_sample(bal, cal, closed=False)
        assert light is None, f"{p.name} rejected: {light}"
        r0 = wo._analyze_preclose_frame_clean(sample, fk_z_mm=44.4, cal=cal)
        assert r0.ok and r0.pawn_detected
        assert r0.diagnostics.get("jaw_detector") == "neutral_pad"
        assert (r0.diagnostics.get("edge_head") or {}).get("ok") is True
        for f in (0.94, 1.07):
            rp = wo._analyze_preclose_frame_clean(
                cv2.convertScaleAbs(bal, alpha=gain * f), fk_z_mm=44.4, cal=cal
            )
            assert rp.ok, f"{p.name} probe {f} failed: {rp.reason}"
            assert math.hypot(rp.df_err_mm - r0.df_err_mm, rp.dr_err_mm - r0.dr_err_mm) < 0.5
        d1_res.append(r0)
    assert math.hypot(d1_res[1].df_err_mm - d1_res[0].df_err_mm, d1_res[1].dr_err_mm - d1_res[0].dr_err_mm) < 0.5

    # 3. Closed D1 (v7_night_roundtrip s607..s613, opening=7.578%)
    closed_files = sorted(NIGHT_CLOSED_DIR.glob("wrist_grasp_light_s*.jpg"))
    assert len(closed_files) >= 4
    opening = 7.578
    pose = _pose(opening)
    pm = {"ok": True, "positions": pose, "skew_ms": 12.0}
    imgs = [cv2.imread(str(p)) for p in closed_files]
    assert all(x is not None for x in imgs)

    obs_gv = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs_gv, [(607 + i, 100.0 + 0.05 * i, imgs[i], pm, "ok") for i in range(len(imgs))])
    gv = obs_gv.verify_grasp_after_lift(None, held_gripper_pct=opening, after_mono=99.9, max_attempts=6)
    assert gv.ok and gv.held and gv.grip_type == "plinth"
    assert gv.diagnostics.get("pad_mode") == "neutral"

    obs_ih = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs_ih, [(607 + i, 100.0 + 0.05 * i, imgs[i], pm, "ok") for i in range(len(imgs))])
    ih = obs_ih.measure_in_hand_offset(None, held_gripper_pct=opening, after_mono=99.9, max_attempts=4)
    assert ih.ok and ih.pawn_detected and not ih.occluded

    # 4. Occlusion masks on s613 must all fail closed
    c613 = imgs[-1]
    assert c613 is not None
    for label, sl in [
        ("upper_jaw", (slice(200, 395), slice(300, 560))),
        ("lower_jaw", (slice(395, 670), slice(300, 560))),
        ("rim", (slice(320, 520), slice(500, 690))),
        ("pinch", (slice(310, 510), slice(370, 460))),
        ("moving_pad", (slice(460, 550), slice(330, 510))),
    ]:
        masked = c613.copy()
        masked[sl] = 40
        _, _, fail, contacts = wo._closed_wrist_sample(masked, cal, opening)
        assert fail is not None and contacts is None, f"s613 mask {label} failed to reject"


HOLD_WALNUT_PATH = Path(
    str(Path.home()) + "/Developer/Gyroid/outputs/pawn-agent-phase4-live-1222/"
    "neutral_pad_live_cal/05_hold_wrist.jpg"
)


@pytest.mark.skipif(not HOLD_WALNUT_PATH.is_file(), reason="Optional walnut hold frame not present")
def test_replay_lifted_neutral_pad_over_walnut_background() -> None:
    """Walnut wood behind lifted black-silicone jaws must not falsely trigger pink_pads_present."""
    cal = wo.load_wrist_calibration()
    bgr = cv2.imread(str(HOLD_WALNUT_PATH))
    assert bgr is not None
    opening = 7.51
    ok_n, info_n = wo._neutral_closed_jaw_tips_present(bgr)
    assert ok_n, f"Expected neutral tips verified on 05_hold_wrist.jpg: {info_n}"

    pose = _pose(opening)
    pm = {"ok": True, "positions": pose, "skew_ms": 12.0}
    obs = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs, [(2265 + i, 200.0 + 0.05 * i, bgr, pm, "ok") for i in range(4)])
    gv = obs.verify_grasp_after_lift(None, held_gripper_pct=opening, after_mono=199.9, max_attempts=4)
    assert gv.ok and gv.held and gv.grip_type == "plinth"
    assert gv.diagnostics.get("pad_mode") == "neutral"

    for label, sl in [
        ("upper_jaw", (slice(200, 395), slice(300, 560))),
        ("lower_jaw", (slice(395, 670), slice(300, 560))),
        ("rim", (slice(320, 520), slice(500, 690))),
    ]:
        masked = bgr.copy()
        masked[sl] = 40
        _, _, fail, contacts = wo._closed_wrist_sample(masked, cal, opening)
        assert fail is not None and contacts is None, f"05_hold_wrist mask {label} failed to reject"


S1356_PATH = Path(
    str(Path.home()) + "/Developer/Gyroid/outputs/pawn-agent-phase4-live-1222/"
    "live_v8_return_F1_D1/leg1_F1_D1/controller_evidence/wrist_in_hand_carry_dst_light_s1356.jpg"
)
S2281_PATH = Path(
    str(Path.home()) + "/Developer/Gyroid/outputs/pawn-agent-phase4-live-1222/"
    "live_v9_autoclear_C2_D1/leg1_D1_E1/controller_evidence/wrist_grasp_light_s2281.jpg"
)
S40056_PATH = Path(
    str(Path.home()) + "/Developer/Gyroid/outputs/pawn-agent-phase4-live-1222/"
    "live_f018ec68_rank1_proof/leg1_D1_F1/controller_evidence/wrist_grasp_light_s40056.jpg"
)


def test_neutral_rim_diameter_floor_and_pink_floor_preserved() -> None:
    """Neutral pads allow D_base >= 80 px while pink pads keep 95 px and narrow/oversized fail closed."""
    cal = wo.load_wrist_calibration()
    assert cal.neutral_min_rim_diameter_px == pytest.approx(80.0)
    assert wo.WristCalibration().neutral_min_rim_diameter_px == pytest.approx(80.0)

    opening = 7.578
    # Synthetic neutral frame with D_base ~ 90 px (between 80 and 95): passes neutral, fails pink.
    mid_img = _make_synthetic_neutral_closed(held=True, pawn_gap_px=114, base_radius_y=45)
    sample, _, fail, contacts = wo._closed_wrist_sample(mid_img, cal, opening)
    assert fail is None and contacts is not None and contacts.get("pad_mode") == "neutral"
    ih_neutral = wo.analyze_held_pawn_frame(sample, cal=cal, _contacts=contacts, held_gripper_pct=opening)
    assert ih_neutral.ok and ih_neutral.pawn_detected and not ih_neutral.occluded
    assert 80.0 <= float(ih_neutral.D_base_px) < 95.0
    assert ih_neutral.diagnostics["diam_bad"] is False

    pink_contacts = {k: v for k, v in contacts.items() if k != "pad_mode"}
    ih_pink = wo.analyze_held_pawn_frame(sample, cal=cal, _contacts=pink_contacts, held_gripper_pct=opening)
    assert not ih_pink.ok and ih_pink.occluded
    assert ih_pink.diagnostics["diam_bad"] is True
    assert ih_pink.reason == "occluded_or_low_contrast_rim"

    # Narrow waist/slip (D_base < 80 px) must fail closed even on neutral pads.
    narrow_img = _make_synthetic_neutral_closed(held=True, pawn_gap_px=114, base_radius_y=36)
    _, _, fail_nar, contacts_nar = wo._closed_wrist_sample(narrow_img, cal, opening)
    assert fail_nar is not None and contacts_nar is None
    assert fail_nar.get("shadow_rim") == "occluded_or_low_contrast_rim"
    assert float(fail_nar["diameter"]) < 80.0


@pytest.mark.skipif(
    not (S1356_PATH.is_file() and S2281_PATH.is_file()),
    reason="Real black-silicone s1356/s2281 replay frames not present",
)
@pytest.mark.parametrize(
    "label,frame_path,seq_id,opening",
    [
        ("s1356", S1356_PATH, 1356, 7.645),
        ("s2281", S2281_PATH, 2281, 7.645),
        *(
            [("s40056", S40056_PATH, 40056, 7.645)]
            if S40056_PATH.is_file()
            else []
        ),
    ],
)
def test_replay_s1356_and_s2281_neutral_pad_positive_and_negatives(
    label: str, frame_path: Path, seq_id: int, opening: float
) -> None:
    """Crisp black-silicone s1356, s2281 & s40056 (D_base ~ 82.8-92.9 px) pass neutral-pad checks; all negatives fail closed."""
    cal = wo.load_wrist_calibration()
    bgr = cv2.imread(str(frame_path))
    assert bgr is not None

    # 1. Direct _closed_wrist_sample + analyze_held_pawn_frame positive verification.
    sample, gain, fail, contacts = wo._closed_wrist_sample(bgr, cal, opening)
    assert fail is None, f"{label} rejected unexpectedly: {fail}"
    assert contacts is not None and contacts.get("pad_mode") == "neutral"
    ih_direct = wo.analyze_held_pawn_frame(sample, cal=cal, _contacts=contacts, held_gripper_pct=opening)
    assert ih_direct.ok and ih_direct.pawn_detected and not ih_direct.occluded
    assert 80.0 <= float(ih_direct.D_base_px) < 95.0
    assert ih_direct.diagnostics["diam_bad"] is False

    # Pink-pad floor (95.0 px) stays strictly enforced when pad_mode != "neutral".
    pink_contacts = {k: v for k, v in contacts.items() if k != "pad_mode"}
    ih_pink = wo.analyze_held_pawn_frame(sample, cal=cal, _contacts=pink_contacts, held_gripper_pct=opening)
    assert not ih_pink.ok and ih_pink.occluded and ih_pink.diagnostics["diam_bad"] is True

    # 2. Full WristObserver 2-frame verify_grasp_after_lift and measure_in_hand_offset pass cleanly.
    pose = _pose(opening)
    pm = {"ok": True, "positions": pose, "skew_ms": 12.0}
    frames = []
    for i in range(4):
        f_img = bgr.copy()
        f_img[0, 0, 0] = np.uint8((int(f_img[0, 0, 0]) + i) % 256)
        frames.append(f_img)
    obs_gv = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs_gv, [(seq_id + i, 300.0 + 0.05 * i, frames[i], pm, "ok") for i in range(4)])
    gv = obs_gv.verify_grasp_after_lift(None, held_gripper_pct=opening, after_mono=299.9, max_attempts=4)
    assert gv.ok and gv.held and gv.grip_type == "plinth", f"{label} verify_grasp failed: {gv}"
    assert gv.diagnostics.get("pad_mode") == "neutral"

    obs_ih = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs_ih, [(seq_id + 10 + i, 300.0 + 0.05 * i, frames[i], pm, "ok") for i in range(4)])
    ih = obs_ih.measure_in_hand_offset(None, held_gripper_pct=opening, after_mono=299.9, max_attempts=4)
    assert ih.ok and ih.pawn_detected and not ih.occluded, f"{label} measure_in_hand failed: {ih}"

    # 3. Strict negative controls on the exact frame must ALL fail closed.
    vc = int(round(float(ih_direct.v_base)))
    u_edge_i = int(round(float(ih_direct.u_edge)))
    u0, u1 = u_edge_i - 70, u_edge_i - 15
    bg_color = tuple(int(x) for x in np.median(bgr[vc - 20 : vc + 20, u_edge_i + 15 : u_edge_i + 45], axis=(0, 1)))
    jaw_color = tuple(int(x) for x in np.median(bgr[246:290, 254:340], axis=(0, 1)))

    # (a) Narrow waist/slip (D_base < 80 px) with intact high gx & bright right bg.
    narrow = bgr.copy()
    narrow[vc - 75 : vc - 32, u0 - 5 : u1 + 5] = bg_color
    narrow[vc + 32 : vc + 75, u0 - 5 : u1 + 5] = bg_color
    _, _, f_nar, c_nar = wo._closed_wrist_sample(narrow, cal, opening)
    assert f_nar is not None and c_nar is None, f"{label} narrow waist/slip must fail closed"
    assert f_nar.get("shadow_rim") == "occluded_or_low_contrast_rim"
    assert float(f_nar["diameter"]) < 80.0

    # (b) Empty corridor.
    empty = bgr.copy()
    empty[360:465, 360:650] = bg_color
    _, _, f_emp, c_emp = wo._closed_wrist_sample(empty, cal, opening)
    assert f_emp is not None and c_emp is None, f"{label} empty corridor must fail closed"

    # (c) Touching jaws.
    touch = bgr.copy()
    touch[345:402, 355:515] = jaw_color
    touch[416:480, 355:515] = jaw_color
    touch[402:416, 355:515] = (18, 18, 20)
    _, _, f_tch, c_tch = wo._closed_wrist_sample(touch, cal, opening)
    assert f_tch is not None and c_tch is None, f"{label} touching jaws must fail closed"

    # (d) Blurred.
    blurred = cv2.GaussianBlur(bgr, (31, 31), 9.0)
    _, _, f_blr, c_blr = wo._closed_wrist_sample(blurred, cal, opening)
    assert f_blr is not None and c_blr is None and f_blr.get("blurred") is True

    # (e) Dim (scale below the 74-luma dim floor regardless of initial exposure).
    p90_raw = float(np.percentile(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 90))
    dim = cv2.convertScaleAbs(bgr, alpha=min(0.45, 62.0 / max(1.0, p90_raw)))
    _, _, f_dim, c_dim = wo._closed_wrist_sample(dim, cal, opening)
    assert f_dim is not None and c_dim is None, f"{label} dim frame must fail closed"

    # (f) Occluded-rim and jaw masks.
    for mask_name, sl in [
        ("rim", (slice(320, 520), slice(500, 690))),
        ("upper_jaw", (slice(200, 395), slice(300, 560))),
        ("lower_jaw", (slice(395, 670), slice(300, 560))),
        ("pinch", (slice(310, 510), slice(370, 460))),
    ]:
        masked = bgr.copy()
        masked[sl] = 40
        _, _, f_m, c_m = wo._closed_wrist_sample(masked, cal, opening)
        assert f_m is not None and c_m is None, f"{label} mask {mask_name} must fail closed"
