"""Stationary post-lift re-observation, including the guided transfer state machine."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_control_wrist import _PawnSimBus, _SimOverheadObserver, _SimWristObserver, _SimWristWorld

from sim2claw.control import chess_transfer as ct, wrist_observer as wo
from sim2claw.control.arm import SO101Arm


@pytest.mark.parametrize("fault", [
    "none", "prelift", "miss", "mixed", "slip", "drift", "gap", "rim", "nested_gap",
    "stale", "duplicate", "timeout", "fresh_conflict", "bad_vote", "no_reference", "split", "probe_conflict",
    "untagged_ref", "untrusted_pink_ref", "capture_error", "seq_not_after_contact",
])
def test_remeter_only_two_fresh_post_lift_votes(monkeypatch, fault):
    obs = wo.WristObserver(sleeper=lambda _: None)
    pose = dict.fromkeys(ct.JOINTS, 1.)
    pose["gripper"] = 6.631
    if fault == "untagged_ref":
        ref = wo.LiftReference(pose, 93.)
    elif fault == "untrusted_pink_ref":
        ref = wo.LiftReference(
            pose,
            90.,
            contact_method="pink",
            method_gaps={},
            contact_diagnostics={"method_gaps_explicit": True, "pink_reference_rejected": "probe_red_0.975_unstable"},
        )
    elif fault == "seq_not_after_contact":
        ref = wo.LiftReference(pose, 93., contact_method="shadow", contact_frame_seq=5)
    else:
        ref = wo.LiftReference(pose, 93., contact_method="shadow")
    reads = []
    monkeypatch.setattr(wo.time, "monotonic", lambda: 6.)

    def capture(*args, **kw):
        reads.append(kw)
        n = len(reads)
        if n == 1 and fault == "capture_error":
            return None, None, {"skew_ms": 999.0}, "pose_skew_exceeded"
        if n == 8 and fault == "timeout":
            return None, None, {}, "wrist_frame_timeout"
        seq = 7 if n == 8 and fault == "duplicate" else n
        t = 6. if n == 7 and fault == "stale" else float(n)
        pos = pose.copy()
        if fault == "slip" and n == 8:
            pos["gripper"] = 6.36
        if fault == "drift" and n == 2:
            pos["wrist_roll"] += 1.
        return SimpleNamespace(seq=seq, t_exposure_mono=t), n, {"positions": pos}, "ok"

    def sample(n, cal, opening, *, remeter=False):
        if n == 1:
            if fault == "mixed":
                return n, 1., None, {"dark_limit": 34.}
            if fault == "miss":
                return n, 1., {"raw_fixed_px": 0}, None
            if fault == "nested_gap":
                return n, 1., {"probe": {"gap_px": 29}}, None
            if fault == "probe_conflict":
                return n, 1., {"probe_gap_px": 42, "gap_px": 91}, None
        if fault == "fresh_conflict" and n == 7 and not remeter:
            return n, 1., {"probe": {"gap_px": 20}}, None
        if not remeter:
            return n, 1., {"probe": {"contact_columns": 39}}, None
        assert n in (7, 8)
        if fault == "rim" and n == 8:
            return n, 1., {"shadow_rim": "occluded"}, None
        return n, 1., None, {"dark_limit": 34. if fault == "no_reference" else 38.}

    def analyze(n, **kw):
        gap = 110. if fault == "gap" else 87. if n == 8 and fault == "split" else 102.
        return wo.WristGraspVerification(True, not (fault == "bad_vote" and n == 8), "plinth", gap)

    monkeypatch.setattr(obs, "capture_matched_frame", capture)
    monkeypatch.setattr(wo, "_closed_wrist_sample", sample)
    monkeypatch.setattr(wo, "analyze_grasp_verify_frame", analyze)
    out = obs.verify_grasp_after_lift(None, held_gripper_pct=6.631, max_attempts=6,
                                      after_mono=0., lift_reference=None if fault == "prelift" else ref)
    assert out.held == out.ok == (fault == "none")
    assert "attempts_log" in out.diagnostics
    assert len(out.diagnostics["attempts_log"]) == len(reads)
    if fault == "none":
        assert out.attempts == len(reads) == 8
        assert out.diagnostics["remeter"] == "confirmed"
        assert out.diagnostics["comparison_method"] == "shadow"
        assert [r["after_seq"] for r in reads[-2:]] == [6, 7]
        assert [r["after_mono"] for r in reads[-2:]] == [6., 7.]
    if fault in ("nested_gap", "probe_conflict", "seq_not_after_contact"):
        assert len(reads) == 1
    if fault in ("mixed", "prelift", "miss", "untagged_ref", "untrusted_pink_ref", "capture_error"):
        assert len(reads) == 6
    if fault in ("untagged_ref", "untrusted_pink_ref"):
        assert out.diagnostics["remeter_failure"] == "untrusted_contact_reference"
    if fault == "capture_error":
        assert out.diagnostics["remeter_ineligible_reason"] == "capture_error:pose_skew_exceeded"
    if fault == "mixed":
        assert out.diagnostics["remeter_ineligible_reason"] == "mixed_with_ordinary_vote"
        assert out.diagnostics["first_vote"]["detector"] == "shadow"
    if fault == "seq_not_after_contact":
        assert out.reason == "unconfirmed_lift_pose"
        assert out.diagnostics["pose_detail"]["failure"] == "seq_not_after_contact"
    if fault == "gap":
        assert out.diagnostics["remeter_failure"] == "conflicting_grip"
        assert out.diagnostics["remeter_rejection"]["comparison_method"] == "shadow"
        assert out.diagnostics["remeter_rejection"]["delta_px"] == 17.0


@pytest.mark.parametrize("case", [
    "pink_ok", "pink_inward_collapse", "pink_outward_shift", "pink_remeter_unstable", "pink_inter_vote_split",
])
def test_same_method_pink_remeter_and_diagnostics(monkeypatch, case):
    """When pre-lift only has a trustworthy pink gap, remeter compares pink-to-pink (never shadow-to-pink)."""
    obs = wo.WristObserver(sleeper=lambda _: None)
    pose = dict.fromkeys(ct.JOINTS, 1.)
    pose["gripper"] = 6.631
    ref = wo.LiftReference(pose, 89.0, contact_method="pink", method_gaps={"pink": 89.0}, contact_frame_seq=10)
    reads = []
    monkeypatch.setattr(wo.time, "monotonic", lambda: 16.)

    def capture(*args, **kw):
        reads.append(kw)
        n = len(reads)
        return SimpleNamespace(seq=20 + n, t_exposure_mono=10. + n), 20 + n, {"positions": pose.copy()}, "ok"

    def sample(n, cal, opening, *, remeter=False):
        if not remeter:
            return n, 1., {"probe": {"contact_columns": 42}}, None
        return n, 1., None, {"dark_limit": 38.08}

    def analyze(n, **kw):
        # Shadow gap is 102 (13 px above pre-lift pink 89!) on pink_ok,
        # and 90 (1 px above pre-lift pink 89!) on pink_inward_collapse (which old cross-method accepted!).
        gap = 90.0 if case == "pink_inward_collapse" else 102.0
        return wo.WristGraspVerification(True, True, "plinth", gap)

    def pink_ref(img, cal):
        if case == "pink_remeter_unstable" and img == 28:
            return None, {"pink_reference_rejected": "probe_red_0.975_unstable", "pink_gap_px": 92.0, "probe_gap_px": 125.0}
        if case == "pink_inward_collapse":
            return 77.0, {"pink_gap_px": 77.0, "p90": 208}
        if case == "pink_outward_shift":
            return 105.0, {"pink_gap_px": 105.0, "p90": 208}
        if case == "pink_inter_vote_split" and img == 28:
            return 79.0, {"pink_gap_px": 79.0, "p90": 208}
        return 91.0, {"pink_gap_px": 91.0, "p90": 208}

    monkeypatch.setattr(obs, "capture_matched_frame", capture)
    monkeypatch.setattr(wo, "_closed_wrist_sample", sample)
    monkeypatch.setattr(wo, "analyze_grasp_verify_frame", analyze)
    monkeypatch.setattr(wo, "_trustworthy_pink_reference", pink_ref)
    out = obs.verify_grasp_after_lift(None, held_gripper_pct=6.631, max_attempts=6, after_mono=5., lift_reference=ref)
    assert out.ok == out.held == (case == "pink_ok")
    if case == "pink_ok":
        assert out.diagnostics["remeter"] == "confirmed"
        assert out.diagnostics["comparison_method"] == "pink"
        assert [v["delta_px"] for v in out.diagnostics["votes"]] == [2.0, 2.0]
        assert [v["gap_px"] for v in out.diagnostics["votes"]] == [102.0, 102.0]
    elif case == "pink_remeter_unstable":
        assert out.diagnostics["remeter_failure"] == "untrusted_remeter_pink_reference"
        assert out.diagnostics["remeter_rejection"]["pink_detail"]["pink_reference_rejected"] == "probe_red_0.975_unstable"
    else:
        assert out.diagnostics["remeter_failure"] == "conflicting_grip"
        assert out.diagnostics["remeter_rejection"]["comparison_method"] == "pink"


def test_explicit_lift_reference_from_contact_and_no_hidden_observer_state(monkeypatch):
    """Method provenance flows strictly through LiftReference.from_contact; no hidden observer cache exists."""
    obs = wo.WristObserver(sleeper=lambda _: None)
    pose = dict.fromkeys(ct.JOINTS, 1.)
    pose["gripper"] = 6.631
    now = [100.0]
    monkeypatch.setattr(wo.time, "monotonic", lambda: now[0])

    # 1. Pre-lift contact verified via pink (trustworthy 89.0)
    seq_counter = [5092]

    def capture_pre(*args, **kw):
        seq_counter[0] += 1
        return SimpleNamespace(seq=seq_counter[0], t_exposure_mono=now[0] + seq_counter[0] * 0.01), seq_counter[0], {"positions": pose.copy()}, "ok"

    monkeypatch.setattr(obs, "capture_matched_frame", capture_pre)
    monkeypatch.setattr(wo, "_closed_wrist_sample", lambda n, cal, op, remeter=False: (n, 1.0, None, None))
    monkeypatch.setattr(wo, "analyze_grasp_verify_frame", lambda n, **kw: wo.WristGraspVerification(True, True, "plinth", 89.0))
    monkeypatch.setattr(wo, "_trustworthy_pink_reference", lambda n, cal: (89.0, {"pink_gap_px": 89.0, "p90": 223}))

    contact = obs.verify_grasp_after_lift(None, held_gripper_pct=6.631, max_attempts=6, after_mono=99.0)
    assert contact.ok and contact.held and contact.gap_px == 89.0
    assert contact.frame_seq == 5094
    assert contact.diagnostics["detector"] == "pink"
    assert contact.diagnostics["method_gaps"] == {"pink": 89.0}

    # 2. Post-lift helper
    now[0] = 104.0
    post_seq = [5192]

    def capture_post(*args, **kw):
        post_seq[0] += 1
        return SimpleNamespace(seq=post_seq[0], t_exposure_mono=now[0] + (post_seq[0] - 5192) * 0.05), post_seq[0], {"positions": pose.copy()}, "ok"

    def sample_post(n, cal, op, *, remeter=False):
        if not remeter:
            return n, 1.0, {"probe": {"contact_columns": 44}}, None
        return n, 1.0, None, {"dark_limit": 38.08}

    monkeypatch.setattr(obs, "capture_matched_frame", capture_post)
    monkeypatch.setattr(wo, "_closed_wrist_sample", sample_post)
    monkeypatch.setattr(wo, "analyze_grasp_verify_frame", lambda n, **kw: wo.WristGraspVerification(True, True, "plinth", 102.0))
    monkeypatch.setattr(wo, "_trustworthy_pink_reference", lambda n, cal: (91.0, {"pink_gap_px": 91.0, "p90": 208}))

    # 2a. Untagged 2-arg LiftReference on the SAME observer MUST fail closed (no hidden cache!).
    untagged = obs.verify_grasp_after_lift(
        None, held_gripper_pct=6.631, max_attempts=6, after_mono=103.5,
        lift_reference=wo.LiftReference(pose, contact.gap_px),
    )
    assert not untagged.ok and not untagged.held
    assert untagged.diagnostics["remeter_failure"] == "untrusted_contact_reference"
    assert untagged.diagnostics["reference"]["source"] == "untagged"

    # 2b. Explicit LiftReference.from_contact carries exact method_gaps + frame_seq and confirms pink-to-pink.
    post_seq[0] = 5210
    now[0] = 105.0
    explicit_ref = wo.LiftReference.from_contact(pose, contact)
    assert explicit_ref.contact_method == "pink"
    assert explicit_ref.method_gaps == {"pink": 89.0}
    assert explicit_ref.contact_frame_seq == 5094
    assert explicit_ref.contact_diagnostics.get("method_gaps_explicit") is True
    after = obs.verify_grasp_after_lift(
        None, held_gripper_pct=6.631, max_attempts=6, after_mono=104.5,
        lift_reference=explicit_ref,
    )
    assert after.ok and after.held
    assert after.diagnostics["remeter"] == "confirmed"
    assert after.diagnostics["comparison_method"] == "pink"
    assert after.diagnostics["reference"]["source"] == "explicit"
    assert after.diagnostics["reference"]["contact_frame_seq"] == 5094

    # 2c. Contact with empty method_gaps or missing method_gaps key fails closed via from_contact.
    post_seq[0] = 6300
    for bad_contact in (
        wo.WristGraspVerification(True, True, "plinth", 90.0, frame_seq=6223, diagnostics={"detector": "pink", "method_gaps": {}}),
        wo.WristGraspVerification(True, True, "plinth", 90.0, frame_seq=6223, diagnostics={"detector": "pink"}),
    ):
        bad_ref = wo.LiftReference.from_contact(pose, bad_contact)
        assert bad_ref.trustworthy_gaps() == {}
        post_seq[0] += 10
        now[0] += 1.0
        out = obs.verify_grasp_after_lift(
            None, held_gripper_pct=6.631, max_attempts=6, after_mono=now[0] - 0.5,
            lift_reference=bad_ref,
        )
        assert not out.ok and not out.held
        assert out.diagnostics["remeter_failure"] == "untrusted_contact_reference"


def test_ordinary_two_frame_rejects_detector_mismatch_and_pink_gap_jump(monkeypatch):
    """Ordinary 2-frame verification rejects mixed pink/shadow votes and >10 px held pink jumps, while allowing empty."""
    obs = wo.WristObserver(sleeper=lambda _: None)

    def run_pair(pair_spec):
        idx = [0]
        def capture(*args, **kw):
            i = idx[0]
            idx[0] += 1
            return SimpleNamespace(seq=i + 1, t_exposure_mono=float(i + 1)), i, {"skew_ms": 1.0}, "ok"

        def sample(i, cal, op, *, remeter=False):
            det = pair_spec[i][0]
            return i, 1.0, None, ({"dark_limit": 34.0} if det == "shadow" else None)

        def analyze(i, **kw):
            _, held, grip, gap = pair_spec[i]
            return wo.WristGraspVerification(True, held, grip, gap)

        monkeypatch.setattr(obs, "capture_matched_frame", capture)
        monkeypatch.setattr(wo, "_closed_wrist_sample", sample)
        monkeypatch.setattr(wo, "analyze_grasp_verify_frame", analyze)
        monkeypatch.setattr(wo, "_trustworthy_pink_reference", lambda i, cal: (None, {"pink_reference_rejected": "non_image_frame"}))
        return obs.verify_grasp_after_lift(None, held_gripper_pct=6.631, max_attempts=2)

    # Mixed pink + shadow votes must conflict
    mixed = run_pair([("pink", True, "plinth", 91.0), ("shadow", True, "plinth", 100.0)])
    assert not mixed.ok and not mixed.held and mixed.diagnostics["detector_mismatch"] is True

    # Two held pink votes differing by >10 px must conflict
    jump = run_pair([("pink", True, "plinth", 88.0), ("pink", True, "plinth", 104.0)])
    assert not jump.ok and not jump.held and jump.diagnostics["conflicting_grips"] is True

    # Two empty votes with different open-jaw gaps still confirm empty
    empty = run_pair([("pink", False, "none", 46.0), ("pink", False, "none", 62.0)])
    assert empty.ok and not empty.held


@pytest.mark.parametrize("fault", ["none", "unresolved", "slip", "estop"])
def test_guided_recovery_never_repeats_pickup(tmp_path, monkeypatch, fault):
    import json
    board = ct.load_board_calibration()
    world = _SimWristWorld(src_sq="F1", dst_sq="D1", start_offset_mm=(2.5, 2.5),
                           board_cal=board, held_pct=6.63)
    holder = {}
    bus = _PawnSimBus(world, holder)
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    holder["arm"] = arm
    phases = []
    run = arm.move_trajectory

    def move(segments, **kwargs):
        phases.extend(s[0] for s in segments)
        return run(segments, **kwargs)

    monkeypatch.setattr(arm, "move_trajectory", move)

    class Wrist(_SimWristObserver):
        def verify_grasp_after_lift(self, arm, **kw):
            result = super().verify_grasp_after_lift(arm, **kw)
            if "lift" not in phases:
                assert "lift_reference" not in kw
                return replace(
                    result,
                    frame_seq=41,
                    diagnostics={"detector": "shadow", "method_gaps": {"shadow": result.gap_px}},
                )
            ref = kw["lift_reference"]
            assert ref.contact_gap_px == result.gap_px
            assert ref.contact_method == "shadow"
            assert ref.method_gaps == {"shadow": result.gap_px}
            assert ref.contact_frame_seq == 41
            assert ref.contact_diagnostics.get("method_gaps_explicit") is True
            if fault == "unresolved":
                return replace(result, ok=False, held=False, reason="wrist_exposure_unstable")
            if fault == "estop":
                arm.estop()
            if fault == "slip":
                bus.positions_raw["gripper"] -= 4
            return replace(result, diagnostics={"remeter": "confirmed"})

    wrist = Wrist(world, board)
    name = "pawn-first-rank-1218-v2"
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(dict(
        name=name, board_id=board.calibration_id, wrist_id=wrist.calibration.calibration_id,
        held_gripper_pct=6.5, pickup_approach_mm={"F1->D1": [-3.25, -.9]},
        settled_minus_pinch_mm={"F1->D1": [1., 2.]},
    )))
    monkeypatch.setattr(ct, "RELEASE_PROFILE_PATH", path)
    arm.connect()
    try:
        receipt = ct.run_observed_transfer(
            arm, "F1", "D1", observer=_SimOverheadObserver(world), wrist_observer=wrist,
            board_cal=board, use_wrist=True, speed_scale=100., release_profile=name,
        )
        assert phases.count("grasp_close") == phases.count("lift") == 1
        if fault == "none":
            assert receipt["ok"], receipt["error"]
            assert receipt["pickup_alignment"]["wrist_recovery"] == "confirmed_stationary"
            assert phases.count("carry") == phases.count("release_open") == 1
        else:
            assert not receipt["ok"] and receipt["stage"] == "pickup_verify", receipt["error"]
            assert receipt["error"] == {"estop": "interrupted", "unresolved": "wrist_exposure_unstable",
                                        "slip": "unconfirmed_hold"}[fault]
            assert phases[-1] == "lift"
    finally:
        arm.disconnect()


def test_guided_transfer_scopes_contact_reference_across_calls(tmp_path, monkeypatch):
    """Two sequential transfers sharing one WristObserver never leak contact provenance across calls."""
    import json

    board = ct.load_board_calibration()
    name = "pawn-first-rank-1218-v2"
    seen_refs: list[wo.LiftReference] = []
    active_spec: dict[str, object] = {}
    active_phases: list[str] = []

    class SharedWrist(_SimWristObserver):
        def verify_grasp_after_lift(self, arm_arg, **kw):
            result = super().verify_grasp_after_lift(arm_arg, **kw)
            if "lift" not in active_phases:
                assert "lift_reference" not in kw
                return replace(
                    result,
                    gap_px=active_spec["gap_px"],
                    frame_seq=active_spec["frame_seq"],
                    diagnostics=dict(active_spec["diagnostics"]),
                )
            ref = kw["lift_reference"]
            seen_refs.append(ref)
            if not ref.trustworthy_gaps():
                return replace(
                    result,
                    ok=False,
                    held=False,
                    reason="wrist_exposure_unstable",
                    diagnostics={"remeter_failure": "untrusted_contact_reference"},
                )
            return replace(result, diagnostics={"remeter": "confirmed"})

    call_spec = [
        # Transfer 1: trusted pink contact (gap=89.0, seq=41)
        {"frame_seq": 41, "gap_px": 89.0, "diagnostics": {"detector": "pink", "method_gaps": {"pink": 89.0}}},
        # Transfer 2: untrusted pink contact with the SAME gap_px=89.0 (seq=82, method_gaps={})
        {"frame_seq": 82, "gap_px": 89.0, "diagnostics": {"detector": "pink", "method_gaps": {}}},
    ]

    shared_wrist: SharedWrist | None = None
    for idx, spec in enumerate(call_spec):
        world = _SimWristWorld(
            src_sq="F1", dst_sq="D1", start_offset_mm=(2.5, 2.5),
            board_cal=board, held_pct=6.63,
        )
        if shared_wrist is None:
            shared_wrist = SharedWrist(world, board)
        else:
            shared_wrist.w = world
        active_spec.clear()
        active_spec.update(spec)
        active_phases.clear()

        holder = {}
        bus = _PawnSimBus(world, holder)
        arm = SO101Arm(bus=bus, telemetry_root=tmp_path / f"run{idx}")
        holder["arm"] = arm
        run = arm.move_trajectory

        def move(segments, _run=run, **kwargs):
            active_phases.extend(s[0] for s in segments)
            return _run(segments, **kwargs)

        monkeypatch.setattr(arm, "move_trajectory", move)

        path = tmp_path / "profile.json"
        path.write_text(json.dumps(dict(
            name=name, board_id=board.calibration_id, wrist_id=shared_wrist.calibration.calibration_id,
            held_gripper_pct=6.5, pickup_approach_mm={"F1->D1": [-3.25, -.9]},
            settled_minus_pinch_mm={"F1->D1": [1., 2.]},
        )))
        monkeypatch.setattr(ct, "RELEASE_PROFILE_PATH", path)
        arm.connect()
        try:
            receipt = ct.run_observed_transfer(
                arm, "F1", "D1", observer=_SimOverheadObserver(world), wrist_observer=shared_wrist,
                board_cal=board, use_wrist=True, speed_scale=100., release_profile=name,
            )
        finally:
            arm.disconnect()
        if idx == 0:
            assert receipt["ok"], receipt["error"]
            assert receipt["pickup_alignment"]["wrist_recovery"] == "confirmed_stationary"
        else:
            assert not receipt["ok"]
            assert receipt["error"] == "wrist_exposure_unstable"
            assert receipt["pickup_alignment"]["wrist_recovery"] == "unresolved_possible_load"

    assert len(seen_refs) == 2
    assert seen_refs[0].contact_frame_seq == 41
    assert seen_refs[0].trustworthy_gaps() == {"pink": 89.0}
    assert seen_refs[1].contact_frame_seq == 82
    assert seen_refs[1].trustworthy_gaps() == {}
