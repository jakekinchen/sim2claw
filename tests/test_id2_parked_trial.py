"""Outer shoulder runner boundary tests with a simulated bench and no device access."""
import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace
from contextlib import nullcontext

import pytest

from sim2claw import id2_parked_trial as trial


def authority_files(directory, bound, **changes):
    now = datetime.now(UTC)
    doc = dict(scope=trial.SCOPE, approved=True, physical_engagement_and_release_clearance_accepted=True,
               bindings=bound, reviewed_utc=(now-timedelta(minutes=3)).isoformat(),
               decision_id="review-id", reviewer="offline test")
    directory.mkdir(exist_ok=True)
    (directory / "geometry").mkdir(exist_ok=True)
    (directory / "geometry" / "assessment.json").write_text(json.dumps({"physical_release_envelope_bounded": True}))
    review = directory / "independent-review.json"
    review.write_text(json.dumps(doc))
    pin = sha256(review.read_bytes()).hexdigest()
    (directory / "authorized-review.sha256").write_text(pin)
    op = dict(scope=trial.SCOPE, approved_review_sha256=pin, at_working_independent_supply_switch=True,
              jaws_empty_and_pad_secure=True, hands_and_cables_clear=True, shoulder_and_peer_release_path_clear=True,
              confirmed_utc=now.isoformat(), confirmation_source="fixture")
    (directory / "operator-confirmation.json").write_text(json.dumps({**op, **changes}))


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    bound = {"fixture":"testing"}
    monkeypatch.setattr(trial, "DIRECTORY", tmp_path)
    monkeypatch.setattr(trial, "bindings", lambda: bound)
    authority_files(tmp_path, bound)
    return tmp_path


@pytest.mark.parametrize("change", [
    {"scope": "wrist-only"},
    {"confirmed_utc": (datetime.now(UTC)-timedelta(minutes=2)).isoformat()},
    {"confirmed_utc": (datetime.now(UTC)+timedelta(days=1)).isoformat()},
    {"shoulder_and_peer_release_path_clear": False},
    {"at_working_independent_supply_switch": False},
    {"approved_review_sha256":"wrong"},
])
def test_authority_refuses_old_or_different_operator_approval(fixture, change):
    authority_files(fixture, trial.bindings(), **change)
    with pytest.raises(trial.PhysicalGatewayError):
        trial.authority()


def test_refuses_changed_review_and_changed_geometry(fixture, monkeypatch):
    pin = fixture/"authorized-review.sha256"
    auth = trial.authority()
    monkeypatch.setattr(trial, "bindings", lambda: {})
    with pytest.raises(trial.PhysicalGatewayError):
        trial.authority()
    pin.write_text("stale review")
    with pytest.raises(trial.PhysicalGatewayError):
        trial.authority()
    assert auth["review_sha256"] != "stale review"


def test_unresolved_physical_release_prevents_activation_even_with_review(fixture):
    (fixture / "geometry" / "assessment.json").write_text(json.dumps({"physical_release_envelope_bounded": False}))
    with pytest.raises(trial.PhysicalGatewayError, match="arm's travel"):
        trial.authority()


@pytest.fixture
def offline_bench(fixture, monkeypatch):
    fake = SimpleNamespace(attempts=0, final_error=False, early_camera=None, panic=[], stops=[])
    def stopped(port, *, initial):
        if not initial and fake.final_error:
            raise OSError("disconnected")
        return {"raw":list(trial.shoulder.ANCHOR),"effective_targets":list(trial.shoulder.ANCHOR),
                "goals":list(trial.shoulder.GOALS),"caps":list(trial.shoulder.CAPS),"all_six_torque_off":True}
    def execute(gateway, *, clearance_guard, activation_gate, **kw):
        assert activation_gate()["review_sha256"] and set(clearance_guard())==trial.bench.CAMERA_IDS
        fake.attempts+=1
        return {"status":"completed", "enable_host_s":1.5,"immediate_all_off_host_s":1.8,"errors":[]}
    class Camera:
        def __init__(self, helper, entry, folder):
            self.name=entry["id"]
        def stop(self):
            fake.stops.append(self.name)
        def finish(self):
            return {"first_host_s":1, "last_host_s":1.6 if self.name==fake.early_camera else 3}
    monkeypatch.setattr(trial, "exclusive_session", lambda root:nullcontext())
    monkeypatch.setattr(trial.digital_follower, "make_digital_gateway", lambda:SimpleNamespace(
        identity=SimpleNamespace(follower_port="test", follower_calibration_sha256=trial.bench.PROFILE,
                                 leader_port=trial.digital_follower.DIGITAL_LEADER_PORT)))
    monkeypatch.setattr(trial, "stopped", stopped)
    monkeypatch.setattr(trial, "inventory", lambda:[])
    monkeypatch.setattr(trial, "assigned_cameras", lambda *a: ([{"id":s} for s in trial.bench.CAMERA_IDS], []))
    monkeypatch.setattr(trial, "Camera", Camera)
    for name in ("camera_stamps","fresh_cameras"):
        monkeypatch.setattr(trial.bench,name, lambda cameras: {k:1.1 for k in cameras})
    monkeypatch.setattr(trial.bench, "operator_panic", fake.panic.append)
    monkeypatch.setattr(trial.shoulder, "execute", execute)
    return fake


def test_one_shot_and_independent_release(offline_bench):
    assert trial.run()["passed"]
    with pytest.raises(trial.PhysicalGatewayError, match="already been consumed"):
        trial.run()
    assert offline_bench.attempts==1 and set(offline_bench.stops)==trial.bench.CAMERA_IDS


def test_lost_independent_read_panics_and_retains_incomplete_receipt(offline_bench, fixture):
    offline_bench.final_error=True
    assert not trial.run()["passed"]
    assert offline_bench.panic and json.loads((fixture/"one-shot/receipt.json").read_bytes())["errors"]


def test_incomplete_camera_coverage_prevents_pass(offline_bench):
    offline_bench.early_camera=next(iter(trial.bench.CAMERA_IDS))
    assert not trial.run()["passed"]


def test_refusal_prior_to_claim_preserves_trial(offline_bench, fixture, monkeypatch):
    def changed(*a,**kw):
        raise trial.PhysicalGatewayError("pose changed")
    monkeypatch.setattr(trial,"stopped",changed)
    with pytest.raises(trial.PhysicalGatewayError,match="pose changed"):
        trial.run()
    assert not (fixture/"one-shot/session-claim.json").exists() and not offline_bench.attempts
