import pytest

from tools.audit_so101_startup_trace import audit


def frame(servo_id, instruction, *data):
    body = [servo_id, len(data) + 2, instruction, *data]
    return [255, 255, *body, 255 - (sum(body) & 255)]


def encoded_word(value, sign=15):
    encoded = abs(value) | ((1 << sign) if value < 0 else 0)
    return [encoded & 255, encoded >> 8]


def feedback(position, duty, goal):
    return [
        *encoded_word(position), 0, 0, *encoded_word(duty, 10),
        122, 29, 0, 0, 0, *encoded_word(goal), 0, 0,
    ]


def make_receipt(*positions_and_duties, retained=995, acknowledge=True):
    events = []

    def transaction(stage, instruction, args, data):
        now = len(events) * 0.001
        events.append({"t": now, "stage": stage, "tx": frame(3, instruction, *args)})
        if data is None:
            return
        response = frame(3, 0, *data)
        events.append({"t": now + 0.0004, "stage": stage, "rx": response[:6]})
        if response[6:]:
            events.append({"t": now + 0.0006, "stage": stage, "rx": response[6:]})

    persistent = [3, 9, 0, 9, 3, 3] + [0] * 34
    persistent[18] = 12
    transaction("baseline", 2, [0, 40], persistent)
    transaction("baseline", 2, [40, 10], [0, 0, *encoded_word(retained), 0, 0, 0, 0, 50, 0])
    transaction("baseline", 2, [56, 15], feedback(1000, 0, 1000))
    transaction("goal", 3, [42, *encoded_word(1057)], [] if acknowledge else None)
    for position, duty, goal in positions_and_duties:
        transaction("hold", 2, [56, 15], feedback(position, duty, goal))
    return {
        "anchor_raw": 1000,
        "target_raw": 1057,
        "servo_id": 3,
        "output_limit_requested": 50,
        "persistent_before": persistent,
        "status": "completed" if acknowledge else "aborted",
        "serial_trace": events,
    }


def test_fresh_direction_distinguishes_trace_from_opposed_retained_target():
    result = audit(make_receipt((1000, 0, 1000), (1000, -20, 1002), (1001, -50, 1006)))
    assert result["finding"] == "first_sampled_drive_and_motion_followed_fresh_goal"
    assert result["retained_goal_42_raw"] == 995
    assert result["baseline_feedback_goal_67_raw"] == 1000
    assert result["last_zero_duty_before_first_nonzero"]["drive_duty"] == 0
    assert result["first_nonzero_duty"]["drive_duty"] == -20
    assert result["first_changed_position"]["position_raw"] == 1001
    assert result["first_feedback_goal_equals_fresh_target"] is None


def test_first_stale_direction_drive_is_visible_before_changed_position():
    result = audit(make_receipt((1000, 20, 998), (1001, -50, 1006)))
    assert result["finding"] == "opposite_response_observed"
    assert result["last_zero_duty_before_first_nonzero"] is None
    assert result["first_opposite_position"] is None


def test_stale_direction_position_is_visible_even_after_fresh_direction_drive():
    result = audit(make_receipt((1000, -20, 1002), (999, -50, 1006)))
    assert result["finding"] == "opposite_response_observed"
    assert result["first_opposite_position"]["position_raw"] == 999


def test_matching_direction_does_not_discriminate_and_silent_write_does_not_pass():
    same_direction = audit(make_receipt((1001, -50, 1006), retained=1010))
    assert same_direction["finding"] == "retained_and_fresh_directions_not_distinguishable"
    silent = audit(make_receipt(acknowledge=False))
    assert silent["finding"] == "no_valid_post_dispatch_feedback"
    assert silent["write_ack_ms"] is None


def test_bad_checksum_cannot_contribute_position_or_duty():
    receipt = make_receipt((1001, -50, 1006))
    receipt["serial_trace"][-1]["rx"][-1] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        audit(receipt)


def test_deferred_transport_and_inconsistent_identity_are_outside_trace_claim():
    receipt = make_receipt((1001, -50, 1006))
    receipt["persistent_before"][31] = 1
    with pytest.raises(ValueError, match="persistent bytes"):
        audit(receipt)
    receipt["serial_trace"].insert(0, {"t": 0, "stage": "baseline", "tx": frame(254, 5)})
    with pytest.raises(ValueError, match="Broadcast and deferred"):
        audit(receipt)
