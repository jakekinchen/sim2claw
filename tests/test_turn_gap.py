"""Whole-session split and abstention checks on synthetic observations."""

from tools.audit_turn_gap import classify, folds


def row(session, gap, event):
    return dict(session=session, measured_gap=gap, request=gap, signed_counts=gap,
                sim_gap=gap, plant_event=False, returned=event)


def test_unseen_boundary_and_conflict_abstain():
    rows = [row("one", 6, False), row("two", 8, True)]
    assert classify(rows, "measured_gap", 7) is None
    assert classify(rows, "measured_gap", 6) is False
    assert classify(rows, "measured_gap", 8) is True
    rows.append(row("three", 8, False))
    assert classify(rows, "measured_gap", 8) is None


def test_two_cycles_cannot_train_on_siblings():
    rows = [row("one", 6, False), row("two", 8, True), row("two", 8, True)]
    result = folds(rows)
    assert result["measured_gap"]["counts"]["abstain"] == 3
    assert result["plant_event"]["counts"]["miss"] == 2


def test_signed_lookup_abstains_on_disagreeing_neighbors():
    rows = [row("one", 10, False), row("two", 11, False), row("three", 12, True)]
    result = folds(rows)["signed_request_nearest"]["by_session"]
    assert result["two"] == ["abstain"]
    assert result["three"] == ["miss"]
