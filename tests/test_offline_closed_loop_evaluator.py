import numpy as np
import pytest

from sim2claw.groot_chess import (
    evaluate_groot_sampled_policy,
    load_groot_task_contract,
    replay_groot_sampled_actions,
)


def test_sampled_policy_uses_live_joint_state_and_matches_sample_hold_replay():
    task = load_groot_task_contract()
    actions = np.zeros((363, 6), dtype=np.float32)
    actions[1:, 0] = 0.2
    observations = []

    def policy(state: np.ndarray, step: int) -> np.ndarray:
        assert step == len(observations)
        assert state.shape == (6,)
        assert state.dtype == np.float32
        observations.append(state)
        return actions[step]

    rollout = evaluate_groot_sampled_policy(
        task, split="held_out", episode_index=0, policy=policy
    )
    replay = replay_groot_sampled_actions(
        task, split="held_out", episode_index=0, actions=actions
    )

    assert len(observations) == 363
    assert all(state.flags.owndata for state in observations)
    assert not np.array_equal(observations[0], observations[-1])
    assert rollout == replay
    assert rollout["gates"]["model_owned_actions"]["measured"] == 3630


@pytest.mark.parametrize("action", [np.zeros((1, 6)), np.full(6, np.nan)])
def test_sampled_policy_rejects_invalid_actions(action):
    with pytest.raises(ValueError, match="policy action at step 0.*finite six-vector"):
        evaluate_groot_sampled_policy(
            load_groot_task_contract(),
            split="held_out",
            episode_index=0,
            policy=lambda state, step: action,
        )
