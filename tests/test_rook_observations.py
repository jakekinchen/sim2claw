import copy
import json

import numpy as np
import pytest

from sim2claw.groot_chess import collect_groot_expert_episode
from sim2claw.rook_observations import PROTOCOL, development_contract


def test_split_crosses_fresh_goals_and_offsets_and_rejects_leakage():
    protocol = json.loads(PROTOCOL.read_text())
    task, reserved = development_contract(protocol)
    dev = task["training_episodes"]
    assert (
        len({(r["target_square"], tuple(r["piece_planar_offset_m"])) for r in dev})
        == 20
    )
    assert len({r["seed"] for r in dev + reserved}) == 28
    for key, overlap in [
        ("first_seed", 31001),
        ("destinations", ["b6"]),
        ("offsets_world_xy_mm", [[0, 0.25]]),
        ("destinations", ["c6"]),
        ("first_seed", 9301),
    ]:
        changed = copy.deepcopy(protocol)
        changed["reserved"][key] = overlap
        with pytest.raises(ValueError, match="overlapping"):
            development_contract(changed)


def test_observer_matches_native_timed_actions_and_preserves_full_verdict():
    task, _ = development_contract(json.loads(PROTOCOL.read_text()))
    kwargs = {"split": "training", "episode_index": 3, "render_frames": False}
    reference = collect_groot_expert_episode(task, **kwargs)
    observed_commands, observed_states, steps = [], [], []

    def observe(env, phase, step, action):
        steps.append(step)
        if action is not None:
            observed_commands.append(action.copy())
            observed_states.append(env.data.qpos[env.qpos_addresses].copy())
        else:
            assert phase == "terminal"

    captured = collect_groot_expert_episode(task, **kwargs, observe_ramp_step=observe)
    assert steps == list(range(len(observed_commands) + 1))
    stride = task["episode"]["sample_every_physics_steps"]
    assert np.array_equal(np.float32(observed_commands[::stride]), reference.actions)
    assert np.array_equal(np.float32(observed_states[::stride]), reference.states)
    assert captured.verdict == reference.verdict
