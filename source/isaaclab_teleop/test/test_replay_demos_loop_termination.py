# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression tests for replay loop termination and state validation."""

import contextlib
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from isaaclab_teleop.entrypoints.replay_demos import compare_states, replay_episodes_loop

from isaaclab.utils.datasets import EpisodeData

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("num_states", [None, 1, 3])
def test_replay_loop_steps_only_recorded_actions(num_states, capsys):
    """Validate each executed action when states are present. Never step with the trailing idle action."""
    actions = torch.tensor([[1.0], [2.0], [3.0]])
    episode = EpisodeData()
    episode.data = {"initial_state": {}, "actions": actions}
    if num_states is not None:
        episode.data["states"] = {"gripper": {"cup": actions[:num_states, 0]}}
    dataset = Mock()
    dataset.load_episode.return_value = episode
    env = Mock(device="cpu")
    env.sim.is_running.return_value = True
    env.scene.get_state.side_effect = ({"gripper": {"cup": action}} for action in actions)

    with pytest.raises(ValueError, match="action 1") if num_states == 1 else contextlib.nullcontext():
        stats = replay_episodes_loop(
            env,
            dataset,
            episode_names=["demo_0"],
            episode_count=1,
            episode_indices_to_replay=[0],
            num_envs=1,
            success_term=None,
            state_validation_enabled=True,
            idle_action=torch.zeros(1, 1),
            reset_sim_buffer_each_episode=False,
        )
        assert stats == (1, 0, [])

    stepped = torch.cat([call.args[0] for call in env.step.call_args_list])
    torch.testing.assert_close(stepped, actions[:2] if num_states == 1 else actions)
    assert capsys.readouterr().out.count("- matched.") == (num_states or 0)


def test_compare_states_uses_the_selected_environment():
    """One recorded step includes both per-segment tensors and scalar gripper state."""
    episode = EpisodeData()
    episode.data["states"] = {
        "cable_object": {"rope": {"segment_pose": torch.zeros(1, 2, 7)}},
        "gripper": {"cup": torch.ones(1)},
    }
    recorded = episode.get_state(0)
    poses = torch.zeros(2, 2, 7)
    runtime = {
        "cable_object": {"rope": {"segment_pose": poses}},
        "gripper": {"cup": torch.tensor([-1.0, 1.0])},
        "rigid_object": {},
    }
    assert compare_states(recorded, runtime, 1) == (True, "")

    poses[1, 1, 2:] = 0.1
    runtime["gripper"]["cup"][1] = -1
    matched, log = compare_states(recorded, runtime, 1)
    assert not matched
    assert '["rope"]["segment_pose"][1][2]' in log
    assert log.count("segment_pose") == 1
    assert '["gripper"]["cup"]' in log


def test_compare_states_accepts_unbatched_arrays():
    """The tolerance is inclusive. Non-finite values never match."""
    pose = np.full(7, 0.01)[::-1]
    recorded = {"articulation": {"robot": {"root_pose": pose}}}
    runtime = {"articulation": {"robot": {"root_pose": np.zeros((1, 7))}}}
    assert compare_states(recorded, runtime, 0) == (True, "")
    pose[2] = np.nan
    matched, log = compare_states(recorded, runtime, 0)
    assert not matched and '["root_pose"][2]' in log


@pytest.mark.parametrize("shape", [(1, 2, 1), (2, 2, 7)])
def test_compare_states_rejects_incompatible_shapes(shape):
    """Neither broadcasting nor discarding a second recorded step is valid."""
    runtime = {"cable_object": {"rope": {"segment_pose": torch.zeros(1, 2, 7)}}}
    recorded = {"cable_object": {"rope": {"segment_pose": torch.zeros(shape)}}}
    with pytest.raises(ValueError, match="segment_pose"):
        compare_states(recorded, runtime, 0)


def test_compare_states_reports_missing_groups_and_checks_remaining_fields():
    runtime = {
        "cable_object": {"rope": {"segment_pose": torch.zeros(1, 2, 7)}},
        "rigid_object": {"block": {"root_pose": torch.zeros(1, 7)}},
    }
    recorded = {"rigid_object": {"block": {"root_pose": torch.ones(1, 7)}}}
    matched, log = compare_states(recorded, runtime, 0)
    assert not matched and "cable_object" in log and '["block"]["root_pose"]' in log

    runtime["rigid_object"]["block"]["root_velocity"] = torch.zeros(1, 6)
    with pytest.raises(KeyError, match="root_velocity"):
        compare_states(recorded, runtime, 0)
