# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression tests for replay loop termination and state validation.

``replay_episodes_loop`` used to call ``env.step`` once more after every environment had exhausted
its episodes, applying the untouched idle action. For a task-space (IK) task that idle action is
all zeros, i.e. a zero-norm quaternion, which crashed the run after a successful replay.

The loop runs against stub objects instead of a simulator.
"""

from types import ModuleType

import numpy as np
import pytest
import torch
from isaaclab_teleop.entrypoints.replay_demos import compare_states, replay_episodes_loop

from isaaclab.utils.datasets import EpisodeData

pytestmark = pytest.mark.integration


class _SimStub:
    def is_running(self):
        return True

    def reset(self):
        pass

    def step_visualization(self):
        pass


class _EnvStub:
    """Records the actions passed to :meth:`step`."""

    device = "cpu"

    def __init__(self):
        self.sim = _SimStub()
        self.stepped_actions: list[torch.Tensor] = []

    def reset_to(self, state, env_ids, is_relative=True):
        pass

    def step(self, actions):
        self.stepped_actions.append(actions.clone())


class _DatasetFileHandlerStub:
    def __init__(self, actions: torch.Tensor):
        self._actions = actions

    def load_episode(self, episode_name, device):
        episode = EpisodeData()
        episode.data = {"initial_state": {}, "actions": self._actions}
        return episode


def test_replay_loop_does_not_step_after_the_recorded_actions():
    """The loop steps exactly once per recorded action and never applies the idle action."""
    # absolute task-space actions: [pos_xyz, quat_xyzw, gripper]
    recorded_actions = torch.tensor(
        [
            [0.30, -0.10, 0.20, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.31, -0.10, 0.20, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.32, -0.10, 0.20, 0.0, 0.0, 0.0, 1.0, 0.0],
        ]
    )
    idle_action = torch.zeros(1, recorded_actions.shape[-1])
    env = _EnvStub()

    replayed_episode_count, _, _ = replay_episodes_loop(
        env,
        _DatasetFileHandlerStub(recorded_actions),
        episode_names=["demo_0"],
        episode_count=1,
        episode_indices_to_replay=[0],
        num_envs=1,
        success_term=None,
        state_validation_enabled=False,
        idle_action=idle_action,
        reset_sim_buffer_each_episode=False,
    )

    assert replayed_episode_count == 1
    assert len(env.stepped_actions) == len(recorded_actions)
    for stepped, recorded in zip(env.stepped_actions, recorded_actions):
        torch.testing.assert_close(stepped, recorded.unsqueeze(0), atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("array_module", [torch, np])
def test_compare_states_accepts_batched_dataset_states(array_module: ModuleType) -> None:
    """The recording has one step even when the live scene has multiple environments."""
    runtime = {"articulation": {"robot": {"root_pose": array_module.zeros((2, 7))}}, "rigid_object": {}}
    recorded = {"articulation": {"robot": {"root_pose": array_module.zeros((1, 7))}}, "rigid_object": {}}
    assert compare_states(recorded, runtime, 1) == (True, "")
    recorded["articulation"]["robot"]["root_pose"][0, 2] = 1.0
    matched, log = compare_states(recorded, runtime, 1)
    assert not matched and '["root_pose"][2]' in log


@pytest.mark.parametrize(
    ("asset_type", "field", "width"),
    [
        ("cable_object", "segment_pose", 7),
        ("deformable_object", "nodal_position", 3),
        ("rigid_object_collection", "body_velocity", 6),
    ],
)
def test_compare_states_detects_mismatch_in_second_row(asset_type: str, field: str, width: int) -> None:
    episode = EpisodeData()
    episode.data = {"states": {asset_type: {"object": {field: torch.zeros(1, 2, width)}}}}
    recorded = episode.get_next_state()
    values = torch.zeros(2, 2, width)
    values[0] = 1.0
    runtime = {"articulation": {}, "rigid_object": {}, asset_type: {"object": {field: values}}}

    assert compare_states(recorded, runtime, 1) == (True, "")
    values[1, 1, 2] = 0.1
    matched, log = compare_states(recorded, runtime, 1)
    assert not matched
    assert f'["{asset_type}"]["object"]["{field}"][1][2]' in log


@pytest.mark.parametrize("shape", [(1, 2, 1), (2, 2, 7)])
def test_compare_states_rejects_incompatible_shapes(shape: tuple[int, ...]) -> None:
    """Neither a broadcastable component nor an extra recorded sample is a valid match."""
    runtime = {"articulation": {}, "rigid_object": {}, "cable_object": {"rope": {"segment_pose": torch.zeros(1, 2, 7)}}}
    recorded = {"cable_object": {"rope": {"segment_pose": torch.zeros(shape)}}}
    with pytest.raises(ValueError, match="segment_pose"):
        compare_states(recorded, runtime, 0)


def test_compare_states_checks_unbatched_values() -> None:
    """A value at the tolerance is valid, but a non-finite value is not."""
    runtime = {"articulation": {}, "rigid_object": {"block": {"root_velocity": torch.zeros(1, 6)}}}
    velocity = torch.full((6,), 0.01)
    recorded = {"rigid_object": {"block": {"root_velocity": velocity}}}
    assert compare_states(recorded, runtime, 0) == (True, "")
    velocity[3:] = torch.nan
    matched, log = compare_states(recorded, runtime, 0)
    assert not matched and '["root_velocity"][3]' in log
    assert log.count('["root_velocity"]') == 1


def test_compare_states_reports_missing_category_and_checks_remaining_assets() -> None:
    runtime = {
        "cable_object": {"rope": {"segment_pose": torch.zeros(1, 2, 7)}},
        "rigid_object": {"block": {"root_pose": torch.zeros(1, 7)}},
    }
    pose = torch.zeros(1, 7)
    recorded = {"rigid_object": {"block": {"root_pose": pose}}}

    matched, log = compare_states(recorded, runtime, 0)
    assert not matched and "cable_object" in log

    pose[0, 2] = 0.1
    matched, log = compare_states(recorded, runtime, 0)
    assert not matched and '["block"]["root_pose"][2]' in log


def test_compare_states_requires_recorded_fields() -> None:
    """A missing velocity must not silently pass validation when the pose matches."""
    pose = torch.zeros(1, 2, 7)
    runtime = {
        "articulation": {},
        "rigid_object": {},
        "cable_object": {"rope": {"segment_pose": pose, "segment_velocity": torch.zeros(1, 2, 6)}},
    }
    recorded = {"cable_object": {"rope": {"segment_pose": pose}}}
    with pytest.raises(KeyError, match="segment_velocity"):
        compare_states(recorded, runtime, 0)
