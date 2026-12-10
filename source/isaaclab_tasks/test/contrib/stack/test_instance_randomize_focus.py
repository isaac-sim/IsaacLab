# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim-free tests for the object-in-focus bookkeeping of the instance-randomized cube-stack task."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.managers import SceneEntityCfg

from isaaclab_tasks.contrib.stack import mdp
from isaaclab_tasks.contrib.stack.mdp.stack_events import randomize_rigid_objects_in_focus

_NUM_ENVS = 4
_NUM_BODIES = 3
_CUBES = ("cube_1", "cube_2", "cube_3")


class _Scene(dict):
    """Scene stand-in: entity lookup by name plus the environment origins."""

    env_origins = torch.zeros(_NUM_ENVS, 3)


class _CubeCollection:
    """Rigid object collection stand-in that stores the body poses written to it."""

    num_bodies = _NUM_BODIES

    def __init__(self):
        self.data = SimpleNamespace(
            body_link_pos_w=SimpleNamespace(torch=torch.zeros(_NUM_ENVS, _NUM_BODIES, 3)),
            body_link_quat_w=SimpleNamespace(torch=torch.zeros(_NUM_ENVS, _NUM_BODIES, 4)),
        )

    def write_body_pose_to_sim_index(self, body_poses, env_ids):
        self.data.body_link_pos_w.torch[env_ids] = body_poses[..., :3]
        self.data.body_link_quat_w.torch[env_ids] = body_poses[..., 3:7]

    def write_body_link_velocity_to_sim_index(self, body_velocities, env_ids):
        pass


@pytest.fixture
def env():
    scene = _Scene({name: _CubeCollection() for name in _CUBES})
    scene["ee_frame"] = SimpleNamespace(
        data=SimpleNamespace(target_pos_w=SimpleNamespace(torch=torch.zeros(_NUM_ENVS, 1, 3)))
    )
    return SimpleNamespace(num_envs=_NUM_ENVS, device="cpu", scene=scene)


def _randomize_focus(env, env_ids):
    randomize_rigid_objects_in_focus(
        env,
        env_ids,
        asset_cfgs=[SceneEntityCfg(name) for name in _CUBES],
        out_focus_state=torch.tensor([10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * 6),
        pose_range={"x": (0.4, 0.6), "y": (-0.1, 0.1)},
    )


_OBSERVATIONS = (
    mdp.instance_randomize_object_obs,
    mdp.instance_randomize_cube_positions_in_world_frame,
    mdp.instance_randomize_cube_orientations_in_world_frame,
)


@pytest.mark.parametrize("observation", _OBSERVATIONS, ids=lambda fn: fn.__name__)
def test_placeholder_before_first_reset_matches_observation_shape(env, observation):
    """The observation manager sizes the terms by calling them before the first reset."""
    placeholder = observation(env)
    _randomize_focus(env, torch.arange(_NUM_ENVS))
    observed = observation(env)
    assert placeholder.shape == observed.shape
    assert placeholder.dtype == observed.dtype


def test_partial_reset_keeps_the_focus_of_the_other_envs(env):
    _randomize_focus(env, torch.arange(_NUM_ENVS))
    focus_before = [list(ids) for ids in env.rigid_objects_in_focus]
    positions_before = mdp.instance_randomize_cube_positions_in_world_frame(env)

    _randomize_focus(env, torch.tensor([2]))

    assert len(env.rigid_objects_in_focus) == _NUM_ENVS
    kept = [0, 1, 3]
    assert [env.rigid_objects_in_focus[i] for i in kept] == [focus_before[i] for i in kept]
    positions_after = mdp.instance_randomize_cube_positions_in_world_frame(env)
    torch.testing.assert_close(positions_after[kept], positions_before[kept])
    # the reset env reports its newly sampled in-focus cubes, which lie in the sampling range
    assert ((positions_after[2].view(3, 3)[:, 0] >= 0.4) & (positions_after[2].view(3, 3)[:, 0] <= 0.6)).all()
