# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim-free tests for the object-in-focus bookkeeping of the instance-randomized cube-stack task."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from isaaclab.managers import EventTermCfg, SceneEntityCfg

from isaaclab_tasks.contrib.stack import mdp
from isaaclab_tasks.contrib.stack.mdp.stack_events import randomize_rigid_objects_in_focus

_NUM_ENVS = 4
_NUM_BODIES = 3
_CUBES = ("cube_1", "cube_2", "cube_3")
_ASSET_CFGS = [SceneEntityCfg(name) for name in _CUBES]
_OBSERVATIONS = (
    mdp.instance_randomize_object_obs,
    mdp.instance_randomize_cube_positions_in_world_frame,
    mdp.instance_randomize_cube_orientations_in_world_frame,
)


@pytest.fixture
def env() -> SimpleNamespace:
    scene = Scene({name: CubeCollection() for name in _CUBES})
    scene["ee_frame"] = SimpleNamespace(
        data=SimpleNamespace(target_pos_w=SimpleNamespace(torch=torch.zeros(_NUM_ENVS, 1, 3)))
    )
    env = SimpleNamespace(num_envs=_NUM_ENVS, device="cpu", scene=scene)
    # The event manager constructs the term before the observation manager sizes the observations.
    cfg = EventTermCfg(func=randomize_rigid_objects_in_focus, mode="reset", params={"asset_cfgs": _ASSET_CFGS})
    env.randomize_focus = randomize_rigid_objects_in_focus(cfg, env)
    return env


@pytest.mark.parametrize("observation", _OBSERVATIONS, ids=lambda fn: fn.__name__)
def test_observation_before_first_reset_matches_shape_after_reset(
    env: SimpleNamespace, observation: Callable[[SimpleNamespace], torch.Tensor]
) -> None:
    """The observation manager sizes the terms by calling them before the first reset."""
    before = observation(env)
    _randomize_focus(env, torch.arange(_NUM_ENVS))
    observed = observation(env)
    assert before.shape == observed.shape
    assert before.dtype == observed.dtype


def test_partial_reset_keeps_the_focus_of_the_other_envs(env: SimpleNamespace) -> None:
    _randomize_focus(env, torch.arange(_NUM_ENVS))
    focus_before = env.rigid_objects_in_focus.clone()
    positions_before = mdp.instance_randomize_cube_positions_in_world_frame(env)

    _randomize_focus(env, torch.tensor([2]), x_range=(0.7, 0.9))

    kept = [0, 1, 3]
    torch.testing.assert_close(env.rigid_objects_in_focus[kept], focus_before[kept])
    positions_after = mdp.instance_randomize_cube_positions_in_world_frame(env)
    torch.testing.assert_close(positions_after[kept], positions_before[kept])
    # the reset env reports the cubes sampled by the partial reset, whose x range is disjoint from the first one
    assert ((positions_after[2].view(3, 3)[:, 0] >= 0.7) & (positions_after[2].view(3, 3)[:, 0] <= 0.9)).all()


def _randomize_focus(env: SimpleNamespace, env_ids: torch.Tensor, x_range: tuple[float, float] = (0.4, 0.6)) -> None:
    env.randomize_focus(
        env,
        env_ids,
        asset_cfgs=_ASSET_CFGS,
        out_focus_state=torch.tensor([10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * 6),
        pose_range={"x": x_range, "y": (-0.1, 0.1)},
    )


class Scene(dict):
    """Scene stand-in: entity lookup by name plus the environment origins."""

    env_origins: ClassVar[torch.Tensor] = torch.zeros(_NUM_ENVS, 3)


class CubeCollection:
    """Rigid object collection stand-in that stores the body poses written to it."""

    num_bodies: ClassVar[int] = _NUM_BODIES

    def __init__(self) -> None:
        self.data = SimpleNamespace(
            body_link_pos_w=SimpleNamespace(torch=torch.zeros(_NUM_ENVS, _NUM_BODIES, 3)),
            body_link_quat_w=SimpleNamespace(torch=torch.zeros(_NUM_ENVS, _NUM_BODIES, 4)),
        )

    def write_body_pose_to_sim_index(self, body_poses: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.data.body_link_pos_w.torch[env_ids] = body_poses[..., :3]
        self.data.body_link_quat_w.torch[env_ids] = body_poses[..., 3:7]

    def write_body_link_velocity_to_sim_index(self, body_velocities: torch.Tensor, env_ids: torch.Tensor) -> None:
        pass
