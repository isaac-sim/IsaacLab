# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the velocity-tracking terrain curriculum that compares covered and commanded distances."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab_tasks.core.velocity.mdp import terrain_levels_commanded_distance

pytestmark = pytest.mark.unit

TILE_SIZE = 8.0


class _Terrain:
    """Stand-in terrain importer that applies the requested level changes."""

    def __init__(self, num_envs: int):
        self.cfg = SimpleNamespace(terrain_generator=SimpleNamespace(size=(TILE_SIZE, TILE_SIZE)))
        self.terrain_levels = torch.full((num_envs,), 2)

    def update_env_origins(self, env_ids, move_up, move_down):
        self.terrain_levels[env_ids] += move_up.long() - move_down.long()


class _Scene(dict):
    """Stand-in scene: the robot by name, plus the terrain and the environment origins."""

    def __init__(self, robot, terrain, env_origins):
        super().__init__(robot=robot)
        self.terrain = terrain
        self.env_origins = env_origins


def _make_env(root_pos_xy: list[list[float]], command_term) -> tuple[SimpleNamespace, _Terrain]:
    num_envs = len(root_pos_xy)
    root_pos_w = torch.nn.functional.pad(torch.tensor(root_pos_xy), (0, 1))
    robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=root_pos_w)))
    terrain = _Terrain(num_envs)
    terms = {"base_velocity": command_term}
    env = SimpleNamespace(
        scene=_Scene(robot, terrain, torch.zeros(num_envs, 3)),
        command_manager=SimpleNamespace(get_term=lambda name: terms[name]),
    )
    return env, terrain


def test_levels_follow_displacement_and_covered_fraction_of_commanded_distance() -> None:
    """Promote robots that left their tile; demote those that covered less than half of their commanded distance."""
    command_term = SimpleNamespace(
        # env 0 left its tile while covering little of a long command; env 1 covered 3 of 10 m; env 2 covered 6 of
        # 10 m along a curve that ended near its origin; env 3 was commanded to stand; env 4 is not being reset.
        commanded_distance=torch.tensor([20.0, 10.0, 10.0, 0.0, 10.0]),
        traveled_distance=torch.tensor([5.0, 3.0, 6.0, 0.0, 0.0]),
    )
    env, terrain = _make_env([[4.5, 0.0], [0.0, 3.0], [0.5, 0.5], [0.0, 0.0], [0.0, 0.0]], command_term)

    mean_level = terrain_levels_commanded_distance(env, torch.tensor([0, 1, 2, 3]))

    torch.testing.assert_close(terrain.terrain_levels, torch.tensor([3, 1, 2, 2, 2]))
    assert mean_level.item() == pytest.approx(2.0)


def test_demotion_ratio_sets_the_required_fraction() -> None:
    """A robot that covered 6 of 10 commanded meters stays at 0.5 and is demoted at 0.75."""
    command_term = SimpleNamespace(commanded_distance=torch.tensor([10.0]), traveled_distance=torch.tensor([6.0]))
    env, terrain = _make_env([[0.0, 0.0]], command_term)

    terrain_levels_commanded_distance(env, torch.tensor([0]), demotion_ratio=0.5)
    assert terrain.terrain_levels.tolist() == [2]
    terrain_levels_commanded_distance(env, torch.tensor([0]), demotion_ratio=0.75)
    assert terrain.terrain_levels.tolist() == [1]


def test_command_term_without_distances_is_rejected() -> None:
    """Name the command term and its type when it does not track the episode distances."""
    env, _ = _make_env([[0.0, 0.0]], SimpleNamespace(command=torch.zeros(1, 3)))

    with pytest.raises(TypeError, match="'base_velocity' of type 'SimpleNamespace'"):
        terrain_levels_commanded_distance(env, torch.tensor([0]))
