# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms for the velocity-tracking locomotion environments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.envs.mdp.commands import UniformVelocityCommand
    from isaaclab.terrains import TerrainImporter


def terrain_levels_vel(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Curriculum based on the distance the robot walked when commanded to move at a desired velocity.

    This term is used to increase the difficulty of the terrain when the robot walks far enough and decrease the
    difficulty when the robot walks less than half of the distance required by the commanded velocity.

    .. note::
        It is only possible to use this term with the terrain type ``generator``. For further information
        on different terrain types, check the :class:`isaaclab.terrains.TerrainImporter` class.

    Returns:
        The mean terrain level for the given environment ids.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    # compute the distance the robot walked
    distance = torch.linalg.norm(asset.data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    # robots that walked far enough progress to harder terrains
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    # robots that walked less than half of their required distance go to simpler terrains
    move_down = distance < torch.linalg.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down *= ~move_up
    # update terrain levels
    terrain.update_env_origins(env_ids, move_up, move_down)
    # return the mean terrain level
    return torch.mean(terrain.terrain_levels.float())


def terrain_levels_commanded_distance(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str = "base_velocity",
    demotion_ratio: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Curriculum based on the distance the robot covered compared to the distance its commands asked for.

    Like :func:`terrain_levels_vel`, this term moves a robot to harder terrains when it walked far enough from its
    terrain origin to leave the sub-terrain. It demotes a robot to simpler terrains when the path it covered during
    the episode is shorter than ``demotion_ratio`` times the distance its commands asked for.

    Unlike :func:`terrain_levels_vel`, which multiplies the last command by the maximum episode length, the commanded
    distance follows every command resampled during the episode and stops when the episode ends early. Both
    distances are path lengths, so a robot that tracks a command with a yaw rate is not demoted for walking along
    a curve. The distances are integrated by the velocity command term, see
    :attr:`~isaaclab.envs.mdp.commands.UniformVelocityCommand.commanded_distance` and
    :attr:`~isaaclab.envs.mdp.commands.UniformVelocityCommand.traveled_distance`.

    .. note::
        It is only possible to use this term with the terrain type ``generator``. For further information
        on different terrain types, check the :class:`isaaclab.terrains.TerrainImporter` class.

    Args:
        env: The environment.
        env_ids: The environment ids whose episodes ended.
        command_name: The name of the velocity command term. It must be a
            :class:`~isaaclab.envs.mdp.commands.UniformVelocityCommand` or a subclass of it.
            Defaults to ``"base_velocity"``.
        demotion_ratio: The fraction of the commanded distance below which a robot is demoted. Defaults to 0.5.
        asset_cfg: The robot whose displacement promotes it. Defaults to ``SceneEntityCfg("robot")``.

    Returns:
        The mean terrain level over all environments.

    Raises:
        TypeError: If the command term has no ``commanded_distance`` and ``traveled_distance`` properties.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command_term: UniformVelocityCommand = env.command_manager.get_term(command_name)
    if not hasattr(command_term, "commanded_distance") or not hasattr(command_term, "traveled_distance"):
        raise TypeError(
            f"The command term '{command_name}' of type '{type(command_term).__name__}' has no 'commanded_distance'"
            " and 'traveled_distance' properties. Use a 'UniformVelocityCommand' or a subclass of it."
        )
    # robots that walked far enough progress to harder terrains
    displacement = torch.linalg.norm(
        asset.data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
    )
    move_up = displacement > terrain.cfg.terrain_generator.size[0] / 2
    # robots that covered less than the required fraction of their commanded distance go to simpler terrains
    traveled = command_term.traveled_distance[env_ids]
    move_down = traveled < command_term.commanded_distance[env_ids] * demotion_ratio
    move_down &= ~move_up
    # update terrain levels
    terrain.update_env_origins(env_ids, move_up, move_down)
    # return the mean terrain level
    return torch.mean(terrain.terrain_levels.float())
