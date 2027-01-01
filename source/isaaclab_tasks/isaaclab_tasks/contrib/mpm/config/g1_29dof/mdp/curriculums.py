# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms of the G1 environments on MPM sand. All steps are environment steps, not PPO iterations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def commands_vel(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], command_name: str, velocity_stages: list[dict]
) -> dict[str, torch.Tensor]:
    """Widen the ranges of a velocity command in stages.

    Args:
        env: The environment.
        env_ids: Not used: the ranges are shared by all environments.
        command_name: Name of the velocity command term.
        velocity_stages: The stages in rising order of their ``"step"``. A stage sets the ranges it names among
            ``"lin_vel_x"``, ``"lin_vel_y"`` and ``"ang_vel_z"`` once the environment has passed its step.

    Returns:
        The lower and upper limits of the three ranges.
    """
    ranges = env.command_manager.get_term(command_name).cfg.ranges
    names = ("lin_vel_x", "lin_vel_y", "ang_vel_z")
    for stage in velocity_stages:
        if env.common_step_counter > stage["step"]:
            for name in names:
                if name in stage:
                    setattr(ranges, name, stage[name])
    return {
        f"{name}_{side}": torch.tensor(getattr(ranges, name)[index])
        for name in names
        for index, side in enumerate(("min", "max"))
    }


def linear_ramp(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    data: float,
    initial_value: float,
    final_value: float,
    start_step: int,
    end_step: int,
) -> float:
    """Move a setting linearly from ``initial_value`` to ``final_value`` between two environment steps.

    This is a ``modify_fn`` of :class:`~isaaclab.envs.mdp.modify_term_cfg`, which passes the current setting as
    ``data``. The setting is a number, such as a reward weight.

    Args:
        env: The environment.
        env_ids: Not used: the setting is shared by all environments.
        data: The current setting.
        initial_value: The setting up to ``start_step``.
        final_value: The setting from ``end_step`` on.
        start_step: Environment step at which the ramp starts.
        end_step: Environment step at which the ramp ends.

    Returns:
        The new setting.
    """
    fraction = min(1.0, max(0.0, (env.common_step_counter - start_step) / (end_step - start_step)))
    return initial_value + fraction * (final_value - initial_value)
