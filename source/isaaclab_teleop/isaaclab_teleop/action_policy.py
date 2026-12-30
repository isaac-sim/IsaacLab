# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Task-owned action validation shared by live teleoperation, recording and replay."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from isaaclab.managers import CommandTermCfg
from isaaclab.utils.configclass import config_items

if TYPE_CHECKING:
    from .isaac_teleop_device import IsaacTeleopDevice


def hold_teleop_commands(commands: object) -> None:
    """Keep the sampled goals until reset. Command timers require finite bounds."""
    for _, command in config_items(commands):
        if isinstance(command, CommandTermCfg):
            command.resampling_time_range = (1.0e9, 1.0e9)


def prepare_teleop_action(
    env: Any,
    action: Any,
    conditioner: Callable[[Any, Any, dict[str, Any]], Any] | None,
    validator: Callable[[Any], str | None] | None,
    state: dict[str, Any],
) -> tuple[Any, str | None]:
    """Validate and condition one task-owned action without stepping physics.

    The conditioner runs on a copy of ``state``, which is committed only when
    the conditioned action also passes validation.
    """
    issue = validator(action) if validator is not None else None
    if issue is None and conditioner is not None:
        candidate = copy.deepcopy(state)
        action = conditioner(env, action, candidate)
        issue = validator(action) if validator is not None else None
        if issue is None:
            state.clear()
            state.update(candidate)
    return action, issue


def initial_hand_tracking_issue(
    teleop_interface: IsaacTeleopDevice, initialized_sides: set[str], *, required: bool = True
) -> str | None:
    """Wait for initial hand presence without changing later tracking-loss behavior."""
    required_sides = {"left", "right"}
    if not required or required_sides.issubset(initialized_sides):
        return None
    presence = teleop_interface.hand_tracking_presence
    if presence is None:
        return "hand-tracking presence is unavailable"
    present_sides = {side for side, present in zip(("left", "right"), presence, strict=True) if present}
    if required_sides.issubset(present_sides):
        initialized_sides.update(required_sides)
    missing = sorted(required_sides - present_sides)
    return f"waiting for initial {'/'.join(missing)} hand tracking" if missing else None
