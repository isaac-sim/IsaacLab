# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The reset that the operator or the agent of an MDP2 task's input action asks for."""

from __future__ import annotations

from collections.abc import Callable

import torch
from isaaclab_experimental import mdp2


def requested_reset(action: mdp2.Action) -> mdp2.Termination:
    """Return a termination of an MDP2 task that ends the episodes whose reset the operator or the agent of
    ``action`` asks for, where ``action`` comes from :func:`~isaaclab_teleop.teleop_action` or
    :func:`~isaaclab_teleop.agent_action`:

    .. code-block:: python

        teleop = teleop_action(se3_keyboard_teleop_cfg(), {"arm": mdp2.actions.arm})
        task = replace(
            task,
            actions={**task.actions, "teleop": teleop},
            terminations={**task.terminations, "operator_reset": requested_reset(teleop)},
        )

    The episodes then end in the step in which the reset is asked for, as a time-out, so the program that steps the
    task sees them end and an episode budget records them. Without this termination, such a reset resets every world
    between two steps: no step reports it, and an episode budget starts over.
    """
    source = getattr(action.term.compute, "__self__", None)
    if not isinstance(getattr(source, "resets", None), ResetRequest):
        raise ValueError("'requested_reset' takes an action that 'teleop_action' or 'agent_action' returned.")
    source.resets.ends_episodes = True
    return mdp2.Termination(mdp2.Term(torch=source.resets.take), time_out=True)


class ResetRequest:
    """The reset that the user of one input action asks for, and how the task takes it."""

    def __init__(self) -> None:
        self.ends_episodes = False  # Whether a termination of the task ends the episodes, see requested_reset
        self._asked: torch.Tensor | None = None  # (num_worlds,) the worlds whose episode the termination ends next

    def bind(self, ctx: mdp2.TermContext) -> None:
        """Allocate the request of every world of the task, on the task's device."""
        self._asked = torch.zeros(ctx.num_worlds, dtype=torch.bool, device=ctx.scene_data.sim.device)

    def ask(self, post: Callable, waited_for: bool = True) -> None:
        """Ask for a reset of every world. ``waited_for`` says that the step that takes it waits for its caller,
        which may then write the request itself; a caller that the steps do not wait for posts it."""
        if not self.ends_episodes:
            post(lambda env: env.reset())
        elif waited_for:
            self._asked.fill_(True)
        else:
            post(lambda env: self._asked.fill_(True))

    def take(self) -> torch.Tensor:
        """Return the worlds whose reset was asked for, and forget the request. The hook of the termination."""
        asked = self._asked.clone()
        self._asked.zero_()
        return asked
