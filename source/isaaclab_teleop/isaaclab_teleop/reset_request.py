# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The reset that the operator or the agent of an MDP2 task's input action asks for."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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
    task sees them end and an episode budget records them. Without this termination in the task that runs, such a
    reset resets every world between two steps: no step reports it, and an episode budget starts over.
    """
    source = getattr(action.term.compute, "__self__", None)
    if not isinstance(getattr(source, "resets", None), ResetRequest):
        raise ValueError("'requested_reset' takes an action that 'teleop_action' or 'agent_action' returned.")
    return mdp2.Termination(mdp2.Term(torch=source.resets.take), time_out=True)


class ResetRequest:
    """The reset that the user of one input action asks for, and how the task takes it.

    A termination from :func:`requested_reset` that runs in the task takes the request in the step in which it is
    asked for, and ends the episodes. A request that none took is still there where the next step starts, and
    resets every world then. So one action serves a task that has the termination and one that does not.
    """

    def __init__(self) -> None:
        self._asked: torch.Tensor | None = None  # (num_worlds,) the worlds whose reset is asked for and not taken
        self._posted = False  # Whether the next step looks for a request that no termination took

    def bind(self, ctx: mdp2.TermContext) -> None:
        """Allocate the request of every world of the task, on the task's device."""
        self._asked = torch.zeros(ctx.num_worlds, dtype=torch.bool, device=ctx.scene_data.sim.device)
        self._posted = False

    def release(self) -> None:
        """Let go of the task's request, with the environment that it was for."""
        self._asked, self._posted = None, False

    def ask(self, post: Callable) -> None:
        """Ask for a reset of every world, while the step that takes it waits for its caller. Asking again before
        that step asks for the same reset."""
        self._asked.fill_(True)
        if not self._posted:
            self._posted = True
            post(self._reset_untaken)

    def take(self) -> torch.Tensor:
        """Return the worlds whose reset was asked for, and forget the request. The hook of the termination."""
        asked = self._asked.clone()
        self._asked.zero_()
        return asked

    def _reset_untaken(self, env: Any) -> None:
        """Reset every world where a step starts, if no termination took the request in the step before."""
        self._posted = False
        if self._asked is not None and bool(self._asked.any()):
            self._asked.zero_()
            env.reset()
