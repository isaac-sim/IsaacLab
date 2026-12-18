# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An MDP2 environment that a headset presents to the operator of its teleop action."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from isaaclab_experimental.envs import MDP2RLEnv

from .headset import Headset, headset_of

if TYPE_CHECKING:
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab.sim import SimulationContext


class MDP2XrEnv(MDP2RLEnv):
    """An :class:`~isaaclab_experimental.envs.MDP2RLEnv` that a headset presents to the operator of its teleop
    action, the one that :func:`~isaaclab_teleop.teleop_action` returned with ``xr``.

    The headset session renders the scene itself and has to exist before the scene does, so the environment
    prepares it where it would create its simulation, and uses the simulation that the session creates. Register a
    task with this class as its entry point, and any program that steps the task runs the headset session:

    .. code-block:: python

        gym.register(id=..., entry_point="isaaclab_teleop:MDP2XrEnv", kwargs={"env_cfg_entry_point": ...})

    The session presents one world, which it is shown after every step, and takes the place of the visualizers.
    """

    def __init__(self, cfg: MDP2RLEnvCfg, render_mode: str | None = None, **kwargs: Any) -> None:
        self._headset: Headset | None = None  # Set where the simulation is created
        super().__init__(cfg, render_mode, **kwargs)
        self._headset.attach(self)

    def _create_sim(self) -> SimulationContext:
        """Prepare the headset session of the task's teleop action, and return the simulation that it created."""
        cfg = self.cfg
        headsets = _headsets(cfg.task.to_task_cfg())  # With every role and subtask as a dictionary of its uses
        if len(headsets) != 1:
            raise ValueError(f"An MDP2XrEnv needs one teleop action with 'xr' in its task; found {len(headsets)}.")
        if cfg.scene.num_envs != 1:
            raise ValueError(f"A headset presents one world; the scene has {cfg.scene.num_envs}.")
        viewers = cfg.sim.visualizer_cfgs if isinstance(cfg.sim.visualizer_cfgs, list) else [cfg.sim.visualizer_cfgs]
        if any(viewer is not None and viewer.backend for viewer in viewers):
            raise ValueError("A headset renders the task itself: remove the visualizers, such as '--viz'.")
        self._headset = headsets[0]
        return self._headset.prepare(cfg.sim)

    def _end_step(self) -> None:
        """Count a control step, and show it in the headset."""
        super()._end_step()
        self._headset.show()


def _headsets(task: mdp2.TaskCfg) -> list[Headset]:
    """Return the headset sessions of the teleop actions of a task and of its subtasks."""
    headsets = [headset for action in task.actions.values() if (headset := headset_of(action)) is not None]
    return headsets + [headset for subtask in task.subtasks.values() for headset in _headsets(subtask)]
