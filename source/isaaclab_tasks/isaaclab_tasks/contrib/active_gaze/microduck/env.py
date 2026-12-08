# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment of the MicroDuck active-vision tasks: a slow task policy over a fast walking policy."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn

from . import mdp


class MicroDuckActiveVisionEnv(ManagerBasedRLEnv):
    """An environment whose step is ``cfg.action_repeat`` steps of its action terms and physics.

    The walking policy runs every ``cfg.decimation`` physics steps, 20 ms. A task policy that looks and steers
    decides more slowly. One :meth:`step` hands the action to the action terms ``cfg.action_repeat`` times, each
    followed by ``cfg.decimation`` physics steps, and only then computes terminations, rewards, resets and
    observations, as the parent does once per step. Before each repeat the episode's objects move
    (:meth:`~isaaclab_tasks.contrib.active_gaze.microduck.mdp.ObjectResets.advance`).

    A larger ``cfg.decimation`` cannot stand in for the repeats: with Newton actuators the physics backend runs the
    whole decimation loop in one call, so an action term is applied once per ``cfg.decimation`` physics steps and the
    walking policy would get no turn in between.

    :attr:`step_dt` is the time of the whole step, so rewards, the episode's length and the gaze's velocity are
    measured per decision of the task policy.
    """

    @property
    def step_dt(self) -> float:
        return self.repeat_dt * self.cfg.action_repeat

    @property
    def repeat_dt(self) -> float:
        """Time of one repeat of a step: one step of the walking policy [s]."""
        return self.cfg.sim.dt * self.cfg.decimation

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        action = action.to(self.device)
        objects = mdp.scene_objects(self)
        for _ in range(self.cfg.action_repeat - 1):
            objects.advance(self, self.repeat_dt)
            self._advance(action)
        # The last repeat is the parent's own step, with everything it does after the physics.
        objects.advance(self, self.repeat_dt)
        return super().step(action)

    def _advance(self, action: torch.Tensor) -> None:
        """Hand the action to the action terms and step the physics, as the first half of the parent's step."""
        # The terms are called directly: the manager would take a repeat for a new action, and record the action as
        # its own predecessor.
        index = 0
        for name in self.action_manager.active_terms:
            term = self.action_manager.get_term(name)
            term.process_actions(action[:, index : index + term.action_dim])
            index += term.action_dim
        if self._physics_handles_actions is None:
            self._handle_physics_actions()
        is_rendering = self.sim.is_rendering
        steps_per_call = self.cfg.decimation if self._physics_handles_decimation else 1
        for _ in range(self.cfg.decimation // steps_per_call):
            self._sim_step_counter += steps_per_call
            if not self._physics_handles_actions:
                self.action_manager.apply_action()
                self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.recorder_manager.record_post_physics_decimation_step()
            # As in the parent's step: a viewer shows every repeat, not only the last.
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render(skip_app_pumping=not self.render_enabled)
            self.scene.update(dt=self.physics_dt * steps_per_call)
        # Terms that read a sensor once per step, such as the walker's IMU, tell steps apart by this counter.
        self.common_step_counter += 1
