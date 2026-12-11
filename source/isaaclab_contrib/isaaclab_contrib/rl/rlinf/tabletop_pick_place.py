# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RLinf environment of the tabletop pick/place tasks, for a DROID joint-position policy such as pi0.5.

RLinf steps the Isaac Lab environment in a simulation process that only takes resets and steps, so
:class:`_SimulationEnv` runs there and does what needs the environment itself: it adds the sampled instructions to
the observations, converts the gripper command and rewards a success. The class of :func:`create_env_class` runs
in the RLinf environment worker and names the observations as the policy expects them.
"""

from __future__ import annotations

import collections.abc
import contextlib

import torch


class _SimulationEnv:
    """The Isaac Lab environment of the simulation process.

    Isaac Lab resets a world, to newly sampled objects and a new instruction, in the step in which its episode
    ends. RLinf learns of that end after the action chunk and then resets the world once more. Between the two
    resets the world steps an episode that does not count: an episode ends once, with a reward of one for a
    success, and the observations of its last step are returned with the step that ended it.
    """

    def __init__(self, env):
        self.env = env
        self.device = env.device
        # Worlds whose episode ended and that RLinf has not reset yet.
        self._ended = torch.zeros(env.num_envs, dtype=torch.bool, device=self.device)
        self._instructions = list(env.tabletop.instructions)

    def reset(self, seed: int | None = None, env_ids: torch.Tensor | None = None) -> tuple[dict, dict]:
        obs, _ = self.env.reset(slice(None) if env_ids is None else env_ids, seed=seed)
        self._ended[slice(None) if env_ids is None else env_ids] = False
        self._instructions = list(self.env.tabletop.instructions)
        return {**obs, "instructions": self._instructions}, {}

    def step(self, action: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        # The policy closes the gripper above 0.5, the environment below zero.
        action = torch.cat((action[:, :7], 0.5 - action[:, 7:]), dim=1)
        obs, _, terminated, truncated, extras = self.env.step(action)
        # Success is the only termination, and it ends an episode rather than a time-out in the same step.
        terminated = terminated & ~self._ended
        truncated = truncated & ~self._ended & ~terminated
        ended = terminated | truncated
        self._ended |= ended
        instructions = list(self.env.tabletop.instructions)
        obs = {**obs, "instructions": instructions}
        if ended.any():
            # The observations from before the reset belong to the instructions from before it.
            obs["final_obs"] = {**extras["final_obs"], "instructions": self._instructions}
            obs["ended"] = ended
        self._instructions = instructions
        return obs, terminated.float(), terminated, truncated, {}

    def close(self) -> None:
        self.env.close()


def create_env_class(task_id: str) -> type:
    """Create the RLinf environment class of the tabletop pick/place tasks.

    It extends the generic Isaac Lab environment of RLinf, which with ``hold_pose_on_midchunk_reset`` holds the
    start pose of a world that was reset inside an action chunk until the chunk ends.

    Args:
        task_id: The gymnasium task ID.

    Returns:
        A class that inherits from RLinf's ``IsaaclabBaseEnv``.
    """
    from .extension import _create_generic_env_wrapper

    class TabletopPickPlaceEnv(_create_generic_env_wrapper(task_id)):
        """RLinf environment whose worlds each follow the instruction sampled at their last reset.

        The policy gets the two camera images, the arm joint positions with the gripper opening, and the
        instruction of each world. Its actions are arm joint position targets and a gripper command.
        """

        # Observations of the last steps of the episodes that ended in the current action chunk, and their worlds.
        _final_obs: dict | None = None
        _final_rows: torch.Tensor | None = None

        def _make_env_function(self) -> collections.abc.Callable:
            task, num_envs, seed = self.isaaclab_env_id, self.cfg.init_params.num_envs, self.seed
            overrides = list(self.cfg.init_params.get("env_overrides", None) or ())

            def make_env() -> tuple[_SimulationEnv, contextlib.ExitStack]:
                # Isaac Lab is imported in the simulation process only.
                import gymnasium as gym

                from isaaclab.app import launch_simulation

                from isaaclab_tasks.utils import parse_env_cfg

                env_cfg = parse_env_cfg(task, num_envs=num_envs, overrides=overrides)
                env_cfg.seed = seed
                # RLinf takes the value of the last observation of an episode that ran out of time.
                env_cfg.compute_final_obs = True
                sim_app = contextlib.ExitStack()
                sim_app.enter_context(launch_simulation(env_cfg, {"enable_cameras": True, "multi_gpu": False}))
                return _SimulationEnv(gym.make(task, cfg=env_cfg).unwrapped), sim_app

            return make_env

        def chunk_step(self, chunk_actions: torch.Tensor) -> tuple:
            self._final_obs = None
            return super().chunk_step(chunk_actions)

        def _wrap_obs(self, obs: dict) -> dict:
            if "final_obs" in obs:
                final, ended = self._name(obs["final_obs"]), obs["ended"]
                if self._final_obs is None:
                    self._final_obs, self._final_rows = final, ended.clone()
                else:
                    self._final_rows |= ended
                    for key, value in final.items():
                        if isinstance(value, torch.Tensor):
                            self._final_obs[key][ended] = value[ended]
                        else:
                            for world in ended.nonzero().flatten().tolist():
                                self._final_obs[key][world] = value[world]
            return self._name(obs)

        def _handle_auto_reset(self, dones: torch.Tensor, _final_obs: dict, infos: dict) -> tuple[dict, dict]:
            """Reset the worlds as the base class, with the last observations of the episodes that ended."""
            if self._final_obs is not None:
                rows = self._final_rows & dones
                merged = {}
                for key, value in _final_obs.items():
                    if isinstance(value, torch.Tensor):
                        merged[key] = value.clone()
                        merged[key][rows] = self._final_obs[key][rows]
                    else:
                        merged[key] = [
                            self._final_obs[key][i] if row else value[i] for i, row in enumerate(rows.tolist())
                        ]
                _final_obs, self._final_obs = merged, None
            return super()._handle_auto_reset(dones, _final_obs, infos)

        @staticmethod
        def _name(obs: dict) -> dict:
            """Name the observations of the environment as RLinf's OpenPI policy expects them."""
            policy = obs["policy"]
            states = torch.cat((policy["arm_joint_pos"], policy["gripper_pos"]), dim=1)
            return {
                "main_images": policy["over_shoulder_left_camera"],
                "wrist_images": policy["wrist_cam"],
                # A world whose simulation diverged must not hand non-finite values to the policy.
                "states": torch.nan_to_num(states, nan=0.0, posinf=0.0, neginf=0.0),
                "task_descriptions": list(obs["instructions"]),
            }

    return TabletopPickPlaceEnv
