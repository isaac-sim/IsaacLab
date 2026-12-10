# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An environment whose groups of worlds step on their own, each in a simulation of its own."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import torch
import warp as wp
from isaaclab_newton.physics import NewtonCfg

import isaaclab.sim as sim_utils
from isaaclab.envs.common import VecEnvObs, VecEnvStepReturn
from isaaclab.utils.warp import ProxyArray

from isaaclab_experimental import mdp2

from .mdp2_env import MDP2RLEnv
from .mdp2_env_cfg import MDP2RLEnvCfg

NUM_STREAMS = 8
"""CUDA streams that the groups' graphs replay on, side by side: more did not step the groups faster."""

RETURNED = ("observations", "rewards", "terminated", "truncated")
"""The results of a group's steps that a step of the environment returns, as fields of its transition."""


class MDP2SplitEnv:
    """Groups of worlds that step on their own: the subtasks of an :func:`~isaaclab_experimental.mdp2.split`, each
    run by an :class:`MDP2RLEnv` with a simulation, a Newton model and CUDA graphs of its own.

    :meth:`step` steps the groups it is given, and the worlds of the others stay exactly as they are: their physics,
    episodes, timers and random streams do not advance. Which groups step may change with every call, such as the
    groups whose controller has an action ready, and a group that steps more often than another runs at a higher
    rate. A group steps as a whole: for worlds that step on their own, give each a group.

    The worlds are in the order of the subtasks, and observations, rewards and flags have a row per world, so the
    groups must agree in the shapes of their actions and observations; in what else their tasks hold, such as their
    rewards, they may differ. The graphs of a group write its rows, so a step copies no results: what it returns are
    views that the next step overwrites. ``groups`` holds the environment of each group by the name of its subtask,
    for what applies to one, such as :meth:`MDP2Env.tune`, :meth:`MDP2Env.update_task` or
    :meth:`MDP2RLEnv.episode_log`, and ``rows`` the worlds of each as a slice of the rows.

    Each group builds the config's scene with its share of the worlds, so the groups cost their simulations' build
    time and memory. Only Newton physics can run several simulations in a process, and only without a viewer. A step
    orders the groups' graphs after the actions and before the results on the CUDA stream that it is called on.
    """

    def __init__(self, cfg: MDP2RLEnvCfg, render_mode: str | None = None, **kwargs: Any) -> None:
        task, num_envs = cfg.task, cfg.scene.num_envs
        if task.mode is not mdp2.TaskMode.SPLIT:
            raise ValueError("MDP2SplitEnv runs a task that is an mdp2.split: its subtasks are the groups.")
        if not (cfg.sim.physics is None or isinstance(cfg.sim.physics, NewtonCfg)):
            raise ValueError("MDP2SplitEnv needs Newton physics: only it runs several simulations in a process.")
        names = list(task.subtasks)
        shares = task.worlds
        if shares is None:
            shares = {name: num_envs // len(names) + (k < num_envs % len(names)) for k, name in enumerate(names)}
        if set(shares) != set(names) or sum(shares.values()) != num_envs:
            raise ValueError(f"A split must give its subtasks {names} all of its {num_envs} worlds, got {shares}.")

        self.cfg, self.num_envs = cfg, num_envs
        self.groups: dict[str, MDP2RLEnv] = {}
        self.rows: dict[str, slice] = {}
        self._results: dict[str, Any] = {}  # What a step returns, a row per world, which the groups' graphs write
        start = 0
        try:
            for k, name in enumerate(names):
                group_cfg = copy.copy(cfg)
                group_cfg.scene = copy.copy(cfg.scene)
                group_cfg.scene.num_envs = shares[name]
                # The split with only this subtask, as a split runs in each share of the worlds of one simulation.
                group_cfg.task = dataclasses.replace(task, subtasks={name: task.subtasks[name]}, worlds=None)
                if cfg.seed is not None and cfg.seed >= 0:
                    group_cfg.seed = cfg.seed + k  # Equal groups draw different values
                self.rows[name] = slice(start, start + shares[name])
                # Each group's simulation is built with no other current, on a stage of its own, and binds its scene.
                with sim_utils.use_simulation(None):
                    sim_utils.create_new_stage()
                    self.groups[name] = _GroupEnv(self, name, group_cfg, render_mode, **kwargs)
                start += shares[name]
            first = self.groups[names[0]]
            for name, env in self.groups.items():
                if env.single_action_space != first.single_action_space:
                    raise ValueError(
                        f"The groups '{names[0]}' and '{name}' differ in the shapes of their actions: the groups of"
                        " an MDP2SplitEnv take the rows of the same tensor."
                    )
        except Exception:
            self.close()
            raise

        self.device, self.step_dt = first.device, first.step_dt
        self.single_observation_space, self.single_action_space = (
            first.single_observation_space,
            first.single_action_space,
        )
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, num_envs)
        # A row per world, which a step overwrites in the groups it steps.
        self.obs_buf: VecEnvObs = first._views(self._results["observations"])
        self._returned = tuple(self._results[name].torch for name in RETURNED[1:])
        # The streams that the groups' graphs replay on.
        cuda = wp.get_device(self.device).is_cuda
        self._streams = [wp.Stream(self.device) for _ in range(min(len(names), NUM_STREAMS))] if cuda else []
        # "stepped": the worlds that the last step stepped.
        self.extras: dict[str, Any] = {"stepped": torch.zeros(num_envs, dtype=torch.bool, device=self.device)}

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[VecEnvObs, dict]:
        """Reset every world of every group and return their observations."""
        for k, env in enumerate(self.groups.values()):
            env.reset(None if seed is None or seed < 0 else seed + k, options)
        self.extras["stepped"].zero_()
        return self.obs_buf, self.extras

    def step(self, action: torch.Tensor, groups: Sequence[str] | None = None) -> VecEnvStepReturn:
        """Step the given groups, all of them by default, with their rows of the actions.

        The rows of the groups that stepped are of this step, and the others keep what their last step returned;
        ``extras["stepped"]`` marks the worlds that stepped.
        """
        if action.shape[0] != self.num_envs:
            raise ValueError(f"Expected actions for {self.num_envs} worlds, got {tuple(action.shape)}.")
        names = list(self.groups if groups is None else groups)
        if len(set(names)) != len(names):
            raise ValueError(f"A step steps a group once, got {names}.")
        envs = [self.groups[name] for name in names]
        for name, env in zip(names, envs):
            env._begin_step(action[self.rows[name]])
        # The groups' graphs replay side by side, each on a stream, after the actions that the caller's stream copied
        # and before the caller reads their results.
        streams = self._streams[: len(names)]
        caller = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if streams else None
        for stream in streams:
            stream.wait_stream(caller)
        for k, env in enumerate(envs):
            env._run_step(streams[k % len(streams)] if streams else None)
        for stream in streams:
            caller.wait_stream(stream)
        for env in envs:
            env._end_step()
        # The graphs wrote the results of each group into its rows.
        stepped = self.extras["stepped"]
        stepped.fill_(groups is None)
        if groups is not None:
            for name in names:
                stepped[self.rows[name]] = True
        return self.obs_buf, *self._returned, self.extras

    def close(self) -> None:
        for env in self.groups.values():
            env.close()

    def _rows_of(self, name: str, own: mdp2.Transition) -> mdp2.Transition:
        """Return a group's transition, which its MDP allocated, with the group's rows of what a step returns in
        place of its own buffers. The first group gives these results their layout, which the others must match."""
        returned = {field: getattr(own, field) for field in RETURNED}
        if not self._results:
            self._results = _map(
                lambda buffer: ProxyArray(
                    wp.zeros((self.num_envs, *buffer.shape[1:]), dtype=buffer.dtype, device=buffer.device)
                ),
                returned,
            )
        if _map(_layout, returned) != _map(_layout, self._results):
            raise ValueError(
                f"The group '{name}' differs from '{next(iter(self.rows))}' in what its steps return, such as the"
                " shapes of its observations: the groups of an MDP2SplitEnv write the rows of the same tensors."
            )
        rows = self.rows[name]
        return dataclasses.replace(own, **_map(lambda buffer: ProxyArray(buffer.warp[rows]), self._results))


class _GroupEnv(MDP2RLEnv):
    """The environment of a group, which writes what its steps return into the group's rows of the split
    environment's results."""

    def __init__(
        self, split: MDP2SplitEnv, name: str, cfg: MDP2RLEnvCfg, render_mode: str | None, **kwargs: Any
    ) -> None:
        self._split, self._name = split, name
        super().__init__(cfg, render_mode, **kwargs)

    def _transition(self, mdp: mdp2.MDP) -> mdp2.Transition:
        return self._split._rows_of(self._name, mdp.transition())


def _map(fn: Callable[[ProxyArray], Any], buffers: dict[str, Any]) -> dict[str, Any]:
    """Return ``fn`` of each buffer of some fields of a transition, which are buffers or dictionaries of them."""
    return {
        name: {key: fn(buffer) for key, buffer in value.items()} if isinstance(value, dict) else fn(value)
        for name, value in buffers.items()
    }


def _layout(buffer: ProxyArray) -> tuple:
    """Return what the rows of a buffer hold."""
    return buffer.shape[1:], buffer.dtype
