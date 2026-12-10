# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An environment whose groups of worlds step on their own, each in a simulation of its own."""

from __future__ import annotations

import copy
import dataclasses
import gc
from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import torch
import warp as wp
from isaaclab_newton.physics import NewtonCfg

from isaaclab.envs.common import VecEnvObs, VecEnvStepReturn
from isaaclab.sim import SimulationContext
from isaaclab.sim.utils import stage as stage_utils
from isaaclab.utils.warp import ProxyArray

from isaaclab_experimental import mdp2

from .mdp2_env import MDP2RLEnv
from .mdp2_env_cfg import MDP2RLEnvCfg

NUM_STREAMS = 8
"""CUDA streams that the groups' graphs replay on, side by side: more did not step the groups faster."""


class MDP2SplitEnv:
    """Groups of worlds that step on their own: the subtasks of an :func:`~isaaclab_experimental.mdp2.split` with
    ``separate=True``, each run by an :class:`MDP2RLEnv` with a simulation, a Newton model and CUDA graphs of its own.

    :meth:`step` steps the groups it is given, and the worlds of the others stay exactly as they are: their physics,
    episodes, timers and random streams do not advance. Which groups step may change with every call, such as the
    groups whose controller has an action ready, and a group that steps more often than another runs at a higher
    rate. A group steps as a whole: for worlds that step on their own, give each a group.

    The worlds are in the order of the subtasks, and observations, rewards and flags have a row per world, so the
    groups must agree in the shapes of their actions and observations. The graphs of a group write its rows, so a step
    copies no results: what it returns are views that the next step overwrites. :attr:`groups` holds the environment
    of each group, for what applies to one, such as :meth:`MDP2Env.tune`, :meth:`MDP2Env.update_task` or
    :meth:`MDP2RLEnv.episode_log`.

    Each group builds the config's scene with its share of the worlds, so the groups cost their simulations' build
    time and memory. Only Newton physics can run several simulations in a process, and only without a viewer.
    """

    def __init__(self, cfg: MDP2RLEnvCfg, render_mode: str | None = None, **kwargs: Any) -> None:
        task, num_envs = cfg.task, cfg.scene.num_envs
        if not (task.mode is mdp2.TaskMode.SPLIT and task.separate):
            raise ValueError("MDP2SplitEnv runs a task that is an mdp2.split with separate=True.")
        if not (cfg.sim.physics is None or isinstance(cfg.sim.physics, NewtonCfg)):
            raise ValueError("MDP2SplitEnv needs Newton physics: only it runs several simulations in a process.")
        names = list(task.subtasks)
        shares = task.worlds
        if shares is None:
            shares = {name: num_envs // len(names) + (k < num_envs % len(names)) for k, name in enumerate(names)}
        if set(shares) != set(names) or sum(shares.values()) != num_envs:
            raise ValueError(f"A split must give its subtasks {names} all of its {num_envs} worlds, got {shares}.")

        self.cfg, self.num_envs = cfg, num_envs
        self.transition: mdp2.Transition | None = None
        """The results of the last step of each group, a row per world, which the graphs of the groups write."""
        self.groups: dict[str, MDP2RLEnv] = {}
        """The environment of each group, by the name of its subtask, which may be used on its own."""
        self.rows: dict[str, slice] = {}
        """The worlds of each group, as rows of the actions, observations, rewards and flags."""
        from pxr import Usd  # noqa: PLC0415

        # A simulation that closes clears the cache that keeps the stages alive, also those of the other groups.
        self._stages = Usd.StageCache()
        start = 0
        try:
            for k, name in enumerate(names):
                group_cfg = copy.copy(cfg)
                group_cfg.scene = copy.copy(cfg.scene)
                group_cfg.scene.num_envs = shares[name]
                # The split with only this subtask, as a split runs in each share of the worlds of one simulation.
                group_cfg.task = dataclasses.replace(
                    task, subtasks={name: task.subtasks[name]}, worlds=None, separate=False
                )
                if cfg.seed is not None and cfg.seed >= 0:
                    group_cfg.seed = cfg.seed + k  # Equal groups draw different values
                # A simulation takes the current stage: each group gets a new one, and no simulation before it.
                _activate(None)
                stage_utils.create_new_stage()
                self.rows[name] = slice(start, start + shares[name])
                self.groups[name] = _GroupEnv(self, name, group_cfg, render_mode, **kwargs)
                self._stages.Insert(self.groups[name].sim.stage)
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

        # Each graph capture ends with a garbage collection, which walks every object of every group: take those
        # that exist out of it, until the environment closes.
        gc.freeze()
        self.device, self.step_dt = first.device, first.step_dt
        self.single_observation_space, self.single_action_space = (
            first.single_observation_space,
            first.single_action_space,
        )
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, num_envs)
        # A row per world, which a step overwrites in the groups it steps.
        self.obs_buf: VecEnvObs = first._views(self.transition.observations)
        # The stream that Torch copies the actions on, and those that the groups' graphs replay on.
        cuda = wp.get_device(self.device).is_cuda
        self._stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if cuda else None
        self._streams = [wp.Stream(self.device) for _ in range(min(len(names), NUM_STREAMS))] if cuda else []
        self.extras: dict[str, Any] = {"stepped": torch.zeros(num_envs, dtype=torch.bool, device=self.device)}
        """``"stepped"``: the worlds that the last step stepped."""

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
        for name in names:
            env = self.groups[name]
            _activate(env.sim)
            env._begin_step(action[self.rows[name]])
        # The groups' graphs replay side by side, each on a stream, after the actions that the caller's stream copied.
        for stream in self._streams[: len(names)]:
            stream.wait_stream(self._stream)
        for k, name in enumerate(names):
            env = self.groups[name]
            _activate(env.sim)
            env._run_step(self._streams[k % len(self._streams)] if self._streams else None)
        for stream in self._streams[: len(names)]:
            self._stream.wait_stream(stream)
        for name in names:
            env = self.groups[name]
            _activate(env.sim)
            env._end_step()
        # The graphs wrote the results of each group into its rows.
        stepped = self.extras["stepped"]
        stepped.fill_(groups is None)
        if groups is not None:
            for name in names:
                stepped[self.rows[name]] = True
        transition = self.transition
        return (
            self.obs_buf,
            transition.rewards.torch,
            transition.terminated.torch,
            transition.truncated.torch,
            self.extras,
        )

    def close(self) -> None:
        for env in self.groups.values():
            env.close()
        _activate(None)
        self._stages.Clear()
        gc.unfreeze()

    def _rows_of(self, name: str, own: mdp2.Transition) -> mdp2.Transition:
        """Return a group's rows of the environment's results, for the buffers that its MDP would allocate. The first
        group gives the results their layout, which those of the others must match."""
        if self.transition is None:
            self.transition = _map(
                lambda buffer: ProxyArray(
                    wp.zeros((self.num_envs, *buffer.shape[1:]), dtype=buffer.dtype, device=buffer.device)
                ),
                own,
            )
        if _map(_layout, own) != _map(_layout, self.transition):
            raise ValueError(
                f"The group '{name}' differs from '{next(iter(self.rows))}' in what its steps return, such as the"
                " shapes of its observations: the groups of an MDP2SplitEnv write the rows of the same tensors."
            )
        rows = self.rows[name]
        return _map(lambda buffer: ProxyArray(buffer.warp[rows]), self.transition)


class _GroupEnv(MDP2RLEnv):
    """The environment of a group, which makes its simulation the current one before work that looks it up, and
    writes its results into the group's rows of the split environment's."""

    def __init__(self, split: MDP2SplitEnv, name: str, cfg: MDP2RLEnvCfg, render_mode: str | None, **kwargs: Any):
        self._split, self._name, self._frozen = split, name, False
        super().__init__(cfg, render_mode, **kwargs)

    def _transition(self) -> mdp2.Transition:
        return self._split._rows_of(self._name, self.mdp.transition())

    def _build(self, task: mdp2.TaskCfg, previous: tuple[mdp2.MDP, mdp2.MDPState] | None = None) -> None:
        _activate(self.sim)
        super()._build(task, previous)

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[VecEnvObs, dict]:
        _activate(self.sim)
        return super().reset(seed, options)

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        _activate(self.sim)
        return super().step(action)

    def _capture_step(self) -> list[Callable[[], None]]:
        runs = super()._capture_step()
        if self._physics_capturable:
            # The step's graphs hold the physics, so drop the graph the physics captured of its own first step: CUDA
            # ran out of memory for graphs near 2900 groups that kept both.
            self.sim.backend_manager.backend.invalidate_graph()
        if not self._frozen:
            # What the group built for its first steps stays: keep the collections of later captures from walking it.
            # Only once, so that what a changed task leaves behind is still collected.
            gc.freeze()
            self._frozen = True
        return runs

    def close(self) -> None:
        if not self._is_closed:
            _activate(self.sim)
            super().close()


def _activate(sim: SimulationContext | None) -> None:
    """Make a group's simulation the current one, which its assets and sensors look up on the host; None for no
    simulation, as a new one requires. Replayed CUDA graphs do not look it up."""
    SimulationContext._instance = sim
    stage_utils._context.stage = None if sim is None else sim.stage


def _map(fn: Callable[[ProxyArray], Any], transition: mdp2.Transition) -> mdp2.Transition:
    """Return a transition with ``fn`` of each buffer of another."""

    def apply(value: ProxyArray | dict[str, ProxyArray] | None) -> Any:
        if isinstance(value, dict):
            return {name: fn(buffer) for name, buffer in value.items()}
        return None if value is None else fn(value)

    fields = dataclasses.fields(transition)
    return mdp2.Transition(**{field.name: apply(getattr(transition, field.name)) for field in fields})


def _layout(buffer: ProxyArray) -> tuple:
    """Return what the rows of a buffer hold."""
    return buffer.shape[1:], buffer.dtype
