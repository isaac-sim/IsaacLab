# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configurations of the environments that run an MDP2 task on a simulation."""

from __future__ import annotations

import copy
import dataclasses
import enum
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers.visualizer_cfg import ImageViewCfg

from isaaclab_experimental.mdp2 import MISSING, Backend, Observation, TaskCfg

from .mdp2_simulator import SimulatorCfg


class Step(enum.Enum):
    """Built-in work of a control step, in :attr:`MDP2EnvCfg.step`."""

    PHYSICS = enum.auto()  # Apply the actions and step the physics ``decimation`` times
    EVALUATE = enum.auto()  # Evaluate the MDP: commands, quantities, terminations, rewards, and events
    RESET = enum.auto()  # Reset the worlds whose episodes ended, by :attr:`MDP2EnvCfg.reset_step`
    RENDER = enum.auto()  # Render the cameras, once per control step, after the resets; nothing without cameras
    OBSERVE = enum.auto()  # Observe every world, the new episodes included


class ResetStep(enum.Enum):
    """Built-in work of a reset, in :attr:`MDP2EnvCfg.reset_step`."""

    EVENTS = enum.auto()  # Reset the assets and sensors, and run the reset events, which write scene fields in place
    COMMIT = enum.auto()  # Pass the writes of the reset events to the simulation


@dataclass(frozen=True)
class Stage:
    """User work in a control step or a reset, at its place in :attr:`MDP2EnvCfg.step` or
    :attr:`MDP2EnvCfg.reset_step`, such as kernels that update a scene field the MDP reads.

    ``fn(env)`` may read and write anything, through the environment, its scene, and its MDP state. A capturable stage
    runs inside the step's CUDA graph: it is called once, at capture, and its launches replay every step, so it must
    not read values on the host or draw from Torch's random generators, and Python branches take the path they took
    at capture. Check it with ``MDP2EnvCfg.verify_capture``. A stage that is not capturable runs on the host between
    the graphs. After each stage, the simulation applies the model and state changes it made through the assets.
    """

    fn: Callable[[Any], None]
    capturable: bool = True


@configclass
class MDP2EnvCfg:
    """Configuration for :class:`~isaaclab_experimental.envs.MDP2Env`."""

    sim: SimulationCfg = SimulationCfg()  # The rigid-body scene's simulation; unused with a simulator
    scene: InteractiveSceneCfg | None = None  # The rigid-body worlds, unless a simulator is given
    # A simulator backend to run the task on instead of the rigid-body scene, see mdp2_simulator.SimulatorBackend
    simulator: SimulatorCfg | None = None
    # Actions, commands, observations, rewards, terminations, and events, and subtasks; mdp2.split gives subtasks
    # their own worlds
    task: TaskCfg = MISSING
    decimation: int = MISSING  # Physics steps per control step
    backend: Backend = Backend.WARP  # How the task's term implementations run
    seed: int | None = None
    # Whether random values follow episodes rather than worlds: episodes are numbered in the order they start, and each
    # reset restarts a world's random streams from the number of the episode it starts, so that episode k draws the
    # same values in whichever world runs it, at any number of worlds. Startup events still draw per world.
    episode_streams: bool = False
    capture: bool = True  # Replay each step, physics included, as one CUDA graph when the MDP allows it
    # The work of a control step, in order: the built-in steps, each once and in this order (Step.RENDER may be left
    # out), and stages anywhere
    step: list[Step | Stage] = [Step.PHYSICS, Step.EVALUATE, Step.RESET, Step.RENDER, Step.OBSERVE]
    # The work of resetting worlds, in a step's Step.RESET and in reset(), which then renders and observes: as for step
    reset_step: list[ResetStep | Stage] = [ResetStep.EVENTS, ResetStep.COMMIT]
    # Debug: before building, step the task this many times uncaptured and captured, and raise where they differ,
    # naming the value; see verify_capture. 0 to skip.
    verify_capture: int = 0
    # Videos to record, on the host after each step; the cameras they record render in every step
    video_recorders: list[VideoRecorderCfg] = []


@configclass
class MDP2RLEnvCfg(MDP2EnvCfg):
    """Configuration for :class:`~isaaclab_experimental.envs.MDP2RLEnv`."""

    is_finite_horizon: bool = False  # Whether time-outs are terminal states rather than truncations
    # Whether step returns, in extras["final_obs"], the observations of the worlds that ended before their reset;
    # with cameras, they render a second time per step, before the resets
    compute_final_obs: bool = False
    # Episodes to run from each reset, for evaluation: worlds stop starting episodes once the budget is spent, and
    # each finished episode is recorded, see MDP2RLEnv.episode_records. None for no budget.
    episode_budget: int | None = None
    # Whether the budget records a row per time each repeating task is done, see MDP2RLEnv.episode_events. Needs a
    # time limit; holds budget * time-limit steps * 12 bytes per repeating task.
    record_episode_events: bool = False
    log_dir: str | None = None  # Set by the training scripts
    # Images of scene cameras that loggers read, by tag, see MDP2RLEnv.read_images
    images: dict[str, ImageViewCfg] = {}
    image_interval: int = 2000  # Control steps between the images that loggers read

    def play_mode(self) -> None:
        """Adjust the configuration for playing a trained policy, as MDP1 does: at most 50 worlds, and observations
        without noise. The play scripts call it; tasks may extend it."""
        # A split with a number of worlds per subtask needs all of them.
        if not splits_by_count(self.task):
            worlds = self.simulator if self.simulator is not None else self.scene
            worlds.num_envs = min(worlds.num_envs, 50)
        self.task = _without_observation_noise(self.task)


def splits_by_count(task: TaskCfg) -> bool:
    """Return whether a task or one of its subtasks splits the worlds by counts."""
    return task.worlds is not None or any(splits_by_count(subtask) for subtask in task.subtasks.values())


def _without_observation_noise(task: TaskCfg) -> TaskCfg:
    """Return a copy of a task and its subtasks whose observations have no noise; the uses it shares with others are
    not changed. Config classes are copied without running their ``__post_init__``, which could set noise again."""

    def without_noise(value):
        if isinstance(value, Observation):
            return replace(value, noise=None)
        if isinstance(value, dict):
            return {name: without_noise(item) for name, item in value.items()}
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            value = copy.copy(value)
            for f in dataclasses.fields(value):
                setattr(value, f.name, without_noise(getattr(value, f.name)))
        return value

    task = copy.copy(task)
    task.observations = without_noise(task.observations)
    task.subtasks = {name: _without_observation_noise(subtask) for name, subtask in task.subtasks.items()}
    return task
