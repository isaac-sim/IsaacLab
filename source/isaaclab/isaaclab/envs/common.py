# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import gc
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import MISSING, fields
from typing import TYPE_CHECKING, Dict, Literal, TypeVar  # noqa: UP035

import gymnasium as gym
import torch

from ..utils import configclass
from ..visualizers import VisualizerCfg

if TYPE_CHECKING:
    from . import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg

_DEFAULT_GC_THRESHOLDS = (700, 10, 10)  # CPython 3.12 exposes only the current thresholds.


@contextmanager
def batch_startup_gc(*, threshold: int = 20_000) -> Iterator[None]:
    """Batch young-generation GC during environment construction.

    The threshold is process-wide. Disabled GC and custom thresholds are left alone.
    On exit, restore the original thresholds unless the caller changed them during construction.

    Args:
        threshold: Net allocations before a young-generation collection during startup.
    """
    thresholds = gc.get_threshold()

    # Respect applications that manage their own garbage collection.
    if not gc.isenabled() or thresholds != _DEFAULT_GC_THRESHOLDS:
        yield
        return

    # Kernel imports and scene construction allocate many long-lived objects.
    startup_thresholds = (threshold, *thresholds[1:])
    gc.set_threshold(*startup_thresholds)
    try:
        yield
    finally:
        if gc.get_threshold() == startup_thresholds:
            gc.set_threshold(*thresholds)


##
# Deprecated: ViewerCfg
##


@configclass
class ViewerCfg:
    """Configuration of the scene viewport camera.

    .. deprecated::
        :class:`ViewerCfg` is deprecated and will be removed in a future release.
        Configure the viewport camera via :class:`~isaaclab.visualizers.VisualizerCfg`
        on :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs` instead. Select its Newton GL backend:

    .. code-block:: python

        from isaaclab.sim import SimulationCfg
        from isaaclab.visualizers import VisualizerCfg
        from isaaclab_visualizers.newton import NewtonGLBackendCfg

        sim_cfg = SimulationCfg(
            visualizer_cfgs=VisualizerCfg(eye=(7.5, 7.5, 7.5), lookat=(0.0, 0.0, 0.0), backend=NewtonGLBackendCfg())
        )
    """

    eye: tuple[float, float, float] = (7.5, 7.5, 7.5)
    """Initial camera position (in m). Default is (7.5, 7.5, 7.5)."""

    lookat: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Initial camera target position (in m). Default is (0.0, 0.0, 0.0)."""

    resolution: tuple[int, int] = (1280, 720)
    """The resolution (width, height) of the camera. Default is (1280, 720)."""

    origin_type: Literal["world", "env", "asset_root", "asset_body"] = "world"
    """The frame in which the camera position (eye) and target (lookat) are defined. Default is "world"."""

    env_index: int = 0
    """The environment index for frame origin. Default is 0."""

    asset_name: str | None = None
    """The asset name in the interactive scene for the frame origin. Default is None."""

    body_name: str | None = None
    """The name of the body in :attr:`asset_name` for the frame origin. Default is None."""

    def __post_init__(self) -> None:
        # Bare ViewerCfg() declarations stay silent; warn once for any customized field.
        for field in fields(self):
            default = field.default if field.default_factory is MISSING else field.default_factory()
            if field.init and default is not MISSING and vars(self)[field.name] != default:
                warnings.warn(
                    "ViewerCfg is deprecated and will be removed in a future release. "
                    "Use VisualizerCfg on SimulationCfg.visualizer_cfgs instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                break


def configure_play_scene(cfg: DirectMARLEnvCfg | DirectRLEnvCfg | ManagerBasedRLEnvCfg) -> None:
    """Size the playback scene and frame each selected viewer without changing its backend."""
    cfg.scene.num_envs = cfg.play_num_envs or min(cfg.scene.num_envs, 50)
    view = cfg.play_view
    if view is not None:
        viewers = cfg.sim.visualizer_cfgs
        for viewer in viewers if isinstance(viewers, list) else [viewers]:
            viewer.eye, viewer.lookat, viewer.focal_length = view.eye, view.lookat, view.focal_length
            viewer.cameras = [camera.replace() for camera in view.cameras]


def _apply_deprecated_viewer_cfg(env_cfg: object) -> None:
    """Forward the deprecated viewport declaration to configured visualizers before scene creation."""
    viewer = env_cfg.viewer
    if viewer == ViewerCfg():
        return
    configs = env_cfg.sim.visualizer_cfgs
    configs = configs if isinstance(configs, list) else [configs]
    defaults = VisualizerCfg()
    for cfg in configs:
        # A deliberately configured common view takes precedence over the deprecated declaration.
        if (cfg.eye, cfg.lookat, cfg.window) != (defaults.eye, defaults.lookat, defaults.window):
            continue
        cfg.eye, cfg.lookat = tuple(viewer.eye), tuple(viewer.lookat)
        cfg.window.size = tuple(viewer.resolution)


##
# Types.
##

SpaceType = TypeVar("SpaceType", gym.spaces.Space, int, set, tuple, list, dict)
"""A sentinel object to indicate a valid space type to specify states, observations and actions."""

VecEnvObs = Dict[str, torch.Tensor | Dict[str, torch.Tensor]]
"""Observation returned by the environment.

The observations are stored in a dictionary. The keys are the group to which the observations belong.
This is useful for various setups such as reinforcement learning with asymmetric actor-critic or
multi-agent learning. For non-learning paradigms, this may include observations for different components
of a system.

Within each group, the observations can be stored either as a dictionary with keys as the names of each
observation term in the group, or a single tensor obtained from concatenating all the observation terms.
For example, for asymmetric actor-critic, the observation for the actor and the critic can be accessed
using the keys ``"policy"`` and ``"critic"`` respectively.

Note:
    By default, most learning frameworks deal with default and privileged observations in different ways.
    This handling must be taken care of by the wrapper around the :class:`ManagerBasedRLEnv` instance.

    For included frameworks (RSL-RL, RL-Games, skrl), the observations must have the key "policy". In case,
    the key "critic" is also present, then the critic observations are taken from the "critic" group.
    Otherwise, they are the same as the "policy" group.

"""

VecEnvStepReturn = tuple[VecEnvObs, torch.Tensor, torch.Tensor, torch.Tensor, dict]
"""The environment signals processed at the end of each step.

The tuple contains batched information for each sub-environment. The information is stored in the following order:

1. **Observations**: The observations from the environment.
2. **Rewards**: The rewards from the environment.
3. **Terminated Dones**: Whether the environment reached a terminal state, such as task success or robot falling etc.
4. **Timeout Dones**: Whether the environment reached a timeout state, such as end of max episode length.
5. **Extras**: A dictionary containing additional information from the environment.
"""

AgentID = TypeVar("AgentID")
"""Unique identifier for an agent within a multi-agent environment.

The identifier has to be an immutable object, typically a string (e.g.: ``"agent_0"``).
"""

ObsType = TypeVar("ObsType", torch.Tensor, Dict[str, torch.Tensor])
"""A sentinel object to indicate the data type of the observation.
"""

ActionType = TypeVar("ActionType", torch.Tensor, Dict[str, torch.Tensor])
"""A sentinel object to indicate the data type of the action.
"""

StateType = TypeVar("StateType", torch.Tensor, dict)
"""A sentinel object to indicate the data type of the state.
"""

EnvStepReturn = tuple[
    Dict[AgentID, ObsType],
    Dict[AgentID, torch.Tensor],
    Dict[AgentID, torch.Tensor],
    Dict[AgentID, torch.Tensor],
    Dict[AgentID, dict],
]
"""The environment signals processed at the end of each step.

The tuple contains batched information for each sub-environment (keyed by the agent ID).
The information is stored in the following order:

1. **Observations**: The observations from the environment.
2. **Rewards**: The rewards from the environment.
3. **Terminated Dones**: Whether the environment reached a terminal state, such as task success or robot falling etc.
4. **Timeout Dones**: Whether the environment reached a timeout state, such as end of max episode length.
5. **Extras**: A dictionary containing additional information from the environment.
"""
