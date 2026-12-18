# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Simulator backends: what an MDP2 environment needs from the simulation that it runs a task on.

An :class:`~isaaclab_experimental.envs.MDP2Env` reads and writes the simulation only through the backend's
:attr:`SimulatorBackend.scene_data`, the :class:`~isaaclab_experimental.mdp2.SceneData` that the MDP is built against,
and steps, resets, and captures it through the backend's methods. Rigid-body scenes are one backend
(:class:`~isaaclab_experimental.envs.mdp2_interactive_scene.InteractiveSceneBackend`); any batched simulation of
``num_envs`` worlds can be another.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING, dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import warp as wp

from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab_experimental import mdp2


@dataclass(frozen=True)
class Capabilities:
    """What a CUDA graph may hold of a simulator's work, and how the simulator steps."""

    step_capturable: bool = True  # simulate() may run inside a CUDA graph
    reset_capturable: bool = True  # reset() may run inside a CUDA graph
    commit_capturable: bool = True  # scene_data.commit() may run inside a CUDA graph
    render_capturable: bool = True  # render() may run inside a CUDA graph
    deterministic: bool = True  # The same seed and actions give the same trajectory, bit for bit


@runtime_checkable
class SimulatorBackend(Protocol):
    """A batched simulation of :attr:`num_envs` worlds that an MDP2 environment runs a task on.

    The MDP reads and writes the simulation only through :attr:`scene_data`. Actions reach it through writable fields
    that the task's action terms write before each :meth:`simulate`.
    """

    scene_data: mdp2.SceneData
    num_envs: int
    device: str  # Device of the MDP and of the scene data's arrays; the simulation itself may run elsewhere
    physics_dt: float  # Duration of one physics step [s]
    capabilities: Capabilities

    def observe_entities(self, names: set[str]) -> None:
        """Take the names of the entities that the task reads, once it is built. A backend may skip work for others."""

    def simulate(self, apply_actions: Callable[[], None]) -> None:
        """Advance one control step: the environment's ``decimation`` physics steps, calling ``apply_actions`` before
        each, or once before a call that runs several of them."""

    def reset(self, mask: wp.array, keys: wp.array | None) -> None:
        """Reset the worlds of ``mask`` (``bool``, one per world) to the start of an episode, before the MDP's reset
        events. ``keys`` (``int32``, one per world) seeds the simulator's own randomness for the episode: the MDP's
        ``scene`` stream, which follows the seed and, with episode streams, the episode numbers."""

    def capture(self, fn: Callable[[], None]) -> wp.Graph:
        """Record ``fn`` as a CUDA graph, on the stream that the simulator launches its work on."""

    def sync(self) -> None:
        """Pass changes made outside the MDP's writes, such as by eager stages, to the simulation."""

    def end_step(self, replayed: bool) -> None:
        """Run host work after a control step, such as counters that a replayed graph did not advance. ``replayed``
        says whether a CUDA graph replayed the step's :meth:`simulate`."""

    def idle(self) -> None:
        """Keep the simulator's own views responsive while the environment waits on the host, such as for the worker
        of an external term."""

    def render(self) -> None:
        """Render the cameras that the task reads, if any."""

    def close(self) -> None:
        """Release the simulation."""


@configclass
class SimulatorCfg:
    """Base configuration of a simulator backend: ``class_type(cfg, decimation)`` builds it."""

    class_type: type = MISSING
    num_envs: int = MISSING
    physics_dt: float = MISSING  # [s]
    # Device of the MDP and of the scene data; None for the environment config's sim.device, which the launchers
    # resolve from --device
    device: str | None = None


def default_capture(device: str, fn: Callable[[], None]) -> wp.Graph:
    """Record ``fn`` as a CUDA graph on the device's current Warp stream."""
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        fn()
    return capture.graph
