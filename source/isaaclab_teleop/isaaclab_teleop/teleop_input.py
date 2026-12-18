# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An Isaac Capture device as the input of an MDP2 task's actions."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2.terms import hook_arguments

from .isaac_teleop_cfg import CLOUDXR_STANDALONE_ENV, IsaacTeleopCfg
from .isaac_teleop_device import IsaacTeleopDevice, create_isaac_teleop_device
from .reset_request import ResetRequest

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext

_EPISODE_FIELDS = {"episode_length": mdp2.episode_length, "steps": mdp2.steps}
"""The fields from which the action tells where an episode starts, which it reads under these names."""


def teleop_action(
    cfg: IsaacTeleopCfg,
    outputs: Mapping[str, mdp2.FieldSelector],
    *,
    inputs: Mapping[str, mdp2.FieldSelector | mdp2.SubsetSelector | mdp2.Entity] = MappingProxyType({}),
    retarget: Callable[..., torch.Tensor] | None = None,
    start_active: bool = True,
    real_time: bool = True,
    cloudxr_env_file: str | None = CLOUDXR_STANDALONE_ENV,
) -> mdp2.Action:
    """Return an action of an MDP2 task through which an operator gives other actions of the task.

    The action is an :class:`~isaaclab_experimental.mdp2.ExternalTerm` that polls the device where each control
    step starts, in the thread that steps the environment, and stands in for the policy for the actions that
    ``outputs`` names:

    .. code-block:: python

        actions = {
            "arm": mdp2.DirectAction(robot.joint_pos_target, ...),
            "teleop": teleop_action(se3_keyboard_teleop_cfg(), {"arm": mdp2.actions.arm}, retarget=to_arm_action),
        }

    The step waits, without advancing the physics, while the operator has paused or the device has no frame, and
    the operator's reset resets every world where the next step starts, or ends their episodes with
    :func:`~isaaclab_teleop.requested_reset`. The step of a reset runs at once, with the action that the task last
    got, also when the device pauses with it; a reset that comes before the operator's first action waits for that
    action, as its step has none to run with. Steps start no faster than real time, so that the operator sees the
    task at its own speed. The device starts with the first step, on the visualizers of the task's simulation, and
    closes with the environment, so an action serves one environment or task group at a time: build one for each.
    Keyboard, gamepad and SpaceMouse devices are supported; a device that needs an XR presentation is not.

    Args:
        cfg: The Isaac Capture pipeline, such as :func:`~isaaclab_teleop.se3_keyboard_teleop_cfg`.
        outputs: The actions of the task that the operator gives, by a name each, as in ``mdp2.actions.arm``.
        inputs: The fields, subsets and scene entities that ``retarget`` reads, by argument name. The action reads
            ``mdp2.episode_length`` and ``mdp2.steps`` itself, under these names.
        retarget: Called with the device's action, a tensor of shape ``(device_dim,)``, and the ``inputs`` that it
            names; returns the columns of the named actions for every world, shape ``(num_worlds, columns)``, which
            must be finite. Without it, every world gets the device's action as it is.
        start_active: Whether the operator controls the task from the first step. Otherwise the step waits until
            the operator engages, unless ``cfg`` says that teleoperation is active by default.
        real_time: Whether a step starts no sooner than one control step of wall-clock time after the last one.
            Without it, the task steps as fast as the device gives frames, such as to replay a recorded session.
        cloudxr_env_file: The runtime profile of the device's own OpenXR session, which needs no headset. With None,
            the device launches no runtime and uses the one that is running.
    """
    if cfg.xr_camera_feeds:
        raise ValueError("'teleop_action' has no XR presentation: a device with XR camera feeds needs one.")
    source = _CaptureInput(cfg, tuple(inputs), retarget, start_active, real_time, cloudxr_env_file)
    term = mdp2.ExternalTerm(
        compute=source.compute,
        shape=("worlds", 0),
        executor=mdp2.Executor.INLINE,  # Capture takes its frames from the thread that steps
        init=source.bind,
        start=source.start,
        close=source.close,
    )
    return mdp2.Action(
        term, inputs={**inputs, **_EPISODE_FIELDS}, outputs=dict(outputs), params={"step_dt": mdp2.step_dt}
    )


class _CaptureInput:
    """The device of one :func:`teleop_action`, and what its operator last asked for."""

    def __init__(
        self,
        cfg: IsaacTeleopCfg,
        inputs: tuple[str, ...],
        retarget: Callable | None,
        start_active: bool,
        real_time: bool,
        cloudxr_env_file: str | None,
    ) -> None:
        self._cfg, self._inputs, self._retarget, self._cloudxr_env_file = cfg, inputs, retarget, cloudxr_env_file
        self._start_active, self._real_time = start_active, real_time
        self.resets = ResetRequest()
        self._step_dt = 0.0  # Duration of one control step [s]
        self._due = 0.0  # The time, on the monotonic clock, before which the next step does not start [s]
        self._sim: SimulationContext | None = None  # The simulation of the task that the action is part of
        self._device: IsaacTeleopDevice | None = None
        self._active = True  # Whether the operator has not paused
        self._reset_step = -1  # The step whose episode start the device was last told of
        self._last: torch.Tensor | None = None  # The action that the task last got, for a step without a frame

    def bind(self, ctx: mdp2.TermContext, step_dt: float) -> None:
        """Keep the simulation of the task, on whose device and visualizers the device runs, and the duration of
        its control step."""
        self._sim, self._step_dt = ctx.scene_data.sim, step_dt
        self.resets.bind(ctx)

    def start(self) -> None:
        """Create the device and start its session. A task config keeps its terms, so every environment of the
        config starts this object anew, one after another: the object holds one device."""
        if self._device is not None:
            raise RuntimeError(
                "This teleop action already runs in another environment or task group. Build one action, with"
                " 'teleop_action', for each of them."
            )
        self._active, self._reset_step, self._due = self._cfg.teleoperation_active_default, -1, 0.0
        self._last = None
        self._device = create_isaac_teleop_device(
            self._cfg,
            sim_device=self._sim.device,
            visualizers=self._sim.visualizers,
            cloudxr_env_file=self._cloudxr_env_file,
        )
        self._device.__enter__()
        if self._start_active:
            self._device.request_start()  # No headset sends the start that an XR session waits for
            self._active = True

    def compute(self, post: Callable, **inputs: Any) -> torch.Tensor | None:
        """Poll the device and return its action for every world, or None while the step has to wait."""
        now = time.monotonic()
        if self._real_time and now < self._due:
            return None
        device = self._device
        episode_length, step = inputs["episode_length"], int(inputs["steps"].flatten()[0])
        if step != self._reset_step and (episode_length == 0).any():
            # A world started an episode: the retargeters start over, once however often the step polls.
            self._reset_step = step
            device.notify_reset()
        action = device.advance()
        events = device.last_control_events
        if events.is_active is not None:
            self._active = events.is_active
        columns = None
        if events.should_reset:
            # The step runs, also for an operator who has paused: the reset takes effect in it or where the next
            # one starts. A reset mostly comes without a frame, and the task then keeps the action it last got.
            self.resets.ask(post)
            post(lambda env: device.reset())
            columns = self._last
        elif not self._active:
            return None
        if action is not None:
            if self._retarget is None:
                columns = action.repeat(episode_length.shape[0], 1)
            else:
                named = {name: inputs[name] for name in self._inputs}
                columns = self._retarget(action, **hook_arguments(self._retarget, named))
                if not torch.isfinite(columns).all():
                    raise ValueError("The action that 'retarget' returned must be finite.")
        if columns is None:
            return None
        # The steps keep to a grid of control steps, which starts over after a wait that was longer than one.
        self._due = self._due + self._step_dt if now - self._due < self._step_dt else now + self._step_dt
        self._last = columns
        return columns

    def close(self) -> None:
        """End the device's session."""
        if self._device is not None:
            self._device.__exit__(None, None, None)
            self._device = None
