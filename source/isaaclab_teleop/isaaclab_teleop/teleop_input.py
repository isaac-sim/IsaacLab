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

_CATCH_UP = 0.1
"""How late a step may start, as a part of a control step, without making the step after it late too."""

_UNAPPLIED = ("action_conditioner", "action_validator", "require_initial_bimanual_hand_tracking", "prepare_environment")
"""The options of a device config that only the teleoperation of manager-based tasks applies."""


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
    step starts, in the thread that steps the environment, until the device gives the step its action, and stands
    in for the policy for the actions that ``outputs`` names:

    .. code-block:: python

        actions = {
            "arm": mdp2.DirectAction(robot.joint_pos_target, ...),
            "teleop": teleop_action(se3_keyboard_teleop_cfg(), {"arm": mdp2.actions.arm}, retarget=to_arm_action),
        }

    The step waits, without advancing the physics, while the operator has paused or the device has no frame. It
    waits without a limit, and ends the program if the last viewer closes meanwhile. Steps start a control step
    of time apart, and no closer than nine tenths of one, so that the operator sees the task at its own speed.

    The operator's reset resets every world where the next step starts, or ends their episodes in its step if
    :func:`~isaaclab_teleop.requested_reset` is among the task's terminations. The step of a reset runs at once,
    also when the device pauses with it, with the action that the task last got: what the device gives with the
    reset is not applied. A reset that comes before the operator's first action waits for that action, as its
    step has none to run with.

    Every world gets the operator's action, and the device follows the episodes of the first world: its
    retargeters start over where that world starts an episode. The device starts with the first step, on the
    visualizers of the task's simulation, and closes with the environment. An action holds one device, so a task
    uses it once, and an update of the task keeps it as it is: build one action for each use. Keyboard, gamepad
    and SpaceMouse devices are supported; a device that needs an XR presentation is not. The action conditioner,
    action validator and initial hand-tracking check of ``cfg`` are not applied, so a ``cfg`` that sets one is
    refused, and haptic feedback is not driven.

    Args:
        cfg: The Isaac Capture pipeline, such as :func:`~isaaclab_teleop.se3_keyboard_teleop_cfg`.
        outputs: The actions of the task that the operator gives, by a name each, as in ``mdp2.actions.arm``.
        inputs: The fields, subsets and scene entities that ``retarget`` reads, by argument name. The action reads
            ``mdp2.episode_length`` and ``mdp2.steps`` itself, under these names.
        retarget: Called with the device's action, a tensor of shape ``(device_dim,)``, and the ``inputs`` that it
            names; returns the columns of the named actions for every world, shape ``(num_worlds, columns)``, or
            None to pass the frame over, which makes the step wait for the next one. Without it, every world gets
            the device's action as it is. The device's action and the columns must be finite.
        start_active: Whether the operator controls the task from the first step. Otherwise the step waits until
            the operator engages, unless ``cfg`` says that teleoperation is active by default.
        real_time: Whether a step starts no sooner than one control step of wall-clock time after the last one
            was due. A step that starts late by more than a tenth of a control step is not caught up with: the
            following ones are due after it. Without ``real_time``, the task steps as fast as the device gives
            frames, such as to replay a recorded session.
        cloudxr_env_file: The runtime profile of the device's own OpenXR session, which needs no headset. With None,
            the device launches no runtime and uses the one that is running.
    """
    if cfg.xr_camera_feeds:
        raise ValueError("'teleop_action' has no XR presentation: a device with XR camera feeds needs one.")
    unapplied = [name for name in _UNAPPLIED if getattr(cfg, name)]
    if unapplied:
        raise ValueError(
            f"'teleop_action' does not apply {unapplied} of its config: do what they do in 'retarget', which may"
            " return None to pass a frame over."
        )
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
        self._episode_start: int | None = None  # The step at which the episode began that the device was told of
        self._last: torch.Tensor | None = None  # The action that the task last got, for a step without a frame

    def bind(self, ctx: mdp2.TermContext, step_dt: float) -> None:
        """Keep the simulation of the task, on whose device and visualizers the device runs, and the duration of
        its control step. A task config keeps its terms, so every environment of the config binds this object anew,
        one after another; a second use in the environment that has it is refused, before it changes anything."""
        sim = ctx.scene_data.sim
        if self._sim is sim:
            raise ValueError(
                "This teleop action is already part of this environment's task. It holds one device: build one"
                " action, with 'teleop_action', for each use, and keep it as it is in an update of the task."
            )
        self._sim, self._step_dt = sim, step_dt
        self.resets.bind(ctx)

    def start(self) -> None:
        """Create the device and start its session."""
        if self._device is not None:
            raise RuntimeError("This teleop action still runs in an environment that was not closed.")
        self._active, self._episode_start, self._due = self._cfg.teleoperation_active_default, None, 0.0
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
        episode_start = step - int(episode_length[0])
        if episode_start != self._episode_start:
            # The first world started an episode, also if it did while this action did not run, as in a later
            # stage of a task: the retargeters start over, once however often the step polls. The worlds share
            # the device, so the episodes of the others do not restart it.
            self._episode_start = episode_start
            device.notify_reset()
        action = device.advance()
        events = device.last_control_events
        if events.is_active is not None:
            self._active = events.is_active
        if events.should_reset:
            # The step runs, also for an operator who has paused: the reset takes effect in it or where the next
            # one starts. It runs with the action that the task last got, not with what the device gives with the
            # reset, which the operator did not mean for the task.
            self.resets.ask(post)
            columns = self._last
        elif not self._active or action is None:
            columns = None
        elif not torch.isfinite(action).all():
            raise ValueError("The action of the device must be finite.")  # Before 'retarget' can hide that
        elif self._retarget is None:
            columns = action.repeat(episode_length.shape[0], 1)
        else:
            named = {name: inputs[name] for name in self._inputs}
            columns = self._retarget(action, **hook_arguments(self._retarget, named))
        if columns is None:
            if not self._sim.is_running():
                raise SystemExit(0)  # The last viewer closed while the step waited, which no later step could see
            return None
        if not torch.isfinite(columns).all():
            raise ValueError("The action that 'retarget' returned must be finite.")
        self._due = self._after(now)
        self._last = columns
        return columns

    def _after(self, now: float) -> float:
        """Return the time before which the step after one that starts now does not start: a control step after
        this one was due, so that steps that keep to their time keep to real time, or after now if this one is
        late by more than a part of a control step, so that the next one does not follow it closely."""
        return (self._due if now - self._due < _CATCH_UP * self._step_dt else now) + self._step_dt

    def close(self) -> None:
        """End the device's session, and let go of the task, which another environment may then take the place
        of."""
        device, self._device = self._device, None
        self._sim = self._last = None
        self.resets.release()
        if device is not None:
            device.__exit__(None, None, None)
