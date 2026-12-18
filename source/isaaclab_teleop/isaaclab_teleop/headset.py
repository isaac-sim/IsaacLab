# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The headset session of an MDP2 task's teleop action."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from isaaclab_experimental.envs import MDP2Env

    from isaaclab.sim import SimulationCfg, SimulationContext

    from .isaac_teleop_cfg import IsaacTeleopCfg
    from .isaac_teleop_device import IsaacTeleopDevice
    from .ovxr_cfg import OvLibrariesXrCfg


def headset_of(action: Any) -> Headset | None:
    """Return the headset session of an action that :func:`~isaaclab_teleop.teleop_action` returned with ``xr``, or
    None for any other action."""
    source = getattr(getattr(action, "term", None), "compute", None)
    headset = getattr(getattr(source, "__self__", None), "headset", None)
    return headset if isinstance(headset, Headset) else None


class Headset:
    """The OVXR session that presents an MDP2 task to the operator of one teleop action.

    The session renders the scene itself, in a worker of its own, and the device reads the operator's hands and
    controllers through it. It has to exist before the scene does, so the environment prepares it where it creates
    its simulation and shows it every step, see :class:`~isaaclab_teleop.MDP2XrEnv`, and the action starts and
    closes it with its device.
    """

    def __init__(self, cfg: IsaacTeleopCfg, xr: OvLibrariesXrCfg) -> None:
        self._cfg, self._xr = cfg, xr
        self._presentation: Any = None  # The session with what it was offered, an OvxrPresentation
        self._signals: Any = None  # The handlers that send an interrupt to the session, an OvxrShutdownSignals
        self._env: MDP2Env | None = None  # The environment that the session presents
        self._step = -1  # The step whose start the session was last told of
        self._shown = False  # Whether the session was shown the scene since it was last offered it

    def prepare(self, sim_cfg: SimulationCfg) -> SimulationContext:
        """Prepare the session and return the simulation that it created, which the environment has to use."""
        from .entrypoints._ovxr_presentation import OvxrPresentation
        from .ov_libraries_xr import OvLibrariesXrSession

        session = OvLibrariesXrSession.prepare(sim_cfg, self._xr)
        self._presentation = OvxrPresentation(session, excluded_visual_meshes=self._cfg.xr_cfg.excluded_visual_meshes)
        self._env, self._step, self._shown = None, -1, False
        return session.simulation_context

    def attach(self, env: MDP2Env) -> None:
        """Keep the environment that was built on the session's simulation."""
        self._env = env

    def device_options(self) -> dict[str, Any]:
        """Return the options with which the device reads the operator through the session, instead of through a
        runtime of its own."""
        if self._env is None:
            raise RuntimeError("A teleop action with 'xr' needs 'isaaclab_teleop.MDP2XrEnv' as its environment.")
        return {
            "cloudxr_env_file": None,
            "auto_launch_cloudxr": False,
            "external_oxr_handles_provider": self._presentation.session.external_oxr_handles,
            "env_prim_path": self._env.scene.env_prim_paths[0],
        }

    def start(self, device: IsaacTeleopDevice) -> None:
        """Start the session's renderer for ``device``, whose session is open. This blocks while the renderer
        starts, which takes minutes the first time, and ends the program if the session shuts down meanwhile."""
        from .entrypoints._ovxr_runtime import RENDERER_ATTACH_TIMEOUT_S, OvxrShutdownSignals

        presentation = self._presentation
        # An interrupt asks the session to shut down, which ends the program where the next step starts, so that it
        # does not cut into the session's renderer.
        self._signals = OvxrShutdownSignals()
        try:
            self._signals.install(presentation)
        except ValueError:  # Only the main thread takes signals; another one that steps the task is interrupted
            self._signals = None
        extensions = device.required_openxr_extensions
        if not presentation.start(
            self._env, timeout_s=RENDERER_ATTACH_TIMEOUT_S, required_openxr_extensions=extensions
        ):
            raise SystemExit(0)
        presentation.mark_changed(self._env, reset=True)  # The first scene counts as one after a reset

    def show(self) -> None:
        """Offer the scene that a step left to the session, so that the operator sees a step when it ends."""
        if self._presentation is not None and self._presentation.started:
            self._presentation.publish(self._env, changed=True)
            self._shown = True

    def offer(self, step: int, started: bool) -> bool:
        """Offer the scene to the session where a step starts or waits, and return whether the operator's input may
        be read. After a reset it may not until the session took the new scene, which moves what the operator's
        hands are measured from.

        Args:
            step: The task's step counter.
            started: Whether a world started an episode where this step starts.
        """
        presentation = self._presentation
        if presentation.session.shutdown_requested:
            raise SystemExit(0)  # The operator left, or the program was interrupted
        first, self._step = step != self._step, step
        # The session is told of a reset once, however often the step polls, and not of one that it still waits for.
        reset = first and started and not presentation.reset_pending
        # A scene that the session was just shown is not offered again. One that waits is, on every poll, as what
        # the operator sees of it may change without a step.
        changed, self._shown = not self._shown, False
        presentation.publish(self._env, changed=changed, reset=reset, report_timing=False)
        return not presentation.reset_pending

    def target_frame(self, device: IsaacTeleopDevice) -> np.ndarray | None:
        """Return the pose in the world of the frame that the device's targets are relative to, if it has one."""
        path = device.target_frame_prim_path
        return None if path is None else self._presentation.session.get_target_frame_T_world(path)

    def lend(self, device: IsaacTeleopDevice) -> None:
        """Name the device that borrows the session, before its own session opens."""
        self._presentation.input_device = device

    def close(self) -> None:
        """Close the session, after its device closed, and give interrupts back to their handlers."""
        from .entrypoints._ovxr_runtime import restore_ovxr_shutdown_handlers

        presentation, self._presentation, self._env = self._presentation, None, None
        if self._signals is not None:
            self._signals.shutting_down = True  # An interrupt from here on asks the session to shut down
        try:
            if presentation is not None:
                presentation.close()
        finally:
            if self._signals is not None:
                restore_ovxr_shutdown_handlers(self._signals.previous_handlers)
                self._signals = None
