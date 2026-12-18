# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for a headset that presents an MDP2 task to the operator of its teleop action, on Cartpole with a stand-in
device and a stand-in headset session."""

import dataclasses
import signal
from typing import Any

import pytest

pytest.importorskip("isaaccapture.ovxr_session_manager", reason="The headset session needs Isaac Capture's OVXR")

import isaaclab_tasks_experimental  # noqa: E402, F401
import isaaclab_teleop.teleop_input  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_experimental import mdp2  # noqa: E402
from isaaclab_teleop import (  # noqa: E402
    ControlEvents,
    IsaacTeleopCfg,
    MDP2XrEnv,
    OvLibrariesXrCameraFeedCfg,
    OvLibrariesXrCfg,
    OvLibrariesXrSession,
    teleop_action,
)

from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import replace  # noqa: E402
from isaaclab.visualizers import VisualizerBackendCfg, VisualizerCfg  # noqa: E402

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")

TASK = "Isaac-Cartpole-MDP2"
RUNNING, ENGAGED = ControlEvents(), ControlEvents(is_active=True)
RESET = ControlEvents(should_reset=True, is_active=False)  # A device pauses with the reset that it asks for
CFG = IsaacTeleopCfg(pipeline_builder=lambda: None)  # The stand-in device takes the place of its pipeline
XR = OvLibrariesXrCfg()


class Session:
    """Stands in for an :class:`~isaaclab_teleop.OvLibrariesXrSession`: it creates the simulation, takes a scene
    once it turned ``busy`` offers away, which places the anchor of the device that borrows it, and logs what it is
    asked, as the device does, in ``log``."""

    def __init__(self, sim_cfg: SimulationCfg, cfg: OvLibrariesXrCfg, log: list[str]) -> None:
        self.simulation_context = SimulationContext(sim_cfg)
        self.cfg, self.log, self.busy, self.shutdown_requested = cfg, log, 0, False
        self.renderer: dict[str, Any] = {}  # What the renderer was started with
        self.physics_steps: list[int] = []  # The physics step of each scene that the session was offered
        self.target = np.eye(4, dtype=np.float32)

    def external_oxr_handles(self) -> None:
        return None

    def start_render_worker(self, env: MDP2XrEnv, **options: Any) -> bool:
        self.log.append("renderer")
        self.renderer = {"env": env, **options}
        self.anchor = options["external_anchor_state"]
        return True

    def request_render(self, scene: tuple[int, int], *, force: bool = False) -> int | None:
        self.log.append("scene!" if force else "scene")
        self.physics_steps.append(scene[1])
        if self.busy:
            self.busy -= 1
            return None
        self.anchor.placed = True
        return len(self.physics_steps)

    def report_host_timing(self, physics_step: int, physics_dt: float) -> None:
        self.log.append("frame")

    def get_target_frame_T_world(self, path: str) -> np.ndarray:
        return self.target

    def request_shutdown(self) -> None:
        self.shutdown_requested = True

    def close(self) -> None:
        self.log.append("session closed")


class Device:
    """Stands in for an :class:`~isaaclab_teleop.IsaacTeleopDevice` that borrows a headset session: each poll plays
    the next ``(action, events)`` frame, and the last one again from then on. As a device with an anchor that
    follows the scene, it cannot be polled after a reset until the session took a scene, which places the anchor."""

    session_cleanup_failed = False
    xr_render_anchor_path = "/World/XRAnchor"
    target_frame_prim_path = "/World/envs/env_0/Robot"
    required_openxr_extensions = ("XR_EXT_hand_tracking",)

    def __init__(self, frames: list[tuple[torch.Tensor | None, ControlEvents]], log: list[str]) -> None:
        self.frames, self.polls, self.log = frames, 0, log
        self.targets: list[np.ndarray | None] = []  # The frame that each poll's targets were relative to
        self.last_control_events = RUNNING
        self.placed = False  # Whether the anchor has a pose of the scene since the last reset

    @property
    def external_anchor_state(self) -> "Device":
        return self

    def __enter__(self) -> None:
        self.log.append("device entered")

    def __exit__(self, *exc) -> None:
        self.log.append("device exited")

    def request_start(self) -> None:
        self.log.append("start")

    def notify_reset(self) -> None:
        self.log.append("notify_reset")
        self.placed = False

    def reset(self) -> None:
        self.log.append("reset")
        self.placed = False

    def advance(self, target_T_world: np.ndarray | None = None) -> torch.Tensor | None:
        if not self.placed:
            raise RuntimeError("The anchor has no pose of the scene since the reset.")
        self.log.append("poll")
        self.targets.append(target_T_world)
        action, self.last_control_events = self.frames[min(self.polls, len(self.frames) - 1)]
        self.polls += 1
        return action


def cartpole_cfg(teleop: mdp2.Action | None, num_envs: int = 1) -> Any:
    """Return Cartpole's config, with ``teleop`` as one more action of its task if given."""
    env_cfg, _ = resolve_task_config(TASK, None, overrides=["physics=newton_mjwarp"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = num_envs
    if teleop is not None:
        env_cfg.task = replace(env_cfg.task, actions={**env_cfg.task.actions, "teleop": teleop})
    return env_cfg


def frame(*values: float) -> torch.Tensor:
    """Return a device action of these values."""
    return torch.tensor(values, device="cuda:0")


def test_headset_presents_the_task_that_its_operator_steps(monkeypatch):
    """The environment is built on the simulation of the headset session, which the device borrows. The session's
    renderer starts once the device's session is open, and the operator starts from the headset. The session is
    shown every step once, when it ends, and is offered the scene while the step waits. After a reset, the
    operator's input is read only once the session took the new scene. The program ends where a step starts after
    an interrupt, which asks the session to shut down, and the session closes after the device."""
    log, sessions, options = [], [], {}
    device = Device([(None, RUNNING), (frame(0.5), ENGAGED), (None, RESET), (frame(0.25), ENGAGED)], log)
    monkeypatch.setattr(
        isaaclab_teleop.teleop_input, "create_isaac_teleop_device", lambda cfg, **given: options.update(given) or device
    )
    monkeypatch.setattr(
        OvLibrariesXrSession, "prepare", lambda sim_cfg, cfg: sessions.append(Session(sim_cfg, cfg, log)) or sessions[0]
    )
    interrupt = signal.getsignal(signal.SIGINT)
    env = MDP2XrEnv(cartpole_cfg(teleop_action(CFG, {"cart": mdp2.actions.joint_effort}, xr=XR)))
    try:
        session = sessions[0]
        assert env.sim is session.simulation_context and session.cfg is XR
        session.busy = 2  # The session turns the first scene away twice
        action = torch.zeros(1, 1, device=env.device)
        env.reset()
        env.step(action)
        assert options["external_oxr_handles_provider"] == session.external_oxr_handles
        assert options["cloudxr_env_file"] is None and options["auto_launch_cloudxr"] is False
        assert options["env_prim_path"] == env.scene.env_prim_paths[0]
        assert session.renderer["env"] is env
        assert session.renderer["tracking_anchor_path"] == device.xr_render_anchor_path
        assert session.renderer["required_openxr_extensions"] == device.required_openxr_extensions
        # The device is told of the episode's start, and is polled once the session took the first scene, which
        # places its anchor, then until the operator starts.
        waited = ["notify_reset", "scene!", "scene!", "scene!", "poll", "scene", "poll"]
        assert log == ["device entered", "renderer", *waited, "scene", "frame"]
        assert all(target is session.target for target in device.targets)
        assert session.physics_steps[-1] > session.physics_steps[-2]  # The scene that the step left
        assert (env.state.actions.torch == 0.5).all()

        del log[:]
        env.step(action)  # The operator asks for a reset: the step runs with the last action
        env.step(action)  # The worlds reset where this step starts
        # The scene that a step left is shown once, when the step ends, and not again where the next one starts.
        assert log == ["poll", "scene", "frame", "reset", "notify_reset", "scene!", "poll", "scene", "frame"]
        assert (env.state.actions.torch == 0.25).all() and env.episode_length_buf.tolist() == [1]

        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        assert session.shutdown_requested
        with pytest.raises(SystemExit):
            env.step(action)
    finally:
        env.close()
    assert log[-2:] == ["device exited", "session closed"]
    assert signal.getsignal(signal.SIGINT) is interrupt


def test_headset_needs_its_environment_with_one_world_and_no_visualizers():
    """A task without a teleop action that has a headset, with more worlds than one, or with a visualizer is refused
    before its simulation is created, and an action with a headset does not start in another environment. A
    headset that shows camera feeds is refused, as its session needs sensors that the task does not update every
    step."""
    feed = OvLibrariesXrCameraFeedCfg(name="wrist", camera_cfg=object())
    with pytest.raises(ValueError, match="camera feeds"):
        teleop_action(CFG, {}, xr=OvLibrariesXrCfg(camera_feeds=(feed,)))
    teleop = teleop_action(CFG, {"cart": mdp2.actions.joint_effort}, xr=XR)
    with pytest.raises(ValueError, match="one teleop action with 'xr'"):
        MDP2XrEnv(cartpole_cfg(teleop_action(CFG, {"cart": mdp2.actions.joint_effort})))
    with pytest.raises(ValueError, match="one world"):
        MDP2XrEnv(cartpole_cfg(teleop, num_envs=2))
    nested = cartpole_cfg(teleop, num_envs=2)
    nested.task = mdp2.compose(cartpole=nested.task)
    with pytest.raises(ValueError, match="one world"):  # The headset of an action of a subtask is found as well
        MDP2XrEnv(nested)
    declared = cartpole_cfg(teleop, num_envs=2)
    uses = [
        (name, Any, dataclasses.field(default_factory=lambda use=use: use))
        for name, use in declared.task.actions.items()
    ]
    declared.task = replace(declared.task, actions=dataclasses.make_dataclass("Actions", uses)())
    with pytest.raises(ValueError, match="one world"):  # And that of a task that declares its actions in a class
        MDP2XrEnv(declared)
    env_cfg = cartpole_cfg(teleop)
    env_cfg.sim.visualizer_cfgs = VisualizerCfg(backend=VisualizerBackendCfg())
    with pytest.raises(ValueError, match="remove the visualizers"):
        MDP2XrEnv(env_cfg)
    assert SimulationContext.instance() is None
    with pytest.raises(RuntimeError, match="MDP2XrEnv"):
        teleop.term.start()
