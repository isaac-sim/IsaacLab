# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The rigid-body simulator backend: an interactive scene in a simulation context, as MDP2 environments built it."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from typing import Any

import warp as wp
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import Camera, CameraCfg, SensorBase
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.sim.utils import use_stage

from .mdp2_scene_data import InteractiveSceneData
from .mdp2_simulator import Capabilities


class InteractiveSceneBackend:
    """The worlds of an :class:`~isaaclab.scene.InteractiveScene`, stepped by the physics backend of a
    :class:`~isaaclab.sim.SimulationContext`: articulations, rigid objects, sensors, and cameras.

    Its :attr:`scene_data` is an :class:`~isaaclab_experimental.envs.InteractiveSceneData`, which steps, resets, and
    commits the scene; the backend adds the simulation context, the cameras, and the host work after a step.
    """

    def __init__(self, sim_cfg: SimulationCfg, scene_cfg: InteractiveSceneCfg, decimation: int):
        self.sim = SimulationContext(sim_cfg)
        try:
            self._init(scene_cfg, decimation)
        except Exception:
            self.sim.close()
            raise

    def _init(self, scene_cfg: InteractiveSceneCfg, decimation: int) -> None:
        sim = self.sim
        # Terms read sensor data in kernels, so sensors refresh every step rather than when their data is read. A
        # shallow copy keeps the entities that were added to the config as attributes, and the caller's config.
        scene_cfg = copy.copy(scene_cfg)
        scene_cfg.lazy_sensor_update = False
        scene_cfg.__dict__.update(_without_renderer_graphs(scene_cfg))
        with use_stage(sim.stage):
            self.scene = InteractiveScene(scene_cfg, sim)
        sim.register_interactive_scene(self.scene)
        with use_stage(sim.stage):
            sim.reset()
        # The cameras render once per control step, the other sensors refresh with every physics step.
        self.all_cameras = {name: sensor for name, sensor in self.scene.sensors.items() if isinstance(sensor, Camera)}
        self._decimation = decimation
        sim.backend_manager.set_decimation(decimation)
        # Newton-native actuators step all substeps in one call.
        substeps = decimation if sim.backend_manager.handles_decimation() else 1
        self.scene_data = InteractiveSceneData(self.scene, sim, self.physics_dt * decimation, decimation // substeps)
        self.scene_data.update(self.physics_dt)
        self.cameras: list[Camera] = []  # The cameras that the task reads or a video records, see observe_entities
        self._physics_steps = 0  # Physics steps since the start, for the render interval

    @property
    def num_envs(self) -> int:
        return self.scene.num_envs

    @property
    def device(self) -> str:
        return self.sim.device

    @property
    def physics_dt(self) -> float:
        return self.sim.cfg.dt

    @property
    def capabilities(self) -> Capabilities:
        scene_data = self.scene_data
        return Capabilities(
            # The physics steps in the graphs where the backend captures its step and every actuator it runs.
            step_capturable=scene_data.physics_capturable,
            reset_capturable=scene_data.reset_capturable,
            commit_capturable=scene_data.writes_capturable,
            render_capturable=scene_data.writes_capturable
            and all(self.sim.get_or_create_backend(camera.cfg.renderer_cfg).is_graphable for camera in self.cameras),
        )

    def observe_entities(self, names: set[str]) -> None:
        self.cameras = [camera for name, camera in self.all_cameras.items() if name in names]

    def simulate(self, apply_actions: Callable[[], None]) -> None:
        self.scene_data.simulate(apply_actions)

    def reset(self, mask: wp.array, keys: wp.array | None) -> None:
        """Reset the assets and sensors of the masked worlds, before the MDP's reset events. The scene draws from
        its own random generators, so it does not read ``keys``."""
        self.scene_data.reset(mask)

    def capture(self, fn: Callable[[], None]) -> wp.Graph:
        # The physics backend records the graph as it records its own step, such as on a stream of its own.
        return self.sim.backend_manager.capture(fn)

    def sync(self) -> None:
        # Eager work may change the model or the state through the assets, such as new masses, which the simulation
        # applies when it next steps on the host; replayed graphs do not, so apply them here.
        self.sim.forward()

    def end_step(self, replayed: bool) -> None:
        # The graphs replayed the physics steps, but not their host work, such as counting them.
        if replayed:
            self.sim.after_replay(self.scene_data.physics_steps)
        # Rendering runs on the host, outside the graphs, so at most once per control step, after it: when one of its
        # physics steps reaches the render interval, as in MDP1.
        before = self._physics_steps
        self._physics_steps += self._decimation
        interval = self.sim.cfg.render_interval
        if self._physics_steps // interval > before // interval:
            self.idle()

    def idle(self) -> None:
        if self.sim.needs_visualization_step:
            self.sim.step_visualization()

    def render(self) -> None:
        """Render the cameras that the task reads or a video records, in every world."""
        if not self.cameras:
            return
        step_dt = self.physics_dt * self._decimation
        if all(camera.supports_batch_update for camera in self.cameras):
            SensorBase.update_batch(self.cameras, step_dt)
            return
        for camera in self.cameras:
            camera.update(step_dt, force_recompute=True)

    def close(self) -> None:
        self.sim.stop()
        self.scene.close()
        del self.scene_data, self.scene
        self.sim.close()


def _without_renderer_graphs(scene_cfg: Any) -> dict[str, CameraCfg]:
    """Return the scene's Newton cameras with renderers that do not capture graphs of their own.

    The step's CUDA graph already holds the renders. With several cameras, the graph that the renderer captures per
    camera goes stale once the scene allocates more memory, and renders black images.
    """
    return {
        name: dataclasses.replace(camera, renderer_cfg=dataclasses.replace(camera.renderer_cfg, use_cuda_graph=False))
        for name, camera in scene_cfg.__dict__.items()
        if isinstance(camera, CameraCfg) and isinstance(camera.renderer_cfg, NewtonWarpRendererCfg)
    }
