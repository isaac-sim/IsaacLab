# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import newton
import numpy as np
import warp as wp

from isaaclab.scene_data import SceneDataFormat
from isaaclab.sensors.ray_caster.base_ray_caster import BaseRayCaster
from isaaclab.utils.warp import ProxyArray

from ...physics import NewtonBuilderCfg, newton_backend
from .newton_raycast_sensor_cfg import NewtonRaycastSensorCfg
from .newton_raycast_sensor_data import NewtonRaycastSensorData

# Remove this fallback when the minimum Warp version includes warp.tasks.
try:
    import warp.tasks as wt
except ModuleNotFoundError as exc:
    if exc.name != "warp.tasks":
        raise
    wt = None

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext


@wp.kernel(enable_backward=False)
def _resolve_bvh_hits_kernel(
    # input
    env_mask: wp.array(dtype=wp.bool),
    ray_starts_w: wp.array2d(dtype=wp.vec3f),
    ray_directions_w: wp.array2d(dtype=wp.vec3f),
    hit_dist: wp.array(dtype=wp.float32),
    hit_normal: wp.array(dtype=wp.vec3f),
    max_distance: float,
    ray_cast_drift: wp.array(dtype=wp.vec3f),
    # output
    ray_hits_w: wp.array2d(dtype=wp.vec3f),
    ray_distances: wp.array2d(dtype=wp.float32),
    ray_normals_w: wp.array2d(dtype=wp.vec3f),
):
    """Turn flat BVH query results into per-env hit points, distances, and normals.

    Misses (``hit_dist < 0``) and hits beyond ``max_distance`` are written as ``inf``.
    Launch with dim=(num_envs, num_rays).
    """
    env, ray = wp.tid()
    if not env_mask[env]:
        return
    idx = env * ray_starts_w.shape[1] + ray
    t = hit_dist[idx]
    if t >= 0.0 and t <= max_distance:
        hit = ray_starts_w[env, ray] + t * ray_directions_w[env, ray]
        ray_hits_w[env, ray] = wp.vec3f(hit[0], hit[1], hit[2] + ray_cast_drift[env][2])
        ray_distances[env, ray] = t
        ray_normals_w[env, ray] = hit_normal[idx]
    else:
        inf_vec = wp.vec3f(wp.inf, wp.inf, wp.inf)
        ray_hits_w[env, ray] = inf_vec
        ray_distances[env, ray] = wp.inf
        ray_normals_w[env, ray] = inf_vec


class NewtonRaycastSensor(BaseRayCaster):
    """Ray-cast sensor that queries the whole Newton scene through the model's shape BVH.

    Rays are cast with :func:`newton.intersect_ray` against every collision
    shape in the sensor's own world plus the global world (e.g. terrain), so
    dynamic bodies are hit without configuring target meshes. The full update
    (sensor pose, ray transform, BVH query, hit resolve) uses a sensor-owned
    CUDA graph and the registry-owned model's shared acceleration structures.
    """

    cfg: NewtonRaycastSensorCfg
    """The configuration parameters."""

    def __init__(self, cfg: NewtonRaycastSensorCfg, sim: SimulationContext):
        if cfg.max_distance <= 0.0:
            raise ValueError(f"max_distance must be positive, received {cfg.max_distance}.")
        super().__init__(cfg, sim)
        builder = self._sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=self._sim.cfg.physics))
        builder.default_bvh_cfg.shape_flags |= newton.ShapeFlags.COLLIDE_SHAPES
        self._data = NewtonRaycastSensorData()
        self._graph = None

    @property
    def data(self) -> NewtonRaycastSensorData:
        self._update_outdated_buffers()
        return self._data

    @property
    def ray_starts_w(self) -> ProxyArray:
        """World-frame ray start positions as of the last update [m].

        Shape is (N, B), dtype ``wp.vec3f``. In torch this resolves to (N, B, 3).
        """
        return self._ray_starts_w_ta

    @property
    def ray_directions_w(self) -> ProxyArray:
        """World-frame ray directions (unit vectors) as of the last update.

        Shape is (N, B), dtype ``wp.vec3f``. In torch this resolves to (N, B, 3).
        """
        return self._ray_directions_w_ta

    def _initialize_warp_meshes(self) -> None:
        # Rays are cast against the scene BVH; no warp meshes are needed.
        return

    def _initialize_impl(self) -> None:
        super()._initialize_impl()
        self.backend = self._backend_manager.backend
        self._transform_mapping = self._scene_data_provider.create_mapping(list(self.backend.model.body_label))
        ray_count = self._num_envs * self.num_rays
        self._ray_starts_w_ta = ProxyArray(self._ray_starts_w)
        self._ray_directions_w_ta = ProxyArray(self._ray_directions_w)
        # Flat views and scratch buffers for newton.intersect_ray.
        self._ray_starts_w_flat = self._ray_starts_w.reshape((ray_count,))
        self._ray_directions_w_flat = self._ray_directions_w.reshape((ray_count,))
        global_world_only = bool(getattr(self.cfg, "global_world_only", False))
        if global_world_only:
            world_ids = np.full(ray_count, -1, dtype=np.int32)
        else:
            world_ids = np.repeat(np.arange(self._num_envs, dtype=np.int32), self.num_rays)
        self._ray_worlds = wp.array(world_ids, dtype=wp.int32, device=self._device)
        self._hit_dist = wp.empty(ray_count, dtype=wp.float32, device=self._device)
        self._hit_normal = wp.empty(ray_count, dtype=wp.vec3f, device=self._device)

        self._graph = None

    def _launch_raycast(self) -> None:
        """Sensor pose + ray transform + BVH query + hit resolve (graph-capturable)."""
        self._update_ray_infos(self._is_outdated)
        self._query_scene()

    def _query_scene(self) -> None:
        newton.intersect_ray(
            self.backend.model,
            ray_origins=self._ray_starts_w_flat,
            ray_directions=self._ray_directions_w_flat,
            ray_worlds=self._ray_worlds,
            enable_global_world=not bool(getattr(self.cfg, "global_world_only", False)),
            out_dist=self._hit_dist,
            out_normal=self._hit_normal,
        )
        wp.launch(
            _resolve_bvh_hits_kernel,
            dim=(self._num_envs, self.num_rays),
            inputs=[
                self._is_outdated,
                self._ray_starts_w,
                self._ray_directions_w,
                self._hit_dist,
                self._hit_normal,
                float(self.cfg.max_distance),
                self.ray_cast_drift.warp,
            ],
            outputs=[
                self._data._ray_hits_w,
                self._data._ray_distances,
                self._data._ray_normals_w,
            ],
            device=self._device,
        )

    def _update_buffers_impl(self, env_mask: wp.array) -> None:
        # The captured graph is bound to ``_is_outdated``; mirror any other mask into it.
        if env_mask.ptr != self._is_outdated.ptr:
            wp.copy(self._is_outdated, env_mask)
        self._prepare_scene()
        backend = self.backend
        use_graph = self.cfg.use_cuda_graph and backend.device.is_cuda
        if not use_graph or backend.device.is_capturing:
            self._launch_raycast()
            return
        pointers = backend.state_pointers()
        if self._graph is None or self._graph[0] != pointers:
            graph = newton_backend.capture_graph(backend.device, self._launch_raycast)
            self._graph = pointers, graph
        wp.capture_launch(self._graph[1])

    def _prepare_scene(self) -> None:
        backend, provider = self.backend, self._scene_data_provider
        poses = SceneDataFormat.Transform()
        if provider.get_transforms(poses, mapping=self._transform_mapping, count=backend.model.body_count):
            backend.state_0.body_q = poses.transforms
        if backend.geometry_offsets:
            provider.get_geometry_points(output=backend.state_0.particle_q, offsets=backend.geometry_offsets)
        use_graph = self.cfg.use_cuda_graph and backend.device.is_cuda
        timestamp = provider.backend.transforms_timestamp + provider.backend.geometry_timestamp
        backend.refit_bvh(timestamp, use_cuda_graph=use_graph)

    @property
    def supports_batch_update(self) -> bool:
        """Allow sensors reading the same publication to share scene preparation."""
        return True

    @staticmethod
    def _update_buffers_batch_impl(sensors: Sequence[NewtonRaycastSensor]) -> None:
        """Record independent queries after the last shared scene and pose update."""
        first = sensors[0]
        backend = first.backend
        if (
            len(sensors) < 2
            or wt is None
            or not backend.device.is_capturing
            or wp.get_device() != backend.device
            or any(
                sensor.backend is not backend
                or sensor._scene_data_provider is not first._scene_data_provider
                or sensor._transform_mapping is not first._transform_mapping
                for sensor in sensors[1:]
            )
        ):
            for sensor in sensors:
                sensor._update_buffers_impl(sensor._is_outdated)
            return

        first._prepare_scene()
        # Resolving a frame view can refresh shared kinematics. Complete all
        # such updates before the queries read the BVH and write private hits.
        for sensor in sensors:
            sensor._update_ray_infos(sensor._is_outdated)
        with wt.TaskGroup(on_unsupported="sequential"):
            for sensor in sensors:
                with wt.Task():
                    sensor._query_scene()

    def _invalidate_initialize_callback(self, event) -> None:
        self._graph = None
        super()._invalidate_initialize_callback(event)


class RayCaster(NewtonRaycastSensor):
    """Default Newton ray caster backed by the live scene BVH."""
