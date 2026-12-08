# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Publish Newton state through Isaac Lab's scene-data interface."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import warp as wp
from newton import Model, State

from isaaclab.scene_data import SceneDataBackend, SceneDataFormat

if TYPE_CHECKING:
    from .newton_manager import NewtonManager


class NewtonSceneDataBackend(SceneDataBackend):
    """Scene data backend that reads rigid body transforms from Newton's simulation state.

    The backend reads ``body_q`` (an array of :class:`wp.transformf`) from Newton's current state and exposes it as
    :class:`SceneDataFormat.Transform`. Body paths come from the model's ``body_label`` attribute.
    """

    def __init__(self, manager: NewtonManager):
        """Initialize the scene data backend.

        Args:
            manager: Newton manager whose backend state to publish; the backend changes on every hard reset.
        """
        self._manager = manager
        self._transforms = SceneDataFormat.Transform()
        self.transforms_timestamp = 0
        self.geometry_timestamp = 0
        self._geometry_batches = []

    def initialize_geometry(
        self,
        geometry_batches: list,
        cable_bindings: dict[str, tuple[list[int], bool]],
        cable_scales: dict[int, wp.vec3] | None = None,
    ) -> None:
        """Bind imported geometry paths to native particle ranges and capsule endpoints.

        Args:
            geometry_batches: Deformable and particle geometry recorded by replication.
            cable_bindings: Native capsule shape indices and closed topology of each cable.
            cable_scales: Authored capsule scales when collision provisioning changes their geometry.
        """
        self._geometry_batches = list(geometry_batches)
        endpoints, ranges = [], {}
        offset = 0
        for path, (shapes, closed) in cable_bindings.items():
            # Vertex i averages the end of capsule i - 1 and the start of capsule i.
            ids = np.asarray(shapes, dtype=np.int32)
            rows = np.column_stack((np.roll(ids, 1), np.ones_like(ids), ids, -np.ones_like(ids)))
            if not closed:
                # Open ends use the outer endpoint of the first and last capsule.
                rows[0, :2] = ids[0], -1
                rows = np.vstack((rows, (ids[-1], 1, ids[-1], 1)))
            endpoints.append(rows)
            ranges[path] = (offset, len(rows))
            offset += len(rows)
        if endpoints:
            model = self.model
            source = SceneDataFormat.CapsuleEndpoints()
            source.transforms = self._manager.backend.state_0.body_q
            source.shape_body = model.shape_body
            source.shape_transform = model.shape_transform
            if cable_scales:
                scales = model.shape_scale.numpy()
                for index, scale in cable_scales.items():
                    scales[index] = tuple(scale)
                source.shape_scale = wp.array(scales, dtype=wp.vec3f, device=model.device)
            else:
                source.shape_scale = model.shape_scale
            source.endpoints = wp.array(np.concatenate(endpoints), dtype=wp.vec4i, device=model.device)
            self._geometry_batches.append((source, ranges))

    @property
    def native_geometry_formats(self) -> tuple[type, ...]:
        return (SceneDataFormat.Points, SceneDataFormat.WeightedPoints, SceneDataFormat.CapsuleEndpoints)

    def get_geometry_batches(self, output_format=SceneDataFormat.Points):
        """Publish native arrays; SDP derives cable endpoints and applies destination layouts."""
        state = self.state
        for source, _ in self._geometry_batches:
            attribute = "transforms" if source._cls is SceneDataFormat.CapsuleEndpoints else "points"
            data = state.particle_q if attribute == "points" else state.body_q
            if getattr(source, attribute) is not data:
                setattr(source, attribute, data)
                self.geometry_timestamp += 1
        return self._geometry_batches

    @property
    def transforms(self) -> SceneDataFormat.Transform:
        """Publish the authoritative native pointer, including solver state-buffer swaps."""
        transforms = self.state.body_q
        if self._transforms.transforms is not transforms:
            self._transforms.transforms = transforms
            self.transforms_timestamp += 1
        return self._transforms

    @property
    def transform_count(self) -> int:
        """Return the number of rigid body transforms in the Newton sim."""
        return self.model.body_count

    @property
    def transform_paths(self) -> list[str]:
        """Return the prim paths for each rigid body transform."""
        if self.model.body_label is not None:
            return list(self.model.body_label)
        return []

    @property
    def model(self) -> Model | None:
        backend = self._manager.backend
        return None if backend is None else backend.model

    @property
    def state(self) -> State | None:
        """Return native physics state, consistent with authored state, without entering the rendering path."""
        manager = self._manager
        backend = manager.backend
        if backend is None:
            return None
        if backend.transforms_may_change_on_graph_replay:
            # Raw external graph replays bypass Python invalidation, so these reads must stay conservative.
            self.transforms_timestamp += 1
            self.geometry_timestamp += 1
        if backend.solver is not None:
            # Recording a graph must leave pending FK/reset work for the next eager read.
            if backend.device.is_capturing:
                backend.notify_model_changes()
            else:
                manager.forward()
        return backend.state_0
