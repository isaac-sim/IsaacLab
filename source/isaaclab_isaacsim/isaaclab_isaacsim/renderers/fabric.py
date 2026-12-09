# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Simulation-owned Fabric resource shared by Kit and Isaac RTX."""

from __future__ import annotations

from dataclasses import field

import numpy as np
import warp as wp

import usdrt
import usdrt.hierarchy
from pxr import Usd, UsdGeom, UsdUtils

from isaaclab.scene_data import SceneDataFormat, SceneDataProvider
from isaaclab.sim import BackendCfg
from isaaclab.utils import configclass
from isaaclab.utils.buffers import TimestampedBuffer


@wp.kernel(enable_backward=False)
def _capture_scales(
    matrices: wp.fabricarray(dtype=wp.mat44d),
    indices: wp.fabricarray(dtype=wp.int32),
    scales: wp.array(dtype=wp.vec3f),
):
    i = wp.tid()
    matrix = wp.mat44f(matrices[i])
    scales[indices[i]] = wp.vec3f(
        wp.length(wp.vec3f(matrix[0, 0], matrix[0, 1], matrix[0, 2])),
        wp.length(wp.vec3f(matrix[1, 0], matrix[1, 1], matrix[1, 2])),
        wp.length(wp.vec3f(matrix[2, 0], matrix[2, 1], matrix[2, 2])),
    )


@wp.kernel(enable_backward=False)
def _localize_points_kernel(
    points: wp.fabricarrayarray(dtype=wp.vec3f),
    counts: wp.array(dtype=wp.int32),
    linear: wp.array(dtype=wp.float32),
    translation: wp.array(dtype=wp.vec3f),
    stride: int,
):
    thread = wp.tid()
    group = thread // stride
    index = thread % stride
    if index < counts[group]:
        position = points[group][index]
        base = group * 9
        x = linear[base] * position[0] + linear[base + 1] * position[1] + linear[base + 2] * position[2]
        y = linear[base + 3] * position[0] + linear[base + 4] * position[1] + linear[base + 5] * position[2]
        z = linear[base + 6] * position[0] + linear[base + 7] * position[1] + linear[base + 8] * position[2]
        points[group][index] = wp.vec3f(
            x + translation[group][0], y + translation[group][1], z + translation[group][2]
        )


class FabricBackend:
    """Own one stage's native Fabric handles and shared transform/geometry bindings.

    Consumers supply the simulation's SDP explicitly. Its producer layout stays fixed for the
    binding's lifetime; it is not part of the native stage/device identity.
    """

    def __init__(self, cfg: FabricBackendCfg):
        self.device = cfg.device
        self.usd_stage = cfg.stage
        self.stage = usdrt.Usd.Stage.Attach(UsdUtils.StageCache.Get().GetId(cfg.stage).ToLongInt())
        self.hierarchy = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(
            self.stage.GetFabricId(), self.stage.GetStageIdAsStageId()
        )
        self.transforms: SceneDataFormat.FabricMatrix44 | None = None
        self._selection = self._write_selection = None
        self._mapping = self._scales = None
        self._transforms_timestamp = -1
        self._geometry_bindings = None

    def bind_transforms(self, provider: SceneDataProvider) -> None:
        """Bind the initialized simulation's rigid destinations once; native Fabric needs no conversion binding."""
        if self.transforms is not None:
            return
        if SceneDataFormat.FabricMatrix44 in provider.backend.native_transform_formats:
            self.transforms = SceneDataFormat.FabricMatrix44()
            return

        stage = self.stage
        stage.SynchronizeToFabric()
        for path in provider.backend.transform_paths:
            prim = stage.GetPrimAtPath(path)
            if prim:
                usdrt.Rt.Xformable(prim).SetWorldXformFromUsd()
            else:
                prim = stage.DefinePrim(path, "Xform")
                usdrt.Rt.Xformable(prim).CreateFabricHierarchyWorldMatrixAttr()
            prim.AddAppliedSchema("PhysicsRigidBodyAPI")
        self.hierarchy.update_world_xforms()
        for index, path in enumerate(provider.backend.transform_paths):
            prim = stage.GetPrimAtPath(path)
            prim.CreateAttribute("isaaclab:transformIndex", usdrt.Sdf.ValueTypeNames.Int, custom=True).Set(index)
            # Physics publishes absolute body poses; only visual descendants inherit them.
            self.hierarchy.set_reset_xform_stack(prim.GetPath().fabricPath, True)
        attrs = [
            (usdrt.Sdf.ValueTypeNames.Matrix4d, "omni:fabric:worldMatrix", usdrt.Usd.Access.Read),
            (usdrt.Sdf.ValueTypeNames.Int, "isaaclab:transformIndex", usdrt.Usd.Access.Read),
            (usdrt.Sdf.ValueTypeNames.Matrix4d, "omni:fabric:localMatrix", usdrt.Usd.Access.Read),
        ]
        self._selection = stage.SelectPrims(require_attrs=attrs, device=self.device)
        self._write_selection = stage.SelectPrims(
            require_attrs=[*attrs[:-1], (*attrs[-1][:2], usdrt.Usd.Access.ReadWrite)], device=self.device
        )
        self._scales = wp.empty(provider.transform_count, dtype=wp.vec3f, device=self.device)
        self.transforms = SceneDataFormat.FabricMatrix44()

    def update_transforms(self, provider: SceneDataProvider) -> None:
        """Request SDP transforms and propagate converted body matrices to visual descendants."""
        self.bind_transforms(provider)
        changed = self._selection is not None and self._selection.PrepareForReuse()
        if self._selection is not None and (changed or self.transforms.matrices is None):
            self._write_selection.PrepareForReuse()
            self._mapping = wp.fabricarray(self._selection, "isaaclab:transformIndex")
            if self.transforms.matrices is None:
                wp.launch(
                    _capture_scales,
                    dim=len(self._mapping),
                    inputs=[wp.fabricarray(self._selection, "omni:fabric:worldMatrix"), self._mapping],
                    outputs=[self._scales],
                    device=self._scales.device,
                )
            self.transforms = SceneDataFormat.FabricMatrix44()
            self.transforms.matrices = wp.fabricarray(self._write_selection, "omni:fabric:localMatrix")
        provider.get_transforms(self.transforms, self._mapping, scales=self._scales)
        timestamp = provider.backend.transforms_timestamp
        if self._selection is not None and (changed or self._transforms_timestamp != timestamp):
            self._write_selection.PrepareForReuse()
            device = self._scales.device
            wp.synchronize_stream(device)
            if not self.hierarchy.update_world_xforms_gpu(not changed and self._transforms_timestamp != -1):
                raise RuntimeError("Fabric GPU transform hierarchy update failed.")
            wp.synchronize_device(device)
        self._transforms_timestamp = timestamp

    def update_geometries(self, provider: SceneDataProvider, frame: int) -> None:
        """Request world-space visual vertices [m] directly into due Fabric destinations."""
        # The native transform request refreshes the whole Fabric stage, including geometry, unless
        # a producer wrote geometry directly and its publication has not been covered by a step yet.
        native = SceneDataFormat.FabricMatrix44 in provider.backend.native_transform_formats
        if native:
            if not provider.backend.geometry_publication_pending:
                return
            if not provider.backend.geometry_publication_available:
                # Standalone scenes declare no clone-plan geometry, so native Fabric points are their
                # only publication path. Drop the request instead of failing on missing bindings.
                provider.backend.geometry_publication_pending = False
                return
        batches = provider.backend.get_geometry_batches()
        counts = {path: count for _, ranges in batches for path, (_, count) in ranges.items()} if native else {}
        if self._geometry_bindings is None:
            # Foreign physics publishes world points and agrees with an authored world transform.
            # Native Fabric destinations store local points, so keep their transforms and localize below.
            self._bind_geometries(
                provider,
                tuple(path for _, ranges in batches for path in ranges),
                reset_transforms=not native,
            )
        timestamp = provider.backend.geometry_timestamp
        for index, binding in enumerate(self._geometry_bindings):
            selections, frequency, cached, offsets, frame_last_update = binding
            selection, write_selection = selections
            changed = selection.PrepareForReuse()
            if (
                cached.data is not None
                and not changed
                and (timestamp == cached.timestamp or frequency > 1 and frame - frame_last_update < frequency)
            ):
                continue
            write_selection.PrepareForReuse()
            output = cached.data
            if output is None or changed:
                cached.data = None  # Retry the binding too if conversion fails after the selection changes.
                indices = wp.fabricarray(selection, f"isaaclab:geometryIndex:group{index}").numpy()
                rows = {int(value): row for row, value in enumerate(indices)}
                offsets = {path: rows[row] for row, path in enumerate(offsets)}
                output = SceneDataFormat.FabricPoints()
                output.points = wp.fabricarrayarray(data=write_selection, attrib="points", dtype=wp.vec3f)
            provider.get_geometry_points(output=output, offsets=offsets)
            if native:
                self._localize_geometry(output.points, offsets, counts)
            cached.data, cached.timestamp = output, provider.backend.geometry_timestamp
            self._geometry_bindings[index] = (selections, frequency, cached, offsets, frame)
        provider.backend.geometry_publication_pending = False

    def _localize_geometry(
        self, points: wp.fabricarrayarray, offsets: dict[str, int], counts: dict[str, int]
    ) -> None:
        """Rewrite published world points [m] in each destination prim's live Fabric local frame."""
        group_count = len(offsets)
        group_counts = [0] * group_count
        linear = [0.0] * (9 * group_count)
        translation = [(0.0, 0.0, 0.0)] * group_count
        stride = 0
        for path, group in offsets.items():
            prim = self.stage.GetPrimAtPath(path)
            if not prim.HasAttribute("omni:fabric:worldMatrix"):
                # The renderer consumes this cached matrix, so compute it from the live Fabric hierarchy.
                usdrt.Rt.Xformable(prim).CreateFabricHierarchyWorldMatrixAttr()
                self.hierarchy.update_world_xforms()
            inverse = prim.GetAttribute("omni:fabric:worldMatrix").Get().GetInverse()
            # The destination applies this matrix to local points, so invert it for row vectors:
            # its upper-left 3x3 is transposed for column vectors and its fourth row is translation.
            for row in range(3):
                for column in range(3):
                    linear[9 * group + 3 * row + column] = inverse[column][row]
            translation[group] = (inverse[3][0], inverse[3][1], inverse[3][2])
            group_counts[group] = counts[path]
            stride = max(stride, counts[path])
        if stride == 0:
            return
        wp.launch(
            _localize_points_kernel,
            dim=group_count * stride,
            inputs=[
                points,
                wp.array(np.array(group_counts, dtype=np.int32), dtype=wp.int32, device=self.device),
                wp.array(np.array(linear, dtype=np.float32), dtype=wp.float32, device=self.device),
                wp.array(np.array(translation, dtype=np.float32), dtype=wp.vec3f, device=self.device),
                stride,
            ],
            device=self.device,
        )

    def _bind_geometries(
        self, provider: SceneDataProvider, paths: tuple[str, ...], *, reset_transforms: bool
    ) -> None:
        """Bind declared destinations by cadence; SDP owns all data movement."""
        groups = {}
        for path in paths:
            geometry = UsdGeom.Xformable(self.usd_stage.GetPrimAtPath(path))
            if reset_transforms:
                # Foreign physics publishes world points, so author the sink once for Kit's USD refresh.
                geometry.ClearXformOpOrder()
                geometry.SetResetXformStack(True)
            prim_type = geometry.GetPrim().GetTypeName()
            if prim_type == "Mesh":
                frequency = 1
            elif prim_type in {"BasisCurves", "Points"}:
                frequency = geometry.GetPrim().GetAttribute("isaaclab:pointsUpdateFrequency").Get() or 1
            else:
                raise TypeError(f"Unsupported Fabric point destination {path}: {prim_type}.")
            groups.setdefault(frequency, []).append(path)
        if reset_transforms:
            self.stage.SynchronizeToFabric()
        self._geometry_bindings = []
        for index, (frequency, group_paths) in enumerate(groups.items()):
            tag = f"isaaclab:geometryIndex:group{index}"
            for row, path in enumerate(group_paths):
                prim = self.stage.GetPrimAtPath(path)
                if reset_transforms:
                    usdrt.Rt.Xformable(prim).SetWorldXformFromUsd()
                prim.CreateAttribute(tag, usdrt.Sdf.ValueTypeNames.Int, custom=True).Set(row)
            attrs = [
                (usdrt.Sdf.ValueTypeNames.Point3fArray, "points", usdrt.Usd.Access.Read),
                (usdrt.Sdf.ValueTypeNames.Int, tag, usdrt.Usd.Access.Read),
            ]
            # All geometry stays on the simulation device. On a GPU, Kit RTX reads the positions
            # directly from GPU Fabric, so no copy to the CPU is needed.
            selection = self.stage.SelectPrims(require_attrs=attrs, device=self.device)
            write_selection = self.stage.SelectPrims(
                require_attrs=[(*attrs[0][:2], usdrt.Usd.Access.ReadWrite), attrs[1]], device=self.device
            )
            offsets = dict.fromkeys(group_paths, 0)
            self._geometry_bindings.append(
                ((selection, write_selection), frequency, TimestampedBuffer(), offsets, -frequency)
            )

    def close(self) -> None:
        """Release stage-bound selections and borrowed SDP buffers."""
        self.transforms = self._selection = self._write_selection = None
        self._mapping = self._scales = self.hierarchy = self.stage = None
        self._geometry_bindings = None


@configclass
class FabricBackendCfg(BackendCfg):
    """Native Fabric identity; the stage is borrowed from the active simulation."""

    class_type: type = FabricBackend
    stage: Usd.Stage = field(kw_only=True, metadata={"copy": False})
    device: str = field(kw_only=True)
