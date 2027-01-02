# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for masked world-pose updates on :class:`BaseRayCasterCamera`."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from pxr import Usd, UsdGeom

from isaaclab.sensors.ray_caster.base_multi_mesh_ray_caster_camera import BaseMultiMeshRayCasterCamera
from isaaclab.sensors.ray_caster.base_ray_caster_camera import BaseRayCasterCamera

pytestmark = pytest.mark.unit

wp.init()
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"


class _DummyRayCasterCamera(BaseRayCasterCamera):
    """Minimal concrete subclass exercising :meth:`BaseRayCasterCamera.set_world_poses` without a stage."""

    def _initialize_impl(self):
        pass

    def _update_buffers_impl(self, env_mask: wp.array):
        pass

    def _create_buffers(self):
        pass

    def _get_view_transforms_wp(self) -> wp.array:
        return self._view_transforms_wp


class _DummyMultiMeshRayCasterCamera(BaseMultiMeshRayCasterCamera):
    """Minimal concrete subclass verifying multi-mesh cameras inherit the same pose-slice semantics."""

    def _initialize_impl(self):
        pass

    def _update_buffers_impl(self, env_mask: wp.array):
        pass

    def _create_buffers(self):
        pass

    def _get_view_transforms_wp(self) -> wp.array:
        return self._view_transforms_wp


def _make_camera(camera_cls: type[BaseRayCasterCamera], num_envs: int = 4) -> BaseRayCasterCamera:
    camera = object.__new__(camera_cls)
    camera._device = DEVICE
    camera._num_envs = num_envs
    camera.num_rays = 1
    camera.cfg = SimpleNamespace(
        offset=SimpleNamespace(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world")
    )
    camera.stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(camera.stage, UsdGeom.Tokens.z)
    camera._ALL_ENV_MASK = wp.ones(num_envs, dtype=wp.bool, device=DEVICE)
    camera._reset_mask = wp.zeros(num_envs, dtype=wp.bool, device=DEVICE)
    camera._view_transforms_wp = wp.array(
        [wp.transformf((float(i), 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)) for i in range(num_envs)],
        dtype=wp.transformf,
        device=DEVICE,
    )
    camera._create_offset_buffers(num_envs)
    camera._data = SimpleNamespace(
        pos_w=SimpleNamespace(warp=wp.zeros(num_envs, dtype=wp.vec3f, device=DEVICE)),
        quat_w_world=SimpleNamespace(warp=wp.zeros(num_envs, dtype=wp.quatf, device=DEVICE)),
    )
    camera._ray_starts_w = wp.zeros((num_envs, 1), dtype=wp.vec3f, device=DEVICE)
    camera._ray_directions_w = wp.array([[wp.vec3f(0.0, 0.0, 1.0)]] * num_envs, dtype=wp.vec3f, device=DEVICE)
    camera._ray_starts_local = wp.zeros((num_envs, 1), dtype=wp.vec3f, device=DEVICE)
    camera._ray_directions_local = wp.array([[wp.vec3f(0.0, 0.0, 1.0)]] * num_envs, dtype=wp.vec3f, device=DEVICE)
    camera.ray_starts = SimpleNamespace(warp=camera._ray_starts_local)
    camera.ray_directions = SimpleNamespace(warp=camera._ray_directions_local)
    camera.drift = SimpleNamespace(warp=wp.zeros(num_envs, dtype=wp.vec3f, device=DEVICE))
    camera.ray_cast_drift = SimpleNamespace(warp=wp.zeros(num_envs, dtype=wp.vec3f, device=DEVICE))
    all_mask = wp.ones(num_envs, dtype=wp.bool, device=DEVICE)
    camera._update_ray_infos(all_mask)
    return camera


@pytest.mark.parametrize("camera_cls", [_DummyRayCasterCamera, _DummyMultiMeshRayCasterCamera])
@pytest.mark.parametrize(
    ("env_ids", "selected"),
    [
        (slice(1, 3), [1, 2]),
        (slice(0, 4, 2), [0, 2]),
        (slice(-2, None), [2, 3]),
        (slice(0, 0), []),
        ([], []),
        (slice(None), [0, 1, 2, 3]),
        (None, [0, 1, 2, 3]),
    ],
)
def test_set_world_poses_respects_partial_slices(
    camera_cls: type[BaseRayCasterCamera], env_ids, selected: list[int]
) -> None:
    """Partial slices must update only the sliced camera environments and preserve all others."""
    num_envs = 4
    camera = _make_camera(camera_cls, num_envs=num_envs)
    initial_pos = wp.to_torch(camera._data.pos_w.warp).clone()
    initial_quat = wp.to_torch(camera._data.quat_w_world.warp).clone()

    count = num_envs if env_ids is None or env_ids == slice(None) else len(selected)
    new_positions = torch.tensor([[10.0 + i, -1.0, 2.0] for i in range(count)], dtype=torch.float32, device=DEVICE)
    new_orientations = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * count, dtype=torch.float32, device=DEVICE)

    camera.set_world_poses(positions=new_positions, orientations=new_orientations, env_ids=env_ids, convention="world")
    wp.synchronize_device(DEVICE)

    updated_pos = wp.to_torch(camera._data.pos_w.warp)
    updated_quat = wp.to_torch(camera._data.quat_w_world.warp)
    selected_set = set(selected)
    for env_idx in range(num_envs):
        if env_idx in selected_set:
            row = selected.index(env_idx)
            torch.testing.assert_close(updated_pos[env_idx], new_positions[row])
            torch.testing.assert_close(updated_quat[env_idx], new_orientations[row])
        else:
            torch.testing.assert_close(updated_pos[env_idx], initial_pos[env_idx])
            torch.testing.assert_close(updated_quat[env_idx], initial_quat[env_idx])


def test_set_world_poses_broadcast_with_partial_slice_leaves_other_envs_untouched() -> None:
    """Broadcasting a single position to a partial slice must not overwrite unselected environments."""
    camera = _make_camera(_DummyRayCasterCamera, num_envs=4)
    initial_pos = wp.to_torch(camera._data.pos_w.warp).clone()

    single_pos = torch.tensor([[9.0, 1.0, 3.0]], dtype=torch.float32, device=DEVICE)
    camera.set_world_poses(positions=single_pos, env_ids=slice(1, 3), convention="world")
    wp.synchronize_device(DEVICE)

    updated_pos = wp.to_torch(camera._data.pos_w.warp)
    torch.testing.assert_close(updated_pos[0], initial_pos[0])
    torch.testing.assert_close(updated_pos[1], single_pos[0])
    torch.testing.assert_close(updated_pos[2], single_pos[0])
    torch.testing.assert_close(updated_pos[3], initial_pos[3])


def test_set_world_poses_from_view_respects_partial_slice() -> None:
    """set_world_poses_from_view must accept a partial slice matching compact eye/target arrays."""
    camera = _make_camera(_DummyRayCasterCamera, num_envs=4)
    initial_pos = wp.to_torch(camera._data.pos_w.warp).clone()

    eyes = torch.tensor([[5.0, 2.0, 1.0], [6.0, 3.0, 1.5]], dtype=torch.float32, device=DEVICE)
    targets = torch.tensor([[5.0, 2.0, 0.0], [7.0, 3.0, 1.5]], dtype=torch.float32, device=DEVICE)
    camera.set_world_poses_from_view(eyes=eyes, targets=targets, env_ids=slice(1, 3))
    wp.synchronize_device(DEVICE)

    updated_pos = wp.to_torch(camera._data.pos_w.warp)
    torch.testing.assert_close(updated_pos[0], initial_pos[0])
    torch.testing.assert_close(updated_pos[1], eyes[0])
    torch.testing.assert_close(updated_pos[2], eyes[1])
    torch.testing.assert_close(updated_pos[3], initial_pos[3])
    assert np.isfinite(updated_pos.cpu().numpy()).all()
