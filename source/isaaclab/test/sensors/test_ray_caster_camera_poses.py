# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for masked world-pose updates on :class:`BaseRayCasterCamera`."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from pxr import Usd, UsdGeom

from isaaclab.sensors.ray_caster.base_ray_caster_camera import BaseRayCasterCamera
from isaaclab.test.utils.devices import test_devices

pytestmark = pytest.mark.unit

wp.init()


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize(
    ("env_ids", "selected"),
    [
        (slice(1, 3), [1, 2]),
        (slice(0, 4, 2), [0, 2]),
        (slice(3, 0, -1), [3, 2, 1]),
        (slice(-2, None), [2, 3]),
        (slice(0, 0), []),
        ([], []),
        (np.array([1, 2]), [1, 2]),
        (slice(None), [0, 1, 2, 3]),
        (None, [0, 1, 2, 3]),
    ],
)
def test_set_world_poses_respects_partial_slices(
    device: str, env_ids: Sequence[int] | slice | np.ndarray | None, selected: list[int]
) -> None:
    """Partial slices and index arrays must update only the selected cameras and preserve all others."""
    num_envs = 4
    camera = _make_camera(num_envs=num_envs, device=device)
    initial_pos = wp.to_torch(camera._data.pos_w.warp).clone()
    initial_quat = wp.to_torch(camera._data.quat_w_world.warp).clone()

    count = num_envs if env_ids is None or (isinstance(env_ids, slice) and env_ids == slice(None)) else len(selected)
    new_positions = torch.tensor([[10.0 + i, -1.0, 2.0] for i in range(count)], dtype=torch.float32, device=device)
    # Distinct non-identity rotations so ignored orientation writes cannot pass silently.
    new_orientations = torch.tensor(
        [[0.0, 0.0, 0.70710678 if i % 2 == 0 else -0.70710678, 0.70710678] for i in range(count)],
        dtype=torch.float32,
        device=device,
    )

    camera.set_world_poses(positions=new_positions, orientations=new_orientations, env_ids=env_ids, convention="world")
    wp.synchronize_device(device)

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


@pytest.mark.parametrize("device", test_devices())
def test_set_world_poses_accepts_warp_selector_and_broadcast_slice(device: str) -> None:
    """Compatible int32 Warp selectors and broadcast partial slices must leave unselected cameras untouched."""
    num_envs = 4
    camera = _make_camera(num_envs=num_envs, device=device)
    initial_pos = wp.to_torch(camera._data.pos_w.warp).clone()

    warp_ids = wp.array([1, 3], dtype=wp.int32, device=device)
    warp_positions = torch.tensor([[5.0, 1.0, 0.5], [6.0, 2.0, 1.0]], dtype=torch.float32, device=device)
    camera.set_world_poses(positions=warp_positions, env_ids=warp_ids, convention="world")
    wp.synchronize_device(device)

    updated_pos = wp.to_torch(camera._data.pos_w.warp)
    torch.testing.assert_close(updated_pos[0], initial_pos[0])
    torch.testing.assert_close(updated_pos[1], warp_positions[0])
    torch.testing.assert_close(updated_pos[2], initial_pos[2])
    torch.testing.assert_close(updated_pos[3], warp_positions[1])

    single_pos = torch.tensor([[9.0, 1.0, 3.0]], dtype=torch.float32, device=device)
    camera.set_world_poses(positions=single_pos, env_ids=slice(1, 3), convention="world")
    wp.synchronize_device(device)

    updated_pos = wp.to_torch(camera._data.pos_w.warp)
    torch.testing.assert_close(updated_pos[0], initial_pos[0])
    torch.testing.assert_close(updated_pos[1], single_pos[0])
    torch.testing.assert_close(updated_pos[2], single_pos[0])
    torch.testing.assert_close(updated_pos[3], warp_positions[1])


@pytest.mark.parametrize("device", test_devices())
def test_set_world_poses_from_view_respects_partial_slice(device: str) -> None:
    """set_world_poses_from_view must accept a partial slice matching compact eye/target arrays."""
    num_envs = 4
    camera = _make_camera(num_envs=num_envs, device=device)
    initial_pos = wp.to_torch(camera._data.pos_w.warp).clone()

    eyes = torch.tensor([[5.0, 2.0, 1.0], [6.0, 3.0, 1.5]], dtype=torch.float32, device=device)
    targets = torch.tensor([[5.0, 2.0, 0.0], [7.0, 3.0, 1.5]], dtype=torch.float32, device=device)
    camera.set_world_poses_from_view(eyes=eyes, targets=targets, env_ids=slice(1, 3))
    wp.synchronize_device(device)

    updated_pos = wp.to_torch(camera._data.pos_w.warp)
    torch.testing.assert_close(updated_pos[0], initial_pos[0])
    torch.testing.assert_close(updated_pos[1], eyes[0])
    torch.testing.assert_close(updated_pos[2], eyes[1])
    torch.testing.assert_close(updated_pos[3], initial_pos[3])
    assert np.isfinite(updated_pos.cpu().numpy()).all()


class _DummyRayCasterCamera(BaseRayCasterCamera):
    """Minimal concrete subclass bypassing simulation initialization to test :meth:`set_world_poses`."""

    def _initialize_impl(self) -> None:
        pass

    def _update_buffers_impl(self, env_mask: wp.array) -> None:
        pass

    def _create_buffers(self) -> None:
        pass

    def _get_view_transforms_wp(self) -> wp.array:
        return self._view_transforms_wp


def _make_camera(num_envs: int = 4, device: str = "cpu") -> BaseRayCasterCamera:
    camera = object.__new__(_DummyRayCasterCamera)
    camera._device = device
    camera._num_envs = num_envs
    camera.num_rays = 1
    camera.cfg = SimpleNamespace(
        offset=SimpleNamespace(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world")
    )
    camera.stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(camera.stage, UsdGeom.Tokens.z)
    camera._ALL_ENV_MASK = wp.ones(num_envs, dtype=wp.bool, device=device)
    camera._reset_mask = wp.zeros(num_envs, dtype=wp.bool, device=device)
    camera._view_transforms_wp = wp.array(
        [wp.transformf((float(i), 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)) for i in range(num_envs)],
        dtype=wp.transformf,
        device=device,
    )
    camera._create_offset_buffers(num_envs)
    camera._data = SimpleNamespace(
        pos_w=SimpleNamespace(warp=wp.zeros(num_envs, dtype=wp.vec3f, device=device)),
        quat_w_world=SimpleNamespace(warp=wp.zeros(num_envs, dtype=wp.quatf, device=device)),
    )
    camera._ray_starts_w = wp.zeros((num_envs, 1), dtype=wp.vec3f, device=device)
    camera._ray_directions_w = wp.array([[wp.vec3f(0.0, 0.0, 1.0)]] * num_envs, dtype=wp.vec3f, device=device)
    camera._ray_starts_local = wp.zeros((num_envs, 1), dtype=wp.vec3f, device=device)
    camera._ray_directions_local = wp.array([[wp.vec3f(0.0, 0.0, 1.0)]] * num_envs, dtype=wp.vec3f, device=device)
    camera.ray_starts = SimpleNamespace(warp=camera._ray_starts_local)
    camera.ray_directions = SimpleNamespace(warp=camera._ray_directions_local)
    camera._update_ray_infos(camera._ALL_ENV_MASK)
    return camera
