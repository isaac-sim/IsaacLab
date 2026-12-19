# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sharpa tactile depth quantization, patch summary features, and point-contact raycast fallback."""

from __future__ import annotations

import numpy as np
import torch
import warp as wp
from isaaclab_newton.sensors import (
    TaxelLayout,
    compute_patch_features,
    load_taxel_layout,
    pooled_pad_cell_geometry,
)

from isaaclab_assets import FlexivSharpaWaveAssets, load_flexiv_rizon4s_sharpa_wave_assets

# Piecewise-linear Sharpa tactile encoding: 100/255 levels on [0, 0.5 mm] at 5 um/level,
# then 30 um/level up to 5.15 mm (matching hardware quantization and light-touch sensitivity).
SHARPA_GRAY_BREAKPOINT: int = 100
SHARPA_GRAY_MAX: int = 255
SHARPA_BREAKPOINT_M: float = 0.0005
SHARPA_LOW_RANGE_M_PER_GRAY: float = 0.000005
SHARPA_HIGH_RANGE_M_PER_GRAY: float = 0.00003
SHARPA_SENSOR_MAX_M: float = SHARPA_BREAKPOINT_M + SHARPA_HIGH_RANGE_M_PER_GRAY * (
    SHARPA_GRAY_MAX - SHARPA_GRAY_BREAKPOINT
)
_SHARPA_GRAY_TOLERANCE: float = 1.0e-3


def sharpa_levels_from_depth(depth_m: torch.Tensor) -> torch.Tensor:
    """Encode physical pad indentation [m] to Sharpa sensor grey levels in ``[0, 1]``."""
    gray = torch.where(
        depth_m < SHARPA_BREAKPOINT_M,
        depth_m / SHARPA_LOW_RANGE_M_PER_GRAY,
        (depth_m - SHARPA_BREAKPOINT_M) / SHARPA_HIGH_RANGE_M_PER_GRAY + SHARPA_GRAY_BREAKPOINT,
    )
    return (gray + _SHARPA_GRAY_TOLERANCE).clamp(0.0, SHARPA_GRAY_MAX).floor() / SHARPA_GRAY_MAX


def depth_from_sharpa_levels(levels: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`sharpa_levels_from_depth`, returning physical indentation [m]."""
    gray = torch.round(levels * SHARPA_GRAY_MAX)
    return torch.where(
        gray < SHARPA_GRAY_BREAKPOINT,
        gray * SHARPA_LOW_RANGE_M_PER_GRAY,
        SHARPA_BREAKPOINT_M + SHARPA_HIGH_RANGE_M_PER_GRAY * (gray - SHARPA_GRAY_BREAKPOINT),
    )


@wp.kernel(enable_backward=False)
def _raycast_penetration_pool_kernel(
    pad_pos_w: wp.array2d(dtype=wp.vec3),
    pad_quat_w: wp.array2d(dtype=wp.quat),
    taxel_points: wp.array2d(dtype=wp.vec3),
    taxel_inward: wp.array2d(dtype=wp.vec3),
    taxel_cell: wp.array2d(dtype=wp.int32),
    active_nut_shape: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    shape_body: wp.array(dtype=wp.int32),
    shape_transform: wp.array(dtype=wp.transform),
    shape_scale: wp.array(dtype=wp.vec3),
    shape_source_ptr: wp.array(dtype=wp.uint64),
    max_depth_m: float,
    out_pooled_depth: wp.array3d(dtype=wp.float32),
) -> None:
    """Raycast taxels along inward pad normals into each env's active nut mesh and max-pool to ``(N, 2, H*W)``."""
    env, pad, tid = wp.tid()
    cell = taxel_cell[pad, tid]
    shape = active_nut_shape[env]
    if cell < 0 or shape < 0:
        return
    pad_to_world = wp.transform(pad_pos_w[env, pad], pad_quat_w[env, pad])
    origin = wp.transform_point(pad_to_world, taxel_points[pad, tid])
    direction = wp.transform_vector(pad_to_world, taxel_inward[pad, tid])

    shape_to_world = shape_transform[shape]
    body = shape_body[shape]
    if body >= 0:
        shape_to_world = wp.transform_multiply(body_q[body], shape_to_world)
    world_to_shape = wp.transform_inverse(shape_to_world)
    origin_local = wp.transform_point(world_to_shape, origin)
    direction_local = wp.transform_vector(world_to_shape, direction)
    scale = shape_scale[shape]
    if scale[0] != 1.0 or scale[1] != 1.0 or scale[2] != 1.0:
        inv_scale = wp.vec3(
            1.0 / scale[0] if scale[0] != 0.0 else 0.0,
            1.0 / scale[1] if scale[1] != 0.0 else 0.0,
            1.0 / scale[2] if scale[2] != 0.0 else 0.0,
        )
        origin_local = wp.cw_mul(origin_local, inv_scale)
        direction_local = wp.cw_mul(direction_local, inv_scale)
    query = wp.mesh_query_ray(shape_source_ptr[shape], origin_local, direction_local, max_depth_m, -1)
    if query.result and query.sign < 0.0 and query.t >= 0.0 and query.t < max_depth_m:
        wp.atomic_max(out_pooled_depth, env, pad, cell, query.t)


class TactileFeatureExtractor:
    """Convert thumb/index tactile depth maps into Sharpa level images and 7-D patch summaries."""

    def __init__(
        self,
        num_envs: int,
        *,
        pool_size: int,
        pad_kh: float,
        reference_search_m: float,
        use_raycast: bool,
        device: torch.device | str,
        assets: FlexivSharpaWaveAssets | None = None,
    ) -> None:
        self._num_envs = num_envs
        self._pool_size = int(pool_size)
        self._pad_kh = float(pad_kh)
        self._reference_search_m = float(reference_search_m)
        self._device = device

        resolved = assets or load_flexiv_rizon4s_sharpa_wave_assets()
        thumb_layout = load_taxel_layout(resolved.taxel_layouts_path, prefix="thumb")
        index_layout = load_taxel_layout(resolved.taxel_layouts_path, prefix="finger")
        if thumb_layout.grid_shape != index_layout.grid_shape:
            raise ValueError(
                f"Thumb and index taxel grids must have matching shapes, "
                f"got {thumb_layout.grid_shape} and {index_layout.grid_shape}."
            )
        grid_h, grid_w = thumb_layout.grid_shape
        if grid_h != grid_w or grid_h % self._pool_size != 0:
            raise ValueError(
                f"Expected square taxel grid divisible by pool_size={self._pool_size}, got {thumb_layout.grid_shape}."
            )
        self._map_hw = grid_h // self._pool_size
        th_cells, self._thumb_cell_area_m2 = pooled_pad_cell_geometry(thumb_layout, self._pool_size)
        ix_cells, self._index_cell_area_m2 = pooled_pad_cell_geometry(index_layout, self._pool_size)
        self._thumb_cell_pts = torch.tensor(th_cells, dtype=torch.float32, device=device)
        self._index_cell_pts = torch.tensor(ix_cells, dtype=torch.float32, device=device)
        self.last_depth_m = torch.zeros((num_envs, 2, self._map_hw, self._map_hw), dtype=torch.float32, device=device)

        self._use_raycast = use_raycast
        if use_raycast:
            self._init_raycast_buffers((thumb_layout, index_layout))

    def _init_raycast_buffers(self, layouts: tuple[TaxelLayout, TaxelLayout]) -> None:
        pad_data = []
        for layout in layouts:
            pts = layout.points
            inw = -layout.normals
            rows, cols = np.nonzero(layout.mask)
            cells = ((rows // self._pool_size) * self._map_hw + (cols // self._pool_size)).astype(np.int32)
            pad_data.append((pts, inw, cells))

        max_t = max(len(p[0]) for p in pad_data)
        pts_arr = np.zeros((2, max_t, 3), dtype=np.float32)
        inw_arr = np.zeros((2, max_t, 3), dtype=np.float32)
        cell_arr = np.full((2, max_t), -1, dtype=np.int32)
        for p, (pts, inw, cells) in enumerate(pad_data):
            pts_arr[p, : len(pts)], inw_arr[p, : len(pts)], cell_arr[p, : len(pts)] = pts, inw, cells

        wp_dev = wp.device_from_torch(self._device)
        self._rc_taxel_pts = wp.array(pts_arr, dtype=wp.vec3, device=wp_dev)
        self._rc_taxel_inw = wp.array(inw_arr, dtype=wp.vec3, device=wp_dev)
        self._rc_taxel_cell = wp.array(cell_arr, dtype=wp.int32, device=wp_dev)
        self._rc_num_taxels = max_t
        self._rc_out_buf = torch.zeros(
            (self._num_envs, 2, self._map_hw * self._map_hw), dtype=torch.float32, device=self._device
        )

    def eval_raycast_depth_m(
        self,
        *,
        backend,
        pad_pos_w: torch.Tensor,
        pad_quat_w: torch.Tensor,
        active_nut_shapes: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate point-contact raycast penetration depth ``(N, 2, H, W)`` [m] against active nuts."""
        if not self._use_raycast:
            raise RuntimeError("eval_raycast_depth_m requires TactileFeatureExtractor(use_raycast=True).")
        model, state = backend.model, backend.state_0
        self._rc_out_buf.zero_()
        wp.launch(
            _raycast_penetration_pool_kernel,
            dim=(self._num_envs, 2, self._rc_num_taxels),
            inputs=[
                wp.from_torch(pad_pos_w.contiguous(), dtype=wp.vec3),
                wp.from_torch(pad_quat_w.contiguous(), dtype=wp.quat),
                self._rc_taxel_pts,
                self._rc_taxel_inw,
                self._rc_taxel_cell,
                wp.from_torch(active_nut_shapes.contiguous(), dtype=wp.int32),
                state.body_q,
                model.shape_body,
                model.shape_transform,
                model.shape_scale,
                model.shape_source_ptr,
                self._reference_search_m,
                wp.from_torch(self._rc_out_buf, dtype=wp.float32),
            ],
            device=wp.device_from_torch(self._device),
        )
        return self._rc_out_buf.view(self._num_envs, 2, self._map_hw, self._map_hw)

    def encode_and_summarize(
        self, depth_maps_m: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Quantize ``(N, 2, H, W)`` depths into Sharpa levels and compute ``(thumb_patch, index_patch)`` ``(N, 7)``."""
        clean_depth = torch.nan_to_num(depth_maps_m, nan=0.0, posinf=SHARPA_SENSOR_MAX_M, neginf=0.0).clamp(min=0.0)
        self.last_depth_m.copy_(clean_depth)
        tactile_maps = sharpa_levels_from_depth(clean_depth)
        patch_levels = depth_from_sharpa_levels(tactile_maps) / SHARPA_SENSOR_MAX_M
        thumb_patch = compute_patch_features(
            patch_levels[:, 0],
            self._thumb_cell_pts,
            cell_area_m2=self._thumb_cell_area_m2,
            full_scale_m=SHARPA_SENSOR_MAX_M,
            pad_stiffness_pa_m=self._pad_kh,
        )
        index_patch = compute_patch_features(
            patch_levels[:, 1],
            self._index_cell_pts,
            cell_area_m2=self._index_cell_area_m2,
            full_scale_m=SHARPA_SENSOR_MAX_M,
            pad_stiffness_pa_m=self._pad_kh,
        )
        return tactile_maps, (thumb_patch, index_patch)
