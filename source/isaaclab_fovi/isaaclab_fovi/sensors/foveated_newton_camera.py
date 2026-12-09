# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton foveated camera: Newton's Warp renderer casts one ray per retinal sample."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

import torch
import warp as wp

from isaaclab.utils.warp import ProxyArray

from .foveated_camera import OPENGL_TO_ROS_AXES, FoveatedCamera
from .native_grid import (
    allocate_outputs,
    copy_grid_outputs,
    copy_updated_rows,
    grid_output_shape,
    grid_sample_indices,
    mask_grid_samples,
    proxy_outputs,
)
from .pooling import build_pooler

if TYPE_CHECKING:
    from isaaclab_newton.renderers import NewtonWarpRenderer

    from .foveated_camera_cfg import FoveatedCameraCfg

logger = logging.getLogger(__name__)


def explicit_rays(directions: torch.Tensor, height: int, width: int) -> wp.array:
    """Newton's ray array, shape (height, width, 1, 2): a zero origin and a unit direction per ray, shared by every
    camera.

    Args:
        directions: Unit ray directions in the OpenGL camera frame, in sample order, shape (N, 3).
        height: Rendered rows.
        width: Rendered columns; ``height * width`` must cover the N rays. Padding repeats the last ray.
    """
    if directions.ndim != 2 or directions.shape[1] != 3:
        raise ValueError(f"Ray directions must have shape (N, 3), got {tuple(directions.shape)}.")
    if height * width < len(directions):
        raise ValueError(f"A {height}x{width} render cannot hold {len(directions)} rays.")
    index = torch.arange(height * width, device=directions.device).clamp_max(len(directions) - 1)
    rays = directions.new_zeros(height, width, 1, 2, 3, dtype=torch.float32)
    rays[..., 1, :] = directions.float()[index].reshape(height, width, 1, 3)
    # The Warp view keeps the tensor alive.
    return wp.from_torch(rays, dtype=wp.vec3f)


class FoveatedNewtonCamera(FoveatedCamera):
    """Newton camera that renders with foveated (CMF-distributed) rays.

    Instead of a uniform pixel grid, this sensor shoots *N* rays whose
    directions are derived from :class:`fovi.sensing.coords.SamplingCoords`
    and injected into Newton's renderer, with Warp or OptiX traversal. Vector sensors publish
    ``(B, N, 1, C)``; native grid sensors publish upright ``(B, H, W, C)``.

    The samples cover the retinal window of the physical camera; the gaze turns the rendered camera pose.
    """

    cfg: FoveatedCameraCfg
    _renderer: NewtonWarpRenderer

    _renders_switchable_rays: ClassVar[bool] = True

    def __init__(self, cfg: FoveatedCameraCfg):
        super().__init__(cfg, turns_pose_by_gaze=True)

    def _render_rays(self, rays: torch.Tensor) -> wp.array:
        return explicit_rays(rays * rays.new_tensor(OPENGL_TO_ROS_AXES), self.cfg.height, self.cfg.width)

    def _write_render_rays(self, render_rays: wp.array) -> None:
        # TODO: Migrate this Newton-specific ray update to a path-based attribute write
        # once the renderer supports writing the camera ray field.
        self._renderer.set_camera_rays(self._render_data, render_rays)

    def _initialize_impl(self):
        # The pooler's KNN tensors are plain attributes that nn.Module.to() does not move, so the coordinates start on
        # the CPU and the pooler is built on the sensor device after the parent initializes.
        self._prepare_sampling()
        logger.info(
            "FoveatedNewtonCamera: %d samples (%d rendered), style=%s, cmf_a=%.4g deg, field of view=%.1f deg",
            self._num_valid_samples,
            self._num_ray_samples,
            self.cfg.foveated_style,
            self._sampling_coords.cmf_a,
            self._sampling_coords.fov,
        )

        # The parent allocates render buffers for the rendered rays: the high-resolution ones when pooling.
        self.cfg.height, self.cfg.width = grid_output_shape(self._ray_coords)
        renderer = self.cfg.renderer_cfg
        if renderer.render_order == "tiled":
            tile_width = renderer.tile_rendering_width
            tile_height = renderer.tile_rendering_height
            if tile_width <= 0 or tile_height <= 0:
                raise ValueError("Newton render tile dimensions must be positive.")
            # A native grid renders at its own size: Newton's tiled kernel skips pixels past a partial tile.
            if not self._native_grid:
                # Pack consecutive vector rays into complete tiles. Padding is
                # private renderer storage and never enters masking or pooling.
                self.cfg.width = tile_width
                self.cfg.height = (
                    (self._num_ray_samples + tile_width * tile_height - 1) // (tile_width * tile_height) * tile_height
                )

        super()._initialize_impl()

        self._initialize_sampling()
        self._pooler, pool_k = build_pooler(
            self.cfg, self._sampling_coords, self._sampling_coords_highres, device=str(self._device)
        )

        # The gaze geometry's rendered rays, in canonical sample order and rolled by image_rotation_deg, back in the
        # OpenGL frame Newton traces.
        self._write_render_rays(self._render_rays(self._gaze_rays))
        render_samples = self.cfg.height * self.cfg.width
        self._render_mask = None
        if self._renderer.supports_camera_pixel_mask:
            footprint = self._ray_coords.valid_mask
            if self.cfg.mask_to_sensor_fov or len(footprint) < render_samples or not bool(footprint.all()):
                shape = (self._view.count, self.cfg.height, self.cfg.width)
                if self.cfg.mask_to_sensor_fov:
                    self._render_footprint = wp.from_torch(footprint.contiguous())
                    mask = wp.zeros(shape, dtype=wp.bool, device=self._device)
                else:
                    # Without physical-lens masking, only the fixed footprint and any tile padding are culled.
                    padded = torch.zeros(render_samples, dtype=torch.bool, device=footprint.device)
                    padded[: len(footprint)] = footprint
                    mask = wp.from_torch(padded.reshape(1, self.cfg.height, self.cfg.width).repeat(shape[0], 1, 1))
                self._renderer.set_camera_pixel_mask(self._render_data, mask)
                self._render_mask = mask.reshape((shape[0], render_samples))
        # Renderer buffers remain whole tiles; zero-copy canonical views hide
        # trailing padding and preserve every output's dtype and sample order.
        # Keep the backing buffers alive for the renderer's non-owning views.
        self._render_output = dict(self._data.output)
        self._flat_render_output = {}
        for name, value in self._render_output.items():
            tensor = value.torch
            flat = tensor.view(tensor.shape[0], render_samples, 1, tensor.shape[-1])
            self._flat_render_output[name] = ProxyArray(wp.from_torch(flat[:, : self._num_ray_samples]))
        source = self._flat_render_output
        if self._pooler is not None:
            self._pooled_output = allocate_outputs(source, self._num_valid_samples, 1)
            self._prepare_segmentation_pooling(source)
            dtypes = {name: str(buf.dtype).removeprefix("torch.") for name, buf in source.items()}
            logger.info(
                "FoveatedNewtonCamera: %s pooling (mode=%s k=%s sample_cortex=%s N_hi=%d -> N_lo=%d) outputs=%s",
                type(self._pooler).__name__,
                self.cfg.pool_mode,
                pool_k,
                self.cfg.pool_sample_cortex,
                self._num_ray_samples,
                self._num_valid_samples,
                dtypes,
            )
            source = self._pooled_output
        self._sample_output = None
        if self._pooler is None and not self._native_grid:
            # Newton redraws every environment, so sample sets publish a copy that changes only on update.
            self._sample_output = {
                name: torch.zeros_like(value.torch)
                for name, value in self._flat_render_output.items()
                if not (name == "rgb" and "rgba" in self._flat_render_output)
            }
            if "rgba" in self._sample_output and "rgb" in self._flat_render_output:
                self._sample_output["rgb"] = self._sample_output["rgba"][..., :3]
            source = self._sample_output
        if self._native_grid:
            self._grid_output = allocate_outputs(source, *grid_output_shape(self._sampling_coords))
            self._grid_indices = grid_sample_indices(self._sampling_coords)
            source = self._grid_output
        # The buffers the camera publishes: stable for the camera's lifetime and refilled each frame.
        self._data.output.clear()
        self._data.output.update(proxy_outputs(source))
        self._set_published_shape(self._data.output)
        if self._native_grid and self._pooler is None:
            self._prepare_grid_publish(
                {name: value.torch.squeeze(2) for name, value in self._flat_render_output.items()}
            )

    def _prepare_camera(self, env_mask: wp.array) -> None:
        super()._prepare_camera(env_mask)
        if self._render_mask is not None and self.cfg.mask_to_sensor_fov:
            self._sensor_fov_valid = self._gaze_validity(
                env_mask, footprint=self._render_footprint, render_mask=self._render_mask
            )

    def _update_buffers_impl(self, env_mask: wp.array):
        """Render, then mask and publish the updated environments, pooling high-resolution samples if enabled.

        Newton redraws every environment's render buffer, each at the pose and gaze it last received. The sensor mask,
        its visibility record and the published buffers, which the camera owns, change only for the updated
        environments.
        """
        super()._update_buffers_impl(env_mask)
        if not self._env_mask_has_any(env_mask):
            return
        visibility_ready = self._render_mask is not None and self.cfg.mask_to_sensor_fov
        if self._pooler is None:
            if self._grid_publish:
                self._publish_grid(env_mask, visibility_ready=visibility_ready)
            else:
                self._apply_sensor_fov_mask(self._flat_render_output, env_mask, visibility_ready=visibility_ready)
                for name, samples in self._sample_output.items():
                    if name == "rgb" and "rgba" in self._sample_output:
                        continue  # rgba alias
                    copy_updated_rows(self._flat_render_output[name].torch, samples, env_mask)
            return
        mask_grid_samples(self._flat_render_output, self._ray_coords)
        self._apply_sensor_fov_mask(self._flat_render_output, env_mask, visibility_ready=visibility_ready)
        for name, hi in self._flat_render_output.items():
            if name == "rgb" and "rgba" in self._flat_render_output:
                continue  # rgba alias
            # Pooling covers every environment; only the updated ones are published.
            copy_updated_rows(self._pool_output(name, hi.torch), self._pooled_output[name], env_mask)
        if self._native_grid:
            copy_grid_outputs(self._pooled_output, self._grid_output, self._grid_indices)
