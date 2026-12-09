# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Renderer that copies camera images another component wrote into the simulation's OVStage."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import ovstage
import torch

from isaaclab.renderers import BaseRenderer, RenderBufferKind, RenderBufferSpec

from ..stage import OvstageBackend, OvstageBackendCfg

if TYPE_CHECKING:
    from isaaclab.renderers import CameraRenderSpec
    from isaaclab.sensors.camera.camera_data import CameraData
    from isaaclab.sim import SimulationContext

    from .ovstage_image_renderer_cfg import OvstageImageRendererCfg


@dataclass
class _RenderData:
    """Per-camera binding to its prims' image attribute."""

    scene: OvstageBackend
    query: ovstage.Query
    placement: ovstage.Placement | None
    """Device the read places the images on, or ``None`` for the host."""
    resources: contextlib.ExitStack
    """Releases the query and its path list."""
    outputs: dict[str, torch.Tensor] = field(default_factory=dict)
    seen: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


class OvstageImageRenderer(BaseRenderer):
    """Copy RGB images that another component wrote into the simulation's OVStage into cameras; render nothing.

    The producer, for example a learned world model, creates the simulation stage with
    ``sim.get_or_create_backend(OvstageBackendCfg())`` before the cameras initialize. Each step it writes every
    environment's image to that environment's camera prim as :attr:`~.OvstageImageRendererCfg.attribute`, a ``uint8``
    array of ``height * width * 3`` row-major RGB values, at the stage's ordinal, and seals it with
    :meth:`~isaaclab_ov.stage.OvstageBackend.commit` before the cameras update. A camera copies the latest sealed image
    of each environment; an environment without one keeps its previous image, also across a reset, so the producer
    writes the first image of a new episode before the cameras update.
    """

    cfg: OvstageImageRendererCfg

    def __init__(self, cfg: OvstageImageRendererCfg, *, sim: SimulationContext):
        super().__init__(cfg, sim=sim)
        self._camera_render_data: dict[str, _RenderData] = {}

    def supported_output_types(self) -> dict[RenderBufferKind, RenderBufferSpec]:
        return self.cfg.supported_output_types()

    def prepare_stage(self, stage: Any, num_envs: int) -> None:
        pass

    def create_render_data(self, spec: CameraRenderSpec, *, data_path: str) -> None:
        """Bind the camera's prims, one per view, to their image attribute in the simulation stage.

        Raises:
            FileExistsError: If the path is already registered on this renderer.
            RuntimeError: If no component has created the simulation stage.
            ValueError: If the camera does not have one prim per view.
        """
        if data_path in self._camera_render_data:
            raise FileExistsError(f"Capture data path {data_path!r} already exists.")
        scene = next((s for s in self._sim.get_backends(OvstageBackendCfg) if s.cfg.scene_key is None), None)
        if scene is None:
            raise RuntimeError(
                "OvstageImageRenderer reads images from the simulation's OVStage, but nothing has created it; the"
                " producer of the images creates it with sim.get_or_create_backend(OvstageBackendCfg()) before the"
                " cameras initialize."
            )
        if len(spec.camera_prim_paths) != spec.view_count:
            raise ValueError(
                "OvstageImageRenderer reads one image per camera view, but the camera has"
                f" {len(spec.camera_prim_paths)} prims for {spec.view_count} views."
            )
        device = torch.device(spec.device)
        if self.cfg.chunk_length < 1:
            raise ValueError("chunk_length must be positive.")
        if self.cfg.provides_frame_history and spec.cfg.frame_history_length != self.cfg.chunk_length:
            raise ValueError("A chunk camera's frame_history_length must equal chunk_length.")
        if self.cfg.provides_frame_history and not set(spec.cfg.data_types) <= set(
            self.cfg.attributes or {"rgb": self.cfg.attribute}
        ):
            raise ValueError("A chunk camera needs an attribute binding for every requested history output.")
        placement = None
        if device.type == "cuda":
            index = torch.cuda.current_device() if device.index is None else device.index
            placement = ovstage.Placement(device_type=ovstage.DLDeviceType.kDLCUDA, device_id=index)
        resources = contextlib.ExitStack()
        render_data = _RenderData(
            scene=scene,
            query=resources.enter_context(scene.query(spec.camera_prim_paths)),
            placement=placement,
            resources=resources,
        )
        # The stage releases its borrowers before itself; cleanup may come later and finds nothing left to release.
        scene.resources.callback(resources.close)
        self._camera_render_data[data_path] = render_data

    def set_outputs(self, render_data: str, output_data: dict[str, Any]) -> None:
        """Keep the camera's RGB output and make its alpha opaque."""
        data = self._camera_render_data[render_data]
        # RGB is a view of the RGBA buffer and only RGB is written, so alpha is set once.
        if "rgba" in output_data:
            output_data["rgba"].torch[..., 3] = 255
        attributes = self.cfg.attributes or {"rgb": self.cfg.attribute}
        data.outputs = {name: output_data[name].torch for name in attributes if name in output_data}
        if not data.outputs:
            raise ValueError("The camera requested none of the bound stage outputs.")

    def update_transforms(self) -> None:
        pass

    def update_geometries(self) -> None:
        pass

    def update_camera(self, render_data: str, positions: Any, orientations: Any, intrinsics: Any) -> None:
        pass

    def render(self, render_data: str) -> None:
        pass

    def read_output(self, render_data: str, camera_data: CameraData) -> None:
        """Copy the latest sealed image of each environment that has one into the camera's RGB output.

        Raises:
            ValueError: If an image is not ``uint8`` or does not have the camera's size; the camera then keeps its
                previous images.
        """
        data = self._camera_render_data[render_data]
        stage = data.scene.stage
        attributes = self.cfg.attributes or {"rgb": self.cfg.attribute}
        attributes = {name: attribute for name, attribute in attributes.items() if name in data.outputs}
        groups, reads = [], []
        device = next(iter(data.outputs.values())).device

        def read_attribute(attribute: str, shape: tuple[int, ...], dtype: torch.dtype) -> dict:
            read = stage.read_attributes(
                data.query,
                [data.scene.paths.intern_token(attribute)],
                ovstage.OrdinalRange.latest(data.scene.ordinal - 1),
                placement=data.placement,
            )
            reads.append(read)
            values = {}
            for group in read.groups():
                groups.append(group)
                column = group.columns[0]
                for row in range(group.prim_count):
                    value = torch.from_dlpack(column.dlpack(column.data_row_index(row)))
                    if value.dtype != dtype or value.numel() != math.prod(shape):
                        raise ValueError(
                            f"OvstageImageRenderer expects images of {shape} {dtype} values in '{attribute}'."
                        )
                    values[group.prim_index(row)] = value.reshape(shape)
            return values

        try:
            pending = []
            for name, attribute in attributes.items():
                output = data.outputs[name]
                shape = (self.cfg.chunk_length, *output.shape[1:])
                images = read_attribute(attribute, shape, output.dtype)
                metadata = None
                if self.cfg.provides_frame_history:
                    episodes = read_attribute(attribute + ":episode", (1,), torch.int64)
                    times = read_attribute(attribute + ":time_ns", (self.cfg.chunk_length,), torch.int64)
                    valid = read_attribute(attribute + ":valid", (1,), torch.bool)
                    if not images.keys() == episodes.keys() == times.keys() == valid.keys():
                        raise ValueError(
                            "Chunk images require episode, time and validity for every published environment."
                        )
                    metadata = episodes, times, valid
                pending.append((name, images, metadata))
            # Validate every attribute before copying any camera output.
            if self.cfg.provides_frame_history:
                mask = camera_data.frame_history_mask.torch
                mask.zero_()
                camera_data.info = camera_data.info or {}
                common = set.intersection(*(set(images) for _, images, _ in pending))
                coherent = {}
                first_episodes, first_times, _ = pending[0][2]
                for env in common:
                    aligned = torch.ones((), dtype=torch.bool, device=device)
                    for _, _, (episodes, times, valid) in pending:
                        aligned &= valid[env][0]
                        aligned &= episodes[env][0] == first_episodes[env][0]
                        aligned &= (times[env] == first_times[env]).all()
                    coherent[env] = aligned
            for name, images, metadata in pending:
                output = data.outputs[name]
                if metadata is None:
                    for env, chunk in images.items():
                        output[env].copy_(chunk[-1])
                    continue
                episodes, times, valid = metadata
                if name not in data.seen:
                    data.seen[name] = (
                        torch.full((len(output),), -1, dtype=torch.int64, device=device),
                        torch.full((len(output),), -1, dtype=torch.int64, device=device),
                    )
                seen_episode, seen_time = data.seen[name]
                if camera_data.info.get(name) is None:
                    camera_data.info[name] = {
                        "episode": torch.zeros(len(output), dtype=torch.int64, device=device),
                        "time_ns": torch.zeros((len(output), self.cfg.chunk_length), dtype=torch.int64, device=device),
                        "valid": torch.zeros(len(output), dtype=torch.bool, device=device),
                    }
                info = camera_data.info[name]
                for env, chunk in images.items():
                    episode, time, usable = episodes[env][0], times[env], valid[env][0]
                    usable = usable & coherent[env] if env in coherent else torch.zeros_like(usable)
                    changed = usable & (
                        (episode > seen_episode[env]) | ((episode == seen_episode[env]) & (time[-1] > seen_time[env]))
                    )
                    history = camera_data.frame_history[name].torch[env]
                    torch.where(changed, chunk, history, out=history)
                    history.masked_fill_(~usable, 0)
                    output[env].copy_(history[-1])
                    mask[env] |= changed
                    seen_episode[env] = torch.where(changed, episode, seen_episode[env])
                    seen_time[env] = torch.where(changed, time[-1], seen_time[env])
                    info["episode"][env] = episode
                    info["time_ns"][env].copy_(time)
                    info["valid"][env] = usable
        finally:
            if groups and data.placement is not None:
                # Keep group-owned placement buffers alive until all queued consumers finish, including failures.
                torch.cuda.current_stream(device).synchronize()
            for group in groups:
                stage.release_group(group)
            for read in reads:
                read.release().wait()

    def cleanup(self, render_data: str) -> None:
        data = self._camera_render_data.pop(render_data, None)
        if data is not None:
            data.resources.close()
