# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import importlib
import pathlib
import tempfile
from typing import Any

import torch

from .spatialrt_camera_cfg import SpatialRTCameraCfg
from .spatialrt_camera_data import SpatialRTCameraData


def _load_spatialrt() -> Any:
    """Lazily loads the optional ``spatialrt`` package."""
    try:
        return importlib.import_module("spatialrt")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "SpatialRTCamera requires the optional 'spatialrt' package. "
            "Install it via: pip install git+https://github.com/xkqin/SpatialRT.git"
        ) from exc


class SpatialRTCamera:
    """Pure-CUDA / Metal RGB-D camera sensor backed by SpatialRT ``SplitSpace``.

    Provides a drop-in ``sensor.data.output["rgb"]`` and
    ``sensor.data.output["distance_to_image_plane"]`` interface compatible with
    Isaac Lab 3.0+ (Newton / Warp) and 2.x (PhysX) on both RTX workstations and
    RT-core-free datacenter GPUs (``A100``, ``A800``, ``H100``, ``H800``).
    """

    def __init__(
        self,
        cfg: SpatialRTCameraCfg,
        num_envs: int,
        device: str | torch.device = "cuda:0",
        spatialrt_module: Any | None = None,
    ) -> None:
        if cfg.width <= 0 or cfg.height <= 0:
            raise ValueError(f"Camera dimensions must be positive, got ({cfg.width}, {cfg.height}).")
        if num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}.")

        self.cfg = cfg
        self.num_envs = num_envs
        self.device = str(device)
        self._data = SpatialRTCameraData()
        self._srt = spatialrt_module if spatialrt_module is not None else _load_spatialrt()
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None

        capsule_path = cfg.capsule_path
        if not capsule_path:
            self._tmp_dir = tempfile.TemporaryDirectory()
            auto_cap = pathlib.Path(self._tmp_dir.name) / "spatialrt_auto_capsule.npz"
            self._srt.build_demo_arena_capsule(auto_cap, device=self.device, face_res=cfg.face_res)
            capsule_path = str(auto_cap)

        srt_cfg = self._srt.SplitSpaceCameraCfg(
            capsule_path=capsule_path,
            width=cfg.width,
            height=cfg.height,
            offset_pos=cfg.offset_pos,
        )
        self._sensor = self._srt.SplitSpaceSensor(cfg=srt_cfg, num_envs=num_envs, device=self.device)

    @property
    def data(self) -> SpatialRTCameraData:
        """Returns the latest rendered sensor data container."""
        return self._data

    def render_from_states(
        self,
        base_pos_w: torch.Tensor,
        base_quat_wxyz: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Synthesizes batched RGB-D observations from body poses in world coordinates."""
        if env_origins is None:
            env_origins = torch.zeros_like(base_pos_w)

        rgbd = self._sensor.render_from_isaac_states(
            base_pos_w=base_pos_w,
            base_quat_wxyz=base_quat_wxyz,
            env_origins=env_origins,
        )
        self._data.pos_w = base_pos_w
        self._data.quat_w_world = base_quat_wxyz

        out: dict[str, torch.Tensor] = {}
        if "rgb" in self.cfg.data_types:
            out["rgb"] = rgbd[..., :3]
        if "distance_to_image_plane" in self.cfg.data_types:
            out["distance_to_image_plane"] = rgbd[..., 3:4]
        self._data.output = out
        return out

    def close(self) -> None:
        """Cleans up temporary auto-baked capsule directories if created."""
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
