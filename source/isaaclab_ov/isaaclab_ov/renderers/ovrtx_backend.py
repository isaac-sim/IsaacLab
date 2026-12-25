# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native OVRTX engine shared by camera, lidar and XR renderers."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import ovstage
import warp as wp

os.environ["OVRTX_SKIP_USD_CHECK"] = "1"
from ovrtx import Renderer, RendererConfig, TextureStreamingMode

from pxr import Usd

from ..stage import add_usd_reference
from .ovrtx_compat import requires_ovstage, validate_ovrtx_installation, validate_ovrtx_stage_route
from .ovrtx_launch import rendering_gpus
from .ovrtx_renderer_cfg import OVRTXBackendCfg
from .ovrtx_shader_cache import acquire_settings_applier, redirect_shader_cache
from .ovrtx_usd import resolve_env_light_partitions

if TYPE_CHECKING or not requires_ovstage():
    from ovrtx import PrimMode, Semantic

if TYPE_CHECKING:
    from ..stage import OvstageBackend
    from .ovrtx_renderer import OVRTXCameraRenderData, OVRTXRenderer

_GPU_CAMERA_TRANSFORMS_ATTRIBUTE = "omni:rtx:scene:hydra:readGPUCameraTransformsFromFabricInRenderDelegate"
_initialization_lock = threading.Lock()
_initial_gpu_selection: tuple[int, ...] | None = None
_STARTUP_MODE_OPTIONS = ("enable_minimal", "enable_realtimepathtracing", "enable_pathtracing")
_started_native_cfg: RendererConfig | None = None
"""Native configuration of this process's last OVRTX engine; ``keep_system_alive`` retains its startup modes."""


class OVRTXBackend:
    """Own one native renderer, independently of its camera products and optional OVStage."""

    def __init__(self, cfg: OVRTXBackendCfg, *, initial_simulation_time: float = 0.0):
        global _started_native_cfg, _initial_gpu_selection
        validate_ovrtx_stage_route(use_ovstage=cfg.use_ovstage)
        validate_ovrtx_installation()
        self.cfg = cfg
        self.attached = False
        self.render_products: set[str] = set()
        # Every camera submission steps all products on this engine, including other renderer configurations.
        self.last_camera_render_time = initial_simulation_time
        # Camera sensors of every renderer on this engine without a rendered frame, and their renderers.
        self.unrendered: dict[OVRTXCameraRenderData, OVRTXRenderer] = {}
        # Resolve the wheel's native dependency here, including callers without a viewer.
        dependency = Path(ovstage.__file__).parent / "bin/plugins/libosdCPU.so.3.6.0"
        if dependency.exists():
            with contextlib.suppress(OSError):
                ctypes.CDLL(str(dependency))
        self.next_camera_id = 0
        if not cfg.use_ovstage:
            # Prepared by clone dispatch, consumed after camera overrides are authored.
            self.clone_copies: list[tuple[str, list[str]]] = []
            self.clone_env_paths: list[str] = []
            self.population_env_paths: list[str] = []
            self.clone_positions: np.ndarray | None = None
        requested = cfg.scene_key.active_cuda_gpus if cfg.scene_key is not None else None
        selection = requested or rendering_gpus(cfg.device)
        gpus = ",".join(map(str, selection)) or None
        with _initialization_lock, contextlib.ExitStack() as scope:
            if _initial_gpu_selection is not None and _initial_gpu_selection != selection:
                source = (
                    "from active_cuda_gpus"
                    if requested
                    else f"for simulation device {cfg.device!r}, since active_cuda_gpus is unset"
                )
                raise ValueError(
                    f"OVRTX already uses {_initial_gpu_selection or 'the native default'}, but this renderer requests"
                    f" {selection or 'the native default'} {source}. All renderers must resolve to the same GPUs;"
                    " start a new process to select different rendering GPUs."
                )
            if requested and max(selection) >= wp.get_cuda_device_count():
                raise ValueError(f"active_cuda_gpus {gpus!r} names a CUDA device this process cannot see.")
            combined = not requires_ovstage()
            settings = dict(
                active_cuda_gpus=gpus,
                log_file_path=cfg.log_file_path,
                log_level=cfg.log_level,
                read_gpu_transforms=cfg.read_gpu_transforms,
                keep_system_alive=combined,
                texture_streaming_mode=TextureStreamingMode.SYNCHRONOUS,
                enable_minimal=True,
                enable_realtimepathtracing=not cfg.minimal_only,
                enable_pathtracing=not cfg.minimal_only,
            )
            if not combined:
                from ovrtx import GlobalConfig, initialize, shutdown

                initialize(GlobalConfig(**settings))
                scope.callback(shutdown)
                settings = {}
            native_cfg = RendererConfig(motion_bvh=cfg.motion_bvh, suppress_deprecation_warnings=True, **settings)
            if combined:
                # Even failed startup can leave the native system alive after shader cache redirection.
                _initial_gpu_selection = selection
                started = _started_native_cfg
                if started is not None and any(
                    getattr(started, option) != getattr(native_cfg, option) for option in _STARTUP_MODE_OPTIONS
                ):
                    # A renderer that omits the modes inherits them. Destroying it without keep-alive releases them.
                    release_cfg = dataclasses.replace(
                        started, keep_system_alive=False, **dict.fromkeys(_STARTUP_MODE_OPTIONS)
                    )
                    Renderer(release_cfg).destroy()
            # On older wheels the settings extension initializes the native library using this config.
            redirect_shader_cache(native_cfg)
            if not cfg.log_to_terminal:
                # OVRTX reads the terminal level once, when the first renderer of the process starts.
                acquire_settings_applier(native_cfg)("--/log/outputStreamLevel=Fatal")
            self.renderer = Renderer(native_cfg)
            if combined:
                _started_native_cfg = native_cfg

    def partition_scene(self, stage: Usd.Stage, scene: OvstageBackend | OVRTXBackend) -> None:
        """Isolate environments and their lights on the engine's scene."""
        env_paths = scene.clone_env_paths
        light_partitions = resolve_env_light_partitions(stage, env_paths, copies=scene.clone_copies)
        self.light_paths = list(light_partitions)
        partition_writes = (
            (env_paths, "primvars:omni:scenePartition", [f"env_{i}" for i in range(len(env_paths))]),
            (self.light_paths, "omni:scenePartition", list(light_partitions.values())),
        )
        for paths, attribute_name, tokens in partition_writes:
            if not paths:
                continue
            if self.cfg.use_ovstage:
                with scene.query(paths) as query:
                    scene.stage.write_attribute(
                        query, attribute_name, ordinal=scene.ordinal,
                        tensors=np.array(
                            [scene.paths.intern_token(token).raw_id for token in tokens], dtype=np.uint64
                        ),
                        is_array=False, semantic=ovstage.AttributeSemantic.TOKEN_ID,
                    ).wait()  # fmt: skip
            else:
                self.renderer.write_attribute(
                    paths, attribute_name, tokens,
                    semantic=Semantic.TOKEN_STRING, prim_mode=PrimMode.CREATE_NEW,
                )  # fmt: skip

    def attach(self, stage: Usd.Stage, scene: OvstageBackend) -> None:
        """Commit scene bindings before the first render product attaches to the stage."""
        # OVRTX 0.7's GPU camera cache mixes tiled views and misses pose updates.
        # Disable only camera reads before registering products (and before attaching
        # an OVStage), retaining GPU instance transforms for large articulated scenes.
        settings_path = str(stage.GetMetadata("renderSettingsPrimPath") or "/Render/IsaacLabSettings")
        cpu_cameras = np.array([False], dtype=np.bool_)
        with scene.query([settings_path]) as query:
            scene.stage.write_attribute(
                query, _GPU_CAMERA_TRANSFORMS_ATTRIBUTE, ordinal=scene.ordinal,
                tensors=cpu_cameras, is_array=False,
            ).wait()  # fmt: skip
        scene.commit()
        if not self.attached:
            self.renderer.attach_ovstage(scene.stage)
            self.attached = True
            scene.resources.callback(self.detach)

    def add_camera_products(self, scene, usd: str, data) -> None:
        """Bind each product's external camera targets individually to preserve tile order."""
        path = f"/{data.render_scope_name}"
        if self.cfg.use_ovstage:
            add_usd_reference(scene, data.resources, usd, path)
        else:
            reference = self.renderer.add_usd_reference_from_string(usd, path)
            data.resources.callback(self.renderer.remove_usd, reference)
        for product in data.products:
            if self.cfg.use_ovstage:
                with scene.query([product.path]) as query:
                    targets = [scene.paths.intern_path(p).raw_id for p in product.camera_paths]
                    scene.stage.write_attribute(
                        query, "camera", ordinal=scene.ordinal, tensors=np.array(targets, dtype=np.uint64),
                        is_array=True, semantic=ovstage.AttributeSemantic.RELATIONSHIP_PATH_ID,
                    ).wait()  # fmt: skip
            else:
                self.renderer.write_array_attribute(
                    prim_paths=[product.path], attribute_name="camera", tensors=[product.camera_paths]
                )
            self.render_products.add(product.path)
            data.resources.callback(self.render_products.discard, product.path)

    def detach(self) -> None:
        """Release the borrowed stage before it is rebuilt or destroyed."""
        if self.attached:
            self.renderer.detach_ovstage()
            self.attached = False

    def close(self) -> None:
        """Destroy the engine; the simulation's backend registry releases any borrowed stage afterward."""
        if self.renderer is not None:
            # The SDK destroys bindings and detaches only if attached, including partial initialization.
            self.renderer.destroy()
            self.renderer = None
            self.attached = False
