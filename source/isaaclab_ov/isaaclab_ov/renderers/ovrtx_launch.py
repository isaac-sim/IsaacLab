# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVRTX render mode selection and pre-stage schema registration."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from isaaclab.renderers.rtx_renderer_cfg import RtxRenderMode, RtxRenderSettingsCfg, resolve_rtx_render_mode
from isaaclab.sensors.camera.camera_cfg import CameraCfg, render_data_types
from isaaclab.sensors.sensor_base_cfg import SensorBaseCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.device import resolve_device

from ..physics import OvPhysxCfg
from .ovrtx_renderer_cfg import OVRTXBaseRendererCfg, OVRTXRendererCfg


@dataclass(frozen=True)
class EngineOptions:
    """Process requirements shared by every ordinary OVRTX engine in one launch."""

    minimal_only: bool
    use_ovstage: bool
    share_ovstage: bool
    read_gpu_transforms: bool


options: ContextVar[EngineOptions | None] = ContextVar("ovrtx_options", default=None)


def rendering_gpus(device: str) -> tuple[int, ...]:
    """CUDA ordinals used by default. CPU simulations leave selection to the native engine."""
    return (int(resolve_device(device).removeprefix("cuda:")),) if device.startswith("cuda") else ()


def engine_options(*, minimal_only: bool, ovphysx: bool | None) -> EngineOptions:
    """Resolve stage ownership before launch, or at first use for direct SimulationContext callers."""
    from .ovrtx_compat import requires_ovstage, validate_ovrtx_stage_route

    use = os.environ.get("ISAAC_LAB_OVRTX_USE_OVSTAGE", "1" if requires_ovstage() else "0").strip()
    read = os.environ.get("ISAAC_LAB_OVRTX_READ_GPU_TRANSFORMS", "1").strip()
    for key, value in (("USE_OVSTAGE", use), ("READ_GPU_TRANSFORMS", read)):
        if value not in {"0", "1"}:
            raise ValueError(f"Invalid ISAAC_LAB_OVRTX_{key}: {value!r}. Expected 0 or 1.")
    share = os.environ.get("ISAAC_LAB_SHARE_OVSTAGE") == "1"
    use_stage = share or use == "1"
    validate_ovrtx_stage_route(use_ovstage=use_stage, share_ovstage=share)
    if share and ovphysx is False:
        raise ValueError("Shared OVStage cloning requires OVPhysX.")
    return EngineOptions(minimal_only, use_stage, share, read == "1")


def resolve(configs: tuple[Any, ...], sim: SimulationCfg | None) -> EngineOptions | None:
    """Check all consumers before registration. XR and unbound renderers require the full engine."""
    renderers = [cfg for cfg in configs if isinstance(cfg, OVRTXBaseRendererCfg)]
    if not renderers:
        return None
    default = rendering_gpus(sim.device) if sim else None
    selections = {cfg.active_cuda_gpus or default for cfg in renderers} - {None}
    if len(selections) > 1:
        raise ValueError(f"OVRTX and OVXR must use the same rendering GPUs, got {sorted(selections)}.")

    unbound = {id(cfg) for cfg in renderers}
    minimal = True
    for sensor in configs:
        if not isinstance(sensor, SensorBaseCfg) or not isinstance(
            getattr(sensor, "renderer_cfg", None), OVRTXRendererCfg
        ):
            continue
        if isinstance(sensor, CameraCfg):
            if isinstance(sensor.render_settings, RtxRenderSettingsCfg):
                sensor.render_settings.validate_config()
            mode, _ = resolve_rtx_render_mode(sensor.render_settings, render_data_types(sensor))
            minimal &= mode == RtxRenderMode.MINIMAL
            unbound.discard(id(sensor.renderer_cfg))
        else:
            minimal = False
    ordinary = [cfg for cfg in renderers if isinstance(cfg, OVRTXRendererCfg)]
    if not ordinary:
        # XR always owns an independent OVStage.
        return EngineOptions(False, True, False, True)
    startup = engine_options(
        minimal_only=minimal and not unbound, ovphysx=isinstance(sim.physics, OvPhysxCfg) if sim else None
    )
    if (
        startup.share_ovstage
        and len({(cfg.log_file_path, cfg.log_level, cfg.log_to_terminal, cfg.motion_bvh) for cfg in ordinary}) > 1
    ):
        raise ValueError("A shared OVStage requires one OVRTX engine; use the same native logging/transform settings.")
    return startup


@contextmanager
def start(startup: EngineOptions | None) -> Iterator[None]:
    """Register schemas before stage creation. Nested launches restore the enclosing engine requirements."""
    if startup is not None:
        from .ovrtx_compat import validate_ovrtx_installation

        validate_ovrtx_installation()
        import ovrtx

        ovrtx.register_schema_paths()

    token = options.set(startup)
    try:
        yield
    finally:
        options.reset(token)
