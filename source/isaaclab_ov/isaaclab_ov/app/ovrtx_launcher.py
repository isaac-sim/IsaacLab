# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Launcher for the kitless OVRTX runtime."""

from __future__ import annotations

from typing import Any

from isaaclab.app.sim_launcher import SimulationLauncher
from isaaclab.renderers.renderer_cfg import RendererCfg
from isaaclab.renderers.rtx_renderer_cfg import RtxRenderMode, decode_render_settings, resolve_rtx_render_mode
from isaaclab.sensors.camera.camera_cfg import CameraCfg, render_data_types
from isaaclab.sensors.sensor_base_cfg import SensorBaseCfg

from ..renderers.ovrtx_compat import validate_ovrtx_installation
from ..renderers.ovrtx_renderer_cfg import OVRTXRendererCfg


class OvrtxLauncher(SimulationLauncher):
    """Resolves the OVRTX startup render modes and registers the OVRTX USD schemas before any stage is opened.

    USD discovers schema plugins once per process, so registration runs before the scene is built.
    """

    def __init__(self, launcher_args=None):
        validate_ovrtx_installation()

        import ovrtx

        ovrtx.register_schema_paths()

    @staticmethod
    def resolve_configs(configs: tuple[Any, ...]) -> None:
        """Enable only RTX Minimal at OVRTX startup when every declared OVRTX consumer is a Minimal camera.

        Render-mode availability is process-wide, so every OVRTX renderer configuration receives the same
        decision. A lidar, a renderer that no declared camera uses, or a camera in another mode keeps every mode.

        Args:
            configs: Configurations collected from the launch, including nested sensors and viewer cameras.

        Raises:
            ValueError: If a declared camera's settings cannot be rendered, such as RTX Minimal with an HDR output.
        """
        ovrtx_sensors = [
            node
            for node in configs
            if isinstance(node, SensorBaseCfg) and isinstance(getattr(node, "renderer_cfg", None), OVRTXRendererCfg)
        ]
        ovrtx_renderers = [
            cfg
            for cfg in configs
            if isinstance(cfg, RendererCfg) and cfg.launcher_type == OVRTXRendererCfg.launcher_type
        ]
        # Remove compatibility with dictionaries assigned after construction in Isaac Lab 3.3.
        for sensor in ovrtx_sensors:
            if isinstance(sensor, CameraCfg) and isinstance(sensor.render_settings, dict):
                sensor.render_settings = decode_render_settings(sensor.render_settings)
        camera_modes = {
            resolve_rtx_render_mode(sensor.render_settings, render_data_types(sensor))[0]
            for sensor in ovrtx_sensors
            if isinstance(sensor, CameraCfg)
        }
        minimal_only = (
            camera_modes == {RtxRenderMode.MINIMAL}
            and all(isinstance(sensor, CameraCfg) for sensor in ovrtx_sensors)
            and all(any(sensor.renderer_cfg == renderer for sensor in ovrtx_sensors) for renderer in ovrtx_renderers)
        )
        for renderer in ovrtx_renderers:
            if isinstance(renderer, OVRTXRendererCfg):
                renderer._minimal_only = minimal_only
