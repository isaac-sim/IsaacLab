# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utilities for Isaac RTX renderer integration."""

from __future__ import annotations

import logging
import time

import omni.usd

from isaaclab.app.settings_manager import SettingsManager, get_settings_manager
from isaaclab.sim.utils import enable_extension
from isaaclab.utils.renderers import ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING

from .isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg

logger = logging.getLogger(__name__)

_RTX_FIELD_TO_SETTING = {
    "enable_translucency": "/rtx/translucency/enabled",
    "enable_reflections": "/rtx/reflections/enabled",
    "enable_global_illumination": "/rtx/indirectDiffuse/enabled",
    "enable_dlssg": "/rtx-transient/dlssg/enabled",
    "enable_dl_denoiser": "/rtx-transient/dldenoiser/enabled",
    "dlss_mode": "/rtx/post/dlss/execMode",
    "enable_direct_lighting": "/rtx/directLighting/enabled",
    "samples_per_pixel": "/rtx/directLighting/sampledLighting/samplesPerPixel",
    "enable_shadows": "/rtx/shadows/enabled",
    "enable_ambient_occlusion": "/rtx/ambientOcclusion/enabled",
    "dome_light_upper_lower_strategy": "/rtx/domeLight/upperLowerStrategy",
    "ambient_light_intensity": "/rtx/sceneDb/ambientLightIntensity",
    "ambient_occlusion_denoiser_mode": "/rtx/ambientOcclusion/denoiserMode",
    "subpixel_mode": "/rtx/raytracing/subpixel/mode",
    "enable_cached_raytracing": "/rtx/raytracing/cached/enabled",
    "max_samples_per_launch": "/rtx/pathtracing/maxSamplesPerLaunch",
    "view_tile_limit": "/rtx/viewTile/limit",
    "show_all_partitions_by_default": ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING,
    # RT2 path tracing settings
    "max_bounces": "/rtx/rtpt/maxBounces",
    "split_glass": "/rtx/rtpt/splitGlass",
    "split_clearcoat": "/rtx/rtpt/splitClearcoat",
    "split_rough_reflection": "/rtx/rtpt/splitRoughReflection",
}


def _setting_path_from_key(key: str) -> str:
    """Convert a user-friendly carb setting key to a carb path."""
    if key.startswith("/"):
        return key
    if "_" in key:
        return "/" + key.replace("_", "/")
    if "." in key:
        return "/" + key.replace(".", "/")
    return key


def apply_isaac_rtx_determinism_settings(settings: SettingsManager | None = None) -> None:
    """Apply Isaac RTX settings for reproducible rendering.

    Selects RealTimePathTracing and disables the RTPT color and light caches.

    Args:
        settings: Settings manager to apply settings through. If None, the global settings manager is used.
    """
    if settings is None:
        settings = get_settings_manager()
    settings.set("/rtx/rendermode", "RealTimePathTracing")
    settings.set("/rtx/rtpt/cached/enabled", False)
    settings.set("/rtx/rtpt/lightcache/cached/enabled", False)
    logger.info("Applied Isaac RTX settings for deterministic rendering.")


def apply_isaac_rtx_global_settings(
    global_settings: IsaacRtxRendererGlobalSettingsCfg,
    settings: SettingsManager | None = None,
) -> None:
    """Apply global Isaac RTX settings before renderer initialization.

    Args:
        global_settings: Global Isaac RTX settings to apply.
        settings: Settings manager to apply settings through. If None, the global settings manager is used.
    """
    if settings is None:
        settings = get_settings_manager()
    _apply_isaac_rtx_global_settings(global_settings, settings)


def _apply_isaac_rtx_global_settings(
    global_settings: IsaacRtxRendererGlobalSettingsCfg,
    settings: SettingsManager,
) -> None:
    """Apply global Isaac RTX settings to the provided settings manager."""

    for field_name, setting_path in _RTX_FIELD_TO_SETTING.items():
        value = getattr(global_settings, field_name, None)
        if value is not None:
            settings.set(setting_path, value)

    extra_settings = getattr(global_settings, "carb_settings", None)
    if extra_settings:
        for key, value in extra_settings.items():
            settings.set(_setting_path_from_key(key), value)

    antialiasing_mode = getattr(global_settings, "antialiasing_mode", None)
    if antialiasing_mode is not None:
        # Some Kit experiences (e.g. the viewport-only app) do not preload Replicator.
        enable_extension("omni.replicator.core")
        import omni.replicator.core as rep

        rep.settings.set_render_rtx_realtime(antialiasing=antialiasing_mode)


def _get_stage_loading_count() -> int:
    """Return the number of USD stage assets still loading."""
    usd_context = omni.usd.get_context()
    if usd_context is None:
        return 0
    # get_stage_loading_status -> (message, count_loaded, count_loading)
    return usd_context.get_stage_loading_status()[2]


def wait_for_stage_load(timeout_s: float, settle_frames: int = 0) -> None:
    """Pump ``app.update()`` until the USD stage has no assets pending, then ``settle_frames`` more.

    The extra frames let the renderer finish shader compilation and material warm-up after
    every referenced asset has been resolved.

    Args:
        timeout_s: Upper bound on the wait for pending assets [s]; a warning is logged when reached.
        settle_frames: Number of additional app updates pumped after loading completes.
    """
    import omni.kit.app

    start = time.monotonic()
    while _get_stage_loading_count() > 0 and time.monotonic() - start < timeout_s:
        omni.kit.app.get_app().update()
    elapsed = time.monotonic() - start
    pending = _get_stage_loading_count()
    if pending:
        logger.warning("Stage still reports %d assets pending after %.1f s; proceeding anyway.", pending, elapsed)
    else:
        logger.info("Stage load completed in %.2f s.", elapsed)
    for _ in range(settle_frames):
        omni.kit.app.get_app().update()
