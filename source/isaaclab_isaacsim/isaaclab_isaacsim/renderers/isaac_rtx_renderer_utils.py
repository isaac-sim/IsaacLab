# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utilities for Isaac RTX renderer integration."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import omni.usd

import isaaclab.sim as sim_utils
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

# Module-level dedup stamp: tracks the last (sim instance, physics step, render generation, transform timestamp)
# at which Kit's ``app.update()`` was pumped.  Keyed on ``id(sim)`` so that a
# new ``SimulationContext`` (e.g. in a new test) automatically invalidates
# any stale stamp from a previous instance.
_last_render_update_key: tuple[int, int, int, int] = (0, -1, -1, -1)

_STREAMING_WAIT_TIMEOUT_S: float = 30.0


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


def _get_stage_streaming_busy() -> bool:
    """Synchronously query whether RTX stage streaming is still in progress."""
    import omni.usd

    usd_context = omni.usd.get_context()
    if usd_context is None:
        return False
    return usd_context.get_stage_streaming_status()


def _pump_app_while(busy: Callable[[], bool], timeout_s: float) -> float:
    """Pump ``app.update()`` while ``busy()`` holds, up to ``timeout_s`` seconds; return the elapsed time [s]."""
    import omni.kit.app

    start = time.monotonic()
    while busy() and (time.monotonic() - start) < timeout_s:
        omni.kit.app.get_app().update()
    return time.monotonic() - start


def _wait_for_streaming_complete() -> None:
    """Pump ``app.update()`` until RTX streaming reports idle or timeout.

    After streaming finishes a final ``app.update()`` is issued so that the
    frame captured by downstream annotators reflects the newly loaded textures.
    """
    import omni.kit.app

    elapsed = _pump_app_while(_get_stage_streaming_busy, _STREAMING_WAIT_TIMEOUT_S)
    if _get_stage_streaming_busy():
        logger.warning(
            "RTX streaming did not complete within %.1f s – proceeding anyway.",
            _STREAMING_WAIT_TIMEOUT_S,
        )
    elif elapsed > 0.01:
        logger.info("RTX streaming completed in %.2f s.", elapsed)

    omni.kit.app.get_app().update()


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

    elapsed = _pump_app_while(lambda: _get_stage_loading_count() > 0, timeout_s)
    pending = _get_stage_loading_count()
    if pending:
        logger.warning("Stage still reports %d assets pending after %.1f s; proceeding anyway.", pending, elapsed)
    else:
        logger.info("Stage load completed in %.2f s.", elapsed)
    for _ in range(settle_frames):
        omni.kit.app.get_app().update()


def ensure_rtx_hydra_engine_attached() -> None:
    """Attach the RTX Hydra engine to the USD context if not already attached.

    ``ViewportWindow`` usually performs this during startup, but callers can also
    reach this code path before a viewport has attached an RTX engine to the
    :class:`omni.usd.UsdContext`. Without that attachment the first Replicator tiled
    render product runs against a cold pipeline. On some GPUs this manifests as
    ``cudaErrorIllegalAddress`` inside ``omni.rtx`` (CUDA ``freeAsync``) and/or all
    tiles rendering as black.

    This helper is idempotent: when the engine is already attached (e.g. app files
    that load ``omni.kit.viewport.window``, or a previous call already attached it)
    the function is a no-op. Failures are logged as errors and do not propagate, so
    non-RTX contexts (e.g. unit tests importing this module without a running Kit
    app) continue to work.
    """
    try:
        ctx = omni.usd.get_context()
        if ctx is None:
            return
        if "rtx" in ctx.get_attached_hydra_engine_names():
            return
        omni.usd.create_hydra_engine("rtx", ctx)
    except Exception as e:  # noqa: BLE001
        logger.error("RTX Hydra engine attach failed: %s", e)


def ensure_isaac_rtx_render_update(force: bool = False) -> None:
    """Ensure the Isaac RTX renderer has been pumped for the current sim step.

    This keeps the Kit-specific ``app.update()`` logic inside the renderers
    package rather than in the backend-agnostic ``SimulationContext``.

    Args:
        force: Pump even when continuous rendering is inactive
            (:attr:`~isaaclab.sim.SimulationContext.is_rendering` is ``False``). Used by the
            on-demand headless offscreen video path to produce a frame only when one is
            requested. Defaults to ``False``.

    Safe to call from multiple ``Camera`` instances per step —
    only the first call triggers ``app.update()``.  Subsequent calls are no-ops
    because the module-level ``_last_render_update_key`` already matches the
    current ``(id(sim), step_count, render_generation, transforms_timestamp)`` tuple.

    The key is a ``(sim_instance_id, step_count, render_generation, transforms_timestamp)`` tuple so that:
    - creating a new ``SimulationContext`` invalidates stale stamps,
    - render/reset transitions that do not advance physics step count still force a fresh update, and
    - a pose write after a frame in the same physics step renders a new frame.

    After the initial ``app.update()`` the streaming subsystem is queried
    synchronously via ``UsdContext.get_stage_streaming_status()``.  If textures
    are still loading, additional ``app.update()`` calls are pumped until the
    subsystem reports idle (or a timeout is reached).

    No-op conditions:
        * Already called this step (dedup across camera instances).
        * A visualizer already pumped ``app.update()`` with the current poses (e.g. KitVisualizer).
        * Rendering is not active and ``force`` is ``False``.
    """
    global _last_render_update_key

    sim = sim_utils.SimulationContext.instance()
    if sim is None:
        return

    # Headless offscreen capture requests a frame explicitly with force=True.
    if not force and not sim.is_rendering:
        return

    provider = sim.get_scene_data_provider()
    key = (id(sim), sim.get_physics_step_count(), sim.render_generation, provider.backend.transforms_timestamp)
    if _last_render_update_key == key:
        return  # Already pumped these poses (by another camera or a visualizer)

    from .fabric import FabricBackendCfg  # noqa: PLC0415 - requires Kit

    fabric = sim.get_or_create_backend(FabricBackendCfg(stage=sim.stage, device=sim.device))
    # Prime annotators once; afterward the Kit visualizer owns its app updates while its frame has these poses.
    first_call_for_sim = _last_render_update_key[0] != id(sim)
    if (
        not first_call_for_sim
        and fabric.rendered_transforms_timestamp == key[-1]
        and any(viz.pumps_app_update() for viz in sim.visualizers)
    ):
        _last_render_update_key = key
        return

    rendered = fabric.update_transforms(provider)

    import omni.kit.app

    sim.set_setting("/app/player/playSimulations", False)
    omni.kit.app.get_app().update()

    if _get_stage_streaming_busy():
        _wait_for_streaming_complete()

    sim.set_setting("/app/player/playSimulations", True)

    fabric.rendered_transforms_timestamp = rendered
    _last_render_update_key = (*key[:3], rendered)


def pump_kit_app_for_headless_video_render_if_needed(sim: Any) -> None:
    """Pump Kit app-loop for headless rgb-array rendering when needed.

    Isaac Sim / RTX specific; kept out of backend-agnostic :class:`~isaaclab.sim.SimulationContext`.
    """
    if not bool(sim.get_setting("/isaaclab/video/enabled")):
        return

    from isaaclab.utils.version import has_kit

    if not has_kit():
        return
    # Kit owns on-demand capture even when its headless step does not pump the app.
    if any(viz.pumps_app_update() or viz.cfg.backend.visualizer_type == "kit" for viz in sim.visualizers):
        return
    try:
        # Explicit on-demand frame request: pump even though headless offscreen rendering
        # is excluded from ``is_rendering`` (so the per-step loop stays quiet between frames).
        ensure_isaac_rtx_render_update(force=True)
    except (ImportError, AttributeError, ModuleNotFoundError) as exc:
        logger.debug("[isaac_rtx] Skipping Kit app-loop pump in render() (non-Kit env): %s", exc)
    except Exception as exc:
        logger.warning(
            "[isaac_rtx] Kit app-loop pump failed in render() — video frames may be stale or black: %s",
            exc,
        )
