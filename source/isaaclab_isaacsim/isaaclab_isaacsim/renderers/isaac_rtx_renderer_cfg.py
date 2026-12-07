# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Global Kit RTX settings for Kit viewports, recording, livestreaming, and XR."""

from __future__ import annotations

from typing import Any, Literal

from isaaclab.utils import configclass


@configclass
class IsaacRtxRendererGlobalSettingsCfg:
    """Global Kit RTX settings.

    These settings are applied to Kit/RTX carb settings. They affect the process-global RTX renderer
    used by Kit viewports, recording, livestreaming, and XR.
    """

    enable_translucency: bool | None = None
    """Enable translucency for specular transmissive surfaces such as glass."""

    enable_reflections: bool | None = None
    """Enable reflections."""

    enable_global_illumination: bool | None = None
    """Enable diffuse global illumination."""

    antialiasing_mode: Literal["Off", "FXAA", "DLSS", "TAA", "DLAA"] | None = None
    """Anti-aliasing mode selected through Replicator."""

    enable_dlssg: bool | None = None
    """Enable DLSS frame generation."""

    enable_dl_denoiser: bool | None = None
    """Enable DL denoiser."""

    dlss_mode: Literal[0, 1, 2, 3] | None = None
    """DLSS performance/quality mode."""

    enable_direct_lighting: bool | None = None
    """Enable direct light contributions from lights."""

    samples_per_pixel: int | None = None
    """Direct lighting samples per pixel."""

    enable_shadows: bool | None = None
    """Enable shadow rendering."""

    enable_ambient_occlusion: bool | None = None
    """Enable ambient occlusion."""

    dome_light_upper_lower_strategy: Literal[0, 3, 4] | None = None
    """Dome light sampling strategy."""

    max_bounces: int | None = None
    """Maximum number of ray bounces for RTPT."""

    split_glass: bool | None = None
    """Enable separate glass ray splitting."""

    split_clearcoat: bool | None = None
    """Enable separate clearcoat ray splitting."""

    split_rough_reflection: bool | None = None
    """Enable separate rough-reflection ray splitting."""

    ambient_light_intensity: float | None = None
    """Scene ambient light intensity."""

    ambient_occlusion_denoiser_mode: Literal[0, 1] | None = None
    """Ambient occlusion denoiser mode."""

    subpixel_mode: int | None = None
    """RTX subpixel mode."""

    enable_cached_raytracing: bool | None = None
    """Enable cached ray tracing."""

    max_samples_per_launch: int | None = None
    """Path tracing maximum samples per launch."""

    view_tile_limit: int | None = None
    """Maximum number of view tiles."""

    show_all_partitions_by_default: bool | None = None
    """Optionally show partitioned content in cameras without a partition token.

    ``None`` preserves the launch-time setting. :class:`~isaaclab_isaacsim.app.KitLauncher`
    enables the all-environment spectator view before RTX startup when the Kit
    viewport is enabled or Kit visualization, recording, livestreaming, or XR is
    requested. Environments must be spatially separated when this setting is enabled.
    """

    carb_settings: dict[str, Any] | None = None
    """Raw carb settings applied after named fields."""
