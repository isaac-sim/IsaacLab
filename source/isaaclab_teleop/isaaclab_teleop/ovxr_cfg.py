# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for an Isaac Capture-owned OVXR session.

This module has no runtime dependencies, so launchers can build and validate the
configuration without the native OVXR, OVRTX or OVStage packages.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import MISSING
from typing import TYPE_CHECKING, ClassVar, Literal

import warp as wp
from isaaclab_ov.renderers import prepare_ovrtx

from isaaclab.renderers import RenderBufferKind, RenderBufferSpec, RendererCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.sensors import CameraCfg

    from .ovxr_renderer import OvxrRenderer

_DEFAULT_OVXR_CAMERA_PATHS = (
    "/OVXRGeneratedCameras/OVXR_LeftEyeCamera",
    "/OVXRGeneratedCameras/OVXR_RightEyeCamera",
)


def parse_active_cuda_gpus(value: str) -> tuple[int, ...]:
    """Parse an ``active_cuda_gpus`` selection such as ``"0"`` or ``"0,1"``.

    Args:
        value: Comma-separated CUDA device indices.

    Returns:
        The CUDA device indices in the given order.

    Raises:
        ValueError: If the value is not a comma-separated list of unique non-negative CUDA indices.
    """
    if re.fullmatch(r"(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*", value) is None:
        raise ValueError(f"active_cuda_gpus must list CUDA indices such as '0' or '0,1'; got {value!r}")
    indices = tuple(int(index) for index in value.split(","))
    if len(set(indices)) != len(indices):
        raise ValueError(f"active_cuda_gpus lists a CUDA index more than once: {value!r}")
    return indices


@configclass
class OvxrRendererCfg(RendererCfg):
    """Configuration of the renderer that publishes the simulation's scene for an OVXR session.

    The session's :class:`OvxrRenderer` creates its own OVStage and OVRTX engine and lends them to
    Isaac Capture's render worker. Give the session and every camera it shows as a panel the same
    configuration, so they share one ``OvxrRenderer``. Other cameras keep their own renderer
    configurations, such as :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`, which renders on the
    simulation device. OVRTX selects rendering GPUs once per process, so such cameras can only share
    the simulation when :attr:`active_cuda_gpus` is unset or names just the simulation GPU.
    """

    class_type: type[OvxrRenderer] | str = "{DIR}.ovxr_renderer:OvxrRenderer"
    """Renderer implementation class."""

    renderer_type: str = "ovxr"
    """Type identifier for the OVXR renderer."""

    prepare_launch: ClassVar[Callable] = staticmethod(prepare_ovrtx)

    cloning_contexts: tuple[type | str, ...] = ("isaaclab_ov.cloner:OvstageReplicateContext",)
    """Deliver the scene copies to the renderer's own OVStage."""

    # FIXME: revert once OVRTX stops warning on every cloned attribute without data.
    log_level: str = "error"
    """OVRTX carb log level: "verbose", "info", "warn", "error"."""

    log_file_path: str = os.path.join(tempfile.gettempdir(), "ovrtx_renderer.log")
    """Path for the OVRTX log file. Defaults to ``<system temp>/ovrtx_renderer.log``."""

    active_cuda_gpus: str | None = None
    """Comma-separated CUDA device indices that render the session (e.g. ``"1"`` or ``"0,1"``).

    Defaults to the simulation CUDA device; CPU simulations use native GPU selection.
    The first OVXR engine fixes this selection for the process, even after renderer teardown or
    failed startup. Later OVXR renderers must request the same selection; conflicting requests raise
    :class:`ValueError`. Start a new process to change rendering GPUs. This does not change physics.
    When the set excludes a CUDA simulation GPU, rigid transforms and deformable points produced on
    the simulation GPU are copied to the first listed GPU before OVStage consumes them. Other inputs,
    such as camera poses, are read from the simulation GPU, and camera panel products use automatic
    device assignment.

    Other OVRTX renderers render on the simulation device. A selection other than the simulation GPU
    alone is therefore rejected when an ordinary OVRTX renderer or engine is registered in the same
    simulation, both when the session creates its engine and when the Stage is prepared.
    """

    def supported_output_types(self) -> dict[RenderBufferKind, RenderBufferSpec]:
        """Return the outputs a camera panel's render product may provide, with the OVRTX renderer's layouts.

        The OVXR session presents a panel's colour output; ``depth`` is also accepted, for example to
        check a panel's rendered scene directly. The renderer itself writes none of these buffers.
        """
        return {
            RenderBufferKind.RGBA: RenderBufferSpec(4, wp.uint8),
            RenderBufferKind.RGB: RenderBufferSpec(3, wp.uint8),
            RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32),
        }

    def __post_init__(self) -> None:
        # Reject malformed GPU selections before any environment or native resource exists.
        if self.active_cuda_gpus is not None:
            parse_active_cuda_gpus(self.active_cuda_gpus)


@configclass
class OvLibrariesXrCameraFeedCfg:
    """One application-selected sensor and its camera-panel policy."""

    name: str = MISSING
    """Scene sensor name used for camera selection and as the desktop mirror's camera label."""
    camera_cfg: CameraCfg = MISSING
    """Selected sensor configuration, assigned to the session's shared renderer."""
    max_fps: float = 30.0
    """Finite positive image update cap [Hz]."""
    panel_width_m: float = 0.48
    """Physical panel width [m]; image aspect ratio determines its height."""
    position: tuple[float, float, float] = (0.0, -0.15, -0.8)
    """Panel center in OpenXR head space [m], with forward along negative Z."""
    orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    """Panel orientation in head space as an (x, y, z, w) quaternion."""
    space: Literal["head_locked"] = "head_locked"
    """Placement space; only head-locked panels are supported."""

    def __post_init__(self) -> None:
        # configclass copies field defaults, so an unset field holds a copy of MISSING.
        unset = (type(MISSING), type(None))
        if isinstance(self.name, unset) or not self.name or isinstance(self.camera_cfg, unset):
            raise ValueError("camera name and configuration are required")
        if not math.isfinite(self.max_fps) or self.max_fps <= 0:
            raise ValueError("camera max_fps must be finite and positive")
        # Mirror Capture's CameraPanelConfig checks without importing its session stack; the
        # session builds the native panel configuration with the resolved product path.
        if not math.isfinite(self.panel_width_m) or self.panel_width_m <= 0.0:
            raise ValueError("camera panel panel_width_m must be finite and positive")
        if len(self.position) != 3 or not all(math.isfinite(value) for value in self.position):
            raise ValueError("camera panel position must contain three finite values")
        if len(self.orientation_xyzw) != 4 or not all(math.isfinite(value) for value in self.orientation_xyzw):
            raise ValueError("camera panel orientation must contain four finite values")
        if math.sqrt(sum(value * value for value in self.orientation_xyzw)) <= 0.0:
            raise ValueError("camera panel orientation must have non-zero norm")
        if self.space != "head_locked":
            raise ValueError("camera panel space must be 'head_locked'")


@configclass
class OvLibrariesXrDesktopMirrorCfg:
    """Owner-managed desktop window that mirrors the completed XR and camera-panel images."""

    max_fps: float = 30.0
    """Finite positive refresh cap [Hz]."""

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_fps) or self.max_fps <= 0.0:
            raise ValueError("desktop mirror max_fps must be finite and positive")


@configclass
class OvLibrariesXrCfg:
    """Isaac Lab configuration for an Isaac Capture-owned OVXR session."""

    application_name: str = "isaaclab-kitless-teleop"
    """Application identifier passed to the OpenXR runtime."""
    session_mode: Literal["ar", "vr"] = "ar"
    """OpenXR presentation mode: augmented or virtual reality."""
    renderer_settings: str = "--/app/hydra/aperture/conform=stretch"
    """Process-global OVXR renderer settings applied before renderer construction."""
    cloudxr_env_file: str | None = None
    """CloudXR environment-file path; None leaves runtime launch to the caller."""
    auto_launch_cloudxr: bool = True
    """Whether the session owner launches the CloudXR runtime automatically."""
    render_products: tuple[str, ...] = ()
    """Stereo RenderProduct paths; an empty selection uses OVXR's default paths."""
    camera_paths: tuple[str, ...] = _DEFAULT_OVXR_CAMERA_PATHS
    """Exactly two non-empty USD camera paths, ordered left eye then right eye."""
    create_render_products: bool = True
    """Whether OVXR authors the stereo render products; the eye cameras are then declared for it."""
    meters_per_unit: float = 1.0
    """Finite positive scene scale [m per USD unit]."""
    depth_near_z: float = 0.0
    """Near depth distance [m]; both depth distances zero select provider defaults."""
    depth_far_z: float = 0.0
    """Far depth distance [m]; explicit distances must satisfy 0 < near < far."""
    tracking_anchor_path: str = ""
    """USD tracking-anchor path; an empty path uses the stage origin."""
    host_wait_render_output: bool = True
    """Whether OVXR waits for render output before returning from frame rendering."""
    desktop_mirror: OvLibrariesXrDesktopMirrorCfg | None = None
    """Owner-managed desktop mirror; None disables it."""
    camera_feeds: tuple[OvLibrariesXrCameraFeedCfg, ...] = ()
    """Up to three uniquely named camera panels; an empty selection disables panels."""
    extra_openxr_extensions: tuple[str, ...] = ()
    """Additional OpenXR extension names requested when creating the session."""

    def __post_init__(self) -> None:
        cameras = self.camera_feeds
        if len(cameras) > 3 or len({camera.name for camera in cameras}) != len(cameras):
            raise ValueError("Select at most three uniquely named camera feeds")
        if self.session_mode not in ("ar", "vr"):
            raise ValueError("session_mode must be 'ar' or 'vr'")
        if not math.isfinite(self.meters_per_unit) or self.meters_per_unit <= 0:
            raise ValueError("meters_per_unit must be finite and positive")
        if (self.depth_near_z, self.depth_far_z) != (0.0, 0.0) and (
            not math.isfinite(self.depth_near_z)
            or not math.isfinite(self.depth_far_z)
            or self.depth_near_z <= 0.0
            or self.depth_far_z <= self.depth_near_z
        ):
            raise ValueError("depth_near_z and depth_far_z must both be zero or finite with 0 < near < far")
        if len(self.camera_paths) != 2 or any(not path for path in self.camera_paths):
            raise ValueError("Kitless stereo requires exactly two non-empty OVXR camera paths")
