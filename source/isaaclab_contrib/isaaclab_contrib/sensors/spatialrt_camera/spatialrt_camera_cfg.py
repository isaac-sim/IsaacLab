# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from isaaclab.sensors import SensorBaseCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .spatialrt_camera import SpatialRTCamera


@configclass
class SpatialRTCameraCfg(SensorBaseCfg):
    """Configuration for :class:`SpatialRTCamera`.

    SpatialRT splits each rendered frame into:

    1. **Static environment**: A pre-baked SpatialRT ``.npz`` scene capsule supplied via
       :attr:`capsule_path`, baked offline from the same static USD/CAD/UE5 geometry as the
       Isaac Lab physics scene (for example via ``spatialrt.bake_capsule_from_mesh_gpu`` or
       ``spatialrt.bake_capsule_from_ue5``).
    2. **Dynamic articulated links and rigid objects**: Optional local-frame meshes supplied via
       :attr:`dynamic_meshes` and synchronized per step from physics world poses via
       :attr:`dynamic_prim_paths` (queried through :class:`~isaaclab.sim.views.FrameView` across
       PhysX, OVPhysX, and Newton) or passed explicitly to
       :meth:`SpatialRTCamera.render_from_poses`.

    To prevent silently rendering a scene unrelated to the Isaac Lab physics world,
    :attr:`capsule_path` is required unless :attr:`use_demo_arena` is explicitly set to ``True``.
    """

    class_type: type[SpatialRTCamera] | str = "{DIR}.spatialrt_camera:SpatialRTCamera"

    @configclass
    class OffsetCfg:
        """Offset pose of the camera frame relative to its parent frame."""

        pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Translation relative to the parent frame [m]. Defaults to (0.0, 0.0, 0.0)."""

        rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
        """Quaternion orientation ``(x, y, z, w)`` relative to the parent frame. Defaults to (0.0, 0.0, 0.0, 1.0)."""

    offset: OffsetCfg = OffsetCfg()
    """Offset pose of the camera frame relative to its parent frame. Defaults to identity."""

    capsule_path: str = ""
    """Path to a pre-baked SpatialRT ``.npz`` static scene capsule matching the physics scene.

    Required unless :attr:`use_demo_arena` is explicitly set to ``True``.
    """

    use_demo_arena: bool = False
    """Explicit opt-in to bake a temporary synthetic demo arena capsule when :attr:`capsule_path` is empty.

    The demo arena is generated independently of the Isaac Lab physics scene and is intended only
    for standalone smoke tests and benchmarks. Defaults to ``False``.
    """

    dynamic_meshes: Callable[[], Any] | Any | None = None
    """Optional ``spatialrt.DynamicMeshRegistry`` (or zero-argument factory callable returning one).

    Defines local-frame triangle meshes for dynamic articulated links and movable rigid objects
    composited on top of the static scene capsule. When ``None``, only the pre-baked static scene
    capsule is rendered and moving scene objects will not appear in RGB-D observations.
    """

    dynamic_prim_paths: tuple[str, ...] = ()
    """Ordered prim path expressions matching each link registered in :attr:`dynamic_meshes`.

    Each entry must resolve to one frame per environment (``count == num_envs``) via
    :class:`~isaaclab.sim.views.FrameView` (supported on PhysX, OVPhysX, and Newton). During
    scene-managed updates, world poses of these frames are queried each due step and forwarded to
    SpatialRT as ``dynamic_link_states_w``. Leave empty when supplying ``dynamic_link_states_w``
    manually to :meth:`SpatialRTCamera.render_from_poses`. Defaults to ``()``.
    """

    height: int = 128
    """Image height in pixels. Must be positive. Defaults to 128."""

    width: int = 128
    """Image width in pixels. Must be positive. Defaults to 128."""

    data_types: list[str] = ["rgb", "distance_to_image_plane"]
    """Modalities populated in :attr:`SpatialRTCameraData.output`.

    Supported modalities are ``"rgb"`` and ``"distance_to_image_plane"``. Defaults to both.
    """

    face_res: int = 160
    """Cubemap face resolution in pixels used when :attr:`use_demo_arena` is ``True``.

    Must be positive. Defaults to 160.
    """
