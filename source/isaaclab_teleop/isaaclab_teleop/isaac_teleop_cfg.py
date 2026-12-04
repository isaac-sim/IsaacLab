# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration class for Isaac Capture-based teleoperation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from isaaclab.utils import configclass

from .control_events import TELEOP_CONTROL_CHANNEL_UUID
from .xr_cfg import XrCfg

_CLOUDXR_ENV_DIR = Path(__file__).resolve().parent

CLOUDXR_AVP_ENV: str = str(_CLOUDXR_ENV_DIR / "avp-cloudxr.env")
"""Absolute path to the Apple Vision Pro CloudXR ``.env`` profile (``auto-native``)."""

CLOUDXR_JS_ENV: str = str(_CLOUDXR_ENV_DIR / "cloudxrjs-cloudxr.env")
"""Absolute path to the CloudXR JS (Quest/Pico) ``.env`` profile (``auto-webrtc``)."""

CLOUDXR_STANDALONE_ENV: str = str(_CLOUDXR_ENV_DIR / "cloudxr-standalone.env")
"""Absolute path to the standalone (headless, no XR client) CloudXR ``.env`` profile.

Default profile for teleop scripts run without ``--ovxr``, where Isaac Capture is a
pure input/output transport and creates its own OpenXR session. It forces a
``quest3`` device profile so the CloudXR runtime advertises an OpenXR system with
no client connected, working around ``XR_ERROR_FORM_FACTOR_UNAVAILABLE`` (``-35``).
"""

if TYPE_CHECKING:
    from isaacteleop.retargeting_engine.interface import BaseRetargeter, OutputCombiner
    from isaacteleop.teleop_session_manager import PluginConfig, RetargetingExecutionConfig

    from isaaclab.envs import ManagerBasedRLEnvCfg


@configclass
class XrCameraFeedCfg:
    """Configuration for one camera image panel shown in XR.

    Render-product policy authored for a feed remains on the selected camera
    render product until that prim is replaced or destroyed. Closing the PiP
    panel releases display resources but does not restore prior policy values.
    """

    camera_name: str = MISSING
    """Name of the :class:`~isaaclab.sensors.Camera` in the interactive scene."""

    enabled: bool = True
    """Whether to create and update this feed."""

    enable_dlss_ray_reconstruction: bool | None = None
    """Enable DLSS Ray Reconstruction on this feed's RTX render product.

    ``None`` preserves the render-product default. When ``True``, the teleoperation
    and recording scripts also enable responsive denoising before environment
    construction. The private PiP adapter applies this setting on a best-effort
    basis when binding to a compatible render product. Backends without one keep
    using the Camera-buffer fallback.
    """

    dlss_exec_mode: Literal["performance", "balanced", "quality", "auto", "rtxaa", "manual"] | None = None
    """Optional DLSS execution mode for this feed's RTX render product.

    ``None`` preserves the render-product default. The private PiP adapter applies
    this setting on a best-effort basis when binding to a compatible render product;
    it does not author the value on other render products.
    """

    panel_width_m: float = 0.48
    """Physical panel width [m]."""

    distance_m: float = 0.8
    """Distance in front of the viewer anchor [m].

    This value is unused when :attr:`XrCameraFeedLayoutCfg.placement` is
    ``"world"``.
    """

    offset_m: tuple[float, float] = (0.0, 0.0)
    """Horizontal and vertical panel offset in the selected placement frame [m]."""

    max_update_hz: float = 30.0
    """Maximum provider upload rate [Hz]. Set to zero to update after every rendered frame."""

    label: str | None = None
    """Optional short label shown above the image."""


@configclass
class XrCameraFeedLayoutCfg:
    """Declarative placement and packing for enabled XR camera feeds."""

    mode: Literal["manual", "horizontal", "vertical", "grid"] = "manual"
    """Layout mode. Manual preserves each feed's offset and distance."""

    placement: Literal["viewer_start", "head_locked", "world"] = "viewer_start"
    """Reference frame used to place the panels.

    ``"viewer_start"`` captures the first valid viewer eye position and yaw,
    then leaves the panels fixed in the world. ``"head_locked"`` follows the
    viewer with full pose. ``"world"`` uses :attr:`world_position_m` and
    :attr:`world_orientation_xyzw` as a fixed pose in the Isaac Lab USD stage
    world.
    """

    center_offset_m: tuple[float, float] = (0.0, 0.0)
    """Horizontal and vertical center of an automatic layout [m]."""

    distance_m: float = 0.8
    """Distance of every automatically placed panel from the viewer anchor [m].

    This value is unused when :attr:`placement` is ``"world"``.
    """

    panel_gap_m: float = 0.04
    """Edge-to-edge gap between automatically placed panels [m]."""

    max_columns: int = 2
    """Maximum number of columns in grid mode."""

    world_position_m: tuple[float, float, float] | None = None
    """Layout-plane center in the Isaac Lab USD stage world [m].

    Isaac Lab stages are Z-up. This value is required when :attr:`placement`
    is ``"world"``.
    """

    world_orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    """Panel-local-to-world orientation as a quaternion in ``xyzw`` order.

    Panel local +X is image right, +Y is image up, and +Z points from the
    panel's readable side toward the viewer. Feed and layout offsets are
    applied in the resulting local XY plane.
    """

    use_scene_partition: bool = False
    """Isolate the entire SceneUI root from robot cameras. Defaults to False.

    Preparation disables selected Isaac RTX cameras' environment partitioning before
    environment construction. Binding sets ``showAllPartitionsByDefault=False`` after renderer
    initialization and before creating panels. Other scene cameras must also disable partitioning.
    Geometry starts as shared background; the presenter assigns
    XR and ``/ui`` to the PiP partition and refreshes inheritance when SceneUI children appear.
    Camera configuration is restored after the last prepared session closes; the global setting's
    bind-time value is restored after the last bound session closes, unless changed externally.
    """


@configclass
class IsaacTeleopCfg:
    """Configuration for Isaac Capture-based teleoperation.

    This configuration class defines the parameters needed to create an Isaac Capture
    teleoperation session integrated with Isaac Lab environments.

    The pipeline_builder is a callable that constructs the Isaac Capture retargeting
    pipeline. It should return an OutputCombiner with a single "action" output
    that contains the flattened action tensor (typically via TensorReorderer).

    If the pipeline builder also produces retargeters that should be exposed in
    the tuning UI, the env cfg should call the builder, unpack the results, and
    populate both ``pipeline_builder`` and ``retargeters_to_tune`` explicitly.
    Both fields must be callables (lambdas / functions) so they survive the
    ``deepcopy`` performed by ``@configclass`` on mutable attributes.

    Example:
        .. code-block:: python

            def build_pipeline():
                controllers = ControllersSource(name="controllers")
                se3 = Se3AbsRetargeter(cfg, name="ee_pose")
                # ... connect and flatten with TensorReorderer ...
                pipeline = OutputCombiner({"action": reorderer.output("output")})
                return pipeline, [se3]  # return retargeters separately


            pipeline, retargeters = build_pipeline()
            teleop_cfg = IsaacTeleopCfg(
                xr_cfg=XrCfg(anchor_pos=(0.5, 0.0, 0.5)),
                pipeline_builder=lambda: pipeline,
                retargeters_to_tune=lambda: retargeters,
            )
    """

    xr_cfg: XrCfg = field(default_factory=XrCfg)
    """XR anchor configuration for positioning the user in the simulation.

    This includes anchor position, rotation, and optional dynamic anchoring
    to follow a prim (e.g., robot base) during locomotion tasks.
    """

    xr_camera_feeds: list[XrCameraFeedCfg] = field(default_factory=list)
    """Existing task camera outputs to show as XR image panels.

    The default empty list disables PiP.
    """

    xr_camera_feed_layout: XrCameraFeedLayoutCfg = field(default_factory=XrCameraFeedLayoutCfg)
    """Placement and packing applied to the ordered enabled camera feeds."""

    pipeline_builder: Callable[[], OutputCombiner] = MISSING
    """Callable that builds the Isaac Capture retargeting pipeline.

    The function should return an OutputCombiner with an "action" output
    containing the flattened action tensor matching the Isaac Lab action space.
    Use TensorReorderer to flatten multiple retargeter outputs into a single array.

    To expose retargeters for the tuning UI, populate :attr:`retargeters_to_tune`
    directly when constructing this config rather than encoding them into the
    builder's return value.
    """

    plugins: list[PluginConfig] = field(default_factory=list)
    """List of Isaac Capture plugin configurations.

    Plugins can provide additional functionality like synthetic hand tracking
    from controller inputs.
    """

    sim_device: str = "cuda:0"
    """Torch device string for placing output action tensors."""

    retargeting_execution: RetargetingExecutionConfig | None = None
    """Isaac Capture retargeting execution settings.

    Left as ``None`` by default so that importing and constructing this config
    never requires the optional ``isaacteleop`` package (e.g. on platforms where
    it is not installed). When ``None``, Isaac Lab resolves it at session start to
    Isaac Capture's pipelined, deadline-paced default
    (``RetargetingExecutionConfig(mode="pipelined", pacing=DeadlinePacingConfig(safety_margin_s=0.025))``),
    where ``isaacteleop`` is guaranteed to be available. An MCAP replay without Kit resolves it to
    ``RetargetingExecutionConfig(mode="sync")`` instead, so that every step consumes exactly the next
    recorded frame. Set this explicitly to
    ``RetargetingExecutionConfig(mode="sync")`` for exact current-frame
    retargeting while debugging or comparing behavior.
    """

    teleoperation_active_default: bool = False
    """Whether teleoperation should be active by default when the session starts.

    When ``False`` (the default), the teleop session remains inactive until a
    ``"START"`` command is received from xr_core via the message bus.
    """

    retargeters_to_tune: Callable[[], list[BaseRetargeter]] | None = None
    """Optional callable returning retargeters to expose in the tuning UI.

    Must be a callable (e.g. ``lambda: [retargeter1, retargeter2]``) rather
    than a plain list because ``@configclass`` deep-copies mutable attributes
    and retargeter objects often contain non-picklable C++/SWIG handles.
    Wrapping in a callable makes the value opaque to ``deepcopy``.

    When set and the tuning UI is enabled, the returned retargeters will be
    displayed in the ``MultiRetargeterTuningUIImGui`` window, allowing
    real-time adjustment of their tunable parameters.  Only retargeters that
    have a ``ParameterState`` (i.e. tunable parameters) will appear.

    If ``None``, the tuning UI will not be opened.
    """

    control_channel_uuid: bytes | None = TELEOP_CONTROL_CHANNEL_UUID
    """16-byte UUID for the teleop control message channel.

    Defaults to :data:`~isaaclab_teleop.TELEOP_CONTROL_CHANNEL_UUID`
    (``uuid5(NAMESPACE_DNS, "teleop_command")``), which is the well-known
    channel both the Isaac Lab server and CloudXR JS client use to
    exchange start/stop/reset commands.

    When set, a ``teleop_control_pipeline`` is created automatically
    using :class:`~isaaclab_teleop.teleop_message_processor.TeleopMessageProcessor`
    and :class:`~isaacteleop.teleop_session_manager.DefaultTeleopStateManager`.
    The remote client sends UTF-8 control commands over the OpenXR opaque
    data channel identified by this UUID, and the results are exposed via
    :func:`~isaaclab_teleop.poll_control_events`.

    Set to ``None`` to disable the control channel entirely.
    """

    target_frame_prim_path: str | None = None
    """Optional USD prim path whose world frame becomes the target coordinate
    frame for all output poses.

    The prim must exist when entering the device context. Its Fabric attribute is bound
    once at that point; a missing prim raises :class:`ValueError` before the session starts.
    Each frame reads its current world transform and uses its inverse as the
    ``target_T_world`` rebase matrix in
    :meth:`~isaaclab_teleop.IsaacTeleopDevice.advance`.  An explicit
    ``target_T_world`` argument to :meth:`~isaaclab_teleop.IsaacTeleopDevice.advance`
    takes precedence over this config.

    Typical usage: set to the robot base link prim path so that an IK
    controller receives end-effector poses in the robot's base frame.
    :func:`create_isaac_teleop_device` expands ``{ENV_REGEX_NS}`` when given an ``env_prim_path``.

    Example::

        IsaacTeleopCfg(
            target_frame_prim_path="{ENV_REGEX_NS}/Robot/base_link",
            ...
        )
    """

    app_name: str = "IsaacLabTeleop"
    """Application name for the Isaac Capture session."""

    require_initial_bimanual_hand_tracking: bool = False
    """Wait for both hands to be present before the first environment step.

    An environment or device reset clears the initialization latch. Later
    tracking loss follows the configured retargeting pipeline's behavior.
    """
    prepare_environment: Callable[[ManagerBasedRLEnvCfg], None] | None = None
    """Optional task-owned preparation of the resolved environment configuration.

    The teleoperation launchers (live, replay and recording) call this once, after launcher
    validation and before creating any simulation resources, including the OVXR bootstrap. The hook may rely
    on resolved presets and on the validated runtime selections, such as the physics
    and renderer backends, and must not change them. A task's environment entry point
    may apply the same preparation again, so it must be idempotent. Keep this
    callable's imports safe before simulator startup.

    .. note::

        This hook is experimental and may change or be removed in a future release, for example once
        tasks declare their backend-specific settings through presets.
    """
    action_conditioner: Callable[[Any, Any, dict[str, Any]], Any] | None = None
    """Optional task-owned pre-step action conditioner.

    The callable receives ``(env, action, state)``. The launcher retains the
    state dictionary across active frames and clears it on pause or reset.
    State updates from a frame that fails validation after conditioning are discarded.

    .. note::

        This hook is experimental and may change or be removed in a future release, for example once
        the task's action term conditions its own targets.
    """
    action_validator: Callable[[Any], str | None] | None = None
    """Optional task-owned fail-closed action validator.

    Return ``None`` for a valid action or a concise reason to render without a
    physics step. Validation runs both before and after conditioning.

    .. note::

        This hook is experimental and may change or be removed in a future release, for example once
        the task's action term validates its own targets.
    """
