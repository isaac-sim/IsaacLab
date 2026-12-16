# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Capture session lifecycle management."""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import os
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch

from isaaclab.utils.version import has_kit
from isaaclab.visualizers.base_visualizer import BaseVisualizer

if TYPE_CHECKING:
    from isaacteleop.cloudxr import CloudXRLauncher
    from isaacteleop.oxr import OpenXRSessionHandles
    from isaacteleop.retargeting_engine.interface.execution_events import ExecutionEvents
    from isaacteleop.retargeting_engine_ui import MultiRetargeterTuningUIImGui
    from isaacteleop.teleop_session_manager import TeleopSession

    from .teleop_message_processor import TeleopMessageProcessor

from .control_events import _NO_OP_EVENTS, ControlEvents
from .isaac_teleop_cfg import IsaacTeleopCfg

# Opt-in acceptance of the NVIDIA CloudXR license, mirroring the ``OMNI_KIT_ACCEPT_EULA``
# escape hatch Kit offers for the Omniverse license.
_CXR_ACCEPT_EULA_ENV = "ISAACLAB_CXR_ACCEPT_EULA"
# The spellings ``OMNI_KIT_ACCEPT_EULA`` and the CloudXR prompt itself both accept.
_CXR_ACCEPT_EULA_VALUES = frozenset({"y", "yes", "1"})


def cloudxr_eula_accepted() -> bool:
    """Whether ``ISAACLAB_CXR_ACCEPT_EULA`` opts into the NVIDIA CloudXR license.

    The CloudXR license is separate from the Omniverse one. Without this opt-in the
    runtime prompts for it on stdin, which fails outright when no terminal is attached,
    so headless, container and CI runs cannot start. ``y``, ``yes`` and ``1`` accept it,
    case-insensitively and ignoring surrounding whitespace -- the spellings
    ``OMNI_KIT_ACCEPT_EULA`` and the CloudXR prompt itself both take. Leaving the
    variable unset, or setting any other value, keeps the interactive prompt.

    Every CloudXR launch path shares this helper -- the session lifecycle here and the
    process-scoped launcher in ``teleop_replay_agent.py`` -- so the variable behaves the
    same whichever script starts the runtime.

    Returns:
        Whether the CloudXR license has been accepted up front.
    """
    return os.environ.get(_CXR_ACCEPT_EULA_ENV, "").strip().lower() in _CXR_ACCEPT_EULA_VALUES


def launch_cloudxr_runtime(env_config: str | None) -> tuple[CloudXRLauncher, bool]:
    """Start a CloudXR runtime this process owns, or attach to one that is already serving.

    Left to its default, Isaac Capture's launcher starts a detached service. That service
    keeps serving after the script exits, where it holds the streaming ports and makes the
    next OVXR session fail to start. A runtime started here is owned by the returned
    launcher instead, so :meth:`~isaacteleop.cloudxr.CloudXRLauncher.stop` ends it.

    A runtime that is already serving ``~/.cloudxr``, such as one started with
    ``python -m isaaccapture.cloudxr.service start``, is attached to and keeps running
    after the launcher stops.

    Every CloudXR launch path shares this helper -- the session lifecycle here and the
    process-scoped launcher in ``teleop_replay_agent.py``.

    Args:
        env_config: Path to the CloudXR ``.env`` profile.

    Returns:
        The launcher, and whether it owns the runtime it is connected to.
    """
    from isaacteleop.cloudxr import CloudXRLauncher
    from isaacteleop.cloudxr.runtime import is_runtime_live

    install_dir = Path.home() / ".cloudxr"
    owns_runtime = not is_runtime_live(str(install_dir / "run"))
    launcher = CloudXRLauncher(
        install_dir=str(install_dir),
        env_config=env_config,
        accept_eula=cloudxr_eula_accepted(),
        run_embedded=owns_runtime,
    )
    return launcher, owns_runtime


# The CloudXR runtime accepts at most one of these; setting both is rejected outright.
_CXR_GPU_INDEX_ENV_VARS = ("NV_CXR_GPU_INDEX_CUDA", "NV_CXR_GPU_INDEX_VULKAN")


def _env_file_pins_gpu_index(env_file: str | None) -> bool:
    """Whether a CloudXR ``.env`` profile already selects a GPU index."""
    if not env_file:
        return False
    try:
        with open(env_file, encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        return False
    return any(line.strip().split("=", 1)[0].strip() in _CXR_GPU_INDEX_ENV_VARS for line in lines)


def _renderer_cuda_index() -> int | None:
    """CUDA index the Kit renderer is pinned to, or ``None`` when it is not pinned or Kit is not running."""
    if not has_kit():
        return None
    import carb

    setting = carb.settings.get_settings().get("/renderer/multiGpu/activeCudaGpus")
    if not setting:
        return None
    first = str(setting).split(",")[0].strip()
    return int(first) if first.isdigit() else None


if TYPE_CHECKING:
    from .haptic_feedback import HapticFeedbackCfg


class SupportsDLPack(Protocol):
    """Duck type for objects supporting the DLPack buffer protocol.

    Satisfied by :class:`torch.Tensor`, :class:`numpy.ndarray` (>= 1.22),
    ``wp.array``, CuPy arrays, JAX arrays, and other frameworks.
    """

    def __dlpack__(self, *, stream: Any = ...) -> Any: ...

    def __dlpack_device__(self) -> tuple[int, int]: ...


logger = logging.getLogger(__name__)

_DLDEVICE_CPU = 1

_MAX_PENDING_CLIENT_MESSAGES = 32
"""Bound on host-originated messages awaiting delivery to the XR client.

Small on purpose: these are user-facing notices, so dropping the oldest when a
client never connects is preferable to growing without limit."""

_MAX_CLIENT_MESSAGE_BYTES = 900
"""Maximum encoded size of a single client message [bytes].

Far below the message channel's nominal ``max_message_size`` (64 KiB), because
that figure is not what the transport delivers.  Server-to-client opaque data is
tunnelled as a gamepad haptics event, and nothing in that path fragments: the
payload is serialized into one protobuf, pushed as one input event, and
delivered as one blob.  A message therefore has to fit a single input event,
which is MTU-bound.  Measured empirically at roughly 940 bytes, so this leaves a
small margin.

The framing also caps things well below 64 KiB regardless: the haptics event
carries a ``uint16_t`` size over a 4-byte header, so the representable maximum
is 65531.  A 64 KiB payload overflows that and, with asserts compiled out in
release builds, the size cast wraps rather than failing -- silent corruption
instead of an error.

Oversized payloads are rejected here so they fail loudly at the source.  See
:meth:`~isaaclab_teleop.system_check.SystemCheckResult.to_message`, which
budgets a notice down to fit rather than letting it be dropped."""


def _to_numpy_4x4(mat: np.ndarray | torch.Tensor | SupportsDLPack) -> np.ndarray:
    """Convert a (4, 4) transform to a float32 numpy array.

    Prefers the DLPack buffer protocol (``__dlpack__``) for zero-copy
    interop with torch, warp, cupy, jax, and other frameworks.

    Args:
        mat: A (4, 4) transform matrix.

    Returns:
        A (4, 4) float32 :class:`numpy.ndarray`.
    """
    if isinstance(mat, np.ndarray):
        return np.asarray(mat, dtype=np.float32)
    if isinstance(mat, torch.Tensor):
        return np.asarray(np.from_dlpack(mat.detach().cpu()), dtype=np.float32)
    if hasattr(mat, "__dlpack_device__"):
        device_type, _ = mat.__dlpack_device__()
        if device_type == _DLDEVICE_CPU:
            return np.asarray(np.from_dlpack(mat), dtype=np.float32)
        # Non-CPU DLPack source (e.g. CUDA wp.array): .numpy() typically
        # handles the device-to-host transfer internally.
        if hasattr(mat, "numpy"):
            return np.asarray(mat.numpy(), dtype=np.float32)  # type: ignore[union-attr]
        raise TypeError(f"Cannot convert non-CPU DLPack array of type {type(mat).__name__} to numpy")
    if hasattr(mat, "numpy"):
        return np.asarray(mat.numpy(), dtype=np.float32)  # type: ignore[union-attr]
    return np.asarray(mat, dtype=np.float32)


def _execution_events_to_control(ee: ExecutionEvents) -> ControlEvents:
    """Map TeleopCore :class:`ExecutionEvents` to the script-facing :class:`ControlEvents`."""
    from isaacteleop.retargeting_engine.interface.execution_events import ExecutionState

    if ee.execution_state == ExecutionState.RUNNING:
        is_active: bool | None = True
    elif ee.execution_state in (ExecutionState.PAUSED, ExecutionState.STOPPED):
        is_active = False
    else:
        is_active = None
    return ControlEvents(is_active=is_active, should_reset=ee.reset)


class _ControlKeyListener:
    """Queues one visualizer window's key presses for :meth:`TeleopSessionLifecycle.drain_pressed_keys`.

    Keeps that window's held keys, so key repeat is not a press and a focus loss on one window
    leaves the others alone.
    """

    def __init__(self, pressed: list[int]) -> None:
        self._pressed = pressed
        self._held: set[int] = set()

    def on_key(self, code: str, pressed: bool) -> None:
        from isaacteleop.deviceio_trackers import evdev_code_from_w3c

        evdev_code = evdev_code_from_w3c(code)
        if evdev_code is None:
            return
        if not pressed:
            self._held.discard(evdev_code)
        elif evdev_code not in self._held:
            self._held.add(evdev_code)
            self._pressed.append(evdev_code)

    def on_focus_lost(self) -> None:
        self._held.clear()


class TeleopSessionLifecycle:
    """Manages the Isaac Capture session lifecycle.

    This class is responsible for:

    1. Building the retargeting pipeline from configuration
    2. Adding a parallel ``ControllersSource`` for button-state access
    3. Building the optional ``teleop_control_pipeline`` for headset-driven
       start/stop/reset via a message channel
    4. Acquiring OpenXR handles from Kit's XR bridge extension
    5. Creating, entering, and exiting the ``TeleopSession``
    6. Building external inputs for pipeline leaf nodes (e.g. world-to-anchor transform)
    7. Stepping the session and extracting the flattened action tensor
    8. Managing the optional retargeting tuning UI
    9. Feeding the pipeline's keyboards from the focused visualizer windows
    """

    WORLD_T_ANCHOR_INPUT_NAME = "world_T_anchor"
    """Well-known name for the ValueInput node that receives the
    world-to-XR-anchor 4x4 transform matrix."""

    HAPTIC_FORCE_LEFT_INPUT_NAME = "_haptic_force_left"
    """Well-known name for the ValueInput leaf feeding the left-hand contact
    force (a ``TactileVector`` of ``num_taxels`` values) into the haptic sink subgraph."""

    HAPTIC_FORCE_RIGHT_INPUT_NAME = "_haptic_force_right"
    """Well-known name for the ValueInput leaf feeding the right-hand contact force."""

    _CONTROLLER_RIGHT_KEY = "_controller_right"
    """Internal pipeline output key for the right controller ``TensorGroup``."""

    _CONTROLLER_LEFT_KEY = "_controller_left"
    """Internal pipeline output key for the left controller ``TensorGroup``.
    Only chained when debug visualization is enabled."""

    HAND_LEFT_KEY = "hand_left"
    """Pipeline output key for left-hand presence when ``HandsSource`` exists."""

    HAND_RIGHT_KEY = "hand_right"
    """Pipeline output key for right-hand presence when ``HandsSource`` exists."""

    _STEP_FAILURE_RESTART_COOLDOWN_S = 1.0
    """Minimum delay [s] before recreating the session after a step failure
    while the XR session is still active (i.e. a retargeting pipeline error,
    not an external XR teardown).  The async retarget worker dies permanently
    on any pipeline exception, so session re-entry is the only recovery; the
    cooldown prevents a persistent data error (e.g. degenerate tracking
    input) from churning teardown/restart cycles every frame."""

    def __init__(
        self,
        cfg: IsaacTeleopCfg,
        cloudxr_env_file: str | None = None,
        auto_launch_cloudxr: bool = True,
        use_kit_xr_bridge: bool = True,
        mcap_record_path: str | None = None,
        mcap_replay_path: str | None = None,
        enable_debug_visualization: bool = False,
        haptic_cfg: HapticFeedbackCfg | None = None,
        visualizers: Sequence[BaseVisualizer] = (),
        *,
        external_oxr_handles_provider: Callable[[], OpenXRSessionHandles | None] | None = None,
        ovxr_session: bool = False,
    ):
        """Initialize the session lifecycle manager.

        Args:
            cfg: Configuration for Isaac Capture settings.
            cloudxr_env_file: Optional path to a CloudXR ``.env`` file.
                When provided, the CloudXR runtime is launched automatically
                during :meth:`start` (unless *auto_launch_cloudxr* is
                ``False``).  When ``None``, no CloudXR runtime is launched.
            auto_launch_cloudxr: Whether to auto-launch the CloudXR runtime
                when *cloudxr_env_file* is set.  Ignored when
                *cloudxr_env_file* is ``None``.
            use_kit_xr_bridge: Whether to source the live session's OpenXR
                handles from Kit's XR bridge (``isaacsim.kit.xr.teleop.bridge``).
                When ``True`` (the default) the session waits for Kit's XR
                system -- the full XR rendering / anchor path.  When ``False``
                the session runs *standalone*: it skips the Kit XR bridge
                entirely and lets ``isaacteleop`` create and own its own OpenXR
                session through the CloudXR runtime, so teleop I/O works
                headless without Kit XR rendering.  Ignored in replay mode
                (which never touches the XR runtime).
            external_oxr_handles_provider: Optional callback returning handles
                borrowed from an external OVXR context. Requires
                ``use_kit_xr_bridge=False`` and defers session creation while
                the callback returns ``None``.
            ovxr_session: Whether an application-owned OVXR context presents
                the session, including replay without borrowed handles.  A
                failed session exit is then reported and latched rather than
                suppressed as Kit XR teardown.
            mcap_record_path: Optional path to an MCAP file the live teleop
                session should be recorded into.  Mutually exclusive with
                *mcap_replay_path*.  Debug-grade only -- see the Isaac Lab
                teleop migration doc for the limitations of the produced
                file (no per-episode segmentation, no world-frame anchor,
                etc.).
            mcap_replay_path: Optional path to an MCAP file to replay.  When
                set, the session runs in :class:`SessionMode.REPLAY` with no
                OpenXR connection and feeds the recorded tracker stream
                through the pipeline.  Mutually exclusive with
                *mcap_record_path*.
            enable_debug_visualization: Whether the tracking debug outputs
                (hand joints, controller poses) are chained into the session
                outputs when enabled at :meth:`start` time.  When ``False``
                (the default), the pipeline carries no visualization overhead.
            haptic_cfg: Optional haptic-feedback configuration.  When provided,
                per-hand output vectors pushed via :meth:`push_haptic` are
                rendered on the configured device (controller, glove, ...).
                ``None`` disables haptics entirely.
            visualizers: Live sequence of windows supplying keyboard input. Pass ``sim.visualizers``;
                the default empty sequence disables window input.

        Raises:
            ValueError: If both *mcap_record_path* and *mcap_replay_path*
                are provided.
        """
        if mcap_record_path is not None and mcap_replay_path is not None:
            raise ValueError(
                "mcap_record_path and mcap_replay_path are mutually exclusive; "
                "set at most one to switch the session between LIVE recording and REPLAY playback."
            )
        if external_oxr_handles_provider is not None and use_kit_xr_bridge:
            raise ValueError("An external OpenXR handle provider requires use_kit_xr_bridge=False")
        if external_oxr_handles_provider is not None and mcap_replay_path is not None:
            raise ValueError("An external OpenXR handle provider is incompatible with replay mode")

        self._cfg = cfg
        self._device = torch.device(cfg.sim_device)
        self._cloudxr_env_file = cloudxr_env_file
        self._auto_launch_cloudxr = auto_launch_cloudxr
        self._use_kit_xr_bridge = use_kit_xr_bridge
        self._external_oxr_handles_provider = external_oxr_handles_provider
        self._mcap_record_path = mcap_record_path
        self._mcap_replay_path = mcap_replay_path
        self._is_replay = mcap_replay_path is not None
        self._latches_exit_failures = ovxr_session or external_oxr_handles_provider is not None
        self._enable_debug_visualization = enable_debug_visualization

        # Haptic feedback (optional): when configured, start() builds a
        # HapticSink subgraph and step() feeds the latest per-hand output
        # vector into it via the external-input mechanism.
        self._haptic_cfg = haptic_cfg
        self._haptic_sink = None
        self._haptic_tracker = None
        self._haptic_num_taxels = haptic_cfg.num_taxels if haptic_cfg is not None else 0
        self._haptic_forces: dict[str, np.ndarray] = {
            "left": np.zeros(self._haptic_num_taxels, dtype=np.float32),
            "right": np.zeros(self._haptic_num_taxels, dtype=np.float32),
        }

        # Session state (populated during start)
        self._session: TeleopSession | None = None
        self._session_cleanup_error: BaseException | None = None
        self._pipeline = None
        self._teleop_control_pipeline = None
        self._message_processor: TeleopMessageProcessor | None = None
        # Outbound (host -> client) half of the control channel. Handed to the
        # MessageChannelSource when the control pipeline is built; the source
        # drains it on every poll once the channel is connected. Created here so
        # messages can be queued before the pipeline exists (e.g. the startup
        # workstation check, which runs before the session is built).
        self._pending_client_messages: collections.deque[bytes] = collections.deque(maxlen=_MAX_PENDING_CLIENT_MESSAGES)
        self._last_right_controller = None
        self._last_left_controller = None
        self._last_step_result: dict | None = None
        self._last_control_events = _NO_OP_EVENTS
        self._last_control_event_frame_id: int | None = None
        self._session_start_deferred_logged = False
        # Monotonic deadline gating session re-creation after a step failure
        self._restart_holdoff_until = 0.0
        # Fallback for host-initiated resets when no control pipeline is configured
        self._pending_reset = False
        # Host notifications belong to the retargeting graph, not the control channel.
        # The worker consumes them only when it actually executes that graph.
        self._retargeter_reset_lock = threading.Lock()
        self._retargeter_reset_pending = False
        self._retargeter_reset_frame_id: int | None = None
        self._retargeter_reset_cutoff_ns = 0
        self._retargeter_last_submission_ns = 0

        # Keep the supplied live sequence so windows initialized later can join the session.
        self._visualizers = visualizers
        self._keyboard_attachments: dict[BaseVisualizer, ExitStack] = {}
        self._pipeline_keyboards: list[Any] | None = None  # found once per session
        self._pressed_keys: list[int] = []

        # CloudXR runtime launcher (created in start if configured, stopped in stop)
        self._cloudxr_launcher: CloudXRLauncher | None = None
        # False while attached to a runtime another process started; stop() leaves that one serving.
        self._owns_cloudxr_runtime = False

        # Retargeting tuning UI (created in start, closed in stop)
        self._retargeting_ui_ctx: MultiRetargeterTuningUIImGui | None = None
        self._retargeting_ui = None

        # Replay sessions never talk to Kit's XR system, and standalone sessions
        # (``use_kit_xr_bridge=False``) deliberately bypass it, so skip all XR
        # extension subscriptions in both cases; they would only generate noise,
        # could mis-fire if a parallel live session ever toggled /xr/enabled, and
        # in standalone mode would pull in the Kit XR rendering extensions we are
        # trying to avoid.
        if not self._is_replay and self._use_kit_xr_bridge:
            try:
                # Importing bridge also performs polyfill of missing omni.kit.xr.system.openxr functions.
                import isaacsim.kit.xr.teleop.bridge as bridge

                subscribe_required_extensions = getattr(bridge, "subscribe_required_extensions", None)
                if callable(subscribe_required_extensions):
                    self._required_extensions_subscription = subscribe_required_extensions(
                        self._on_request_required_extensions
                    )
                else:
                    logger.info(
                        "isaacsim.kit.xr.teleop.bridge.subscribe_required_extensions not available; "
                        "skipping required extensions subscription"
                    )
            except (ImportError, ModuleNotFoundError):
                logger.info(
                    "isaacsim.kit.xr.teleop.bridge not available; Isaac Capture will create its own OpenXR session"
                )

            try:
                import carb.settings

                # Subscribe to the setting (may not fire when Kit closes; see pre-shutdown below)
                self._xr_enabled_subscription = carb.settings.get_settings().subscribe_to_node_change_events(
                    "/xr/enabled",
                    self._on_xr_enabled_changed,
                )
            except (ImportError, ModuleNotFoundError):
                logger.info("carb.settings not available; Isaac Capture will not be able to detect XR enabled state")

        # Pre-shutdown is still wanted in replay mode so the MCAP writer/reader
        # gets a chance to flush before Kit tears down its event loop.
        try:
            import omni.kit.app
            from carb.eventdispatcher import get_eventdispatcher

            # carb can be importable while no Kit app is running -- standalone
            # and headless use, and any process that imports the package without
            # starting Kit. The dispatcher is None there, so check before use:
            # the import guard below only covers a missing module, not a missing
            # app, and calling observe_event() on None aborts construction.
            dispatcher = get_eventdispatcher()
            if dispatcher is None:
                logger.info("No Kit event dispatcher; Isaac Capture will not clean up on Kit close")
            else:
                # Subscribe to Kit pre-shutdown so we tear down our session before XRCore
                # tears down the OpenXR instance/session (XRCore uses order=0; lowest runs first).
                # The /xr/enabled setting often does not fire on close, so this is required.
                self._pre_shutdown_subscription = dispatcher.observe_event(
                    event_name=omni.kit.app.GLOBAL_EVENT_PRE_SHUTDOWN,
                    on_event=self._on_pre_shutdown,
                    observer_name="Isaac Capture session lifecycle",
                    order=-100,
                )
        except (ImportError, ModuleNotFoundError):
            logger.info("omni.kit.app/carb.eventdispatcher not available; Isaac Capture will not clean up on Kit close")

    @property
    def is_active(self) -> bool:
        """Whether the teleop session is currently running."""
        return self._session is not None and not self.session_cleanup_failed

    @property
    def session_cleanup_failed(self) -> bool:
        """Whether native/session drain failed and further use is prohibited."""
        return self._session_cleanup_error is not None

    @property
    def pipeline(self):
        """The retargeting pipeline, or ``None`` if not yet built."""
        return self._pipeline

    @property
    def last_right_controller(self):
        """Right controller ``TensorGroup`` from the most recent step, or ``None``.

        The ``TensorGroup`` follows the ``ControllerInput`` schema.  Button
        fields can be read by index (e.g. index 4 = ``primary_click``,
        index 11 = ``is_active``).
        """
        return self._last_right_controller

    @property
    def last_left_controller(self):
        """Left controller ``TensorGroup`` from the most recent step, or ``None``.

        Only populated when debug visualization was enabled at session start;
        the left controller is not part of the default pipeline outputs.
        """
        return self._last_left_controller

    @property
    def last_step_result(self) -> dict | None:
        """Full pipeline output from the most recent :meth:`step`, or ``None``.

        Contains at least ``"action"`` and the right-controller entry.
        :attr:`HAND_LEFT_KEY` and :attr:`HAND_RIGHT_KEY` are included whenever
        a ``HandsSource`` exists; a user pipeline may explicitly provide those
        outputs after applying a validity policy. Controller-left and visual
        updates remain debug-only.
        """
        return self._last_step_result

    @property
    def has_control_channel(self) -> bool:
        """Whether a message-channel-based control pipeline is configured."""
        return self._message_processor is not None

    @property
    def last_control_events(self) -> ControlEvents:
        """Control events from the most recent :meth:`step`.

        Reset is an edge-triggered event. In pipelined execution, multiple app
        steps can return the same completed retargeting frame, so the event is
        latched by returned frame ID and emitted only on its first return.
        """
        return self._last_control_events

    def request_reset(self, pause: bool = False) -> None:
        """Schedule a reset for the next pipeline step.

        When a control pipeline is configured, the reset flows through
        :meth:`TeleopMessageProcessor.inject_reset` so
        :class:`~isaacteleop.teleop_session_manager.DefaultTeleopStateManager`
        processes it normally.  Otherwise falls back to an
        ``execution_events`` override on the next :meth:`step` call.

        If the control channel already processed a reset this frame,
        this method is a no-op to avoid a redundant second reset pulse.

        Args:
            pause: When ``True``, also pause a running session (operator reset);
                defaults to ``False`` for a host reset that keeps teleop running.
        """
        if self.last_control_events.should_reset:
            return
        if self._message_processor is not None:
            self._message_processor.inject_reset(pause=pause)
        else:
            self._pending_reset = True

    def notify_reset(self) -> None:
        """Reset main-pipeline retargeters on their next execution without emitting a control event.

        Unlike :meth:`request_reset`, this reports a reset the environment has
        already performed. It leaves operator commands and execution state intact.
        The notification survives dropped pipelined submissions; a worker consumes
        it only while executing the main graph with post-notification external inputs.
        Multiple pending notifications coalesce.
        Call from the application thread after resetting the environment. Actions
        from requests submitted before this notification are withheld until a newer
        result arrives; operator control events remain available throughout.
        """
        with self._retargeter_reset_lock:
            self._retargeter_reset_pending = True
            self._retargeter_reset_cutoff_ns = max(time.monotonic_ns(), self._retargeter_last_submission_ns)
            self._retargeter_reset_frame_id = (
                self._session.last_step_info.submitted_frame_id if self._session is not None else None
            )

    def request_start(self) -> None:
        """Locally drive the teleop state machine toward RUNNING (headset-free start).

        Injects a ``"start"`` command into
        :meth:`TeleopMessageProcessor.inject_command` so
        :class:`~isaacteleop.teleop_session_manager.DefaultTeleopStateManager`
        transitions to RUNNING without an XR client. No-op when no control
        pipeline is configured.
        """
        if self._message_processor is not None:
            self._message_processor.inject_command("start")

    def request_stop(self) -> None:
        """Locally drive the teleop state machine to PAUSED (headset-free stop).

        Injects a ``"stop"`` command into
        :meth:`TeleopMessageProcessor.inject_command`. No-op when no control
        pipeline is configured.
        """
        if self._message_processor is not None:
            self._message_processor.inject_command("stop")

    # ------------------------------------------------------------------
    # Lifecycle: start / stop
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Build the pipeline and attempt to start the session.

        If a CloudXR env file was provided and auto-launch is enabled,
        the CloudXR runtime and WSS proxy are launched first.

        Builds the retargeting pipeline, wraps it with a parallel
        ``ControllersSource`` for button-state access, builds the optional
        ``teleop_control_pipeline`` for message-channel control, attempts
        to acquire OpenXR handles, and opens the retargeting tuning UI if
        retargeters are configured.

        If the OpenXR handles are not yet available (e.g. user hasn't clicked
        "Start AR"), session creation is deferred and will be retried on each
        :meth:`step` call.
        """
        if self._session_cleanup_error is not None:
            raise self._session_cleanup_error
        # Measure the workstation before anything expensive starts. Any notice is
        # queued now and delivered when the client connects. The queue is not
        # cleared here: send_client_message promises that messages queued before
        # the session is built still arrive, and callers can queue between
        # construction and this call -- start() runs from __enter__, which the
        # teleop scripts reach hundreds of lines after building the device.
        # Prior-session state is cleared by stop() instead.
        # Skipped in replay: there is no live operator to warn.
        if not self._is_replay:
            self._run_system_check()

        # Silence the OpenXR runtime's per-call error messages in this process; set
        # OXR_NO_PRINTING=false to see them again. Must be set before Kit loads the runtime.
        os.environ.setdefault("OXR_NO_PRINTING", "true")

        # CloudXR is per-run, not per-mode: when the caller passes a profile
        # we spawn the runtime so a real client has something to attach to.
        # This is true for live recording (operator wears the headset) and
        # for spectate-on-replay (operator wears the headset to view a
        # captured trajectory). Pure CI replay leaves cloudxr_env_file at
        # None and gets the previous no-launcher behavior.
        if self._cloudxr_env_file is not None:
            self._ensure_cloudxr_runtime()

        user_pipeline = self._cfg.pipeline_builder()
        self._session_start_deferred_logged = False
        self._last_right_controller = None
        self._last_left_controller = None
        self._last_step_result = None
        self._last_control_events = _NO_OP_EVENTS
        self._last_control_event_frame_id = None

        self._pipeline = self._build_combined_pipeline(user_pipeline)
        self._pressed_keys.clear()
        self._pipeline_keyboards = None

        # Build the optional haptic sink. It reuses the button-controller
        # tracker so no additional ControllersSource (and thus no duplicate
        # OpenXR action-set attachment) is introduced. Skipped in replay mode:
        # there is no live controller to vibrate during scripted MCAP playback.
        self._haptic_sink = (
            self._build_haptic_sink(self._button_controllers)
            if self._haptic_cfg is not None and not self._is_replay
            else None
        )

        # Build the optional teleop_control_pipeline for message-channel control.
        # Live and replay both build it: in replay mode the underlying
        # MessageChannelTracker is fed by TeleopCore's
        # ReplayMessageChannelTrackerImpl from the recorded
        # ``_teleop_control_source`` channel, so START / STOP / RESET edges
        # surface through ``poll_control_events`` the same way they do live.
        self._teleop_control_pipeline = None
        self._message_processor = None
        if self._cfg.control_channel_uuid is not None:
            self._teleop_control_pipeline, self._message_processor = self._build_control_pipeline(
                self._cfg.control_channel_uuid
            )

        # Try to start the session now; it may be deferred
        self._try_start_session()

        # Open the retargeting tuning UI and keep it alive until stop()
        retargeters = self._cfg.retargeters_to_tune() if self._cfg.retargeters_to_tune else []
        if retargeters:
            from isaacteleop.retargeting_engine_ui import MultiRetargeterTuningUIImGui

            print("Opening Retargeting UI...")
            self._retargeting_ui_ctx = MultiRetargeterTuningUIImGui(retargeters, title="Hand Retargeting Tuning")
            self._retargeting_ui = self._retargeting_ui_ctx.__enter__()

        # A failed start never reaches the device's context-manager cleanup.
        self._attach_keyboards()

    def stop(self, exc_type=None, exc_val=None, exc_tb=None) -> None:
        """Shut down the session and clean up resources.

        Closes the retargeting tuning UI and exits the ``TeleopSession``
        context manager.  If the underlying OpenXR session was already torn
        down externally (e.g. "Stop AR"), cleanup errors are suppressed.

        A retargeting UI failure does not skip session cleanup; it propagates
        afterwards, or is attached to the caller's original exception. For an OVXR
        session, including OVXR replay, a failed session exit is not suppressed:
        it is reported the same way and latched, and the lifecycle prohibits
        reuse or restart. The retained session reference does not prove native
        drain; the application must not release borrowed resources or stop the
        runtime after that failure.

        Args:
            exc_type: Exception type (for context manager protocol).
            exc_val: Exception value.
            exc_tb: Exception traceback.
        """
        self._detach_keyboards()
        self._pressed_keys.clear()

        error = exc_val

        def record_failure(cleanup_error: BaseException) -> None:
            nonlocal error
            if error is None:
                error = cleanup_error
            else:
                error.add_note(f"Isaac Capture cleanup failed: {cleanup_error!r}")

        # Close the retargeting tuning UI first
        # A UI failure must not prevent native/session cleanup.
        if self._retargeting_ui_ctx is not None:
            try:
                self._retargeting_ui_ctx.__exit__(exc_type, exc_val, exc_tb)
            except BaseException as cleanup_error:
                record_failure(cleanup_error)
            else:
                self._retargeting_ui_ctx = None
                self._retargeting_ui = None

        if self._session is not None:
            if self._session_cleanup_error is not None:
                if self._session_cleanup_error is not exc_val:
                    record_failure(self._session_cleanup_error)
                if exc_val is None:
                    raise error
                return
            try:
                self._session.__exit__(exc_type, exc_val, exc_tb)
            except BaseException as e:
                if self._latches_exit_failures:
                    # OVXR replay failures are terminal; borrowed resources also require a proven drain.
                    self._session_cleanup_error = e
                    record_failure(e)
                    if exc_val is None:
                        raise error
                    return
                if not isinstance(e, Exception):
                    raise
                # The OpenXR session may have already been torn down externally
                # (e.g. user clicked "Stop AR"), so destroying spaces/action
                # sets will fail with XR_ERROR_HANDLE_INVALID.  This is
                # expected and safe to suppress.
                logger.debug(f"Suppressed error during Isaac Capture session cleanup: {e}")
            self._session = None

        # Always clear pipeline state (session may never have been created if
        # OpenXR handles were never available).
        self._pipeline = None
        self._teleop_control_pipeline = None
        self._message_processor = None
        with self._retargeter_reset_lock:
            self._retargeter_reset_pending = False
            self._retargeter_reset_frame_id = None
            self._retargeter_reset_cutoff_ns = 0
            self._retargeter_last_submission_ns = 0
        self._last_step_result = None
        self._last_left_controller = None
        self._last_control_events = _NO_OP_EVENTS
        self._last_control_event_frame_id = None
        self._haptic_sink = None
        self._haptic_tracker = None
        # Undelivered notices belong to the session that queued them; a later
        # start() re-runs its own checks rather than replaying stale ones.
        self._pending_client_messages.clear()

        if self._cloudxr_launcher is not None:
            try:
                self._cloudxr_launcher.stop()
            except RuntimeError:
                logger.warning("CloudXR runtime process could not be terminated; handle retained for atexit cleanup")
            else:
                self._cloudxr_launcher = None
                if self._owns_cloudxr_runtime:
                    logger.info("CloudXR runtime stopped")
                else:
                    logger.info("Left the CloudXR runtime as it was; this session did not start it")

        if exc_val is None and error is not None:
            raise error
        logger.info("Isaac Capture session ended")

    # ------------------------------------------------------------------
    # Pipeline construction and hand debug outputs
    # ------------------------------------------------------------------

    def _build_combined_pipeline(self, user_pipeline):
        """Wrap the user pipeline with the session-internal outputs.

        Combines the user pipeline's ``action`` output with a parallel
        ``ControllersSource`` for button polling and, optionally, the debug
        visualization outputs: the left controller (the right one is always
        chained for button polling) and, when the pipeline contains a
        ``HandsSource``, the hand outputs.

        Args:
            user_pipeline: The pipeline returned by the configured
                ``pipeline_builder()``.

        Returns:
            An ``OutputCombiner`` ready for ``TeleopSessionConfig``.
        """
        from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource
        from isaacteleop.retargeting_engine.interface import ComputeContext, OutputCombiner, RetargeterIO
        from isaacteleop.retargeting_engine.interface.retargeter_core_types import ExecutionCache, GraphTime

        # Forward every output the user pipeline declares, not just "action", so the
        # device can read the others (e.g. the SpaceMouse buttons) from last_step_result.
        pipeline_outputs: dict[str, Any] = {name: user_pipeline.output(name) for name in user_pipeline.output_types()}

        # Stored on self so start() can reuse this ControllersSource's tracker for
        # the haptic sink, avoiding a second controller action-set attachment.
        self._button_controllers = ControllersSource("_button_controllers")
        pipeline_outputs[self._CONTROLLER_RIGHT_KEY] = self._button_controllers.output(ControllersSource.RIGHT)
        self._chain_hand_presence_outputs(user_pipeline, pipeline_outputs)
        if self._enable_debug_visualization:
            pipeline_outputs[self._CONTROLLER_LEFT_KEY] = self._button_controllers.output(ControllersSource.LEFT)
        lifecycle = self
        completed_caches: weakref.WeakSet[ExecutionCache] = weakref.WeakSet()

        class _HostResetOutputCombiner(OutputCombiner):
            """Deliver host notifications at Capture's public pipeline execution boundary.

            Passing execution_events to TeleopSession.step would bypass operator
            controls. Override the root pipeline's public execution methods so
            the normal and shared-cache sink paths reset retargeters while
            preserving the control context that Capture returns to the host.
            """

            def execute_pipeline(
                self, inputs: dict[str, RetargeterIO], context: ComputeContext | None = None
            ) -> RetargeterIO:
                if context is None:
                    context = ComputeContext()
                return self.execute_pipeline_with_cache(ExecutionCache(inputs, context))

            def execute_pipeline_with_cache(self, cache: ExecutionCache) -> RetargeterIO:
                # Reusing this completed frame must not consume a newer notification.
                # Track our executions without depending on Capture's internal cache keys.
                if cache in completed_caches:
                    return super().execute_pipeline_with_cache(cache)
                # Lab stamps each request before capturing external transforms.
                # An older queued request must not consume a newer reset and
                # initialize stateful retargeters in the previous coordinate frame.
                submission_ns = cache.context.graph_time.real_time_ns
                with lifecycle._retargeter_reset_lock:
                    reset = (
                        lifecycle._retargeter_reset_pending and submission_ns > lifecycle._retargeter_reset_cutoff_ns
                    )
                    if reset:
                        lifecycle._retargeter_reset_pending = False
                # Preserve Capture's compute-time clock for retargeters and sinks;
                # the host timestamp is only provenance for the admission check.
                now_ns = time.monotonic_ns()
                cache.context.graph_time = GraphTime(
                    sim_time_ns=cache.context.graph_time.sim_time_ns, real_time_ns=now_ns
                )
                if not reset:
                    result = super().execute_pipeline_with_cache(cache)
                    completed_caches.add(cache)
                    return result

                context = cache.context
                cache.context = dataclasses.replace(
                    context, execution_events=dataclasses.replace(context.execution_events, reset=True)
                )
                try:
                    result = super().execute_pipeline_with_cache(cache)
                    completed_caches.add(cache)
                    return result
                except BaseException:
                    with lifecycle._retargeter_reset_lock:
                        lifecycle._retargeter_reset_pending = True
                    raise
                finally:
                    # Capture publishes the original control context, so a host
                    # notification cannot echo back as an operator reset command.
                    cache.context = context

        return _HostResetOutputCombiner(pipeline_outputs)

    # ------------------------------------------------------------------
    # Keyboards
    # ------------------------------------------------------------------

    def _attach_keyboards(self) -> None:
        """Feed the pipeline's keyboards and the operator's key presses from the visualizer windows.

        Called at start and on each step, since visualizer windows can open after the session starts;
        windows already attached are skipped. While the pipeline has a keyboard, each visualizer's
        keyboard camera movement is turned off.
        """
        if self._pipeline is None or self._is_replay:
            return
        if self._pipeline_keyboards is None:
            from isaacteleop.retargeting_engine.deviceio_source_nodes import KeyboardSource, find_sources

            self._pipeline_keyboards = find_sources(self._pipeline, KeyboardSource)
        keyboards = self._pipeline_keyboards
        for visualizer in self._visualizers:
            # a visualizer without a window that reports keys has no source
            source = visualizer.key_event_source
            if source is None or visualizer in self._keyboard_attachments:
                continue
            # attached even if this fails, so a failing window is not retried every step
            self._keyboard_attachments[visualizer] = ExitStack()
            try:
                with self._keyboard_attachments[visualizer] as attachments:
                    for keyboard in keyboards:
                        attachments.callback(keyboard.attach(source, capture=False).close)
                    if keyboards:
                        attachments.callback(visualizer.set_camera_keys_enabled, True)
                        visualizer.set_camera_keys_enabled(False)
                    listener = _ControlKeyListener(self._pressed_keys)
                    attachments.callback(source.add_key_listener(listener.on_key, listener.on_focus_lost).close)
                    self._keyboard_attachments[visualizer] = attachments.pop_all()
            except Exception as e:
                logger.warning(f"Keyboard input from {type(visualizer).__name__} is unavailable: {e}")
                continue
            logger.info(f"Isaac Capture keyboard input from {type(visualizer).__name__}")

    def _detach_keyboards(self) -> None:
        """Detach every visualizer window, releasing held keys and restoring keyboard camera movement."""
        attachments, self._keyboard_attachments = self._keyboard_attachments, {}
        for attachment in attachments.values():
            try:
                attachment.close()
            except Exception as e:
                logger.debug(f"Suppressed error detaching a visualizer keyboard: {e}")
        self._pipeline_keyboards = None

    def drain_pressed_keys(self) -> list[int]:
        """Evdev codes of the keys pressed in the visualizer windows since the last call, in order.

        Each press is returned once, whatever the retargeting execution mode; key repeat is not a
        press. Presses from before the session started or stopped are dropped.
        """
        pressed = list(self._pressed_keys)
        self._pressed_keys.clear()
        return pressed

    @staticmethod
    def _chain_hand_presence_outputs(user_pipeline, pipeline_outputs: dict) -> None:
        """Chain explicit filtered hand outputs or auto-discover raw source outputs.

        A user pipeline may expose its own ``hand_left`` / ``hand_right``
        outputs when validity or another application-neutral policy must be
        applied before session safety observes presence. Otherwise walk the
        leaf nodes and retain the legacy raw ``HandsSource`` behavior.

        Args:
            user_pipeline: The pipeline returned by ``pipeline_builder()``.
            pipeline_outputs: Mutable mapping of output name to
                ``OutputSelector`` being assembled for the ``OutputCombiner``.
        """
        from isaacteleop.retargeting_engine.deviceio_source_nodes import HandsSource

        output_types = user_pipeline.output_types()
        hand_keys = (TeleopSessionLifecycle.HAND_LEFT_KEY, TeleopSessionLifecycle.HAND_RIGHT_KEY)
        if all(key in output_types for key in hand_keys):
            for key in hand_keys:
                pipeline_outputs[key] = user_pipeline.output(key)
            logger.debug("Chained explicit pipeline hand-presence outputs")
            return

        # HandsSource owns its HandTracker; the tracker API has no reverse
        # source-node lookup, so use the graph's public leaf discovery API.
        for leaf in user_pipeline.get_leaf_nodes():
            if isinstance(leaf, HandsSource):
                pipeline_outputs[TeleopSessionLifecycle.HAND_LEFT_KEY] = leaf.output(HandsSource.LEFT)
                pipeline_outputs[TeleopSessionLifecycle.HAND_RIGHT_KEY] = leaf.output(HandsSource.RIGHT)
                logger.debug(f"Auto-discovered HandsSource '{leaf.name}'; chained raw hand-presence outputs")
                return
        logger.debug("No HandsSource found in the teleop pipeline; raw hand presence unavailable")

    # ------------------------------------------------------------------
    # Control pipeline construction
    # ------------------------------------------------------------------

    def _build_control_pipeline(self, channel_uuid: bytes) -> tuple[Any, TeleopMessageProcessor]:
        """Build a ``teleop_control_pipeline`` from a message channel UUID.

        Wires the inbound half, ``MessageChannelSource`` ->
        :class:`TeleopMessageProcessor` ->
        :class:`~isaacteleop.teleop_session_manager.DefaultTeleopStateManager`,
        The same ``MessageChannelTracker`` carries the outbound half, so the
        client sees a single bidirectional channel under *channel_uuid*.
        Host-originated messages are queued by :meth:`send_client_message` and
        flushed by the source once the channel reports ``CONNECTED``.

        Args:
            channel_uuid: 16-byte UUID for the OpenXR opaque data channel.

        Returns:
            A ``(teleop_control_pipeline, message_processor)`` tuple.
        """
        import isaacteleop.deviceio as deviceio
        from isaacteleop.retargeting_engine.deviceio_source_nodes import MessageChannelSource
        from isaacteleop.teleop_session_manager import DefaultTeleopStateManager

        from .teleop_message_processor import TeleopMessageProcessor

        # Build the source directly rather than via ``message_channel_config``:
        # the factory owns the outbound queue internally, and the lifecycle needs
        # a handle on it to enqueue host-originated messages (see
        # :meth:`send_client_message`).  The paired ``MessageChannelSink`` is
        # deliberately not built -- it is a plain ``BaseRetargeter``, not an
        # ``IDeviceIOSink``, so it cannot go in ``TeleopSessionConfig(sinks=...)``,
        # and it is unnecessary here: the sink's only job is to append to this
        # same queue, which the source drains on every ``poll_tracker``.
        #
        # The source name must stay ``_teleop_control_source``: replay sessions
        # match the recorded channel by that name.
        tracker = deviceio.MessageChannelTracker(channel_uuid, "", _MAX_CLIENT_MESSAGE_BYTES)
        source = MessageChannelSource("_teleop_control_source", tracker, self._pending_client_messages)

        processor = TeleopMessageProcessor(name="_teleop_msg_processor")
        processor_graph = processor.connect({processor.INPUT_MESSAGES: source.output("messages_tracked")})

        state_manager = DefaultTeleopStateManager(name="_teleop_state")
        teleop_control_pipeline = state_manager.connect(
            {
                state_manager.INPUT_KILL: processor_graph.output("kill"),
                state_manager.INPUT_RUN_TOGGLE: processor_graph.output("run_toggle"),
                state_manager.INPUT_RESET: processor_graph.output("reset"),
            }
        )

        return teleop_control_pipeline, processor

    # ------------------------------------------------------------------
    # Haptic feedback
    # ------------------------------------------------------------------

    def _build_haptic_sink(self, controllers_source):
        """Build the haptic sink subgraph that renders the per-hand signal.

        The lifecycle owns the generic part: per hand, a ``ValueInput`` carrying a
        ``TactileVector(num_taxels)`` fed each step from :attr:`_haptic_forces`.
        The device-specific part -- the retargeter (signal -> device format) and
        the ``IHapticDevice`` behind the ``HapticSink`` -- is delegated to the
        concrete :meth:`~isaaclab_teleop.HapticFeedbackCfg.build_sink`, so the
        lifecycle stays backend-agnostic (controller, glove, ...).

        The *controllers_source* tracker is offered to backends that need one
        (e.g. a controller reuses it, avoiding a second OpenXR action set);
        cross-process backends (e.g. a glove) ignore it.

        Args:
            controllers_source: The ``ControllersSource`` whose tracker a
                tracker-backed device may reuse.

        Returns:
            The connected ``HapticSink`` node, ready to pass to
            ``TeleopSessionConfig(sinks=[...])``.
        """
        from isaacteleop.retargeting_engine.interface import ValueInput
        from isaacteleop.retargeting_engine.tensor_types import TactileVector

        num_taxels = self._haptic_num_taxels
        force_inputs = {}
        for endpoint, leaf_name in (
            ("left", self.HAPTIC_FORCE_LEFT_INPUT_NAME),
            ("right", self.HAPTIC_FORCE_RIGHT_INPUT_NAME),
        ):
            force_inputs[endpoint] = ValueInput(leaf_name, TactileVector(num_taxels)).output(ValueInput.VALUE)

        # build_sink returns (connected_sink, device_tracker). The tracker is kept
        # so _on_request_required_extensions can request the device's OpenXR
        # extensions (e.g. a glove's push-tensor extensions); the connected sink
        # (a subgraph) does not expose the device.
        sink, self._haptic_tracker = self._haptic_cfg.build_sink(force_inputs, controllers_source.get_tracker)
        return sink

    def push_haptic(self, endpoint: str, values) -> None:
        """Set the latest per-hand output vector for one endpoint.

        The vector is cached and injected into the haptic sink on the next
        :meth:`step` (see :meth:`_build_external_inputs`). The value is coerced to
        length ``num_taxels`` (zero-padded or truncated). A no-op when the endpoint
        is unknown or haptics were not configured.

        Args:
            endpoint: ``"left"`` or ``"right"``.
            values: The per-hand output vector; an all-zero vector stops feedback.
        """
        if endpoint not in self._haptic_forces:
            return
        vec = np.asarray(values, dtype=np.float32).reshape(-1)
        num_taxels = self._haptic_num_taxels
        if vec.shape[0] != num_taxels:
            fixed = np.zeros(num_taxels, dtype=np.float32)
            keep = min(num_taxels, vec.shape[0])
            fixed[:keep] = vec[:keep]
            vec = fixed
        self._haptic_forces[endpoint] = vec

    def send_client_message(self, message: dict) -> None:
        """Queue a JSON message for delivery to the connected XR client.

        The message travels over the outbound half of the teleop control
        channel and is picked up by the client's message-channel receiver.  It
        follows the same envelope convention as inbound control commands, so
        *message* should carry a ``"type"`` discriminator the client
        recognizes, e.g. ``{"type": "system_notice", "message": {...}}``.

        Delivery is deferred, not immediate: the payload is queued here and put
        on the wire by the control channel's source once the channel reports
        ``CONNECTED``.  A message queued before the headset connects -- or even
        before the session is built -- is therefore delivered on connect rather
        than dropped, which is what makes startup notices reach the operator.

        A no-op when no control channel is configured
        (:attr:`~isaaclab_teleop.IsaacTeleopCfg.control_channel_uuid` is
        ``None``).

        Args:
            message: A JSON-serializable dict to deliver to the client.
        """
        if self._cfg.control_channel_uuid is None:
            logger.debug("No control channel configured; dropping client message")
            return

        try:
            payload = json.dumps(message).encode()
        except (TypeError, ValueError):
            logger.exception("Client message is not JSON-serializable; dropping it")
            return

        if len(payload) > _MAX_CLIENT_MESSAGE_BYTES:
            logger.warning(
                f"Client message is {len(payload)} bytes, above the {_MAX_CLIENT_MESSAGE_BYTES}-byte channel"
                " limit; dropping it"
            )
            return

        from isaacteleop.schema import MessageChannelMessages, MessageChannelMessagesTrackedT

        # One message per batch: the source drains whole batches, and keeping
        # them separate means a partial send can be resumed message-by-message.
        self._pending_client_messages.append(MessageChannelMessagesTrackedT([MessageChannelMessages(payload)]))

    def _run_system_check(self) -> None:
        """Measure the workstation against the recommended spec and report.

        Logs the full result table and, when a requirement is unmet, queues a
        ``system_notice`` for the XR client so the warning is visible in the
        headset rather than only in the terminal the operator is not wearing.

        Advisory only: a failed check never prevents the session from starting.
        """
        from .system_check import check_system_requirements

        try:
            # Probe the adapter teleop actually runs on: on a multi-GPU host the
            # default ordinal is not necessarily the simulation device.
            result = check_system_requirements(device=self._cfg.sim_device)
        except Exception:
            logger.debug("Teleop workstation check failed; continuing without it", exc_info=True)
            return

        if result.passed:
            logger.info(result.format_table())
            return

        logger.warning(result.format_table())
        # Budget the notice to the channel limit. An under-spec workstation can
        # fail enough requirements to exceed it, and the full table is already
        # in the terminal above.
        self.send_client_message(result.to_message(max_bytes=_MAX_CLIENT_MESSAGE_BYTES))

    def reset_haptics(self) -> None:
        """Zero all cached haptic output so feedback stops (e.g. on episode reset)."""
        for endpoint in self._haptic_forces:
            self._haptic_forces[endpoint] = np.zeros(self._haptic_num_taxels, dtype=np.float32)

    # ------------------------------------------------------------------
    # Extension / XR lifecycle callbacks
    # ------------------------------------------------------------------

    def _on_request_required_extensions(self) -> list[str]:
        """Callback for required extensions subscription.

        Inspects the main pipeline, the ``teleop_control_pipeline`` (if
        configured), and the haptic sink (if configured) so that extensions
        required by the control channel (e.g. ``XR_NV_opaque_data_channel``) and
        by an output device (e.g. ``XR_NVX1_push_tensor`` for a haptic glove) are
        all requested.

        Returns:
            A list of required extensions.
        """
        from isaacteleop.teleop_session_manager.helpers import get_required_oxr_extensions_from_pipeline

        required_extensions: list[str] = []
        if self._pipeline is not None:
            required_extensions.extend(get_required_oxr_extensions_from_pipeline(self._pipeline))
        if self._teleop_control_pipeline is not None:
            required_extensions.extend(get_required_oxr_extensions_from_pipeline(self._teleop_control_pipeline))

        # The haptic sink is an output (IDeviceIOSink), not a pipeline source, so
        # the pipeline scan above misses it. Add its device's tracker extensions
        # directly (e.g. a glove's TensorPushTracker requires XR_NVX1_push_tensor);
        # without this the push-tensor function pointer is never available.
        #
        # Guard this: the XR bridge silently drops ALL of a callback's extensions
        # if the callback raises, so a failure here must not take down the
        # pipeline's own required extensions (hand tracking, action context, ...).
        if self._haptic_tracker is not None:
            try:
                import isaacteleop.deviceio as deviceio

                required_extensions.extend(deviceio.DeviceIOSession.get_required_extensions([self._haptic_tracker]))
            except Exception:
                logger.exception("Failed to add haptic sink required extensions; continuing without them")

        required_extensions = sorted(set(required_extensions))
        logger.info(f"Required extensions: {required_extensions}")
        return required_extensions

    def required_openxr_extensions(self) -> tuple[str, ...]:
        """Return extensions required by the fully built teleop graphs."""
        return tuple(self._on_request_required_extensions())

    def _on_xr_enabled_changed(self, item, event_type):
        import carb.settings

        enabled = carb.settings.get_settings().get("/xr/enabled")
        logger.info(f"XR enabled changed to: {enabled}")

        if not enabled:
            self._teardown_dead_session()

    def _on_pre_shutdown(self, _event):
        """Called when Kit is closing; tear down the session but leave the
        pipeline intact so the main loop can exit via its own control flow
        (the Kit app stops running).

        Full resource cleanup happens later when the context manager's
        ``__exit__`` calls :meth:`stop`.
        """
        logger.info("Shutting down Isaac Capture session due to Kit close")
        self._pre_shutdown_subscription = None
        self._teardown_dead_session()

    # ------------------------------------------------------------------
    # Deferred session creation
    # ------------------------------------------------------------------

    def try_start_session(self) -> bool:
        """Public wrapper for deferred session creation.

        Returns:
            ``True`` if the session is running, ``False`` if still deferred.
        """
        return self._try_start_session()

    def _resolved_retargeting_execution(self):
        """Return the retargeting execution settings for the Isaac Capture session.

        :attr:`~isaaclab_teleop.IsaacTeleopCfg.retargeting_execution` defaults to
        ``None`` so that constructing the config never requires the optional
        ``isaacteleop`` package. The default is resolved here, at session-start
        time, where ``isaacteleop`` is guaranteed to be importable.

        A kitless MCAP replay retargets synchronously: every step consumes exactly the next
        recorded frame, so the replay does not depend on how fast the application loop runs.
        """
        if self._cfg.retargeting_execution is not None:
            return self._cfg.retargeting_execution

        from isaacteleop.teleop_session_manager import DeadlinePacingConfig, RetargetingExecutionConfig

        if self._is_replay and not has_kit():
            return RetargetingExecutionConfig(mode="sync")
        return RetargetingExecutionConfig(mode="pipelined", pacing=DeadlinePacingConfig(safety_margin_s=0.025))

    def _try_start_session(self) -> bool:
        """Attempt to create and start the Isaac Capture session.

        In live mode with :attr:`_use_kit_xr_bridge` set, tries to acquire
        OpenXR handles from Kit's XR bridge.  If the handles are available,
        creates and enters the :class:`TeleopSession`.  If the handles are not
        yet complete — either because the XR session has not started or because
        the bridge component has not finished registering — session creation is
        deferred and will be retried on the next :meth:`step` call.

        In standalone live mode (:attr:`_use_kit_xr_bridge` ``False``), the Kit
        XR bridge is bypassed and ``TeleopSession`` is started with
        ``oxr_handles=None`` so it creates its own OpenXR session through the
        CloudXR runtime; start is never deferred on Kit XR readiness.

        In replay mode, starts a :class:`SessionMode.REPLAY` session backed
        by the MCAP file passed via ``mcap_replay_path``; no Kit XR handles
        are needed.

        Returns:
            ``True`` if the session was successfully started (or was already
            running), ``False`` if session creation was deferred.
        """
        if self._session_cleanup_error is not None:
            raise self._session_cleanup_error
        if self._session is not None:
            return True

        if self._is_replay:
            return self._start_replay_session()

        from isaacteleop.teleop_session_manager import TeleopSession, TeleopSessionConfig

        if self._use_kit_xr_bridge:
            self._ensure_xr_ar_profile_enabled()

            from isaacteleop.oxr import OpenXRSessionHandles

            oxr_handles = self._acquire_kit_oxr_handles(OpenXRSessionHandles)

            if oxr_handles is None:
                if not self._session_start_deferred_logged:
                    if self._kit_xr_session_is_active():
                        logger.info(
                            "Kit XR session active but bridge handles incomplete; Isaac Capture session creation"
                            " deferred"
                        )
                    else:
                        logger.info(
                            "OpenXR handles not yet available (waiting for XR session); "
                            "Isaac Capture session creation deferred"
                        )
                    self._session_start_deferred_logged = True
                return False
        elif self._external_oxr_handles_provider is not None:
            oxr_handles = self._external_oxr_handles_provider()
            if oxr_handles is None:
                if not self._session_start_deferred_logged:
                    logger.info("External OpenXR handles are not ready; Isaac Capture session creation deferred")
                    self._session_start_deferred_logged = True
                return False
        else:
            # Standalone mode (e.g. no ``--xr``): do not touch Kit's XR bridge.
            # Passing ``oxr_handles=None`` makes ``TeleopSession`` create and own
            # its own OpenXR session through the CloudXR runtime, so teleop I/O
            # runs headless without any Kit XR rendering. Session start is never
            # deferred here -- the runtime is available as soon as CloudXR is up.
            oxr_handles = None

        mcap_config = None
        if self._mcap_record_path is not None:
            from isaacteleop.deviceio_session import McapRecordingConfig

            mcap_config = McapRecordingConfig(self._mcap_record_path)

        # Pipeline is built by start() before any _try_start_session call.
        assert self._pipeline is not None, "pipeline must be built before starting the session"

        session_config = TeleopSessionConfig(
            app_name=self._cfg.app_name,
            trackers=[],
            pipeline=self._pipeline,
            teleop_control_pipeline=self._teleop_control_pipeline,
            plugins=self._cfg.plugins,
            oxr_handles=oxr_handles,
            retargeting_execution=self._resolved_retargeting_execution(),
            mcap_config=mcap_config,
            sinks=[self._haptic_sink] if self._haptic_sink is not None else [],
        )

        # Create and enter the TeleopSession
        session = TeleopSession(session_config)
        self._enter_session(session)
        self._session = session

        if self._mcap_record_path is not None:
            logger.info(f"Isaac Capture session started: {self._cfg.app_name} (recording to {self._mcap_record_path})")
        else:
            logger.info(f"Isaac Capture session started: {self._cfg.app_name}")
        return True

    def _start_replay_session(self) -> bool:
        """Start an MCAP-backed :class:`SessionMode.REPLAY` session.

        Unlike the live path, replay never waits for Kit XR handles or
        pumps the OpenXR runtime: ``TeleopSession`` builds a
        :class:`isaacteleop.deviceio_session.ReplaySession` that feeds the
        pipeline directly from the captured tracker stream.

        Returns:
            Always ``True`` -- replay sessions start synchronously.
        """
        from isaacteleop.deviceio_session import McapReplayConfig
        from isaacteleop.teleop_session_manager import SessionMode, TeleopSession, TeleopSessionConfig

        # Narrow Optional types for the type checker; both fields are
        # guaranteed non-None by start() / __init__ when this branch runs.
        assert self._mcap_replay_path is not None, "replay path missing in replay mode"
        assert self._pipeline is not None, "pipeline must be built before starting the session"

        # Fail fast on a missing MCAP file
        if not os.path.exists(self._mcap_replay_path):
            raise FileNotFoundError(
                f"MCAP replay file not found: '{self._mcap_replay_path}'. "
                "Check the ``mcap_replay_path`` passed to ``create_isaac_teleop_device`` "
                "(or the ``--replay_file`` CLI arg on the replay agent)."
            )

        mcap_config = McapReplayConfig(self._mcap_replay_path)
        session_config = TeleopSessionConfig(
            app_name=self._cfg.app_name,
            trackers=[],
            pipeline=self._pipeline,
            teleop_control_pipeline=self._teleop_control_pipeline,
            plugins=self._cfg.plugins,
            retargeting_execution=self._resolved_retargeting_execution(),
            mode=SessionMode.REPLAY,
            mcap_config=mcap_config,
            # No haptics during scripted replay: there is no live controller to drive.
            sinks=[],
        )

        session = TeleopSession(session_config)
        self._enter_session(session)
        self._session = session

        logger.info(f"Isaac Capture replay session started: {self._cfg.app_name} (replaying {self._mcap_replay_path})")
        return True

    def _enter_session(self, session: TeleopSession) -> None:
        """Latch Capture's explicit failed-rollback signal before releasing borrowed owners."""
        try:
            session.__enter__()
        except BaseException as error:
            # Capture also rolls back interrupts. Preserve its failed-drain
            # signal without converting the original interrupt into an error.
            if getattr(session, "cleanup_failed", False) is True:
                self._session = session
                self._session_cleanup_error = error
            raise

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------

    def step(
        self,
        anchor_world_matrix_fn: Callable[[], np.ndarray] | None = None,
        target_T_world: np.ndarray | torch.Tensor | SupportsDLPack | None = None,
    ) -> torch.Tensor | None:
        """Execute one step of the teleop session and return the action tensor.

        If the session has not been started yet (because OpenXR handles were
        not available), this method will attempt to start it.  Once the user
        clicks "Start AR" and the handles become available, the session is
        created transparently.

        If the underlying OpenXR session is torn down externally (e.g. the
        user clicks "Stop AR"), the error is caught, the session is cleaned
        up, and ``None`` is returned so the caller can continue rendering
        while waiting for a potential restart.

        Args:
            anchor_world_matrix_fn: Optional callable returning the (4, 4)
                world-to-anchor transform.  Used to build external inputs
                for ``ValueInput`` leaf nodes in the pipeline.
            target_T_world: Optional (4, 4) transform matrix that rebases
                pipeline poses into a target coordinate frame.  When provided,
                the anchor matrix is left-multiplied by this transform
                (``target_T_world @ world_T_anchor``) so all output poses
                are expressed in the target frame.  Accepts any object
                supporting the DLPack buffer protocol (``__dlpack__``),
                including :class:`numpy.ndarray`, :class:`torch.Tensor`,
                and ``wp.array``.

        Returns:
            A flattened action :class:`torch.Tensor` ready for the Isaac Lab
            environment, or ``None`` if the session has not started yet
            or the XR session was torn down externally.

        Raises:
            RuntimeError: If called before :meth:`start`.
            Exception: If an earlier session cleanup failed, or replay stepping
                fails. A failed cleanup prohibits further use and restart.
        """
        if self._session_cleanup_error is not None:
            raise self._session_cleanup_error
        if self._pipeline is None:
            raise RuntimeError("TeleopSessionLifecycle.start() must be called before step()")

        # Lazily start the session when OpenXR handles become available.
        # After a step failure the restart is held off briefly so a
        # persistent pipeline error cannot churn restarts every frame.
        if self._session is None:
            if time.monotonic() < self._restart_holdoff_until:
                return None
            if not self._try_start_session():
                return None

        # Visualizer windows can open after the session starts.
        self._attach_keyboards()

        # Build external inputs (e.g. world-to-anchor transform) if the
        # pipeline contains ValueInput leaf nodes.
        from isaacteleop.retargeting_engine.interface.retargeter_core_types import GraphTime

        with self._retargeter_reset_lock:
            submission_ns = max(
                time.monotonic_ns(), self._retargeter_last_submission_ns + 1, self._retargeter_reset_cutoff_ns + 1
            )
            self._retargeter_last_submission_ns = submission_ns
        external_inputs = self._build_external_inputs(anchor_world_matrix_fn, target_T_world)

        # When no control pipeline is configured, host-initiated resets use
        # the execution_events override as a fallback path.
        execution_events = None
        if self._pending_reset:
            from isaacteleop.retargeting_engine.interface.execution_events import ExecutionEvents, ExecutionState

            execution_events = ExecutionEvents(reset=True, execution_state=ExecutionState.RUNNING)

        # Execute one step of the teleop session.
        # If the underlying OpenXR session was destroyed externally (e.g.
        # user clicked "Stop AR"), the step call will fail.  We catch the
        # error, tear down the dead session, and return None so the caller
        # can continue rendering (or wait for the session to restart).
        assert self._session is not None  # guaranteed by _try_start_session above
        try:
            result = self._session.step(
                external_inputs=external_inputs,
                graph_time=GraphTime(sim_time_ns=submission_ns, real_time_ns=submission_ns),
                execution_events=execution_events,
            )
        except Exception as e:
            # The async retarget worker dies permanently on any pipeline
            # exception, so session re-entry is the only recovery; what differs
            # is the cause and the restart pacing. Borrowed OVXR handles keep
            # their attached action sets, so a new session cannot attach to them.
            borrowed_handles = self._external_oxr_handles_provider is not None
            if borrowed_handles:
                pass  # Re-raised below after teardown; the entrypoint reports it.
            elif not self._is_replay and self._kit_xr_session_is_active():
                logger.warning(
                    "Isaac Capture retargeting step failed (pipeline error, XR session still active); "
                    f"restarting the teleop session in {self._STEP_FAILURE_RESTART_COOLDOWN_S:.0f}s: {e}"
                )
                self._restart_holdoff_until = time.monotonic() + self._STEP_FAILURE_RESTART_COOLDOWN_S
            else:
                logger.warning(f"Isaac Capture session step failed (XR session likely torn down): {e}")
            try:
                self._teardown_dead_session()
            except BaseException as cleanup_error:
                if not self._latches_exit_failures:
                    raise
                # Failed drain retains the owner; never restart over live resources.
                self._session_cleanup_error = e
                e.add_note(f"Teleop session drain also failed: {cleanup_error!r}")
                raise e from cleanup_error
            if self._is_replay or borrowed_handles:
                # Re-entering replay would silently rewind a failed recording, and
                # re-entering a borrowed OVXR session would fail to attach its inputs.
                raise
            return None

        if execution_events is not None:
            self._pending_reset = False
        self._last_step_result = result
        self._update_control_events()

        # Store the controller TensorGroups for button polling / debug viz
        self._last_right_controller = result.get(self._CONTROLLER_RIGHT_KEY)
        self._last_left_controller = result.get(self._CONTROLLER_LEFT_KEY)

        # Capture's public step API has one application-thread submitter. A frame
        # newer than the reset's submission fence must have executed after the
        # notification, even if intermediate submissions were dropped or reused.
        with self._retargeter_reset_lock:
            if self._retargeter_reset_frame_id is not None:
                returned_frame_id = self._session.last_step_info.returned_frame_id
                if returned_frame_id is None or returned_frame_id <= self._retargeter_reset_frame_id:
                    return None
                self._retargeter_reset_frame_id = None

        # Extract the flattened action array (DLPack-compatible) from
        # TensorReorderer and move to the simulation device.
        action_array = result["action"][0]
        action = torch.from_dlpack(action_array).to(  # type: ignore[attr-defined]
            dtype=torch.float32, device=self._device
        )

        return action

    def _update_control_events(self) -> None:
        """Cache the control snapshot associated with the returned retargeting frame."""
        if self._message_processor is None or self._session is None or self._session.last_context is None:
            self._last_control_events = _NO_OP_EVENTS
            return

        events = _execution_events_to_control(self._session.last_context.execution_events)
        step_info = getattr(self._session, "last_step_info", None)
        frame_id = getattr(step_info, "returned_frame_id", None)
        if frame_id is not None and frame_id == self._last_control_event_frame_id:
            events = ControlEvents(is_active=events.is_active, should_reset=False)
        else:
            self._last_control_event_frame_id = frame_id
        self._last_control_events = events

    # ------------------------------------------------------------------
    # Dead session teardown
    # ------------------------------------------------------------------

    def _teardown_dead_session(self) -> None:
        """Clean up a session whose underlying OpenXR handles are no longer valid.

        This is called when :meth:`step` detects that the XR session was
        destroyed externally (e.g. user clicked "Stop AR").  The
        ``TeleopSession`` is exited with error suppression (since its XR
        resources are already gone), and the internal state is reset so that
        the deferred-start logic in :meth:`step` can re-acquire handles if
        the user restarts AR.

        For an OVXR session, including OVXR replay, a failed exit propagates
        instead and latches a terminal error. Replay cannot recover by restarting
        from the beginning, and borrowed resources require a proven drain.
        """
        if self._session is not None:
            try:
                self._session.__exit__(None, None, None)
            except BaseException as e:
                if self._latches_exit_failures:
                    # Exit may already be terminal. Never infer successful drain from
                    # a later no-op __exit__, or resume/restart after this failure.
                    self._session_cleanup_error = e
                    raise
                if not isinstance(e, Exception):
                    raise
                logger.debug(f"Suppressed error tearing down dead session: {e}")
            self._session = None
        with self._retargeter_reset_lock:
            self._retargeter_reset_frame_id = None
        self._session_start_deferred_logged = False
        self._last_step_result = None
        self._last_control_events = _NO_OP_EVENTS
        self._last_control_event_frame_id = None
        logger.info("Isaac Capture session torn down after external XR shutdown")

    # ------------------------------------------------------------------
    # External input building
    # ------------------------------------------------------------------

    def _build_external_inputs(
        self,
        anchor_world_matrix_fn: Callable[[], np.ndarray] | None,
        target_T_world: np.ndarray | torch.Tensor | SupportsDLPack | None = None,
    ) -> dict | None:
        """Build external inputs for non-DeviceIO leaf nodes in the pipeline.

        Checks whether the active ``TeleopSession`` has external (non-DeviceIO)
        leaf nodes and, for each recognized leaf, constructs the corresponding
        ``TensorGroup`` data.

        When *target_T_world* is provided, the anchor matrix is left-multiplied
        by the rebase transform so that all pipeline poses are expressed in
        the target coordinate frame:
        ``target_T_world @ world_T_anchor = target_T_anchor``.

        Args:
            anchor_world_matrix_fn: Callable returning the (4, 4)
                world-to-anchor transform matrix.
            target_T_world: Optional (4, 4) rebase transform.  See
                :meth:`step` for details.

        Returns:
            A dict suitable for ``TeleopSession.step(external_inputs=...)``,
            or ``None`` when no external inputs are required.
        """
        if self._session is None or not self._session.has_external_inputs():
            return None

        from isaacteleop.retargeting_engine.interface import TensorGroup, ValueInput
        from isaacteleop.retargeting_engine.tensor_types import TactileVector, TransformMatrix

        haptic_leaf_to_endpoint = {
            self.HAPTIC_FORCE_LEFT_INPUT_NAME: "left",
            self.HAPTIC_FORCE_RIGHT_INPUT_NAME: "right",
        }

        ext_specs = self._session.get_external_input_specs()
        external_inputs: dict = {}

        for leaf_name in ext_specs:
            if leaf_name == self.WORLD_T_ANCHOR_INPUT_NAME:
                if anchor_world_matrix_fn is not None:
                    anchor_matrix = anchor_world_matrix_fn()
                else:
                    anchor_matrix = np.eye(4, dtype=np.float32)
                if target_T_world is not None:
                    anchor_matrix = _to_numpy_4x4(target_T_world) @ anchor_matrix
                xform_tg = TensorGroup(TransformMatrix())
                xform_tg[0] = anchor_matrix
                external_inputs[leaf_name] = {ValueInput.VALUE: xform_tg}
            elif leaf_name in haptic_leaf_to_endpoint:
                # Feed the latest cached per-hand vector as a TactileVector;
                # the sink's retargeter maps it to the device output format.
                force_tg = TensorGroup(TactileVector(self._haptic_num_taxels))
                force_tg[0] = self._haptic_forces[haptic_leaf_to_endpoint[leaf_name]]
                external_inputs[leaf_name] = {ValueInput.VALUE: force_tg}
            else:
                logger.warning(
                    f"Unrecognized external leaf node '{leaf_name}' in pipeline; "
                    "IsaacTeleopDevice does not know how to provide its inputs"
                )

        return external_inputs if external_inputs else None

    # ------------------------------------------------------------------
    # CloudXR runtime auto-launch
    # ------------------------------------------------------------------

    def _ensure_cloudxr_runtime(self) -> None:
        """Launch the CloudXR runtime and WSS proxy if configured.

        Uses :class:`~isaacteleop.cloudxr.CloudXRLauncher` to set up the
        environment, spawn the native runtime process, and start the WSS
        TLS proxy in a background thread.  The launcher is stored in
        ``self._cloudxr_launcher`` and shut down in :meth:`stop`, which ends
        the runtime this session started. A runtime that was already serving
        is attached to and left running (see :func:`launch_cloudxr_runtime`).

        Auto-launch is skipped when ``auto_launch_cloudxr`` is ``False``
        or the ``ISAACLAB_CXR_SKIP_AUTOLAUNCH=1`` environment variable is
        set (the env var takes precedence).

        The NVIDIA CloudXR license is separate from the Omniverse one and is
        otherwise prompted for on stdin, which fails outright when no terminal
        is attached. ``ISAACLAB_CXR_ACCEPT_EULA=1`` accepts it up front so
        headless, container and CI runs can start.
        """
        if self._cloudxr_launcher is not None:
            return

        if os.environ.get("ISAACLAB_CXR_SKIP_AUTOLAUNCH", "").strip() == "1":
            logger.info("CloudXR auto-launch skipped (ISAACLAB_CXR_SKIP_AUTOLAUNCH=1)")
            return

        if not self._auto_launch_cloudxr:
            logger.info("CloudXR auto-launch disabled (auto_launch_cloudxr=False)")
            return

        self._pin_cloudxr_to_render_device()

        self._cloudxr_launcher, self._owns_cloudxr_runtime = launch_cloudxr_runtime(self._cloudxr_env_file)
        if self._owns_cloudxr_runtime:
            logger.info("CloudXR runtime auto-launched")
        else:
            logger.info("Attached to the CloudXR runtime that was already serving")

    def _pin_cloudxr_to_render_device(self) -> None:
        """Point the CloudXR runtime at the GPU the frames are rendered on.

        Left to itself the runtime takes the first Vulkan physical device. That
        enumeration is unrelated to the CUDA ordering Isaac Lab selects the
        simulation and renderer devices with, so on a multi-GPU host the
        compositor routinely lands on a different card than the one holding the
        rendered swapchain. Nothing reports an error -- the client connects, the
        session starts and the encoder logs normal frame timings -- but the
        headset only shows noise.

        An explicit choice, in the process environment or in the
        ``--cloudxr_env`` profile, is left untouched.
        """
        if any(name in os.environ for name in _CXR_GPU_INDEX_ENV_VARS):
            return
        if _env_file_pins_gpu_index(self._cloudxr_env_file):
            return

        index = _renderer_cuda_index()
        if index is None and self._device.type == "cuda":
            index = self._device.index
        if index is None:
            return

        os.environ["NV_CXR_GPU_INDEX_CUDA"] = str(index)
        logger.info("Pinned the CloudXR runtime to CUDA device %d", index)

    # ------------------------------------------------------------------
    # OpenXR handle acquisition
    # ------------------------------------------------------------------

    _xr_ar_profile_enabled = False

    @classmethod
    def _ensure_xr_ar_profile_enabled(cls) -> None:
        """Enable the XR AR profile via carb.settings when running headless.

        In headless mode the ``xr.profile.ar.enabled`` setting is intentionally
        omitted from the ``.kit`` file so that all extensions — including
        ``isaacsim.kit.xr.teleop.bridge`` and its ``BridgeComponent`` — can
        load and register with Kit's XR system *before* the OpenXR instance is
        created.  This method sets the flag from Python once extensions are
        loaded.  Kit's XR system picks up the change on the next event-loop
        tick, which is why handle acquisition may be deferred by one frame.

        Headless mode is detected via the ``/isaaclab/xr/auto_start`` carb
        setting which the :class:`~isaaclab_isaacsim.app.KitLauncher` stores after
        resolving the headless state from visualizer intent. In
        non-headless mode this is a no-op because Kit's profile system manages
        AR activation through the UI.
        """
        if cls._xr_ar_profile_enabled:
            return
        cls._xr_ar_profile_enabled = True
        try:
            import carb.settings

            settings = carb.settings.get_settings()

            if not settings.get("/isaaclab/xr/auto_start"):
                return

            if not settings.get("/xr/profile/ar/enabled"):
                settings.set("/xr/profile/ar/enabled", True)
                logger.info("Enabled /xr/profile/ar/enabled via carb.settings")
        except (ImportError, AttributeError):
            pass

    @staticmethod
    def _kit_xr_session_is_active() -> bool:
        """Check whether Kit's XR system has an active OpenXR session.

        Used to provide a more specific log message when deferring session
        creation: "waiting for XR session" vs "bridge handles incomplete".

        Returns:
            ``True`` if Kit reports non-zero instance **and** session handles.
        """
        try:
            import omni.kit.xr.system.openxr as openxr

            return bool(openxr.get_instance_handle() and openxr.get_session_handle())
        except (ImportError, ModuleNotFoundError, AttributeError):
            return False

    @staticmethod
    def _acquire_kit_oxr_handles(handles_cls: type[OpenXRSessionHandles]) -> OpenXRSessionHandles | None:
        """Acquire OpenXR session handles from Kit's XR bridge extension.

        Imports ``omni.kit.xr.system.openxr`` and reads the four raw handle
        values (XrInstance, XrSession, XrSpace, xrGetInstanceProcAddr) that Kit's
        OpenXR system exposes.  The handles are returned as an
        ``OpenXRSessionHandles`` instance ready for ``DeviceIOSession.run()``.

        Args:
            handles_cls: The ``OpenXRSessionHandles`` class (passed in to avoid
                a module-level import of ``isaacteleop.oxr``).

        Returns:
            An ``OpenXRSessionHandles`` instance, or ``None`` if the bridge
            extension is not available or any handle is missing.
        """
        try:
            import omni.kit.xr.system.openxr as openxr
        except (ImportError, ModuleNotFoundError):
            logger.info("omni.kit.xr.system.openxr not available; Isaac Capture will create its own OpenXR session")
            return None

        instance = openxr.get_instance_handle()
        session = openxr.get_session_handle()
        space = openxr.get_stage_space_handle()
        proc_addr = openxr.get_instance_proc_addr()

        if not all((instance, session, space, proc_addr)):
            logger.debug(
                "Kit XR bridge returned incomplete handles "
                f"(instance={instance}, session={session}, space={space}, proc_addr={proc_addr})"
            )
            return None

        logger.info("Acquired OpenXR handles from Kit XR bridge")
        return handles_cls(instance, session, space, proc_addr)
