# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base class for visualizers."""

from __future__ import annotations

import logging
import math
import os
import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import numpy as np
import warp as wp

from ..utils import validate
from ..utils.backend_utils import FactoryBase
from ..utils.images import resolve_display_channels
from .image_view import ImageView
from .key_event_source import KeyEventSource
from .visualizer_cfg import (
    ImageViewCfg,
    PerspectiveCameraCfg,
    VisualizerBackendCfg,
    VisualizerCfg,
    migrate_visualizer_cfgs,
)

if TYPE_CHECKING:
    from ..managers import ManagerBase
    from ..renderers.base_renderer import VisualMaterialBatch
    from ..sensors import Camera
    from ..sim import SimulationContext


logger = logging.getLogger(__name__)

_USD_DEFAULT_VERTICAL_APERTURE_MM = 15.2908
_VISUALIZER_MAX_TILES = 100


class BaseVisualizer(ABC):
    """Base class for all visualizer backends.

    Lifecycle: __init__() -> initialize() -> step() (repeated) -> close()
    """

    def __init__(self, cfg: VisualizerCfg):
        """Initialize visualizer with config.

        Args:
            cfg: Visualizer configuration.
        """
        if isinstance(cfg, VisualizerBackendCfg):
            cfg = migrate_visualizer_cfgs(cfg)[0]
        validate(cfg)
        self.cfg = cfg
        self._sim: SimulationContext | None = None
        self._is_initialized = False
        self._is_closed = False
        self._env_ids: list[int] | None = None
        self._deferred_startup_messages: list[str] = []
        self._live_plot_sources: list = []
        self._live_plot_env_idx: int = 0
        self._live_plots_step_counter: int = 0
        self._reset_requested: bool = False
        self._sim_time = 0.0
        self.current_image_view: ImageView | None = None
        self._image_views: list[ImageView] = []
        self._key_event_source: KeyEventSource | None = None

    @property
    def visual_material_writer(self) -> Callable[[tuple[VisualMaterialBatch, ...]], Any] | None:
        """Return the backend's shared material-writer factory, if supported.

        Its writer accepts ``None`` for a full sync or channel-to-material-offset device arrays plus
        one environment-id device array for partial writes, and provides an idempotent ``close()``.
        """
        return None

    def initialize(self, sim: SimulationContext, *, cameras: list[PerspectiveCameraCfg | Camera]) -> None:
        """Bind scene inputs and the simulation-owned resource registry.

        Args:
            sim: Simulation owner that provides the scene and backend resources.
            cameras: Resolved perspective settings and borrowed scene sensors, in display order.
        """
        scene_data_provider = sim.get_scene_data_provider()
        self._sim = sim

        num_envs = scene_data_provider.num_envs
        self._env_ids = None
        if num_envs > 0:
            count = num_envs
            if self.cfg.max_visible_envs is not None:
                count = max(0, min(int(self.cfg.max_visible_envs), num_envs))
            if self.cfg.visible_env_indices is not None:
                self._env_ids = [i for i in dict.fromkeys(self.cfg.visible_env_indices) if 0 <= i < num_envs][:count]
            elif self.cfg.max_visible_envs is not None and self.cfg.randomly_sample_visible_envs:
                self._env_ids = sorted(random.sample(range(num_envs), count))
            elif self.cfg.max_visible_envs is not None:
                self._env_ids = list(range(count))

        self._image_views.clear()
        if self.cfg.view is not None:
            camera = None
            if isinstance(self.cfg.view.source, str):
                camera = scene_data_provider.get_camera_sensors().get(self.cfg.view.source)
            self.current_image_view = sim.get_or_create_backend(self.cfg.view, camera=camera)
            self._image_views.append(self.current_image_view)
            return
        env_ids = []
        if any(not isinstance(camera, PerspectiveCameraCfg) for camera in cameras):
            if isinstance(self.cfg.streaming_envs, list):
                env_ids = sorted([i for i in self.cfg.streaming_envs if 0 <= i < num_envs][:_VISUALIZER_MAX_TILES])
            else:
                pool = self._env_ids if self._env_ids is not None else range(num_envs)
                num_tiles = min(int(self.cfg.streaming_envs), _VISUALIZER_MAX_TILES, len(pool))
                env_ids = sorted(random.sample(pool, num_tiles))
        automatic_sources = (
            self.cfg.cameras is None or self.cfg.tracking_cameras_only()
        ) and self.cfg.streaming_sensor_prim_path is None
        rtx_path = getattr(self.cfg.backend, "rtx_camera_path", None)
        for camera in cameras:
            if isinstance(camera, PerspectiveCameraCfg):
                if self.cfg.backend.visualizer_type != "newton":
                    continue
                view = sim.get_or_create_backend(ImageViewCfg(source=camera))
            else:
                channels = tuple(self.cfg.streaming_gt_types)
                # Explicitly named sensors must provide what was requested, unless the visualizer offers each sensor
                # with its own channel choice; the window's own RTX camera is RGB only.
                if automatic_sources or self.offers_sensor_channels() or camera.cfg.prim_path == rtx_path:
                    channels = resolve_display_channels(channels, camera.cfg.data_types)
                view_cfg = ImageViewCfg(
                    source=camera.cfg.prim_path, envs=(0,) if camera.num_instances == 1 else tuple(map(int, env_ids)),
                    channels=channels,
                    depth_range=(self.cfg.streaming_depth_min, self.cfg.streaming_depth_max),
                )  # fmt: skip
                view = sim.get_or_create_backend(view_cfg, camera=camera)
            if self.cfg.backend.visualizer_type == "newton":
                view.aspect = self.cfg.window.size[0] / self.cfg.window.size[1]
            self._image_views.append(view)
        self.current_image_view = next((view for view in self._image_views if view.camera is not None), None)

    def render_tiled_rgba_array(self) -> wp.array | None:
        """Read the selected sensor view's shared GPU frame."""
        if self.current_image_view is None or self.current_image_view.camera is None:
            return None
        return self.current_image_view.read(self._sim.get_physics_step_count())

    def render_tiled_rgb_array(self) -> np.ndarray | None:
        """Download the selected sensor view's shared frame for CPU consumers."""
        if self.current_image_view is None or self.current_image_view.camera is None:
            return None
        return self.current_image_view.read_rgb(self._sim.get_physics_step_count())

    @property
    def has_tracking_view(self) -> bool:
        """Whether this visualizer displays a Tracking Camera that a recording can read.

        ``False`` unless the visualizer supports tracking cameras and overrides this together with
        :meth:`render_tracking_rgb_array`.
        """
        return False

    def render_tracking_rgb_array(self) -> np.ndarray:
        """Download the first Tracking Camera view for CPU consumers, whatever the window shows.

        Raises:
            NotImplementedError: If the visualizer does not support tracking cameras.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support tracking cameras.")

    @abstractmethod
    def step(self, dt: float) -> None:
        """Update visualization for one step.

        Args:
            dt: Time step in seconds.
        """
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release borrowed scene references after the backend releases its native resources.

        Subclasses must call ``super().close()`` when their resource teardown finishes, including on failure.
        """
        self.current_image_view = None
        self._image_views.clear()
        self._sim = None
        self._is_closed = True

    @abstractmethod
    def is_running(self) -> bool:
        """Check if visualizer is still running (e.g., window not closed).

        Returns:
            ``True`` if the visualizer is running, otherwise ``False``.
        """
        raise NotImplementedError

    def is_training_paused(self) -> bool:
        """Check if training is paused by visualizer controls.

        Returns:
            ``True`` if training is paused, otherwise ``False``.
        """
        return False

    def is_rendering_paused(self) -> bool:
        """Check if rendering is paused by visualizer controls.

        Returns:
            ``True`` if rendering is paused, otherwise ``False``.
        """
        return False

    def is_reset_requested(self) -> bool:
        """Check if an episode reset was requested from visualizer controls.

        Returns:
            ``True`` if a reset was requested, otherwise ``False``.
        """
        return self._reset_requested

    def consume_reset_request(self) -> bool:
        """Return whether an episode reset was requested and clear the flag.

        Returns:
            ``True`` once when a reset was requested, then ``False`` until the next request.
        """
        requested = self._reset_requested
        self._reset_requested = False
        return requested

    @property
    def is_initialized(self) -> bool:
        """Check if initialize() has been called."""
        return self._is_initialized

    @property
    def is_closed(self) -> bool:
        """Check if close() has been called."""
        return self._is_closed

    @property
    def physics_backend(self) -> str | None:
        """Return the active physics backend name (e.g. ``'newton'``, ``'physx'``, ``'ovphysx'``).

        Returns:
            Backend name string, or ``None`` when no simulation context is active yet.
        """
        return FactoryBase._get_backend(sim=self._sim) if self._sim is not None else None

    @property
    def key_event_source(self) -> KeyEventSource | None:
        """Keyboard input from this visualizer's local window, or ``None`` when there is none.

        Consumers subscribe to the keys pressed and released while the window has focus, e.g. for
        keyboard teleoperation or script hotkeys. The source connects when the visualizer initializes
        its window, and the visualizer closes it before releasing that window. ``None``
        before initialization, after close, and for backends or modes with no local window that can
        report keys (the default).
        """
        return self._key_event_source

    def set_camera_keys_enabled(self, enabled: bool) -> None:
        """Enable or disable moving this visualizer's camera with the keyboard.

        A keyboard consumer such as keyboard teleoperation disables it, so the motion keys it uses
        (e.g. WASD/QE and the arrow keys) do not also move the camera. Mouse camera control is
        unaffected. Visualizers whose camera takes no keyboard input ignore it (the default).

        Args:
            enabled: Whether keyboard camera movement is enabled.
        """

    def supports_markers(self) -> bool:
        """Check if visualizer supports VisualizationMarkers.

        Returns:
            ``True`` if marker rendering is supported, otherwise ``False``.
        """
        return False

    def supports_live_plots(self) -> bool:
        """Check if visualizer supports live plots.

        Returns:
            ``True`` if live plots are supported, otherwise ``False``.
        """
        return False

    def add_live_plots(
        self,
        managers: dict[str, ManagerBase],
        scalars: dict[str, dict[str, Any]] | None = None,
        term_names: dict[str, list[str]] | None = None,
        env_idx: int = 0,
    ) -> None:
        """Register environment managers and direct scalars as live-plot data sources.

        Creates one :class:`~isaaclab.ui.live_plots.manager_live_plots.ManagerLivePlots` per manager and one
        :class:`~isaaclab.ui.live_plots.manager_live_plots.DirectScalarLivePlots` per scalar group, storing all
        sources for use inside :meth:`_render_live_plots`.  Does nothing when
        :meth:`supports_live_plots` returns ``False`` or ``cfg.enable_live_plots`` is ``False``.

        Args:
            managers: Mapping of manager name to manager instance.
            scalars: Optional mapping of group name to a dict of ``{term_name: callable}``.
                Each callable must take no arguments and return a numeric value.  Used to
                plot non-manager metrics such as episode reward or episode length.
            term_names: Optional per-manager allowlists of term names to include.
                ``None`` (default) collects all terms for every manager.
            env_idx: Environment index to sample each step.  Defaults to ``0``.
        """
        if not self.supports_live_plots() or not self.cfg.enable_live_plots:
            return

        if os.environ.get("ISAACLAB_DISABLE_LIVE_PLOTS", "0") == "1":
            return
        from ..ui.live_plots.manager_live_plots import DirectScalarLivePlots, ManagerLivePlots

        # Scalar groups (e.g. episode metrics) are placed first so they appear at
        # the top of every visualizer's plot list regardless of backend ordering.
        self._live_plot_sources = [DirectScalarLivePlots(name, group) for name, group in (scalars or {}).items()]
        for name, mgr in managers.items():
            # Skip managers that have no active terms — they contribute nothing to plots
            # and would create empty panels in Newton, Rerun, and Viser.
            active = mgr.active_terms
            if not (any(active.values()) if isinstance(active, dict) else active):
                continue
            self._live_plot_sources.append(ManagerLivePlots(name, mgr, (term_names or {}).get(name)))
        self._live_plot_env_idx = env_idx

    def _render_live_plots(self) -> None:
        """Push live-plot data to the backend for the current step.

        Called from each backend's :meth:`step` implementation when live plots are active.
        The default implementation is a no-op; backends that support live plots override this
        method to forward collected term values to their native plotting API (e.g.
        ``viewer.log_scalar``).
        """
        pass

    def offers_sensor_channels(self) -> bool:
        """Whether the visualizer lets the user pick each scene sensor's display channels.

        Such a visualizer starts every sensor view on the requested channels the sensor provides, instead of requiring
        explicitly named sensors to provide all of :attr:`~isaaclab.visualizers.VisualizerCfg.streaming_gt_types`.
        """
        return False

    def requires_marker_dispatch(self) -> bool:
        """Whether the marker callbacks must run before the next :meth:`step`.

        The default is whether this visualizer draws markers or live plots. A visualizer that renders at its own
        cadence overrides it to ask for the callbacks only when it will draw, since they cost time every step.

        Returns:
            ``True`` if the visualizer consumes marker state at its next :meth:`step`.
        """
        return self.supports_markers() or (self.supports_live_plots() and self.cfg.enable_live_plots)

    def requires_forward_before_step(self) -> bool:
        """Whether simulation should run forward() before step().

        Returns:
            ``True`` when forward kinematics should run before stepping.
        """
        return False

    def pumps_app_update(self) -> bool:
        """Whether this visualizer calls omni.kit.app.get_app().update() in step().

        Returns True for visualizers that already pump the Kit
        app loop, so SimulationContext.render() can skip its own app.update() call
        and avoid double-rendering.
        """
        return False

    def get_visualized_env_ids(self) -> list[int] | None:
        """Return env IDs this visualizer is displaying, if any.

        Returns:
            Visualized environment ids, or ``None`` for all environments.
        """
        return self._env_ids

    def get_rendering_dt(self) -> float | None:
        """Get rendering time step.

        Returns:
            Rendering time step override, or ``None`` to use interface default.
        """
        return None

    def set_camera_view(self, eye: tuple, target: tuple) -> None:
        """Set camera view position.

        Args:
            eye: Camera eye position.
            target: Camera target position.
        """
        pass

    def _focal_length_to_vertical_fov_degrees(self, focal_length: float | None = None) -> float:
        """Convert a focal length, by default the config's, to vertical FOV using USD's default aperture."""
        focal_length = float(self.cfg.focal_length if focal_length is None else focal_length)
        if focal_length <= 0.0:
            raise ValueError("VisualizerCfg.focal_length must be positive.")
        return math.degrees(2.0 * math.atan(_USD_DEFAULT_VERTICAL_APERTURE_MM / (2.0 * focal_length)))

    def reset(self, soft: bool = False) -> None:
        """Reset visualizer state.

        Args:
            soft: Whether to perform a soft reset.
        """
        pass

    def _log_initialization_table(self, logger: logging.Logger, title: str, rows: list[tuple[str, Any]]) -> None:
        """Log a compact initialization table for a visualizer.

        Args:
            logger: Logger used to emit the table.
            title: Table title.
            rows: Table row key/value pairs.
        """
        from prettytable import PrettyTable

        table = PrettyTable()
        table.title = title
        table.field_names = ["Field", "Value"]
        table.align["Field"] = "l"
        table.align["Value"] = "l"
        for key, value in rows:
            table.add_row([key, value])
        logger.debug("Visualizer initialization:\n%s", table.get_string())

    def _log_viewer_url(
        self,
        visualizer_name: str,
        viewer_url: str,
    ) -> None:
        """Queue a visible browser URL block for web-based visualizers.

        Args:
            visualizer_name: Name of the visualizer exposing the URL.
            viewer_url: Browser URL for the visualizer.
        """
        parsed_url = urlparse(viewer_url)
        visualizer_label = visualizer_name.removesuffix("Visualizer").lower()
        title = f" {visualizer_label} (listening *:{parsed_url.port}) " if parsed_url.port else f" {visualizer_label} "
        label = "URL"
        label_width = len(label)
        value_width = max(len(viewer_url), len(title) + 2, 21)
        inner_width = label_width + value_width + 9
        left_rule_width = max((inner_width - len(title)) // 2, 1)
        right_rule_width = max(inner_width - len(title) - left_rule_width, 1)

        lines = [
            f"╭{'─' * left_rule_width}{title}{'─' * right_rule_width}╮",
            f"│{' ' * (label_width + 4)}╷{' ' * (value_width + 4)}│",
            f"│   {label:<{label_width}} │ {viewer_url:<{value_width}}   │",
            f"│{' ' * (label_width + 4)}╵{' ' * (value_width + 4)}│",
            f"╰{'─' * inner_width}╯",
        ]
        self._deferred_startup_messages.append("\n" + "\n".join(lines) + "\n")

    def flush_startup_messages(self) -> None:
        """Print deferred startup messages immediately before the workflow update loop starts."""
        for message in self._deferred_startup_messages:
            print(message, flush=True)
        self._deferred_startup_messages.clear()

    def play(self) -> None:
        """Handle simulation play/start. No-op by default."""
        pass

    def pause(self) -> None:
        """Handle simulation pause. No-op by default."""
        pass

    def stop(self) -> None:
        """Handle simulation stop. No-op by default."""
        pass

    def _close_key_event_source(self) -> None:
        """Close window input before native teardown; cleanup failures must not retain the window."""
        source, self._key_event_source = self._key_event_source, None
        if source is not None:
            try:
                source.close()
            except Exception:
                logger.exception("[%s] Keyboard input cleanup failed", type(self).__name__)
