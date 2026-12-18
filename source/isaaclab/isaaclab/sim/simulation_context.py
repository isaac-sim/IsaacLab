# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import gc
import logging
import re
import traceback
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from types import EllipsisType
from typing import TYPE_CHECKING, Any, ClassVar, overload

import torch
import warp as wp
from isaaclab_newton.physics import NewtonCfg
from typing_extensions import deprecated

from .. import cloner
from .. import sim as sim_utils
from ..app.settings_manager import get_settings_manager
from ..cloner.cloner_cfg import DEFAULT_ENV_TEMPLATE, expand_env_regex_ns
from ..markers.vis_marker_registry import VisMarkerRegistry
from ..physics import PhysicsCfg, PhysicsEvent, PhysicsManager
from ..renderers.render_context import RenderContext
from ..renderers.renderer_cfg import RendererCfg
from ..scene_data import REQUIRES_STAGE_AND_MODEL, SceneDataProvider
from ..utils import instantiate
from ..utils.device import reserve_cuda_graph_memory
from ..utils.images import resolve_display_channels, sensor_key_for_gt_type
from ..utils.string import clear_resolve_matching_names_cache, string_to_callable
from ..utils.version import has_kit
from ..visualizers.base_visualizer import BaseVisualizer
from ..visualizers.image_view import ImageView
from ..visualizers.visualizer_cfg import (
    PerspectiveCameraCfg,
    SceneCameraCfg,
    TrackingCameraCfg,
    migrate_visualizer_cfgs,
)
from .utils import create_new_stage
from .utils import stage as stage_utils

if TYPE_CHECKING:
    from pxr import Usd

    from ..cloner.clone_plan import ClonePlan

from .simulation_cfg import BackendCfg, SimulationCfg
from .spawners import DomeLightCfg, GroundPlaneCfg

logger = logging.getLogger(__name__)


def _with_free_view(
    cameras: list[PerspectiveCameraCfg | SceneCameraCfg],
    eye: tuple[float, float, float],
    lookat: tuple[float, float, float],
    focal_length: float,
) -> list[PerspectiveCameraCfg | SceneCameraCfg]:
    """Return *cameras* with a free perspective view added when it has tracking cameras but no free view of its own.

    A tracking camera follows a robot or frames an environment, so the interactive view that a user moves stays
    available beside it, at the visualizer's own ``eye``, ``lookat`` and ``focal_length``. The free view goes
    right before the first tracking camera, so scene cameras declared ahead of it stay first. This camera policy is
    temporary here: the visualizers should resolve their own camera lists from ``VisualizerCfg.cameras``.
    """
    perspective = [camera for camera in cameras if isinstance(camera, PerspectiveCameraCfg)]
    if perspective and all(isinstance(camera, TrackingCameraCfg) for camera in perspective):
        free = PerspectiveCameraCfg(eye=eye, lookat=lookat, focal_length=focal_length)
        first_tracking = next(i for i, camera in enumerate(cameras) if isinstance(camera, PerspectiveCameraCfg))
        return [*cameras[:first_tracking], free, *cameras[first_tracking:]]
    return cameras


class SimulationContext:
    """Controls simulation lifecycle including physics stepping and rendering.

    This singleton class manages:

    * Physics configuration (time-step, solver parameters via :class:`isaaclab.sim.SimulationCfg`)
    * Simulation state (play, pause, step, stop)
    * Rendering and visualization

    Use :meth:`instance` to retrieve the current context. Construction always creates a new context and makes it the
    current one; a process can hold several, which scenes, assets and sensors are given at construction. Call
    :meth:`close` to close a context.
    """

    # SINGLETON PATTERN

    _instance: SimulationContext | None = None
    _reset_callbacks: ClassVar[dict[str, Callable[[SimulationContext], None]]] = {}

    @classmethod
    def instance(cls) -> SimulationContext | None:
        """Get the singleton instance, or None if not created."""
        return cls._instance

    @classmethod
    def add_reset_callback(cls, name: str, fn: Callable[[SimulationContext], None]) -> None:
        """Register a callback to fire after every :meth:`reset` of any simulation context.

        Unlike :meth:`add_post_visualization_callback`, the callback is registered on the class, so a launcher
        can install it before the script it runs creates its simulation context.

        Args:
            name: Unique identifier. Silently replaces any existing callback with the same name.
            fn: Callable invoked with the reset simulation context once its visualizers are ready.
        """
        cls._reset_callbacks[name] = fn

    @classmethod
    def remove_reset_callback(cls, name: str) -> None:
        """Unregister a previously registered reset callback.

        Args:
            name: Identifier passed to :meth:`add_reset_callback`. No-op if not found.
        """
        cls._reset_callbacks.pop(name, None)

    def __init__(self, cfg: SimulationCfg | None = None):
        """Initialize the simulation context.

        Args:
            cfg: Simulation configuration. Defaults to None (uses default config).
        """
        from pxr import UsdUtils  # noqa: PLC0415

        # Store config
        self.cfg = SimulationCfg() if cfg is None else cfg
        self._backend_registry: list[tuple[Any, Any]] = []
        self.clone_contexts: dict[type[cloner.ReplicateContext], cloner.ReplicateContext] = {}
        """Clone-context instances registered by type before plan dispatch; not native resource owners."""

        use_isaac_sim = has_kit()
        if self.cfg.physics is None:
            self.cfg.physics = NewtonCfg()
        elif not isinstance(self.cfg.physics, PhysicsCfg):
            raise TypeError(
                f"SimulationCfg.physics must be a concrete PhysicsCfg, got {type(self.cfg.physics).__name__}."
            )
        self._physics = self.cfg.physics
        self._physics.class_type._prepare_stage_creation()

        # Get or create stage based on config
        stage_cache = UsdUtils.StageCache.Get()
        if self.cfg.create_stage_in_memory:
            self.stage = create_new_stage()
        else:
            # The current stage (set by create_new_stage, open_stage or test fixtures), unless the current simulation
            # is on it: each simulation has a stage of its own. Stages that other code cached are not taken.
            current = getattr(stage_utils._context, "stage", None)
            previous = SimulationContext._instance
            if current is None or (previous is not None and previous.stage == current):
                current = create_new_stage()
            self.stage = current

        # Ensure stage is in the USD cache
        stage_id = stage_cache.GetId(self.stage).ToLongInt()  # type: ignore[union-attr]
        if stage_id < 0:
            stage_cache.Insert(self.stage)  # type: ignore[union-attr]

        # Set as current stage in thread-local context for get_current_stage()
        stage_utils._context.stage = self.stage

        if use_isaac_sim:
            from isaaclab_isaacsim.app.kit_stage import KitStageBackendCfg  # noqa: PLC0415

            # Kit extensions (PhysX views, articulations, the viewport) find the stage through Kit's USD context
            self.get_or_create_backend(KitStageBackendCfg(stage=self.stage))

        # Acquire settings interface (SettingsManager: standalone dict or Omniverse when available)
        self.settings = get_settings_manager()
        self.cfg.visualizer_cfgs = migrate_visualizer_cfgs(self.cfg.visualizer_cfgs, self.cfg.default_visualizer_cfg)
        self.cfg.default_visualizer_cfg = None
        self.cfg.visualizer_cfgs = [
            cfg.replace(backend=backend) if isinstance(cfg.backend, list) else cfg
            for cfg in self.cfg.visualizer_cfgs
            for backend in (cfg.backend if isinstance(cfg.backend, list) else [cfg.backend])
        ]

        # Initialize USD physics scene and physics manager
        self._init_usd_physics_scene()

        # Normalize "cuda" -> "cuda:<id>" now that the USD physics scene is initialized
        # and /physics/cudaDevice is available. Update cfg.device in-place so all
        # downstream code (physics backends, assets, sensors) sees a consistent value.
        if "cuda" in self.cfg.device and ":" not in self.cfg.device:
            cuda_device = self.get_setting("/physics/cudaDevice")
            device_id = max(0, int(cuda_device) if cuda_device is not None else 0)
            self.cfg.device = f"cuda:{device_id}"

        # Select the process device before constructing any physics, rendering, or visualization backend.
        if "cuda" in self.cfg.device:
            torch.cuda.set_device(self.cfg.device)
        wp.set_device(self.cfg.device)
        # Must precede physics backends and renderers created by this context; see reserve_cuda_graph_memory.
        # TODO: Remove this workaround once the CUDA driver bug in isaac-sim/IsaacLab#8342 is fixed.
        reserve_cuda_graph_memory(self.cfg.device)

        self.backend_manager: PhysicsManager = instantiate(self._physics)
        """Physics backend manager selected by ``cfg.physics``, owned by this context."""
        # Backends can register post-visualization callbacks during initialization.
        self._post_visualization_callbacks: dict[str, tuple[int, Callable[[Any], None]]] = {}
        self.backend_manager.initialize(self)

        # Construct visualizers before cloning; initialize their runtime bindings after physics is ready.
        self._scene_data_provider = SceneDataProvider(self.backend_manager.get_scene_data_backend())
        self._visualizers: list[BaseVisualizer] = []
        self._pending_visualizers: list[BaseVisualizer] = []
        self._visualizers_started = False
        self._reset_requested: bool = False
        # Set by the visualizers and renderers in use; read by the scene data provider.
        self.requires_usd_stage = False
        self.requires_newton_model = False
        # Clone plan published before cfg-owned scene construction. Constructors and
        # backends therefore consume the same immutable layout through one lifecycle.
        self._clone_plan: ClonePlan | None = None
        # Default visualization dt used before/without visualizer initialization.
        self._viz_dt = self.cfg.dt * self.cfg.render_interval

        # Cache commonly-used settings (these don't change during runtime)
        self._has_gui = bool(self.get_setting("/isaaclab/has_gui"))
        self._has_offscreen_render = bool(self.get_setting("/isaaclab/render/offscreen"))
        # Note: has_rtx_sensors is NOT cached because it changes when Camera sensors are created.
        # It is a global setting flipped to True by RTX Camera creation (see Camera._initialize_impl)
        # and is never flipped back. Reset it here so a fresh SimulationContext reflects its own
        # cameras rather than inheriting a stale True from a previously torn-down simulation. RTX
        # cameras created for this instance re-set it to True before it is read.
        self.set_setting("/isaaclab/render/rtx_sensors", False)
        # Preserve rendering initialization, then avoid continuous Fabric synchronization when
        # the only visualizer is used for on-demand headless capture.
        self.set_setting("/physics/fabricUpdateTransformations", self.needs_visualization_step)
        # Set by camera sensors, which draw visual-only geometry regardless of renderer backend.
        self._visual_shapes_required = False
        self._pending_camera_view: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
        self.vis_marker_registry = VisMarkerRegistry()

        # Simulation state
        self._is_playing = False
        self._is_stopped = True

        # Physics steps integrated; the simulation time and the freshness checks of camera sensors derive from it.
        self._physics_step_count: int = 0
        # Monotonic render-generation counter. This increments whenever step_visualization()
        # is executed and lets downstream camera freshness logic distinguish
        # render/reset transitions that occur without advancing physics steps.
        self._render_generation: int = 0

        # Shared renderers for all Camera sensors (compatible renderer_cfg only).
        self._render_context = RenderContext(self._backend_registry)

        # Run renderer post-physics setup.
        self.backend_manager.register_callback(
            lambda _payload: self._render_context.ensure_initialize(),
            PhysicsEvent.PHYSICS_READY,
            order=5,
        )
        self.backend_manager.register_callback(
            lambda _payload: self._render_context.close(), PhysicsEvent.STOP, order=100
        )

        # Publish the context before configured consumers register their clone requirements.
        type(self)._instance = self
        self._create_visualizers()

    def _init_usd_physics_scene(self) -> None:
        """Create and configure the USD physics scene."""
        from pxr import Gf, UsdGeom, UsdPhysics  # noqa: PLC0415

        cfg = self.cfg
        with sim_utils.use_stage(self.stage):
            # Set stage conventions for metric units
            UsdGeom.SetStageUpAxis(self.stage, "Z")
            UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
            UsdPhysics.SetStageKilogramsPerUnit(self.stage, 1.0)

            # Find and delete any existing physics scene.
            # Collect paths first to avoid mutating the stage while traversing,
            # which can invalidate the USD iterator.
            physics_scene_paths = [
                prim.GetPath().pathString for prim in self.stage.Traverse() if prim.GetTypeName() == "PhysicsScene"
            ]
            for path in physics_scene_paths:
                sim_utils.delete_prim(path, stage=self.stage)

            # Create a new physics scene
            if self.stage.GetPrimAtPath(cfg.physics_prim_path).IsValid():
                raise RuntimeError(f"A prim already exists at path '{cfg.physics_prim_path}'.")

            physics_scene = UsdPhysics.Scene.Define(self.stage, cfg.physics_prim_path)

            # Pre-create gravity tensor to avoid torch heap corruption issues (torch 2.1+)
            gravity = torch.tensor(cfg.gravity, dtype=torch.float32, device=self.cfg.device)
            gravity_magnitude = torch.norm(gravity).item()

            if gravity_magnitude == 0.0:
                gravity_direction = [0.0, 0.0, -1.0]
            else:
                gravity_direction = (gravity / gravity_magnitude).tolist()

            physics_scene.CreateGravityDirectionAttr(Gf.Vec3f(*gravity_direction))
            physics_scene.CreateGravityMagnitudeAttr(gravity_magnitude)

    @property
    def physics_sim_view(self):
        """Returns the physics simulation view."""
        return self.backend_manager.get_physics_sim_view()

    @property
    def device(self) -> str:
        """Returns the device on which the simulation is running."""
        return self.backend_manager.get_device()

    @property
    def backend(self) -> str:
        """Returns the tensor backend being used ("numpy" or "torch")."""
        return self.backend_manager.get_backend()

    @property
    def has_gui(self) -> bool:
        """Returns whether GUI is enabled (cached at init)."""
        return self._has_gui

    @property
    def has_offscreen_render(self) -> bool:
        """Returns whether offscreen rendering is enabled (cached at init)."""
        return self._has_offscreen_render

    def is_running(self) -> bool:
        """Return whether the simulation should keep running.

        Without visualizers it keeps running until the caller stops. Once visualizers were started, it keeps
        running while one of them is still open, so closing the last one ends the loop.
        """
        return not self._visualizers_started or any(viz.is_running() and not viz.is_closed for viz in self._visualizers)

    def require_visual_shapes(self) -> None:
        """Record that something in this simulation draws the physics model's visual-only shapes.

        Camera sensors call this from their constructor, before cloning runs, so backends that
        import visual geometry lazily (see :attr:`isaaclab_newton.physics.NewtonCfg.load_visual_shapes`)
        know the geometry is needed even when no viewer or offscreen capture is active.
        """
        self._visual_shapes_required = True

    @property
    def visual_shapes_required(self) -> bool:
        """Whether :meth:`require_visual_shapes` was called for this simulation."""
        return self._visual_shapes_required

    def can_render_rgb_array(self) -> bool:
        """Return whether rgb-array rendering is currently available, including from a headless visualizer."""
        return bool(self.has_gui or self.has_offscreen_render or any(cfg.backend for cfg in self.cfg.visualizer_cfgs))

    @property
    def needs_visualization_step(self) -> bool:
        """Whether the GUI, RTX sensor setting, or a visible visualizer requires periodic visualization steps.

        Headless offscreen capture alone runs on demand. See :meth:`can_render_rgb_array` for capture availability.
        """
        return (
            self._has_gui
            or self.get_setting("/isaaclab/render/rtx_sensors")
            or any(not cfg.headless for cfg in self.cfg.visualizer_cfgs)
        )

    def get_physics_dt(self) -> float:
        """Returns the physics time step [s]."""
        return self.cfg.dt

    def get_physics_step_count(self) -> int:
        """Return the physics steps integrated, counted after each :meth:`step` and :meth:`after_replay`."""
        return self._physics_step_count

    @property
    def render_context(self) -> RenderContext:
        """Shared rendering state for camera backends and visual materials."""
        return self._render_context

    @property
    def render_generation(self) -> int:
        """Returns a monotonic counter for visualization steps."""
        return self._render_generation

    def _create_visualizers(self) -> None:
        """Construct cfg-owned consumers and publish their requirements before scene cloning."""
        resolved = self.cfg.visualizer_cfgs.copy()

        for cfg in resolved:
            if cfg.backend.visualizer_type is not None:
                requires_stage, requires_model = REQUIRES_STAGE_AND_MODEL[cfg.backend.visualizer_type]
                self.requires_usd_stage |= requires_stage
                self.requires_newton_model |= requires_model
            self._render_context.clone_contexts.update(cfg.backend.cloning_contexts)
            self._pending_visualizers.append(cfg.backend.class_type(cfg))

    def initialize_visualizers(self, config_filter: Callable[[Any], bool] | None = None) -> None:
        """Initialize the constructed visualizers after their shared scene has been cloned.

        Args:
            config_filter: Predicate on a visualizer config selecting which pending visualizers to
                initialize, e.g. only the consumers needed before graph capture. Defaults to None (all).
        """
        for visualizer in tuple(self._pending_visualizers):
            if config_filter is not None and not config_filter(visualizer.cfg):
                continue
            cameras = []
            if visualizer.cfg.view is None:
                cameras = list(visualizer.cfg.cameras or [
                    PerspectiveCameraCfg(
                        eye=visualizer.cfg.eye, lookat=visualizer.cfg.lookat, focal_length=visualizer.cfg.focal_length
                    )
                ])  # fmt: skip
            cameras = _with_free_view(cameras, visualizer.cfg.eye, visualizer.cfg.lookat, visualizer.cfg.focal_length)
            if visualizer.cfg.view is None and visualizer.cfg.streaming_view:
                sensors = self._scene_data_provider.get_camera_sensors()
                env_template = self._clone_plan.env_template if self._clone_plan is not None else DEFAULT_ENV_TEMPLATE
                for gt_type in visualizer.cfg.streaming_gt_types:
                    sensor_key_for_gt_type(gt_type)
                # tracking cameras only add to the scene cameras the visualizer would find on its own
                discovered = visualizer.cfg.cameras is None or visualizer.cfg.tracking_cameras_only()
                if discovered:
                    if visualizer.cfg.streaming_sensor_prim_path is not None:
                        cameras.insert(0, SceneCameraCfg(prim_path=visualizer.cfg.streaming_sensor_prim_path))
                    else:
                        for camera in sensors.values():
                            # A sensor without the requested channels still shows its own, such as depth only.
                            if resolve_display_channels(visualizer.cfg.streaming_gt_types, camera.cfg.data_types):
                                cameras.append(camera)
                for index, source in enumerate(cameras):
                    if not isinstance(source, SceneCameraCfg):
                        continue
                    path = expand_env_regex_ns(source.prim_path, env_template)
                    pattern = path.replace("%d", "[^/]+").replace("{}", "[^/]+")
                    pattern = re.sub(r"(?<=/)\*(?=/|$)", "[^/]+", pattern)
                    for camera in sensors.values():
                        if camera.cfg.prim_path == path:
                            break
                        matches_prim_path = camera._view is not None and any(
                            re.fullmatch(pattern, str(prim.GetPath())) for prim in camera._view.prims
                        )
                        if matches_prim_path:
                            break
                    else:
                        available_paths = sorted(camera.cfg.prim_path for camera in sensors.values())
                        raise ValueError(
                            f"No scene Camera matches prim_path={path!r}. "
                            f"Declare a CameraCfg in the scene; available paths: {available_paths}."
                        )
                    cameras[index] = camera
            visualizer.initialize(self, cameras=cameras)
            self._pending_visualizers.remove(visualizer)
            self._visualizers.append(visualizer)
            self._visualizers_started = True
            if self._pending_camera_view is not None:
                visualizer.set_camera_view(*self._pending_camera_view)
        if not self._pending_visualizers:
            self._pending_camera_view = None

    def get_scene_data_provider(self) -> SceneDataProvider:
        """Return the scene data provider shared by visualizers and renderers."""
        return self._scene_data_provider

    def register_interactive_scene(self, scene) -> None:
        """Register the active scene so scene data providers can expose scene-owned sensors."""
        self._scene_data_provider.set_interactive_scene(scene)

    def get_clone_plan(self) -> ClonePlan | None:
        """Return the clone plan published by the scene.

        Set before cfg-owned scene construction and retained through backend replication.
        ``None`` until a clone lifecycle begins.
        """
        return self._clone_plan

    def set_clone_plan(self, plan: ClonePlan | None) -> None:
        """Set the cloner's active clone plan."""
        self._clone_plan = plan

    @property
    def visualizers(self) -> list[BaseVisualizer]:
        """Returns the list of active visualizers."""
        return self._visualizers

    def get_visualization_dt(self) -> float:
        """Return the time step passed to visualizers by :meth:`step_visualization`, in seconds.

        Active visualizers are checked in registration order. The first positive value from
        :meth:`~isaaclab.visualizers.BaseVisualizer.get_visualization_dt` applies to all visualizers.
        The default is ``cfg.dt * cfg.render_interval``.

        This value does not set individual camera sensors' capture rates.
        """
        if type(self).get_rendering_dt is not SimulationContext.get_rendering_dt:
            warnings.warn(
                "SimulationContext.get_rendering_dt() is deprecated. Override get_visualization_dt() instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            return self.get_rendering_dt()
        return self._resolve_visualization_dt()

    def _resolve_visualization_dt(self) -> float:
        """Select the first positive override in registration order."""
        for viz in self._visualizers:
            if type(viz).get_visualization_dt is not BaseVisualizer.get_visualization_dt:
                viz_dt = viz.get_visualization_dt()
            elif type(viz).get_rendering_dt is not BaseVisualizer.get_rendering_dt:
                warnings.warn(
                    "BaseVisualizer.get_rendering_dt() is deprecated. Override get_visualization_dt() instead.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                viz_dt = viz.get_rendering_dt()
            else:
                continue
            if viz_dt is not None and viz_dt > 0:
                return float(viz_dt)
        return self._viz_dt

    def set_camera_view(self, eye: Sequence[float], target: Sequence[float]) -> None:
        """Set camera view on all visualizers that support it.

        Args:
            eye: Camera eye position in the world frame [m], as a three-element sequence.
            target: Camera target position in the world frame [m], as a three-element sequence.
        """
        eye, target = tuple(eye), tuple(target)
        self._pending_camera_view = (eye, target)
        for viz in self._visualizers:
            viz.set_camera_view(eye, target)

    def add_post_visualization_callback(self, name: str, fn: Callable[[Any], None], order: int = 0) -> None:
        """Register a callback to run after the visualizers and backend hooks in each visualization step.

        Args:
            name: Unique identifier. Silently replaces any existing callback with the same name.
            fn: Callable invoked with a single ``None`` argument at the end of each :meth:`step_visualization` call.
            order: Execution order relative to other callbacks. Lower values fire first.
        """
        self._post_visualization_callbacks[name] = (order, fn)

    def remove_post_visualization_callback(self, name: str) -> None:
        """Unregister a post-visualization callback.

        Args:
            name: Identifier passed to :meth:`add_post_visualization_callback`. No-op if not found.
        """
        self._post_visualization_callbacks.pop(name, None)

    def forward(self) -> None:
        """Update kinematics without stepping physics."""
        self.backend_manager.forward()

    def _prepare_newton_visualizer_for_capture(self, _payload=None) -> None:
        """Initialize or rebind the Newton viewer before solver graph capture."""
        # Picking applies forces inside solver substeps, so its kernels and buffers
        # must exist during graph capture. Render-only viewers can initialize later.
        self.initialize_visualizers(self._requires_pre_capture_newton_init)
        for viz in (viz for viz in self._visualizers if self._requires_pre_capture_newton_init(viz.cfg)):
            viz.reset(soft=False)

    @staticmethod
    def _requires_pre_capture_newton_init(cfg: Any) -> bool:
        """Return whether a config contributes Newton picking inputs to capture."""
        return cfg.backend.visualizer_type == "newton" and cfg.backend.enable_picking and not cfg.headless

    def reset(self, soft: bool = False) -> None:
        """Reset the simulation.

        Args:
            soft: If True, skip full reinitialization.
        """
        # Standalone cameras may register after scene construction but before the first reset.
        routing = {
            string_to_callable(context) if isinstance(context, str) else context: set()
            for context in self._render_context.clone_contexts
        }
        for context in tuple(routing):
            if context in routing:
                context.prepare(self, routing)
        self.backend_manager.reset(soft)
        for _, resource in self._backend_registry:
            if isinstance(resource, ImageView):
                resource.invalidate()
        for viz in self._visualizers:
            viz.reset(soft)
        # Initialize visualizers not prepared by a backend-specific pre-capture hook.
        self.initialize_visualizers()
        self._render_context.finalize_consumers(self._visualizers, rebuild=not soft)
        # Start the timeline so the play button is pressed
        self.backend_manager.play()
        self._is_playing = True
        self._is_stopped = False
        for callback in tuple(self._reset_callbacks.values()):
            callback(self)

    @overload
    def step(self, *, visualize: bool = True) -> None: ...

    @overload
    @deprecated("The render argument to SimulationContext.step() is deprecated. Use visualize= instead.")
    def step(self, render: bool, *, visualize: bool = ...) -> None: ...

    def step(self, render: bool | EllipsisType = ..., *, visualize: bool | EllipsisType = ...) -> None:
        """Step physics and optionally advance visualization.

        If the timeline is paused (e.g. via the GUI), this method blocks and keeps
        the visualizer responsive until the timeline is resumed or stopped.

        Args:
            render: Deprecated positional or keyword argument. Use ``visualize`` instead.
            visualize: Whether to advance visualization after stepping physics when the simulation needs
                a visualization step. Defaults to True if neither argument is supplied.

        Raises:
            TypeError: If both arguments are supplied with different values.
        """
        if render is not ...:
            if visualize is not ... and visualize != render:
                raise TypeError("SimulationContext.step() received conflicting values for render and visualize.")
            warnings.warn(
                "The render argument to SimulationContext.step() is deprecated. Use visualize= instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            visualize = render
        elif visualize is ...:
            visualize = True

        # Block while the GUI timeline is paused so the entire training loop freezes.
        # See: https://github.com/isaac-sim/IsaacLab/issues/4279
        self._wait_while_paused()
        self._physics_step_count += self.backend_manager.step()
        self.backend_manager.check_step()
        if visualize and self.needs_visualization_step:
            self.step_visualization()

    def _wait_while_paused(self) -> None:
        """Block while the timeline or a visualizer is paused, keeping the visualizers responsive."""
        self.backend_manager.wait_for_playing()
        visualizers_to_remove = []
        for viz in self._visualizers:
            try:
                while viz.is_training_paused() and viz.is_running():
                    viz.step(0.0)
            except Exception as exc:
                logger.error("Error stepping visualizer '%s': %s", type(viz).__name__, exc)
                visualizers_to_remove.append(viz)
        self._remove_visualizers(visualizers_to_remove)

    def after_replay(self, num_steps: int) -> None:
        """Do the host work of :meth:`step` for steps whose device work a CUDA graph replayed.

        A replayed graph runs the physics steps it recorded, but not their host work: this blocks while the timeline
        or a visualizer is paused, lets the physics backend account for the steps, and counts the physics steps they
        integrated.

        Args:
            num_steps: Calls of :meth:`step` that the graph recorded.
        """
        self._wait_while_paused()
        self._physics_step_count += self.backend_manager.after_replay(num_steps)
        self.backend_manager.check_step()

    def step_visualization(self, mode: int | None = None, skip_app_pumping: bool = False) -> None:
        """Advance visualizers and run backend hooks and post-visualization callbacks.

        Camera sensors request images from their configured renderer when refreshing their buffers.

        Args:
            mode: Unused. Accepted for compatibility.
            skip_app_pumping: Skip visualizers that drive the Kit app loop. Standalone visualizers
                and post-visualization callbacks still run.
        """
        self.backend_manager.pre_render()
        self.update_visualizers(self.get_visualization_dt(), skip_app_pumping=skip_app_pumping)
        self.backend_manager.after_visualizers_render()
        for _, callback in sorted(self._post_visualization_callbacks.values(), key=lambda x: x[0]):
            callback(None)
        self._render_generation += 1

    def update_visualizers(self, dt: float, skip_app_pumping: bool = False) -> None:
        """Update visualizers without triggering renderer/GUI.

        Args:
            dt: Simulation time-step in seconds.
            skip_app_pumping: When True, skip visualizers whose :meth:`~BaseVisualizer.pumps_app_update`
                returns True. This is used when the environment's ``render_enabled``
                flag is False — cameras and the Kit app loop are skipped, but standalone visualizers
                (Newton, Rerun, Viser) still receive updates.
        """
        if not self._visualizers:
            return

        for viz in self._visualizers:
            viz.flush_startup_messages()

        if any(viz.requires_forward_before_step() for viz in self._visualizers):
            self.backend_manager.forward()

        # Marker callbacks update VisualizationMarkers state; visualizer step()
        # consumes that state later in this method. Live-plot panels register in the same
        # registry and their flag is independent of markers, so gate on either capability.
        if any(
            viz.supports_markers() or (viz.supports_live_plots() and viz.cfg.enable_live_plots)
            for viz in self._visualizers
        ):
            self.vis_marker_registry.dispatch_callbacks()

        visualizers_to_remove = []
        for viz in self._visualizers:
            try:
                # When skip_app_pumping is set, skip Kit-like visualizers that call app.update()
                if skip_app_pumping and viz.pumps_app_update():
                    continue
                if viz.is_closed or not viz.is_running():
                    state = "closed" if viz.is_closed else "not running"
                    logger.info("Visualizer %s: %s", state, type(viz).__name__)
                    visualizers_to_remove.append(viz)
                    continue
                if viz.is_rendering_paused():
                    # Keep non-Kit visualizer event loops responsive while rendering is paused.
                    # Newton/Rerun/Viser need step(0.0) so GL/UI can process input (e.g. Resume).
                    # Kit is skipped: step() would call app.update(), which must not run during pause.
                    if not viz.pumps_app_update():
                        viz.step(0.0)
                    continue
                if viz.is_training_paused():
                    viz.step(0.0)
                    continue
                viz.step(dt)
            except Exception as exc:
                logger.error("Error stepping visualizer '%s': %s", type(viz).__name__, exc)
                visualizers_to_remove.append(viz)

        self._remove_visualizers(visualizers_to_remove)

    def _remove_visualizers(self, visualizers: list[BaseVisualizer]) -> None:
        """Close and remove visualizers that can no longer be stepped."""
        for viz in visualizers:
            try:
                viz.close()
                self._visualizers.remove(viz)
                logger.info("Removed visualizer: %s", type(viz).__name__)
            except Exception as exc:
                logger.error("Error closing visualizer: %s", exc)

    def play(self) -> None:
        """Start or resume the simulation."""
        self.backend_manager.play()
        for viz in self._visualizers:
            viz.play()
        self._is_playing = True
        self._is_stopped = False

    def pause(self) -> None:
        """Pause the simulation (can be resumed with play)."""
        self.backend_manager.pause()
        for viz in self._visualizers:
            viz.pause()
        self._is_playing = False

    def stop(self) -> None:
        """Stop the simulation completely."""
        self.backend_manager.stop()
        for viz in self._visualizers:
            viz.stop()
        self._is_playing = False
        self._is_stopped = True

    def request_reset(self) -> None:
        """Request an episode reset from a UI control (e.g. the Kit window button).

        The request is consumed on the next call to :meth:`consume_reset_request`.
        """
        self._reset_requested = True

    def consume_reset_request(self) -> bool:
        """Return ``True`` if any visualizer or UI control requested an episode reset and clear the flag.

        Checks both the simulation-context-level flag (set by :meth:`request_reset`) and
        each visualizer's own flag. All flags are cleared atomically so a single reset
        is triggered even when multiple sources fire in the same step.

        Returns:
            ``True`` once when a reset was requested, then ``False`` until the next request.
        """
        requested = self._reset_requested
        self._reset_requested = False
        for viz in self._visualizers:
            requested |= viz.consume_reset_request()
        return requested

    def is_playing(self) -> bool:
        """Returns True if simulation is playing (not paused or stopped)."""
        return self._is_playing

    def is_stopped(self) -> bool:
        """Returns True if simulation is stopped (not just paused)."""
        return self._is_stopped

    def set_setting(self, name: str, value: Any) -> None:
        """Set a setting value."""
        self.settings.set(name, value)

    def get_setting(self, name: str) -> Any:
        """Get a setting value."""
        return self.settings.get(name)

    def get_backends(self, cfg_type: type) -> tuple[Any, ...]:
        """Return registered resources whose configurations have the requested type.

        Args:
            cfg_type: Configuration class, including its subclasses.

        Returns:
            A snapshot of matching resources in registration order.
        """
        return tuple(resource for cfg, resource in self._backend_registry if isinstance(cfg, cfg_type))

    def get_or_create_backend(self, cfg: Any, **kwargs: Any) -> Any:
        """Return the simulation-owned object for a construction configuration.

        Equal configurations of the same concrete type share a resource. Finalize configurations
        before registration and treat them as read-only afterward; use a new cfg for new settings.
        ``BackendCfg`` declares a resource requiring ``close()``; other cfgs declare Python-owned data.

        Args:
            cfg: Construction inputs. A cache miss constructs ``instantiate(cfg, **kwargs)``.
            **kwargs: Simulation-owned dependencies, passed only on construction; cfg defines sharing.

        Returns:
            The existing or newly constructed resource.
        """
        for registered_cfg, resource in self._backend_registry:
            if type(registered_cfg) is type(cfg) and registered_cfg == cfg:
                return resource
        if isinstance(cfg, RendererCfg):
            self._render_context.validate_renderer_cfg(cfg)
            kwargs["sim"] = self
        resource = instantiate(cfg, **kwargs)
        self._backend_registry.append((cfg, resource))
        if isinstance(cfg, RendererCfg):
            self._render_context.register_renderer(cfg, resource)
        return resource

    def close_backend(self, backend: Any) -> None:
        """Release one registered object by identity.

        ``BackendCfg`` resources are closed; plain construction data only loses its registry reference.
        A failed release retains the registry entry so teardown can be retried.

        Args:
            backend: The exact registered resource to close, not its configuration.

        Raises:
            KeyError: The backend is not registered with this context.
        """
        for index, (cfg, resource) in enumerate(self._backend_registry):
            if resource is backend:
                if isinstance(cfg, BackendCfg):
                    resource.close()
                self._backend_registry.pop(index)
                if isinstance(cfg, RendererCfg):
                    self._render_context._prepared_renderer_ids.discard(id(resource))
                return
        raise KeyError(backend)

    def close(self) -> None:
        """Stop this simulation and clean up its resources; no simulation is current after the current one closes."""
        _raise_teardown_errors(self._release())

    @classmethod
    def clear_instance(cls) -> None:
        """Close the current simulation, if there is one."""
        if cls._instance is not None:
            # No reference to the simulation outlives its release, so the collection that follows frees it.
            _raise_teardown_errors(cls._instance._release())

    def _release(self) -> list[Exception]:
        """Release the simulation's resources, leave no simulation current if it was the current one, and return the
        errors that its teardown raised."""
        teardown_errors: list[Exception] = []

        def run_cleanup(callback: Callable[[], Any]) -> None:
            try:
                callback()
            except Exception as exc:
                teardown_errors.append(exc)

        try:
            # Stop task producers and deliver STOP before releasing their resources.
            run_cleanup(self.stop)
            # Detach PhysX before any stage-bound resource or prim is deleted.
            run_cleanup(self.backend_manager.close)

            # Close camera renderers after STOP invalidates camera-owned render data and
            # before the stage is closed so stage-bound renderer resources remain valid.
            run_cleanup(self._render_context.close)
            for cfg, resource in tuple(self._backend_registry):
                if isinstance(cfg, RendererCfg):
                    run_cleanup(lambda resource=resource: self.close_backend(resource))

            # Give every visualizer a chance to release its resources.
            for viz in (*self._visualizers, *self._pending_visualizers):
                run_cleanup(viz.close)
            self._visualizers.clear()
            self._pending_visualizers.clear()

            self.clone_contexts.clear()
            # Newest first: the Kit USD-context backend, registered first, closes last but
            # before close_stage() releases the stage.
            for cfg, resource in reversed(self._backend_registry):
                if isinstance(cfg, BackendCfg) and not isinstance(cfg, RendererCfg):
                    run_cleanup(lambda resource=resource: resource.close())
            self._backend_registry.clear()

            # Tear down the stage. We skip clear_stage() (prim-by-prim deletion) since
            # close_stage() + app shutdown destroy the entire stage at once.
            run_cleanup(lambda: stage_utils.close_stage(self.stage))

            # Discard cached name-resolution data from destroyed assets.
            run_cleanup(clear_resolve_matching_names_cache)
        finally:
            if SimulationContext._instance is self:
                SimulationContext._instance = None
        return teardown_errors

    @classmethod
    def clear_stage(cls) -> None:
        """Clear the current USD stage (preserving /World and PhysicsScene).

        Uses a predicate that preserves /World and PhysicsScene while also
        respecting the default deletability checks (ancestral prims, etc.).
        """
        if cls._instance is None:
            return

        def _predicate(prim: Usd.Prim) -> bool:
            return prim.GetPath().pathString != "/World" and prim.GetTypeName() != "PhysicsScene"

        sim_utils.clear_stage(predicate=_predicate)

    # Deprecated APIs

    @deprecated(
        "SimulationContext.get_rendering_dt() is deprecated. Use SimulationContext.get_visualization_dt() instead."
    )
    def get_rendering_dt(self) -> float:
        """Deprecated alias for :meth:`get_visualization_dt`."""
        # A legacy override calling super() must not dispatch back to itself.
        if type(self).get_rendering_dt is not SimulationContext.get_rendering_dt:
            return self._resolve_visualization_dt()
        return self.get_visualization_dt()

    @property
    def physics_manager(self) -> PhysicsManager:
        """Deprecated alias of :attr:`backend_manager`."""
        warnings.warn(
            "SimulationContext.physics_manager is deprecated; use SimulationContext.backend_manager.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.backend_manager

    @property
    @deprecated("SimulationContext.is_rendering is deprecated. Use SimulationContext.needs_visualization_step instead.")
    def is_rendering(self) -> bool:
        """Deprecated alias for :attr:`needs_visualization_step`."""
        return self.needs_visualization_step

    @deprecated("SimulationContext.render() is deprecated. Use SimulationContext.step_visualization() instead.")
    def render(self, mode: int | None = None, skip_app_pumping: bool = False) -> None:
        """Deprecated alias for :meth:`step_visualization`."""
        self.step_visualization(mode=mode, skip_app_pumping=skip_app_pumping)

    @deprecated("SimulationContext.add_render_callback() is deprecated. Use add_post_visualization_callback() instead.")
    def add_render_callback(self, name: str, fn: Callable[[Any], None], order: int = 0) -> None:
        """Deprecated alias for :meth:`add_post_visualization_callback`."""
        self.add_post_visualization_callback(name, fn, order)

    @deprecated(
        "SimulationContext.remove_render_callback() is deprecated. Use remove_post_visualization_callback() instead."
    )
    def remove_render_callback(self, name: str) -> None:
        """Deprecated alias for :meth:`remove_post_visualization_callback`."""
        self.remove_post_visualization_callback(name)


def _raise_teardown_errors(teardown_errors: list[Exception]) -> None:
    """Collect garbage once a simulation released its resources, and raise the errors of its teardown."""
    try:
        gc.collect()
    except Exception as exc:
        teardown_errors.append(exc)
    logger.info("SimulationContext cleared")
    if len(teardown_errors) == 1:
        raise teardown_errors[0]
    if teardown_errors:
        details = "; ".join(f"{type(error).__name__}: {error}" for error in teardown_errors)
        msg = f"SimulationContext.close(): {len(teardown_errors)} error(s) occurred during teardown: {details}"
        raise RuntimeError(msg) from teardown_errors[0]


@contextmanager
def build_simulation_context(
    create_new_stage: bool = True,
    gravity_enabled: bool = True,
    device: str | None = None,
    dt: float = 0.01,
    sim_cfg: SimulationCfg | None = None,
    add_ground_plane: bool = False,
    add_lighting: bool = False,
    auto_add_lighting: bool = False,
) -> Iterator[SimulationContext]:
    """Context manager to build a simulation context with the provided settings.

    Args:
        create_new_stage: Whether to create a new stage. Defaults to True.
        gravity_enabled: Whether to enable gravity. Defaults to True.
        device: Device to run the simulation on. When given alongside ``sim_cfg``,
            overrides ``sim_cfg.device`` so the caller's explicit choice wins
            (most test callers pass both, expecting this behavior). Defaults to
            ``None``, meaning ``sim_cfg.device`` is left untouched and a freshly
            built ``sim_cfg`` uses :class:`SimulationCfg`'s default device.
        dt: Time step for the simulation. Defaults to 0.01.
        sim_cfg: SimulationCfg to use. Defaults to None.
        add_ground_plane: Whether to add a ground plane. Defaults to False.
        add_lighting: Whether to add a dome light. Defaults to False.
        auto_add_lighting: Whether to auto-add lighting if GUI present. Defaults to False.

    Yields:
        The simulation context to use for the simulation.
    """
    sim: SimulationContext | None = None
    try:
        if create_new_stage:
            # ``create_new_stage`` is shadowed here by the bool parameter, so call via the namespace.
            sim_utils.create_new_stage()

        if sim_cfg is None:
            gravity = (0.0, 0.0, -9.81) if gravity_enabled else (0.0, 0.0, 0.0)
            sim_cfg = SimulationCfg(dt=dt, gravity=gravity)
        if device is not None:
            # Honor the explicit device kwarg in both branches: when sim_cfg is
            # freshly built, this picks the device; when sim_cfg is passed in,
            # this overrides its (possibly default) device. Without the override,
            # callers passing both ``sim_cfg=<built-with-default-device>`` and
            # ``device=cuda:N`` silently got sim_cfg's device, causing warp
            # kernel-launch mismatches when test fixtures allocated tensors on
            # the requested device while assets resolved their device from the
            # untouched sim_cfg.
            sim_cfg.device = device

        sim = SimulationContext(sim_cfg)

        if add_ground_plane:
            cfg = GroundPlaneCfg()
            cfg.func("/World/defaultGroundPlane", cfg)

        if add_lighting or (auto_add_lighting and sim.has_gui):
            cfg = DomeLightCfg(
                color=(0.1, 0.1, 0.1), enable_color_temperature=True, color_temperature=5500, intensity=10000
            )
            cfg.func(prim_path="/World/defaultDomeLight", cfg=cfg, translation=(0.0, 0.0, 10.0))

        yield sim

    except Exception:
        logger.error(traceback.format_exc())
        raise
    finally:
        if sim is not None:
            sim.clear_instance()
