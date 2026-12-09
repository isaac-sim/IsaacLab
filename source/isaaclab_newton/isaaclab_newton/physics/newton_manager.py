# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton physics manager for Isaac Lab."""

from __future__ import annotations

import logging
import re
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import warp as wp
from newton import Axis, Contacts, ModelBuilder, ModelFlags, State
from newton.selection import ArticulationView
from newton.sensors import SensorContact, SensorIMU
from newton.solvers import SolverBase

from pxr import UsdGeom

import isaaclab.cloner as cloner
from isaaclab.physics import OwnedCallback, PhysicsEvent, PhysicsManager
from isaaclab.physics.collision_filter import CollisionFilter
from isaaclab.scene_data import SceneDataBackend, SceneDataProvider
from isaaclab.sim import SimulationContext
from isaaclab.utils.string import resolve_matching_names
from isaaclab.utils.timer import Timer
from isaaclab.utils.version import has_kit

from isaaclab_newton.physics.newton_backend_cfg import NewtonBackendCfg
from isaaclab_newton.physics.newton_builder_cfg import NewtonBuilderCfg
from isaaclab_newton.physics.newton_manager_cfg import NewtonCfg
from isaaclab_newton.renderers.visual_material import (
    VisualMaterialWriter,
    VisualShapeColorWriter,
)

from .newton_backend import NewtonBackend, NewtonCloneRecord, SiteEntry
from .newton_builder import create_builder
from .newton_scene_data import NewtonSceneDataBackend

if TYPE_CHECKING:
    from isaaclab.assets import BaseArticulation
    from isaaclab.managers import ActionManager
    from isaaclab.renderers.base_renderer import VisualMaterialBatch
    from isaaclab.scene import InteractiveScene


logger = logging.getLogger(__name__)


@wp.kernel(enable_backward=False)
def _set_gravity_mask(
    gravity: wp.array(dtype=wp.vec3f), env_mask: wp.array(dtype=wp.bool), model_gravity: wp.array(dtype=wp.vec3f)
):
    """Copy the gravity of the masked worlds into the model."""
    world = wp.tid()
    if env_mask[world]:
        model_gravity[world] = gravity[world]


def create_newton_builder(cfg: NewtonBuilderCfg) -> ModelBuilder:
    """Construct the shared builder: solver-aware under Newton physics, plain otherwise.

    Args:
        cfg: The selected physics configuration.

    Returns:
        An empty builder.
    """
    if isinstance(cfg.physics_cfg, NewtonCfg):
        return create_builder(cfg.physics_cfg)
    return ModelBuilder()


class NewtonManager(PhysicsManager):
    """Newton physics manager for Isaac Lab.

    Runs one :class:`NewtonBackend` through the physics lifecycle and keeps what survives hard resets: the builder,
    site requests, replication outputs and decimation.

    Lifecycle: ``initialize() -> reset() -> step()`` (repeated) ``-> close()``.
    """

    backend_name = "newton"
    per_world_gravity = True

    def __init__(self, cfg: NewtonCfg):
        super().__init__(cfg)
        self._cfg: NewtonCfg = cfg
        self.collision_filter: CollisionFilter | None = None
        self.builder: ModelBuilder | None = None
        """Shared construction builder, acquired at :meth:`initialize` and kept across hard resets."""
        self.backend: NewtonBackend | None = None
        """Data bound to the finalized model; replaced on every hard reset."""
        self.clear()
        self._scene_data_backend = NewtonSceneDataBackend(self)

    @property
    def shares_materials(self) -> bool:
        """Whether contacts read one material table shared by all environments instead of per-shape values."""
        solver_cfg = self._cfg.solver_cfg
        return solver_cfg.class_type.shares_materials(solver_cfg)

    @classmethod
    def provides_implicit_damping(cls) -> bool:
        # Newton's symplectic integrator has no implicit damping.
        return False

    @classmethod
    def setup_deformable_body(cls, prim: Any, deformable_type: str, sim_mesh_prim: Any, vis_mesh_prim: Any) -> None:
        """Apply Newton's deformable anchor schemas.

        Volume visual meshes keep their authored topology; scene data embeds their vertices in the
        simulation tetrahedra. Surface visual meshes take the simulation mesh topology.
        """
        sim_mesh_path = sim_mesh_prim.GetPath().pathString
        token = "PhysicsVolumeDeformableSimAPI" if deformable_type == "volume" else "PhysicsSurfaceDeformableSimAPI"
        if not sim_mesh_prim.AddAppliedSchema(token):
            raise RuntimeError(f"Failed to set {deformable_type} deformable sim API on prim '{sim_mesh_path}'.")
        if deformable_type == "surface":
            vis_mesh = UsdGeom.Mesh(vis_mesh_prim)
            sim_mesh = UsdGeom.Mesh(sim_mesh_prim)
            vis_mesh.GetFaceVertexIndicesAttr().Set(sim_mesh.GetFaceVertexIndicesAttr().Get())
            vis_mesh.GetFaceVertexCountsAttr().Set(sim_mesh.GetFaceVertexCountsAttr().Get())
        if not prim.AddAppliedSchema("PhysicsDeformableBodyAPI"):
            raise RuntimeError(f"Failed to set deformable body API on prim '{prim.GetPath().pathString}'.")

    def apply_collision_filter(self, plan, policy: CollisionFilter | None) -> None:
        self.collision_filter = policy

    def initialize(self, sim_context: SimulationContext) -> None:
        """Initialize the manager with simulation context.

        Args:
            sim_context: Parent simulation context.
        """
        super().initialize(sim_context)
        self.builder = sim_context.get_or_create_backend(NewtonBuilderCfg(physics_cfg=self._cfg))

        # This context imports NewtonManager, so it can only be imported after this module initializes.
        from isaaclab_newton.cloner import NewtonReplicateContext  # noqa: PLC0415

        self.clone_context_type = NewtonReplicateContext

    def reset(self, soft: bool = False) -> None:
        """Reset physics simulation.

        A hard reset (``soft=False``) closes the backend, with its solver, contacts, step callbacks and captured graph,
        and finalizes a new one. Consumers bind to it again on ``PHYSICS_READY``; reacquire ``asset.data`` and its
        arrays afterwards. A soft reset keeps the backend.

        Args:
            soft: If True, skip full reinitialization.
        """
        self.end_freed_owners()
        if not soft:
            self._close_backend(self._sim)
            self.start_simulation()
            self.initialize_solver()

    def _close_backend(self, sim: SimulationContext, *, dispatch_stop: bool = True) -> None:
        """Stop consumers, drop their views, and close the backend, which ``sim`` holds."""
        backend = self.backend
        if backend is None:
            return
        if dispatch_stop:
            self.dispatch_event(PhysicsEvent.STOP)
        self.views.clear()
        self._imu_sensors = []
        self.backend = None
        sim.close_backend(backend)

    def forward(self) -> None:
        """Update articulation kinematics without stepping physics; see :meth:`NewtonBackend.forward`."""
        if self.backend is not None:
            self.backend.forward()

    def video_capture_backend(self) -> str:
        """Newton GL headless perspective video capture."""
        return "newton"

    def _mark_transforms_changed(self) -> None:
        """Publish authored rigid-body changes and invalidate cable geometry."""
        self._scene_data_backend.transforms_timestamp += 1
        self._scene_data_backend.geometry_timestamp += 1
        self._flag_outer_capture()

    def _mark_particles_dirty(self) -> None:
        """Invalidate SDP geometry after native particle writes."""
        self._scene_data_backend.geometry_timestamp += 1
        self._flag_outer_capture()

    def _flag_outer_capture(self) -> None:
        """Flag writes recorded into an outer graph capture."""
        if self.backend.device.is_capturing:
            self.backend.transforms_may_change_on_graph_replay = True

    def supports_step_capture(self) -> bool:
        """Whether the step can be captured: :attr:`~isaaclab_newton.physics.NewtonCfg.use_cuda_graph` is on and
        the solver supports capture."""
        return self.backend is not None and self.backend.capture is not None

    def capture(self, fn: Callable[[], None]) -> Any:
        """Record ``fn`` as the physics step is captured: relaxed, on a stream of its own, while Kit renders."""
        if not self.supports_step_capture():
            return super().capture(fn)
        return self.backend.capture(fn)

    def step(self) -> int:
        """Advance physics by one environment step, or one physics step when the environment runs decimation."""
        sim = self._sim
        if sim is None or not sim.is_playing():
            return 0
        self.end_freed_owners()
        self.backend.step()
        steps = self.after_replay(1)
        return 0 if self.backend.device.is_capturing else steps

    def after_replay(self, num_steps: int) -> int:
        """Publish that the bodies moved, and return the physics steps of the decimation loops the calls ran."""
        self._mark_transforms_changed()
        return num_steps * (self.backend.decimation if self.backend.handles_decimation() else 1)

    def check_step(self) -> None:
        """Check completed device work, including outer graph replays, after publishing state and time."""
        if self.backend is not None and not self.backend.device.is_capturing:
            self.backend.solver_ops.check_step(self._cfg.debug_mode)

    def close(self) -> None:
        """Clean up Newton physics resources."""
        sim = self._sim  # The base class lets go of the simulation, which holds the backend
        super().close()
        self._close_backend(sim, dispatch_stop=False)
        self.clear()
        self.builder = None

    def get_scene_data_backend(self) -> SceneDataBackend | None:
        """Return the SceneDataBackend for the SceneDataProvider."""
        return self._scene_data_backend

    def get_physics_sim_view(self) -> list:
        """Return the registered articulation views."""
        return list(self.views.values())

    def is_fabric_enabled(self) -> bool:
        """Check if fabric interface is enabled (not applicable for Newton)."""
        return False

    def clear(self):
        """Clear all Newton-specific state (callbacks cleared by super().close())."""
        self._close_backend(self._sim, dispatch_stop=False)
        self._decimation = 1
        # solver-output requests by owner; the owner is referenced weakly, so a removed asset or sensor is freed
        self._requested_solver_observables: list[tuple[weakref.ref, set[str]]] = []
        # IMU sensors by owner, which end together with the owner's request for the outputs they read
        self._imu_sensors: list[tuple[weakref.ref, SensorIMU]] = []
        self._handled_actions: tuple[ActionManager, InteractiveScene] | None = None
        # Site requests and replication outputs survive hard resets.
        # (body_pattern, xform floats) -> (label, transform)
        self._site_requests: dict[tuple[str | None, tuple[float, ...]], tuple[str, wp.transform]] = {}
        self._site_index_map: dict[str, SiteEntry] = {}
        self._clone: NewtonCloneRecord | None = None
        self.views.clear()

    def register_site(self, body_pattern: str | None, xform: wp.transform) -> str:
        """Request a site for injection into prototypes before replication.

        Sensors call this during ``__init__``. Identical ``(body_pattern, transform)`` requests share a site,
        and requests persist until :meth:`close`, so sites survive hard resets without being requested again.
        The pattern matches prototype-local body labels (e.g. ``"Robot/finger.*"``) during replication, and wildcard
        patterns create one site per matched body.

        Args:
            body_pattern: Regex matched against body labels, or ``None`` for a global site.
            xform: Site transform relative to the body.

        Returns:
            The assigned site label.
        """
        requests = self._site_requests
        key = (body_pattern, tuple(xform))
        if key not in requests:
            requests[key] = (f"ft_{len(requests)}", xform)
        return requests[key][0]

    def inject_sites(
        self, main_builder: ModelBuilder, source_builders: dict[str, ModelBuilder]
    ) -> tuple[dict[str, int], dict[int, dict[str, list[int]]]]:
        """Add unresolved sites to source builders, or to the main builder for global and shared-asset sites.

        Args:
            main_builder: Top-level builder that receives global sites.
            source_builders: Source builders by source path.

        Returns:
            ``(global_site_indices, source_site_indices)``: global site shape indices by label and
            builder-local site indices by ``id(builder)`` and label.
        """
        global_sites: dict[str, int] = {}
        source_sites: dict[int, dict[str, list[int]]] = {}
        for (body_pattern, _), (label, xform) in self._site_requests.items():
            if label in self._site_index_map:
                continue
            if body_pattern is None:
                global_sites[label] = main_builder.add_site(body=-1, xform=xform, label=label)
                continue
            matched_any = False
            for builder in (*source_builders.values(), main_builder):
                if builder is main_builder and matched_any:
                    break
                indices, names = resolve_matching_names(body_pattern, builder.body_label, raise_when_no_match=False)
                if not indices:
                    continue
                matched_any = True
                sites = [
                    builder.add_site(body=body, xform=xform, label=f"{name}/{label}")
                    for body, name in zip(indices, names)
                ]
                source_sites.setdefault(id(builder), {})[label] = sites
            if not matched_any:
                raise ValueError(f"Site '{label}' with body_pattern '{body_pattern}' matched no builder bodies.")
        return global_sites, source_sites

    def record_clone(self, record: NewtonCloneRecord, site_index_map: dict[str, SiteEntry]) -> None:
        """Record native replication outputs for model finalization and consumers.

        Args:
            record: Replication outputs.
            site_index_map: Sites resolved during replication, by label.
        """
        self._clone = record
        self._site_index_map.update(site_index_map)

    def get_site_index_map(self) -> dict[str, SiteEntry]:
        """Return resolved sites by label."""
        return self._site_index_map

    def get_world_xforms(self) -> list[wp.transform] | None:
        """Return the root transform of each cloned world, or ``None`` without replication."""
        clone = self._clone
        return None if clone is None else clone.world_xforms

    def get_clone_source_builders(self) -> dict[str, ModelBuilder]:
        """Return per-source builders retained from replication, keyed by clone-plan source path."""
        clone = self._clone
        return {} if clone is None else clone.source_builders

    def get_non_finite_worlds(self) -> wp.array:
        """Return faulted worlds; see :meth:`NewtonBackend.get_non_finite_worlds`."""
        return self.backend.get_non_finite_worlds()

    def add_model_change(self, change: ModelFlags) -> None:
        """Register a model change to notify the solver at the next step.

        Inside a graph capture, the refresh of this change alone is recorded instead, so every replay applies it;
        changes queued before the capture stay queued for the next step.
        """
        backend = self.backend
        if wp.get_device(backend.device).is_capturing:
            queued, backend.model_changes = backend.model_changes, {change}
            try:
                backend.notify_model_changes()
            finally:
                backend.model_changes = queued
        else:
            backend.model_changes.add(change)
        if change & ModelFlags.SHAPE_TYPE_AND_SOURCE:
            backend.geometry_change_version += 1

    def set_gravity_mask(self, gravity: wp.array, env_mask: wp.array) -> None:
        """Set the gravity of the masked worlds in the model. Safe to capture in a CUDA graph.

        Args:
            gravity: World-frame gravity of each world [m/s^2]. Shape is (num_envs,), dtype wp.vec3f.
            env_mask: Worlds to set. Shape is (num_envs,), dtype wp.bool.
        """
        model = self.backend.model
        wp.launch(_set_gravity_mask, dim=env_mask.shape[0], inputs=[gravity, env_mask], outputs=[model.gravity])
        self.add_model_change(ModelFlags.MODEL_PROPERTIES)

    def invalidate_fk(
        self,
        env_mask: wp.array | None = None,
        articulation_ids: wp.array | None = None,
        *,
        articulation_mask: wp.array | None = None,
        consume_mask: bool = False,
    ) -> None:
        """Publish an authored-state change and schedule FK; see :meth:`NewtonBackend.invalidate_fk`.

        Asset writers invalidate their own caches separately. Pending work is consumed at the next
        forward, raw-state, rendering, or physics-step boundary.
        """
        self._mark_transforms_changed()
        self.backend.invalidate_fk(
            env_mask, articulation_ids, articulation_mask=articulation_mask, consume_mask=consume_mask
        )

    def invalidate_body_state(self, env_mask: wp.array | None = None, *, consume_mask: bool = False) -> None:
        """Publish directly authored body state; see :meth:`NewtonBackend.invalidate_body_state`."""
        self._mark_transforms_changed()
        self.backend.invalidate_body_state(env_mask, consume_mask=consume_mask)

    def _drain_stale_cuda_error(self) -> None:
        """Clear a stale CUDA error latched on the device before (re)initialization.

        Warp 1.15 leaves the per-thread CUDA error uncleared when
        ``wp_free_device_async`` fails to add a graph memory free node while a
        capture is still registered (its "capture ended" sibling branch clears
        the identical error as benign), and the next Warp array copy then
        surfaces that stale error as its own failure, aborting simulation
        initialization. Draining here keeps a prior simulation lifecycle's
        latched error from poisoning this one. Remove once the upstream Warp
        fix lands.
        """
        device = wp.get_device(str(self._device))
        if not device.is_cuda:
            return
        # Private Warp API: the drain primitives are not exposed publicly; getting the
        # device above guarantees the runtime is initialized. Guard the whole private
        # interaction so a future Warp internals reshuffle degrades to a skipped drain
        # rather than hard-failing simulation start.
        try:
            from warp._src.context import runtime as _wp_runtime

            core = _wp_runtime.core
            # wp_cuda_context_check drains via cudaGetLastError() but returns the
            # post-sync error state (0 once a non-sticky error was drained), and its
            # internal check_cuda() prints the drained error verbatim to stderr;
            # suppress the print and diff Warp's error buffer to report the drain.
            before = core.wp_get_error_string()
            was_enabled = bool(core.wp_is_error_output_enabled())
            core.wp_set_error_output_enabled(0)
            try:
                persistent = core.wp_cuda_context_check(device.context)
            finally:
                core.wp_set_error_output_enabled(1 if was_enabled else 0)
            after = core.wp_get_error_string()
        except (ImportError, AttributeError) as exc:
            logger.warning("Skipping stale CUDA error drain; Warp internals unavailable: %s", exc)
            return

        if persistent != 0:
            logger.error(
                "CUDA error %d persists after drain; the device context is likely unrecoverable: %s",
                persistent,
                after.decode(errors="replace"),
            )
        elif after != before:
            logger.warning(
                "Drained stale CUDA error latched by a prior lifecycle: %s (last Warp error recorded before drain: %s)",
                after.decode(errors="replace"),
                before.decode(errors="replace") or "<none>",
            )

    def start_simulation(self) -> None:
        """Start simulation by finalizing model and initializing state.

        This function finalizes the model and initializes the simulation state.
        Note: Collision pipeline is initialized later in initialize_solver() after
        we determine whether the solver needs external collision detection.
        """
        sim = self._sim
        builder = self.builder
        self._drain_stale_cuda_error()

        logger.info("Dispatching MODEL_INIT callbacks")
        self.dispatch_event(PhysicsEvent.MODEL_INIT)

        # The builder survives hard resets, so sites already added to it are skipped.
        global_sites, body_sites = self.inject_sites(builder, {})
        site_map = self._site_index_map
        site_map.update((label, (index, None)) for label, index in global_sites.items())
        site_map.update((label, (None, [indices])) for label, indices in body_sites.get(id(builder), {}).items())

        device = self._device
        logger.info(f"Finalizing model on device: {device}")
        builder.up_axis = Axis.Z
        clone = self._clone
        cable_bindings = {} if clone is None else clone.cable_bindings
        if (solver_cfg := self._cfg.solver_cfg) is not None:
            solver_cfg.class_type.prepare_builder(solver_cfg, builder)
        collision_cfg = self._cfg.collision_cfg
        cable_scales = None
        if clone is not None and collision_cfg is not None and collision_cfg.sdf_all_shapes is not None:
            cable_scales = clone.cable_scales
        with Timer(
            name="newton_finalize_builder",
            msg="Finalize builder took:",
            activity="Finalizing physics model",
            synchronize="both",
            device=device,
        ):
            cfg = NewtonBackendCfg(physics_cfg=self._cfg, device=sim.device)
            self.backend = sim.get_or_create_backend(cfg, builder=builder, dt=self.get_physics_dt())
            self.backend.model.set_gravity(sim.cfg.gravity)

        self.backend.decimation = self._decimation
        if clone is not None:
            self.backend.particle_ranges = clone.particle_ranges
        self._scene_data_backend.initialize_geometry(
            [] if clone is None else clone.geometry_batches, cable_bindings, cable_scales
        )
        logger.info("Dispatching PHYSICS_READY callbacks")
        self.dispatch_event(PhysicsEvent.PHYSICS_READY)

    def instantiate_builder_from_stage(self):
        """Import the explicitly declared clone plan into the Newton builder."""
        cloner.replicate(self._sim.get_clone_plan())

    def initialize_solver(self) -> None:
        """Build the solver, its contacts and the initial body state; see :meth:`NewtonBackend.init_solver`."""
        backend = self.backend
        sim = self._sim
        plan = sim.get_clone_plan() if sim is not None else None
        if sim is not None:
            backend.solver_init_callbacks.append(self._prepare_visualizer_for_capture)
        with Timer(
            name="newton_initialize_solver",
            msg="Initialize solver took:",
            activity="Initializing solver",
            synchronize="both",
            device=self.get_device(),
        ):
            backend.init_solver(
                None if plan is None else plan.env_template,
                relaxed_capture=self._relaxed_capture,
                observable_kinds=set().union(*(kinds for _, kinds in self._requested_solver_observables)),
                initial_body_variants=() if self._clone is None else self._clone.initial_body_variants,
            )
        if self._handled_actions is not None:
            self._handle_actions()
        self._mark_transforms_changed()

    def _relaxed_capture(self) -> bool:
        """Whether Kit rendering requires relaxed CUDA graph capture."""
        sim = self._sim
        return sim is not None and has_kit() and (sim.has_gui or sim.has_offscreen_render)

    def _prepare_visualizer_for_capture(self) -> None:
        """Let the Newton visualizer register picking forces before the step is captured."""
        if self.backend.solver_ops.applies_body_forces():
            self._sim._prepare_newton_visualizer_for_capture()

    def create_visual_material_writer(self, batches: tuple[VisualMaterialBatch, ...]) -> VisualMaterialWriter:
        """Compile material-to-shape addresses for the active Newton model."""
        return self.backend.create_visual_material_writer(batches)

    def create_visual_shape_color_writer(
        self, asset: BaseArticulation, body_names: tuple[str, ...]
    ) -> VisualShapeColorWriter:
        """Compile selected articulation-body shape addresses for the active Newton model."""
        model = self.backend.model
        view = asset.root_view
        if not isinstance(view, ArticulationView):
            root_expr = asset.cfg.prim_path
            root_expr += (
                "(?:/.*)?" if asset.cfg.articulation_root_prim_path is None else asset.cfg.articulation_root_prim_path
            )
            prim_paths = [path for path in model.articulation_label if re.fullmatch(root_expr, path)]
            view = ArticulationView(model, prim_paths, verbose=False)
        return VisualShapeColorWriter(model, view, body_names)

    def request_solver_observables(self, *kinds: str, owner: object) -> None:
        """Request an owner's solver outputs before initialization; requests survive hard resets.

        The manager references the owner weakly. The request ends when the owner is freed or deregistered, or earlier
        through :meth:`release_solver_observables` when its consumer closes.
        """
        if self.backend is not None and self.backend.solver is not None:
            raise RuntimeError("Request solver observables before the first simulation reset.")
        requests = [(ref, kinds) for ref, kinds in self._requested_solver_observables if ref() is not owner]
        self._requested_solver_observables = [*requests, (self._owner_ref(owner), set(kinds))]

    def release_solver_observables(self, owner: object) -> None:
        """Remove an owner's requests and invalidate the step graph if the active outputs change."""
        requests = [(ref, kinds) for ref, kinds in self._requested_solver_observables if ref() is not owner]
        if len(requests) != len(self._requested_solver_observables):
            self._requested_solver_observables = requests
            self._select_solver_observables()

    def end_freed_owners(self) -> None:
        """End the registrations of freed owners, except while a step is captured; the next step ends them then."""
        if self._owners_freed and (self.backend is None or not self.backend.device.is_capturing):
            super().end_freed_owners()

    def _end_registrations(self, ends: Callable[[weakref.ref], bool]) -> None:
        """Also end the step hooks, IMU sensors and solver-output requests of the selected owners.

        An owner's IMU sensors end together with its request for the outputs they read. Outputs are selected again
        only when a request ended, and the step graph is captured again only when a hook or sensor ended.
        """
        super()._end_registrations(ends)
        requests = [(ref, kinds) for ref, kinds in self._requested_solver_observables if not ends(ref)]
        requests_ended = len(requests) != len(self._requested_solver_observables)
        self._requested_solver_observables = requests
        backend = self.backend
        if backend is None:
            return
        ended_sensors = [sensor for ref, sensor in self._imu_sensors if ends(ref)]
        self._imu_sensors = [(ref, sensor) for ref, sensor in self._imu_sensors if not ends(ref)]
        backend.imu_sensors[:] = [sensor for sensor in backend.imu_sensors if sensor not in ended_sensors]
        graph_changed = bool(ended_sensors)
        for hooks in (
            backend.solver_init_callbacks,
            backend.pre_actuator_callbacks,
            backend.post_actuator_callbacks,
            backend.state_force_callbacks,
            backend.post_solver_substep_callbacks,
            backend.post_step_callbacks,
        ):
            kept = [hook for hook in hooks if hook.owner_ref is None or not ends(hook.owner_ref)]
            if len(kept) != len(hooks):
                hooks[:] = kept
                graph_changed = True
        if requests_ended:
            self._select_solver_observables()
        if graph_changed:
            backend.invalidate_graph()

    def _select_solver_observables(self) -> None:
        """Select the outputs the live requests need; changing them invalidates the step graph.

        Retained outputs keep their allocated arrays.
        """
        backend = self.backend
        if backend is None or backend.solver_observables is None:
            return
        kinds = set().union(*(kinds for _, kinds in self._requested_solver_observables))
        if kinds == backend.solver_observables.kinds:
            return
        backend.solver_observables = backend.solver_observables.select(kinds) if kinds else None
        diagnostic = (
            backend.solver_ops.diagnostic_kinds & backend.solver.supported_observables
            if self._cfg.debug_mode
            else frozenset()
        )
        step_kinds = kinds | diagnostic
        backend.step_observables = backend.step_observables.select(step_kinds) if step_kinds else None
        if backend.contact_observables is not None:
            backend.contact_observables = backend.contact_observables.select(
                step_kinds | SensorContact.solver_observable_kinds
            )
        backend.invalidate_graph()

    def get_solver_observables(self) -> SolverBase.Observables | None:
        """Return caller-requested outputs populated by each solver substep, or ``None`` when unrequested."""
        return self.backend.solver_observables if self.backend is not None else None

    def get_scene_data_provider(self) -> SceneDataProvider:
        """Return the active scene data provider."""
        return self._sim.get_scene_data_provider()

    def activate_newton_actuator_path(self) -> None:
        """Run the model's Newton actuators inside the step; see :meth:`NewtonBackend.activate_actuators`."""
        self.backend.activate_actuators()

    def _hook(self, callback: Callable, owner: object | None) -> OwnedCallback:
        """Return ``callback`` as a step hook that ends with ``owner``; see :class:`~isaaclab.physics.OwnedCallback`."""
        return OwnedCallback(callback, self._owner_ref(owner))

    @staticmethod
    def _unhook(hooks: list[OwnedCallback], callback: Callable) -> bool:
        """Remove ``callback``'s hooks from ``hooks`` and return whether it was registered."""
        kept = [hook for hook in hooks if hook.callback != callback]
        removed = len(kept) != len(hooks)
        hooks[:] = kept
        return removed

    def register_solver_init_callback(self, callback: Callable[[], None], *, owner: object | None = None) -> None:
        """Append a one-shot hook invoked once the solver exists, before the initial FK and any graph capture.

        With an ``owner``, the hook ends with it; see :class:`~isaaclab.physics.OwnedCallback`.
        """
        self.backend.solver_init_callbacks.append(self._hook(callback, owner))

    def unregister_solver_init_callback(self, callback: Callable[[], None]) -> None:
        """Remove a pending one-shot solver initialization hook, if still registered."""
        if self.backend is not None:
            self._unhook(self.backend.solver_init_callbacks, callback)

    def register_pre_actuator_callback(self, callback: Callable[[], None], *, owner: object | None = None) -> None:
        """Append a hook invoked before the Newton actuators of every physics step.

        Each callback is recorded into the captured step, so it must be graph-safe; see
        :attr:`~isaaclab_newton.physics.NewtonCfg.use_cuda_graph`. With an ``owner``, the hook ends with it; see
        :class:`~isaaclab.physics.OwnedCallback`. Hard resets discard hooks; register them again when the new model is
        ready.
        """
        self.backend.pre_actuator_callbacks.append(self._hook(callback, owner))
        self.backend.invalidate_graph()

    def register_post_actuator_callback(self, callback: Callable[[], None], *, owner: object | None = None) -> None:
        """Append a hook invoked after the Newton actuators of every physics step.

        Each callback is recorded into the captured step right after the Newton actuators and before the solver
        substeps, so its writes to ``state``/``control`` are visible to the integrator on the same iteration, and it
        must be graph-safe; see :attr:`~isaaclab_newton.physics.NewtonCfg.use_cuda_graph`. Callbacks fire in
        registration order. With an ``owner``, the hook ends with it; see :class:`~isaaclab.physics.OwnedCallback`.
        Hard resets discard hooks; register them again when the new model is ready.
        """
        self.backend.post_actuator_callbacks.append(self._hook(callback, owner))
        self.backend.invalidate_graph()

    def register_state_force_callback(self, callback: Callable[[State], None], *, owner: object | None = None) -> None:
        """Register a graph-safe callback that applies forces before every solver substep.

        See :attr:`~isaaclab_newton.physics.NewtonCfg.use_cuda_graph` for what graph-safe requires. With an ``owner``,
        the hook ends with it; see :class:`~isaaclab.physics.OwnedCallback`. Hard resets discard hooks; register them
        again when the new model is ready.

        Args:
            callback: Function that adds forces [N, N·m] to the provided state.
            owner: Object whose lifetime the hook follows.
        """
        hooks = self.backend.state_force_callbacks
        if not any(hook.callback == callback for hook in hooks):
            hooks.append(self._hook(callback, owner))
            self.backend.invalidate_graph()

    def unregister_state_force_callback(self, callback: Callable[[State], None]) -> None:
        """Remove a force callback and invalidate Newton's cached step graphs."""
        backend = self.backend
        if backend is not None and self._unhook(backend.state_force_callbacks, callback):
            backend.invalidate_graph()

    def register_post_solver_substep_callback(
        self,
        callback: Callable[[Contacts | None, SolverBase.Observables | None, State, float], None],
        *,
        owner: object | None = None,
    ) -> None:
        """Register a graph-safe hook after each solve, before state swapping and force clearing.

        With an ``owner``, the hook ends with it; see :class:`~isaaclab.physics.OwnedCallback`. Hard resets discard
        hooks; register them again when the new model is ready.

        Args:
            callback: Function receiving contacts, observables, output state and substep duration [s].
            owner: Object whose lifetime the hook follows.
        """
        hooks = self.backend.post_solver_substep_callbacks
        if not any(hook.callback == callback for hook in hooks):
            hooks.append(self._hook(callback, owner))
            self.backend.invalidate_graph()

    def unregister_post_solver_substep_callback(
        self, callback: Callable[[Contacts | None, SolverBase.Observables | None, State, float], None]
    ) -> None:
        """Remove a post-solve callback and invalidate Newton's cached step graphs."""
        backend = self.backend
        if backend is not None and self._unhook(backend.post_solver_substep_callbacks, callback):
            backend.invalidate_graph()

    def register_post_step_callback(self, callback: Callable[[], None], *, owner: object | None = None) -> None:
        """Append a hook invoked once per :meth:`step`, after the last solver substep and before sensors update.

        The hook reflects the state after all decimation iterations of the step. Callbacks must be graph-safe because
        they are recorded into the captured step; see :attr:`~isaaclab_newton.physics.NewtonCfg.use_cuda_graph`.
        With an ``owner``, the hook ends with it; see :class:`~isaaclab.physics.OwnedCallback`. Hard resets discard
        hooks; register them again when the new model is ready.
        """
        self.backend.post_step_callbacks.append(self._hook(callback, owner))
        self.backend.invalidate_graph()

    def unregister_post_step_callback(self, callback: Callable[[], None]) -> None:
        """Remove a post-step callback; removing an absent callback is a no-op."""
        if self.backend is not None and self._unhook(self.backend.post_step_callbacks, callback):
            self.backend.invalidate_graph()

    def set_decimation(self, decimation: int) -> None:
        """Set the decimation count; see :meth:`NewtonBackend.set_decimation`.

        :meth:`handles_decimation` tells whether one :meth:`step` advances the whole decimation loop.
        """
        self._decimation = max(1, decimation)
        if self.backend is not None:
            self.backend.set_decimation(self._decimation)

    def handles_decimation(self) -> bool:
        """Whether :meth:`step` executes the full decimation loop; see :meth:`NewtonBackend.handles_decimation`."""
        return self.backend.handles_decimation()

    def handle_actions(self, actions: ActionManager, scene: InteractiveScene) -> bool:
        """Run the environment's actions and asset writes as pre-actuator callbacks of every physics step.

        Only when both support graph capture; one :meth:`step` then advances the whole decimation loop. Hard resets
        register them again on the new backend.

        Args:
            actions: Environment action manager.
            scene: Scene whose assets write to the simulation.

        Returns:
            Whether the step now applies the actions and writes the assets.
        """
        self._handled_actions = (actions, scene)
        self._handle_actions()
        return self.backend.handles_actions

    def _handle_actions(self) -> None:
        """Register the handled actions and asset writes on the current backend, in the environment's order."""
        actions, scene = self._handled_actions
        if not (actions.is_graphable and scene.is_graphable):
            return
        self.register_pre_actuator_callback(actions.apply_action)
        self.register_pre_actuator_callback(scene.write_data_to_sim)
        self.backend.handles_actions = True

    def add_contact_sensor(
        self,
        body_names_expr: str | list[str] | None = None,
        shape_names_expr: str | list[str] | None = None,
        contact_partners_body_expr: str | list[str] | None = None,
        contact_partners_shape_expr: str | list[str] | None = None,
        verbose: bool = False,
    ) -> SensorContact:
        """Add a contact sensor between bodies or shapes; see :meth:`NewtonBackend.add_contact_sensor`."""
        return self.backend.add_contact_sensor(
            body_names_expr,
            shape_names_expr,
            contact_partners_body_expr,
            contact_partners_shape_expr,
            verbose,
        )

    def add_imu_sensor(self, sites: list[int], *, owner: object) -> SensorIMU:
        """Add an IMU sensor at sites that ends with ``owner``; see :meth:`NewtonBackend.add_imu_sensor`."""
        sensor = self.backend.add_imu_sensor(sites)
        self._imu_sensors.append((self._owner_ref(owner), sensor))
        return sensor
