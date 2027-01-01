# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton simulation data bound to one finalized model, and how it is stepped."""

from __future__ import annotations

import contextlib
import logging
import math
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
from itertools import chain
from typing import TYPE_CHECKING, Any

import torch
import warp as wp
from newton import Axis, CollisionPipeline, Contacts, GeoType, Mesh, Model, ModelBuilder, ShapeFlags, State
from newton.geometry import HydroelasticSDF
from newton.sensors import SensorContact, SensorIMU
from newton.solvers import SolverBase

from isaaclab.actuators.newton.adapter import without_mathdx_gemm
from isaaclab.physics import OwnedCallback
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from isaaclab.utils.buffers import TimestampedBuffer
from isaaclab.utils.timer import Timer
from isaaclab.utils.warp.wrench import pack_body_wrench_to_world

from isaaclab_newton.renderers.visual_material import VisualMaterialWriter

from .newton_builder_cfg import NewtonBuilderCfg
from .newton_collision_cfg import NewtonCollisionPipelineCfg
from .newton_manager_cfg import NewtonCfg

if TYPE_CHECKING:
    from isaaclab.actuators.newton import NewtonActuatorAdapter
    from isaaclab.renderers.base_renderer import VisualMaterialBatch

    from .monitors import NewtonMonitor
    from .newton_backend_cfg import NewtonBackendCfg
    from .newton_solver import NewtonSolver

logger = logging.getLogger(__name__)

CAPTURE_LOCK = threading.RLock()
"""Held while :func:`capture_graph` records: Warp's current stream is that of the process, so what another thread
launches meanwhile would join the graph. Threads that step beside one that builds a scene hold it while they launch."""

SiteEntry = tuple[int, None] | tuple[None, list[list[int]]]
"""Resolved site: ``(global_shape_index, None)`` for a global site, or ``(None, per_world_indices)``."""


@wp.kernel(enable_backward=False)
def _body_acceleration(
    start: wp.array(dtype=wp.spatial_vectorf),
    end: wp.array(dtype=wp.spatial_vectorf),
    inv_dt: float,
    acceleration: wp.array(dtype=wp.spatial_vectorf),
):
    body = wp.tid()
    acceleration[body] = (end[body] - start[body]) * inv_dt


@cache
def _make_flag_worlds_and_articulations(num_articulations: int, masked: bool) -> wp.Kernel:
    """Specialize the flag kernel for a view's articulation count and whether an articulation mask selects them."""

    @wp.kernel(enable_backward=False, module="unique")
    def flag_worlds_and_articulations(
        env_mask: wp.array(dtype=wp.bool),
        articulation_ids: wp.array2d(dtype=wp.int32),
        articulation_world: wp.array(dtype=wp.int32),
        articulation_mask: wp.array(dtype=wp.bool),
        consume_mask: bool,
        world_mask: wp.array(dtype=wp.bool),
        fk_mask: wp.array(dtype=wp.bool),
    ):
        """Flag the masked envs' articulations for FK and their worlds for a solver reset.

        Global articulations (world ``-1``) get FK without resetting the global world. Optionally consumes the env mask.
        """
        env = wp.tid()
        if not env_mask[env]:
            return
        for view_articulation in range(wp.static(num_articulations)):
            if wp.static(masked):
                if not articulation_mask[view_articulation]:
                    continue
            articulation = articulation_ids[env, view_articulation]
            fk_mask[articulation] = True
            world = articulation_world[articulation]
            if world >= 0:
                world_mask[world] = True
        if consume_mask:
            env_mask[env] = False

    return flag_worlds_and_articulations


@wp.kernel(enable_backward=False)
def _select_resets(rigid: wp.array[wp.bool], particles: wp.array[wp.bool], active: wp.array[int]):
    """A particle reset refreshes rigid history too. Exclude those worlds from the rigid reset."""
    world = wp.tid()
    if particles[world]:
        rigid[world] = False
        wp.atomic_or(active, 1, 1)
    elif rigid[world]:
        wp.atomic_or(active, 0, 1)


@wp.kernel(enable_backward=False)
def _flag_worlds(env_mask: wp.array(dtype=wp.bool), consume_mask: bool, world_mask: wp.array(dtype=wp.bool)):
    """Flag reset work for the masked worlds without requesting FK; optionally consume the env mask."""
    world = wp.tid()
    if not env_mask[world]:
        return
    world_mask[world] = True
    if consume_mask:
        env_mask[world] = False


@wp.kernel(enable_backward=False)
def _compose_body_forces(
    world: wp.array(dtype=wp.spatial_vectorf),
    local: wp.array(dtype=wp.spatial_vectorf),
    poses: wp.array(dtype=wp.transformf),
    out: wp.array(dtype=wp.spatial_vectorf),
):
    """Apply the body-local COM wrench at the current orientation alongside the world-fixed wrench."""
    i = wp.tid()
    wrench = local[i]
    rotation = wp.transform_get_rotation(poses[i])
    out[i] = world[i] + pack_body_wrench_to_world(wp.spatial_top(wrench), wp.spatial_bottom(wrench), rotation)


@dataclass
class NewtonCloneRecord:
    """Native replication outputs, kept across hard resets."""

    world_xforms: list[wp.transform] | None
    """Root transform of each cloned world, or ``None`` without replication."""
    source_builders: dict[str, ModelBuilder]
    """Per-source builders, keyed by clone-plan source path."""
    particle_ranges: dict[str, tuple[int, int]]
    """``(start, count)`` particle range per replicated deformable prim path."""
    cable_bindings: dict[str, tuple[list[int], bool]]
    """``(shape indices, closed)`` per replicated cable prim path."""
    cable_scales: dict[int, wp.vec3]
    """Authored cable capsule scales retained across hard resets."""
    geometry_batches: list
    """Shape batches the scene data backend publishes as geometry."""
    initial_body_variants: tuple[tuple[int, int], ...] = ()
    """Initial ``(body, variant)`` selections resolved by the clone composition root."""


def collision_pipeline_args(cfg: NewtonCollisionPipelineCfg | None) -> dict[str, Any]:
    """Build Newton pipeline arguments, preserving Warp pressure functions and their data."""
    if cfg is None:
        return {"broad_phase": "explicit"}

    args = vars(cfg).copy()
    del args["sdf_all_shapes"]  # Applied to the builder before model finalization.
    if cfg.sdf_hydroelastic_config is not None:
        args["sdf_hydroelastic_config"] = HydroelasticSDF.Config(**vars(cfg.sdf_hydroelastic_config))
    return args


def _configure_sdf_all_shapes(builder: ModelBuilder, cfg: NewtonCollisionPipelineCfg.SDFAllShapesCfg) -> list[int]:
    """Provision every finite shape collider for the mesh-SDF narrow phase.

    This runs after USD import and covers Newton's copied variant snapshots.
    It changes collision geometry without recomputing authored body mass or inertia.

    Args:
        builder: Fully assembled Newton model builder.
        cfg: Strict all-shapes SDF configuration.

    Returns:
        Shape indices that must have valid texture SDFs and collision edges
        after model finalization.

    Raises:
        ValueError: If a colliding shape cannot satisfy the strict SDF contract.
    """
    primitive_meshes: dict[tuple[Any, ...], Mesh] = {}
    sdf_shapes: list[int] = []
    target_voxel_size = cfg.sdf_target_voxel_size
    max_resolution = None if target_voxel_size is not None else cfg.sdf_max_resolution
    attributes = (
        "shape_type",
        "shape_flags",
        "shape_scale",
        "shape_source",
        "shape_transform",
        "shape_sdf_max_resolution",
        "shape_sdf_target_voxel_size",
        "shape_force_sdf",
        "shape_sdf_narrow_band_range",
        "shape_sdf_texture_format",
        "shape_sdf_padding",
    )
    builder_rows = (
        (index, builder.shape_label[index], {name: getattr(builder, name)[index] for name in attributes})
        for index in range(builder.shape_count)
    )
    # Newton shares variant sets across copied builders. Give this builder its own
    # shape-value dictionaries before changing them for its collision policy.
    variant_sets = {}
    for body_index, body_variants in builder._body_variants.items():
        source = body_variants.variant_set
        if id(source) not in variant_sets:
            variant_sets[id(source)] = replace(
                source,
                variants=tuple(
                    replace(variant, shapes=tuple(replace(s, values=s.values.copy()) for s in variant.shapes))
                    for variant in source.variants
                ),
            )
        builder._body_variants[body_index] = replace(body_variants, variant_set=variant_sets[id(source)])
    # Newton finalizes variant snapshots after the ordinary builder rows.
    variant_rows = (
        (None, shape.label, shape.values)
        for variant_set in variant_sets.values()
        for variant in variant_set.variants
        for shape in variant.shapes
    )
    for shape_index, shape_label, shape in chain(builder_rows, variant_rows):
        if not shape["shape_flags"] & ShapeFlags.COLLIDE_SHAPES:
            continue

        shape_type = GeoType(shape["shape_type"])
        shape_label = shape_label or f"shape {shape_index}"
        shape_scale = tuple(float(value) for value in shape["shape_scale"])
        has_sdf = (
            shape["shape_sdf_max_resolution"] is not None
            or shape["shape_sdf_target_voxel_size"] is not None
            or getattr(shape["shape_source"], "sdf", None) is not None
        )

        if shape_type in (GeoType.MESH, GeoType.CONVEX_MESH):
            if not isinstance(shape["shape_source"], Mesh):
                raise ValueError(
                    f"Strict all-shapes SDF provisioning requires {shape_label!r} to have a valid mesh source."
                )
        elif shape_type == GeoType.BOX:
            if not all(math.isfinite(value) and value > 0.0 for value in shape_scale):
                raise ValueError(
                    f"Strict all-shapes SDF provisioning cannot use {shape_label!r} "
                    f"with geometry type BOX and scale {shape_scale}."
                )
        elif shape_type == GeoType.PLANE:
            width, length = shape_scale[:2]
            if not math.isfinite(width) or not math.isfinite(length):
                raise ValueError(f"Strict all-shapes SDF provisioning found non-finite plane scale on {shape_label!r}.")
            if width <= 0.0 or length <= 0.0:
                continue
            half_thickness = 0.5 * cfg.plane_thickness
            mesh_key = (shape_type, width, length, cfg.plane_thickness)
            mesh = primitive_meshes.get(mesh_key)
            if mesh is None:
                mesh = Mesh.create_box(
                    0.5 * width,
                    0.5 * length,
                    half_thickness,
                    duplicate_vertices=False,
                    compute_normals=False,
                    compute_uvs=False,
                    compute_inertia=False,
                )
                primitive_meshes[mesh_key] = mesh
            downward_shift = wp.transform(wp.vec3(0.0, 0.0, -half_thickness), wp.quat_identity())
            shape["shape_transform"] = wp.transform_multiply(shape["shape_transform"], downward_shift)
            shape["shape_source"] = mesh
            shape["shape_type"] = GeoType.MESH
            shape["shape_scale"] = wp.vec3(1.0)
        else:
            if not all(math.isfinite(value) for value in shape_scale):
                raise ValueError(f"Strict all-shapes SDF provisioning found non-finite scale on {shape_label!r}.")
            mesh_key = (shape_type, *shape_scale, cfg.primitive_mesh_segments)
            mesh = primitive_meshes.get(mesh_key)
            if mesh is None:
                if shape_type == GeoType.SPHERE and shape_scale[0] > 0.0:
                    mesh = Mesh.create_sphere(
                        shape_scale[0],
                        num_latitudes=cfg.primitive_mesh_segments,
                        num_longitudes=cfg.primitive_mesh_segments,
                        compute_uvs=False,
                        compute_inertia=False,
                    )
                elif shape_type == GeoType.CAPSULE and shape_scale[0] > 0.0 and shape_scale[1] >= 0.0:
                    mesh = Mesh.create_capsule(
                        shape_scale[0],
                        shape_scale[1],
                        up_axis=Axis.Z,
                        segments=cfg.primitive_mesh_segments,
                        compute_uvs=False,
                        compute_inertia=False,
                    )
                elif shape_type == GeoType.ELLIPSOID and all(value > 0.0 for value in shape_scale):
                    mesh = Mesh.create_ellipsoid(
                        *shape_scale,
                        num_latitudes=cfg.primitive_mesh_segments,
                        num_longitudes=cfg.primitive_mesh_segments,
                        compute_uvs=False,
                        compute_inertia=False,
                    )
                elif shape_type == GeoType.CYLINDER and shape_scale[0] > 0.0 and shape_scale[1] > 0.0:
                    mesh = Mesh.create_cylinder(
                        shape_scale[0],
                        shape_scale[1],
                        barrel_radius=shape_scale[2],
                        up_axis=Axis.Z,
                        segments=cfg.primitive_mesh_segments,
                        compute_uvs=False,
                        compute_inertia=False,
                    )
                elif shape_type == GeoType.CONE and shape_scale[0] > 0.0 and shape_scale[1] > 0.0:
                    mesh = Mesh.create_cone(
                        shape_scale[0],
                        shape_scale[1],
                        up_axis=Axis.Z,
                        segments=cfg.primitive_mesh_segments,
                        compute_uvs=False,
                        compute_inertia=False,
                    )
                else:
                    raise ValueError(
                        f"Strict all-shapes SDF provisioning cannot convert {shape_label!r} "
                        f"with geometry type {shape_type.name} and scale {shape_scale}."
                    )
                primitive_meshes[mesh_key] = mesh
            shape["shape_source"] = mesh
            shape["shape_type"] = GeoType.MESH
            shape["shape_scale"] = wp.vec3(1.0)

        if not has_sdf:
            # A force-only mesh has no rigid SDF. Supply its grid size while
            # keeping its authored force flag and any other SDF settings.
            if not shape["shape_force_sdf"]:
                shape["shape_sdf_narrow_band_range"] = (cfg.sdf_narrow_band_inner, cfg.sdf_narrow_band_outer)
                shape["shape_sdf_texture_format"] = cfg.sdf_texture_format
                shape["shape_sdf_padding"] = cfg.sdf_padding
            shape["shape_sdf_target_voxel_size"] = target_voxel_size
            shape["shape_sdf_max_resolution"] = max_resolution
        if shape_index is not None:
            for name in attributes:
                getattr(builder, name)[shape_index] = shape[name]
            sdf_shapes.append(shape_index)

    return sdf_shapes


def _validate_sdf_all_shapes(model: Model, shape_indices: Sequence[int]) -> None:
    """Verify strict SDF shapes have the resources Newton's SDF pair route requires.

    Args:
        model: Finalized Newton model.
        shape_indices: Shape indices returned by :func:`_configure_sdf_all_shapes`.

    Raises:
        RuntimeError: If texture construction failed or a shape has no collision edges.
    """
    textures = model._texture_sdf_coarse_textures
    failures: list[str] = []
    rows = [(model._shape_sdf_index.numpy(), model._shape_edge_range.numpy(), shape_indices)]
    if model._variant_shape_count:
        variant = model._variant_shape_geometry
        flags = variant["shape_flags"].numpy()
        indices = [i for i, flag in enumerate(flags) if flag & ShapeFlags.COLLIDE_SHAPES]
        rows.append((variant["_shape_sdf_index"].numpy(), variant["_shape_edge_range"].numpy(), indices))
    for sdf_indices, edge_ranges, indices in rows:
        for shape_index in indices:
            sdf_index = int(sdf_indices[shape_index])
            reasons = []
            if sdf_index < 0 or sdf_index >= len(textures) or textures[sdf_index] is None:
                reasons.append("texture SDF was not built")
            if int(edge_ranges[shape_index][1]) <= 0:
                reasons.append("no collision edges were generated")
            if reasons:
                failures.append(f"shape {shape_index} ({'; '.join(reasons)})")
    if failures:
        raise RuntimeError(
            "Strict all-shapes SDF provisioning failed; refusing a non-SDF collision fallback: " + ", ".join(failures)
        )


class NewtonBackend:
    """Everything bound to one finalized Newton model, and the operations that initialize, step and query it.

    A render-only backend (non-Newton physics) holds only the model and :attr:`state_0`.
    """

    def __init__(
        self,
        cfg: NewtonBackendCfg,
        builder: ModelBuilder | None = None,
        *,
        dt: float | None = None,
    ):
        """Finalize a builder and allocate the buffers bound to its model.

        Args:
            cfg: Physics settings and device. :class:`NewtonCfg` physics makes this a simulation backend; any other
                physics makes it render-only.
            builder: Builder to finalize. Defaults to the shared builder for ``cfg.physics_cfg`` of the current
                stage's simulation.
            dt: Duration of one physics step [s]. Required for a simulation backend.
        """
        if builder is None:
            builder = SimulationContext.from_stage().get_or_create_backend(
                NewtonBuilderCfg(physics_cfg=cfg.physics_cfg)
            )
        physics_cfg = cfg.physics_cfg
        sdf_cfg = (
            physics_cfg.collision_cfg.sdf_all_shapes
            if isinstance(physics_cfg, NewtonCfg) and physics_cfg.collision_cfg is not None
            else None
        )
        sdf_shapes = _configure_sdf_all_shapes(builder, sdf_cfg) if sdf_cfg is not None else ()
        # finalizing the model constructs (and compiles) its native actuators
        with without_mathdx_gemm():
            self.model = builder.finalize(device=cfg.device)
            """Finalized Newton model; :attr:`model.num_envs` is its world count."""
        if sdf_shapes:
            _validate_sdf_all_shapes(self.model, sdf_shapes)
        self.geometry_change_version = 0
        """Incremented when native body selection changes shape type or source after initialization."""
        self.model.num_envs = self.model.world_count
        self.device: wp.Device = self.model.device
        self.timestamp = 0
        """Advanced whenever the step or FK changes the state; asset data recomputes derived values cached before it."""
        self.particle_ranges: dict[str, tuple[int, int]] = {}
        """``(start, count)`` particle range per replicated deformable prim path."""
        self.deformable_ranges = {
            label: (start, end - start, kind)
            for kind, labels, starts, ends in (
                ("surface", builder.surface_label, builder._surface_particle_start, builder._surface_particle_end),
                ("volume", builder.volume_label, builder._volume_particle_start, builder._volume_particle_end),
            )
            for label, start, end in zip(labels, starts, ends, strict=True)
        }
        """``(start, count, kind)`` particle range per deformable label; ``kind`` is ``"surface"`` or ``"volume"``."""
        simulation = isinstance(physics_cfg, NewtonCfg)
        soft_contact = physics_cfg.soft_contact_cfg if simulation else None
        if soft_contact is not None:
            self.model.soft_contact_ke = float(soft_contact.soft_contact_ke)
            self.model.soft_contact_kd = float(soft_contact.soft_contact_kd)
            self.model.soft_contact_mu = float(soft_contact.soft_contact_mu)
        self.state_0: State = self.model.state()
        """Current state; the solver reads it and, for double-buffered solvers, writes :attr:`state_1`."""
        self.geometry_offsets = (
            {} if simulation else {path: bounds[0] for path, bounds in self.deformable_ranges.items()}
        )
        """First particle index per deformable label on a render-only backend; empty on a simulation backend."""
        self.bvh_refit = TimestampedBuffer()
        """Timestamp of the last BVH refit, shared by ray casters and cameras."""
        self.optix_refit = TimestampedBuffer()
        """Timestamp of the last OptiX shape refit."""
        self.cfg: NewtonCfg | None = physics_cfg if simulation else None
        """Newton physics settings, or ``None`` for a render-only backend."""
        if not simulation:
            self.state_1 = self.control = None
            return
        if dt is None:
            raise ValueError("A simulation NewtonBackend requires the physics step duration dt.")

        self.dt = dt
        """Duration of one physics step [s]."""
        self.num_substeps = physics_cfg.num_substeps
        """Solver substeps per physics step."""
        self.solver_dt = dt / self.num_substeps
        """Duration of one solver substep [s]."""
        self.deterministic_mode = _resolve_deterministic_mode(physics_cfg)
        """Warp determinism mode of the solver and collision pipeline."""
        self.state_1: State = self.model.state()
        """Next state written by the solver."""
        # Only the velocity derivative is needed. A separate State gives ArticulationView the same
        # body layout as the solver without adding transient measurements to the exported model.
        self.state_derivative = State()
        self.start_body_qd = None
        if self.state_0.body_count:
            self.start_body_qd = wp.empty_like(self.state_0.body_qd)
            self.state_derivative.body_qd = wp.zeros_like(self.state_0.body_qd)
        self.control = self.model.control()
        """Joint targets and applied forces read by the solver."""
        self.solver: SolverBase | None = None
        """Newton solver, built by :meth:`init_solver`."""
        self.solver_ops: NewtonSolver | None = None
        """Isaac Lab driver of :attr:`solver`, built from :attr:`NewtonCfg.solver_cfg` by :meth:`init_solver`."""
        self.collision_pipeline: CollisionPipeline | None = None
        """Collision pipeline, or ``None`` when the solver collides internally."""
        self.contacts: Contacts | None = None
        """Contacts produced by the collision pipeline or the solver."""
        self.contact_observables: SolverBase.Observables | None = None
        """Solver-owned contact forces when registered sensors require them."""
        self.staged_body_f: wp.array | None = None
        """World-fixed COM wrenches held across solver substeps."""
        self.local_wrenches: State | None = None
        """Body-local COM wrenches. Only body_f is allocated, so asset views use the same indexing as state_0."""
        self.world_mask = wp.zeros(self.model.world_count + 1, dtype=wp.bool, device=self.device)
        """Worlds to reset; the final slot is Newton's global world, which Isaac Lab never resets."""
        self._non_finite_worlds = TimestampedBuffer(wp.zeros(self.model.world_count, dtype=wp.bool, device=self.device))
        self.fk_mask = wp.zeros(self.model.articulation_count, dtype=wp.bool, device=self.device)
        """Articulations whose forward kinematics must be evaluated."""
        self.particle_world_mask = self._active_resets = None
        self.particles_dirty = False
        self._recording_graph = False
        self._replay_kinematics = False
        self._replay_particles = False
        self.kinematics_dirty = False
        """Whether joint coordinates changed since the last forward kinematics."""
        self.transforms_may_change_on_graph_replay = False
        """Whether outer graph replay can publish a new state without calling a Python writer."""
        self.model_changes: set[int] = set()
        """Model-property categories to notify the solver of at the next step."""
        self.warned_model_changes: set[int] = set()
        """Ignored model-property categories already warned about."""
        self.contact_sensors: dict[tuple, SensorContact] = {}
        """Newton contact sensors keyed by their request."""
        self.imu_sensors: list[SensorIMU] = []
        """Newton IMU sensors, updated after each physics step."""
        self.actuators: NewtonActuatorAdapter | None = None
        """Newton actuators run inside the step, or ``None``."""
        self.actuators_active = False
        """Whether an articulation runs its Newton actuators in the step (:meth:`activate_actuators`)."""
        self.handles_actions = False
        """Whether the environment's actions and asset writes run as pre-actuator callbacks of every physics step."""
        self.lab_actuators_active = False
        """Whether any articulation requires Lab actuator computation outside each backend step."""
        self.pre_actuator_callbacks: list[Callable[[], None]] = []
        """Run before the Newton actuators of every physics step."""
        self.post_actuator_callbacks: list[Callable[[], None]] = []
        """Run after the Newton actuators of every physics step, before its solver substeps."""
        self.state_force_callbacks: list[Callable[[State], None]] = []
        """Add forces [N, N·m] to the input state of every solver substep."""
        self.post_solver_substep_callbacks: list[
            Callable[[Contacts | None, SolverBase.Observables | None, State, float], None]
        ] = []
        """Run after each solve, before output-state swapping and force clearing."""
        self.solver_observables: SolverBase.Observables | None = None
        """Consumer-requested outputs populated by every substep, or ``None``."""
        self.step_observables: SolverBase.Observables | None = None
        """Consumer and monitor outputs populated by every substep, or ``None``."""
        self.monitors: list[NewtonMonitor] = []
        """Configured observable consumers, with the same lifetime as the native solver."""
        self.post_step_callbacks: list[Callable[[], None]] = []
        """Run once after the last solver substep of a :meth:`step`."""
        self.solver_init_callbacks: list[Callable[[], None]] = []
        """Run once by :meth:`init_solver`, after the solver exists and before the initial FK."""
        self.decimation = 1
        """Physics steps per environment step."""
        self.capture: Callable[[Callable[[], None]], wp.Graph] | None = None
        """Records the step as a Warp graph, or ``None`` when the step runs eagerly; set by :meth:`init_solver`."""
        self.graphs: dict[str | tuple[str, int], wp.Graph | None] = {}
        """Captured parts of the step. A ``None`` entry has run eagerly and awaits capture on its next call."""

    def create_visual_material_writer(self, batches: tuple[VisualMaterialBatch, ...]) -> VisualMaterialWriter:
        """Bind material writes to this resource's native shape-color buffer."""
        return VisualMaterialWriter(self.model, batches)

    def close(self) -> None:
        """Report pending monitor samples, then drop native handles after consumers release their bindings."""
        self.model = self.state_0 = self.state_1 = self.control = None
        self.particle_ranges, self.deformable_ranges, self.geometry_offsets = {}, {}, {}
        self.bvh_refit = TimestampedBuffer()
        self.optix_refit = TimestampedBuffer()
        if self.cfg is not None:
            for monitor in self.monitors:
                monitor.flush()
            self.solver = self.solver_ops = self.collision_pipeline = self.contacts = self.contact_observables = None
            self.actuators = None
            self.local_wrenches = None
            self.state_derivative = self.start_body_qd = self.staged_body_f = None
            self.capture = self.solver_observables = self.step_observables = None
            self.monitors = []
            self.post_solver_substep_callbacks = []
            self.graphs = {}
            self.contact_sensors, self.imu_sensors = {}, []
            self.pre_actuator_callbacks, self.post_actuator_callbacks = [], []
            self.state_force_callbacks, self.post_step_callbacks, self.solver_init_callbacks = [], [], []
            self.world_mask = self.fk_mask = self._non_finite_worlds = None
            self.particle_world_mask = self._active_resets = None

    def init_solver(
        self,
        env_template: str | None = None,
        *,
        observable_kinds: set[str] | None = None,
        step: int = 0,
        initial_body_variants: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Build the solver and its contacts, run the solver-init callbacks, and evaluate the initial FK.

        Args:
            env_template: Environment prim path template that expands ``{ENV_REGEX_NS}`` in solver selectors.
            initial_body_variants: Clone selections applied after the solver compiles the shared shape layout.
            step: Completed physics steps at construction, anchoring monitor deadlines.
            observable_kinds: Solver output kinds to allocate before solver-init callbacks bind their consumers.
        """
        solver_cfg, mode = self.cfg.solver_cfg, self.deterministic_mode
        if mode > (max_mode := solver_cfg.class_type.max_deterministic_mode):
            raise ValueError(
                f"Newton deterministic mode {mode.name} is not supported by {type(solver_cfg).__name__}, which"
                f" supports at most {max_mode.name}. Request a weaker mode or select a solver that supports it."
            )
        collision_cfg = self.cfg.collision_cfg
        if collision_cfg is not None and collision_cfg.rigid_contact_max is not None:
            # Solver scratch and the collision pipeline must agree on the explicit contact capacity.
            self.model.rigid_contact_max = collision_cfg.rigid_contact_max
        collision_args = collision_pipeline_args(collision_cfg)
        # Newton's collision pipeline supports at most run-to-run determinism.
        collision_args["deterministic"] = min(mode, wp.DeterministicMode.RUN_TO_RUN)
        ops = self.solver_ops = instantiate(solver_cfg, self.model, mode, env_template, collision_args)
        solver = self.solver = ops.native
        self.particle_world_mask = wp.zeros_like(self.world_mask) if ops.reset_after_fk else None
        self._active_resets = wp.zeros(2, dtype=wp.int32, device=self.device) if ops.reset_after_fk else None
        # A newly built solver already reflects the setup-time model. Subsequent changes remain queued.
        self.model_changes.clear()
        if initial_body_variants:
            # MuJoCo compiles one geom layout for all worlds, before their variants diverge.
            bodies, variants = zip(*initial_body_variants, strict=True)
            flags = self.model.select_body_variants(
                wp.array(variants, dtype=wp.int32, device=self.device),
                bodies=wp.array(bodies, dtype=wp.int32, device=self.device),
            )
            solver.notify_model_changed(flags)
            self.geometry_change_version += 1
            self.timestamp += 1
        if not ops.single_state:
            ops.init_state(self.state_1)
        if solver.collision_pipeline is None:
            if ops.uses_collision_pipeline():
                self.collision_pipeline = ops.create_collision_pipeline(**collision_args)
            elif collision_cfg is not None:
                raise ValueError(
                    f"NewtonCfg.collision_cfg cannot be set while {type(solver).__name__} does not use Newton's"
                    " collision pipeline. Remove collision_cfg, or configure the solver to use the pipeline (e.g."
                    " use_mujoco_contacts=False)."
                )
        self._allocate_contacts()
        kinds = set(observable_kinds or ())
        requested = kinds.union(*(cfg.class_type.observable_kinds for cfg in self.cfg.monitors))
        if self.contact_sensors:
            requested.update(SensorContact.solver_observable_kinds)
        outputs = solver.observables(requested, contacts=self.contacts) if requested else None
        self.monitors = [instantiate(cfg, solver, outputs, step) for cfg in self.cfg.monitors]
        self.post_solver_substep_callbacks.extend(OwnedCallback(monitor.sample) for monitor in self.monitors)
        self.contact_observables = outputs if self.contact_sensors else None
        self.select_observables(outputs, kinds)
        state_0 = self.state_0
        self.staged_body_f = None
        callbacks, self.solver_init_callbacks = self.solver_init_callbacks, []
        for callback in callbacks:
            callback()
        ops.eval_fk(state_0, None, None)
        self.capture = None
        if self.cfg.use_cuda_graph:
            if ops.supports_capture():
                self.capture = self._capture_graph
            else:
                logger.warning(
                    "%s cannot be captured in its current configuration; using eager execution.", type(solver).__name__
                )
        self.invalidate_graph()

    def _capture_graph(self, fn: Callable[[], None]) -> wp.Graph:
        """Keep eager writes separate from the union of pending writes across recorded graphs.

        The first forward can consume masks left by any other graph. When this graph ends in a write,
        eager forwards must also inspect those device masks even when no Python writer ran.
        """
        eager_fk, eager_particles = self.kinematics_dirty, self.particles_dirty
        self.kinematics_dirty = self.particles_dirty = False
        self._recording_graph = True
        self._first_forward = True
        try:
            graph = capture_graph(self.device, fn)
            self._replay_kinematics |= self.kinematics_dirty
            self._replay_particles |= self.particles_dirty
            # A write-only graph can publish state without advancing the host timestamp.
            self.transforms_may_change_on_graph_replay |= self.kinematics_dirty or self.particles_dirty
            return graph
        finally:
            self._recording_graph = False
            self.kinematics_dirty, self.particles_dirty = eager_fk, eager_particles

    def invalidate_particle_state(self) -> None:
        """Schedule history reset for the worlds flagged by MPM asset writes."""
        self.particles_dirty = True
        if not self._recording_graph and self.device.is_capturing:
            # External captures have no end callback. Conservatively consume their masks on each forward.
            self._replay_particles = True

    def _invalidate_kinematics(self) -> None:
        self.kinematics_dirty = True
        if not self._recording_graph and self.device.is_capturing:
            self._replay_kinematics = True

    def invalidate_fk(
        self,
        env_mask: wp.array | None = None,
        articulation_ids: wp.array | None = None,
        *,
        articulation_mask: wp.array | None = None,
        consume_mask: bool = False,
    ) -> None:
        """Schedule solver reset and FK for the masked worlds and articulations.

        Args:
            env_mask: Mask over envs, which map to worlds through the model's articulation-to-world table.
            articulation_ids: Model articulation index of each ``(env, view-local articulation)``, from
                ``ArticulationView.articulation_ids``. With either argument None, every world and articulation is
                flagged, as for native state writes.
            articulation_mask: View-local articulations to flag. None selects every articulation of the view.
            consume_mask: Clear the flagged env_mask entries after reading them. Caller masks are otherwise unchanged.
        """
        self._invalidate_kinematics()
        if env_mask is None or articulation_ids is None:
            self.world_mask[: self.model.world_count].fill_(True)
            self.fk_mask.fill_(True)
            return
        wp.launch(
            _make_flag_worlds_and_articulations(articulation_ids.shape[1], articulation_mask is not None),
            dim=articulation_ids.shape[0],
            inputs=[env_mask, articulation_ids, self.model.articulation_world, articulation_mask, consume_mask],
            outputs=[self.world_mask, self.fk_mask],
            device=self.device,
        )

    def invalidate_body_state(self, env_mask: wp.array | None = None, *, consume_mask: bool = False) -> None:
        """Schedule solver reset for directly authored body state, without requesting FK.

        Args:
            env_mask: Environments to flag, shaped (world_count,). None selects every world.
            consume_mask: Clear the flagged env_mask entries after reading them.
        """
        self._invalidate_kinematics()
        if env_mask is None:
            self.world_mask[: self.model.world_count].fill_(True)
            return
        wp.launch(
            _flag_worlds,
            dim=env_mask.shape[0],
            inputs=[env_mask, consume_mask],
            outputs=[self.world_mask],
            device=self.device,
        )

    def forward(self) -> None:
        """Reset solver internals and evaluate FK for the flagged worlds and articulations, then clear the flags."""
        self.notify_model_changes()
        if self._recording_graph:
            # A writer recorded later can replay first. Only the first forward can see incoming masks.
            incoming = self._first_forward and self.solver_ops.supports_reset_capture()
            self._first_forward = False
            rigid = self.kinematics_dirty or incoming
            particles = self.particles_dirty or (incoming and self.particle_world_mask is not None)
        else:
            rigid = self.kinematics_dirty or self._replay_kinematics
            particles = self.particles_dirty or self._replay_particles
        if not (rigid or particles):
            # A replay that applied its own writes still invalidates derived state cached by the assets.
            if self.transforms_may_change_on_graph_replay:
                self.timestamp += 1
            return
        if self.device.is_capturing and (self.kinematics_dirty or self.particles_dirty):
            self.transforms_may_change_on_graph_replay = True
        ops, state = self.solver_ops, self.state_0
        if ops is None:
            raise RuntimeError("Newton state was authored before the solver was initialized (init_solver).")
        if rigid:
            if not ops.reset_after_fk:
                ops.reset(state, self.world_mask)
            ops.eval_fk(state, self.world_mask, self.fk_mask)
            self.fk_mask.zero_()
        if ops.reset_after_fk:
            self._reset_after_fk(rigid, particles)
        if rigid:
            self.world_mask.zero_()
            self.kinematics_dirty = False
        if particles:
            self.particle_world_mask.zero_()
            self.particles_dirty = False
        self.timestamp += 1

    def _reset_after_fk(self, rigid: bool, particles: bool) -> None:
        """Dispatch disjoint resets inside CUDA graphs without reading the selection on the host."""
        ops, state = self.solver_ops, self.state_0
        if self.device.is_cuda and self.device.is_capturing:
            active = self._active_resets
            active.zero_()
            wp.launch(
                _select_resets,
                self.world_mask.size,
                [self.world_mask, self.particle_world_mask, active],
                device=self.device,
            )
            if rigid:
                wp.capture_if(active[:1], lambda: ops.reset(state, self.world_mask))
            if particles:
                wp.capture_if(active[1:], lambda: ops.reset_particle_history(state, self.particle_world_mask))
            return
        if rigid:
            ops.reset(state, self.world_mask)
        if particles:
            ops.reset_particle_history(state, self.particle_world_mask)

    def notify_model_changes(self) -> None:
        """Notify the solver of the queued model-property changes once, combining their categories.

        Inside an enclosing graph capture, the refresh is recorded and runs on every replay.
        """
        if not self.model_changes:
            return
        ignored = self.solver_ops.ignored_model_changes
        flags = 0
        for change in self.model_changes:
            if change in ignored and change not in self.warned_model_changes:
                logger.warning(ignored[change])
                self.warned_model_changes.add(change)
            flags |= change
        with wp.ScopedDevice(self.device):
            self.solver.notify_model_changed(flags)
        self.model_changes.clear()

    def activate_local_wrenches(self) -> None:
        """Reserve body-local forces only for multi-substep assets writing external wrenches."""
        if self.num_substeps > 1 and self.local_wrenches is None:
            self.local_wrenches = State()
            self.local_wrenches.body_f = wp.zeros_like(self.state_0.body_f)
            self.invalidate_graph()

    def activate_actuators(self) -> None:
        """Run the model's Newton actuators inside the step. Idempotent."""
        self.actuators_active = True
        model = self.model
        if self.actuators is not None or not model.actuators:
            return
        from isaaclab.actuators.newton import NewtonActuatorAdapter  # noqa: PLC0415

        num_envs = model.world_count
        self.actuators = NewtonActuatorAdapter(
            actuators=list(model.actuators),
            num_envs=num_envs,
            num_joints=model.joint_dof_count // num_envs,
            dof_offset=0,
            device=str(self.device),
        )
        self.actuators.finalize(self.control)
        self.invalidate_graph()

    def add_contact_sensor(
        self,
        body_names_expr: str | list[str] | None = None,
        shape_names_expr: str | list[str] | None = None,
        contact_partners_body_expr: str | list[str] | None = None,
        contact_partners_shape_expr: str | list[str] | None = None,
        verbose: bool = False,
    ) -> SensorContact:
        """Add a contact sensor between bodies or shapes; identical requests share one sensor.

        Args:
            body_names_expr: Expression for body names to sense.
            shape_names_expr: Expression for shape names to sense.
            contact_partners_body_expr: Expression for contact partner body names.
            contact_partners_shape_expr: Expression for contact partner shape names.
            verbose: Print verbose information.

        Returns:
            The Newton contact sensor, updated at the end of every step.
        """
        solver_cfg = self.cfg.solver_cfg
        if not solver_cfg.class_type.contact_sensors:
            raise NotImplementedError(
                f"Newton contact sensors require CONTACT_F observables, which {type(solver_cfg).__name__}"
                " does not support."
            )
        if (body_names_expr is None) == (shape_names_expr is None):
            raise ValueError("Exactly one of body_names_expr or shape_names_expr must be provided.")
        if contact_partners_body_expr is not None and contact_partners_shape_expr is not None:
            raise ValueError("Only one of contact_partners_body_expr or contact_partners_shape_expr must be provided.")
        exprs = (body_names_expr, shape_names_expr, contact_partners_body_expr, contact_partners_shape_expr)
        key = tuple(tuple(expr) if isinstance(expr, list) else expr for expr in exprs)
        sensor = self.contact_sensors.get(key)
        if sensor is not None:
            return sensor
        with Timer(name="newton_contact_sensor", msg="Contact sensor construction took:", synchronize="both"):
            sensor = SensorContact(
                self.model,
                sensing_bodies=_compile_label_pattern(body_names_expr),
                sensing_shapes=_compile_label_pattern(shape_names_expr),
                counterpart_bodies=_compile_label_pattern(contact_partners_body_expr),
                counterpart_shapes=_compile_label_pattern(contact_partners_shape_expr),
                measure_total=True,
                verbose=verbose,
            )
        self.contact_sensors[key] = sensor
        if self.solver is not None:
            if self.contacts is None:
                self._allocate_contacts()
            if self.contact_observables is None:
                self.contact_observables = self.step_observables
                if self.contact_observables is None or not SensorContact.solver_observable_kinds.issubset(
                    self.contact_observables.kinds
                ):
                    existing = self.step_observables
                    self.contact_observables = self.solver.observables(
                        SensorContact.solver_observable_kinds | (existing.kinds if existing is not None else set()),
                        contacts=self.contacts,
                    )
                    if existing is not None:
                        # Keep arrays already bound by substep consumers while extending the final solve's outputs.
                        for name, value in vars(existing).items():
                            if isinstance(value, wp.array):
                                setattr(self.contact_observables, name, value)
            self.invalidate_graph()
        return sensor

    def add_imu_sensor(self, sites: list[int]) -> SensorIMU:
        """Add an IMU sensor at sites; the ``body_qdd`` solver observable must be requested before initialization.

        Args:
            sites: Site index of each environment.

        Returns:
            The Newton sensor, updated at the end of every step.
        """
        sensor = SensorIMU(self.model, sites=sites)
        self.imu_sensors.append(sensor)
        return sensor

    def handles_decimation(self) -> bool:
        """Whether one :meth:`step` runs decimation without skipping actions or Lab actuator updates."""
        return self.handles_actions or (self.actuators_active and not self.lab_actuators_active)

    def set_decimation(self, decimation: int) -> None:
        """Set the physics steps per environment step."""
        self.decimation = max(1, decimation)

    def select_observables(self, outputs: SolverBase.Observables | None, kinds: set[str]) -> None:
        """Expose the consumer-requested ``kinds`` and step them with the monitors' kinds, sharing ``outputs``."""
        step_kinds = kinds.union(*(monitor.observable_kinds for monitor in self.monitors))
        self.solver_observables = outputs.select(kinds) if kinds else None
        self.step_observables = outputs.select(step_kinds) if step_kinds else None
        if self.contact_observables is not None:
            self.contact_observables = outputs.select(step_kinds | SensorContact.solver_observable_kinds)

    def invalidate_graph(self) -> None:
        """Drop the captured step so the next step runs eagerly."""
        self.graphs = {}

    def step(self) -> None:
        """Advance one physics step, or the whole decimation loop when :meth:`handles_decimation`.

        Each physics step runs :meth:`_before_actuators`, the Newton actuators, then :meth:`_after_actuators`, and
        the step ends with :meth:`_finish_step`. With capture-safe actuators the whole loop replays from one CUDA
        graph; otherwise the actuators run eagerly between the captured :meth:`_before_actuators` and
        :meth:`_after_actuators` graphs. Each part runs eagerly the first time and is then captured. Inside an
        enclosing capture the step records into it instead. The simulation context checks asynchronous failures
        after publishing the completed work, outside capture.
        """
        steps = self.decimation if self.handles_decimation() else 1
        actuators = self.actuators
        with wp.ScopedDevice(self.device):
            self.forward()
            # A single solve consumes body_f directly. Only repeated solves need a snapshot.
            if self.staged_body_f is None and (self.num_substeps > 1 or (steps > 1 and not self.handles_actions)):
                if self.state_0.body_count:
                    self.staged_body_f = wp.empty_like(self.state_0.body_f)
                    self.invalidate_graph()
            if actuators is None or actuators.is_all_graphable:
                self._launch(("simulate", steps), self._simulate, steps)
            else:
                if self.device.is_capturing:
                    raise RuntimeError("Newton actuators that cannot be captured prevent recording the step.")
                self._begin_step()
                for i in range(steps):
                    self._launch("before_actuators", self._before_actuators)
                    actuators.step(self.state_0, self.control, self.dt)
                    # Only the final physics step supplies forces read by the sensors.
                    observables = self.contact_observables if i == steps - 1 else None
                    self._launch(("after_actuators", observables is not None), self._after_actuators, observables)
                self._launch(("finish_step", steps), self._finish_step, steps)
        # Graph replays skip the per-substep increments.
        self.timestamp += 1

    def get_non_finite_worlds(self) -> wp.array:
        """Return a borrowed per-world mask of nonfinite Newton state and persistent solver buffers.

        Scan lazily once per state timestamp. A graph can publish state without advancing the host
        timestamp, so scan on each request during capture and after recording such a graph.
        Newton's global world is excluded. Solver integrations own checks of their private state.
        CPU MuJoCo has global solver history, so a fault in that history flags every world.
        """
        cache = self._non_finite_worlds
        cacheable = not (self.transforms_may_change_on_graph_replay or self.device.is_capturing)
        if not cacheable or cache.timestamp != self.timestamp:
            cache.data.zero_()
            with wp.ScopedDevice(self.device):
                self.solver_ops.mark_non_finite_worlds(self.state_0, cache.data)
            cache.timestamp = self.timestamp if cacheable else -1
        return cache.data

    def state_pointers(self) -> tuple[int, int]:
        """Addresses of :attr:`state_0`'s body and particle arrays, ``0`` for an absent array.

        Captured queries read these arrays, so they are recaptured when an address changes.
        """
        state = self.state_0
        return tuple(0 if array is None else array.ptr for array in (state.body_q, state.particle_q))

    def refit_bvh(self, timestamp: int, *, use_cuda_graph: bool = True) -> None:
        """Refit the model's shape and particle BVHs to :attr:`state_0` once per state ``timestamp``.

        Args:
            timestamp: Monotonic version of the state, e.g. the sum of the scene-data transform and geometry timestamps.
            use_cuda_graph: Whether to replay the refit from a CUDA graph on CUDA devices.
        """
        cache = self.bvh_refit
        if self.device.is_capturing:
            # Outer graph replays cannot consult the host timestamp, so each replay must refit.
            self._refit_bvh()
            cache.timestamp = -1
            return
        if cache.timestamp == timestamp:
            return
        if not (use_cuda_graph and self.device.is_cuda):
            self._refit_bvh()
            cache.timestamp = timestamp
            return
        pointers = self.state_pointers()
        if cache.data is None or cache.data[0] != pointers:
            cache.data = pointers, capture_graph(self.device, self._refit_bvh)
        wp.capture_launch(cache.data[1])
        cache.timestamp = timestamp

    def refit_optix(self, timestamp: int) -> None:
        """Build the model's OptiX shapes on first use and refit them once per state ``timestamp``.

        Args:
            timestamp: Monotonic version of the state, e.g. the sum of the scene-data transform and geometry timestamps.
        """
        cache = self.optix_refit
        if self.model.optix_shapes is None:
            self.model.bvh_build_shapes(self.state_0, backend="optix")
        elif cache.timestamp != timestamp:
            self.model.bvh_refit_shapes(self.state_0, backend="optix")
        cache.timestamp = timestamp

    def _allocate_contacts(self) -> None:
        """Allocate contact storage; solver observables belong to initialization or sensor registration."""
        self.invalidate_graph()
        if self.solver.collision_pipeline is not None:
            # Kamino's Moreau integrator detects into its own contacts.
            self.contacts = self.solver.contacts
        elif self.collision_pipeline is not None:
            self.contacts = self.collision_pipeline.contacts()
        else:
            self.contacts = self.solver_ops.create_contacts()
            if self.contact_sensors and self.contacts is None:
                # Native detectors need output storage when a sensor requests contact forces.
                self.contacts = Contacts(
                    rigid_contact_max=self.model.rigid_contact_max or 0,
                    soft_contact_max=0,
                    device=self.device,
                )
        if self.contacts is not None:
            self.solver_ops.prepare_contacts(self.contacts, self.collision_pipeline)

    def _launch(self, key: str | tuple[str, int], fn: Callable[..., None], *args: Any) -> None:
        """Run ``fn`` eagerly once, then replay it when enabled. An enclosing capture records it directly."""
        if self.device.is_capturing:
            # The enclosing graph replays this work from now on, in place of a graph of its own.
            self.graphs.pop(key, None)
            fn(*args)
            return
        graph = self.graphs.get(key)
        if graph is not None:
            wp.capture_launch(graph)
            return
        if self.capture is None:
            fn(*args)
            return
        warmed_up = key in self.graphs
        if not warmed_up:
            fn(*args)
            # MPM capture rebinds the warm-start partition to buffers initialized by the first replay.
            # A reset between steps still needs the eager partition, so record just before that replay.
            if self.particle_world_mask is not None:
                self.graphs[key] = None
                return
        with Timer(name="newton_graph_capture", msg="Graph capture took:"):
            graph = self.graphs[key] = self.capture(partial(fn, *args) if args else fn)
        if warmed_up:
            wp.capture_launch(graph)

    def _simulate(self, steps: int) -> None:
        """Run ``steps`` physics steps with the Newton actuators, then finish the step."""
        actuators = self.actuators
        self._begin_step()
        for i in range(steps):
            self._before_actuators()
            if actuators is not None:
                # An odd step count copies the last actuator output back, keeping buffer addresses stable.
                swap_state = steps % 2 == 0 or i < steps - 1
                actuators.step(self.state_0, self.control, self.dt, swap_state=swap_state)
            self._after_actuators(self.contact_observables if i == steps - 1 else None)
        self._finish_step(steps)

    def _begin_step(self) -> None:
        """Sample resolved velocities after FK and before the first physics step of the decimation loop."""
        if self.state_0.body_count:
            wp.copy(self.start_body_qd, self.state_0.body_qd)
        if not self.handles_actions:
            self._stage_body_forces()

    def _before_actuators(self) -> None:
        """Prepare the solver, collide, and run the pre-actuator callbacks of one physics step."""
        self.solver_ops.pre_step(self.state_0)
        if self.collision_pipeline is not None:
            horizon = min(self.num_substeps, self.cfg.collision_decimation or self.num_substeps)
            self.collision_pipeline.collide(self.state_0, self.contacts, dt=horizon * self.solver_dt)
        for callback in self.pre_actuator_callbacks:
            callback()
        if self.handles_actions:
            # the asset writes replace the body forces staged before the step
            self._stage_body_forces()

    def _after_actuators(self, observables: SolverBase.Observables | None) -> None:
        """Run the post-actuator callbacks and the solver substeps of one physics step."""
        for callback in self.post_actuator_callbacks:
            callback()
        contacts = (
            self.contacts
            if self.collision_pipeline is not None or observables is not None or self.step_observables is not None
            else None
        )
        self._run_solver_substeps(contacts, observables=observables)

    def _finish_step(self, steps: int) -> None:
        """Publish the interval average before post-step callbacks and sensors read the completed step."""
        if self.state_0.body_count:
            wp.launch(
                _body_acceleration,
                dim=self.state_0.body_count,
                inputs=[self.start_body_qd, self.state_0.body_qd, 1.0 / (steps * self.dt)],
                outputs=[self.state_derivative.body_qd],
                device=self.device,
            )
        if self.local_wrenches is not None and not self.handles_actions:
            self.local_wrenches.body_f.zero_()
        for callback in self.post_step_callbacks:
            callback()
        self._update_sensors()

    def _stage_body_forces(self) -> None:
        """Stage only the world-fixed part of the applied body forces."""
        if self.staged_body_f is not None:
            wp.copy(self.staged_body_f, self.state_0.body_f)

    def _run_solver_substeps(self, contacts: Contacts | None, *, observables: SolverBase.Observables | None) -> None:
        """Run the solver substeps of one physics step, ending in :attr:`state_0`.

        Each substep restores the staged body forces, then state-force callbacks add to them.
        """
        ops = self.solver_ops
        num_substeps, control, dt = self.num_substeps, self.control, self.solver_dt
        collide_every = self.cfg.collision_decimation
        # The last substep is skipped: its contacts would only feed the next physics step's collision.
        collide_mid_loop = collide_every > 0 and self.collision_pipeline is not None and contacts is not None
        for i in range(num_substeps):
            state = self.state_0
            if self.local_wrenches is not None:
                wp.launch(
                    _compose_body_forces,
                    dim=state.body_count,
                    device=self.device,
                    inputs=[self.staged_body_f, self.local_wrenches.body_f, state.body_q],
                    outputs=[state.body_f],
                )
            elif self.staged_body_f is not None:
                wp.copy(state.body_f, self.staged_body_f)
            for callback in self.state_force_callbacks:
                callback(state)
            state_out = state if ops.single_state else self.state_1
            # Consumers and diagnostics need every solve; contact sensors alone need only the final one.
            step_observables = self.step_observables
            if observables is not None and i == num_substeps - 1:
                step_observables = observables
            ops.step(state, state_out, control, contacts, dt, observables=step_observables)
            for callback in self.post_solver_substep_callbacks:
                callback(contacts, step_observables, state_out, dt)
            if not ops.single_state:
                if num_substeps % 2 == 1 and i == num_substeps - 1:
                    state.assign(self.state_1)
                else:
                    self.state_0, self.state_1 = self.state_1, self.state_0
            self.state_0.clear_forces()
            # Derived data read by the next substep's state-force callbacks must see this substep's state.
            self.timestamp += 1
            if collide_mid_loop and (i + 1) % collide_every == 0 and i + 1 < num_substeps:
                horizon = min(collide_every, num_substeps - i - 1)
                self.collision_pipeline.collide(self.state_0, contacts, dt=horizon * dt)
        ops.post_step(self.state_0)
        if self.local_wrenches is not None and self.handles_actions:
            # Action callbacks supply a fresh wrench for each physics step in the decimation loop.
            self.local_wrenches.body_f.zero_()

    def _update_sensors(self) -> None:
        """Push the current state to IMU and contact sensors."""
        for sensor in self.imu_sensors:
            sensor.update(self.state_0, observables=self.solver_observables)
        if self.contact_sensors:
            for sensor in self.contact_sensors.values():
                sensor.update(self.state_0, self.contacts, observables=self.contact_observables)

    def _refit_bvh(self) -> None:
        model, state = self.model, self.state_0
        if model.shape_count:
            model.bvh_refit_shapes(state)
        if model.particle_count:
            model.bvh_refit_particles(state)


def capture_graph(device: wp.DeviceLike, fn: Callable[[], None]) -> wp.Graph:
    """Record ``fn`` into a Warp graph without running it.

    Args:
        device: CUDA or CPU device.
        fn: Work to record. Perform lazy initialization before capture.

    Returns:
        The captured graph, replayed with :func:`warp.capture_launch`.
    """
    if wp.get_device(device).is_cpu:
        with wp.ScopedCapture(device=device) as capture:
            fn()
        return capture.graph
    # A blocking capture stream forbids concurrent legacy-stream transfers,
    # including renderer or input uploads. ScopedStream retains the incoming
    # dependency; graph replay still uses the caller's stream.
    torch_device = wp.device_to_torch(device)
    torch_stream = torch.cuda.Stream(device=torch_device)
    stream = wp.stream_from_torch(torch_stream)
    # Torch work that the caller runs on Warp's current stream moves with it, so the graph still records it.
    torch_follows = torch.cuda.current_stream(torch_device).cuda_stream == wp.get_stream(device).cuda_stream
    follow = torch.cuda.stream(torch_stream) if torch_follows else contextlib.nullcontext()
    with CAPTURE_LOCK, wp.ScopedStream(stream), follow:
        with wp.ScopedCapture(stream=stream) as capture:
            fn()
    return capture.graph


def _resolve_deterministic_mode(cfg: NewtonCfg) -> wp.DeterministicMode:
    """Translate the determinism request of a Newton configuration into a Warp mode.

    An explicit :attr:`NewtonCfg.deterministic_mode` wins over the generic
    :attr:`~isaaclab.physics.PhysicsCfg.deterministic` request; the selected solver then decides which mode applies
    (:meth:`NewtonSolver.applied_deterministic_mode`).

    Args:
        cfg: Newton physics configuration.

    Returns:
        The mode for the solver and collision pipeline.
    """
    if cfg.deterministic_mode != "not_guaranteed":
        mode = {"run_to_run": wp.DeterministicMode.RUN_TO_RUN, "gpu_to_gpu": wp.DeterministicMode.GPU_TO_GPU}[
            cfg.deterministic_mode
        ]
    else:
        mode = wp.DeterministicMode.RUN_TO_RUN if cfg.deterministic else wp.DeterministicMode.NOT_GUARANTEED
    return cfg.solver_cfg.class_type.applied_deterministic_mode(cfg.solver_cfg, mode)


def _compile_label_pattern(expr: str | list[str] | None) -> re.Pattern[str] | None:
    """Compile Isaac Lab selector expressions for Newton's full label matching."""
    if not expr:
        return None
    return re.compile("|".join((expr,) if isinstance(expr, str) else expr))
