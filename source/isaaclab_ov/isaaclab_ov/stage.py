# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Simulation-owned OVStage resources and shared attribute-column helpers.

``ovstage`` is a hard dependency of ``isaaclab_ov``, so it is imported unconditionally here.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator, Sequence
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import ovstage
import warp as wp

from pxr import Gf, Sdf, Usd, UsdRender, UsdUtils

from isaaclab.sim import BackendCfg
from isaaclab.utils import configclass

from . import ovstage_compat as _ovstage_compat

if TYPE_CHECKING:
    import ovstage_usd

logger = logging.getLogger(__name__)

GPU_CAMERA_TRANSFORMS_ATTRIBUTE = "omni:rtx:scene:hydra:readGPUCameraTransformsFromFabricInRenderDelegate"

# DLDataType for a 4x4 double matrix (``omni:xform`` column). ovstage stores omni:xform as one
# 16-lane float64 element per prim; wp.mat44d maps to the same layout via __dlpack__.
OVSTAGE_XFORM_DTYPE = ovstage.DLDataType(code=ovstage.DLDataTypeCode.kDLFloat, bits=64, lanes=16)

# DLDataType for a float32 3-vector (``points`` column). ovstage stores ``point3f[] points`` as one
# 3-lane float32 element per vertex.
OVSTAGE_POINT_DTYPE = ovstage.DLDataType(code=ovstage.DLDataTypeCode.kDLFloat, bits=32, lanes=3)


def populate_stage(
    stage: ovstage.Stage, usda: str, *, ordinal: int, domains: int, physics: bool = False, selectors: Sequence = ()
) -> None:
    """Populate rendering and optional physics data using the installed OVStage and OvPhysX SDKs.

    Description-based population selects physics properties through the OvPhysX SDK
    alongside the requested domains. Custom USD properties outside those selections
    are not copied to the native stage; the source USD scene is unchanged.

    Args:
        stage: Native stage to populate.
        usda: Exported USD scene.
        ordinal: Population write ordinal, sealed by the caller after cloning.
        domains: Native population domains, normally rendering.
        physics: Whether an OVPhysX consumer also needs physics data.
        selectors: Additional USD properties requested by the scene consumer.
    """
    population = _ovstage_compat.usd_population()
    if physics or selectors:
        descs = [population.Desc(domains=domains)]
        if physics:
            descs.append(_physics_population_desc())
        if selectors:
            descs.append(population.Desc(domains=domains, selectors=list(selectors)))
        population.open_usd_from_string_with_desc(
            stage,
            usda,
            ordinal=ordinal,
            time=population.DEFAULT_TIME,
            descs=tuple(descs),
        )
        return
    population.open_usd_from_string(stage, usda, ordinal=ordinal, domains=domains)


def create_ovstage(name: str) -> ovstage.Stage:
    """Create an ovstage stage using Isaac Lab's process-wide stage configuration.

    ovstage's hierarchy computation model drives its automatic world-transform updates. It is
    process-scoped rather than per-stage: ovstage applies it when the first process reference is
    acquired and raises if a later stage asks for a conflicting model while another stage is live.
    Every Isaac Lab stage is therefore created through this helper so the whole process agrees on
    one model.

    Args:
        name: Instance name used for ovstage diagnostics.

    Returns:
        The created :class:`ovstage.Stage`.
    """
    config = ovstage.StageConfig(
        runtime_default_hierarchy_computation_model=ovstage.HierarchyComputationModel.GPU_INCREMENTAL
    )
    return ovstage.Stage(name, config=config)


def add_usd_reference(scene: OvstageBackend, resources: contextlib.ExitStack, usd: str, path: str) -> None:
    """Publish a private reference and release it at the stage's then-current ordinal."""
    population = _ovstage_compat.usd_population()
    reference = population.add_usd_reference_from_string(scene.stage, usd, path)

    @resources.callback
    def remove():
        population.remove_usd(scene.stage, reference)
        population.apply_usd_changes(scene.stage, ordinal=scene.ordinal)

    population.apply_usd_changes(scene.stage, ordinal=scene.ordinal)


def bind_world_space(scene: OvstageBackend, resources: contextlib.ExitStack, paths: Sequence[str], *, points=False):
    """Bind world-space data without applying inherited transforms or a point mesh's local transform."""
    query = resources.enter_context(scene.query(paths))
    scene.stage.write_attribute(
        query,
        "omni:resetXformStack",
        ordinal=scene.ordinal,
        tensors=np.ones(len(paths), dtype=np.bool_),
        is_array=False,
    ).wait()
    if points:
        identity = np.tile(np.eye(4, dtype=np.float64), (len(paths), 1, 1))
        scene.stage.write_attribute(
            query,
            "omni:xform",
            ordinal=scene.ordinal,
            tensors=xform_tensor_from_numpy(identity),
            is_array=False,
            semantic=ovstage.AttributeSemantic.MATRIX,
        ).wait()
    return query


def xform_tensor_from_numpy(xforms: np.ndarray) -> ovstage.DLTensor:
    """Wrap a ``(N, 4, 4)`` float64 host array as a 16-lane DLTensor for ``omni:xform`` writes.

    Args:
        xforms: Array of shape ``(N, 4, 4)`` with dtype ``float64``.

    Returns:
        A :class:`ovstage.DLTensor` with shape ``[N]`` and ``lanes=16``.
    """
    flat = np.ascontiguousarray(xforms, dtype=np.float64).reshape(-1)
    return ovstage.make_dltensor(flat, dtype=OVSTAGE_XFORM_DTYPE, shape=[xforms.shape[0]])


def xform_tensor_from_warp(xforms: wp.array) -> ovstage.DLTensor:
    """Describe a warp ``mat44d`` array as a 16-lane DLTensor for ``omni:xform`` writes.

    The array is consumed zero-copy through DLPack: a warp ``mat44d`` exports as ``(N, 4, 4)``
    ``lanes=1``, and ovstage folds the trailing matrix axes into the ``lanes=16`` the column
    expects. A device array therefore reaches ovstage without a host round-trip.

    The caller owns the data: the returned tensor must stay alive until the consuming write
    completes, and that write must be ordered against the kernels that produced
    :paramref:`xforms` — pass their Warp stream as ``write_attribute(cuda_stream=...)``.

    Args:
        xforms: Warp array of shape ``[N]`` and dtype :class:`warp.mat44d`.

    Returns:
        A :class:`ovstage.DLTensor` with shape ``[N]`` and ``lanes=16``.
    """
    return ovstage.make_dltensor(xforms, dtype=OVSTAGE_XFORM_DTYPE)


def points_tensor_from_warp(points: wp.array) -> ovstage.DLTensor:
    """Describe a warp ``vec3f`` array as a 3-lane DLTensor for ``points`` writes.

    The array is consumed zero-copy through DLPack: a warp ``vec3f`` exports as ``(N, 3)``
    ``lanes=1``, and ovstage folds the trailing component axis into the ``lanes=3`` the
    ``point3f[]`` column expects. A device array therefore reaches ovstage without a host
    round-trip.

    The caller owns the data: the returned tensor must stay alive until the consuming write
    completes, and that write must be ordered against the kernels that produced
    :paramref:`points` — pass their Warp stream as ``write_attribute(cuda_stream=...)``.

    Args:
        points: Warp array of shape ``[N]`` and dtype :class:`warp.vec3f`.

    Returns:
        A :class:`ovstage.DLTensor` with shape ``[N]`` and ``lanes=3``.
    """
    return ovstage.make_dltensor(points, dtype=OVSTAGE_POINT_DTYPE)


def ovstage_replicate(
    stage: ovstage.Stage,
    paths: ovstage.PathDictionary,
    copies: Sequence[tuple[str, Sequence[str]]],
    env_paths: Sequence[str],
    positions: np.ndarray | None = None,
    *,
    ordinal: int,
) -> None:
    """Apply the same prepared copies and placement to an OVStage scene.

    On OVStage 0.4, compute the source hierarchy on CPU at ``ordinal`` before cloning
    when any destination paths exist. The runtime hierarchy model remains unchanged.

    Args:
        stage: Native stage holding the source prims.
        paths: Path dictionary of ``stage``.
        copies: Source paths paired with destination paths, ordered with parents before children.
            Self-copies must be excluded.
        env_paths: Environment-root paths in placement order.
        positions: Optional environment positions [m], shape ``[len(env_paths), 3]``.
        ordinal: Input and output ordinal for hierarchy preparation, and write ordinal
            for the clones and environment placement.
    """
    _prepare_hierarchy(stage, copies, ordinal)
    _apply_ovstage_copies(stage, paths, copies, env_paths, positions, ordinal=ordinal)


@configclass
class OvstageBackendCfg(BackendCfg):
    """Configuration of a simulation-owned stage and its populated domains."""

    class_type: type[OvstageBackend] | str = "{DIR}.stage:OvstageBackend"
    scene_key: BackendCfg | int | None = None
    """None selects the simulation scene; isolated consumers use their configuration or instance identity."""
    population_domains: int = _ovstage_compat.rendering_domain()
    """Native USD domains to populate, independent of the physics population API."""
    populate_physics: bool = False
    """Include physics data for OVPhysX, using the OvPhysX population description."""
    isolate_environments: bool = True
    """Assign each environment and its lights a separate partition. Shared views use the common partition."""
    defer_render_copies: bool = False
    """Populate physics originals first, completing render copies only after native physics bindings exist."""


class OvstageBackend:
    """Own a detached stage and its paths until the simulation has closed its consumers."""

    def __init__(self, cfg: OvstageBackendCfg):
        """Create the stage identified by its consumer configuration and population domains.

        Args:
            cfg: Scene identity and USD domains to populate.
        """
        self.cfg = cfg
        self.clone_partitions = ()
        self.clone_copies: list[tuple[str, list[str]]] = []
        self.clone_env_paths: list[str] = []
        self.population_env_paths: list[str] = []
        self.clone_positions: np.ndarray | None = None
        self._deferred_render_copies: list[tuple[str, list[str]]] | None = None
        self._render_copy_error: Exception | None = None
        self.resources = contextlib.ExitStack()
        """Release borrowers before paths and stage, in reverse registration order."""
        self.reset()

    @property
    def render_copies_pending(self) -> bool:
        """Whether population reserved a render-copy commit that consumers have not completed."""
        return self._deferred_render_copies is not None

    def populate(self, usda: str, *, selectors: Sequence = ()) -> None:
        """Import the exported prototypes and apply the clone context's prepared operations.

        Population uses ordinal 1. With early physics attachment, ordinal 2 is reserved for
        deferred render copies after native physics cloning and binding acquisition. On OVStage 1.0,
        scene partitions use the next ordinal after the copies.

        Args:
            usda: USD scene containing the routed prototypes and their materials.
            selectors: Extra USD properties to include in the population.
        """
        if self.ordinal:
            return

        copies = None
        if self.cfg.defer_render_copies:
            usda, copies = self._originals(usda)
        # Ordinal 0 is the empty state; population and cloning form the first committed write.
        populate_stage(
            self.stage,
            usda,
            ordinal=1,
            domains=self.cfg.population_domains,
            physics=self.cfg.populate_physics,
            selectors=selectors,
        )
        self.ordinal = 1
        if copies is not None:
            _prepare_hierarchy(self.stage, copies, ordinal=1)
            self.commit()
            self._deferred_render_copies = copies
        else:
            ovstage_replicate(
                self.stage, self.paths, self.clone_copies, self.clone_env_paths, self.clone_positions, ordinal=1
            )
            self._commit_render_copies()

    def _commit_render_copies(self) -> None:
        """Finish placement and visibility before handing the scene to consumers."""
        partitions = []
        for paths, attribute, tokens in self.clone_partitions:
            if not paths:
                continue
            # Token ID zero is the common partition, visible from every camera.
            ids = np.zeros(len(paths), dtype=np.uint64)
            if self.cfg.isolate_environments:
                ids[:] = [self.paths.intern_token(token).raw_id for token in tokens]
            if not hasattr(self.stage, "write_attribute"):
                partitions.append(
                    ovstage.WriteItem(attribute, ids, targets=paths, semantic=ovstage.AttributeSemantic.TOKEN_ID)
                )
                continue
            with self.query(paths) as query:
                self.stage.write_attribute(
                    query, attribute, ordinal=self.ordinal, tensors=ids, is_array=False,
                    semantic=ovstage.AttributeSemantic.TOKEN_ID,
                ).wait()  # fmt: skip
        self.commit()
        if partitions:
            # A copied light can already carry its source's partition. OVStage 1.0
            # requires a newer ordinal to replace that value.
            self.stage.write_attributes(partitions, ordinal=self.ordinal)
            self.commit()

    def complete_render_copies(self) -> None:
        """Seal render copies at ordinal 2 after physics cloning and binding acquisition.

        This ordinal is rendering-only and must never be passed to OVPhysX's stage-update API.
        Repeated calls after success do nothing. A failure requires a stage reset because native
        copies may already have been applied; population then rebuilds the pending copies.
        """
        if self._deferred_render_copies is None:
            return
        if self._render_copy_error is not None:
            raise RuntimeError(
                "Render-copy preparation failed; reset the stage before retrying."
            ) from self._render_copy_error
        try:
            if self.ordinal != 2:
                raise RuntimeError(f"Expected reserved render-copy ordinal 2; found {self.ordinal}.")
            _apply_ovstage_copies(
                self.stage,
                self.paths,
                self._deferred_render_copies,
                self.clone_env_paths,
                self.clone_positions,
                ordinal=2,
            )
            self._commit_render_copies()
        except Exception as exc:
            self._render_copy_error = exc
            raise
        self._deferred_render_copies = None

    @contextlib.contextmanager
    def query(self, prim_paths: Sequence[str]) -> Iterator[ovstage.Query]:
        """Retain a query and its path list together until the caller leaves the context.

        Args:
            prim_paths: Prim paths in the query's binding order.

        Yields:
            The query, released before its caller-owned path list.
        """
        paths = self.paths.create_path_list_from_strings(prim_paths)
        try:
            with self.stage.query_from_path_list(paths) as query:
                yield query
        finally:
            self.paths.destroy_path_list(paths)

    def commit(self) -> int:
        """Seal pending writes and return their ordinal; all consumers share the next write ordinal."""
        ordinal = self.ordinal
        operation = self.stage.advance_write_floor(ordinal=ordinal)
        # OVStage 1.0 seals before returning; OVStage 0.4 returns an operation.
        if operation is not None:
            operation.wait()
        self.ordinal += 1
        return ordinal

    def close(self) -> None:
        """Release borrowers, then the path dictionary and stage."""
        self._deferred_render_copies = None
        self._render_copy_error = None
        self.resources.close()
        self.stage = self.paths = None

    def reset(self) -> None:
        """Recreate the native stage after all consumers detach, retaining the prepared clone operations."""
        self.close()
        self.ordinal = self.next_camera_id = 0
        with contextlib.ExitStack() as resources:
            self.stage = resources.enter_context(create_ovstage("isaaclab.scene"))
            self.paths = resources.enter_context(ovstage.PathDictionary(self.stage))
            self.resources = resources.pop_all()

    def _originals(self, usda: str) -> tuple[str, list[tuple[str, list[str]]]]:
        """Keep complete physics originals and select the remaining render copies."""
        layer = Sdf.Layer.CreateAnonymous()
        if not layer.ImportFromString(usda):
            raise ValueError("Cannot parse the original-world export for early physics attachment.")
        original_stage = Usd.Stage.Open(layer)
        _author_render_settings(original_stage)
        for path in self.clone_env_paths:
            prim = original_stage.GetPrimAtPath(path)
            if not prim or prim.GetAllChildren() or prim.GetAppliedSchemas() or prim.HasAuthoredMetadata("apiSchemas"):
                continue
            if any(prop.GetName().startswith(("physics:", "physx")) for prop in prim.GetAuthoredProperties()):
                continue
            original_stage.RemovePrim(path)
        # Serialization may materialize additional assets in original-bearing worlds. Retain
        # only missing destinations, including render-only descendants of complete originals.
        copies = [
            (source, [target for target in targets if target != source and not original_stage.GetPrimAtPath(target)])
            for source, targets in self.clone_copies
        ]
        for source, targets in copies:
            if targets and not original_stage.GetPrimAtPath(source):
                raise ValueError(f"The original-world export omitted render clone source {source!r}.")
        return layer.ExportToString(), copies


def export_stage_to_string(
    stage: Usd.Stage,
    clone_env_paths: Sequence[str],
    source_paths: tuple[str, ...],
    keep_env_roots: bool = True,
    *,
    env_paths: Sequence[str] = (),
    preserve_references: bool = False,
    disable_gpu_camera_transforms: bool = False,
    camera_rates: Sequence[tuple[str, float]] = (),
) -> str:
    """Export routed prototypes without mutating the simulation's authored USD stage.

    An anonymous session layer hides non-source subtrees, including copies already authored
    by USD replication. Native clone contexts recreate environment frames from the clone plan;
    callers preserving authored frames can retain them with ``keep_env_roots``.

    Args:
        stage: USD stage to export.
        clone_env_paths: Declared environment roots. Source filtering is skipped for one environment.
        source_paths: Prototype subtrees retained with their materials and descendants.
        keep_env_roots: Whether to retain non-source environment roots and their transforms.
        env_paths: Environment frames to create in the private export before native cloning.
        camera_rates: Camera paths and requested native frame rates in Hz.
        disable_gpu_camera_transforms: Read camera poses from USD when loading a private renderer scene.
        preserve_references: Retain clean file-backed references and instances instead of baking
            their geometry into text. Anonymous or unsaved referenced layers require full
            composition so that the returned string does not depend on their Python lifetime.

    Returns:
        USDA text containing the selected prototypes. By default, composition arcs are baked.
    """
    export_session = Sdf.Layer.CreateAnonymous()
    export_session.subLayerPaths = [stage.GetSessionLayer().identifier]
    export_stage = Usd.Stage.Open(stage.GetRootLayer(), export_session)
    export_stage.SetEditTarget(export_session)
    settings = _author_render_settings(export_stage)
    if disable_gpu_camera_transforms:
        # Changing the camera mode after import leaves cached poses stale until the next scene update.
        settings.CreateAttribute(GPU_CAMERA_TRANSFORMS_ATTRIBUTE, Sdf.ValueTypeNames.Bool).Set(False)
    prim_paths = []
    if len(clone_env_paths) > 1:
        source_path_set = frozenset(map(Sdf.Path, source_paths))
        retained_env_paths = frozenset(map(Sdf.Path, env_paths))
        ancestors = {prefix for source in source_path_set for prefix in source.GetPrefixes()}
        for env_path in clone_env_paths:
            env_root = export_stage.GetPrimAtPath(env_path)
            if not env_root:
                continue
            prims = iter(Usd.PrimRange(env_root))
            for prim in prims:
                path = prim.GetPath()
                if path in source_path_set:
                    prims.PruneChildren()
                elif (
                    path not in ancestors
                    and path not in retained_env_paths
                    and not (keep_env_roots and path == env_root.GetPath())
                ):
                    # Kit may already have USD copies; routing may also exclude a prototype.
                    prim_paths.append(path)
                    prims.PruneChildren()

        with Sdf.ChangeBlock():
            for prim_path in prim_paths:
                Sdf.CreatePrimInLayer(export_session, prim_path).active = False
                logger.debug("Deactivated prim: %s", prim_path)
        logger.info("Deactivated %d prims in total", len(prim_paths))
    for path, hz in camera_rates:
        camera = export_stage.GetPrimAtPath(path)
        if not camera or not camera.IsActive():
            raise RuntimeError(f"Camera {path} is absent from the exported Stage")
        camera.CreateAttribute("omni:sensor:frameRate", Sdf.ValueTypeNames.Double2).Set(Gf.Vec2d(hz, 1.0))
        camera.CreateAttribute("omni:sensor:Core:partialOutputs", Sdf.ValueTypeNames.Bool).Set(False)
    # CPU hierarchy propagation requires USD-populated frames, including clone ancestors.
    # Author them only in the export; native cloning writes their poses from the plan.
    # The local layer stack is baked either way. External in-memory edits cannot be borrowed
    # by a detached string; retain the fully composed export for those scenes and legacy callers.
    external_layers = set(export_stage.GetUsedLayers()) - set(export_stage.GetLayerStack())
    if preserve_references and all(not (layer.anonymous or layer.dirty) for layer in external_layers):
        # Keeping reference arcs avoids duplicating dense geometry and preserves material
        # bindings whose targets cross nested instance scopes.
        layer = UsdUtils.FlattenLayerStack(export_stage)
        # A remaining arc can also point back into the baked root/session stack, directly
        # or through a clean referenced layer. Such unsaved data must be baked as well.
        dependencies = (
            Sdf.Layer.Find(Sdf.ComputeAssetPathRelativeToLayer(source, path))
            for source in (layer, *external_layers)
            for path in source.GetCompositionAssetDependencies()
            if path
        )
        if any(dependency is not None and (dependency.anonymous or dependency.dirty) for dependency in dependencies):
            layer = export_stage.Flatten()
        elif prim_paths:
            # Unlike Stage.Flatten, layer-stack flattening retains inactive authored copies.
            # Remove them, restoring an inactive override if a reference still supplies a prim.
            edits = Sdf.BatchNamespaceEdit()
            for path in prim_paths:
                edits.Add(path, Sdf.Path.emptyPath)
            if not layer.Apply(edits):
                raise RuntimeError("Failed to remove unrouted native USD prototypes.")
            composed = Usd.Stage.Open(layer)
            referenced_paths = [path for path in prim_paths if composed.GetPrimAtPath(path)]
            with Sdf.ChangeBlock():
                for path in referenced_paths:
                    Sdf.CreatePrimInLayer(layer, path).active = False
    else:
        layer = export_stage.Flatten()
    with Sdf.ChangeBlock():
        for path in env_paths:
            prim = Sdf.CreatePrimInLayer(layer, path)
            if not prim.typeName:
                prim.typeName = "Xform"
            while prim and prim.specifier == Sdf.SpecifierOver:
                prim.specifier = Sdf.SpecifierDef
                prim = prim.nameParent
    return layer.ExportToString()


@cache
def _physics_population_desc() -> ovstage_usd.population.Desc:
    from ovphysx.population import physics_population_desc

    return physics_population_desc()


def _prepare_hierarchy(stage: ovstage.Stage, copies: Sequence[tuple[str, Sequence[str]]], ordinal: int) -> None:
    if any(targets for _, targets in copies):
        # Propagate source transforms on CPU before cloning to avoid copying
        # GPU-resident transform columns per clone. Keep the runtime GPU default.
        # OVSTAGE tracking NVBUG 7027326, when fixed, we can remove this compute call.
        stage.compute_hierarchy(
            input_ordinal=ordinal,
            output_ordinal=ordinal,
            model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL,
        )


def _apply_ovstage_copies(
    stage: ovstage.Stage,
    paths: ovstage.PathDictionary,
    copies: Sequence[tuple[str, Sequence[str]]],
    env_paths: Sequence[str],
    positions: np.ndarray | None,
    *,
    ordinal: int,
) -> None:
    """Apply prepared copies and placement after source hierarchy preparation."""
    if not hasattr(stage, "write_attribute"):
        _apply_ovstage_1_copies(stage, copies, env_paths, positions, ordinal=ordinal)
        return
    for source, targets in copies:
        if targets:
            stage.clone(source, targets, ordinal=ordinal)
    if positions is not None and env_paths:
        xforms = np.tile(np.eye(4, dtype=np.float64), (len(env_paths), 1, 1))
        xforms[:, 3, :3] = positions
        path_list = paths.create_path_list_from_strings(env_paths)
        try:
            with stage.query_from_path_list(path_list) as query:
                stage.write_attribute(
                    query,
                    "omni:xform",
                    ordinal=ordinal,
                    tensors=xform_tensor_from_numpy(xforms),
                    is_array=False,
                    semantic=ovstage.AttributeSemantic.MATRIX,
                ).wait()
        finally:
            paths.destroy_path_list(path_list)


def _apply_ovstage_1_copies(
    stage: ovstage.Stage,
    copies: Sequence[tuple[str, Sequence[str]]],
    env_paths: Sequence[str],
    positions: np.ndarray | None,
    *,
    ordinal: int,
) -> None:
    """Apply copies and placement with OVStage 1.0, which writes synchronously to named prims.

    OVStage 1.0 rejects a separate write to a copied prim at its clone ordinal, so copied
    environment roots receive their placement through the clone.
    """
    placements = {}
    if positions is not None and env_paths:
        xforms = np.tile(np.eye(4, dtype=np.float64), (len(env_paths), 1, 1))
        xforms[:, 3, :3] = positions
        placements = dict(zip(env_paths, xforms, strict=True))

    def place(targets: list[str]) -> ovstage.WriteItem:
        xforms = np.stack([placements.pop(target) for target in targets])
        return ovstage.WriteItem("omni:xform", xforms, semantic=ovstage.AttributeSemantic.MATRIX, targets=targets)

    for source, targets in copies:
        if targets:
            placed = [target for target in targets if target in placements]
            stage.clone(source, targets, ordinal=ordinal, overrides=[place(placed)] if placed else None)
    if placements:
        stage.write_attributes([place(list(placements))], ordinal=ordinal)


def _author_render_settings(stage: Usd.Stage) -> Usd.Prim:
    """Preserve render settings and scene partition defaults in a private scene export."""
    # Perspective cameras see every partition; sensor cameras retain their explicit partition.
    settings_path = stage.GetMetadata("renderSettingsPrimPath") or "/Render/IsaacLabSettings"
    settings = UsdRender.Settings.Define(stage, settings_path).GetPrim()
    settings.AddAppliedSchema("OmniRtxSettingsGlobalCommonAPI_1")
    settings.CreateAttribute("omni:rtx:scenePartitioning:showAllPartitionsByDefault", Sdf.ValueTypeNames.Bool).Set(True)
    stage.SetMetadata("renderSettingsPrimPath", settings_path)
    return settings
