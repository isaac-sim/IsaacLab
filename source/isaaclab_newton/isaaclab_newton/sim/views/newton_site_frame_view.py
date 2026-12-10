# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton-backed FrameView resolved from Newton body labels."""

from __future__ import annotations

import contextlib
import posixpath
import sys

import numpy as np
import warp as wp

from pxr import UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.physics import PhysicsEvent
from isaaclab.scene_data import SceneDataFormat
from isaaclab.sim.utils.queries import resolve_prim_path_mapping
from isaaclab.sim.views.base_frame_view import BaseFrameView
from isaaclab.sim.views.xform_space_writer import FrameViewLocalSpaceWriter, FrameViewWorldSpaceWriter
from isaaclab.utils.string import resolve_matching_names
from isaaclab.utils.warp import ProxyArray

WORLD_BODY_INDEX = -1

# Regex metacharacters that mark a body pattern as a genuine expression rather than a literal
# USD path. Patterns free of these can be resolved via an exact dict lookup instead of scanning
# every body label with a compiled regex.
_REGEX_TOKENS = frozenset(".*[]()+?|\\^$")


# One resolved frame spec: (body_patterns, local transform, xform scale, per_world, env_ids).
_SiteSpec = tuple[tuple[str, ...] | None, wp.transform, tuple[float, float, float], bool, tuple[int, ...] | None]


@wp.kernel
def _compute_site_world_transforms(
    body_q: wp.array(dtype=wp.transformf),
    site_body: wp.array(dtype=wp.int32),
    site_local: wp.array(dtype=wp.transformf),
    indices: wp.array(dtype=wp.int32),
    out_pos: wp.array(dtype=wp.vec3f),
    out_quat: wp.array(dtype=wp.vec4f),
):
    """Compute world-space transforms for selected sites."""
    i = wp.tid()
    si = indices[i]
    bid = site_body[si]
    if bid == WORLD_BODY_INDEX:
        world = site_local[si]
    else:
        world = wp.transform_multiply(body_q[bid], site_local[si])
    out_pos[i] = wp.transform_get_translation(world)
    q = wp.transform_get_rotation(world)
    out_quat[i] = wp.vec4f(q[0], q[1], q[2], q[3])


@wp.kernel
def _gather_site_local_transforms(
    site_local: wp.array(dtype=wp.transformf),
    indices: wp.array(dtype=wp.int32),
    out_pos: wp.array(dtype=wp.vec3f),
    out_quat: wp.array(dtype=wp.vec4f),
):
    """Gather local transforms for selected sites."""
    i = wp.tid()
    si = indices[i]
    local_tf = site_local[si]
    out_pos[i] = wp.transform_get_translation(local_tf)
    q = wp.transform_get_rotation(local_tf)
    out_quat[i] = wp.vec4f(q[0], q[1], q[2], q[3])


@wp.kernel
def _write_site_local_from_world_poses(
    body_q: wp.array(dtype=wp.transformf),
    site_body: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    world_pos: wp.array(dtype=wp.vec3f),
    world_quat: wp.array(dtype=wp.vec4f),
    site_local: wp.array(dtype=wp.transformf),
):
    """Update local offsets so selected sites reach desired world poses."""
    i = wp.tid()
    si = indices[i]
    w_pos = world_pos[i]
    w_q = world_quat[i]
    desired_world = wp.transform(w_pos, wp.quatf(w_q[0], w_q[1], w_q[2], w_q[3]))

    bid = site_body[si]
    if bid == WORLD_BODY_INDEX:
        site_local[si] = desired_world
    else:
        site_local[si] = wp.transform_multiply(wp.transform_inverse(body_q[bid]), desired_world)


@wp.kernel
def _write_site_local_from_local_poses(
    indices: wp.array(dtype=wp.int32),
    local_pos: wp.array(dtype=wp.vec3f),
    local_quat: wp.array(dtype=wp.vec4f),
    site_local: wp.array(dtype=wp.transformf),
):
    """Update local offsets for selected sites."""
    i = wp.tid()
    si = indices[i]
    l_pos = local_pos[i]
    l_q = local_quat[i]
    site_local[si] = wp.transform(l_pos, wp.quatf(l_q[0], l_q[1], l_q[2], l_q[3]))


@wp.kernel
def _gather_shape_scales(
    shape_scale: wp.array(dtype=wp.vec3f),
    shape_body: wp.array(dtype=wp.int32),
    site_body: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    num_shapes: wp.int32,
    out_scales: wp.array(dtype=wp.vec3f),
):
    """Gather legacy per-site geometry scales from collision shapes on the same body."""
    i = wp.tid()
    si = indices[i]
    bid = site_body[si]
    found = int(0)
    for s in range(num_shapes):
        if shape_body[s] == bid and found == 0:
            out_scales[i] = shape_scale[s]
            found = 1
    if found == 0:
        out_scales[i] = wp.vec3f(1.0, 1.0, 1.0)


@wp.kernel
def _scatter_shape_scales(
    site_body: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    new_scales: wp.array(dtype=wp.vec3f),
    shape_body: wp.array(dtype=wp.int32),
    num_shapes: wp.int32,
    shape_scale: wp.array(dtype=wp.vec3f),
):
    """Scatter legacy per-site geometry scales to collision shapes on the same body."""
    i = wp.tid()
    si = indices[i]
    bid = site_body[si]
    for s in range(num_shapes):
        if shape_body[s] == bid:
            shape_scale[s] = new_scales[i]


@wp.kernel
def _gather_xform_scales(
    site_xform_scale: wp.array(dtype=wp.vec3f),
    indices: wp.array(dtype=wp.int32),
    out_scales: wp.array(dtype=wp.vec3f),
):
    """Gather per-site xform scales."""
    i = wp.tid()
    out_scales[i] = site_xform_scale[indices[i]]


@wp.kernel
def _scatter_xform_scales(
    indices: wp.array(dtype=wp.int32),
    new_scales: wp.array(dtype=wp.vec3f),
    site_xform_scale: wp.array(dtype=wp.vec3f),
):
    """Scatter per-site xform scales."""
    i = wp.tid()
    site_xform_scale[indices[i]] = new_scales[i]


class NewtonSiteFrameView(BaseFrameView):
    """Batched Newton frame view; physics frames support reads only.

    The public construction contract matches the generic :class:`FrameView`:
    callers provide a prim expression and the backend resolves the source prim
    into body-local or world-local frames of the Newton model.
    """

    def __init__(
        self,
        prim_path: str | list[str],
        device: str = "cpu",
        validate_xform_ops: bool = True,
        stage: object | None = None,
        **kwargs,
    ):
        """Initialize the Newton site frame view.

        Args:
            prim_path: User-facing frame path pattern, or list of patterns. Patterns retain their input
                order; cloned matches within each pattern follow environment ID, then source-frame order.
            device: Warp device for GPU arrays.
            validate_xform_ops: Whether to validate source USD xform ops.
            stage: USD stage that contains the source prims.
            **kwargs: Unused.
        """
        del kwargs

        self._prim_paths = [prim_path] if isinstance(prim_path, str) else list(prim_path)
        self._prim_path = prim_path if isinstance(prim_path, str) else ", ".join(self._prim_paths)
        self._device = device
        self._prims = []
        self._backend_manager = sim_utils.SimulationContext.instance().backend_manager
        self._scene_data_provider = sim_utils.SimulationContext.instance().get_scene_data_provider()
        self._body_transforms = SceneDataFormat.Transform()
        self._contains_physics_frames = False

        stage = sim_utils.get_current_stage() if stage is None else stage
        self._site_specs = self._resolve_site_specs(stage, validate_xform_ops)
        # Set only on the pre-model path below; released again by :meth:`close`.
        self._physics_ready_handle = None
        self._site_body: wp.array | None = None
        self._site_local: wp.array | None = None
        self._site_xform_scale: wp.array | None = None
        self._site_indices: wp.array | None = None
        self._pos_buf: wp.array | None = None
        self._quat_buf: wp.array | None = None
        self._local_pos_buf: wp.array | None = None
        self._local_quat_buf: wp.array | None = None
        self._scale_buf: wp.array | None = None
        self._pos_ta: ProxyArray | None = None
        self._quat_ta: ProxyArray | None = None
        self._local_pos_ta: ProxyArray | None = None
        self._local_quat_ta: ProxyArray | None = None
        self._scale_ta: ProxyArray | None = None
        self._count = 0

        backend = self._backend_manager.backend
        model = None if backend is None else backend.model
        if model is not None:
            self._initialize_from_specs(model)
        else:
            self._physics_ready_handle = self._backend_manager.register_callback(
                self._on_physics_ready, PhysicsEvent.PHYSICS_READY, name=f"site_view_{self._prim_path}"
            )

    def _resolve_site_specs(self, stage, validate_xform_ops: bool) -> list[tuple[int, _SiteSpec]]:
        """Resolve source prims into frame specs paired with their input expression index."""
        plan = sim_utils.SimulationContext.instance().get_clone_plan()
        groups = ()
        if plan is not None:
            sources = cloner.path.get_asset_prototype_paths(plan)
            templates, starts, worlds, world_starts = cloner.path.get_world_prototype_asset_templates(
                plan, include_world_indices=True
            )
            groups = np.flatnonzero(np.diff(world_starts[1:])) + 1
        specs: list[tuple[int, _SiteSpec]] = []
        for expression_index, path_expr in enumerate(self._prim_paths):
            # Resolve frame expressions through the closest declared asset, then inspect only its prototype subtree.
            matches = []
            for group in groups:
                for index in range(*starts[group : group + 2]):
                    if (matched := cloner.path.match(path_expr, templates[index])) is not None:
                        matches.append((group, index, matched))
            if matches:
                suffix = min((matched.suffix for _, _, matched in matches), key=len)
                for group, index, matched in matches:
                    if matched.suffix != suffix:
                        continue
                    env_ids = worlds[world_starts[group] : world_starts[group + 1]]
                    env_ids = env_ids[
                        resolve_matching_names(matched.instance, env_ids.astype(str), raise_when_no_match=False)[0]
                    ]
                    if not len(env_ids):
                        continue
                    root, template = sources[plan.topology.world_prototypes[index]], templates[index]
                    prims = resolve_prim_path_mapping(root, template, stage, suffix_regex=suffix)
                    if not prims:
                        raise RuntimeError(f"FrameView '{path_expr}' could not resolve source prim '{root + suffix}'.")
                    ids = tuple(map(int, env_ids))
                    for prim, source_root, destination_root in prims:
                        spec = self._resolve_source_prim(
                            prim, validate_xform_ops, source_root, destination_root, ids, stage
                        )
                        specs.append((expression_index, spec))
                continue

            root_worlds = cloner.path.get_root_worlds(plan, path_expr) if plan is not None else None
            if root_worlds is not None:
                env_ids = tuple(map(int, root_worlds))
                specs.append((expression_index, (None, wp.transform(), (1.0, 1.0, 1.0), True, env_ids)))
                continue

            prims = sim_utils.find_matching_prims(path_expr, stage)
            if not prims:
                raise RuntimeError(f"FrameView '{path_expr}' could not resolve a source prim.")
            source_args = validate_xform_ops, None, None, None, stage
            specs.extend((expression_index, self._resolve_source_prim(prim, *source_args)) for prim in prims)

        return specs

    def _resolve_source_prim(
        self,
        prim,
        validate_xform_ops: bool,
        source_root: str | None,
        destination_template: str | None,
        env_ids: tuple[int, ...] | None,
        stage,
    ) -> _SiteSpec:
        """Resolve one source prim into body patterns, local frame, and xform scale."""
        prim_path = prim.GetPath().pathString
        physics_frame = prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI)
        self._contains_physics_frames |= physics_frame
        if validate_xform_ops and not physics_frame:
            sim_utils.standardize_xform_ops(prim)
            if not sim_utils.validate_standard_xform_ops(prim):
                raise ValueError(f"FrameView prim '{prim_path}' does not have standard xform ops.")

        scale_attr = prim.GetAttribute("xformOp:scale")
        scale = (
            tuple(float(v) for v in scale_attr.Get())
            if scale_attr and scale_attr.HasAuthoredValue()
            else (1.0, 1.0, 1.0)
        )

        # only rigid bodies are simulated; a non-body articulation root is not a parent body
        body_prim = prim
        while body_prim and body_prim.IsValid():
            if body_prim.HasAPI(UsdPhysics.RigidBodyAPI):
                pos, quat = sim_utils.resolve_prim_pose(prim, body_prim)
                body_path = body_prim.GetPath().pathString
                spec_tail = (wp.transform(pos, quat), scale, False, env_ids)
                if source_root is not None and destination_template is not None:
                    assert env_ids is not None
                    relative = posixpath.relpath(body_path, source_root)
                    body_patterns = tuple(
                        posixpath.normpath(f"{destination_template.format(i)}/{relative}") for i in env_ids
                    )
                else:
                    body_patterns = (body_path,)
                return (body_patterns, *spec_tail)
            body_prim = body_prim.GetParent()

        ref_path = source_root
        if source_root is not None and destination_template is not None:
            matched = cloner.path.match(source_root, destination_template.partition("{}")[0] + "{}")
            if matched is not None:
                ref_path = source_root.removesuffix(matched.suffix)
        ref_prim = stage.GetPrimAtPath(ref_path) if ref_path is not None else None
        pos, quat = sim_utils.resolve_prim_pose(prim, ref_prim if ref_prim and ref_prim.IsValid() else None)
        return None, wp.transform(pos, quat), scale, source_root is not None, env_ids

    def _on_physics_ready(self, _event) -> None:
        """Callback invoked when the Newton model becomes available."""
        self._initialize_from_specs(self._backend_manager.backend.model)

    def _initialize_from_specs(self, model) -> None:
        """Initialize arrays directly from resolved specs and Newton body labels."""
        body_labels = list(model.body_label)
        # Exact label -> index map, built once. Replicated frames expand to one concrete
        # body path per environment, so matching each against every label via regex is
        # ``O(num_envs * num_bodies)`` (quadratic in ``num_envs``). Fast-pathing literal
        # paths through this map keeps the common per-environment case linear; genuine
        # regex patterns still fall back to a full scan.
        label_to_index = {label: idx for idx, label in enumerate(body_labels)}
        site_bodies: list[int] = []
        site_locals: list[list[float]] = []
        site_scales: list[tuple[float, float, float]] = []
        site_order: list[tuple[int, int]] = []

        for expression_index, spec in self._site_specs:
            body_patterns, xform, scale, per_world, env_ids = spec
            if body_patterns is None:
                if per_world:
                    world_xforms = self._backend_manager.get_world_xforms()
                    if world_xforms is None:
                        raise RuntimeError(f"FrameView '{self._prim_path}' needs Newton cloned-world transforms.")
                    world_ids = range(len(world_xforms)) if env_ids is None else env_ids
                    for world_id in world_ids:
                        world_xform = world_xforms[world_id]
                        site_bodies.append(WORLD_BODY_INDEX)
                        site_locals.append([float(v) for v in wp.transform_multiply(world_xform, xform)])
                        site_scales.append(scale)
                        site_order.append((expression_index, world_id))
                else:
                    site_bodies.append(WORLD_BODY_INDEX)
                    site_locals.append([float(v) for v in xform])
                    site_scales.append(scale)
                    site_order.append((expression_index, 0))
                continue

            for index, body_pattern in enumerate(body_patterns):
                exact_index = label_to_index.get(body_pattern) if _REGEX_TOKENS.isdisjoint(body_pattern) else None
                if exact_index is not None:
                    matched_indices = [exact_index]
                else:
                    matched_indices, _ = resolve_matching_names(body_pattern, body_labels, raise_when_no_match=False)
                if not matched_indices:
                    raise ValueError(
                        f"FrameView '{self._prim_path}' body pattern '{body_pattern}' matched no Newton bodies."
                    )

                for body_idx in matched_indices:
                    site_bodies.append(body_idx)
                    site_locals.append([float(v) for v in xform])
                    site_scales.append(scale)
                    site_order.append((expression_index, env_ids[index] if env_ids is not None else 0))

        # Clone-plan traversal groups worlds by prototype. Restore environment order within each
        # expression while keeping each frame's body, transform, and scale paired.
        # Stable sorting retains source-frame order within a world and non-cloned USD traversal order.
        order = sorted(range(len(site_bodies)), key=site_order.__getitem__)
        self._create_buffers(
            [site_bodies[i] for i in order],
            [site_locals[i] for i in order],
            [site_scales[i] for i in order],
        )

    def _create_buffers(
        self,
        site_bodies: list[int],
        site_locals: list[list[float]],
        site_scales: list[tuple[float, float, float]],
    ) -> None:
        """Allocate view buffers from body indices and local transforms."""
        self._count = len(site_bodies)
        device = self._device
        self._site_body = wp.array(site_bodies, dtype=wp.int32, device=device)
        self._site_local = wp.array([wp.transform(*x) for x in site_locals], dtype=wp.transformf, device=device)
        self._site_xform_scale = wp.array([wp.vec3f(*scale) for scale in site_scales], dtype=wp.vec3f, device=device)
        self._site_indices = wp.array(list(range(self._count)), dtype=wp.int32, device=device)
        self._pos_buf, self._quat_buf = self._allocate_world_pose_buffers(self._count, device)
        self._local_pos_buf = wp.zeros(self._count, dtype=wp.vec3f, device=device)
        self._local_quat_buf = wp.zeros(self._count, dtype=wp.vec4f, device=device)
        self._scale_buf = wp.zeros(self._count, dtype=wp.vec3f, device=device)
        self._pos_ta = ProxyArray(self._pos_buf)
        self._quat_ta = ProxyArray(self._quat_buf)
        self._local_pos_ta = ProxyArray(self._local_pos_buf)
        self._local_quat_ta = ProxyArray(self._local_quat_buf)
        self._scale_ta = ProxyArray(self._site_xform_scale)

    def close(self) -> None:
        """Release the model-ready callback registered by this view."""
        handle = self._physics_ready_handle
        self._physics_ready_handle = None  # cleared first so a repeat close() cannot deregister twice
        if handle is not None:
            handle.deregister()

    def __del__(self, _sys=sys):
        """Best-effort cleanup when the view is collected without :meth:`close`.

        ``sys`` is a default argument so it survives module teardown; nothing runs during interpreter finalization.
        """
        if _sys.is_finalizing() or _sys.meta_path is None:
            return
        with contextlib.suppress(Exception):  # never propagate from __del__
            self.close()

    @property
    def prims(self) -> list:
        """List of USD prims being managed by this view.

        Newton site views do not retain USD prim handles.
        """
        return self._prims

    @property
    def count(self) -> int:
        """Number of frames in this view."""
        return self._count

    @property
    def device(self) -> str:
        """Device where arrays are allocated."""
        return self._device

    # ------------------------------------------------------------------
    # Writer factory hooks (pass-through; Newton has no separate Fabric storage)
    # ------------------------------------------------------------------

    def _make_world_space_writer(self) -> FrameViewWorldSpaceWriter:
        if self._contains_physics_frames:
            raise ValueError("Use the asset API to write physics body or collision shape transforms.")
        return _NewtonWorldSpaceWriter(self)

    def _make_local_space_writer(self) -> FrameViewLocalSpaceWriter:
        if self._contains_physics_frames:
            raise ValueError("Use the asset API to write physics body or collision shape transforms.")
        return _NewtonLocalSpaceWriter(self)

    # ------------------------------------------------------------------
    # Backend hooks
    # ------------------------------------------------------------------

    def _get_world_poses_impl(self, indices: wp.array | None = None) -> tuple[ProxyArray, ProxyArray]:
        """Get world-space positions and orientations."""
        self._scene_data_provider.get_transforms(self._body_transforms)
        site_indices = self._site_indices if indices is None else indices
        n = self.count if indices is None else len(indices)
        pos_buf = self._pos_buf if indices is None else wp.zeros(n, dtype=wp.vec3f, device=self._device)
        quat_buf = self._quat_buf if indices is None else wp.zeros(n, dtype=wp.vec4f, device=self._device)

        wp.launch(
            _compute_site_world_transforms,
            dim=n,
            inputs=[self._body_transforms.transforms, self._site_body, self._site_local, site_indices],
            outputs=[pos_buf, quat_buf],
            device=self._device,
        )
        if indices is None:
            return self._pos_ta, self._quat_ta
        return ProxyArray(pos_buf), ProxyArray(quat_buf)

    def _apply_world_pose_write(
        self,
        positions: wp.array | None = None,
        orientations: wp.array | None = None,
        indices: wp.array | None = None,
    ) -> None:
        """Set world-space positions and/or orientations."""
        if positions is None and orientations is None:
            return

        if positions is None or orientations is None:
            cur_pos_ta, cur_quat_ta = self._get_world_poses_impl(indices)
            if positions is None:
                positions = cur_pos_ta.warp
            if orientations is None:
                orientations = cur_quat_ta.warp
        else:
            self._scene_data_provider.get_transforms(self._body_transforms)

        site_indices = self._site_indices if indices is None else indices
        n = self.count if indices is None else len(indices)
        wp.launch(
            _write_site_local_from_world_poses,
            dim=n,
            inputs=[
                self._body_transforms.transforms,
                self._site_body,
                site_indices,
                positions,
                orientations,
                self._site_local,
            ],
            device=self._device,
        )

    def _get_local_poses_impl(self, indices: wp.array | None = None) -> tuple[ProxyArray, ProxyArray]:
        """Get body-local positions and orientations."""
        site_indices = self._site_indices if indices is None else indices
        n = self.count if indices is None else len(indices)
        pos_buf = self._local_pos_buf if indices is None else wp.zeros(n, dtype=wp.vec3f, device=self._device)
        quat_buf = self._local_quat_buf if indices is None else wp.zeros(n, dtype=wp.vec4f, device=self._device)

        wp.launch(
            _gather_site_local_transforms,
            dim=n,
            inputs=[self._site_local, site_indices],
            outputs=[pos_buf, quat_buf],
            device=self._device,
        )
        if indices is None:
            return self._local_pos_ta, self._local_quat_ta
        return ProxyArray(pos_buf), ProxyArray(quat_buf)

    def _apply_local_pose_write(
        self,
        translations: wp.array | None = None,
        orientations: wp.array | None = None,
        indices: wp.array | None = None,
    ) -> None:
        """Set body-local translations and/or orientations."""
        if translations is None and orientations is None:
            return

        if translations is None or orientations is None:
            cur_pos_ta, cur_quat_ta = self._get_local_poses_impl(indices)
            if translations is None:
                translations = cur_pos_ta.warp
            if orientations is None:
                orientations = cur_quat_ta.warp

        site_indices = self._site_indices if indices is None else indices
        n = self.count if indices is None else len(indices)
        wp.launch(
            _write_site_local_from_local_poses,
            dim=n,
            inputs=[site_indices, translations, orientations, self._site_local],
            device=self._device,
        )

    # ------------------------------------------------------------------
    # Scales
    # ------------------------------------------------------------------

    def _get_world_scales_impl(self, indices: wp.array | None = None) -> ProxyArray:
        """Get per-site world xform scales.

        These are transform scales, matching the USD FrameView scale API.  They
        are intentionally separate from Newton collision shape geometry sizes.
        """
        if indices is None:
            return self._scale_ta
        n = len(indices)
        out = wp.zeros(n, dtype=wp.vec3f, device=self._device)
        wp.launch(
            _gather_xform_scales,
            dim=n,
            inputs=[self._site_xform_scale, indices],
            outputs=[out],
            device=self._device,
        )
        return ProxyArray(out)

    def _get_local_scales_impl(self, indices: wp.array | None = None) -> ProxyArray:
        """Get per-site local xform scales.

        These are transform scales, matching the USD FrameView scale API.  They
        are intentionally separate from Newton collision shape geometry sizes.
        """
        return self._get_world_scales_impl(indices)

    def _apply_world_scale_write(self, scales: wp.array, indices: wp.array | None = None) -> None:
        """Set per-site world xform scales.

        These update transform scale state only; use deprecated ``set_scales`` if
        legacy Newton collision shape geometry-scale behavior is required.
        """
        if indices is None:
            indices = self._site_indices
        n = self.count if indices is self._site_indices else len(indices)
        wp.launch(
            _scatter_xform_scales,
            dim=n,
            inputs=[indices, scales, self._site_xform_scale],
            device=self._device,
        )

    def _apply_local_scale_write(self, scales: wp.array, indices: wp.array | None = None) -> None:
        """Set per-site local xform scales.

        These update transform scale state only; use deprecated ``set_scales`` if
        legacy Newton collision shape geometry-scale behavior is required.
        """
        self._apply_world_scale_write(scales, indices)

    def _get_legacy_shape_scales(self, indices: wp.array | None = None) -> ProxyArray:
        """Get Newton legacy geometry scales from collision shapes."""
        model = self._backend_manager.backend.model
        num_shapes = model.shape_count
        site_indices = self._site_indices if indices is None else indices
        n = self.count if indices is None else len(indices)
        out = wp.zeros(n, dtype=wp.vec3f, device=self._device)
        wp.launch(
            _gather_shape_scales,
            dim=n,
            inputs=[model.shape_scale, model.shape_body, self._site_body, site_indices, num_shapes],
            outputs=[out],
            device=self._device,
        )
        return ProxyArray(out)

    def _set_legacy_shape_scales(self, scales: wp.array, indices: wp.array | None = None) -> None:
        """Set Newton legacy geometry scales on collision shapes."""
        model = self._backend_manager.backend.model
        num_shapes = model.shape_count
        site_indices = self._site_indices if indices is None else indices
        n = self.count if indices is None else len(indices)
        wp.launch(
            _scatter_shape_scales,
            dim=n,
            inputs=[self._site_body, site_indices, scales, model.shape_body, num_shapes, model.shape_scale],
            device=self._device,
        )

    def _get_scales_impl(self, indices: wp.array | None = None) -> ProxyArray:
        """Newton legacy: get_scales returns collision shape geometry scales."""
        return self._get_legacy_shape_scales(indices)

    def _set_scales_impl(self, scales: wp.array, indices: wp.array | None = None) -> None:
        """Newton legacy: deprecated set_scales writes collision shape geometry scales.

        Newton's legacy ``set_scales`` path is *not* routed through the
        :class:`FrameViewSpaceWriterBase` API because it targets a different state
        (collision-shape geometry sizes) than the transform-scale state that
        the writer's :meth:`~FrameViewSpaceWriterBase.set_scales` operates on.
        """
        self._set_legacy_shape_scales(scales, indices)


# ----------------------------------------------------------------------
# Pass-through writer classes
# ----------------------------------------------------------------------


class _NewtonWorldSpaceWriter(FrameViewWorldSpaceWriter):
    """Newton world-space writer: pass-through to backend ``_apply_*`` hooks."""

    def set_poses(self, positions=None, orientations=None, indices=None) -> None:
        self._view._apply_world_pose_write(positions, orientations, indices)  # type: ignore[attr-defined]

    def set_scales(self, scales, indices=None) -> None:
        self._view._apply_world_scale_write(scales, indices)  # type: ignore[attr-defined]

    def get_poses(self, indices=None) -> tuple[ProxyArray, ProxyArray]:
        return self._view._get_world_poses_impl(indices)  # type: ignore[attr-defined]

    def get_scales(self, indices=None) -> ProxyArray:
        return self._view._get_world_scales_impl(indices)  # type: ignore[attr-defined]


class _NewtonLocalSpaceWriter(FrameViewLocalSpaceWriter):
    """Newton local-space writer: pass-through to backend ``_apply_*`` hooks."""

    def set_poses(self, positions=None, orientations=None, indices=None) -> None:
        self._view._apply_local_pose_write(positions, orientations, indices)  # type: ignore[attr-defined]

    def set_scales(self, scales, indices=None) -> None:
        self._view._apply_local_scale_write(scales, indices)  # type: ignore[attr-defined]

    def get_poses(self, indices=None) -> tuple[ProxyArray, ProxyArray]:
        return self._view._get_local_poses_impl(indices)  # type: ignore[attr-defined]

    def get_scales(self, indices=None) -> ProxyArray:
        return self._view._get_local_scales_impl(indices)  # type: ignore[attr-defined]
