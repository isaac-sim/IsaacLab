# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bind Newton's surface-gripper example model to replicated robot tools and box parcels."""

from __future__ import annotations

import math
import posixpath
import re
from collections.abc import Sequence
from functools import cache, partial
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import warp as wp
from newton import GeoType, ShapeFlags, State
from newton.examples.surface_gripper.surface_gripper import (
    SurfaceGripper as NewtonSurfaceGripper,
)
from newton.examples.surface_gripper.surface_gripper import (
    SurfaceGripperBuilder,
    attach_seal,
    evaluate_gripper_force,
)

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from isaaclab.assets.surface_gripper import BaseSurfaceGripper
from isaaclab.cloner.cloner_cfg import DEFAULT_ENV_TEMPLATE, expand_env_regex_ns
from isaaclab.physics import PhysicsEvent
from isaaclab.sim import SimulationContext
from isaaclab.utils import clone, validate
from isaaclab.utils.warp import ProxyArray
from isaaclab.utils.warp.memory import make_masked_copy, resolve_1d_indices, resolve_1d_mask, resolve_ids

from ...physics import NewtonManager

if TYPE_CHECKING:
    from isaaclab.assets.surface_gripper import SurfaceGripperCfg

_SEAL_GAP = 0.006
_BREAK_DISTANCE = 0.025
_PAD_FORCE_LIMIT = 4.0
# Rotation that turns a cup's +Z grip axis onto an Isaac Sim attachment joint's forward axis.
_FORWARD_AXIS_ROTATION = {
    "X": Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), 90.0)),
    "Y": Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), -90.0)),
    "Z": Gf.Matrix4d(1.0),
}


def _isaac_grippers(prim_expr: str, stage: Usd.Stage) -> list[Usd.Prim]:
    """Return the Isaac Sim surface-gripper prims that ``prim_expr`` selects."""
    pattern = re.compile(prim_expr)
    return [
        prim
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        if prim.GetTypeName() == "IsaacSurfaceGripper" and pattern.fullmatch(prim.GetPath().pathString)
    ]


def _attachment_joints(prim_expr: str, stage: Usd.Stage) -> list[str]:
    """Return the attachment joints of the Isaac Sim surface grippers that ``prim_expr`` selects."""
    return [
        str(path)
        for gripper in _isaac_grippers(prim_expr, stage)
        for path in gripper.GetRelationship("isaac:attachmentPoints").GetTargets()
    ]


def _isaac_gripper_cups(gripper: Usd.Prim, prim_expr: str) -> tuple[str, list[Gf.Matrix4d]]:
    """Return the tool-body expression and one cup frame per attachment joint of an Isaac Sim surface gripper.

    A cup sits at its joint's frame on the joint's first body, with its pads facing the joint's forward axis.
    """
    stage, xforms = gripper.GetStage(), UsdGeom.XformCache()
    bodies, cups = set(), []
    for path in gripper.GetRelationship("isaac:attachmentPoints").GetTargets():
        joint = UsdPhysics.Joint(stage.GetPrimAtPath(path))
        targets = joint.GetBody0Rel().GetTargets()
        anchor = body = stage.GetPrimAtPath(targets[0]) if targets else Usd.Prim()
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body:
            raise ValueError(f"Attachment point '{path}' of '{gripper.GetPath()}' is not on a rigid body.")
        bodies.add(str(body.GetPath()))
        rotation = Gf.Rotation(Gf.Quatd(joint.GetLocalRot0Attr().Get()))
        frame = Gf.Matrix4d().SetTransform(rotation, Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
        # "X" is IsaacAttachmentPointAPI's fallback, which an unregistered schema does not supply.
        axis = _FORWARD_AXIS_ROTATION[joint.GetPrim().GetAttribute("isaac:forwardAxis").Get() or "X"]
        anchor_in_body = xforms.GetLocalToWorldTransform(anchor) * xforms.GetLocalToWorldTransform(body).GetInverse()
        cups.append(axis * frame * anchor_in_body)
    if len(bodies) != 1:
        raise ValueError(f"The attachment points of '{gripper.GetPath()}' must be on one rigid body.")
    body_path = posixpath.relpath(bodies.pop(), str(gripper.GetPath()))
    return posixpath.normpath(posixpath.join(prim_expr, body_path)), cups


def _warp_transform(frame: Gf.Matrix4d) -> wp.transform:
    """Convert a rigid USD frame to a Warp transform."""
    rotation = frame.RemoveScaleShear().ExtractRotationQuat()
    return wp.transform(wp.vec3(*frame.ExtractTranslation()), wp.quat(*rotation.GetImaginary(), rotation.GetReal()))


@wp.func
def _box_seal_fits(seal: wp.transform, box: wp.transform, half_extents: wp.vec3, radius: float, gap: float) -> bool:
    relative = wp.transform_inverse(box) * seal
    point = wp.transform_get_translation(relative)
    axis = wp.transform_vector(relative, wp.vec3(0.0, 0.0, 1.0))
    normal_axis = int(0)
    for component in range(1, 3):
        if wp.abs(axis[component]) > wp.abs(axis[normal_axis]):
            normal_axis = component
    sign = float(1.0)
    if axis[normal_axis] > 0.0:
        sign = -1.0
    separation = sign * point[normal_axis] - half_extents[normal_axis]
    fits = wp.abs(axis[normal_axis]) > 0.94 and separation >= -0.002 and separation <= gap
    for component in range(3):
        if component != normal_axis and wp.abs(point[component]) + radius > half_extents[component]:
            fits = False
    return fits


@cache
def make_reset_pads() -> wp.Kernel:
    @wp.kernel(module="unique")
    def reset_pads(
        mask: wp.array[wp.bool],
        pad_world_start: wp.array[wp.int32],
        enabled: wp.array[wp.bool],
        targets: wp.array[wp.int32],
        command: wp.array[wp.float32],
        state: wp.array[wp.float32],
        previous: wp.array[wp.vec2i],
        current: wp.array[wp.vec2i],
        vacuum: wp.array[wp.float32],
        load: wp.array[wp.vec4],
        unclamped_load: wp.array[wp.vec4],
    ):
        world = wp.tid()
        if not mask[world]:
            return
        enabled[world] = False
        targets[world] = -1
        command[world] = 0.0
        state[world] = -1.0
        for pad in range(pad_world_start[world], pad_world_start[world + 1]):
            previous[pad] = wp.vec2i(-1, -1)
            current[pad] = wp.vec2i(-1, -1)
            vacuum[pad] = 0.0
            load[pad] = wp.vec4(0.0)
            unclamped_load[pad] = wp.vec4(0.0)

    return reset_pads


@cache
def make_apply_commands() -> wp.Kernel:
    @wp.kernel(module="unique")
    def apply_commands(mask: wp.array[wp.bool], command: wp.array[wp.float32], enabled: wp.array[wp.bool]):
        world = wp.tid()
        if not mask[world]:
            return
        if command[world] > 0.3:
            enabled[world] = True
        elif command[world] < -0.3:
            enabled[world] = False

    return apply_commands


@cache
def make_update_engagement() -> wp.Kernel:
    @wp.kernel(module="unique")
    def update_engagement(
        mask: wp.array[wp.bool],
        enabled: wp.array[wp.bool],
        target_ids: wp.array[wp.int32],
        target_body: wp.array2d[wp.int32],
        target_shape: wp.array2d[wp.int32],
        tool_body: wp.array[wp.int32],
        tool_transform: wp.array[wp.transform],
        pad_transform: wp.array[wp.transform],
        pad_world_start: wp.array[wp.int32],
        body_q: wp.array[wp.transform],
        shape_transform: wp.array[wp.transform],
        shape_scale: wp.array[wp.vec3],
        anchor: wp.array[wp.transform],
        previous: wp.array[wp.vec2i],
        radius: wp.float32,
        gap: wp.float32,
        break_distance: wp.float32,
        current: wp.array[wp.vec2i],
        vacuum: wp.array[wp.float32],
        gripper_state: wp.array[wp.float32],
    ):
        world = wp.tid()
        if mask and not mask[world]:
            return
        first, end = pad_world_start[world], pad_world_start[world + 1]
        body = previous[first][0]
        shape = previous[first][1]
        active = enabled[world]
        error = float(0.0)
        tool = body_q[tool_body[world]] * tool_transform[world]
        if body >= 0:
            for pad in range(first, end):
                expected = body_q[body] * anchor[pad]
                actual = tool * pad_transform[pad]
                error = wp.max(
                    error, wp.length(wp.transform_get_translation(expected) - wp.transform_get_translation(actual))
                )
            active = active and error <= break_distance
        else:
            requested = target_ids[world]
            for target in range(target_body.shape[1]):
                if active and (requested == -1 or requested == target):
                    candidate_body = target_body[world, target]
                    candidate_shape = target_shape[world, target]
                    box = body_q[candidate_body] * shape_transform[candidate_shape]
                    fits = bool(True)
                    for pad in range(first, end):
                        fits = fits and _box_seal_fits(
                            tool * pad_transform[pad], box, shape_scale[candidate_shape], radius, gap
                        )
                    if fits:
                        body = candidate_body
                        shape = candidate_shape
                        break
            active = active and body >= 0
        gripper_state[world] = wp.where(active, 1.0, wp.where(enabled[world], 0.0, -1.0))
        for pad in range(first, end):
            pair = wp.vec2i(-1, -1)
            if active:
                pair = wp.vec2i(body, shape)
            current[pad] = pair
            vacuum[pad] = float(active)

    return update_engagement


class SurfaceGripper(BaseSurfaceGripper):
    """One compliant suction tool per Newton world, with four pads per cup; the cups share the tool's seal gains.

    ``prim_path`` selects either an Isaac Sim surface-gripper prim, which places one cup at each of its
    attachment points and keeps those joints out of the Newton import, or a rigid tool body with one cup at
    ``tool_offset``.

    A closing tool automatically acquires the first eligible box whose face fits
    every pad. :meth:`set_target_ids` optionally restricts acquisition to one
    naturally ordered payload index. No payload pose or velocity is modified.
    """

    is_graphable = True

    def __init__(self, cfg: SurfaceGripperCfg, sim: SimulationContext) -> None:
        """Register native binding before the first simulation reset captures solver graphs.

        Args:
            cfg: A configuration instance.
            sim: The simulation the gripper belongs to.
        """
        validate(cfg)
        self.cfg = clone(cfg)
        self._manager: NewtonManager = sim.backend_manager
        for name, value in (
            ("max_grip_distance", cfg.max_grip_distance),
            ("coaxial_force_limit", cfg.coaxial_force_limit),
            ("shear_force_limit", cfg.shear_force_limit),
            ("retry_interval", cfg.retry_interval),
        ):
            if value is not None:
                raise NotImplementedError(f"Newton surface grippers do not support the PhysX property {name!r}.")
        for name, value in (
            ("pad_spacing", cfg.pad_spacing),
            ("pad_radius", cfg.pad_radius),
            ("pad_force_limit", cfg.pad_force_limit),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Surface-gripper {name} must be finite and positive.")
        if len(cfg.tool_offset) != 3 or not all(math.isfinite(value) for value in cfg.tool_offset):
            raise ValueError("Surface-gripper tool_offset must contain three finite values.")
        if (
            len(cfg.tool_rotation) != 4
            or not all(math.isfinite(value) for value in cfg.tool_rotation)
            or not math.isclose(math.hypot(*cfg.tool_rotation), 1.0, abs_tol=1e-4)
        ):
            raise ValueError("Surface-gripper tool_rotation must be a unit quaternion (x, y, z, w).")
        if cfg.spawn is not None:
            raise NotImplementedError(
                "Newton surface grippers attach to existing tool bodies; configure robot spawning separately."
            )
        plan = sim.get_clone_plan()
        template = DEFAULT_ENV_TEMPLATE if plan is None else plan.env_template
        self._prim_expr = expand_env_regex_ns(cfg.prim_path, template)
        # An Isaac Sim gripper's attachment joints become cups, not joints of the robot.
        self._manager.register_import_exclusion(partial(_attachment_joints, self._prim_expr), owner=self)
        self._target_pattern = re.compile(expand_env_regex_ns(cfg.target_prim_path, template))
        self._model = None
        self._manager.register_callback(
            self._queue_binding, PhysicsEvent.PHYSICS_READY, name="surface_gripper_solver_init", owner=self
        )

    @property
    def num_instances(self) -> int:
        return self._num_envs

    @property
    def device(self) -> str:
        return str(self._model.device)

    @property
    def is_initialized(self) -> bool:
        return self._model is not None

    @property
    def state(self) -> wp.array:
        return self._state.warp

    @property
    def command(self) -> wp.array:
        return self._command.warp

    @property
    def engaged(self) -> torch.Tensor:
        """Whether all pads currently hold a sealed parcel, shape ``(num_envs,)``."""
        return self._state.torch == 1.0

    @property
    def target_ids(self) -> torch.Tensor:
        """Acquisition restrictions; -1 permits any eligible payload."""
        return self._target_ids.torch

    def set_target_ids(
        self,
        target_ids: torch.Tensor | wp.array,
        env_ids: Sequence[int] | slice | torch.Tensor | wp.array | None = None,
    ) -> None:
        """Restrict selected tools to payload IDs, or pass -1 to enable automatic acquisition."""
        ids = resolve_1d_indices(resolve_ids(ids=env_ids, all_ids=self._world_ids))
        values = wp.from_torch(target_ids.to(dtype=torch.int32)) if isinstance(target_ids, torch.Tensor) else target_ids
        wp.copy(wp.indexedarray(self._target_ids.warp, [ids]), values)

    def set_grippers_command_index(
        self,
        states: torch.Tensor | wp.array | ProxyArray,
        env_ids: Sequence[int] | slice | torch.Tensor | wp.array | None = None,
        full_data: bool = False,
    ) -> None:
        """Stage compact commands, or full-size commands when ``full_data`` is true."""
        ids = resolve_1d_indices(resolve_ids(ids=env_ids, all_ids=self._world_ids))
        if isinstance(states, ProxyArray):
            states = states.warp
        values = wp.from_torch(states.to(dtype=torch.float32)) if isinstance(states, torch.Tensor) else states
        if full_data:
            if values.shape != (self._num_envs,):
                raise ValueError("Full-size commands require one command per gripper.")
            values = wp.indexedarray(values, [ids])
        wp.copy(wp.indexedarray(self._command.warp, [ids]), values)

    def set_grippers_command_mask(
        self, states: torch.Tensor | wp.array | ProxyArray, env_mask: torch.Tensor | wp.array | None = None
    ) -> None:
        """Stage full-size commands for the masked worlds without compacting CUDA masks."""
        if isinstance(states, ProxyArray):
            states = states.warp
        values = wp.from_torch(states.to(dtype=torch.float32)) if isinstance(states, torch.Tensor) else states
        if values.shape != (self._num_envs,):
            raise ValueError("Masked commands require one command per gripper.")
        mask = resolve_1d_mask(mask=env_mask, all_mask=self._all_mask, scratch_mask=self._selection_mask)
        wp.launch(
            make_masked_copy(wp.float32, 1),
            dim=self._num_envs,
            inputs=[values, mask, None],
            outputs=[self._command.warp],
            device=self._model.device,
        )

    def set_grippers_command(
        self,
        states: torch.Tensor | wp.array | ProxyArray,
        indices: Sequence[int] | slice | torch.Tensor | wp.array | None = None,
    ) -> None:
        """Stage commands for all or selected worlds."""
        self.set_grippers_command_index(states, indices)

    def reset(
        self,
        env_ids: Sequence[int] | slice | torch.Tensor | wp.array | None = None,
        env_mask: torch.Tensor | wp.array | None = None,
    ) -> None:
        """Release selected tools without changing physical poses or unselected worlds."""
        mask = resolve_1d_mask(ids=env_ids, mask=env_mask, all_mask=self._all_mask, scratch_mask=self._selection_mask)
        wp.launch(
            make_reset_pads(),
            dim=self._num_envs,
            inputs=[mask, self._gripper.pad_world_start],
            outputs=[
                self._enabled.warp,
                self._target_ids.warp,
                self._command.warp,
                self._state.warp,
                self._previous.pad_engaged_bs,
                self._current.pad_engaged_bs,
                self._control.pad_grip_control,
                self._output.pad_seal_load,
                self._output.pad_seal_load_unclamped,
            ],
            device=self._model.device,
        )

    def write_data_to_sim(self) -> None:
        """Apply staged close/open commands; values inside [-0.3, 0.3] retain the current vacuum."""
        wp.launch(
            make_apply_commands(),
            dim=self._num_envs,
            inputs=[self._all_mask, self._command.warp],
            outputs=[self._enabled.warp],
            device=self._model.device,
        )

    def update(self, dt: float) -> None:
        """Refresh seal measurements from the completed physics step."""
        self._update_seals(self._manager.backend.state_0)

    def refresh(self, env_ids: torch.Tensor | None = None) -> None:
        """Rebuild selected seals from restored geometry without stepping physics or applying forces.

        Apply staged commands after restoring robot and parcel states. Attachment
        still requires every pad to fit the actual parcel face; this does not force a grasp.
        Unselected worlds retain their attachments and pending commands.
        """
        self._manager.forward()
        mask = resolve_1d_mask(ids=env_ids, all_mask=self._all_mask, scratch_mask=self._selection_mask)
        wp.launch(
            make_apply_commands(),
            dim=self._num_envs,
            inputs=[mask, self._command.warp],
            outputs=[self._enabled.warp],
            device=self._model.device,
        )
        self._update_seals(self._manager.backend.state_0, mask)
        wp.copy(self._previous.pad_engaged_bs, self._current.pad_engaged_bs)

    def close(self) -> None:
        """End the gripper's callbacks and step hooks before the model is released; safe to call twice."""
        self._manager.deregister_owner(self)
        self._model = None

    def _queue_binding(self, _event: Any) -> None:
        self._manager.register_solver_init_callback(self._bind, owner=self)

    def _cups(self) -> tuple[re.Pattern, list[Gf.Matrix4d]]:
        """Return the tool-body pattern and the cup frames on that body."""
        grippers = _isaac_grippers(self._prim_expr, SimulationContext.instance().stage)
        if not grippers:
            return re.compile(self._prim_expr), [Gf.Matrix4d().SetTranslate(Gf.Vec3d(*self.cfg.tool_offset))]
        if any(self.cfg.tool_offset):
            raise ValueError("Surface-gripper tool_offset applies to a rigid tool body, not an Isaac Sim gripper prim.")
        tool_expr, cups = _isaac_gripper_cups(grippers[0], self._prim_expr)
        # Every world binds the same cups, so robot variants must place them alike.
        for gripper in grippers[1:]:
            other_expr, other_cups = _isaac_gripper_cups(gripper, self._prim_expr)
            if other_expr != tool_expr or len(other_cups) != len(cups) or not np.allclose(other_cups, cups, atol=1e-6):
                raise ValueError(f"'{gripper.GetPath()}' places its cups unlike '{grippers[0].GetPath()}'.")
        return re.compile(tool_expr), cups

    def _bind(self) -> None:
        model = self._manager.backend.model
        tool_pattern, cups = self._cups()
        self._num_envs = model.world_count
        body_world = model.body_world.numpy()
        shape_body, shape_type, shape_flags = (
            model.shape_body.numpy(),
            model.shape_type.numpy(),
            model.shape_flags.numpy(),
        )
        collision_shapes = {}
        for shape, (body, flags) in enumerate(zip(shape_body, shape_flags, strict=True)):
            if flags & int(ShapeFlags.COLLIDE_SHAPES):
                collision_shapes.setdefault(int(body), []).append(shape)
        tool_bodies = [[] for _ in range(self._num_envs)]
        targets = [[] for _ in range(self._num_envs)]
        for body, label in enumerate(model.body_label):
            world = int(body_world[body])
            if not 0 <= world < self._num_envs:
                continue
            shapes = collision_shapes.get(body, ())
            if tool_pattern.fullmatch(label):
                tool_bodies[world].append(body)
            elif (
                self._target_pattern.fullmatch(label) and len(shapes) == 1 and shape_type[shapes[0]] == int(GeoType.BOX)
            ):
                targets[world].append(body)
        if any(len(bodies) != 1 for bodies in tool_bodies):
            raise ValueError("A surface gripper requires exactly one matching tool body per world.")
        if not targets[0] or any(len(bodies) != len(targets[0]) for bodies in targets):
            raise ValueError(
                "Surface-gripper targets must select the same positive number of single-box bodies per world."
            )
        for bodies in targets:
            bodies.sort(
                key=lambda body: [
                    int(part) if part.isdigit() else part for part in re.split(r"(\d+)", model.body_label[body])
                ]
            )
        target_shapes = [[collision_shapes[body][0] for body in bodies] for bodies in targets]
        corners = ((-1, -1), (-1, 1), (1, -1), (1, 1))
        spacing = self.cfg.pad_spacing
        pads = [
            _warp_transform(Gf.Matrix4d().SetTranslate(Gf.Vec3d(x * spacing, y * spacing, 0.0)) * cup)
            for cup in cups
            for x, y in corners
        ]
        # Each cup is four compliant pads. A tool's cups share these gains, since all of its pads seal together.
        # At the default 4 N limit they keep the 30 g / 40 mm parcel stable at 120 Hz; the 200 g parcel's static
        # deflection is about 4 mm (m*g / (4*120 N/m)). Other force limits scale the stiffness and damping. The
        # upstream damper still uses each actual body's mass and inertia every step.
        share = 1.0 / len(cups)
        gain = (self.cfg.pad_force_limit / _PAD_FORCE_LIMIT) * share
        builder = SurfaceGripperBuilder()
        for world, bodies in enumerate(tool_bodies):
            gripper = NewtonSurfaceGripper(bodies[0], wp.transform_identity(), world=world)
            gripper.set_stiffness_damping(
                120.0 * gain,
                0.6 * gain,
                self.cfg.pad_force_limit * share,
                50.0 * gain,
                0.4 * gain,
                50.0 * gain,
                0.4 * gain,
                self.cfg.pad_force_limit * share,
                0.001 * gain,
                0.00003 * gain,
                0.001 * gain,
                0.00003 * gain,
                0.15 * share,
                0.0005 * gain,
                0.00002 * gain,
                0.08 * share,
            )
            for pad in pads:
                gripper.add_pad(pad, self.cfg.pad_radius, 0.0)
            builder.add_gripper(gripper)
        self._model = model
        self._gripper = builder.finalize(device=model.device)
        self._previous, self._current = self._gripper.state_input(), self._gripper.state_input()
        self._output, self._control = self._gripper.state_output(), self._gripper.control()
        self._target_body = wp.array(np.asarray(targets, dtype=np.int32), dtype=wp.int32, device=model.device)
        self._target_shape = wp.array(np.asarray(target_shapes, dtype=np.int32), dtype=wp.int32, device=model.device)
        self._shape_mesh_id = wp.zeros(model.shape_count, dtype=wp.uint64, device=model.device)
        self._world_ids = wp.array(np.arange(self._num_envs), dtype=wp.int32, device=model.device)
        self._all_mask = wp.full(self._num_envs, True, dtype=wp.bool, device=model.device)
        self._selection_mask = wp.empty_like(self._all_mask)
        self._enabled = ProxyArray(wp.zeros(self._num_envs, dtype=wp.bool, device=model.device))
        self._target_ids = ProxyArray(wp.full(self._num_envs, -1, dtype=wp.int32, device=model.device))
        self._command = ProxyArray(wp.zeros(self._num_envs, dtype=wp.float32, device=model.device))
        self._state = ProxyArray(wp.full(self._num_envs, -1.0, dtype=wp.float32, device=model.device))
        # Solver and environment captures may first encounter different operations.
        for kernel in (make_reset_pads(), make_apply_commands(), make_update_engagement()):
            wp.load_module(module=kernel.module, device=model.device)
        self._manager.register_state_force_callback(self._apply, owner=self)

    def _update_seals(self, state: State, mask: wp.array | None = None) -> None:
        gripper = self._gripper
        wp.launch(
            make_update_engagement(),
            dim=self._num_envs,
            inputs=[
                mask,
                self._enabled.warp,
                self._target_ids.warp,
                self._target_body,
                self._target_shape,
                gripper.gripper_body_id,
                gripper.gripper_xform,
                gripper.pad_xform,
                gripper.pad_world_start,
                state.body_q,
                self._model.shape_transform,
                self._model.shape_scale,
                self._output.pad_anchor_b,
                self._previous.pad_engaged_bs,
                self.cfg.pad_radius,
                _SEAL_GAP,
                _BREAK_DISTANCE,
            ],
            outputs=[
                self._current.pad_engaged_bs,
                self._control.pad_grip_control,
                self._state.warp,
            ],
            device=self._model.device,
        )
        attach_seal(self._model, state, gripper, self._previous, self._output, self._current, self._shape_mesh_id)

    def _apply(self, state: State) -> None:
        self._update_seals(state)
        evaluate_gripper_force(
            self._model,
            state,
            self._gripper,
            self._current,
            self._output,
            self._control,
            self._manager.backend.solver_dt,
        )
        # Copy instead of Python buffer swapping: captured graphs must see the
        # same previous/current pointers on every replay, including odd substeps.
        wp.copy(self._previous.pad_engaged_bs, self._current.pad_engaged_bs)
