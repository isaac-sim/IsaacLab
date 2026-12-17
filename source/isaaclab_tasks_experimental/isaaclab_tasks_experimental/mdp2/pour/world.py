# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-world contact geometry for the coupled Newton solvers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import newton
import warp as wp

from .geometry import MPM_COLLIDER_MARGIN, TARGET_CUP_GEOMETRY

if TYPE_CHECKING:
    from .config.franka.franka_env_cfg import FrankaPourEnvCfg

# The SeattleLab tabletop collision cube ends 3 mm below the task's z=0 support plane.
_SEATTLELAB_TABLETOP_COLLISION_INSET = 0.003

# Newton exposes force-space shape gains through the numeric ``mujoco:solref_mode``
# builder attribute but does not currently publish the corresponding enum.
_MJWARP_SOLREF_MODE_FORCE_SPACE = 0
_SOURCE_CUP_PARTICLE_FRICTION = 0.9


def _set_mjwarp_force_space_solref_mode(builder: newton.ModelBuilder, shape_id: int) -> None:
    """Configure one task-owned MJWarp shape to use Newton force-space gains."""
    solref_mode = builder.custom_attributes.get("mujoco:solref_mode")
    if solref_mode is None:
        raise RuntimeError("MJWarp did not register its per-shape mujoco:solref_mode attribute.")
    if solref_mode.values is None:
        solref_mode.values = {}
    if not isinstance(solref_mode.values, dict):
        raise RuntimeError("MJWarp's per-shape mujoco:solref_mode storage must be sparse.")
    solref_mode.values[shape_id] = _MJWARP_SOLREF_MODE_FORCE_SPACE


class PourWorldBuilder:
    """Configure Newton collision geometry for each newly imported pouring world."""

    def __init__(self, cfg: FrankaPourEnvCfg):
        self.cfg = cfg
        self._grasp_contact_mu = float(cfg.scene.source_cup.spawn.physics_material.static_friction)
        self._target_cup_friction = float(cfg.scene.target_cup.spawn.physics_material.static_friction)

    def __call__(self, builder, env_id: int, position, quaternion) -> None:
        """Add only solver-specific collision representations to one imported scene world."""
        builder.particle_max_velocity = self.cfg.particle_max_velocity
        env_root = self.cfg.scene.clone_cfg.clone_template.format(env_id)
        body_ids = self._current_world_range(builder, "body", env_id)
        shape_ids = self._current_world_range(builder, "shape", env_id)
        self._configure_robot_colliders(builder, body_ids, shape_ids)

        def cup_shape(body: int, suffix: str) -> int:
            matches = [
                i for i in shape_ids if builder.shape_body[i] == body and builder.shape_label[i].endswith(suffix)
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected one shape ending in {suffix!r} on body {body} in Newton world {env_id}, found {matches}."
                )
            return matches[0]

        source_body = self._find_world_body(builder, body_ids, env_id, "SourceCup")
        target_body = self._find_world_body(builder, body_ids, env_id, "TargetCup")
        self._add_kinematic_rigid_object_articulation(builder, target_body)
        self._configure_grasp_proxy(builder, cup_shape(source_body, "/SourceCup/geometry/grasp_proxy"))
        source_bowl = cup_shape(source_body, "/SourceCup/geometry/bowl")
        target_bowl = cup_shape(target_body, "/TargetCup/geometry/bowl")
        self._configure_particle_collider(builder, source_bowl, friction=_SOURCE_CUP_PARTICLE_FRICTION)
        self._configure_particle_collider(builder, target_bowl, friction=self._target_cup_friction)
        target_rigid_collider = cup_shape(target_body, "/TargetCup/geometry/rigid_collider")
        self._set_shape_roles(builder, target_rigid_collider, rigid=False, particles=False, visible=False)
        target_half_x, target_half_y, target_half_z = TARGET_CUP_GEOMETRY.outer_half_extents
        target_rigid_box = builder.add_shape_box(
            body=target_body,
            xform=wp.transform(wp.vec3(0.0, 0.0, target_half_z), wp.quat_identity()),
            hx=target_half_x,
            hy=target_half_y,
            hz=target_half_z,
            label=f"{env_root}/TargetCup/geometry/rigid_box",
        )
        self._configure_rigid_collider(builder, target_rigid_box, friction=self._target_cup_friction)
        table_colliders = [
            shape_id
            for shape_id in shape_ids
            if str(builder.shape_label[shape_id]).endswith("/Table/Collisions/Cube")
            and int(builder.shape_flags[shape_id]) & int(newton.ShapeFlags.COLLIDE_SHAPES)
        ]
        if len(table_colliders) != 1:
            labels = [str(builder.shape_label[shape_id]) for shape_id in table_colliders]
            raise RuntimeError(
                f"Expected exactly one rigid SeattleLab tabletop collider in Newton world {env_id}, "
                f"found ids={table_colliders}, labels={labels}."
            )
        table_collider = table_colliders[0]
        table_xform = builder.shape_transform[table_collider]
        table_position = wp.transform_get_translation(table_xform)
        builder.shape_transform[table_collider] = wp.transform(
            wp.vec3(
                table_position[0],
                table_position[1],
                table_position[2] + _SEATTLELAB_TABLETOP_COLLISION_INSET,
            ),
            wp.transform_get_rotation(table_xform),
        )
        builder.shape_margin[table_collider] = 0.0
        self._set_contact_gains(builder, table_collider)
        _set_mjwarp_force_space_solref_mode(builder, table_collider)

        world_xform = wp.transform(
            wp.vec3(float(position[0]), float(position[1]), self.cfg.scene.plane.init_state.pos[2]),
            wp.quat_identity(),
        )
        spill_floor = builder.add_body(
            xform=world_xform,
            mass=0.0,
            inertia=wp.mat33(),
            is_kinematic=True,
            lock_inertia=True,
            label=f"{env_root}/SpillFloor",
        )
        spill_shape = builder.add_shape_plane(
            body=spill_floor,
            xform=wp.transform_identity(),
            width=0.0,
            length=0.0,
            cfg=newton.ModelBuilder.ShapeConfig(
                mu=0.8,
                margin=MPM_COLLIDER_MARGIN,
                has_shape_collision=False,
                has_particle_collision=True,
            ),
            color=(0.3, 0.3, 0.3),
            label=f"{env_root}/SpillFloor/Collision",
        )
        self._set_shape_roles(builder, spill_shape, rigid=False, particles=True, visible=False)

    @staticmethod
    def _current_world_range(builder, prefix: str, env_id: int) -> range:
        """Return the contiguous tail added for the currently open Newton world."""
        worlds = getattr(builder, f"{prefix}_world", None)
        if worlds is None:
            raise RuntimeError(f"Newton builder does not expose {prefix}_world assignments.")
        stop = len(worlds)
        start = stop
        while start > 0 and int(worlds[start - 1]) == env_id:
            start -= 1
        if start == stop:
            raise RuntimeError(f"Newton builder contains no {prefix} entries for open world {env_id}.")
        return range(start, stop)

    @staticmethod
    def _find_world_body(builder, body_ids: range, env_id: int, body_name: str) -> int:
        """Resolve exactly one imported body by Newton world and exact final path component."""
        matches = [body_id for body_id in body_ids if str(builder.body_label[body_id]).rsplit("/", 1)[-1] == body_name]
        if len(matches) != 1:
            labels = [str(builder.body_label[index]) for index in matches]
            raise RuntimeError(
                f"Expected exactly one {body_name!r} body in Newton world {env_id}, "
                f"found ids={matches}, labels={labels}."
            )
        return matches[0]

    @staticmethod
    def _add_kinematic_rigid_object_articulation(builder, body_id: int) -> None:
        """Expose an imported kinematic body through Newton's articulation-based rigid view."""
        body_label = str(builder.body_label[body_id])
        child_joints = [joint_id for _, joint_id in builder.joint_parents.get(body_id, ())]
        if not child_joints:
            joint_id = builder.add_joint_free(child=body_id, label=f"{body_label}/FreeJoint")
            builder.add_articulation([joint_id], label=body_label)
        elif len(child_joints) == 1:
            joint_id = child_joints[0]
            articulation_id = int(builder.joint_articulation[joint_id])
            if articulation_id < 0 or str(builder.articulation_label[articulation_id]) != body_label:
                raise RuntimeError(
                    f"Kinematic rigid body {body_label!r} has an unexpected joint/articulation association."
                )
        else:
            raise RuntimeError(
                f"Kinematic rigid body {body_label!r} must have at most one root joint, found {child_joints}."
            )

        builder.body_flags[body_id] = int(newton.BodyFlags.KINEMATIC)
        builder.body_mass[body_id] = 0.0
        builder.body_inv_mass[body_id] = 0.0
        builder.body_inertia[body_id] = wp.mat33()
        builder.body_inv_inertia[body_id] = wp.mat33()

    def _configure_grasp_proxy(self, builder, shape_id: int) -> None:
        """Keep the imported grasp proxy rigid-only, invisible, and contact-tuned."""
        self._set_shape_roles(builder, shape_id, rigid=True, particles=False, visible=False)
        # The source cup starts in physical contact with the aligned tabletop. A contact margin
        # here would make its resting support margin-only and destabilize the contact manifold.
        builder.shape_margin[shape_id] = 0.0
        self._set_contact_gains(builder, shape_id, self._grasp_contact_mu)
        _set_mjwarp_force_space_solref_mode(builder, shape_id)

    def _set_contact_gains(self, builder, shape_id: int, friction: float | None = None) -> None:
        builder.shape_material_ke[shape_id] = self.cfg.grasp_contact_ke
        builder.shape_material_kd[shape_id] = self.cfg.grasp_contact_kd
        if friction is not None:
            builder.shape_material_kf[shape_id] = self.cfg.grasp_contact_kf
            builder.shape_material_mu[shape_id] = friction

    def _configure_particle_collider(self, builder, shape_id: int, *, friction: float) -> None:
        """Configure an authored visible bowl mesh as a particle-only collider."""
        self._set_shape_roles(builder, shape_id, rigid=False, particles=True, visible=True)
        builder.shape_margin[shape_id] = MPM_COLLIDER_MARGIN
        builder.shape_material_mu[shape_id] = friction

    def _configure_rigid_collider(self, builder, shape_id: int, *, friction: float) -> None:
        """Configure the analytic receiver proxy as an invisible rigid-only collider."""
        self._set_shape_roles(builder, shape_id, rigid=True, particles=False, visible=False)
        builder.shape_margin[shape_id] = self.cfg.collider_margin
        self._set_contact_gains(builder, shape_id, friction)

    @staticmethod
    def _set_shape_roles(builder, shape_id: int, *, rigid: bool, particles: bool, visible: bool) -> None:
        flags = int(builder.shape_flags[shape_id])
        assignments = (
            (newton.ShapeFlags.COLLIDE_SHAPES, rigid),
            (newton.ShapeFlags.COLLIDE_PARTICLES, particles),
            (newton.ShapeFlags.VISIBLE, visible),
        )
        for flag, enabled in assignments:
            if enabled:
                flags |= int(flag)
            else:
                flags &= ~int(flag)
        builder.shape_flags[shape_id] = flags

    def _configure_robot_colliders(self, builder, body_ids: range, shape_ids: range) -> None:
        """Disable particle contact on the robot and tune finger contact without changing its MJWarp solref mode."""
        collide_particles = int(newton.ShapeFlags.COLLIDE_PARTICLES)
        for shape_id in shape_ids:
            body_id = int(builder.shape_body[shape_id])
            if body_id not in body_ids:
                continue
            body_label = str(builder.body_label[body_id])
            if "/Robot/" in body_label or body_label.endswith("/Robot"):
                builder.shape_flags[shape_id] &= ~collide_particles

            if body_label.endswith(("/panda_leftfinger", "/panda_rightfinger")):
                self._set_contact_gains(builder, shape_id, self._grasp_contact_mu)
