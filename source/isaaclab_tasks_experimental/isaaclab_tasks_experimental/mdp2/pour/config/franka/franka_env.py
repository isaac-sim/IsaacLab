# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka pouring environment, which configures Newton collision geometry for each imported world."""

from __future__ import annotations

import warp as wp
from isaaclab_experimental.envs import MDP2RLEnv
from isaaclab_newton.cloner import newton_builder_world_hook
from newton import BodyFlags, ModelBuilder, ShapeFlags

from ...mdp import MPM_COLLIDER_MARGIN, TARGET_CUP_GEOMETRY
from .franka_env_cfg import FrankaPourEnvCfg

# Keep unrelated Newton flags (e.g. sites) when assigning a contact role.
_CONTACT_FLAGS = ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES | ShapeFlags.VISIBLE


def _world_range(worlds: list[int], env_id: int) -> range:
    """Newton appends one world at a time. Visit only its contiguous tail during replication."""
    start = len(worlds)
    while start and worlds[start - 1] == env_id:
        start -= 1
    return range(start, len(worlds))


def _make_kinematic(builder: ModelBuilder, body: int) -> None:
    """Give the fixed receiver a rigid-object view and clear the imported mesh inertia."""
    label = builder.body_label[body]
    parents = builder.joint_parents.get(body, ())
    if not parents:
        joint = builder.add_joint_free(child=body, label=f"{label}/FreeJoint")
        builder.add_articulation([joint], label=label)
    else:
        articulation = builder.joint_articulation[parents[0][1]]
        if len(parents) != 1 or articulation < 0 or builder.articulation_label[articulation] != label:
            raise RuntimeError(f"Expected a single root joint and articulation for {label}.")
    builder.body_flags[body] = int(BodyFlags.KINEMATIC)
    builder.body_mass[body] = builder.body_inv_mass[body] = 0.0
    builder.body_inertia[body] = wp.mat33()
    builder.body_inv_inertia[body] = wp.mat33()


class PourWorldBuilder:
    """Configure Newton collision geometry for each newly imported pouring world."""

    def __init__(self, cfg: FrankaPourEnvCfg):
        self.cfg = cfg
        self._grasp_friction = float(cfg.scene.source_cup.spawn.physics_material.static_friction)
        self._target_friction = float(cfg.scene.target_cup.spawn.physics_material.static_friction)

    def __call__(self, builder: ModelBuilder, env_id: int, position, quaternion) -> None:
        """Assign contact roles to imported shapes and add Newton-only proxies."""
        builder.particle_max_velocity = self.cfg.particle_max_velocity
        root = self.cfg.scene.clone_cfg.clone_template.format(env_id)
        bodies = _world_range(builder.body_world, env_id)
        shapes = _world_range(builder.shape_world, env_id)

        def shape(path: str, role: int | None = None) -> int:
            label = f"{root}/{path}"
            matches = [i for i in shapes if builder.shape_label[i] == label]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one Newton shape at {label}, found {len(matches)}.")
            index = matches[0]
            if role is not None:
                builder.shape_flags[index] = (builder.shape_flags[index] & ~_CONTACT_FLAGS) | role
            return index

        for index in shapes:
            body = builder.shape_body[index]
            if body not in bodies:
                continue
            label = builder.body_label[body]
            if "/Robot/" in label or label.endswith("/Robot"):
                builder.shape_flags[index] &= ~ShapeFlags.COLLIDE_PARTICLES
            if label.endswith(("/panda_leftfinger", "/panda_rightfinger")):
                self._contact(builder, index, self._grasp_friction)

        # Both hollow bowls interact with particles. Only their rigid proxies interact with the robot.
        source = shape("SourceCup/geometry/bowl", ShapeFlags.VISIBLE | ShapeFlags.COLLIDE_PARTICLES)
        target = shape("TargetCup/geometry/bowl", ShapeFlags.VISIBLE | ShapeFlags.COLLIDE_PARTICLES)
        grasp = shape("SourceCup/geometry/grasp_proxy", ShapeFlags.COLLIDE_SHAPES)
        receiver = shape("TargetCup/geometry/rigid_collider", 0)
        for bowl, proxy, name in ((source, grasp, "SourceCup"), (target, receiver, "TargetCup")):
            body = builder.shape_body[bowl]
            if body not in bodies or builder.shape_body[proxy] != body or builder.body_label[body] != f"{root}/{name}":
                raise RuntimeError(f"Expected the bowl and rigid proxy on {root}/{name}.")
            builder.shape_margin[bowl] = MPM_COLLIDER_MARGIN
        builder.shape_material_mu[source] = 0.9
        builder.shape_material_mu[target] = self._target_friction

        target_body = builder.shape_body[target]
        _make_kinematic(builder, target_body)
        x, y, z = TARGET_CUP_GEOMETRY.outer_half_extents
        box = builder.add_shape_box(
            body=target_body,
            xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()),
            hx=x,
            hy=y,
            hz=z,
            cfg=ModelBuilder.ShapeConfig(
                margin=self.cfg.collider_margin, has_particle_collision=False, is_visible=False
            ),
            label=f"{root}/TargetCup/geometry/rigid_box",
        )
        self._contact(builder, box, self._target_friction)
        self._support(builder, shape("Table/Collisions/Cube"), grasp)
        self._spill_floor(builder, root, position)

    def _contact(self, builder: ModelBuilder, shape: int, friction: float | None = None) -> None:
        builder.shape_material_ke[shape] = self.cfg.grasp_contact_ke
        builder.shape_material_kd[shape] = self.cfg.grasp_contact_kd
        if friction is not None:
            builder.shape_material_kf[shape] = self.cfg.grasp_contact_kf
            builder.shape_material_mu[shape] = friction

    def _support(self, builder: ModelBuilder, table: int, grasp: int) -> None:
        """Align the SeattleLab tabletop and cup at z=0 with physical contact and no support margin."""
        if not builder.shape_flags[table] & ShapeFlags.COLLIDE_SHAPES:
            raise RuntimeError("The tabletop must have rigid collision enabled.")
        # The authored collision cube stops 3 mm below the visible surface.
        pose = builder.shape_transform[table]
        position = wp.transform_get_translation(pose)
        builder.shape_transform[table] = wp.transform(
            wp.vec3(position[0], position[1], position[2] + 0.003), wp.transform_get_rotation(pose)
        )
        self._contact(builder, table)
        self._contact(builder, grasp, self._grasp_friction)
        mode = builder.custom_attributes.get("mujoco:solref_mode")
        if mode is None or (mode.values is not None and not isinstance(mode.values, dict)):
            raise RuntimeError("Expected MJWarp to register a sparse per-shape mujoco:solref_mode attribute.")
        if mode.values is None:
            mode.values = {}
        for index in (grasp, table):
            builder.shape_margin[index] = 0.0
            # Newton's MJWarp adapter uses 0 for force-space gains and exposes no public enum.
            mode.values[index] = 0

    def _spill_floor(self, builder: ModelBuilder, root: str, position) -> None:
        """Keep spilled particles in the world below the table."""
        origin = wp.vec3(float(position[0]), float(position[1]), self.cfg.scene.plane.init_state.pos[2])
        floor = builder.add_body(
            xform=wp.transform(origin, wp.quat_identity()),
            is_kinematic=True,
            lock_inertia=True,
            label=f"{root}/SpillFloor",
        )
        builder.add_shape_plane(
            body=floor,
            xform=wp.transform_identity(),
            width=0.0,
            length=0.0,
            cfg=ModelBuilder.ShapeConfig(
                mu=0.8, margin=MPM_COLLIDER_MARGIN, has_shape_collision=False, is_visible=False
            ),
            color=(0.3, 0.3, 0.3),
            label=f"{root}/SpillFloor/Collision",
        )


class FrankaPourEnv(MDP2RLEnv):
    """Franka pouring with proxy-coupled cups and granular media."""

    cfg: FrankaPourEnvCfg

    def _after_evaluate(self) -> None:
        """Keep failed episodes finite for the learner after evaluating the original state."""
        super()._after_evaluate()
        if self.final_observations:
            for buffer in self.transition.final_observations.values():
                buffer.torch.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

    def _init_sim(self) -> None:
        fraction = self.cfg.task.commands.target.params["fraction"]
        if not 0.0 < fraction <= 1.0:
            raise ValueError("The target delivery fraction must be in (0, 1].")
        # The particle lattice is cup-local. Apply pose overrides before Newton spawns it.
        cup = self.cfg.scene.source_cup.init_state
        media = self.cfg.scene.media.init_state
        media.pos, media.rot = cup.pos, cup.rot
        with newton_builder_world_hook(PourWorldBuilder(self.cfg)):
            super()._init_sim()
