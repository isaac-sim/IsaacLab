# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Galbot right-arm suction cube stacking on Newton with differential IK."""

import isaaclab.sim as sim_utils
from isaaclab.assets import SurfaceGripperCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg, SurfaceGripperBinaryActionCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.galbot import GALBOT_ONE_CHARLIE_NEWTON_CFG

from ...stack_env_cfg import PhysicsCfg
from .stack_ik_rel_env_cfg import configure_relative_teleop
from .stack_joint_pos_env_cfg import GalbotLeftArmCubeStackEnvCfg


@configclass
class IKRelGalbotRightArmSuctionCubeStackEnvCfg(GalbotLeftArmCubeStackEnvCfg):
    """Galbot right-arm suction cube stacking with relative end-effector pose commands on Newton."""

    def __post_init__(self) -> None:
        super().__post_init__()
        physics = PhysicsCfg().newton_mjwarp
        self.sim.physics = replace(physics, num_substeps=4, solver_cfg=replace(physics.solver_cfg, ls_iterations=50))

        configure_relative_teleop(self)
        self.scene.robot = replace(
            GALBOT_ONE_CHARLIE_NEWTON_CFG,
            prim_path=self.scene.robot.prim_path,
            # Keep the far edge of the randomized workspace reachable with the cup facing down.
            init_state=replace(GALBOT_ONE_CHARLIE_NEWTON_CFG.init_state, pos=(-0.54, 0.0, -0.8)),
        )

        # Move cube randomization to the area below the right arm (invert y-axis).
        left, right = self.events.randomize_cube_positions.params["pose_range"]["y"]
        self.events.randomize_cube_positions.params["pose_range"]["y"] = (-right, -left)

        # Newton fits the original USD colliders as rotated boxes, so use axis-aligned cubes.
        cube = sim_utils.CuboidCfg(
            size=(0.047, 0.047, 0.047),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=0.02),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=sim_utils.RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
        )
        self.scene.cube_1 = replace(self.scene.cube_1, spawn=cube)
        self.scene.cube_2 = replace(
            self.scene.cube_2,
            spawn=replace(cube, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0))),
        )
        self.scene.cube_3 = replace(
            self.scene.cube_3,
            spawn=replace(cube, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0))),
        )

        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["right_arm_joint.*"],
            body_name="right_suction_cup_tcp_link",
            controller=DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=True, ik_method="adaptive_dls", joint_limit_avoidance_gain=0.01
            ),
            clip={"pos_.*": (-0.018, 0.018)},
            clip_to_soft_joint_limits=True,
        )

        self.scene.surface_gripper = SurfaceGripperCfg(
            prim_path="{ENV_REGEX_NS}/Robot/right_suction_cup_tcp_link/SurfaceGripper",
            target_prim_path="{ENV_REGEX_NS}/Cube_.*",
        )
        self.actions.gripper_action = SurfaceGripperBinaryActionCfg(
            asset_name="surface_gripper",
            open_command=-1.0,
            close_command=1.0,
        )

        self.scene.ee_frame.target_frames[0].prim_path = "{ENV_REGEX_NS}/Robot/right_suction_cup_tcp_link"
