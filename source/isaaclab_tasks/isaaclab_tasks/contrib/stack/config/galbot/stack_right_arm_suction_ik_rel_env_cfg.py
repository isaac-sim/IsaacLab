# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Galbot right-arm suction cube stacking on Newton with differential IK."""

from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg, NewtonArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, SurfaceGripperCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.devices.device_base import DevicesCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.devices.spacemouse import Se3SpaceMouseCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg, SurfaceGripperBinaryActionCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.contrib.stack.stack_env_cfg import PhysicsCfg

from .stack_joint_pos_env_cfg import GalbotLeftArmCubeStackEnvCfg


def _cube_spawn_cfg(color: tuple[float, float, float]) -> sim_utils.CuboidCfg:
    """Return the spawn config of a 4.7 cm, 20 g stacking cube."""
    return sim_utils.CuboidCfg(
        size=(0.047, 0.047, 0.047),
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
        mass_props=sim_utils.MassCfg(mass=0.02),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        physics_material=sim_utils.RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
    )


@configclass
class IKRelGalbotRightArmSuctionCubeStackEnvCfg(GalbotLeftArmCubeStackEnvCfg):
    """Galbot right-arm suction cube stacking with relative end-effector pose commands on Newton."""

    def __post_init__(self):
        super().__post_init__()
        # The surface gripper runs on Newton.
        physics = PhysicsCfg().newton_mjwarp
        self.sim.physics = replace(physics, num_substeps=4, solver_cfg=replace(physics.solver_cfg, ls_iterations=50))

        # PhysX disables gravity on Galbot's bodies, and its Gain Tuner authors 1e15 stiffness on several joints,
        # which swamps float32 implicit integration in MuJoCo Warp. Use gravity compensation, finite PD gains, and
        # rotor armature so the lightweight wrist joints track differential IK smoothly.
        actuators = self.scene.robot.actuators
        self.scene.robot = replace(
            self.scene.robot,
            body_ordering=None,
            # Keep the far edge of the randomized workspace reachable with the cup facing down.
            init_state=replace(self.scene.robot.init_state, pos=(-0.54, 0.0, -0.8)),
            spawn=replace(
                self.scene.robot.spawn,
                rigid_props=[self.scene.robot.spawn.rigid_props, MujocoRigidBodyCfg(gravcomp=1.0)],
                articulation_props=NewtonArticulationCfg(self_collision_enabled=False),
            ),
            actuators={
                "head": replace(actuators["head"], stiffness=400.0, damping=40.0, armature=0.05),
                "leg": replace(actuators["leg"], stiffness=2000.0, damping=200.0, armature=0.1),
                "left_arm": replace(actuators["left_arm"], stiffness=400.0, damping=40.0, armature=0.05),
                "right_arm": replace(
                    actuators["right_arm"], stiffness=800.0, damping=80.0, joint_effort_limit=100.0, armature=0.05
                ),
                "left_gripper": replace(actuators["left_gripper"], stiffness=200.0, damping=20.0, armature=0.01),
            },
        )

        # Move cube randomization to the area below the right arm (invert y-axis).
        left, right = self.events.randomize_cube_positions.params["pose_range"]["y"]
        self.events.randomize_cube_positions.params["pose_range"]["y"] = (-right, -left)

        # Set plain box cubes: Newton fits the block USDs' bounding-cube colliders as rotated boxes.
        self.scene.cube_1 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Cube_1",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.4, 0.0, 0.0203], rot=[0, 0, 0, 1]),
            spawn=_cube_spawn_cfg((0.0, 0.0, 1.0)),
        )
        self.scene.cube_2 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Cube_2",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.55, 0.05, 0.0203], rot=[0, 0, 0, 1]),
            spawn=_cube_spawn_cfg((1.0, 0.0, 0.0)),
        )
        self.scene.cube_3 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Cube_3",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.60, -0.1, 0.0203], rot=[0, 0, 0, 1]),
            spawn=_cube_spawn_cfg((0.0, 1.0, 0.0)),
        )

        # Drive the right arm with relative end-effector pose commands through differential IK.
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["right_arm_joint.*"],
            body_name="right_suction_cup_tcp_link",
            controller=DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=True, ik_method="adaptive_dls", joint_limit_avoidance_gain=0.01
            ),
            scale=1.0,
            joint_limit_margin=0.012,
        )

        # Set surface gripper from the robot USD's IsaacSurfaceGripper prim.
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

        # Relative commands come from the keyboard or SpaceMouse instead of the XR pipeline.
        self.isaac_teleop = None
        self.teleop_devices = DevicesCfg(
            devices={
                "keyboard": Se3KeyboardCfg(pos_sensitivity=0.05, rot_sensitivity=0.05, sim_device=self.sim.device),
                "spacemouse": Se3SpaceMouseCfg(pos_sensitivity=0.05, rot_sensitivity=0.05, sim_device=self.sim.device),
            }
        )

        self.sim.dt = 1 / 60
        self.sim.render_interval = 6
        self.decimation = 3
        self.episode_length_s = 30.0
