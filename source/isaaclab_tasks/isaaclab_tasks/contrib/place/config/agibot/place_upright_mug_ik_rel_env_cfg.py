# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_ov.sim.schemas import PhysxArticulationCfg

from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.utils import configclass

from .place_upright_mug_env_cfg import AgibotPlaceUprightMugEnvCfg


@configclass
class IKRelAgibotPlaceUprightMugEnvCfg(AgibotPlaceUprightMugEnvCfg):
    """Place the mug upright with left-arm relative differential IK."""

    def __post_init__(self) -> None:
        super().__post_init__()

        # Relative IK reuses the measured pose, so gravity would accumulate drift at rest.
        self.scene.robot.spawn.rigid_props.disable_gravity = True
        self.scene.robot.soft_joint_pos_limit_factor = 0.99
        self.scene.robot.actuators["left_arm"].stiffness = 20000.0
        self.scene.robot.actuators["left_arm"].damping = 600.0
        # These solver and closure settings were tuned for the stiffer IK drives.
        # Keep the original RMPFlow gains and grasp unchanged.
        for props in self.scene.robot.spawn.articulation_props:
            if isinstance(props, PhysxArticulationCfg):
                props.solver_position_iteration_count = 64
                props.solver_velocity_iteration_count = 4

        # Leave room for the cylinder while keeping both pads in contact.
        self.actions.gripper_action.close_command_expr = dict.fromkeys(self.actions.gripper_action.joint_names, 0.48)
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["left_arm_joint.*"],
            body_name="gripper_center",
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                rot=self.scene.ee_frame.target_frames[0].offset.rot,
            ),
            clip={"pos_.*": (-0.018, 0.018)},
            clip_to_soft_joint_limits=True,
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=True,
                ik_method="adaptive_dls",
                # Centering keeps turning the wrist after input stops near a limit.
                joint_limit_avoidance_gain=0.0,
            ),
        )
