# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_ov.sim.schemas import PhysxArticulationCfg

from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.utils import replace

from .place_upright_mug_env_cfg import AgibotPlaceUprightMugEnvCfg


class IKRelAgibotPlaceUprightMugEnvCfg(AgibotPlaceUprightMugEnvCfg):
    """Place the mug upright with left-arm relative differential IK."""

    def __post_init__(self) -> None:
        super().__post_init__()

        # Dampen the reaching arm and resolve the finger linkages under load during the wrist turn.
        robot = self.scene.robot
        self.scene.robot = replace(
            robot,
            soft_joint_pos_limit_factor=0.99,
            actuators={
                **robot.actuators,
                "left_arm": replace(robot.actuators["left_arm"], stiffness=20000.0, damping=600.0),
            },
            spawn=replace(
                robot.spawn,
                articulation_props=[
                    replace(props, solver_position_iteration_count=48, solver_velocity_iteration_count=4)
                    if isinstance(props, PhysxArticulationCfg)
                    else props
                    for props in robot.spawn.articulation_props
                ],
            ),
        )

        # Leave room for the cylinder while keeping both pads in contact.
        self.actions.gripper_action.close_command_expr = {"left_hand_joint1": 0.48, "left_.*_Support_Joint": 0.48}
        self.use_relative_mode = True
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["left_arm_joint.*"],
            body_name="gripper_center",
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                rot=self.scene.ee_frame.target_frames[0].offset.rot,
            ),
            clip_to_soft_joint_limits=True,
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=True,
                ik_method="adaptive_dls",
                joint_limit_avoidance_gain=0.08,
            ),
        )
