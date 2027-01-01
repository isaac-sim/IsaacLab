# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint-position reach configuration for the OneRobotics A1 right arm."""

import isaaclab.envs.mdp as mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.core.reach.reach_env_cfg import ReachEnvCfg
from isaaclab_tasks.utils import preset

from isaaclab_assets import ONEROBOTICS_A1_UNIMANUAL_CFG

_A1_JOINT_PATTERNS = [f"joint_r{index}" for index in range(1, 8)]
_A1_END_EFFECTOR_PATTERN = "Link_r7"

# The common Reach table occupies x=[0.05, 0.95], y=[-0.65, 0.65], with its top at z=0.
# The V2.1 base mesh extends 7 mm below Link_r0. Mounting at x=0.1 and
# rotating by pi about +Z keeps both the base and the home-pose arm over the tabletop.
_A1_TABLE_MOUNT_POSITION = (0.1, 0.0, 0.007)
_A1_TABLE_MOUNT_ROTATION = (0.0, 0.0, 1.0, 0.0)


@configclass
class OneRoboticsA1ReachEnvCfg(ReachEnvCfg):
    """Reach task for the fixed-base, 7-DoF OneRobotics A1 right arm.

    Actions are joint-position offsets from the configured home pose, scaled by 0.5 rad.
    The pose command tracks the wrist, with the gripper fixed at zero.
    """

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.robot = replace(
            ONEROBOTICS_A1_UNIMANUAL_CFG,
            prim_path="{ENV_REGEX_NS}/Robot",
            init_state=replace(
                ONEROBOTICS_A1_UNIMANUAL_CFG.init_state,
                pos=_A1_TABLE_MOUNT_POSITION,
                rot=_A1_TABLE_MOUNT_ROTATION,
            ),
        )
        self.scene.robot.spawn.variants = preset(
            default=self.scene.robot.spawn.variants, ovphysx={"Newton": "Disabled", "PhysX": "Enabled"}
        )
        self.sim.visualizer_cfgs.cameras[0].eye = (1.35, -1.25, 0.85)
        self.sim.visualizer_cfgs.cameras[0].lookat = (0.42, 0.0, 0.22)

        # Keep the original Reach control rates: 200 Hz implicit servo and 50 Hz actions.
        self.sim.dt = 1.0 / 200.0
        self.decimation = 4
        self.sim.render_interval = self.decimation

        for term in (self.observations.policy.joint_pos, self.observations.policy.joint_vel):
            term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=_A1_JOINT_PATTERNS, preserve_order=True)

        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = [_A1_END_EFFECTOR_PATTERN]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = [_A1_END_EFFECTOR_PATTERN]
        self.rewards.joint_vel.params["asset_cfg"].joint_names = _A1_JOINT_PATTERNS
        self.rewards.joint_vel.params["asset_cfg"].preserve_order = True

        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=_A1_JOINT_PATTERNS,
            scale=0.5,
            use_default_offset=True,
            preserve_order=True,
        )

        self.commands.ee_pose.body_name = _A1_END_EFFECTOR_PATTERN
        # Targets are expressed in the robot base frame, before the table-mount rotation.
        self.commands.ee_pose.ranges = mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(-0.14, -0.02),
            pos_y=(-0.36, -0.24),
            # The V2.1 shoulder is about 2 cm higher relative to the extracted base.
            pos_z=(0.44, 0.56),
            roll=(-0.99, -0.59),
            pitch=(-0.25, 0.15),
            yaw=(2.48, 2.88),
        )
