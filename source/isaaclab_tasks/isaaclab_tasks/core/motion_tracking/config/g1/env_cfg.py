# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Adapted from HybridRobotics/whole_body_tracking (MIT).
# See docs/licenses/dependencies/motion-tracking-license.txt.

"""G1 action scale and tracked links."""

from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from isaaclab_assets import G1_29DOF_BEYONDMIMIC_CFG

from ...motion_tracking_env_cfg import ActionsCfg, CommandsCfg, MotionTrackingEnvCfg, MotionTrackingSceneCfg

G1_ACTION_SCALE = {}
for actuator in G1_29DOF_BEYONDMIMIC_CFG.actuators.values():
    for name in actuator.joint_names_expr:
        effort = (
            actuator.joint_effort_limit[name]
            if isinstance(actuator.joint_effort_limit, dict)
            else actuator.joint_effort_limit
        )
        stiffness = actuator.stiffness[name] if isinstance(actuator.stiffness, dict) else actuator.stiffness
        G1_ACTION_SCALE[name] = 0.25 * effort / stiffness


_COLLIDING_BODIES = "(pelvis|torso_link|.*_knee_link|.*_ankle_roll_link|.*_wrist_yaw_link)"


@configclass
class G1SceneCfg(MotionTrackingSceneCfg):
    """Flat scene with the official 29-DOF G1 asset without hands."""

    robot = replace(G1_29DOF_BEYONDMIMIC_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    # sense only the bodies with colliders: the others never report a contact
    self_collision = replace(
        MotionTrackingSceneCfg().self_collision,
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{_COLLIDING_BODIES}",
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Robot/{_COLLIDING_BODIES}"],
    )


@configclass
class G1ActionsCfg(ActionsCfg):
    """Joint position targets scaled by the G1 motor gains and effort limits."""

    joint_pos = replace(ActionsCfg().joint_pos, scale=G1_ACTION_SCALE)


@configclass
class G1CommandsCfg(CommandsCfg):
    """G1 reference motion and tracked bodies."""

    motion = replace(
        CommandsCfg().motion,
        anchor_body_name="torso_link",
        body_names=[
            "pelvis",
            "left_hip_roll_link",
            "left_knee_link",
            "left_ankle_roll_link",
            "right_hip_roll_link",
            "right_knee_link",
            "right_ankle_roll_link",
            "torso_link",
            "left_shoulder_roll_link",
            "left_elbow_link",
            "left_wrist_yaw_link",
            "right_shoulder_roll_link",
            "right_elbow_link",
            "right_wrist_yaw_link",
        ],
        motion_file=f"{ISAACLAB_NUCLEUS_DIR}/Motions/G1/v1/g1_jump_and_turn.npz",
    )


@configclass
class G1MotionTrackingEnvCfg(MotionTrackingEnvCfg):
    """Track a named 29-DOF G1 reference using the official asset without hands."""

    scene: G1SceneCfg = G1SceneCfg(num_envs=4096, env_spacing=2.5)
    actions: G1ActionsCfg = G1ActionsCfg()
    commands: G1CommandsCfg = G1CommandsCfg()
