# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configurations for OneRobotics A1 robots.

The following configurations are available:

* :obj:`ONEROBOTICS_A1_UNIMANUAL_CFG`: fixed-base 7-DoF right arm.
* :obj:`ONEROBOTICS_A1_BIMANUAL_CFG`: fixed-base 14-DoF bimanual robot and stand.

Set ``ONEROBOTICS_A1_ASSET_DIR`` to the extracted A1 2026 source root containing ``source/``.
These configurations use the gripper-free URDFs and their adjacent meshes.

The robot model assets are copyright 2026 OneRobotics and licensed under
CC BY 4.0. The unimanual source URDF currently identifies the Link7 mass and
inertia as a v1 flange placeholder; those values are retained without
modification. The bimanual CAD export contains zero effort and velocity fields;
the confirmed hardware limits below supersede those source placeholders.
The actuator configuration keeps rated torque as model-facing metadata and
uses the confirmed peak torque as the static solver limit. Peak duration and
thermal derating are intentionally outside this simple saturation model.

References:

* OneRobotics: http://www.onerobot.com/
* Model source: https://github.com/katazen/onerobot_h1/tree/onerobotics-a1-2026-review-v1
* Source archive: https://github.com/katazen/onerobot_h1/releases/tag/onerobotics-a1-2026-review-v1
* Asset license: https://github.com/katazen/onerobot_h1/blob/onerobotics-a1-2026-review-v1/ASSET_LICENSE_STATUS.md
"""

import math
import os

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

_ONEROBOTICS_A1_ASSET_DIR = os.path.expanduser(os.environ.get("ONEROBOTICS_A1_ASSET_DIR", ""))
_ONEROBOTICS_A1_RIGHT_URDF_PATH = "source/h1_reach/h1_reach/assets/urdf/A1_2026/a1_r.urdf"
_ONEROBOTICS_A1_BIMANUAL_URDF_PATH = (
    "source/h1_reach/h1_reach/assets/urdf/A1_2026/bimanual_stand/a1_bimanual_stand.urdf"
)


# OneRobotics hardware values reflected at the arm joints.
_A1_MOTOR_ROTOR_INERTIA = 2.193e-5
_A1_4340_GEAR_RATIO = 48.19
_A1_4310_GEAR_RATIO = 10.0
_A1_4340_ARMATURE = _A1_MOTOR_ROTOR_INERTIA * _A1_4340_GEAR_RATIO**2
_A1_4310_ARMATURE = _A1_MOTOR_ROTOR_INERTIA * _A1_4310_GEAR_RATIO**2
_A1_4340_RATED_EFFORT = 15.0
_A1_4310_RATED_EFFORT = 3.0
_A1_4340_PEAK_EFFORT = 26.859
_A1_4310_PEAK_EFFORT = 5.975
_A1_4340_RATED_SPEED = 25.0 * 2.0 * math.pi / 60.0
_A1_4310_RATED_SPEED = 120.0 * 2.0 * math.pi / 60.0

# Joint 4 uses the smaller 4310 motor but the same gains as joints 1–3.
_A1_HIGH_STIFFNESS = 150.0
_A1_LOW_STIFFNESS = 40.0
_A1_HIGH_DAMPING = 4.0
_A1_LOW_DAMPING = 1.0
_A1_RIGHT_JOINT = ".*joint{}.*"
_A1_BIMANUAL_JOINT = "joint_[rl]{}"


def _a1_actuators(joint_pattern: str) -> dict[str, ImplicitActuatorCfg]:
    """Configure the two motor groups for either URDF's joint naming convention."""
    return {
        "arm_4340": ImplicitActuatorCfg(
            joint_names_expr=[joint_pattern.format("[1-3]")],
            actuator_effort_limit=_A1_4340_RATED_EFFORT,
            joint_effort_limit=_A1_4340_PEAK_EFFORT,
            actuator_velocity_limit=_A1_4340_RATED_SPEED,
            joint_velocity_limit=_A1_4340_RATED_SPEED,
            stiffness=_A1_HIGH_STIFFNESS,
            damping=_A1_HIGH_DAMPING,
            armature=_A1_4340_ARMATURE,
        ),
        "arm_4310": ImplicitActuatorCfg(
            joint_names_expr=[joint_pattern.format("[4-7]")],
            actuator_effort_limit=_A1_4310_RATED_EFFORT,
            joint_effort_limit=_A1_4310_PEAK_EFFORT,
            actuator_velocity_limit=_A1_4310_RATED_SPEED,
            joint_velocity_limit=_A1_4310_RATED_SPEED,
            stiffness={joint_pattern.format(4): _A1_HIGH_STIFFNESS, joint_pattern.format("[5-7]"): _A1_LOW_STIFFNESS},
            damping={joint_pattern.format(4): _A1_HIGH_DAMPING, joint_pattern.format("[5-7]"): _A1_LOW_DAMPING},
            armature=_A1_4310_ARMATURE,
        ),
    }


def _a1_urdf_spawn(asset_path: str, joint_pattern: str, *, merge_fixed_joints: bool = True) -> sim_utils.UrdfFileCfg:
    """Use matching joint drives and self-collisions on both supported physics backends."""
    proximal = joint_pattern.format("[1-4]")
    distal = joint_pattern.format("[5-7]")
    return sim_utils.UrdfFileCfg(
        asset_path=os.path.join(_ONEROBOTICS_A1_ASSET_DIR, asset_path),
        fix_base=True,
        merge_fixed_joints=merge_fixed_joints,
        self_collision=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness={proximal: _A1_HIGH_STIFFNESS, distal: _A1_LOW_STIFFNESS},
                damping={proximal: _A1_HIGH_DAMPING, distal: _A1_LOW_DAMPING},
            )
        ),
        activate_contact_sensors=False,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    )


ONEROBOTICS_A1_UNIMANUAL_CFG = ArticulationCfg(
    spawn=_a1_urdf_spawn(_ONEROBOTICS_A1_RIGHT_URDF_PATH, _A1_RIGHT_JOINT),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            ".*joint1.*": 0.0,
            ".*joint2.*": -0.6,
            ".*joint3.*": 0.0,
            ".*joint4.*": 1.0,
            ".*joint5.*": 0.0,
            ".*joint6.*": 0.5,
            ".*joint7.*": 0.0,
        },
    ),
    actuators=_a1_actuators(_A1_RIGHT_JOINT),
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of the OneRobotics A1 fixed-base right arm."""

ONEROBOTICS_A1_BIMANUAL_CFG = ArticulationCfg(
    # Keep both fixed shoulder mounts: their singular pitch is lost in an RPY round trip during merging.
    spawn=_a1_urdf_spawn(_ONEROBOTICS_A1_BIMANUAL_URDF_PATH, _A1_BIMANUAL_JOINT, merge_fixed_joints=False),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={"joint_[rl][1-7]": 0.0}),
    actuators=_a1_actuators(_A1_BIMANUAL_JOINT),
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of the fixed-base OneRobotics A1 bimanual robot and stand."""
