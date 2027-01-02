# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of OpenArm robots.

The following configurations are available:

* :obj:`OPENARM_BI_CFG`: OpenArm robot with two arms.
* :obj:`OPENARM_BI_HIGH_PD_CFG`: OpenArm robot with two arms and stiffer PD control.
* :obj:`OPENARM_UNI_CFG`: OpenArm robot with one arm.
* :obj:`OPENARM_UNI_HIGH_PD_CFG`: OpenArm robot with one arm and stiffer PD control.
* :obj:`OPENARM_UNI_TCP_CFG`: OpenArm robot with one arm and a tool center point body.

References:
OpenArm repositories:
* https://github.com/enactic/openarm
* https://github.com/enactic/openarm_isaac_lab

Motor spec sheets:
* Joint 1–2 (DM-J8009P-2EC):
    https://cdn.shopify.com/s/files/1/0673/6848/5000/files/DM-J8009P-2EC_User_Manual.pdf?v=1755481750
* Joint 3–4 (DM-J4340P-2EC / DM-J4340-2EC):
    https://cdn.shopify.com/s/files/1/0673/6848/5000/files/DM-J4340-2EC_User_Manual.pdf?v=1756883905
* Joint 5–8 (DM-J4310-2EC V1.1):
    https://files.seeedstudio.com/products/Damiao/DM-J4310-en.pdf
"""

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import clone
from isaaclab.utils.assets import ISAACLAB_CONSOLIDATED_ASSET_DIR

OPENARM_BI_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/OpenArm/openarm_bimanual/openarm_bimanual.usda",
        variants={"PhysX": "Enabled"},  # couples the two fingers of each gripper, on Newton too
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "openarm_left_joint.*": 0.0,
            "openarm_right_joint.*": 0.0,
            "openarm_left_finger_joint.*": 0.0,
            "openarm_right_finger_joint.*": 0.0,
        },
    ),
    # spec sheet for reference
    # DM-J8009P-2EC (Joint 1, 2):
    # https://cdn.shopify.com/s/files/1/0673/6848/5000/files/DM-J8009P-2EC_User_Manual.pdf?v=1755481750
    # DM-J4340P-2EC, DM-J4340-2EC (Joint 3, 4):
    # https://cdn.shopify.com/s/files/1/0673/6848/5000/files/DM-J4340-2EC_User_Manual.pdf?v=1756883905
    # DM-J4310-2EC V1.1 (Joint 5, 6, 7, 8):
    # https://files.seeedstudio.com/products/Damiao/DM-J4310-en.pdf
    actuators={
        "openarm_arm": ImplicitActuatorCfg(
            joint_names_expr=[
                "openarm_left_joint[1-7]",
                "openarm_right_joint[1-7]",
            ],
            joint_velocity_limit={
                "openarm_left_joint[1-2]": 2.175,
                "openarm_right_joint[1-2]": 2.175,
                "openarm_left_joint[3-4]": 2.175,
                "openarm_right_joint[3-4]": 2.175,
                "openarm_left_joint[5-7]": 2.61,
                "openarm_right_joint[5-7]": 2.61,
            },
            joint_effort_limit={
                "openarm_left_joint[1-2]": 40.0,
                "openarm_right_joint[1-2]": 40.0,
                "openarm_left_joint[3-4]": 27.0,
                "openarm_right_joint[3-4]": 27.0,
                "openarm_left_joint[5-7]": 7.0,
                "openarm_right_joint[5-7]": 7.0,
            },
            stiffness=80.0,
            damping=4.0,
        ),
        "openarm_gripper": ImplicitActuatorCfg(
            joint_names_expr=[
                "openarm_left_finger_joint.*",
                "openarm_right_finger_joint.*",
            ],
            joint_velocity_limit=0.2,
            joint_effort_limit=333.33,
            stiffness=2e3,
            damping=1e2,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of OpenArm Bimanual robot."""

OPENARM_UNI_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/OpenArm/openarm_unimanual/openarm_unimanual.usda",
        variants={"PhysX": "Enabled"},  # couples the two fingers of the gripper, on Newton too
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "openarm_joint1": 1.57,
            "openarm_joint2": 0.0,
            "openarm_joint3": -1.57,
            "openarm_joint4": 1.57,
            "openarm_joint5": 0.0,
            "openarm_joint6": 0.0,
            "openarm_joint7": 0.0,
            "openarm_finger_joint.*": 0.044,
        },
    ),
    actuators={
        "openarm_arm": ImplicitActuatorCfg(
            joint_names_expr=["openarm_joint[1-7]"],
            joint_velocity_limit={
                "openarm_joint[1-2]": 2.175,
                "openarm_joint[3-4]": 2.175,
                "openarm_joint[5-7]": 2.61,
            },
            joint_effort_limit={
                "openarm_joint[1-2]": 40.0,
                "openarm_joint[3-4]": 27.0,
                "openarm_joint[5-7]": 7.0,
            },
            stiffness=80.0,
            damping=4.0,
        ),
        "openarm_gripper": ImplicitActuatorCfg(
            joint_names_expr=["openarm_finger_joint.*"],
            joint_velocity_limit=0.2,
            joint_effort_limit=333.33,
            stiffness=2e3,
            damping=1e2,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of OpenArm Unimanual robot."""

OPENARM_BI_HIGH_PD_CFG = clone(OPENARM_BI_CFG)
OPENARM_BI_HIGH_PD_CFG.spawn.rigid_props.disable_gravity = True
OPENARM_BI_HIGH_PD_CFG.actuators["openarm_arm"].stiffness = 400.0
OPENARM_BI_HIGH_PD_CFG.actuators["openarm_arm"].damping = 80.0
OPENARM_BI_HIGH_PD_CFG.actuators["openarm_gripper"].stiffness = 2e3
OPENARM_BI_HIGH_PD_CFG.actuators["openarm_gripper"].damping = 1e2
"""Configuration of OpenArm Bimanual robot with stiffer PD control.

This configuration is useful for task-space control using differential IK.
"""

OPENARM_UNI_HIGH_PD_CFG = clone(OPENARM_UNI_CFG)
OPENARM_UNI_HIGH_PD_CFG.spawn.rigid_props.disable_gravity = True
OPENARM_UNI_HIGH_PD_CFG.actuators["openarm_arm"].stiffness = 400.0
OPENARM_UNI_HIGH_PD_CFG.actuators["openarm_arm"].damping = 80.0
"""Configuration of OpenArm Unimanual robot with stiffer PD control.

This configuration is useful for task-space control using differential IK.
"""


OPENARM_UNI_ISAACSIM_JOINT_ORDER = (
    "openarm_joint1",
    "openarm_joint2",
    "openarm_joint3",
    "openarm_joint4",
    "openarm_joint5",
    "openarm_joint6",
    "openarm_joint7",
    "openarm_finger_joint1",
    "openarm_finger_joint2",
)
"""Joint order recorded from Isaac Sim PhysX 6.2, without the hand and TCP joints that Enactic's model fixes."""


OPENARM_UNI_ISAACSIM_BODY_ORDER = (
    "openarm_link0",
    "openarm_link1",
    "openarm_link2",
    "openarm_link3",
    "openarm_link4",
    "openarm_link5",
    "openarm_link6",
    "openarm_link7",
    "openarm_right_finger",
    "openarm_left_finger",
    "openarm_hand",
)
"""Body order recorded from Isaac Sim PhysX 6.2, without ``openarm_ee_tcp``."""


OPENARM_UNI_TCP_CFG = OPENARM_UNI_CFG.replace(
    spawn=OPENARM_UNI_CFG.spawn.replace(variants={"PhysX": "Enabled", "Frame": "ee_tcp"}),
    joint_ordering=OPENARM_UNI_ISAACSIM_JOINT_ORDER,
    body_ordering=(*OPENARM_UNI_ISAACSIM_BODY_ORDER, "openarm_ee_tcp"),
)
"""OpenArm configuration with a tool center point body and the policy-facing joint and body order."""


OPENARM_BI_ISAACSIM_JOINT_ORDER = (
    "openarm_left_joint1",
    "openarm_right_joint1",
    "openarm_left_joint2",
    "openarm_right_joint2",
    "openarm_left_joint3",
    "openarm_right_joint3",
    "openarm_left_joint4",
    "openarm_right_joint4",
    "openarm_left_joint5",
    "openarm_right_joint5",
    "openarm_left_joint6",
    "openarm_right_joint6",
    "openarm_left_joint7",
    "openarm_right_joint7",
    "openarm_left_finger_joint1",
    "openarm_left_finger_joint2",
    "openarm_right_finger_joint1",
    "openarm_right_finger_joint2",
)
"""Joint order recorded from Isaac Sim PhysX 6.2, without the hand and TCP joints that Enactic's model fixes."""


OPENARM_BI_ISAACSIM_BODY_ORDER = (
    "openarm_body_link0",
    "openarm_left_link0",
    "openarm_right_link0",
    "openarm_left_link1",
    "openarm_right_link1",
    "openarm_left_link2",
    "openarm_right_link2",
    "openarm_left_link3",
    "openarm_right_link3",
    "openarm_left_link4",
    "openarm_right_link4",
    "openarm_left_link5",
    "openarm_right_link5",
    "openarm_left_link6",
    "openarm_right_link6",
    "openarm_left_link7",
    "openarm_right_link7",
    "openarm_left_right_finger",
    "openarm_left_left_finger",
    "openarm_left_hand",
    "openarm_right_right_finger",
    "openarm_right_left_finger",
    "openarm_right_hand",
)
"""Body order recorded from Isaac Sim PhysX 6.2, on Enactic's bodies.

Enactic's model splits ``openarm_body_link`` into ``openarm_body_link0`` and one ``link0`` per arm, and has no
``ee_tcp`` bodies.
"""
