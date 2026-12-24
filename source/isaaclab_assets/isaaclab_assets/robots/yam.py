# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the I2RT YAM Pro arm with the ``linear_4310`` parallel gripper.

The following configurations are available:

* :obj:`YAM_CFG`: 6-DOF arm with a parallel gripper and a wrist camera mount.

The model is ``i2rt_yam/yam_linear_4310.xml`` of `MuJoCo Menagerie`_ at revision ``0b8773ab17a2``, converted to USD. Its
joint dynamics are those that `MuJoCo Playground`_ identified on a real YAM Pro, at revision ``f295d3dd9d63``.

.. _MuJoCo Menagerie: https://github.com/google-deepmind/mujoco_menagerie/tree/main/i2rt_yam
.. _MuJoCo Playground: https://github.com/google-deepmind/mujoco_playground/tree/main/mujoco_playground/tasks/sysid/yam
"""

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

FRICTION = {"joint1": 0.567, "joint2": 1.26, "joint3": 1.07, "joint4": 0.1, "joint5": 0.0805, "joint6": 0.1}
"""Dry friction of the arm's joints [N·m]."""

YAM_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/I2RT/YAM/yam.usda",
        variants={"Physics": "mujoco"},
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "joint1": 0.0,
            "joint2": 1.047,
            "joint3": 1.047,
            "joint4": 0.0,
            "joint5": 0.0,
            "joint6": 0.0,
            ".*_finger": 0.0475,
        },
    ),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-6]"],
            joint_effort_limit={"joint[1-3]": 28.0, "joint[4-6]": 10.0},
            joint_velocity_limit={"joint[1-3]": 10.0, "joint[4-6]": 30.0},
            stiffness={
                "joint1": 80.0,
                "joint2": 60.9,
                "joint3": 37.4,
                "joint4": 40.0,
                "joint5": 7.34,
                "joint6": 10.0,
            },
            damping={
                "joint1": 6.01,
                "joint2": 3.82,
                "joint3": 2.45,
                "joint4": 2.28,
                "joint5": 1.21,
                "joint6": 1.5,
            },
            armature={
                "joint1": 0.175,
                "joint2": 0.032,
                "joint3": 0.032,
                "joint4": 0.0018,
                "joint5": 0.00959,
                "joint6": 0.0018,
            },
            friction=FRICTION,
            dynamic_friction=FRICTION,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["left_finger"],
            joint_effort_limit=100.0,
            stiffness=2000.0,
            damping=150.0,
            armature=0.1,
            friction=0.1,
        ),
        "right_finger_passive": ImplicitActuatorCfg(
            joint_names_expr=["right_finger"],
            joint_effort_limit=100.0,
            stiffness=0.0,
            damping=0.0,
            armature=0.1,
            friction=0.1,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of the I2RT YAM Pro with identified joint dynamics.

The gains, armature, and dry friction are effective closed-loop values, fitted to a real arm that followed 50 Hz
position commands. The fit covers friction and damping of joints 1 to 5, stiffness of joints 2, 3, and 5, and armature
of joints 1 and 5; the other values are Menagerie's nominal ones. The fingers travel from 0 (closed) to 0.0475 m (open),
and targets down to -0.005 m squeeze a grasped object. Only the left finger is driven; the right one mirrors it.

The asset compensates the gravity of the arm but not of the wrist camera, as the arm's controller does. Select
its ``physx`` physics variant for PhysX, whose joint drives the ``mujoco`` one lacks.
"""
