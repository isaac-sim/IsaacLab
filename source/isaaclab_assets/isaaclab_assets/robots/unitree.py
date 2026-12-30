# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for Unitree robots.

The following configurations are available:

* :obj:`UNITREE_A1_CFG`: Unitree A1 robot with DC motor model for the legs
* :obj:`UNITREE_GO1_CFG`: Unitree Go1 robot with actuator net model for the legs
* :obj:`UNITREE_GO2_CFG`: Unitree Go2 robot with DC motor model for the legs
* :obj:`H1_CFG`: H1 humanoid robot
* :obj:`H1_MINIMAL_CFG`: H1 humanoid robot with minimal collision bodies
* :obj:`H2_CFG`: H2 humanoid robot with 31 actuated joints
* :obj:`H2_SHARPA_CFG`: H2 humanoid robot with Sharpa Wave hands
* :obj:`G1_CFG`: 29-DOF G1 humanoid robot without hands, recommended for new code
* :obj:`G1_LEGACY_CFG`: Deprecated legacy G1 humanoid robot, removed in 3.2
* :obj:`G1_MINIMAL_CFG`: :obj:`G1_CFG` without knee and wrist colliders
* :obj:`G1_LEGACY_MINIMAL_CFG`: Deprecated :obj:`G1_LEGACY_CFG` with minimal collision bodies, removed in 3.2
* :obj:`G1_HIGH_PD_CFG`: 29-DOF G1 humanoid robot with hands and stiff arm PD control for locomanipulation tasks
* :obj:`G1_HIGH_PD_MINIMAL_CFG`: :obj:`G1_HIGH_PD_CFG` with minimal collision bodies on the body and hands
* :obj:`G1_29DOF_CFG`: Deprecated name of :obj:`G1_HIGH_PD_CFG`, removed in 3.2
* :obj:`G1_INSPIRE_FTP_CFG`: G1 29DOF humanoid robot with Inspire 5-finger hand

Reference: https://github.com/unitreerobotics/unitree_ros
"""

import os
import warnings
from typing import TYPE_CHECKING

import lazy_loader
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ActuatorNetMLPCfg, DCMotorCfg, IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import clone
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_CONSOLIDATED_ASSET_DIR, ISAACLAB_NUCLEUS_DIR

##
# Configuration - Actuators.
##

GO1_ACTUATOR_CFG = ActuatorNetMLPCfg(
    joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
    network_file=f"{ISAACLAB_NUCLEUS_DIR}/ActuatorNets/Unitree/unitree_go1.onnx",
    pos_scale=-1.0,
    vel_scale=1.0,
    torque_scale=1.0,
    input_order="pos_vel",
    input_idx=[0, 1, 2],
    # the calf sits behind an extra 1.5:1 knee reduction, so its joint-side torque is higher
    # and its joint-side speed lower than the hip and thigh. Values match ``go1.usd``.
    actuator_effort_limit={".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 35.55},
    actuator_velocity_limit={".*_hip_joint": 30.1, ".*_thigh_joint": 30.1, ".*_calf_joint": 20.06},
    saturation_effort={".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 35.55},
)
"""Configuration of Go1 actuators using MLP model.

Actuator specifications: https://shop.unitree.com/products/go1-motor

This model is taken from: https://github.com/Improbable-AI/walk-these-ways
"""


##
# Configuration
##


UNITREE_A1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots_Multiphysics/Unitree/A1/a1.usda",
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.42),
        joint_pos={
            ".*L_hip_joint": 0.1,
            ".*R_hip_joint": -0.1,
            "F[L,R]_thigh_joint": 0.8,
            "R[L,R]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "base_legs": DCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            actuator_effort_limit=33.5,
            saturation_effort=33.5,
            actuator_velocity_limit=21.0,
            stiffness=25.0,
            damping=0.5,
            friction=0.0,
        ),
    },
)
"""Configuration of Unitree A1 using DC motor.

Note: Specifications taken from: https://www.trossenrobotics.com/a1-quadruped#specifications
"""


UNITREE_GO1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots_Multiphysics/Unitree/Go1/go1.usda",
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.4),
        joint_pos={
            ".*L_hip_joint": 0.1,
            ".*R_hip_joint": -0.1,
            "F[L,R]_thigh_joint": 0.8,
            "R[L,R]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "base_legs": GO1_ACTUATOR_CFG,
    },
)
"""Configuration of Unitree Go1 using MLP-based actuator model."""


UNITREE_GO2_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/Unitree/Go2/go2.usda",
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.4),
        joint_pos={
            ".*L_hip_joint": 0.1,
            ".*R_hip_joint": -0.1,
            "F[L,R]_thigh_joint": 0.8,
            "R[L,R]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "base_legs": DCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            # the calf sits behind an extra 1.92:1 knee reduction, so its joint-side torque is
            # higher and its joint-side speed lower than the hip and thigh. Values match ``go2.usd``.
            actuator_effort_limit={".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 45.43},
            saturation_effort={".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 45.43},
            actuator_velocity_limit={".*_hip_joint": 30.1, ".*_thigh_joint": 30.1, ".*_calf_joint": 15.70},
            stiffness=25.0,
            damping=0.5,
            friction=0.0,
        ),
    },
)
"""Configuration of Unitree Go2 using DC-Motor actuator model."""


H1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/Unitree/H1/h1.usda",
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=4
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.05),
        joint_pos={
            ".*_hip_yaw": 0.0,
            ".*_hip_roll": 0.0,
            ".*_hip_pitch": -0.28,  # -16 degrees
            ".*_knee": 0.79,  # 45 degrees
            ".*_ankle": -0.52,  # -30 degrees
            "torso": 0.0,
            ".*_shoulder_pitch": 0.28,
            ".*_shoulder_roll": 0.0,
            ".*_shoulder_yaw": 0.0,
            ".*_elbow": 0.52,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_yaw", ".*_hip_roll", ".*_hip_pitch", ".*_knee", "torso"],
            joint_effort_limit=300,
            stiffness={
                ".*_hip_yaw": 150.0,
                ".*_hip_roll": 150.0,
                ".*_hip_pitch": 200.0,
                ".*_knee": 200.0,
                "torso": 200.0,
            },
            damping={
                ".*_hip_yaw": 5.0,
                ".*_hip_roll": 5.0,
                ".*_hip_pitch": 5.0,
                ".*_knee": 5.0,
                "torso": 5.0,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle"],
            joint_effort_limit=100,
            stiffness={".*_ankle": 20.0},
            damping={".*_ankle": 4.0},
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_pitch", ".*_shoulder_roll", ".*_shoulder_yaw", ".*_elbow"],
            joint_effort_limit=300,
            stiffness={
                ".*_shoulder_pitch": 40.0,
                ".*_shoulder_roll": 40.0,
                ".*_shoulder_yaw": 40.0,
                ".*_elbow": 40.0,
            },
            damping={
                ".*_shoulder_pitch": 10.0,
                ".*_shoulder_roll": 10.0,
                ".*_shoulder_yaw": 10.0,
                ".*_elbow": 10.0,
            },
        ),
    },
)
"""Configuration for the Unitree H1 Humanoid robot."""


H1_MINIMAL_CFG = clone(H1_CFG)
H1_MINIMAL_CFG.spawn.variants = {"Collision": "minimal"}
"""Configuration for the Unitree H1 Humanoid robot with fewer collision meshes.

This configuration removes most collision meshes to speed up simulation.
"""


_H2_DIR = f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/Unitree/H2"
_SHARPA_WAVE_DIR = f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/Sharpa/SharpaWave"

H2_STOCK_HANDS: dict[str, sim_utils.PartCfg] = {
    "Hand_left": sim_utils.PartCfg(
        asset=sim_utils.UsdFileCfg(usd_path=f"{_H2_DIR}/h2_hand_link_left.usd"),
        parent_mount="/.*/left_flange",
        mount="/left_hand_link",
    ),
    "Hand_right": sim_utils.PartCfg(
        asset=sim_utils.UsdFileCfg(usd_path=f"{_H2_DIR}/h2_hand_link_right.usd"),
        parent_mount="/.*/right_flange",
        mount="/right_hand_link",
    ),
}
"""Unitree's end pieces of the H2 arms, as on Unitree's H2 model."""

_H2_SHARPA_GRASP_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.95, dynamic_friction=0.95, restitution=0.0)
"""Contact material of the H2 with Sharpa hands, matching the apple's friction."""

H2_SHARPA_HANDS: dict[str, sim_utils.PartCfg] = {
    "Hand_left": sim_utils.PartCfg(
        asset=sim_utils.UsdFileCfg(
            usd_path=f"{_SHARPA_WAVE_DIR}/left_sharpa_wave.usda",
            variants={"Elastomer": "merged"},
        ),
        parent_mount="/.*/left_sharpa_flange",
        mount="/left_hand_C_MC",
    ),
    "Hand_right": sim_utils.PartCfg(
        asset=sim_utils.UsdFileCfg(
            usd_path=f"{_SHARPA_WAVE_DIR}/right_sharpa_wave.usda",
            variants={"Elastomer": "merged"},
        ),
        parent_mount="/.*/right_sharpa_flange",
        mount="/right_hand_C_MC",
    ),
}
"""Sharpa Wave hands (Sharpa's own hand models) on the H2 wrists."""


H2_CFG = ArticulationCfg(
    spawn=sim_utils.AssemblyCfg(
        base=sim_utils.UsdFileCfg(usd_path=f"{_H2_DIR}/h2_base.usda", variants={"Sensor": "None"}),
        parts=H2_STOCK_HANDS,
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.0),
        joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            ".*_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    # Keep the effort and velocity limits authored in the official asset.
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_knee_joint"],
            stiffness=200.0,
            damping=5.0,
            armature=0.05,
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_.*"],
            stiffness=50.0,
            damping=2.0,
            armature=0.02,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_.*"],
            stiffness=200.0,
            damping=5.0,
            armature=0.05,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_joint"],
            stiffness=40.0,
            damping=2.0,
            armature=0.01,
        ),
        "wrists": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_.*"],
            stiffness=10.0,
            damping=0.5,
            armature=0.005,
        ),
        "head": ImplicitActuatorCfg(
            joint_names_expr=["head_.*"],
            stiffness=20.0,
            damping=1.0,
            armature=0.01,
        ),
    },
)
"""Configuration for the Unitree H2 humanoid using the official 31-DOF USD asset."""


##
# BeyondMimic G1 motor gains, adapted from HybridRobotics/whole_body_tracking (MIT).
# See docs/licenses/dependencies/motion-tracking-license.txt.
##

G1_ARMATURE_5020 = 0.003609725
G1_ARMATURE_7520_14 = 0.010177520
G1_ARMATURE_7520_22 = 0.025101925
G1_ARMATURE_4010 = 0.00425

G1_NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
G1_DAMPING_RATIO = 2.0

G1_STIFFNESS_5020 = G1_ARMATURE_5020 * G1_NATURAL_FREQ**2
G1_STIFFNESS_7520_14 = G1_ARMATURE_7520_14 * G1_NATURAL_FREQ**2
G1_STIFFNESS_7520_22 = G1_ARMATURE_7520_22 * G1_NATURAL_FREQ**2
G1_STIFFNESS_4010 = G1_ARMATURE_4010 * G1_NATURAL_FREQ**2

G1_DAMPING_5020 = 2.0 * G1_DAMPING_RATIO * G1_ARMATURE_5020 * G1_NATURAL_FREQ
G1_DAMPING_7520_14 = 2.0 * G1_DAMPING_RATIO * G1_ARMATURE_7520_14 * G1_NATURAL_FREQ
G1_DAMPING_7520_22 = 2.0 * G1_DAMPING_RATIO * G1_ARMATURE_7520_22 * G1_NATURAL_FREQ
G1_DAMPING_4010 = 2.0 * G1_DAMPING_RATIO * G1_ARMATURE_4010 * G1_NATURAL_FREQ

_G1_DIR = f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/Unitree/G1"


G1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{_G1_DIR}/g1_29dof.usda",
        variants={"Collision": "simplified", "Foot": "sole_plate"},
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=NewtonArticulationCfg(self_collision_enabled=True),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.76),
        joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_pitch_joint": 0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    # grouped by motor; the ankles and the waist roll and pitch are driven by pairs of motors
    actuators={
        "7520_14": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"],
            joint_effort_limit=88.0,
            joint_velocity_limit=32.0,
            stiffness=G1_STIFFNESS_7520_14,
            damping=G1_DAMPING_7520_14,
            armature=G1_ARMATURE_7520_14,
        ),
        "7520_22": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_roll_joint", ".*_knee_joint"],
            joint_effort_limit=139.0,
            joint_velocity_limit=20.0,
            stiffness=G1_STIFFNESS_7520_22,
            damping=G1_DAMPING_7520_22,
            armature=G1_ARMATURE_7520_22,
        ),
        "5020": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_roll_joint"],
            joint_effort_limit=25.0,
            joint_velocity_limit=37.0,
            stiffness=G1_STIFFNESS_5020,
            damping=G1_DAMPING_5020,
            armature=G1_ARMATURE_5020,
        ),
        "5020_pair": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_.*_joint", "waist_roll_joint", "waist_pitch_joint"],
            joint_effort_limit=50.0,
            joint_velocity_limit=37.0,
            stiffness=2.0 * G1_STIFFNESS_5020,
            damping=2.0 * G1_DAMPING_5020,
            armature=2.0 * G1_ARMATURE_5020,
        ),
        "4010": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_pitch_joint", ".*_wrist_yaw_joint"],
            joint_effort_limit=5.0,
            joint_velocity_limit=22.0,
            stiffness=G1_STIFFNESS_4010,
            damping=G1_DAMPING_4010,
            armature=G1_ARMATURE_4010,
        ),
    },
)
"""Configuration for the 29-DOF Unitree G1 humanoid robot without hands."""


G1_MINIMAL_CFG = clone(G1_CFG)
G1_MINIMAL_CFG.spawn.variants["Collision"] = "minimal"
"""Configuration for the 29-DOF Unitree G1 humanoid robot without hands and without knee and wrist colliders."""


G1_LEGACY_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{_G1_DIR}/g1.usda",
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.74),
        joint_pos={
            ".*_hip_pitch_joint": -0.20,
            ".*_knee_joint": 0.42,
            ".*_ankle_pitch_joint": -0.23,
            ".*_elbow_pitch_joint": 0.87,
            "left_shoulder_roll_joint": 0.16,
            "left_shoulder_pitch_joint": 0.35,
            "right_shoulder_roll_joint": -0.16,
            "right_shoulder_pitch_joint": 0.35,
            "left_one_joint": 1.0,
            "right_one_joint": -1.0,
            "left_two_joint": 0.52,
            "right_two_joint": -0.52,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
                "torso_joint",
            ],
            joint_effort_limit=300,
            stiffness={
                ".*_hip_yaw_joint": 150.0,
                ".*_hip_roll_joint": 150.0,
                ".*_hip_pitch_joint": 200.0,
                ".*_knee_joint": 200.0,
                "torso_joint": 200.0,
            },
            damping={
                ".*_hip_yaw_joint": 5.0,
                ".*_hip_roll_joint": 5.0,
                ".*_hip_pitch_joint": 5.0,
                ".*_knee_joint": 5.0,
                "torso_joint": 5.0,
            },
            armature={
                ".*_hip_.*": 0.01,
                ".*_knee_joint": 0.01,
                "torso_joint": 0.01,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_effort_limit=20,
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness=20.0,
            damping=2.0,
            armature=0.01,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_pitch_joint",
                ".*_elbow_roll_joint",
                ".*_five_joint",
                ".*_three_joint",
                ".*_six_joint",
                ".*_four_joint",
                ".*_zero_joint",
                ".*_one_joint",
                ".*_two_joint",
            ],
            joint_effort_limit=300,
            stiffness=40.0,
            damping=10.0,
            armature={
                ".*_shoulder_.*": 0.01,
                ".*_elbow_.*": 0.01,
                ".*_five_joint": 0.02,
                ".*_three_joint": 0.02,
                ".*_six_joint": 0.02,
                ".*_four_joint": 0.02,
                ".*_zero_joint": 0.02,
                ".*_one_joint": 0.02,
                ".*_two_joint": 0.02,
            },
        ),
    },
)
"""Configuration of the legacy Unitree G1 humanoid robot."""


G1_LEGACY_MINIMAL_CFG = clone(G1_LEGACY_CFG)
G1_LEGACY_MINIMAL_CFG.spawn.variants = {"Collision": "minimal"}
"""Configuration of the legacy Unitree G1 humanoid robot with fewer collision meshes."""


_DEX3_DIR = f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/Unitree/Dex3"

G1_DEX3_HANDS: dict[str, sim_utils.PartCfg] = {
    "Hand_left": sim_utils.PartCfg(
        asset=sim_utils.UsdFileCfg(usd_path=f"{_DEX3_DIR}/dex3_left.usda", variants={"Collision": "simplified"}),
        parent_mount="/.*/left_dex3_flange",
        mount="/left_hand_palm_link",
    ),
    "Hand_right": sim_utils.PartCfg(
        asset=sim_utils.UsdFileCfg(usd_path=f"{_DEX3_DIR}/dex3_right.usda", variants={"Collision": "simplified"}),
        parent_mount="/.*/right_dex3_flange",
        mount="/right_hand_palm_link",
    ),
}
"""Unitree Dex3-1 hands with wrist mount transforms from Isaac Sim's G1 assembly (``g1.usda``)."""


G1_HIGH_PD_CFG = ArticulationCfg(
    spawn=sim_utils.AssemblyCfg(
        base=sim_utils.UsdFileCfg(usd_path=f"{_G1_DIR}/g1_29dof.usda", variants={"Collision": "simplified"}),
        parts=G1_DEX3_HANDS,
        activate_contact_sensors=False,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
        fix_root_link=False,  # Configurable - can be set to True for fixed base
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.75),
        rot=(0, 0, 0.7071, 0.7071),
        joint_pos={
            ".*_hip_pitch_joint": -0.10,
            ".*_knee_joint": 0.30,
            ".*_ankle_pitch_joint": -0.20,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": DCMotorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            actuator_effort_limit={
                ".*_hip_yaw_joint": 88.0,
                ".*_hip_roll_joint": 139.0,
                ".*_hip_pitch_joint": 88.0,
                ".*_knee_joint": 139.0,
            },
            actuator_velocity_limit={
                ".*_hip_yaw_joint": 32.0,
                ".*_hip_roll_joint": 20.0,
                ".*_hip_pitch_joint": 32.0,
                ".*_knee_joint": 20.0,
            },
            stiffness={
                ".*_hip_yaw_joint": 100.0,
                ".*_hip_roll_joint": 100.0,
                ".*_hip_pitch_joint": 100.0,
                ".*_knee_joint": 200.0,
            },
            damping={
                ".*_hip_yaw_joint": 2.5,
                ".*_hip_roll_joint": 2.5,
                ".*_hip_pitch_joint": 2.5,
                ".*_knee_joint": 5.0,
            },
            armature={
                ".*_hip_.*": 0.03,
                ".*_knee_joint": 0.03,
            },
            saturation_effort=180.0,
        ),
        "feet": DCMotorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness={
                ".*_ankle_pitch_joint": 20.0,
                ".*_ankle_roll_joint": 20.0,
            },
            damping={
                ".*_ankle_pitch_joint": 0.2,
                ".*_ankle_roll_joint": 0.1,
            },
            actuator_effort_limit={
                ".*_ankle_pitch_joint": 50.0,
                ".*_ankle_roll_joint": 50.0,
            },
            actuator_velocity_limit={
                ".*_ankle_pitch_joint": 37.0,
                ".*_ankle_roll_joint": 37.0,
            },
            armature=0.03,
            saturation_effort=80.0,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=[
                "waist_.*_joint",
            ],
            joint_effort_limit={
                "waist_yaw_joint": 88.0,
                "waist_roll_joint": 50.0,
                "waist_pitch_joint": 50.0,
            },
            joint_velocity_limit={
                "waist_yaw_joint": 32.0,
                "waist_roll_joint": 37.0,
                "waist_pitch_joint": 37.0,
            },
            stiffness={
                "waist_yaw_joint": 5000.0,
                "waist_roll_joint": 5000.0,
                "waist_pitch_joint": 5000.0,
            },
            damping={
                "waist_yaw_joint": 5.0,
                "waist_roll_joint": 5.0,
                "waist_pitch_joint": 5.0,
            },
            armature=0.001,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_.*_joint",
            ],
            joint_effort_limit=300,
            joint_velocity_limit=100,
            stiffness=3000.0,
            damping=10.0,
            armature={
                ".*_shoulder_.*": 0.001,
                ".*_elbow_.*": 0.001,
                ".*_wrist_.*_joint": 0.001,
            },
        ),
        "hands": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_index_.*",
                ".*_middle_.*",
                ".*_thumb_.*",
            ],
            joint_effort_limit=300,
            joint_velocity_limit=100,
            stiffness=20,
            damping=2,
            armature=0.001,
        ),
    },
    prim_path="{ENV_REGEX_NS}/Robot",
)
"""Configuration for the Unitree G1 Humanoid robot for locomanipulation tasks.

This configuration sets up the G1 humanoid robot for locomanipulation tasks,
allowing both locomotion and manipulation capabilities. The robot can be configured
for either fixed base or mobile scenarios by modifying the fix_root_link parameter.

The hip roll effort (139 Nm) and velocity (20 rad/s) limits follow the Unitree G1 rev 1.0 URDF.

Key features:
- Configurable base (fixed or mobile) via fix_root_link parameter
- Optimized actuator parameters for locomanipulation tasks
- Enhanced hand and arm configurations for manipulation

Usage examples:
    # For fixed base scenarios (upper body manipulation only)
    fixed_base_cfg = clone(G1_HIGH_PD_CFG)
    fixed_base_cfg.spawn.fix_root_link = True

    # For mobile scenarios (locomotion + manipulation)
    mobile_cfg = clone(G1_HIGH_PD_CFG)
    mobile_cfg.spawn.fix_root_link = False
"""


G1_HIGH_PD_MINIMAL_CFG = G1_HIGH_PD_CFG.replace(
    spawn=G1_HIGH_PD_CFG.spawn.replace(
        base=G1_HIGH_PD_CFG.spawn.base.replace(variants={"Collision": "minimal"}),
        parts={
            name: part.replace(asset=part.asset.replace(variants={"Collision": "minimal"}))
            for name, part in G1_DEX3_HANDS.items()
        },
    )
)
"""Configuration for the Unitree G1 29DOF robot with Dex3 hands and fewer collision meshes.

This configuration selects the ``minimal`` collision option on the body and on both hands to speed up simulation.
"""

_INSPIRE_DIR = f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/Unitree/Inspire"

G1_INSPIRE_HANDS: dict[str, sim_utils.PartCfg] = {
    "Hand_left": sim_utils.PartCfg(
        asset=sim_utils.UsdFileCfg(usd_path=f"{_INSPIRE_DIR}/inspire_left.usda"),
        parent_mount="/.*/left_inspire_flange",
        mount="/L_hand_base_link",
    ),
    "Hand_right": sim_utils.PartCfg(
        asset=sim_utils.UsdFileCfg(usd_path=f"{_INSPIRE_DIR}/inspire_right.usda"),
        parent_mount="/.*/right_inspire_flange",
        mount="/R_hand_base_link",
    ),
}
"""Inspire five-finger hands at the fixed-joint offsets authored in the multiphysics G1."""


# Inherit PD settings from G1_HIGH_PD_CFG, with minor adjustments for grasping task
G1_INSPIRE_FTP_CFG = clone(G1_HIGH_PD_CFG)
G1_INSPIRE_FTP_CFG.spawn.parts = G1_INSPIRE_HANDS
G1_INSPIRE_FTP_CFG.spawn.base.variants = {"Collision": "full"}
G1_INSPIRE_FTP_CFG.spawn.activate_contact_sensors = True
G1_INSPIRE_FTP_CFG.spawn.rigid_props.disable_gravity = True
G1_INSPIRE_FTP_CFG.spawn.fix_root_link = True
G1_INSPIRE_FTP_CFG.init_state = ArticulationCfg.InitialStateCfg(
    pos=(0.0, 0.0, 1.0),
    joint_pos={".*": 0.0},
    joint_vel={".*": 0.0},
)
# Actuator configuration for arms (stability focused for manipulation)
# Increased damping improves stability of arm movements
G1_INSPIRE_FTP_CFG.actuators["arms"] = ImplicitActuatorCfg(
    joint_names_expr=[
        ".*_shoulder_pitch_joint",
        ".*_shoulder_roll_joint",
        ".*_shoulder_yaw_joint",
        ".*_elbow_joint",
        ".*_wrist_.*_joint",
    ],
    joint_effort_limit=300,
    joint_velocity_limit=100,
    stiffness=3000.0,
    damping=100.0,
    armature={
        ".*_shoulder_.*": 0.001,
        ".*_elbow_.*": 0.001,
        ".*_wrist_.*_joint": 0.001,
    },
)
# Actuator configuration for hands (flexibility focused for grasping)
# Lower stiffness and damping to improve finger flexibility when grasping objects
G1_INSPIRE_FTP_CFG.actuators["hands"] = ImplicitActuatorCfg(
    joint_names_expr=[
        ".*_index_.*",
        ".*_middle_.*",
        ".*_thumb_.*",
        ".*_ring_.*",
        ".*_pinky_.*",
    ],
    joint_effort_limit=30.0,
    joint_velocity_limit=10.0,
    stiffness=10.0,
    damping=0.2,
    armature=0.001,
)


G129_CFG_WITH_DEX3_BASE_FIX = ArticulationCfg(
    spawn=G1_HIGH_PD_CFG.spawn.replace(
        # Restore the Healthcare palm mounts from the Unitree URDF as well as the dielectric hand appearance.
        parts={
            name: hand.replace(
                parent_mount="/left_wrist_yaw_link" if name == "Hand_left" else "/right_wrist_yaw_link",
                pos=(0.0415, 0.003 if name == "Hand_left" else -0.003, 0.0),
                rot=(0.0, 0.0, 0.0, 1.0),
                asset=hand.asset.replace(
                    visual_material_path=None,
                    visual_material=sim_utils.PbrMdlCfg(
                        # Restore Healthcare's dielectric look with color times tint and OmniPBR defaults.
                        diffuse_color_constant=(0.00011925896, 0.000109784871, 0.000109784871),
                        metallic_constant=0.0,
                        reflection_roughness_constant=0.5,
                    ),
                ),
            )
            for name, hand in G1_DEX3_HANDS.items()
        },
        fix_root_link=True,
        activate_contact_sensors=False,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    prim_path="{ENV_REGEX_NS}/Robot",
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.75),
        joint_pos={
            "left_hip_yaw_joint": 0.0,
            "left_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -0.05,
            "left_knee_joint": 0.2,
            "left_ankle_pitch_joint": -0.15,
            "left_ankle_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_hip_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.05,
            "right_knee_joint": 0.2,
            "right_ankle_pitch_joint": -0.15,
            "right_ankle_roll_joint": 0.0,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "left_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": 0.0,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": -0.3,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
            "right_shoulder_pitch_joint": 0.0,
            "right_shoulder_roll_joint": 0.0,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": -0.3,
            "right_wrist_roll_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,
            "left_hand_index_0_joint": 0.0,
            "left_hand_middle_0_joint": 0.0,
            "left_hand_thumb_0_joint": 0.0,
            "left_hand_index_1_joint": 0.0,
            "left_hand_middle_1_joint": 0.0,
            "left_hand_thumb_1_joint": 0.0,
            "left_hand_thumb_2_joint": 0.0,
            "right_hand_index_0_joint": 0.0,
            "right_hand_middle_0_joint": 0.0,
            "right_hand_thumb_0_joint": 0.0,
            "right_hand_index_1_joint": 0.0,
            "right_hand_middle_1_joint": 0.0,
            "right_hand_thumb_1_joint": 0.0,
            "right_hand_thumb_2_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": IdealPDActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            actuator_effort_limit={
                ".*_hip_yaw_joint": 88.0,
                ".*_hip_roll_joint": 139.0,
                ".*_hip_pitch_joint": 88.0,
                ".*_knee_joint": 139.0,
            },
            actuator_velocity_limit={
                ".*_hip_yaw_joint": 32.0,
                ".*_hip_roll_joint": 20.0,
                ".*_hip_pitch_joint": 32.0,
                ".*_knee_joint": 20.0,
            },
            stiffness={
                ".*_hip_yaw_joint": 150.0,
                ".*_hip_roll_joint": 150.0,
                ".*_hip_pitch_joint": 150.0,
                ".*_knee_joint": 300.0,
            },
            damping={
                ".*_hip_yaw_joint": 2.0,
                ".*_hip_roll_joint": 2.0,
                ".*_hip_pitch_joint": 2.0,
                ".*_knee_joint": 4.0,
            },
            armature={
                ".*_hip_.*": 0.03,
                ".*_knee_joint": 0.03,
            },
        ),
        "feet": IdealPDActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness={
                ".*_ankle_pitch_joint": 40.0,
                ".*_ankle_roll_joint": 40.0,
            },
            damping={
                ".*_ankle_pitch_joint": 2,
                ".*_ankle_roll_joint": 2,
            },
            actuator_effort_limit={
                ".*_ankle_pitch_joint": 50.0,
                ".*_ankle_roll_joint": 50.0,
            },
            actuator_velocity_limit={
                ".*_ankle_pitch_joint": 37.0,
                ".*_ankle_roll_joint": 37.0,
            },
            armature=0.03,
            friction=0.03,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
            joint_effort_limit=1000.0,
            stiffness={"waist_yaw_joint": 10000.0, "waist_roll_joint": 10000.0, "waist_pitch_joint": 10000.0},
            damping={"waist_yaw_joint": 10000.0, "waist_roll_joint": 10000.0, "waist_pitch_joint": 10000.0},
            armature=None,
        ),
        "arms": IdealPDActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_.*_joint",
            ],
            actuator_effort_limit={
                ".*_shoulder_pitch_joint": 25.0,
                ".*_shoulder_roll_joint": 25.0,
                ".*_shoulder_yaw_joint": 25.0,
                ".*_elbow_joint": 25.0,
                ".*_wrist_roll_joint": 25.0,
                ".*_wrist_pitch_joint": 5.0,
                ".*_wrist_yaw_joint": 5.0,
            },
            actuator_velocity_limit={
                ".*_shoulder_pitch_joint": 37.0,
                ".*_shoulder_roll_joint": 37.0,
                ".*_shoulder_yaw_joint": 37.0,
                ".*_elbow_joint": 37.0,
                ".*_wrist_roll_joint": 37.0,
                ".*_wrist_pitch_joint": 22.0,
                ".*_wrist_yaw_joint": 22.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": 100.0,
                ".*_shoulder_roll_joint": 100.0,
                ".*_shoulder_yaw_joint": 40.0,
                ".*_elbow_joint": 40.0,
                ".*_wrist_.*_joint": 20.0,
            },
            damping={
                ".*_shoulder_pitch_joint": 15.0,
                ".*_shoulder_roll_joint": 15.0,
                ".*_shoulder_yaw_joint": 8.0,
                ".*_elbow_joint": 8.0,
                ".*_wrist_.*_joint": 4.0,
            },
            armature={".*_shoulder_.*": 0.03, ".*_elbow_.*": 0.03, ".*_wrist_.*_joint": 0.03},
            friction=0.03,
        ),
        "hands": IdealPDActuatorCfg(
            joint_names_expr=[
                ".*_hand_.*",
            ],
            actuator_effort_limit=5.0,
            actuator_velocity_limit=10.0,
            stiffness=8.0,
            damping=1.5,
            armature=0.03,
            friction=0.5,
        ),
    },
)
"""Configuration for the Unitree G1 29DOF robot with Dex3 hands and fixed base.

This configuration is designed for high-precision manipulation tasks such as trocar assembly.

The hip roll effort (139 Nm) and velocity (20 rad/s) limits follow the Unitree G1 rev 1.0 URDF.
"""


H2_SHARPA_CFG: ArticulationCfg = ArticulationCfg(
    spawn=sim_utils.AssemblyCfg(
        base=sim_utils.UsdFileCfg(usd_path=f"{_H2_DIR}/h2_base.usda", variants={"Sensor": "None"}),
        parts=H2_SHARPA_HANDS,
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
        ),
        fix_root_link=True,
        articulation_props=PhysxArticulationCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
        ),
        # Bind a contact material to the whole robot so hand<->apple friction matches the apple's 0.95, instead of
        # the PhysX default ~0.5 baked into the H2 USD. The binding recurses to every collision mesh of the base and
        # the hands, fingertips included; the robot is made uninstanceable, as the binding skips instanced prims.
        make_uninstanceable=True,
        physics_material=_H2_SHARPA_GRASP_MATERIAL,
    ),
    prim_path="{ENV_REGEX_NS}/Robot",
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(-0.95, 0.0, 1.05),
        rot=(0.0, 0.0, 0.0, 1.0),
        joint_pos={
            "left_hip_pitch_joint": -0.1,
            "left_hip_roll_joint": 0.0,
            "left_hip_yaw_joint": 0.0,
            "left_knee_joint": 0.3,
            "left_ankle_roll_joint": 0.0,
            "left_ankle_pitch_joint": -0.2,
            "right_hip_pitch_joint": -0.1,
            "right_hip_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_knee_joint": 0.3,
            "right_ankle_roll_joint": 0.0,
            "right_ankle_pitch_joint": -0.2,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "head_pitch_joint": 0.0,
            "head_yaw_joint": 0.0,
            "left_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": 0.0,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.0,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
            "right_shoulder_pitch_joint": 0.0,
            "right_shoulder_roll_joint": 0.0,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 0.0,
            "right_wrist_roll_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint", ".*_knee_joint"],
            joint_effort_limit=1000.0,
            actuator_effort_limit=1000.0,
            actuator_velocity_limit=0.0,
            stiffness=10000.0,
            damping=1000.0,
            armature=0.03,
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_roll_joint", ".*_ankle_pitch_joint"],
            joint_effort_limit=1000.0,
            actuator_effort_limit=1000.0,
            actuator_velocity_limit=0.0,
            stiffness=10000.0,
            damping=1000.0,
            armature=0.03,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_.*_joint"],
            joint_effort_limit=1000.0,
            actuator_effort_limit=1000.0,
            actuator_velocity_limit=0.0,
            stiffness=1e6,
            damping=1e5,
            armature=0.03,
        ),
        "head": IdealPDActuatorCfg(
            joint_names_expr=["head_.*_joint"],
            actuator_effort_limit=50.0,
            actuator_velocity_limit=10.0,
            stiffness=150.0,
            damping=10.0,
            armature=0.03,
            friction=0.03,
        ),
        "arms": IdealPDActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_.*_joint",
            ],
            actuator_effort_limit={
                ".*_shoulder_pitch_joint": 220.0,
                ".*_shoulder_roll_joint": 154.0,
                ".*_shoulder_yaw_joint": 154.0,
                ".*_elbow_joint": 154.0,
                ".*_wrist_roll_joint": 154.0,
                ".*_wrist_pitch_joint": 125.0,
                ".*_wrist_yaw_joint": 125.0,
            },
            actuator_velocity_limit={
                ".*_shoulder_pitch_joint": 28.0,
                ".*_shoulder_roll_joint": 34.0,
                ".*_shoulder_yaw_joint": 34.0,
                ".*_elbow_joint": 34.0,
                ".*_wrist_roll_joint": 34.0,
                ".*_wrist_pitch_joint": 50.0,
                ".*_wrist_yaw_joint": 50.0,
            },
            stiffness={
                ".*_shoulder_.*_joint": 150.0,
                ".*_elbow_joint": 150.0,
                ".*_wrist_.*_joint": 50.0,
            },
            damping={
                ".*_shoulder_.*_joint": 10.0,
                ".*_elbow_joint": 10.0,
                ".*_wrist_.*_joint": 3.0,
            },
            armature={".*_shoulder_.*": 0.03, ".*_elbow_.*": 0.03, ".*_wrist_.*_joint": 0.03},
            friction=0.03,
        ),
        "hands": IdealPDActuatorCfg(
            joint_names_expr=[".*_thumb_.*", ".*_index_.*", ".*_middle_.*", ".*_ring_.*", ".*_pinky_.*"],
            # Grasp vs tunneling tradeoff (IdealPD, torque capped by effort_limit):
            #   20/2  -> contact wins, but fingers often cannot hold the apple
            #   40/5  -> grasp succeeds more, but fingers tunnel into the apple
            #   28/3  -> middle ground; keep actuator_effort_limit=5 so peak force stays bounded
            actuator_effort_limit=5.0,
            actuator_velocity_limit=16.0,
            stiffness=28.0,
            damping=3.0,
            armature=0.03,
            friction=0.03,
        ),
    },
)
"""Unitree H2 humanoid with Sharpa Wave hands."""


LAZY_LOADER_PREFIX = os.path.dirname(lazy_loader.__file__) + os.sep

DEPRECATED_CONFIGS = {
    "G1_LEGACY_CFG": (G1_LEGACY_CFG, "G1_CFG"),
    "G1_LEGACY_MINIMAL_CFG": (G1_LEGACY_MINIMAL_CFG, "G1_MINIMAL_CFG"),
    "G1_29DOF_CFG": (G1_HIGH_PD_CFG, "G1_HIGH_PD_CFG"),
}

# Only deprecated names need to go through __getattr__.
del G1_LEGACY_CFG, G1_LEGACY_MINIMAL_CFG
__all__ = [name for name in globals() if "_CFG" in name] + list(DEPRECATED_CONFIGS)

if TYPE_CHECKING:
    G1_LEGACY_CFG: ArticulationCfg
    G1_LEGACY_MINIMAL_CFG: ArticulationCfg
    G1_29DOF_CFG: ArticulationCfg


def __getattr__(name: str) -> ArticulationCfg:
    if name not in DEPRECATED_CONFIGS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    cfg, replacement = DEPRECATED_CONFIGS[name]
    warnings.warn(
        f"{name} is deprecated and will be removed in 3.2. Use {replacement}.",
        DeprecationWarning,
        stacklevel=2,
        skip_file_prefixes=(LAZY_LOADER_PREFIX,),
    )
    return cfg
