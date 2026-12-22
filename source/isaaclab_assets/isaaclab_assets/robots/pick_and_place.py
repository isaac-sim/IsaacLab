# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for a simple pick and place robot with a suction cup."""

from __future__ import annotations

from isaaclab_newton.sim.schemas import NewtonArticulationCfg, NewtonJointCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

##
# Configuration
##

PICK_AND_PLACE_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Tests/PickAndPlace/pick_and_place_robot.usd",
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False, max_depenetration_velocity=10.0, enable_gyroscopic_forces=True
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
        # Newton's default limit spring (1e4 N/m, 10 N*s/m) lets the 6 kg head run 0.2 m past its top limit.
        joint_drive_props={"/z_gantry/z_axis": [NewtonJointCfg(limit_stiffness=1.0e5, limit_damping=3.0e3)]},
        copy_from_source=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={
            "x_axis": 0.0,
            "y_axis": 0.0,
            "z_axis": 0.0,
        },
    ),
    actuators={
        "x_gantry": ImplicitActuatorCfg(
            joint_names_expr=["x_axis"],
            joint_effort_limit=400.0,
            joint_velocity_limit=10.0,
            stiffness=0.0,
            damping=10.0,
        ),
        "y_gantry": ImplicitActuatorCfg(
            joint_names_expr=["y_axis"],
            joint_effort_limit=400.0,
            joint_velocity_limit=10.0,
            stiffness=0.0,
            damping=10.0,
        ),
        "z_gantry": ImplicitActuatorCfg(
            joint_names_expr=["z_axis"],
            joint_effort_limit=400.0,
            joint_velocity_limit=10.0,
            stiffness=0.0,
            damping=10.0,
        ),
    },
)
"""Configuration for a simple pick and place robot with a suction cup."""
