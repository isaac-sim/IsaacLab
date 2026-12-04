# Copyright (c) 2026-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Configuration for the Flexiv Rizon robots.

The following configurations are available:

* :obj:`FLEXIV_RIZON4S_CFG`: The Flexiv Rizon 4s arm without a gripper.
* :obj:`FLEXIV_RIZON4S_GRAV_GRIPPER_CFG`: The Flexiv Rizon 4s arm with Grav gripper.

Reference: https://www.flexiv.com/product/rizon
"""

from typing import TYPE_CHECKING

from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils import clone
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

if TYPE_CHECKING:
    from pxr import Usd


@clone
def _spawn_rizon4s_with_grav(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> "Usd.Prim":
    """Spawn the Grav gripper with equivalent mimic constraints referencing its independent driver."""
    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation, **kwargs)
    gripper_path = prim.GetPath().AppendPath("Grav_gripper")
    driver_path = gripper_path.AppendChild("finger_joint")
    # Newton does not support mimic chains. The right outer knuckle follows finger_joint with
    # unit multiplier and zero offset, so redirecting its followers to the driver preserves
    # their authored gearing and offsets.
    for joint_path in (
        "right_outer_knuckle/right_outer_finger_joint",
        "gripper_base/right_inner_knuckle_joint",
    ):
        joint = prim.GetStage().GetPrimAtPath(gripper_path.AppendPath(joint_path))
        joint.GetRelationship("physxMimicJoint:rotX:referenceJoint").SetTargets([driver_path])
    return prim


##
# Configuration
##

FLEXIV_RIZON4S_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/Flexiv/Rizon4s/rizon4s.usd",
        rigid_props=PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=1
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "joint1": 0.0,
            "joint2": -0.698,
            "joint3": 0.0,
            "joint4": 1.571,
            "joint5": 0.0,
            "joint6": 0.698,
            "joint7": 0.0,
        },
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
    ),
    actuators={
        "shoulder": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-2]"],
            joint_effort_limit=123.0,
            joint_velocity_limit=2.094,
            stiffness=6000.0,
            damping=108.5,
            friction=0.0,
            armature=0.0,
        ),
        "elbow": ImplicitActuatorCfg(
            joint_names_expr=["joint[3-4]"],
            joint_effort_limit=64.0,
            joint_velocity_limit=2.443,
            stiffness=4200.0,
            damping=90.7,
            friction=0.0,
            armature=0.0,
        ),
        "wrist": ImplicitActuatorCfg(
            joint_names_expr=["joint[5-7]"],
            joint_effort_limit=39.0,
            joint_velocity_limit=4.887,
            stiffness=1500.0,
            damping=54.2,
            friction=0.0,
            armature=0.0,
        ),
    },
)
"""Configuration of Flexiv Rizon 4s arm using implicit actuator models."""


FLEXIV_RIZON4S_GRAV_GRIPPER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        func=_spawn_rizon4s_with_grav,
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/Flexiv/Rizon4s/rizon4s_with_grav.usd",
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=1
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "joint1": 0.0,
            "joint2": -0.698,
            "joint3": 0.0,
            "joint4": 1.571,
            "joint5": 0.0,
            "joint6": 0.698,
            "joint7": 0.0,
            "finger_joint": 0.0,
            "left_outer_finger_joint": 0.0,
            "right_outer_finger_joint": 0.0,
        },
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
    ),
    actuators={
        "shoulder": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-2]"],
            joint_effort_limit=123.0,
            joint_velocity_limit=2.094,
            stiffness=1320.0,
            damping=72.0,
            friction=0.0,
            armature=0.0,
        ),
        "elbow": ImplicitActuatorCfg(
            joint_names_expr=["joint[3-4]"],
            joint_effort_limit=64.0,
            joint_velocity_limit=2.443,
            stiffness=600.0,
            damping=35.0,
            friction=0.0,
            armature=0.0,
        ),
        "wrist": ImplicitActuatorCfg(
            joint_names_expr=["joint[5-7]"],
            joint_effort_limit=39.0,
            joint_velocity_limit=4.887,
            stiffness=216.0,
            damping=29.0,
            friction=0.0,
            armature=0.0,
        ),
        "gripper_drive": ImplicitActuatorCfg(
            joint_names_expr=["finger_joint"],
            joint_effort_limit=200.0,
            joint_velocity_limit=0.6,
            stiffness=2e3,
            damping=1e1,
            friction=0.0,
            armature=0.0,
        ),
        "gripper_passive": ImplicitActuatorCfg(
            joint_names_expr=[".*_knuckle_joint"],
            joint_effort_limit=1.0,
            joint_velocity_limit=1.0,
            stiffness=0.0,
            damping=0.0,
            friction=0.0,
            armature=0.0,
        ),
    },
)
"""Configuration of Flexiv Rizon 4s arm with Grav gripper using implicit actuator models.

The Grav gripper is a parallel gripper with the following joint configuration:
- finger_joint: Main actuation joint (opened: 45 deg, closed: -8.88 deg)
- *_knuckle_joint: Passive/mimic joints (not directly actuated)

End effector body: right_finger_tip
"""
