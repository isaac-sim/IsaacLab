# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Franka Emika robots.

The following configurations are available:

* :obj:`FRANKA_PANDA_CFG`: Panda arm with the Panda hand welded at spawn time
* :obj:`FRANKA_MINIMAL_CFG`: Shared asset with gripper-only colliders
* :obj:`FRANKA_PANDA_HIGH_PD_CFG`: Panda arm and hand with stiffer PD control
* :obj:`FRANKA_PANDA_LEGACY_CFG`: Deprecated legacy asset and actuators, removed in 3.2
* :obj:`FRANKA_PANDA_LEGACY_HIGH_PD_CFG`: Deprecated legacy high-PD configuration, removed in 3.2
* :obj:`FRANKA_PANDA_MENAGERIE_CFG`: Menagerie actuator configuration
* :obj:`FRANKA_ROBOTIQ_GRIPPER_CFG`: Franka robot with a Robotiq 2F-85 gripper

Use ``FRANKA_PANDA_CFG`` for new code and select its ``Physics`` variant for the chosen backend.
The separate Panda hand asset is welded to ``panda_link7``. For a robot spawned at
``Robot``, the hand body is at ``Robot/Gripper/panda_hand``.
Migrate ``FRANKA_PANDA_LEGACY_CFG`` to ``FRANKA_PANDA_CFG`` and
``FRANKA_PANDA_LEGACY_HIGH_PD_CFG`` to ``FRANKA_PANDA_HIGH_PD_CFG``.
Choose the ``Physics`` and ``Colliders`` variants for your task, update actuator overrides from
``panda_shoulder`` and ``panda_forearm`` to ``panda_arm``, and account for the passive mimic
finger. Revalidate controllers and saved policies against the assembled robot. Until their removal in 3.2,
the legacy configurations retain their original USD and actuator settings. To use the former
nested-instance ``franka_panda_nestedInstance.usda``, replace the spawner with a ``UsdFileCfg`` for that file.

Reference: https://github.com/frankaemika/franka_ros
"""

import os as _os
import warnings as _warnings
from typing import TYPE_CHECKING as _TYPE_CHECKING

import lazy_loader as _lazy_loader
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg, NewtonArticulationCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import clone
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_CONSOLIDATED_ASSET_DIR

##
# Configuration
##

# Keep the legacy self-collision behavior for Menagerie and Robotiq.
_SELF_COLLIDING_ARTICULATION_PROPS = [
    PhysxArticulationCfg(
        enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=0
    ),
    NewtonArticulationCfg(self_collision_enabled=True),
]

_FRANKA_PANDA_LEGACY_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots_Multiphysics/FrankaRobotics/FrankaEmika/panda_instanceable/panda_instanceable.usda",
        activate_contact_sensors=False,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=_SELF_COLLIDING_ARTICULATION_PROPS,
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "panda_joint1": 0.0,
            "panda_joint2": -0.569,
            "panda_joint3": 0.0,
            "panda_joint4": -2.810,
            "panda_joint5": 0.0,
            "panda_joint6": 3.037,
            "panda_joint7": 0.741,
            "panda_finger_joint.*": 0.04,
        },
    ),
    actuators={
        "panda_shoulder": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-4]"],
            joint_effort_limit=87.0,
            stiffness=80.0,
            damping=4.0,
            armature=1e-3,
        ),
        "panda_forearm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[5-7]"],
            joint_effort_limit=12.0,
            stiffness=80.0,
            damping=4.0,
            armature=1e-3,
        ),
        "panda_hand": ImplicitActuatorCfg(
            joint_names_expr=["panda_finger_joint.*"],
            joint_effort_limit=200.0,
            stiffness=2e3,
            damping=1e2,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of the legacy Franka Emika Panda robot asset."""


_FRANKA_PANDA_LEGACY_HIGH_PD_CFG = clone(_FRANKA_PANDA_LEGACY_CFG)
_FRANKA_PANDA_LEGACY_HIGH_PD_CFG.spawn.rigid_props.disable_gravity = True
for actuator in ("panda_shoulder", "panda_forearm"):
    _FRANKA_PANDA_LEGACY_HIGH_PD_CFG.actuators[actuator].stiffness = 400.0
    _FRANKA_PANDA_LEGACY_HIGH_PD_CFG.actuators[actuator].damping = 80.0
"""Configuration of the legacy Franka Emika Panda robot with stiffer PD control."""


FRANKA_PANDA_CFG = ArticulationCfg(
    spawn=sim_utils.AssemblyCfg(
        base=sim_utils.UsdFileCfg(
            usd_path=f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/FrankaEmika/franka_panda_arm.usda",
            variants={"Colliders": "primitives"},
        ),
        parts={
            "Gripper": sim_utils.PartCfg(
                asset=sim_utils.UsdFileCfg(
                    usd_path=f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/FrankaEmika/panda_hand.usda",
                    variants={"Colliders": "primitives"},
                ),
                parent_mount="/.*/flange",
            )
        },
        activate_contact_sensors=False,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=clone(_FRANKA_PANDA_LEGACY_CFG.init_state),
    actuators={
        "panda_arm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-7]"],
            joint_effort_limit={"panda_joint[1-4]": 87.0, "panda_joint[5-7]": 12.0},
            joint_velocity_limit={"panda_joint[1-4]": 20.0, "panda_joint[5-7]": 25.0},
            stiffness=None,
            damping=None,
            viscous_friction=0.0,
        ),
        "panda_hand": ImplicitActuatorCfg(
            joint_names_expr=["panda_finger_joint1"],
            joint_effort_limit=200.0,
            stiffness=None,
            damping=None,
            viscous_friction=0.0,
        ),
        "panda_finger2_passive": ImplicitActuatorCfg(
            joint_names_expr=["panda_finger_joint2"],
            joint_effort_limit=200.0,
            stiffness=0.0,
            damping=0.0,
            viscous_friction=0.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of the Franka Emika Panda robot.

The separate Panda hand is welded to ``panda_link7`` at spawn time, with its body at
``Robot/Gripper/panda_hand``. The arm and hand share OvPhysX and MuJoCo backend variants plus
gripper-only, primitive, and convex-hull collider variants. Full primitive arm and gripper collisions
are enabled by default. Explicit solver properties keep the actuator contract consistent across backend
payloads. Only the leading finger has an active drive. The authored mimic constraint moves the passive
follower. The standalone assembly uses the USD files' default ``physx`` selection. Tasks using
MuJoCo payloads select ``mujoco`` on both units.
"""


FRANKA_MINIMAL_CFG = clone(FRANKA_PANDA_CFG)
FRANKA_MINIMAL_CFG.spawn.base.variants["Colliders"] = "gripper_only"
FRANKA_MINIMAL_CFG.spawn.parts["Gripper"].asset.variants["Colliders"] = "gripper_only"
"""Configuration of Franka with only hand and fingertip collision geometry.

This configuration uses the same Panda arm and welded hand as :obj:`FRANKA_PANDA_CFG`.
Use it when arm contacts are not required to reduce collision-processing cost. Policies must be
qualified for the selected collision scope.
"""


FRANKA_PANDA_HIGH_PD_CFG = clone(FRANKA_PANDA_CFG)
FRANKA_PANDA_HIGH_PD_CFG.spawn.rigid_props.disable_gravity = True
FRANKA_PANDA_HIGH_PD_CFG.actuators["panda_arm"].stiffness = 400.0
FRANKA_PANDA_HIGH_PD_CFG.actuators["panda_arm"].damping = 80.0
"""Configuration of Franka Emika Panda robot with stiffer PD control.

This configuration uses the same Panda arm and welded hand as :obj:`FRANKA_PANDA_CFG`
for task-space control using differential IK.
"""


FRANKA_PANDA_MENAGERIE_CFG = FRANKA_PANDA_CFG.replace(
    spawn=FRANKA_MINIMAL_CFG.spawn.replace(articulation_props=_SELF_COLLIDING_ARTICULATION_PROPS),
    actuators={
        "panda_arm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-7]"],
            joint_velocity_limit={"panda_joint[1-4]": 20.0, "panda_joint[5-7]": 25.0},
            stiffness=None,
            damping=None,
        ),
        "panda_hand": ImplicitActuatorCfg(
            joint_names_expr=["panda_finger_joint.*"],
            stiffness=None,
            damping=None,
        ),
    },
)
"""Configuration of the Franka Emika Panda robot with Menagerie actuator settings."""


# Use the official gripper's rigid mimic variant and retain Lab's inner-finger friction.
FRANKA_ROBOTIQ_GRIPPER_CFG = FRANKA_PANDA_CFG.replace(
    spawn=FRANKA_PANDA_CFG.spawn.replace(
        base=FRANKA_PANDA_CFG.spawn.base.replace(variants={"Colliders": "convex_hulls"}),
        parts={
            "Gripper": FRANKA_PANDA_CFG.spawn.parts["Gripper"].replace(
                asset=sim_utils.UsdFileCfg(
                    usd_path=f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/Robots/Robotiq/2F-85/robotiq_2f_85.usda",
                    make_uninstanceable=True,
                    physics_material={
                        path: UsdPhysicsRigidBodyMaterialCfg(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)
                        for path in ("/left_inner_finger", "/right_inner_finger")
                    },
                ),
                parent_mount="/.*/robotiq_flange",
                mount="/base_link",
            ),
        },
        articulation_props=_SELF_COLLIDING_ARTICULATION_PROPS,
        # Newton gravity compensation keeps the same behavior as the per-body gravity override.
        rigid_props=[
            PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
            MujocoRigidBodyCfg(gravcomp=1.0),
        ],
    ),
    init_state=FRANKA_PANDA_CFG.init_state.replace(
        pos=(-0.85, 0, 0.76),
        joint_pos={
            **{
                name: pos
                for name, pos in FRANKA_PANDA_CFG.init_state.joint_pos.items()
                if name.startswith("panda_joint")
            },
            "finger_joint": 0.0,
            ".*_inner_finger_joint": 0.0,
            ".*_inner_finger_knuckle_joint": 0.0,
            ".*_outer_.*_joint": 0.0,
        },
    ),
    actuators={
        "panda_shoulder": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-4]"],
            joint_effort_limit=87.0,
            joint_velocity_limit=2.175,
            stiffness=1100.0,
            damping=80.0,
        ),
        "panda_forearm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[5-7]"],
            joint_effort_limit=12.0,
            joint_velocity_limit=2.61,
            stiffness=1000.0,
            damping=80.0,
        ),
        "gripper_drive": ImplicitActuatorCfg(
            joint_names_expr=["finger_joint"],  # "right_outer_knuckle_joint" is its mimic joint
            joint_effort_limit=1650,
            joint_velocity_limit=10.0,
            stiffness=17,
            damping=0.02,
        ),
        # enable the gripper to grasp in a parallel manner
        "gripper_finger": ImplicitActuatorCfg(
            joint_names_expr=[".*_inner_finger_joint"],
            joint_effort_limit=50,
            joint_velocity_limit=10.0,
            stiffness=0.2,
            damping=0.001,
        ),
        # set PD to zero for passive joints in close-loop gripper
        "gripper_passive": ImplicitActuatorCfg(
            joint_names_expr=[".*_inner_finger_knuckle_joint", "right_outer_knuckle_joint"],
            joint_effort_limit=1.0,
            joint_velocity_limit=10.0,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)
"""Configuration of the Franka Emika Panda robot with a Robotiq 2F-85 gripper."""


_LAZY_LOADER_PREFIX = _os.path.dirname(_lazy_loader.__file__) + _os.sep

_DEPRECATED_CONFIGS = {
    "FRANKA_PANDA_LEGACY_CFG": (_FRANKA_PANDA_LEGACY_CFG, "FRANKA_PANDA_CFG"),
    "FRANKA_PANDA_LEGACY_HIGH_PD_CFG": (_FRANKA_PANDA_LEGACY_HIGH_PD_CFG, "FRANKA_PANDA_HIGH_PD_CFG"),
}

if _TYPE_CHECKING:
    FRANKA_PANDA_LEGACY_CFG: ArticulationCfg
    FRANKA_PANDA_LEGACY_HIGH_PD_CFG: ArticulationCfg

# Preserve wildcard imports from this module during the deprecation window.
__all__ = [name for name in globals() if not name.startswith("_")] + list(_DEPRECATED_CONFIGS)


def __getattr__(name: str) -> ArticulationCfg:
    if name not in _DEPRECATED_CONFIGS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    cfg, replacement = _DEPRECATED_CONFIGS[name]
    _warnings.warn(
        f"{name} is deprecated and will be removed in 3.2. Use {replacement} and review the assembled asset's physics,"
        " colliders, and actuator groups.",
        DeprecationWarning,
        stacklevel=2,
        skip_file_prefixes=(_LAZY_LOADER_PREFIX,),
    )
    return cfg


def __dir__() -> list[str]:
    return sorted(set(globals()) | _DEPRECATED_CONFIGS.keys())
