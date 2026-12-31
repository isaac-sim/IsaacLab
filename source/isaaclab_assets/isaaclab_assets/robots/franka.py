# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Franka Emika robots.

The following configurations are available:

* :obj:`FRANKA_PANDA_CFG`: Shared flat asset for maintained Franka tasks
* :obj:`FRANKA_MINIMAL_CFG`: Shared asset with gripper-only colliders
* :obj:`FRANKA_PANDA_HIGH_PD_CFG`: Flat asset with stiffer PD control
* :obj:`FRANKA_PANDA_LEGACY_CFG`: Deprecated legacy asset and actuators, removed in 3.2
* :obj:`FRANKA_PANDA_LEGACY_HIGH_PD_CFG`: Deprecated legacy high-PD configuration, removed in 3.2
* :obj:`FRANKA_ROBOTIQ_GRIPPER_CFG`: Franka robot with a Robotiq 2F-85 gripper

Use ``FRANKA_PANDA_CFG`` for new code and select its solver variants for the chosen backend from
:obj:`FRANKA_PANDA_SOLVER_VARIANTS`.
Migrate ``FRANKA_PANDA_LEGACY_CFG`` to ``FRANKA_PANDA_CFG`` and
``FRANKA_PANDA_LEGACY_HIGH_PD_CFG`` to ``FRANKA_PANDA_HIGH_PD_CFG``.
Choose the solver and ``Colliders`` variants for your task, update actuator overrides from
``panda_shoulder`` and ``panda_forearm`` to ``panda_arm``, and account for the passive mimic
finger. Revalidate controllers and saved policies against the flat asset. Until their removal in 3.2,
the legacy configurations retain their original USD and actuator settings. The former
nested-instance ``franka_panda_nestedInstance.usda`` remains available as an explicit USD-path override.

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
from isaaclab.utils import clone
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

##
# Configuration
##

FRANKA_PANDA_SOLVER_VARIANTS: dict[str, dict[str, str]] = {
    "physx": {"PhysX": "Enabled", "MuJoCo": "Disabled", "Newton": "Disabled"},
    "mujoco": {"PhysX": "Disabled", "MuJoCo": "Enabled", "Newton": "Enabled"},
    "physx_newton": {"PhysX": "Enabled", "MuJoCo": "Disabled", "Newton": "Enabled"},
}
"""Solver variant selections of the Franka Panda asset, keyed by the payloads a backend loads.

The asset exposes one ``Enabled``/``Disabled`` variant set per solver runtime. ``physx`` serves the PhysX
backends, ``mujoco`` serves Newton with the MuJoCo Warp solver, which reads both the MuJoCo and the Newton
payload, and ``physx_newton`` serves the other Newton solvers that read PhysX schemas as a fallback. Never
enable ``PhysX`` together with ``MuJoCo``: the MuJoCo payload replaces the joint drives with MuJoCo actuators.
"""

FRANKA_PANDA_ARM_DRIVE_STIFFNESS = {"panda_joint[1-2]": 1000.0, "panda_joint[3-4]": 750.0, "panda_joint[5-7]": 300.0}
"""Arm drive stiffness [N*m/rad] authored in the asset's shared physics payload."""

FRANKA_PANDA_ARM_DRIVE_DAMPING = {"panda_joint[1-2]": 20.0, "panda_joint[3-4]": 4.0, "panda_joint[5-7]": 2.0}
"""Arm drive damping [N*m*s/rad] authored in the asset's shared physics payload.

The Newton payload authors stiffer standalone gains, so configurations that enable it without the MuJoCo
payload set these values explicitly to keep the shared gains.
"""

_FRANKA_PANDA_LEGACY_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd",
        activate_contact_sensors=False,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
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
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/franka_panda.usda",
        variants={**FRANKA_PANDA_SOLVER_VARIANTS["physx"], "Colliders": "primitives"},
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

The flat asset contains PhysX, MuJoCo and Newton solver variants and gripper-only, primitive, and convex-hull
collider variants. Full primitive arm and gripper collisions are enabled by default. Explicit solver properties keep
the actuator contract consistent across physics payloads. Only the leading finger has an active drive;
the authored mimic constraint moves the passive follower. The standalone configuration selects the PhysX
payload by default; direct Newton consumers must select ``FRANKA_PANDA_SOLVER_VARIANTS["mujoco"]`` explicitly.
"""


FRANKA_MINIMAL_CFG = clone(FRANKA_PANDA_CFG)
FRANKA_MINIMAL_CFG.spawn.variants["Colliders"] = "gripper_only"
"""Configuration of Franka with only hand and fingertip collision geometry.

This configuration shares the main USD, inertial properties, actuators, and backend payloads.
Use it when arm contacts are not required to reduce collision-processing cost. Policies must be
qualified for the selected collision scope.
"""


FRANKA_PANDA_HIGH_PD_CFG = clone(FRANKA_PANDA_CFG)
FRANKA_PANDA_HIGH_PD_CFG.spawn.rigid_props.disable_gravity = True
FRANKA_PANDA_HIGH_PD_CFG.actuators["panda_arm"].stiffness = 400.0
FRANKA_PANDA_HIGH_PD_CFG.actuators["panda_arm"].damping = 80.0
"""Configuration of Franka Emika Panda robot with stiffer PD control.

This configuration is useful for task-space control using differential IK.
"""


FRANKA_ROBOTIQ_GRIPPER_CFG = clone(_FRANKA_PANDA_LEGACY_CFG)
# The asset is the Isaac Sim Franka with the Isaac Lab arm inertias; its Robotiq gripper variant
# sits on the flange ``panda_link8`` with rubber finger pads.
FRANKA_ROBOTIQ_GRIPPER_CFG.spawn.usd_path = (
    f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Robotiq/franka_robotiq_2F_85.usd"
)
FRANKA_ROBOTIQ_GRIPPER_CFG.spawn.variants = {"Gripper": "Robotiq_2F_85"}
# PhysX switches gravity off per body, while Newton reads gravity switches only on the physics scene, so MuJoCo Warp
# compensates gravity on the bodies instead.
FRANKA_ROBOTIQ_GRIPPER_CFG.spawn.rigid_props = [
    PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
    MujocoRigidBodyCfg(gravcomp=1.0),
]
FRANKA_ROBOTIQ_GRIPPER_CFG.init_state.joint_pos = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.569,
    "panda_joint3": 0.0,
    "panda_joint4": -2.810,
    "panda_joint5": 0.0,
    "panda_joint6": 3.037,
    "panda_joint7": 0.741,
    "finger_joint": 0.0,
    ".*_inner_finger_joint": 0.0,
    ".*_inner_finger_knuckle_joint": 0.0,
    ".*_outer_.*_joint": 0.0,
}
FRANKA_ROBOTIQ_GRIPPER_CFG.init_state.pos = (-0.85, 0, 0.76)
FRANKA_ROBOTIQ_GRIPPER_CFG.actuators = {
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
}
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
        f"{name} is deprecated and will be removed in 3.2. Use {replacement} and review the flat asset's physics,"
        " colliders, and actuator groups.",
        DeprecationWarning,
        stacklevel=2,
        skip_file_prefixes=(_LAZY_LOADER_PREFIX,),
    )
    return cfg


def __dir__() -> list[str]:
    return sorted(set(globals()) | _DEPRECATED_CONFIGS.keys())
