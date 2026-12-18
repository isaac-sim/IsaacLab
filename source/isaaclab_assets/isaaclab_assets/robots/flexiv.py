# Copyright (c) 2026-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Configuration for the Flexiv Rizon robots.

The following configurations are available:

* :obj:`FLEXIV_RIZON4S_CFG`: The Flexiv Rizon 4s arm without a gripper.
* :obj:`FLEXIV_RIZON4S_GRAV_GRIPPER_CFG`: The Flexiv Rizon 4s arm with Grav gripper.
* :obj:`FLEXIV_RIZON4S_SHARPA_WAVE_CFG`: The Flexiv Rizon 4s arm with Sharpa Wave dexterous hand.

Reference: https://www.flexiv.com/product/rizon
"""

from dataclasses import MISSING, dataclass
from pathlib import Path

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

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


FLEXIV_RIZON4S_SHARPA_WAVE_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=MISSING,
        articulation_props=[prop.replace() for prop in FLEXIV_RIZON4S_CFG.spawn.articulation_props],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={**FLEXIV_RIZON4S_CFG.init_state.joint_pos, "right_.*": 0.0},
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
    ),
    actuators={
        **{
            name: actuator.replace(friction=None, armature=None)
            for name, actuator in FLEXIV_RIZON4S_CFG.actuators.items()
        },
        "hand": ImplicitActuatorCfg(joint_names_expr=["right_.*"], stiffness=None, damping=None),
    },
)
"""Configuration of Flexiv Rizon 4s arm with Sharpa Wave dexterous hand using implicit actuator models.

Reuses the arm actuators and articulation settings (self-collisions disabled) from :obj:`FLEXIV_RIZON4S_CFG`
and adds an implicit actuator group for the Sharpa Wave hand joints (``right_.*``). The hand's per-joint
stiffness, damping, armature, friction, and effort and velocity limits are read from the USD, which carries
Sharpa's published values for the real hand. Use
:func:`load_flexiv_rizon4s_sharpa_wave_assets` to resolve the downloaded ``rizon4s_sharpa_wave.usda`` and
hydroelastic pad paths, then set ``usd_path`` with ``spawn.replace(usd_path=...)`` so the articulation
settings are kept.
"""


@dataclass(frozen=True)
class FlexivSharpaWaveAssets:
    """Resolved local paths for the ``flexiv_rizon4s_sharpa_wave`` Newton asset bundle."""

    root_dir: Path
    """Root directory of the downloaded asset bundle."""

    usd_path: Path
    """Structured USD articulation file (``usd_structured/rizon4s_sharpa_wave.usda``)."""

    finger_mesh_path: Path
    """Pre-baked elastomer surface mesh ``.npz`` for the four fingers."""

    finger_sdf_path: Path
    """Pre-baked Newton SDF file for the four fingers."""

    thumb_mesh_path: Path
    """Pre-baked elastomer surface mesh ``.npz`` for the thumb."""

    thumb_sdf_path: Path
    """Pre-baked Newton SDF file for the thumb."""

    taxel_layouts_path: Path
    """Taxel positions, normals, and 2D grid masks ``.npz`` for finger and thumb pads."""


def load_flexiv_rizon4s_sharpa_wave_assets(ref: str | None = None) -> FlexivSharpaWaveAssets:
    """Download (or reuse from cache) the ``flexiv_rizon4s_sharpa_wave`` Newton asset bundle.

    Args:
        ref: Optional git ref override for ``newton.utils.download_asset``. Defaults to Newton's pinned revision.

    Returns:
        :class:`FlexivSharpaWaveAssets` with resolved local paths for the robot USD and hydroelastic pad assets.
    """
    import newton.utils

    root = Path(newton.utils.download_asset("flexiv_rizon4s_sharpa_wave", ref=ref))
    pads_dir = root / "pads"
    return FlexivSharpaWaveAssets(
        root_dir=root,
        usd_path=root / "usd_structured" / "rizon4s_sharpa_wave.usda",
        finger_mesh_path=pads_dir / "4f_mesh.npz",
        finger_sdf_path=pads_dir / "4f.newton_sdf.npz",
        thumb_mesh_path=pads_dir / "thumb_mesh.npz",
        thumb_sdf_path=pads_dir / "thumb.newton_sdf.npz",
        taxel_layouts_path=pads_dir / "taxel_layouts.npz",
    )
