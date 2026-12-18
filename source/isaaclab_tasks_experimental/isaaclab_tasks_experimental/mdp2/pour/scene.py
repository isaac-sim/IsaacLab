# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka, cup assets and the coupled MJWarp and MPM scene."""

from __future__ import annotations

import math

import numpy as np
from isaaclab_newton.assets import MPMObjectCfg
from isaaclab_newton.physics import MJWarpSolverCfg, MPMSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.sim.schemas import MujocoJointCfg, NewtonArticulationCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.schemas import MassCfg, UsdPhysicsRigidBodyCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

from isaaclab_tasks.utils import PresetCfg

from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG

from .geometry import MPM_COLLIDER_MARGIN, SOURCE_CUP_GEOMETRY

RIGID_ENTRY = "arm"
MPM_ENTRY = "media"

ARM_JOINT_NAMES = tuple(f"panda_joint{index}" for index in range(1, 8))
FINGER_JOINT_NAMES = ("panda_finger_joint1", "panda_finger_joint2")
_ARM_HOME = (
    -1.07505691,
    0.76868522,
    0.53213346,
    -2.93226814,
    2.50670838,
    1.40047050,
    0.21146376,
)
TCP_BODY_NAME = "panda_hand"
TCP_OFFSET = (0.0, 0.0, 0.107)
GRIPPER_OPEN_POSITION = 0.04
DEFAULT_FILL_LEVEL = 0.70
_MEDIA_FILL_RESOLUTION = 0.005
_MPM_VOXEL_SIZE = 0.015
_MPM_PARTICLES_PER_CELL = 2.0

# Link 5 uses three convex pieces. Each other arm link has one.
_ARM_COLLISION_PROXIES = {f"link{i}_c" for i in (0, 1, 2, 3, 4, 6, 7)} | {"link5_c0", "link5_c1", "link5_c2"}
_CUP_BODIES = ("{ENV_REGEX_NS}/SourceCup", "{ENV_REGEX_NS}/TargetCup")
SPILL_FLOOR_LABEL_PATTERN = r".*/SpillFloor$"


def spawn_franka_with_arm_collisions(
    prim_path: str,
    cfg: UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn the canonical Franka with writable convex-hull arm colliders."""
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    robot_prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    for root_prim in sim_utils.find_matching_prims(prim_path, stage=robot_prim.GetStage()):
        self_collision = root_prim.GetAttribute("newton:selfCollisionEnabled")
        if not self_collision or not self_collision.Set(True):
            raise RuntimeError(f"Franka asset at {root_prim.GetPath()} has no writable Newton self-collision flag.")

        proxy_roots = {
            prim.GetName(): prim.GetParent().GetPath()
            for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies())
            if prim.GetName() in _ARM_COLLISION_PROXIES and prim.GetParent().GetName() == prim.GetName()
        }
        if proxy_roots.keys() != _ARM_COLLISION_PROXIES:
            missing = sorted(_ARM_COLLISION_PROXIES.difference(proxy_roots))
            raise RuntimeError(f"Franka asset at {root_prim.GetPath()} is missing collision proxies: {missing}.")
        for proxy_root in proxy_roots.values():
            root_prim.GetStage().OverridePrim(proxy_root).SetInstanceable(False)
        for proxy_root in proxy_roots.values():
            collision_prim = root_prim.GetStage().GetPrimAtPath(proxy_root.AppendChild(proxy_root.name))
            UsdPhysics.CollisionAPI(collision_prim).GetCollisionEnabledAttr().Set(True)
    return robot_prim


def spawn_static_table(
    prim_path: str,
    cfg: UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Keep the stationary table's colliders without a rigid-body simulation state."""
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    table_prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    for root_prim in sim_utils.find_matching_prims(prim_path, stage=table_prim.GetStage()):
        for prim in Usd.PrimRange(root_prim):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
    return table_prim


def fill_bounds(fill_level: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Center a fill of the given fraction of the cavity height in the cup, quantized independently of MPM
    resolution. Returns the media grid bounds in the cup frame [m]."""
    cup = SOURCE_CUP_GEOMETRY
    spacing = _MEDIA_FILL_RESOLUTION
    clearance = max(spacing, MPM_COLLIDER_MARGIN)

    def layers(length: float) -> int:
        return 1 + math.floor((length - 2.0 * clearance) / spacing + 1.0e-9)

    width = layers(cup.inner_width) * spacing
    depth = layers(cup.inner_depth) * spacing
    height = max(1, math.floor(fill_level * layers(cup.cavity_depth) + 0.5)) * spacing
    lower = (-0.5 * width, -0.5 * depth, cup.bottom_thickness + clearance - 0.5 * spacing)
    # Newton rounds grid extents up. Bias exact float32 cell boundaries one step inward.
    upper = np.nextafter(np.array(lower) + (width, depth, height), lower, dtype=np.float32)
    return lower, tuple(upper.tolist())


_FILL_LOWER, _FILL_UPPER = fill_bounds(DEFAULT_FILL_LEVEL)


# The source is dynamic and the receiver is fixed. Both come from the same USD.
SOURCE_CUP_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/SourceCup",
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.0)),
    spawn=UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Contrib/MPM/Pour/franka_pour_cups.usda",
        variants={"cupType": "source"},
        mass_props=MassCfg(mass=0.05),
        rigid_props=UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=False),
        physics_material=RigidBodyMaterialBaseCfg(static_friction=2.0, dynamic_friction=2.0),
    ),
)
TARGET_CUP_CFG = replace(
    SOURCE_CUP_CFG,
    prim_path="{ENV_REGEX_NS}/TargetCup",
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, -0.18, 0.0)),
    spawn=replace(
        SOURCE_CUP_CFG.spawn,
        variants={"cupType": "target"},
        mass_props=None,
        rigid_props=UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True),
        physics_material=RigidBodyMaterialBaseCfg(static_friction=0.8, dynamic_friction=0.8),
    ),
)


@configclass
class PourSceneCfg(InteractiveSceneCfg):
    """Lift-table scene with resolved source cup, receiver, and MPM media."""

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.5, 0, 0], rot=[0, 0, 0.707, 0.707]),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd",
            func=spawn_static_table,
            make_uninstanceable=True,
        ),
    )
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, -1.05]),
        spawn=GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    robot = replace(FRANKA_PANDA_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    robot.spawn.variants = {"Physics": "mujoco", "Colliders": "convex_hulls"}
    robot.spawn.func = spawn_franka_with_arm_collisions
    # Both schema fragments must enable self-collision on the arm.
    next(
        frag for frag in robot.spawn.articulation_props if isinstance(frag, PhysxArticulationCfg)
    ).enabled_self_collisions = True
    next(
        frag for frag in robot.spawn.articulation_props if isinstance(frag, NewtonArticulationCfg)
    ).self_collision_enabled = True
    robot.actuators["panda_arm"].stiffness = {
        "panda_joint[1-2]": 1000.0,
        "panda_joint[3-4]": 750.0,
        "panda_joint[5-7]": 300.0,
    }
    robot.actuators["panda_arm"].damping = {"panda_joint[1-2]": 20.0, "panda_joint[3-4]": 4.0, "panda_joint[5-7]": 2.0}
    robot.spawn.joint_drive_props = MujocoJointCfg(actuatorgravcomp=True)
    robot.init_state.joint_pos.update(dict(zip(ARM_JOINT_NAMES, _ARM_HOME, strict=True)))
    robot.init_state.joint_pos["panda_finger_joint.*"] = GRIPPER_OPEN_POSITION

    source_cup: RigidObjectCfg = SOURCE_CUP_CFG
    target_cup: RigidObjectCfg = TARGET_CUP_CFG
    media: MPMObjectCfg = MPMObjectCfg(
        prim_path="{ENV_REGEX_NS}/Media",
        spawn=MPMGridCfg(
            lower=_FILL_LOWER,
            upper=_FILL_UPPER,
            voxel_size=_MPM_VOXEL_SIZE,
            particles_per_cell=_MPM_PARTICLES_PER_CELL,
            particle_placement="cell_center",
            jitter=0.3 * _MPM_VOXEL_SIZE / _MPM_PARTICLES_PER_CELL,
            material=MPMParticleMaterialCfg(
                density=1500.0,
                friction=0.7,
                yield_pressure=1.0e12,
                # Accumulating unused plastic volume changes can overflow during a pour.
                hardening_rate=0.0,
                softening_rate=0.0,
            ),
            visual_color=(0.85, 0.72, 0.45),
        ),
        init_state=MPMObjectCfg.InitialStateCfg(pos=SOURCE_CUP_CFG.init_state.pos),
    )


@configclass
class PourPhysicsCfg(PresetCfg):
    """Couple the arm and cups to the granular media through the two bowl colliders."""

    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=CouplerProxyCfg(
            entries=[
                CouplerEntryCfg(
                    name=RIGID_ENTRY,
                    solver_cfg=MJWarpSolverCfg(
                        use_mujoco_contacts=False,
                        integrator="implicitfast",
                        # njmax must exceed the maximum per-world constraint count.
                        njmax=2560,
                        nconmax=400,
                    ),
                    bodies=["{ENV_REGEX_NS}/Robot", *_CUP_BODIES],
                    include_static_shapes=True,
                    substeps=3,
                ),
                CouplerEntryCfg(
                    name=MPM_ENTRY,
                    solver_cfg=MPMSolverCfg(
                        voxel_size=_MPM_VOXEL_SIZE,
                        max_iterations=24,
                        collider_basis="pic27",
                        solver="jacobi",
                        separate_worlds=True,
                        # At most one active cell per particle: the default fill has 250 particles per world.
                        max_active_cells_per_world=256,
                    ),
                    bodies=[SPILL_FLOOR_LABEL_PATTERN],
                    all_particles=True,
                    include_child_joints=False,
                    in_place=True,
                ),
            ],
            proxies=[
                CouplerProxyMappingCfg(
                    source=RIGID_ENTRY,
                    destination=MPM_ENTRY,
                    bodies=list(_CUP_BODIES),
                    # Scale only MPM's proxy mass to prevent recoil from the payload in the 50 g cup.
                    mass_scale=1000.0,
                    # Sync colliders at the rigid solver's end pose to avoid feedback lag.
                    mode="staggered",
                    # Filter particle feedback to prevent oscillation of the light cup.
                    proxy_relaxation=0.1,
                    collision_pipeline=None,
                )
            ],
        ),
        collision_cfg=NewtonCollisionPipelineCfg(soft_contact_max=0),
        num_substeps=2,
    )
    default: NewtonCfg = newton_mjwarp
