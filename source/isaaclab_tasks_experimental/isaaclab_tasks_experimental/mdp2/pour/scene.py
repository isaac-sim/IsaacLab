# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka, cup assets and the coupled MJWarp and MPM scene."""

from __future__ import annotations

import math
import os
from typing import Literal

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

ROBOT_ASSET_PATH = "Robots/FrankaEmika/franka_panda.usda"
ROBOT_PHYSICS_PAYLOAD_SHA256 = "0dc38454f02ea14d9ddd2437995fdc7c4a65634443cacdcc2a04e3de25655e00"
RESET_DATASET_PATH = f"{ISAACLAB_NUCLEUS_DIR}/Contrib/MPM/Pour/reset_dataset.pt"
_CUPS_USD_PATH = os.environ.get(
    "ISAACLAB_FRANKA_POUR_CUPS_USD_PATH", f"{ISAACLAB_NUCLEUS_DIR}/Contrib/MPM/Pour/franka_pour_cups.usda"
)
_ROBOT_USD_PATH = os.environ.get("ISAACLAB_FRANKA_POUR_ROBOT_USD_PATH", f"{ISAACLAB_NUCLEUS_DIR}/{ROBOT_ASSET_PATH}")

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
_SOURCE_CUP_POSITION = (0.5, 0.0, 0.0)
_TARGET_CUP_POSITION = (0.5, -0.18, 0.0)
_SOURCE_CUP_MASS = 0.05
_SOURCE_CUP_GRASP_FRICTION = 2.0
_TARGET_CUP_FRICTION = 0.8
DEFAULT_FILL_LEVEL = 0.70
_MEDIA_FILL_RESOLUTION = 0.005
_MPM_VOXEL_SIZE = 0.015
_MPM_PARTICLES_PER_CELL = 2.0


def _cup_asset_cfg(
    name: Literal["Source", "Target"], position: tuple[float, float, float], friction: float
) -> RigidObjectCfg:
    """The source is dynamic and the receiver is fixed. Both come from the same USD."""
    source = name == "Source"
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}Cup",
        init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=(0.0, 0.0, 0.0, 1.0)),
        spawn=UsdFileCfg(
            usd_path=_CUPS_USD_PATH,
            variants={"cupType": name.lower()},
            mass_props=MassCfg(mass=_SOURCE_CUP_MASS) if source else None,
            rigid_props=UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=not source),
            physics_material=RigidBodyMaterialBaseCfg(static_friction=friction, dynamic_friction=friction),
        ),
    )


_ARM_COLLISION_PROXIES = frozenset(
    {
        "link0_c",
        "link1_c",
        "link2_c",
        "link3_c",
        "link4_c",
        "link5_c0",
        "link5_c1",
        "link5_c2",
        "link6_c",
        "link7_c",
    }
)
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
    """Center the fill volume in the cup and quantize its height independently of MPM resolution."""
    if not 0.0 < fill_level <= 1.0:
        raise ValueError(f"source_fill_level must lie in (0, 1], got {fill_level}.")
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
    robot.spawn.usd_path = _ROBOT_USD_PATH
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

    source_cup: RigidObjectCfg = _cup_asset_cfg("Source", _SOURCE_CUP_POSITION, _SOURCE_CUP_GRASP_FRICTION)
    target_cup: RigidObjectCfg = _cup_asset_cfg("Target", _TARGET_CUP_POSITION, _TARGET_CUP_FRICTION)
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
        init_state=MPMObjectCfg.InitialStateCfg(pos=_SOURCE_CUP_POSITION, rot=(0.0, 0.0, 0.0, 1.0)),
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
                    bodies=[
                        r"{ENV_REGEX_NS}/Robot",
                        r"{ENV_REGEX_NS}/SourceCup",
                        r"{ENV_REGEX_NS}/TargetCup",
                    ],
                    include_static_shapes=True,
                    substeps=3,
                ),
                CouplerEntryCfg(
                    name=MPM_ENTRY,
                    solver_cfg=MPMSolverCfg(
                        voxel_size=_MPM_VOXEL_SIZE,
                        grid_type="sparse",
                        grid_padding=0,
                        max_active_cell_count=-1,
                        strain_basis="P0",
                        transfer_scheme="apic",
                        max_iterations=24,
                        tolerance=1.0e-4,
                        warmstart_mode="auto",
                        velocity_basis="Q1",
                        collider_basis="pic27",
                        collider_velocity_mode="forward",
                        solver="jacobi",
                        separate_worlds=True,
                    ),
                    bodies=[SPILL_FLOOR_LABEL_PATTERN],
                    all_particles=True,
                    include_static_shapes=False,
                    include_child_joints=False,
                    substeps=1,
                    in_place=True,
                ),
            ],
            proxies=[
                CouplerProxyMappingCfg(
                    source=RIGID_ENTRY,
                    destination=MPM_ENTRY,
                    bodies=[r"{ENV_REGEX_NS}/SourceCup", r"{ENV_REGEX_NS}/TargetCup"],
                    # Represent the supported or grasp-constrained 50 g cup as 50 kg only in
                    # MPM's proxy view so the roughly 140 g payload cannot create unphysical recoil.
                    mass_scale=1000.0,
                    # Synchronize MPM colliders from the rigid solver's end pose so particle
                    # reactions do not lag behind a cup resting on the table.
                    mode="staggered",
                    # Filter particle feedback to prevent oscillation of the light cup.
                    proxy_relaxation=0.1,
                    collision_pipeline=None,
                )
            ],
            iterations=1,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(soft_contact_max=0),
        num_substeps=2,
        use_cuda_graph=True,
    )
    default: NewtonCfg = newton_mjwarp
