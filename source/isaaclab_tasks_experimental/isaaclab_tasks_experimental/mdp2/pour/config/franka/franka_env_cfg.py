# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka pours granular media from a grasped cup into a stationary receiver."""

import math

import numpy as np
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.assets import MPMObjectCfg
from isaaclab_newton.physics import MJWarpSolverCfg, MPMSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.sim.schemas import MujocoJointCfg, NewtonArticulationCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs.reset import BetaSamplingScoreCfg, ResetStateSamplerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.schemas import MassCfg, UsdPhysicsRigidBodyCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg

from isaaclab_tasks.utils import PresetCfg
from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG

from ... import mdp as pour
from ... import reset as starts
from ...mdp import MPM_COLLIDER_MARGIN, SOURCE_CUP_GEOMETRY, TCP_OFFSET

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
    """Return cup-local grid bounds [m] for a fraction of the cavity height rounded to whole layers."""
    if not 0.0 < fill_level <= 1.0:
        raise ValueError("fill_level must be in (0, 1].")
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


GRIPPER_CLOSE_POSITION = 0.021

robot = mdp2.Entity("robot")
scene = mdp2.Entity("scene")
source_cup = mdp2.Entity("source_cup")
target_cup = mdp2.Entity("target_cup")
arm = robot.joints("panda_joint.*")
fingers = robot.joints("panda_finger_joint.*")
hand = robot.bodies(TCP_BODY_NAME)
HAND = {"body_link_pose_w": robot.body_link_pose_w, "body_ids": hand}
GRASP = {**HAND, "cup_pose_w": source_cup.root_link_pose_w}


@configclass
class ActionsCfg:
    """Filtered joint deltas and one symmetric finger command."""

    arm_action = mdp2.Action(
        pour.arm_delta,
        inputs={"joint_pos": robot.joint_pos, "joint_ids": arm, "episode_length": mdp2.episode_length},
        outputs={"joint_pos_target": robot.joint_pos_target},
        params={"scale": 0.03, "alpha": 0.2},
    )
    gripper_action = mdp2.Action(
        pour.gripper,
        inputs={"joint_ids": fingers},
        outputs={"joint_pos_target": robot.joint_pos_target},
        params={
            "open_position": GRIPPER_OPEN_POSITION,
            "close_position": GRIPPER_CLOSE_POSITION,
            "alpha": 1.0 - 0.8 ** (1.0 / 3.0),
        },
        rate=mdp2.ActionRate.CONTROL,
    )


@configclass
class PolicyCfg:
    """Joint, grasp, and cup state visible to the actor."""

    arm_q = mdp.joint_pos_rel(arm, scale=0.3)
    arm_qd = mdp.joint_vel_rel(arm, scale=0.05)
    time_remaining = mdp2.Observation(
        pour.time_remaining,
        inputs={"episode_length": mdp2.episode_length},
        params={"episode_length_s": mdp2.episode_length_s, "step_dt": mdp2.step_dt},
    )
    pour_target_fraction = mdp2.Observation(mdp.value, inputs={"value": mdp2.commands.target})
    tcp_pose = mdp2.Observation(
        pour.tool_pose,
        inputs={**HAND, "root_link_pose_w": robot.root_link_pose_w},
        params={"tcp_offset": TCP_OFFSET},
    )
    cup_pose = mdp2.Observation(
        pour.cup_pose, inputs={"pose_w": source_cup.root_link_pose_w, "env_origins": scene.env_origins}
    )
    target_pose = mdp2.Observation(
        pour.cup_pose, inputs={"pose_w": target_cup.root_link_pose_w, "env_origins": scene.env_origins}
    )
    tcp_to_grasp_position_c = mdp2.Observation(
        pour.tcp_to_grasp, inputs=GRASP, params={"tcp_offset": TCP_OFFSET}, scale=10.0
    )
    grasp_to_tcp_quat = mdp2.Observation(pour.grasp_to_tcp_quat, inputs=GRASP)
    target_position_c = mdp2.Observation(
        pour.target_position,
        inputs={"cup_pose_w": source_cup.root_link_pose_w, "target_pose_w": target_cup.root_link_pose_w},
        scale=5.0,
    )
    finger_position = mdp2.Observation(
        mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": fingers}, scale=25.0
    )
    finger_velocity = mdp2.Observation(
        mdp.joint_vel, inputs={"joint_vel": robot.joint_vel, "joint_ids": fingers}, scale=5.0
    )
    gripper_target = mdp2.Observation(
        mdp.joint_pos,
        inputs={"joint_pos": robot.joint_pos_target, "joint_ids": robot.joints("panda_finger_joint1")},
        scale=25.0,
    )
    gripper_contact = mdp2.Observation(
        pour.contact,
        inputs={"joint_pos": robot.joint_pos, "joint_pos_target": robot.joint_pos_target, "joint_ids": fingers},
        scale=250.0,
    )
    last_action = mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}, scale=0.2)


JOINTS = {"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel, "joint_pos_target": robot.joint_pos_target}
CUP_STATE = {
    "source_pose": source_cup.root_link_pose_w,
    "source_vel": source_cup.root_com_vel_w,
    "target_pose": target_cup.root_link_pose_w,
    "target_vel": target_cup.root_com_vel_w,
}
STATE = {**JOINTS, **CUP_STATE, "reset_info": mdp2.commands.reset_info}


def _stage(
    goal: float,
    *,
    approach: tuple[float, float, float] | None = None,
    lift: tuple[float, float] = (0.0, 0.0),
    roll: tuple[float, float] = (0.0, 0.0),
    radius: tuple[float, float] = (0.16, 0.33),
    close: bool = False,
) -> mdp2.TaskCfg:
    """Propose an arm pose first, then place both cups from forward kinematics.

    The approach gives the minimum and maximum forward distance and lateral jitter [m]. Omit it to start
    grasping. Lift interpolates the table and raised arm poses. Roll is in degrees, receiver radius in meters.
    """
    held = approach is None
    width = SOURCE_CUP_GEOMETRY.outer_half_extents[1]
    opening = width if held else (width + 0.002 if close else GRIPPER_OPEN_POSITION)
    tool = {**HAND, "env_origins": scene.env_origins}
    return mdp2.TaskCfg(
        commands={"reset_info": mdp2.Command(starts.reset_info, params={"goal": goal, "held": held})},
        events={
            "arm": mdp2.Event(
                starts.arm,
                outputs=JOINTS,
                params={
                    "lift": lift,
                    "roll": roll,
                    "opening": opening,
                    "target": GRIPPER_CLOSE_POSITION if held or close else opening,
                },
            ),
            "cups": mdp2.Event(
                starts.cups,
                inputs=tool,
                outputs=CUP_STATE,
                params={"held": held, "approach": approach or (0.0, 0.0, 0.0), "radius": radius},
            ),
        },
        quantities={"penetration": mdp2.Quantity(starts.robot_penetration)},
        terminations={
            "invalid": mdp2.Termination(
                starts.invalid,
                inputs={
                    **tool,
                    "source": CUP_STATE["source_pose"],
                    "target": CUP_STATE["target_pose"],
                    "penetration": mdp2.quantities.penetration,
                },
                params={"held": held},
            )
        },
    )


STAGES = {
    "reach": _stage(0.20, approach=(0.12, 0.26, 0.08), lift=(0.0, 0.60), roll=(-30.0, 30.0)),
    "approach": _stage(0.20, approach=(0.025, 0.10, 0.0)),
    "align": _stage(0.32, approach=(0.005, 0.025, 0.0)),
    "close": _stage(0.50, approach=(0.001, 0.010, 0.0), close=True),
    "lift": _stage(0.50, lift=(0.06, 0.32), roll=(-8.0, 8.0)),
    "carry": _stage(0.75, lift=(0.45, 0.95), roll=(-15.0, 15.0), radius=(0.06, 0.25)),
    "tip": _stage(0.95, lift=(0.85, 1.0), roll=(25.0, 115.0), radius=(0.02, 0.08)),
    "pour": _stage(1.00, lift=(0.90, 1.0), roll=(125.0, 160.0), radius=(0.0, 0.02)),
}


# Training shares 256 starts per stage. Playback starts from the table.
TRAINING_STARTS = mdp.FromSources([mdp.FromTask(task, num_states=256, max_rolls=20000) for task in STAGES.values()])
TABLE_STARTS = mdp.FromTask(STAGES["reach"], num_states=32)


particles = mdp2.Entity("media")
CUPS = {"source": source_cup.root_link_pose_w, "target": target_cup.root_link_pose_w}
WORKSPACE = {"lower": (-1.0, -1.0, -1.10), "upper": (1.5, 1.0, 1.5)}


@configclass
class CommandsCfg:
    """Delivery target, progress goal and initial grasp state."""

    target = mdp2.Command(pour.target_fraction, params={"fraction": 0.70})
    reset_info = mdp2.Command(starts.reset_info)


@configclass
class QuantitiesCfg:
    """Particle statistics, safety checks and progress shared by rewards, observations and resets."""

    media = mdp2.Quantity(
        pour.summary,
        inputs={
            **CUPS,
            "positions": particles.nodal_pos_w,
            "velocities": particles.nodal_vel_w,
            "source_velocity": source_cup.root_link_vel_w,
            "origins": scene.env_origins,
        },
        params={**WORKSPACE, "margin": 0.003, "table_height": 0.0},
    )
    unsafe = mdp2.Quantity(
        pour.rigid_failure,
        inputs={
            **HAND,
            **CUPS,
            "joint_pos": robot.joint_pos,
            "joint_vel": robot.joint_vel,
            "limits": robot.joint_pos_limits,
            "origins": scene.env_origins,
            "velocity": source_cup.root_link_vel_w,
        },
        params={
            **WORKSPACE,
            "tcp_offset": TCP_OFFSET,
            "clearance": 0.001,
            "joint_margin": 0.05,
            "max_joint_speed": 20.0,
            "max_speed": 10.0,
            "max_spin": 50.0,
        },
    )
    failure = mdp2.Quantity(
        pour.failure,
        inputs={"rigid": mdp2.quantities.unsafe, "summary": mdp2.quantities.media},
        params={"max_spill": 0.10},
    )
    success = mdp2.Quantity(
        pour.success,
        inputs={
            "summary": mdp2.quantities.media,
            "failure": mdp2.quantities.failure,
            "fraction": mdp2.commands.target,
        },
    )
    learning = mdp2.Quantity(
        pour.learning,
        inputs={
            **HAND,
            "cup_pose_w": source_cup.root_link_pose_w,
            "target_pose_w": target_cup.root_link_pose_w,
            "joint_pos": robot.joint_pos,
            "joint_pos_target": robot.joint_pos_target,
            "joint_ids": fingers,
            "env_origins": scene.env_origins,
            "success": mdp2.quantities.success,
            "failure": mdp2.quantities.failure,
            "episode_length": mdp2.episode_length,
            "reset_info": mdp2.commands.reset_info,
        },
        params={"tcp_offset": TCP_OFFSET, "contact_min_deflection": 0.001, "step_dt": mdp2.step_dt},
        record="Curriculum/local_progress",
    )


@configclass
class MediaCfg:
    """Source cup velocity and particle statistics visible to the actor."""

    cup_velocity = mdp2.Observation(
        pour.cup_velocity,
        inputs={"velocity": source_cup.root_link_vel_w},
        params={"radius": 0.13, "speed": 0.5},
        clip=(-2.0, 2.0),
    )
    particles = mdp2.Observation(pour.features, inputs={"summary": mdp2.quantities.media}, clip=(-2.0, 2.0))


@configclass
class PrivilegedCfg:
    """Time without a grasp, normalized for the critic."""

    lost_grasp_dwell = mdp2.Observation(
        mdp.value, inputs={"value": mdp2.term_state("quantities.learning", "lost_grasp_dwell")}
    )


@configclass
class ObservationsCfg:
    """The actor reads policy and media observations. The critic also reads privileged observations."""

    policy: PolicyCfg = PolicyCfg()
    media: MediaCfg = MediaCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class RewardsCfg:
    """Terminal delivery and failure rewards plus action magnitude and rate penalties."""

    success = mdp2.Reward(
        pour.pulse, inputs={"value": mdp2.quantities.success}, params={"step_dt": mdp2.step_dt}, weight=5.0
    )
    action_magnitude = mdp2.Reward(mdp.action_l2, inputs={"actions": mdp2.last_action}, weight=-1.0e-4)
    action_rate = mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, weight=-1.0e-4)
    failure = mdp2.Reward(
        pour.pulse, inputs={"value": mdp2.quantities.failure}, params={"step_dt": mdp2.step_dt}, weight=-1.0
    )


@configclass
class TerminationsCfg:
    """End on failure, successful delivery or the episode time limit."""

    failure = mdp2.Termination(mdp.is_positive, inputs={"value": mdp2.quantities.failure})
    success = mdp2.Termination(mdp.is_true, inputs={"value": mdp2.progress.done})
    time_out = mdp2.TimeLimit(episode_length_s=12.0)


@configclass
class EventsCfg:
    """Restore a sampled start and refill the source cup before measuring progress."""

    reset = mdp2.Event(
        mdp.reset_to_states,
        inputs={
            "succeeded": mdp2.quantities.learning,
            "terminated": mdp2.terminated,
            "time_out": mdp2.time_out,
            "env_origins": scene.env_origins,
        },
        outputs=STATE,
        params={
            "source": TRAINING_STARTS,
            "shared": True,
            "sampler": ResetStateSamplerCfg(
                history_length=50,
                scores=[BetaSamplingScoreCfg(target=0.5, kappa=1.0)],
                uniform_weight=0.5,
            ),
        },
    )
    refill = mdp2.Event(
        starts.refill,
        inputs={"source_pose": source_cup.root_link_pose_w},
        outputs={"positions": particles.nodal_pos_w, "velocities": particles.nodal_vel_w},
        # Run forward kinematics before the progress term measures the initial grasp.
        commit=True,
    )


@configclass
class FrankaPourTaskCfg(mdp2.TaskCfg):
    """Declare the pouring task with safe delivery as its success condition."""

    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    done = mdp2.quantities.success


@configclass
class FrankaPourEnvCfg(MDP2RLEnvCfg):
    """PPO from validated starts with adaptive replay and a sparse transfer reward."""

    scene: PourSceneCfg = PourSceneCfg(num_envs=2, env_spacing=2.5)
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        visualizer_cfgs=VisualizerCfg(
            eye=(1.4, 1.4, 0.9),
            lookat=(0.5, 0.0, 0.1),
            backend=MultiBackendVisualizerCfg(),
            cameras=[TrackingCameraCfg(eye=(1.4, 1.4, 0.9), lookat=(0.5, 0.0, 0.1))],
        )
    )
    grasp_contact_ke: float = 1.0e5
    grasp_contact_kd: float = 5.0e2
    grasp_contact_kf: float = 1.0e3
    collider_margin: float = 0.002
    """Contact margin [m] for the receiver's rigid box. Particle contacts use ``MPM_COLLIDER_MARGIN``."""

    particle_max_velocity: float = 10.0
    task: FrankaPourTaskCfg = FrankaPourTaskCfg()
    decimation: int = 4

    def __post_init__(self) -> None:
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = True
        self.sim.physics = PourPhysicsCfg()

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 1
        params = self.task.events.reset.params
        params["sampler"] = None
        if not isinstance(params["source"], mdp.FromFile):
            params["source"] = TABLE_STARTS
