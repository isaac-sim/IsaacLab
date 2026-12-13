# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stack: an arm stacks three cubes into a tower, the second on the first and the third on the second.

The arms share :data:`STACK_TASK`, :class:`StackSceneCfg`, and :class:`StackEnvCfg`.
"""

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import MISSING, mdp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg
from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs.reset import BetaSamplingScoreCfg, ResetStateSamplerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import PresetCfg

from . import mdp as stack
from . import reset

SIM_DT = 1 / 100
DECIMATION = 2
CUBE_SIZE = 0.04
CONTACT_MATERIAL = [
    UsdPhysicsRigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.8, restitution=0.0),
    NewtonMaterialCfg(
        torsional_friction=0.002, rolling_friction=0.0001, contact_stiffness=1.0e4, contact_damping=200.0
    ),
]


CUBE = sim_utils.CuboidCfg(
    size=(CUBE_SIZE,) * 3,
    rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
    mass_props=sim_utils.MassCfg(mass=0.05),
    physics_material=CONTACT_MATERIAL,
)


def cube(name: str, color: tuple[float, float, float], y: float) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=replace(CUBE, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, y, CUBE_SIZE / 2)),
    )


robot = mdp2.Entity("robot")
cube_1, cube_2, cube_3 = mdp2.Entity("cube_1"), mdp2.Entity("cube_2"), mdp2.Entity("cube_3")
scene = mdp2.Entity("scene")


@configclass
class StackSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = MISSING
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.8, 1.0, 0.04),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=CONTACT_MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.42, 0.3)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, -0.02)),
    )
    cube_1 = cube("Cube1", (0.05, 0.15, 0.8), -0.1)
    cube_2 = cube("Cube2", (0.8, 0.05, 0.05), 0.0)
    cube_3 = cube("Cube3", (0.05, 0.65, 0.1), 0.1)
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.8)),
        spawn=sim_utils.GroundPlaneCfg(),
    )
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=750.0))


@configclass
class StackPhysicsCfg(PresetCfg):
    ovphysx: OvPhysxCfg = OvPhysxCfg(gpu_max_rigid_patch_count=4 * 5 * 2**15, gpu_found_lost_pairs_capacity=2**26)

    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            solver="newton",
            integrator="implicitfast",
            njmax=256,
            nconmax=100,
            impratio=10.0,
            cone="elliptic",
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(broad_phase="explicit", reduce_contacts=True),
        default_shape_cfg=NewtonShapeCfg(margin=0.0, gap=0.0),
        num_substeps=2,
    )
    default: NewtonCfg = newton_mjwarp


WORKSPACE = ((0.35, 0.65), (-0.25, 0.25))
CUBES = {"cube_1": (cube_1, -0.1), "cube_2": (cube_2, 0.0), "cube_3": (cube_3, 0.1)}
POSES = {f"{name}_pose_w": entity.root_link_pose_w for name, (entity, _) in CUBES.items()}
VELOCITIES = {f"{name}_vel_w": entity.root_com_vel_w for name, (entity, _) in CUBES.items()}
STACK = {**POSES, "placed": mdp2.quantities.placed}
ROLES = {"base": 0, "next": 1, "spare": 2}
STATE = {"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel, **POSES, **VELOCITIES}
"""The state that a start state sets: the robot's joints and the cubes' poses and velocities."""
STATES_PER_STAGE = 256
SETTLE_STEPS = 8


def on_table(name: str) -> mdp2.Event:
    entity, y = CUBES[name]
    (x_min, x_max), (y_min, y_max) = WORKSPACE
    return mdp2.Event(
        mdp.reset_root_state_uniform,
        inputs={
            "default_root_pose": entity.default_root_pose,
            "default_root_vel": entity.default_root_vel,
            "env_origins": scene.env_origins,
        },
        outputs={"root_link_pose_w": entity.root_link_pose_w, "root_com_vel_w": entity.root_com_vel_w},
        params={
            "pose_range": (
                (x_min - 0.5, x_max - 0.5),
                (y_min - y, y_max - y),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (-0.785, 0.785),
            ),
            "velocity_range": ((0.0, 0.0),) * 6,
        },
    )


def on_cube(name: str, support: str, xy_range: float = 0.005) -> mdp2.Event:
    entity = CUBES[name][0]
    return mdp2.Event(
        reset.place_on,
        inputs={"support_pose_w": CUBES[support][0].root_link_pose_w},
        outputs={"object_pose_w": entity.root_link_pose_w, "object_vel_w": entity.root_com_vel_w},
        params={"height": CUBE_SIZE, "xy_range": xy_range, "yaw_range": 0.1},
    )


def hold(joints: mdp2.SubsetSelector, offset: float = 0.0) -> mdp2.Event:
    return mdp2.Event(
        reset.hold_joints,
        inputs={"joint_pos": robot.joint_pos, "joint_ids": joints},
        outputs={"joint_pos_target": robot.joint_pos_target},
        params={"offset": offset},
    )


def stage_states(generator: mdp2.TaskCfg, *, num_states: int = STATES_PER_STAGE) -> mdp.FromTask:
    return mdp.FromTask(generator, num_states=num_states, steps=SETTLE_STEPS, max_rolls=20000)


def reset_to(source: mdp.FromTask | mdp.FromSources, **params) -> mdp2.Event:
    return mdp2.Event(
        mdp.reset_to_states,
        inputs={
            "succeeded": mdp2.progress.done,
            "terminated": mdp2.terminated,
            "time_out": mdp2.time_out,
            "env_origins": scene.env_origins,
        },
        outputs=STATE,
        params={"source": source, "shared": True, **params},
    )


def reset_bank(generators: dict[str, mdp2.TaskCfg], *, num_states: int = STATES_PER_STAGE) -> mdp2.Event:
    """Starts from every stage of the stack, the first stage's on the table, each drawn by its recent success."""
    return reset_to(
        mdp.FromSources([stage_states(generator, num_states=num_states) for generator in generators.values()]),
        sampler=ResetStateSamplerCfg(
            history_length=50,
            scores=[BetaSamplingScoreCfg(target=0.3, kappa=2.0, weight=1.0)],
            uniform_weight=0.15,
        ),
    )


STACK_TASK = mdp2.TaskCfg(
    actions={"arm": MISSING, "gripper": MISSING},
    quantities={
        "tower": MISSING,
        "placed": mdp2.Quantity(
            stack.placed,
            inputs=POSES,
            params={"size": CUBE_SIZE, "xy_tolerance": 0.02, "z_tolerance": 0.01},
            record="Metrics/placed",
        ),
        "abnormal_robot": MISSING,
    },
    observations={
        "policy": {
            "joint_pos": MISSING,
            "joint_vel": MISSING,
            "gripper": MISSING,
            "hand_pose_b": MISSING,
            **{
                f"{role}_pose_b": mdp2.Observation(
                    stack.cube_pose_b,
                    inputs={"root_link_pose_w": robot.root_link_pose_w, **STACK},
                    params={"role": index},
                )
                for role, index in ROLES.items()
            },
            "tool_to_next": MISSING,
            "next_to_base": mdp2.Observation(
                stack.cube_offset, inputs=STACK, params={"role": ROLES["next"], "base_role": ROLES["base"]}
            ),
            "actions": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}),
        },
    },
    rewards={
        "success": mdp2.Reward(mdp.is_terminated, inputs={"terminated": mdp2.progress.done}, weight=100.0),
        "action": mdp2.Reward(mdp.action_l2, inputs={"actions": mdp2.last_action}, weight=-1e-2),
        "action_rate": mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, weight=-1e-2),
        "joint_vel": MISSING,
    },
    terminations={
        "time_out": mdp2.TimeLimit(episode_length_s=10.0),
        "success": mdp2.Termination(mdp.is_true, inputs={"value": mdp2.progress.done}),
        "cube_out_of_workspace": mdp2.Termination(
            stack.out_of_workspace,
            inputs={**POSES, "env_origins": scene.env_origins},
            params={"workspace": ((0.1, 0.9), (-0.5, 0.5), (-0.05, 0.6))},
            time_out=True,
        ),
        "abnormal_robot": mdp2.Termination(mdp.is_positive, inputs={"value": mdp2.quantities.abnormal_robot}),
    },
    events={"reset": MISSING},
    done=mdp2.quantities.tower,
    hold=5,
)


@configclass
class StackEnvCfg(MDP2RLEnvCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT, render_interval=DECIMATION, physics=StackPhysicsCfg()
    )
    decimation: int = DECIMATION

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 16
        table = self.task.events["reset"].params["source"].sources[0]
        self.task = replace(self.task, events={**self.task.events, "reset": reset_to(replace(table, num_states=32))})
