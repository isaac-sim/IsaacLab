# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stack: build a tower of three cubes with a parallel gripper.

The robots share :class:`StackTaskCfg`, :class:`StackSceneCfg`, and :class:`StackEnvCfg`. Each draws its start states
from every stage of the stack, which :class:`StageGenerators` generates for its arm and gripper.
"""

from dataclasses import dataclass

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

from isaaclab_tasks_experimental.mdp2.lift import reset as lift_reset

from . import mdp as stack
from . import reset

SIM_DT = 1 / 100
DECIMATION = 2
CUBE_SIZE = 0.04
CONTACT_MATERIALS = [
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
    physics_material=CONTACT_MATERIALS,
)


def cube(name: str, color: tuple[float, float, float], y: float) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=replace(CUBE, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, y, CUBE_SIZE / 2)),
    )


CUBE_CONFIGS = {
    "cube_1": cube("Cube1", (0.05, 0.15, 0.8), -0.1),
    "cube_2": cube("Cube2", (0.8, 0.05, 0.05), 0.0),
    "cube_3": cube("Cube3", (0.05, 0.65, 0.1), 0.1),
}

robot = mdp2.Entity("robot")
scene = mdp2.Entity("scene")


@configclass
class StackSceneCfg(InteractiveSceneCfg):
    """A robot and three cubes on a table."""

    robot: ArticulationCfg = MISSING
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.8, 1.0, 0.04),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=CONTACT_MATERIALS,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.42, 0.3)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, -0.02)),
    )
    cube_1 = CUBE_CONFIGS["cube_1"]
    cube_2 = CUBE_CONFIGS["cube_2"]
    cube_3 = CUBE_CONFIGS["cube_3"]
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.8)),
        spawn=sim_utils.GroundPlaneCfg(),
    )
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=750.0))


@configclass
class StackPhysicsCfg(PresetCfg):
    """Newton and OvPhysX settings for cube contacts."""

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


CUBES = {name: mdp2.Entity(name) for name in CUBE_CONFIGS}
POSES = {f"{name}_pose_w": entity.root_link_pose_w for name, entity in CUBES.items()}
VELOCITIES = {f"{name}_vel_w": entity.root_com_vel_w for name, entity in CUBES.items()}
STACK = {**POSES, "placed": mdp2.quantities.placed}
ROLES = {"base": 0, "next": 1, "spare": 2}
STATE = {"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel, **POSES, **VELOCITIES}
"""The state that a start state sets: the robot's joints and the cubes' poses and velocities."""
STATES_PER_STAGE = 256
SETTLE_STEPS = 8


def on_cube(name: str, support: str, xy_range: float = 0.005) -> mdp2.Event:
    entity = CUBES[name]
    return mdp2.Event(
        reset.place_on,
        inputs={"support_pose_w": CUBES[support].root_link_pose_w},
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
        mdp.FromSources(
            [
                mdp.FromTask(generator, num_states=num_states, steps=SETTLE_STEPS, max_rolls=20000)
                for generator in generators.values()
            ]
        ),
        sampler=ResetStateSamplerCfg(
            history_length=50,
            scores=[BetaSamplingScoreCfg(target=0.3, kappa=2.0, weight=1.0)],
            uniform_weight=0.15,
        ),
    )


@dataclass(frozen=True)
class StageGenerators:
    """Generators of the start states of each stage of the stack, for a robot with a parallel gripper."""

    arm: mdp2.SubsetSelector
    fingers: mdp2.SubsetSelector
    hand: mdp2.SubsetSelector
    tool_offset: tuple[float, float, float]
    """Point between the fingertips in the frame of the hand [m]."""
    gripper_open: float
    """Position of the open fingers [m]."""
    grasp_range: tuple[tuple[float, float], ...]
    """Range of the grasped cube's position in the frame of the hand [m]."""
    workspace: tuple[tuple[float, float], tuple[float, float]]
    """Range of the cubes and the tool on the table, from the environment origin [m]."""

    def on_table(self, name: str) -> mdp2.Event:
        entity = CUBES[name]
        x, y, _ = CUBE_CONFIGS[name].init_state.pos
        (x_min, x_max), (y_min, y_max) = self.workspace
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
                    (x_min - x, x_max - x),
                    (y_min - y, y_max - y),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (-0.785, 0.785),
                ),
                "velocity_range": ((0.0, 0.0),) * 6,
            },
        )

    def open_fingers(self, opening: tuple[float, float] | None = None) -> mdp2.Event:
        low, high = opening or (self.gripper_open, self.gripper_open)
        return mdp2.Event(
            lift_reset.reset_joints_shared_offset,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "joint_ids": self.fingers,
            },
            outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
            params={"position_range": (low - self.gripper_open, high - self.gripper_open)},
        )

    def under_tool(
        self, name: str, height: float = CUBE_SIZE / 2, xy_range: float = 0.01, yaw_range: float = 0.1
    ) -> mdp2.Event:
        entity = CUBES[name]
        return mdp2.Event(
            reset.place_under_tool,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "env_origins": scene.env_origins,
                "body_ids": self.hand,
            },
            outputs={"object_pose_w": entity.root_link_pose_w, "object_vel_w": entity.root_com_vel_w},
            params={"tool_offset": self.tool_offset, "height": height, "xy_range": xy_range, "yaw_range": yaw_range},
        )

    def in_hand(self, name: str) -> mdp2.Event:
        entity = CUBES[name]
        return mdp2.Event(
            lift_reset.reset_to_grasp,
            inputs={"body_link_pose_w": robot.body_link_pose_w, "body_ids": self.hand, "joint_ids": self.fingers},
            outputs={
                "joint_pos": robot.joint_pos,
                "joint_vel": robot.joint_vel,
                "object_pose_w": entity.root_link_pose_w,
                "object_vel_w": entity.root_com_vel_w,
            },
            params={
                "grasps": ((CUBE, CUBE_SIZE / 2, (0.0, 0.0, 0.0, 1.0)),),
                "position_range": self.grasp_range,
                "probability": 1.0,
            },
        )

    def generator(
        self, tool_height: tuple[float, float], grasped: bool = False, **placements: mdp2.Event
    ) -> mdp2.TaskCfg:
        """A generator of start states: the arm at random, then the cubes placed by ``placements`` in order, kept where
        the hand points down with the tool in ``tool_height`` [m] above the table, and the state holds still, the
        fingers squeezing the cube they hold if ``grasped``."""
        return mdp2.TaskCfg(
            events={
                "arm": mdp.reset_joints(self.arm, offset=((-0.4, 0.4), (0.0, 0.0))),
                "fingers": self.open_fingers(),
                **placements,
                "hold": hold(robot.joints(".*")),
                "squeeze": hold(self.fingers, -CUBE_SIZE / 2) if grasped else None,
            },
            terminations={
                "tool_outside": mdp2.Termination(
                    reset.tool_outside,
                    inputs={
                        "body_link_pose_w": robot.body_link_pose_w,
                        "env_origins": scene.env_origins,
                        "body_ids": self.hand,
                    },
                    params={
                        "tool_offset": self.tool_offset,
                        "max_tilt": 0.3,
                        "tool_range": (*self.workspace, tool_height),
                    },
                ),
                "crowded": mdp2.Termination(
                    reset.cubes_crowded,
                    inputs=POSES,
                    params={"min_distance": 0.09, "size": CUBE_SIZE},
                ),
                "moving": mdp2.Termination(
                    reset.moving,
                    inputs={
                        **VELOCITIES,
                        "joint_vel": robot.joint_vel,
                        "episode_length": mdp2.episode_length,
                    },
                    params={"max_speed": 0.01, "max_joint_speed": 0.05, "after_steps": 6},
                ),
            },
        )

    def stages(self) -> dict[str, mdp2.TaskCfg]:
        """Return a generator for each stage, from cubes on the table to releasing the third."""
        return {
            "table": self.generator(
                (0.06, 0.25),
                cube_1=self.on_table("cube_1"),
                cube_2=self.on_table("cube_2"),
                cube_3=self.on_table("cube_3"),
            ),
            "reach_2": self.generator(
                (0.05, 0.2),
                fingers=self.open_fingers((0.8 * self.gripper_open, self.gripper_open)),
                cube_2=self.under_tool("cube_2", xy_range=0.1, yaw_range=0.785),
                cube_1=self.on_table("cube_1"),
                cube_3=self.on_table("cube_3"),
            ),
            "grasp_2": self.generator(
                (0.015, 0.06),
                cube_2=self.under_tool("cube_2"),
                cube_1=self.on_table("cube_1"),
                cube_3=self.on_table("cube_3"),
            ),
            "carry_2": self.generator(
                grasped=True,
                tool_height=(0.045, 0.25),
                cube_2=self.in_hand("cube_2"),
                cube_1=self.on_table("cube_1"),
                cube_3=self.on_table("cube_3"),
            ),
            "place_2": self.generator(
                grasped=True,
                tool_height=(0.1, 0.125),
                cube_2=self.in_hand("cube_2"),
                cube_1=self.under_tool("cube_1", xy_range=0.015),
                cube_3=self.on_table("cube_3"),
            ),
            "release_2": self.generator(
                (0.045, 0.12),
                fingers=self.open_fingers((CUBE_SIZE / 2, self.gripper_open)),
                cube_1=self.under_tool("cube_1"),
                cube_2=on_cube("cube_2", "cube_1", xy_range=0.015),
                cube_3=self.on_table("cube_3"),
            ),
            "reach_3": self.generator(
                (0.05, 0.2),
                fingers=self.open_fingers((0.8 * self.gripper_open, self.gripper_open)),
                cube_3=self.under_tool("cube_3", xy_range=0.1, yaw_range=0.785),
                cube_1=self.on_table("cube_1"),
                cube_2=on_cube("cube_2", "cube_1"),
            ),
            "grasp_3": self.generator(
                (0.015, 0.06),
                cube_3=self.under_tool("cube_3"),
                cube_1=self.on_table("cube_1"),
                cube_2=on_cube("cube_2", "cube_1"),
            ),
            "carry_3": self.generator(
                grasped=True,
                tool_height=(0.045, 0.25),
                cube_3=self.in_hand("cube_3"),
                cube_1=self.on_table("cube_1"),
                cube_2=on_cube("cube_2", "cube_1"),
            ),
            "place_3": self.generator(
                grasped=True,
                tool_height=(0.14, 0.165),
                cube_3=self.in_hand("cube_3"),
                cube_1=self.under_tool("cube_1", xy_range=0.015),
                cube_2=on_cube("cube_2", "cube_1"),
            ),
            "release_3": self.generator(
                (0.085, 0.16),
                fingers=self.open_fingers((CUBE_SIZE / 2, self.gripper_open)),
                cube_1=self.under_tool("cube_1"),
                cube_2=on_cube("cube_2", "cube_1"),
                cube_3=on_cube("cube_3", "cube_2", xy_range=0.015),
            ),
        }


def cube_pose(role: str) -> mdp2.Observation:
    """Observe a cube in the robot frame by its current stacking role."""
    return mdp2.Observation(
        stack.cube_pose_b, inputs={"root_link_pose_w": robot.root_link_pose_w, **STACK}, params={"role": ROLES[role]}
    )


@configclass
class ActionsCfg:
    arm: mdp2.DirectAction = MISSING
    gripper: mdp2.Action = MISSING


@configclass
class QuantitiesCfg:
    tower: mdp2.Quantity = MISSING
    placed = mdp2.Quantity(
        stack.placed,
        inputs=POSES,
        params={"size": CUBE_SIZE, "xy_tolerance": 0.02, "z_tolerance": 0.01},
        record="Metrics/placed",
    )
    abnormal_robot: mdp2.Quantity = MISSING


@configclass
class PolicyCfg:
    joint_pos: mdp2.Observation = MISSING
    joint_vel: mdp2.Observation = MISSING
    gripper: mdp2.Observation = MISSING
    hand_pose_b: mdp2.Observation = MISSING
    base_pose_b = cube_pose("base")
    next_pose_b = cube_pose("next")
    spare_pose_b = cube_pose("spare")
    tool_to_next: mdp2.Observation = MISSING
    next_to_base = mdp2.Observation(
        stack.cube_offset, inputs=STACK, params={"role": ROLES["next"], "base_role": ROLES["base"]}
    )
    actions = mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action})


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    success = mdp2.Reward(mdp.is_terminated, inputs={"terminated": mdp2.progress.done}, weight=100.0)
    action = mdp2.Reward(mdp.action_l2, inputs={"actions": mdp2.last_action}, weight=-1e-2)
    action_rate = mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, weight=-1e-2)
    joint_vel: mdp2.Reward = MISSING


@configclass
class TerminationsCfg:
    time_out = mdp2.TimeLimit(episode_length_s=10.0)
    success = mdp2.Termination(mdp.is_true, inputs={"value": mdp2.progress.done})
    cube_out_of_workspace = mdp2.Termination(
        stack.out_of_workspace,
        inputs={**POSES, "env_origins": scene.env_origins},
        params={"workspace": ((0.1, 0.9), (-0.5, 0.5), (-0.05, 0.6))},
        time_out=True,
    )
    abnormal_robot = mdp2.Termination(mdp.is_positive, inputs={"value": mdp2.quantities.abnormal_robot})


@configclass
class EventsCfg:
    reset: mdp2.Event = MISSING


@configclass
class StackTaskCfg(mdp2.TaskCfg):
    actions: ActionsCfg = ActionsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    done = mdp2.quantities.tower
    hold = 5


@configclass
class StackEnvCfg(MDP2RLEnvCfg):
    """Stack three cubes from state observations with success-guided resets."""

    scene: StackSceneCfg = MISSING
    task: StackTaskCfg = MISSING
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT, render_interval=DECIMATION, physics=StackPhysicsCfg()
    )
    decimation: int = DECIMATION

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 16
        table = self.task.events.reset.params["source"].sources[0]
        self.task.events.reset = reset_to(replace(table, num_states=32))
