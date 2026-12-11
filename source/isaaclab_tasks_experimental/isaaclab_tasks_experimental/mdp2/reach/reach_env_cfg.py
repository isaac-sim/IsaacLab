# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint-position reaching: move an arm's end effector to commanded poses above a table.

The arms share :data:`REACH_TASK`, :class:`ReachSceneCfg`, and :class:`ReachEnvCfg`.
"""

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import MISSING, mdp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.utils import PresetCfg

robot = mdp2.Entity("robot")
joints = robot.joints(".*")

schedule = mdp2.term_state("events.reward_schedule", "fraction")


@configclass
class ReachSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, -0.5)),
        spawn=sim_utils.CuboidCfg(size=(0.9, 1.3, 1.0), collision_props=sim_utils.UsdPhysicsCollisionCfg()),
    )
    robot: ArticulationCfg = MISSING
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )


@configclass
class ReachPhysicsCfg(PresetCfg):
    ovphysx: OvPhysxCfg = OvPhysxCfg(bounce_threshold_velocity=0.2)
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=16, nconmax=0, integrator="implicitfast"),
        num_substeps=2,
    )
    default: NewtonCfg = newton_mjwarp


POSITION_TOLERANCE = 0.05  # [m]
ORIENTATION_TOLERANCE = 0.2  # [rad]

REACH_TASK = mdp2.TaskCfg(
    actions={"arm_action": MISSING},
    commands={"ee_pose": MISSING},
    quantities={
        "position_error": MISSING,
        "orientation_error": MISSING,
        # The weights of the action-rate and joint-velocity penalties, which the curriculum raises
        "action_rate_weight": mdp2.Quantity(
            mdp.interpolate,
            inputs={"fraction": schedule},
            params={"initial": -0.0001, "final": -0.005},
            record="Curriculum/action_rate",
        ),
        "joint_vel_weight": mdp2.Quantity(
            mdp.interpolate,
            inputs={"fraction": schedule},
            params={"initial": -0.0001, "final": -0.001},
            record="Curriculum/joint_vel",
        ),
        "success_rate": mdp2.Quantity(
            mdp.reached,
            inputs={"first": mdp2.quantities.position_error, "second": mdp2.quantities.orientation_error},
            params={"first_max": POSITION_TOLERANCE, "second_max": ORIENTATION_TOLERANCE},
            record=True,
        ),
    },
    observations={
        "policy": {
            "joint_pos": mdp2.Observation(
                mdp.joint_pos_rel,
                inputs={
                    "joint_pos": robot.joint_pos,
                    "default_joint_pos": robot.default_joint_pos,
                    "joint_ids": joints,
                },
                noise=mdp2.UniformNoise(-0.01, 0.01),
            ),
            "joint_vel": mdp2.Observation(
                mdp.joint_vel_rel,
                inputs={
                    "joint_vel": robot.joint_vel,
                    "default_joint_vel": robot.default_joint_vel,
                    "joint_ids": joints,
                },
                noise=mdp2.UniformNoise(-0.01, 0.01),
            ),
            "pose_command": mdp2.Observation(mdp.generated_commands, inputs={"command": mdp2.commands.ee_pose}),
            "actions": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}),
        }
    },
    rewards={
        "end_effector_position_tracking": mdp2.Reward(
            mdp.value, inputs={"value": mdp2.quantities.position_error}, weight=-0.2
        ),
        "end_effector_orientation_tracking": mdp2.Reward(
            mdp.value, inputs={"value": mdp2.quantities.orientation_error}, weight=-0.1
        ),
        "success": mdp2.Reward(
            mdp.is_terminated_before_time_out,
            inputs={"terminated": mdp2.terminated, "time_out": mdp2.time_out},
            weight=10.0,
        ),
        "action_rate": mdp2.Reward(
            mdp.action_rate_l2,
            inputs={"actions": mdp2.last_action},
            weight=1.0,
            scale=mdp2.quantities.action_rate_weight,
        ),
        "action_magnitude": mdp2.Reward(mdp.action_l2, inputs={"actions": mdp2.last_action}, weight=-0.005),
        "joint_vel": MISSING,
    },
    terminations={
        "success": mdp2.Termination(
            mdp.pose_command_success,
            inputs={
                "position_error": mdp2.quantities.position_error,
                "orientation_error": mdp2.quantities.orientation_error,
            },
            params={"position_threshold": POSITION_TOLERANCE, "orientation_threshold": ORIENTATION_TOLERANCE},
        ),
        "time_out": mdp2.TimeLimit(episode_length_s=12.0),
    },
    events={
        "reset_robot_joints": MISSING,
        "reward_schedule": mdp2.Event(mdp.step_threshold, inputs={"steps": mdp2.steps}, params={"num_steps": 4500}),
    },
)


@configclass
class ReachEnvCfg(MDP2RLEnvCfg):
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=4,
        physics=ReachPhysicsCfg(),
        visualizer_cfgs=VisualizerCfg(eye=(3.5, 3.5, 3.5)),
    )
    decimation: int = 4

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 16
