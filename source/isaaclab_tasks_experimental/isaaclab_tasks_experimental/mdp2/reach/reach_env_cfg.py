# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint-position reaching: move an arm's end effector to commanded poses above a table.

The arms share :data:`REACH_TASK` and :class:`ReachEnvCfg`, as the manager Reach tasks share their base config.
"""

from dataclasses import MISSING

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.reach import reach_env_cfg as core_reach
from isaaclab_tasks.utils import PresetCfg

robot = mdp2.Entity("robot")
joints = robot.joints(".*")

pose_tracking = {
    "command": mdp2.commands.ee_pose,
    "root_link_pose_w": robot.root_link_pose_w,
    "body_link_pose_w": robot.body_link_pose_w,
}
joint_limits = {
    "default_joint_pos": robot.default_joint_pos,
    "default_joint_vel": robot.default_joint_vel,
    "soft_joint_pos_limits": robot.soft_joint_pos_limits,
    "soft_joint_vel_limits": robot.soft_joint_vel_limits,
}
joint_state = {"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel}

# The manager Reach tasks raise the motion penalties 50 and 10 fold at the first reset after 4500 steps.
schedule = mdp2.term_state("events.reward_schedule", "fraction")


@configclass
class ReachPhysicsCfg(PresetCfg):
    """Physics presets of the Reach tasks: the MJWarp preset of the manager Reach tasks."""

    ovphysx: OvPhysxCfg = OvPhysxCfg(bounce_threshold_velocity=0.2)

    newton_mjwarp: NewtonCfg = core_reach.ReachPhysicsCfg().newton_mjwarp
    default: NewtonCfg = newton_mjwarp


REACH_TASK = mdp2.TaskCfg(
    actions={"arm_action": MISSING},
    commands={"ee_pose": MISSING},
    quantities={
        "position_error": MISSING,
        "orientation_error": MISSING,
        "action_rate_scale": mdp2.Quantity(
            mdp.interpolate, inputs={"fraction": schedule}, params={"initial": 1.0, "final": 50.0}
        ),
        "joint_vel_scale": mdp2.Quantity(
            mdp.interpolate, inputs={"fraction": schedule}, params={"initial": 1.0, "final": 10.0}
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
            weight=-0.0001,
            scale=mdp2.quantities.action_rate_scale,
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
            params={"position_threshold": 0.05, "orientation_threshold": 0.2},
        ),
        "time_out": mdp2.TimeLimit(episode_length_s=12.0),
    },
    events={
        "reset_robot_joints": MISSING,
        "reward_schedule": mdp2.Event(mdp.step_threshold, inputs={"steps": mdp2.steps}, params={"num_steps": 4500}),
    },
)
"""The MDP of the arms. Each arm's task sets the uses left ``MISSING``: its action, its end-effector pose command and
errors, its joint velocity penalty, scaled by ``joint_vel_scale``, and its joint resets."""


@configclass
class ReachEnvCfg(MDP2RLEnvCfg):
    """Joint-position reaching."""

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=4,
        physics=ReachPhysicsCfg(),
        visualizer_cfgs=VisualizerCfg(eye=(3.5, 3.5, 3.5)),
    )
    decimation: int = 4
