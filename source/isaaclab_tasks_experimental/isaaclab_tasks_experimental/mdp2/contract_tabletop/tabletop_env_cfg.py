# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka tabletop reach whose scene, and how it varies, come from one USD file.

``tabletop.usda`` holds the table, the props, and the randomization contract that places them and draws their masses
(see ``author_scene.py``). The task is Isaac Lab's: the Franka and the MDP that rewards bringing its hand above the red
``Target`` prop. Editing the contract in the file changes the environment without changing this config; a contract
whose layouts changed needs its bank solved again (``scripts/tools/contract_bank.py``).
"""

from pathlib import Path

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_experimental.mdp2.contract import contract_scene, contract_task
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.reach.reach_env_cfg import ReachSceneCfg
from isaaclab_tasks.utils import PresetCfg

from ..reach.franka_env_cfg import FRANKA_ROBOT_CFG, franka_arm
from ..reach.reach_env_cfg import joint_limits, joint_state, robot
from . import mdp as tabletop

SCENE_USD = str(Path(__file__).with_name("tabletop.usda"))

target = mdp2.Entity("Target")
hand = robot.bodies("panda_hand")


@configclass
class TabletopSceneCfg(ReachSceneCfg):
    """The Franka, and the table and props of ``tabletop.usda`` in place of the Reach table."""

    table = None
    robot = FRANKA_ROBOT_CFG

    def __post_init__(self):
        for name, cfg in contract_scene(SCENE_USD).items():
            setattr(self, name, cfg)


REACH_TARGET = mdp2.TaskCfg(
    actions={
        "arm_action": mdp2.DirectAction(
            robot.joint_pos_target, scale=0.5, offset=robot.default_joint_pos, subset=franka_arm
        ),
    },
    quantities={
        "hover_error": mdp2.Quantity(
            tabletop.hover_error,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": hand,
                "object_pose_w": target.root_link_pose_w,
            },
            params={"height": 0.15},
            record=True,
        ),
        "above_target": mdp2.Quantity(
            tabletop.below, inputs={"value": mdp2.quantities.hover_error}, params={"threshold": 0.03}
        ),
    },
    observations={
        "policy": {
            "joint_pos": mdp2.Observation(
                mdp.joint_pos_rel,
                inputs={
                    "joint_pos": robot.joint_pos,
                    "default_joint_pos": robot.default_joint_pos,
                    "joint_ids": franka_arm,
                },
                noise=mdp2.UniformNoise(-0.01, 0.01),
            ),
            "joint_vel": mdp2.Observation(
                mdp.joint_vel_rel,
                inputs={
                    "joint_vel": robot.joint_vel,
                    "default_joint_vel": robot.default_joint_vel,
                    "joint_ids": franka_arm,
                },
                noise=mdp2.UniformNoise(-0.01, 0.01),
            ),
            "target_position": mdp2.Observation(
                tabletop.object_position_b,
                inputs={"root_link_pose_w": robot.root_link_pose_w, "object_pose_w": target.root_link_pose_w},
            ),
            "actions": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}),
        }
    },
    rewards={
        "hover_error": mdp2.Reward(mdp.value, inputs={"value": mdp2.quantities.hover_error}, weight=-0.2),
        "success": mdp2.Reward(
            mdp.is_terminated_before_time_out,
            inputs={"terminated": mdp2.terminated, "time_out": mdp2.time_out},
            weight=10.0,
        ),
        "action_rate": mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, weight=-0.0001),
        "action_magnitude": mdp2.Reward(mdp.action_l2, inputs={"actions": mdp2.last_action}, weight=-0.005),
    },
    terminations={
        "success": mdp2.Termination(mdp.is_true, inputs={"value": mdp2.progress.done}),
        "time_out": mdp2.TimeLimit(episode_length_s=8.0),
    },
    events={
        "reset_robot_joints": mdp2.Event(
            mdp.reset_joints_by_offset,
            inputs={**joint_limits, "joint_ids": franka_arm},
            outputs=joint_state,
            params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0)},
        ),
    },
    done=mdp2.quantities.above_target,
    hold=5,
)
"""Bring the hand above the target and hold it there for five steps."""

TASK = mdp2.compose(contract_task(SCENE_USD), REACH_TARGET)
"""The contract of the scene file, and the reach task."""


@configclass
class TabletopPhysicsCfg(PresetCfg):
    """Newton MJWarp with Newton's collision pipeline, whose contacts with the props are reproducible run to run."""

    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=200,
            nconmax=100,
            cone="pyramidal",
            integrator="implicitfast",
            impratio=1,
            update_data_interval=2,
            use_mujoco_contacts=False,
        ),
        num_substeps=2,
        debug_mode=False,
        use_cuda_graph=True,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class TabletopMDP2EnvCfg(MDP2RLEnvCfg):
    """Franka tabletop reach, with the scene and its randomization read from ``tabletop.usda``."""

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=4,
        physics=TabletopPhysicsCfg(),
        visualizer_cfgs=VisualizerCfg(eye=(2.0, 2.0, 1.5)),
    )
    scene: TabletopSceneCfg = TabletopSceneCfg(num_envs=4096, env_spacing=2.5)
    task: mdp2.TaskCfg = TASK
    decimation: int = 4
