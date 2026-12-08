# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ant locomotion on MDP2, with the constants that the other Ant tasks share."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import JointWrenchSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import PresetCfg

from isaaclab_assets.robots.ant import ANT_CFG

from .. import mdp as locomotion
from ..locomotion_env_cfg import LOCOMOTION_TASK, joint_wrench, joints, robot

JOINT_GEARS = {".*": 15.0}
FEET_BODY_NAMES = ["front_left_foot", "front_right_foot", "left_back_foot", "right_back_foot"]


@configclass
class AntSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    robot = replace(ANT_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    joint_wrench = JointWrenchSensorCfg(prim_path="{ENV_REGEX_NS}/Robot")
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0)
    )


@configclass
class AntPhysicsCfg(PresetCfg):
    ovphysx: OvPhysxCfg = OvPhysxCfg()

    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=45, nconmax=25, integrator="implicitfast"), num_substeps=1
    )
    default: NewtonCfg = newton_mjwarp


TASK = replace(
    LOCOMOTION_TASK,
    actions={
        "joint_effort": mdp2.DirectAction(target=robot.joint_effort_target, scale=7.5, clip={".*": (-7.5, 7.5)}),
    },
    observations={
        "policy": {
            **LOCOMOTION_TASK.observations["policy"],
            "base_ang_vel": mdp2.Observation(
                mdp.base_ang_vel,
                inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
            ),
            "joint_vel_rel": mdp2.Observation(
                mdp.joint_vel_rel,
                inputs={
                    "joint_vel": robot.joint_vel,
                    "default_joint_vel": robot.default_joint_vel,
                    "joint_ids": joints,
                },
                scale=0.2,
            ),
            "feet_body_forces": mdp2.Observation(
                mdp.body_incoming_wrench,
                inputs={
                    "force": joint_wrench.force,
                    "torque": joint_wrench.torque,
                    "body_ids": joint_wrench.bodies(*FEET_BODY_NAMES),
                },
                scale=0.1,
            ),
        },
    },
    rewards={
        **LOCOMOTION_TASK.rewards,
        "alive": mdp2.Reward(mdp.is_alive, inputs={"terminated": mdp2.terminated}, weight=0.5),
        "action_l2": mdp2.Reward(mdp.action_l2, inputs={"actions": mdp2.last_action}, weight=-0.005),
        "energy": mdp2.Reward(
            locomotion.power_consumption,
            inputs={"actions": mdp2.last_action, "joint_vel": robot.joint_vel, "joint_ids": joints},
            params={"gear_ratio": JOINT_GEARS},
            weight=-0.05,
        ),
        "joint_pos_limits": mdp2.Reward(
            locomotion.joint_pos_limits_penalty_ratio,
            inputs={
                "joint_pos": robot.joint_pos,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "joint_ids": joints,
            },
            params={"threshold": 0.99, "gear_ratio": JOINT_GEARS},
            weight=-0.1,
        ),
        "terminating": mdp2.Reward(
            locomotion.terminated_penalty,
            inputs={"terminated": mdp2.terminated},
            params={"step_dt": mdp2.step_dt},
            weight=-2.0,
        ),
    },
    terminations={
        "time_out": mdp2.TimeLimit(16.0),
        "torso_height": mdp2.Termination(
            mdp.root_height_below_minimum,
            inputs={"root_link_pose_w": robot.root_link_pose_w},
            params={"minimum_height": 0.31},
        ),
    },
)


@configclass
class AntEnvCfg(MDP2RLEnvCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=1 / 120,
        render_interval=2,
        physics=AntPhysicsCfg(),
        physics_material=sim_utils.RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0),
    )
    scene: AntSceneCfg = AntSceneCfg(num_envs=4096, env_spacing=5.0)
    decimation: int = 2
    task: mdp2.TaskCfg = TASK

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 16
