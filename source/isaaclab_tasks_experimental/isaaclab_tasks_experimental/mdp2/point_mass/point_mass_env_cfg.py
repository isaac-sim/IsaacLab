# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Drive a point mass to the origin: an MDP2 task on the analytic simulator backend, without a rigid-body scene."""

import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_experimental.mdp2.rng import uniform
from isaaclab_experimental.simulators import AnalyticSimulatorCfg

from isaaclab.utils import configclass

robot = mdp2.Entity("robot")
joints = robot.joints(".*")


@wp.func
def _uniform_joint_pos(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    rng: wp.int32,
    low: float,
    high: float,
):
    for k in range(joint_ids.shape[0]):
        joint_pos[world, joint_ids[k]] = wp.randf(wp.rand_init(rng, k), low, high)


def _uniform_joint_pos_torch(
    mask: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_ids: torch.Tensor,
    rng: torch.Tensor,
    *,
    low: float,
    high: float,
) -> None:
    position = uniform(rng, low, high, (len(joint_ids),))
    joint_pos[:, joint_ids] = torch.where(mask[:, None], position, joint_pos[:, joint_ids])


uniform_joint_pos = mdp2.Term(torch=_uniform_joint_pos_torch, warp=_uniform_joint_pos, random=True)
"""Set the joint positions to uniform samples in ``[low, high]``."""


TASK = mdp2.TaskCfg(
    actions={"effort": mdp2.DirectAction(robot.joint_effort_target, subset=joints, scale=1.0)},
    observations={
        "policy": {
            "pos": mdp2.Observation(mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": joints}),
            "vel": mdp2.Observation(mdp.joint_vel, inputs={"joint_vel": robot.joint_vel, "joint_ids": joints}),
        }
    },
    rewards={
        "position": mdp2.Reward(
            mdp.joint_pos_target_l2,
            inputs={"joint_pos": robot.joint_pos, "joint_ids": joints},
            params={"target": 0.0},
            weight=-1.0,
        ),
        "velocity": mdp2.Reward(
            mdp.joint_vel_l1, inputs={"joint_vel": robot.joint_vel, "joint_ids": joints}, weight=-0.1
        ),
    },
    terminations={"time_out": mdp2.TimeLimit(episode_length_s=5.0)},
    events={
        "reset_position": mdp2.Event(
            uniform_joint_pos,
            inputs={"joint_ids": joints},
            outputs={"joint_pos": robot.joint_pos},
            params={"low": -1.0, "high": 1.0},
        )
    },
)


@configclass
class PointMassEnvCfg(MDP2RLEnvCfg):
    simulator: AnalyticSimulatorCfg = AnalyticSimulatorCfg(num_envs=4096, physics_dt=0.01)
    task: mdp2.TaskCfg = TASK
    decimation: int = 2
