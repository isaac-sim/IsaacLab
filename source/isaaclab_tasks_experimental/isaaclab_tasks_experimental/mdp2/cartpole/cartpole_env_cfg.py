# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cartpole balancing: push a cart along a rail to keep the pole on it upright."""

import math

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import KaminoSCCSolverCfg, MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import PresetCfg

from isaaclab_assets.robots.cartpole import CARTPOLE_CFG

robot = mdp2.Entity("robot")
cart = robot.joints("slider_to_cart")
pole = robot.joints("cart_to_pole")


@configclass
class CartpoleSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = replace(CARTPOLE_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    distant_light = AssetBaseCfg(
        prim_path="/World/DistantLight",
        # Roll, pitch, and yaw of (0, -45, -45) degrees, as (x, y, z, w).
        init_state=AssetBaseCfg.InitialStateCfg(rot=(-0.1464466, -0.3535534, -0.3535534, 0.8535534)),
        spawn=sim_utils.DistantLightCfg(intensity=2000.0),
    )


@configclass
class CartpolePhysicsCfg(PresetCfg):
    ovphysx: OvPhysxCfg = OvPhysxCfg()

    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=5, nconmax=3, integrator="implicitfast"),
    )
    newton_kamino: NewtonCfg = NewtonCfg(
        solver_cfg=KaminoSCCSolverCfg(integrator="euler", sparse_jacobian=True),
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class ActionsCfg:
    joint_effort = mdp2.DirectAction(robot.joint_effort_target, subset=cart, scale=100.0)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg:
        joint_pos_rel = mdp.joint_pos_rel(robot)
        joint_vel_rel = mdp.joint_vel_rel(robot)

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    alive = mdp.is_alive()
    terminating = mdp.is_terminated(weight=-2.0)
    pole_pos = mdp.joint_pos_target_l2(pole, target=0.0, weight=-1.0)
    cart_vel = mdp.joint_vel_l1(cart, weight=-0.01)
    pole_vel = mdp.joint_vel_l1(pole, weight=-0.005)


@configclass
class TerminationsCfg:
    time_out = mdp2.TimeLimit(episode_length_s=5.0)
    cart_out_of_bounds = mdp.joint_pos_out_of_bounds(cart, bounds=(-3.0, 3.0))


@configclass
class EventsCfg:
    reset_cart_position = mdp.reset_joints(cart, offset=((-1.0, 1.0), (-0.5, 0.5)))
    reset_pole_position = mdp.reset_joints(
        pole, offset=((-0.25 * math.pi, 0.25 * math.pi), (-0.25 * math.pi, 0.25 * math.pi))
    )


@configclass
class QuantitiesCfg:
    success_rate = mdp2.Quantity(mdp.survival, inputs={"time_out": mdp2.time_out}, record=True)


@configclass
class CartpoleTaskCfg(mdp2.TaskCfg):
    actions: ActionsCfg = ActionsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


TASK = CartpoleTaskCfg()


@configclass
class CartpoleEnvCfg(MDP2RLEnvCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=1 / 120, render_interval=2, physics=CartpolePhysicsCfg())
    scene: CartpoleSceneCfg = CartpoleSceneCfg(num_envs=4096, env_spacing=4.0)
    task: CartpoleTaskCfg = TASK
    decimation: int = 2

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 16
