# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Differentiable heads of the SuperMimic task: MDP1's, read from the MDP2 task.

MDP1's :class:`~isaaclab_tasks.core.motion_tracking.supermimic.MotionTrackingTask` computes the rewards, terminations,
and policy observations of predicted states. This subclass only reads what it needs from the MDP2 environment
instead of its managers: each reward and termination use becomes the MDP1 term config of the same function, and the
clip, tracked bodies, action scale, and policy terms come from the task's uses and state.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_experimental.mdp2.config import group_terms

from isaaclab.managers import RewardTermCfg, TerminationTermCfg
from isaaclab.utils.noise import UniformNoiseCfg

from isaaclab_tasks.core.motion_tracking import mdp as mdp1
from isaaclab_tasks.core.motion_tracking.supermimic import ArticulationKinematics, MotionStateRepresentation
from isaaclab_tasks.core.motion_tracking.supermimic import MotionTrackingTask as MDP1MotionTrackingTask

from ..beyondmimic import mdp as tracking

if TYPE_CHECKING:
    from isaaclab_experimental.envs import MDP2RLEnv

# The MDP1 functions of the MDP2 terms, whose names select their differentiable counterparts.
REWARDS = (
    (tracking.motion_global_anchor_position_error_exp, mdp1.motion_global_anchor_position_error_exp),
    (tracking.motion_global_anchor_orientation_error_exp, mdp1.motion_global_anchor_orientation_error_exp),
    (tracking.motion_relative_body_position_error_exp, mdp1.motion_relative_body_position_error_exp),
    (tracking.motion_relative_body_orientation_error_exp, mdp1.motion_relative_body_orientation_error_exp),
    (mdp.action_rate_l2, mdp1.action_rate_l2),
    (mdp.joint_pos_limits, mdp1.joint_pos_limits),
    (tracking.self_collision_cost, mdp1.self_collision_cost),
)
TERMINATIONS = (
    (tracking.bad_anchor_pos_z_only, mdp1.bad_anchor_pos_z_only),
    (tracking.bad_anchor_ori, mdp1.bad_anchor_ori),
    (tracking.bad_motion_body_pos_z_only, mdp1.bad_motion_body_pos_z_only),
)
# The policy terms that the actor observes, in MDP1's order, with their widths.
ACTOR_TERMS = ("motion_anchor_ori_b", "base_ang_vel", "joint_pos", "joint_vel", "actions")


def _mdp1_function(use: mdp2.Reward | mdp2.Termination, functions: tuple) -> object:
    if use.term is tracking.motion_global_body_velocity_error_exp:
        angular = use.params["angular"]
        return (
            mdp1.motion_global_body_angular_velocity_error_exp
            if angular
            else mdp1.motion_global_body_linear_velocity_error_exp
        )
    for term, function in functions:
        if use.term is term:
            return function
    raise ValueError(f"Unsupported differentiable motion tracking term: {use.term}.")


class MotionTrackingTask(MDP1MotionTrackingTask):
    """MDP1's differentiable motion tracking task, on the MDP2 task ``Isaac-SuperMimic-G1-MDP2``."""

    def __init__(self, env: MDP2RLEnv, device: str = "cpu") -> None:
        owner = env.unwrapped
        task = owner.cfg.task.to_task_cfg()
        robot = owner.scene["robot"]
        data = robot.data
        self.device = device
        self.dt = owner.step_dt
        self.num_joints = data.joint_pos.shape[-1]
        self.num_actions = owner.mdp.action_dim
        self.representation = MotionStateRepresentation(self.num_joints, self.dt, owner.cfg.decimation, device)
        self.kinematics = ArticulationKinematics(owner, "robot", device)
        self._cached_state, self._cached_bodies = None, None

        rewards = {name: use for name, use in task.rewards.items() if use is not None}
        terminations = {
            name: use
            for name, use in task.terminations.items()
            if isinstance(use, mdp2.Termination) and not use.time_out
        }
        for use in rewards.values():
            if not isinstance(use.weight, (int, float)):
                raise ValueError("MotionTrackingTask requires constant reward weights.")
        self.rewards = {
            name: RewardTermCfg(func=_mdp1_function(use, REWARDS), weight=use.weight, params=dict(use.params))
            for name, use in rewards.items()
        }
        self.terminations = {
            name: TerminationTermCfg(func=_mdp1_function(use, TERMINATIONS), params=dict(use.params))
            for name, use in terminations.items()
        }

        # The clip, which the reset event holds in the robot's body order, at the tracked bodies.
        (event,) = (
            name for name, use in task.events.items() if use is not None and use.term is tracking.reset_to_motion
        )

        def clip(name: str) -> torch.Tensor:
            return owner.state.arrays[mdp2.term_state(f"events.{event}", name)].torch.to(device)

        def subset(selector: mdp2.SubsetSelector) -> list[int]:
            find = robot.find_bodies if selector.dim == "bodies" else robot.find_joints
            return find(list(selector.patterns))[0]

        # The reward uses that compare robot bodies with the clip must share their bodies and anchor.
        bodies = {
            use.inputs["body_ids"]
            for use in rewards.values()
            if "body_ids" in use.inputs and use.inputs["body_ids"].entity == "robot"
        }
        anchors = {use.inputs["anchor_ids"] for use in rewards.values() if "anchor_ids" in use.inputs}
        if len(bodies) != 1 or len(anchors) != 1:
            raise ValueError("Motion tracking rewards must share their tracked bodies and anchor.")
        tracked = subset(bodies.pop())
        self.last_frame = task.events[event].params["frames"] - 1
        self.clip_ends = torch.tensor([self.last_frame + 1], device=device)
        self.ref_joint_pos = clip("clip_joint_pos")
        self.ref_joint_vel = clip("clip_joint_vel")
        self.ref_body_pos = clip("clip_body_pos")[:, tracked]
        self.ref_body_quat = clip("clip_body_quat")[:, tracked]
        self.ref_body_lin = clip("clip_body_lin_vel")[:, tracked]
        self.ref_body_ang = clip("clip_body_ang_vel")[:, tracked]
        self.tracked = torch.tensor(tracked, device=device)
        (self.robot_anchor,) = subset(anchors.pop())
        self.ref_anchor = tracked.index(self.robot_anchor)
        self.termination_bodies = {
            name: torch.tensor([tracked.index(body) for body in subset(use.inputs["body_ids"])], device=device)
            for name, use in terminations.items()
            if "body_ids" in use.inputs
        }
        self.limit_joints = {
            name: torch.tensor(subset(use.inputs["joint_ids"]), device=device)
            for name, use in rewards.items()
            if use.term is mdp.joint_pos_limits
        }
        self.default_pos = data.default_joint_pos.torch[0].to(device).clone()
        self.default_vel = data.default_joint_vel.torch[0].to(device).clone()
        self.limits = data.soft_joint_pos_limits.torch[0].to(device).clone()
        self.gravity = torch.tensor([0.0, 0.0, -1.0], device=device)

        actions = [(name, use) for name, use in task.actions.items() if use is not None]
        if len(actions) != 1 or actions[0][1].term is not tracking.joint_position:
            raise ValueError("MotionTrackingTask requires one joint-position action term.")
        name, action = actions[0]
        joint_ids = subset(action.inputs["joint_ids"])
        self.action_joints = torch.tensor(joint_ids, device=device)
        scale = owner.state.arrays[mdp2.term_state(f"actions.{name}", "joint_scale")].torch
        self.action_scale = scale.to(device=device, dtype=torch.float32).clone()
        self.action_offset = self.default_pos[self.action_joints].clone()

        # The policy terms, with MDP1's noise configs, so that the inherited corruption draws the same noise.
        policy, _ = group_terms(task.observations["policy"])
        policy = {name: use for name, use in policy.items() if use is not None}
        if list(policy) != [name for name in ACTOR_TERMS if name in policy]:
            raise ValueError(
                f"MotionTrackingTask requires the policy terms {ACTOR_TERMS} in order, got {list(policy)}."
            )
        widths = {"motion_anchor_ori_b": 6, "base_ang_vel": 3, "actions": self.num_actions}
        self.actor_terms = []
        for index, name in enumerate(ACTOR_TERMS):
            if name not in policy:
                continue
            use = policy[name]
            if use.clip is not None or use.scale is not None or (use.noise is not None and use.noise.scale is not None):
                raise ValueError("MotionTrackingTask requires unscaled, unclipped policy observation terms.")
            noise = None if use.noise is None else UniformNoiseCfg(n_min=use.noise.n_min, n_max=use.noise.n_max)
            self.actor_terms.append((index, widths.get(name, self.num_joints), dataclasses.replace(use, noise=noise)))
        self.enable_corruption = any(term.noise is not None for _, _, term in self.actor_terms)

        collisions = [use for use in rewards.values() if use.term is tracking.self_collision_cost]
        self.num_labels = (
            owner.scene.sensors[collisions[0].inputs["force_matrix_w_history"].entity].cfg.history_length
            if collisions
            else 0
        )
