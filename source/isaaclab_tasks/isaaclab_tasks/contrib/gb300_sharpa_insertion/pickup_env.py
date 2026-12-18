# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based pickup of a freely hanging RJ45 plug with success-guided starts."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from torch.utils._pytree import tree_map

from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
from isaaclab.envs.reset import ResetStateBuffer, ResetStateSampler
from isaaclab.managers import ActionManager, ActionTerm, ActionTermCfg
from isaaclab.utils.math import (
    quat_apply,
    quat_apply_inverse,
    quat_box_minus,
    quat_conjugate,
    quat_from_angle_axis,
    quat_mul,
    subtract_frame_transforms,
)

from . import mdp
from .assets import RIZON_SHARPA_ARM_JOINT_NAMES, RIZON_SHARPA_RIGHT_HAND_JOINT_NAMES
from .env import GB300SharpaInsertionEnv
from .env_cfg import ActionsCfg
from .robot_cfg import CLOSE_HAND_RAD, OPEN_HAND_RAD
from .workcell import head_goal_for_socket

if TYPE_CHECKING:
    from .pickup_env_cfg import PickupEnvCfg


logger = logging.getLogger(__name__)


class PickupAction(ActionTerm):
    """Map eight bounded policy inputs to the demo's palm IK and finger targets."""

    action_dim = 8

    def __init__(self, cfg: ActionTermCfg, env: PickupEnv):
        super().__init__(cfg, env)
        self.targets = ActionManager(ActionsCfg(), env)
        self.result: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._raw = torch.zeros((env.num_envs, self.action_dim), device=env.device)
        self.closed = self._raw.new_tensor(CLOSE_HAND_RAD)
        self.opened = self._raw.new_tensor(OPEN_HAND_RAD)
        self.command = self._raw.new_zeros(env.num_envs, 7)
        self.command[:, 6] = 1
        self.start = self.command.clone()
        self.carry = self.command.clone()
        self.open = self._raw.new_ones(env.num_envs, 1)
        self.outward = self._raw.new_zeros(env.num_envs)
        self.turn = self.outward.clone()
        self.transport = self.turn.bool()
        self.lifted = self.turn.bool()
        self.dwell = self.turn.long()
        self.source = self._raw.new_zeros(env.num_envs, 3)
        self.grasp = self.source.clone()
        self.socket = self._raw.new_tensor(env.cfg.target_socket_position_e).repeat(env.num_envs, 1)
        self.goal_offset = self._raw.new_tensor(head_goal_for_socket(env.cfg.target_socket_position_e)) - self.socket[0]
        self.orientation = self._raw.new_tensor([2**-0.5, 0, 0, 2**-0.5]).expand(env.num_envs, -1)
        fingers, _ = self._asset.find_joints(RIZON_SHARPA_RIGHT_HAND_JOINT_NAMES, preserve_order=True)
        self.fingers = torch.tensor(fingers, device=env.device)

    @property
    def raw_actions(self) -> torch.Tensor:
        """Return the raw policy outputs."""
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        """Return the base-frame palm pose [m, XYZW] and finger targets [rad]."""
        return self.targets.action

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Clear actuator history before restoring the sampled command."""
        self.result = None
        self.targets.reset(env_ids)
        self._raw[slice(None) if env_ids is None else env_ids] = 0

    def apply_actions(self) -> None:
        """Apply the original palm IK and finger position terms."""
        self.targets.apply_action()

    def _insert(self, a: torch.Tensor) -> None:
        # Integrate small wrist corrections into the target to retain actuator preload.
        e, r, cap, *_ = self._env.measurement()
        tcp = mdp.tcp_pose(self._env)
        head = mdp.head_pose(self._env)
        delta = r + a[:, 3:6] * 0.006
        rot = quat_from_angle_axis(delta.norm(dim=-1), delta)
        lever = head[:, :3] - tcp[:, :3]
        correction = e + lever - quat_apply(rot, lever)
        correction[:, 0] += 0.0005 * a[:, 0]
        correction[:, 2] += 0.0005 * a[:, 2]
        aligned = (e[:, ::2].norm(dim=-1) < 0.0005) & (r.norm(dim=-1) < 0.025)
        depth = e[:, 1]
        advance = torch.where(aligned, depth + 0.0004, 0.0)
        correction[:, 1] += advance - depth
        # A zero policy can align the plug but cannot advance into the port or release.
        speed_limit = 0.00022 + 0.001 * ((depth - 0.015) / 0.015).clamp(0, 1)
        speed = speed_limit * (2.5 * a[:, 1]).clamp(0, 1.5)
        translation = correction * 0.14
        translation[:, 1] = translation[:, 1].clamp(-speed, speed)
        translation *= 0.00125 / translation.norm(dim=-1, keepdim=True).clamp_min(0.00125)
        root = self._asset.data.root_pose_w.torch
        # Hold the palm once seated to avoid chasing slip.
        moving = ~(cap & ((depth < -0.00025) | (self.open[:, 0] > 0.08)))
        root_quat = root[:, 3:]
        increment = quat_apply_inverse(root_quat, translation)
        self.command[:, :3] += torch.where(moving[:, None], increment, 0.0)
        dr = quat_apply_inverse(root_quat, delta) * 0.14
        dr *= 0.012 / dr.norm(dim=-1, keepdim=True).clamp_min(0.012)
        dq = quat_from_angle_axis(dr.norm(dim=-1), dr)
        self.command[:, 3:] = torch.where(moving[:, None], quat_mul(dq, self.command[:, 3:]), self.command[:, 3:])
        rate = torch.where(cap[:, None], -a[:, 6:7], a[:, 6:7] - 0.35)
        self.open.add_(rate.clamp(-0.4, 0.4) * 0.025).clamp_(0, 1)

    def process_actions(self, actions: torch.Tensor) -> None:
        """Close and lift, blend into the carry pose, then servo against the measured plug."""
        self.result = None
        self._raw.copy_(actions)
        a = actions.clamp(-1, 1)
        speed = (2.0 * a[:, 7]).clamp(0.0, 1.4)
        grip = (self.open - 0.0167 * (-a[:, 6:7] * 2).clamp(-0.35, 1.2)).clamp(0, 1)
        self._insert(a)
        can_lift = (grip[:, 0] < 0.05) & ~self.transport
        self.outward += torch.where(can_lift, 0.0006 * speed, 0.0)
        pick = self.start.clone()
        pick[:, 0] -= self.outward
        pick[:, 2] += self.outward * 0.84
        pick[:, 1:3] += a[:, [0, 2]] * 0.0006
        self.turn += torch.where(self.transport, speed / 275.0, 0.0)
        self.turn.clamp_(0.0, 1.0)
        fraction = self.turn.square() * (3.0 - 2.0 * self.turn)
        pick = torch.lerp(pick, self.carry, fraction[:, None])
        pick[:, 3:] = torch.nn.functional.normalize(pick[:, 3:], dim=1)
        approach = self.turn[:, None] >= 1.0
        self.open.copy_(torch.where(approach, self.open, grip))
        self.command.copy_(torch.where(approach, self.command, pick))
        self.targets.process_action(torch.cat([self.command, torch.lerp(self.closed, self.opened, self.open)], 1))


class PickupEnv(ManagerBasedRLEnv, GB300SharpaInsertionEnv):
    """Use the GB300 workcell with an adaptive distribution over pickup and insertion phases."""

    cfg: PickupEnvCfg

    def __init__(self, cfg: PickupEnvCfg, render_mode: str | None = None, **kwargs):
        self.starts = None
        super().__init__(cfg, render_mode, **kwargs)
        self.pickup = self.action_manager.get_term("pickup")
        self.worlds = torch.arange(self.num_envs, device=self.device)
        self.materials = len(cfg.bend_twist_scales)
        self.reset()
        # Setup advances simulation time and must not consume a requested policy video.
        recorders, self.video_recorders = self.video_recorders, []
        try:
            with torch.no_grad():
                self._prepare_starts()
        finally:
            self.video_recorders = recorders

    def _arm_target(self, palm: torch.Tensor) -> torch.Tensor:
        root = self.scene["robot"].data.root_pose_w.torch
        return torch.cat(subtract_frame_transforms(root[:, :3], root[:, 3:], palm[:, :3], palm[:, 3:]), dim=1)

    def _prepare_starts(self) -> None:
        # Settle each material under gravity with the arm parked away from the lead.
        term = self.pickup
        initial_head = mdp.head_pose(self).clone()
        initial_tcp = mdp.tcp_pose(self).clone()
        dx = initial_head.new_tensor(self.cfg.socket_offsets)[
            self.worlds // self.materials % len(self.cfg.socket_offsets)
        ]
        term.socket[:, 0] += dx
        initial_tcp[:, 0] += dx
        initial_head[:, 0] += dx
        term.carry = self._arm_target(initial_tcp)
        state = self.scene.get_state(is_relative=True)
        state["articulation"]["connector"]["root_pose"][:, 0] += dx
        state["cable_object"]["cable"]["segment_pose"][:, :, 0] += dx[:, None]
        arm, _ = self.scene["robot"].find_joints(RIZON_SHARPA_ARM_JOINT_NAMES, preserve_order=True)
        joints = state["articulation"]["robot"]["joint_position"]
        seed = joints[:, arm].clone()
        joints[:, arm[0]] -= 0.45
        joints[:, term.fingers] = term.opened
        self.scene.reset_to(state, is_relative=True)
        self.sim.forward()
        term.start = self._arm_target(mdp.tcp_pose(self))
        zero = torch.zeros_like(term.raw_actions)
        logger.info("Settling the hanging cables for 18 simulated seconds")
        for _ in range(round(18.0 / self.step_dt)):
            ManagerBasedEnv.step(self, zero)

        # Align the open hand to the measured plug, leaving the plug and cable untouched.
        head = mdp.head_pose(self).clone()
        rotation = quat_mul(head[:, 3:], quat_conjugate(initial_head[:, 3:]))
        palm = torch.cat(
            (
                head[:, :3] + quat_apply(rotation, initial_tcp[:, :3] - initial_head[:, :3]),
                quat_mul(rotation, initial_tcp[:, 3:]),
            ),
            dim=1,
        )
        term.start = self._arm_target(palm)
        term.command.copy_(term.start)
        dot = (term.carry[:, 3:] * term.start[:, 3:]).sum(-1)
        term.carry[:, 3:] *= torch.where(dot < 0, -1, 1)[:, None]
        robot = self.scene["robot"]
        joints[:, arm] = seed
        ik = term.targets.get_term("right_palm")
        for _ in range(36):
            robot.write_joint_position_to_sim_index(position=joints)
            self.sim.forward()
            ik.process_actions(term.start)
            ik.apply_actions()
            joints[:, arm] = robot.data.joint_pos_target.torch[:, arm]
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joints))
        self.sim.forward()
        err = (mdp.tcp_pose(self)[:, :3] - palm[:, :3]).norm(dim=-1)
        if not (err < 0.002).all():
            raise RuntimeError(f"Could not align the open hand to the hanging plug. Max error [m] {err.max()}")
        term.source.copy_(head[:, :3])
        term.grasp = self.offset()
        self._record_starts()

    def _record_starts(self) -> None:
        # The reference is used only for sampling. PPO supplies all eight actions during training.
        term = self.pickup
        # Sample before closure, during lift and transport, on approach and during release.
        frames = (0,) if self.cfg.full_start else (0, 150, 400, 490, 550, 605, 695, 720)
        reference = term.raw_actions.new_tensor([0, 0.34, 0, 0, 0, 0, -0.4, 0.45]).expand_as(term.raw_actions)
        starts = []
        self.bank_width = min(self.num_envs, self.materials * len(self.cfg.socket_offsets))
        logger.info("Building up to %d pickup reset phases", len(frames))
        ended = torch.zeros_like(term.lifted)
        previous = 0
        for frame in frames:
            for _ in range(frame - previous):
                ManagerBasedEnv.step(self, reference)
                success, failed, _ = _outcome(self)
                ended |= success | failed
            if ended[: self.bank_width].any():
                break
            previous = frame
            controller = dict(
                command=term.command,
                start=term.start,
                carry=term.carry,
                open=term.open,
                outward=term.outward,
                turn=term.turn,
                transport=term.transport,
                lifted=term.lifted,
                source=term.source,
                grasp=term.grasp,
                socket=term.socket,
            )
            state = {"scene": self.scene.get_state(is_relative=True), "controller": controller}
            starts.append(tree_map(lambda value: value[: self.bank_width].clone(), state))
        self.starts = ResetStateBuffer(tree_map(lambda *values: torch.cat(values), *starts))
        self.sampler = ResetStateSampler(
            self.cfg.sampler.replace(seed=self.cfg.seed or 0), self.num_envs, len(starts), self.device
        )

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        if self.starts is None:
            super()._reset_idx(env_ids)
            return
        success = self.termination_manager.get_term("success")
        completed = self.reset_buf & (self.episode_length_buf > 0)
        self.sampler.reset(env_ids=env_ids, success=success, valid=completed)
        super()._reset_idx(env_ids)
        ids = self.worlds[env_ids]
        world = ids % self.bank_width
        # Each solver caches one stiffness per world. Resample only across matching materials.
        if not self.cfg.full_start and self.num_envs >= self.materials * len(self.cfg.socket_offsets):
            port = torch.randint(len(self.cfg.socket_offsets), ids.shape, device=self.device)
            world = port * self.materials + ids % self.materials
        rows = self.sampler.indices.torch[ids].long() * self.bank_width + world
        saved = tree_map(lambda value: value.torch, self.starts.get_state(rows))
        self.scene.reset_to(saved["scene"], env_ids, is_relative=True)
        for name, value in saved["controller"].items():
            getattr(self.pickup, name)[ids] = value
        self.pickup.dwell[ids] = 0
        self.extras["log"]["Pickup/full_success_rate"] = self.sampler.success_rate.torch[0].clone()

    def measurement(self) -> tuple[torch.Tensor, ...]:
        """Measure plug position [m], rotation [rad], latch state and margins [m]."""
        action = self.action_manager.get_term("pickup")
        head = mdp.head_pose(self)
        return (
            action.socket + action.goal_offset - head[:, :3],
            quat_box_minus(action.orientation, head[:, 3:]),
            *mdp.latch_metrics(self, action.socket),
        )

    def offset(self) -> torch.Tensor:
        """Return the measured plug offset in the palm frame [m]."""
        tcp, head = mdp.tcp_pose(self), mdp.head_pose(self)
        return subtract_frame_transforms(tcp[:, :3], tcp[:, 3:], head[:, :3], head[:, 3:])[0]


def policy_state(env: PickupEnv) -> torch.Tensor:
    """Observe plug error, clip margins, robot state and progression through the grasp."""
    action = env.action_manager.get_term("pickup")
    e, r, cap, margins, release, exit_margin = env.measurement()
    offset = env.offset()
    robot = env.scene["robot"].data
    return torch.cat(
        [
            e * 30,
            r * 5,
            cap[:, None],
            (margins * 1000).clamp(-5, 5),
            mdp.latch_state(env),
            mdp.tcp_pose(env),
            robot.joint_pos.torch,
            robot.joint_vel.torch,
            action.command,
            action.open,
            action.dwell[:, None] / 15,
            env.episode_length_buf[:, None] / env.max_episode_length,
            (release * 1000).clamp(-5, 5)[:, None],
            (exit_margin * 100).clamp(-5, 5)[:, None],
            offset * 10,
            (offset - action.grasp) * 100,
            action.lifted[:, None],
            action.outward[:, None] * 20,
            action.turn[:, None],
            (mdp.head_pose(env)[:, 2:3] - action.source[:, 2:3]) * 10,
        ],
        dim=-1,
    )


def _outcome(env: PickupEnv) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Termination and reward terms share one measurement and advance dwell exactly once per action.
    term = env.pickup
    if term.result is not None:
        return term.result
    e, r, cap, *_ = env.measurement()
    q = env.scene["robot"].data.joint_pos.torch[:, term.fingers[:13]]
    released = (q - term.opened[:13]).abs().amax(-1) < 0.03
    closed = (q - term.closed[:13]).abs().amax(-1) < 0.15
    moved = mdp.head_pose(env)[:, :3] - term.source
    slip = (env.offset() - term.grasp).norm(dim=-1)
    term.lifted |= closed & (moved[:, 2] > 0.012) & (moved[:, 1] < -0.015) & (slip < 0.008)
    term.transport |= term.lifted & (moved[:, 1] < -0.04)
    distance = e.norm(dim=-1)
    angle = r.norm(dim=-1)
    seated = cap & (distance < 0.003) & (angle < 0.08) & term.transport
    term.dwell = torch.where(seated & released, term.dwell + 1, 0)
    invalid = ~torch.isfinite(distance + angle + slip) | ~torch.isfinite(mdp.cable_state(env)).all(dim=-1)
    failed = invalid | (distance > 0.39) | ((slip > 0.012) & ~cap) | ((term.outward > 0.068) & ~term.transport)
    success = (term.dwell >= 15) & ~failed
    reward = torch.where(
        invalid,
        -1.0,
        0.001 * closed
        + 0.003 * term.lifted
        + 0.005 * torch.exp(-distance / 0.1 - angle / 0.8)
        + 0.008 * torch.exp(-distance / 0.006 - angle / 0.08)
        + seated * (0.01 + 0.02 * term.open[:, 0])
        + 10.0 * success
        - failed.float()
        - 0.0003 * term.raw_actions.clamp(-1, 1).square().mean(-1),
    )
    term.result = success, failed, reward
    return term.result


def inserted(env: PickupEnv) -> torch.Tensor:
    """Require a physical lift, keeper capture and 0.5 s of seating with released fingers."""
    return _outcome(env)[0]


def dropped(env: PickupEnv) -> torch.Tensor:
    """Stop a lost grasp or unsafe approach."""
    return _outcome(env)[1]


def pickup_reward(env: PickupEnv) -> torch.Tensor:
    """Return the shaped per-step reward for lift, approach, seating and release."""
    return _outcome(env)[2]
