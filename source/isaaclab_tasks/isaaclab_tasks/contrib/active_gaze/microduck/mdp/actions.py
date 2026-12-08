# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The tasks' two actions: a velocity command to a frozen walking policy, and a hybrid gaze whose head follows
through that policy."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from isaaclab_fovi.mdp import GazeAction, GazeActionCfg, GazeRigCfg

from isaaclab.managers import ActionTerm, ActionTermCfg, ObservationGroupCfg, ObservationManager
from isaaclab.utils import configclass, instantiate
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

from isaaclab_tasks.contrib.microduck.flat_env_cfg import ActionsCfg, ObservationsCfg
from isaaclab_tasks.contrib.microduck.mdp.observations import joint_pos_rel_biased

from isaaclab_assets.robots.microduck import MICRODUCK_HEAD_JOINT_NAMES

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv

WALKER_CHECKPOINT = "/".join(
    (
        ISAACLAB_NUCLEUS_DIR,
        "PretrainedCheckpoints/rsl_rl",
        "IsaacContrib-Velocity-Flat-MicroDuck_newtonmjwarp_none_rsl_rl.pt",
    )
)
"""Isaac Lab's published checkpoint of ``IsaacContrib-Velocity-Flat-MicroDuck``."""

NORMALIZER_EPS = 1e-2
"""Stabilizer RSL-RL's observation normalizer adds to the standard deviation."""

LENS_HEIGHT_ABOVE_ROOT = 0.125
"""Height of the head camera's lens above the robot's root in the default pose [m]."""


class WalkerPolicy(torch.nn.Module):
    """The actor of an RSL-RL walking checkpoint: observation normalization and an ELU MLP.

    Args:
        actor_state: The checkpoint's ``actor_state_dict``.
    """

    def __init__(self, actor_state: dict[str, torch.Tensor]):
        super().__init__()
        mlp = {key.removeprefix("mlp."): value for key, value in actor_state.items() if key.startswith("mlp.")}
        indices = sorted(int(key.split(".")[0]) for key in mlp if key.endswith(".weight"))
        layers: list[torch.nn.Module] = []
        for index in indices:
            out_features, in_features = mlp[f"{index}.weight"].shape
            layers.append(torch.nn.Linear(in_features, out_features))
            if index != indices[-1]:
                layers.append(torch.nn.ELU())
        self.mlp = torch.nn.Sequential(*layers)
        self.mlp.load_state_dict(mlp)
        self.register_buffer("mean", actor_state["obs_normalizer._mean"].clone())
        self.register_buffer("std", actor_state["obs_normalizer._std"].clone())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.mlp((observations - self.mean) / (self.std + NORMALIZER_EPS))


def load_walker_policy(checkpoint: str) -> WalkerPolicy:
    """Load the actor of an RSL-RL checkpoint, downloading it to ``.pretrained_checkpoints`` when it is a URL."""
    path = retrieve_file_path(checkpoint, os.path.join(".pretrained_checkpoints", "rsl_rl"))
    actor_state = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
    policy = WalkerPolicy(actor_state).eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return policy


def _reads(buffer: torch.Tensor):
    """An observation term that reads ``buffer`` as it stands.

    A closure, not a default argument: the observation manager copies a term's default arguments into its
    parameters, which would freeze the buffer's first value.
    """
    return lambda _env: buffer


class WalkerAction(ActionTerm):
    """Walks the robot with a frozen policy; the actions are its (vx, vy, wz) velocity command.

    Actions in [-1, 1] scale to :attr:`WalkerActionCfg.velocity_limits`. The walking policy runs every
    :attr:`WalkerActionCfg.decimation` physics steps, several times in an environment step, on the observations it
    was trained with, and sets all 14 joint targets. Its head-pose command comes from the gaze action named by
    :attr:`WalkerActionCfg.gaze_action_name`, which it turns at each of its steps, so the head follows the gaze
    through the policy that keeps the robot balanced.
    """

    cfg: WalkerActionCfg

    def __init__(self, cfg: WalkerActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.policy = load_walker_policy(cfg.checkpoint).to(self.device)
        self._limits = torch.tensor(cfg.velocity_limits, device=self.device)
        self._raw_actions = torch.zeros(self.num_envs, 3, device=self.device)
        self._velocity = torch.zeros(self.num_envs, 3, device=self.device)
        self._head_pose = torch.zeros(self.num_envs, len(MICRODUCK_HEAD_JOINT_NAMES), device=self.device)
        self._body_pose = torch.zeros(self.num_envs, 6, device=self.device)
        self._joints: ActionTerm = instantiate(cfg.joint_action, env)
        self._joint_actions = torch.zeros(self.num_envs, self._joints.action_dim, device=self.device)
        self._head_slots: list[int] | None = None

        def encoder_positions(env, asset_cfg, biased=True, backlash_cfg=None):
            # The action manager does not exist yet when this term's observations are first computed.
            positions = joint_pos_rel_biased(env, asset_cfg, biased=False, backlash_cfg=backlash_cfg)
            return positions + self.encoder_bias if biased else positions

        observations = cfg.walker_observations
        observations.joint_pos.func = encoder_positions
        for term, buffer in (
            (observations.actions, self._joint_actions),
            (observations.velocity_commands, self._velocity),
            (observations.head_pose_commands, self._head_pose),
            (observations.body_pose_commands, self._body_pose),
        ):
            term.func = _reads(buffer)
            term.params = {}
        self._observations = ObservationManager({"walker": observations}, env)

        if env.cfg.decimation % cfg.decimation:
            raise ValueError(
                f"An environment step of {env.cfg.decimation} physics steps is not a whole number of the walking"
                f" policy's steps of {cfg.decimation}."
            )
        # The physics step at which the walking policy last ran: none yet.
        self._ran_at = -cfg.decimation

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def apply_period(self) -> int:
        """The walking policy's period: the physics backend stops for it this often within an environment step."""
        return self.cfg.decimation

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """The velocity command given to the walking policy: vx, vy [m/s] and wz [rad/s], shape (num_envs, 3)."""
        return self._velocity

    @property
    def encoder_bias(self) -> torch.Tensor:
        """Encoder calibration error per joint [rad], owned by the joint action; shape (num_envs, 14)."""
        return self._joints.encoder_bias

    @property
    def head_pose_command(self) -> torch.Tensor:
        """Head-pose command given to the walking policy, joint offsets from the default pose [rad], shape
        (num_envs, 4) in the order of ``MICRODUCK_HEAD_JOINT_NAMES``."""
        return self._head_pose

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        self._velocity[:] = actions.clamp(-1.0, 1.0) * self._limits

    @torch.no_grad()
    def apply_actions(self) -> None:
        # Applied every physics step, or every few of them when the physics backend runs several per call.
        step = self._env.sim.get_physics_step_count()
        if not 0 <= step - self._ran_at < self.cfg.decimation:
            self._ran_at = step
            self._follow_gaze()
            # Advancing the history gives the joint velocities the one-step lag the policy was trained with.
            observations = self._observations.compute_group("walker", update_history=True)
            self._joint_actions[:] = self.policy(observations)
            self._joints.process_actions(self._joint_actions)
        self._joints.apply_actions()

    def reset(self, env_ids=None) -> None:
        rows = slice(None) if env_ids is None else env_ids
        self._raw_actions[rows] = 0.0
        self._velocity[rows] = 0.0
        self._head_pose[rows] = 0.0
        self._joint_actions[rows] = 0.0
        self._joints.reset(env_ids)
        self._observations.reset(env_ids)

    def _follow_gaze(self) -> None:
        """Turn the gaze by one step of the walking policy, and command the head to its joint targets."""
        gaze: HeadFollowGazeAction = self._env.action_manager.get_term(self.cfg.gaze_action_name)
        gaze.turn()
        if self._head_slots is None:
            names = list(gaze.cfg.rig.joint_names)
            self._head_slots = [MICRODUCK_HEAD_JOINT_NAMES.index(name) for name in names]
            joint_ids, _ = self.robot.find_joints(names, preserve_order=True)
            self._head_default = self.robot.data.default_joint_pos.torch[:, joint_ids].clone()
        self._head_pose[:, self._head_slots] = gaze.joint_targets - self._head_default


@configclass
class WalkerActionCfg(ActionTermCfg):
    """Configuration of :class:`WalkerAction`."""

    class_type: type[ActionTerm] = WalkerAction
    asset_name: str = "robot"
    checkpoint: str = WALKER_CHECKPOINT
    """RSL-RL checkpoint of the walking policy, a local path or a URL."""
    velocity_limits: tuple[float, float, float] = (0.35, 0.2, 1.0)
    """Velocity command at an action of 1: vx, vy [m/s] and wz [rad/s]."""
    decimation: int = 4
    """Physics steps per step of the walking policy, as it was trained."""
    joint_action: ActionTermCfg = ActionsCfg().joint_pos
    """The walking task's joint action, which the walking policy drives."""
    walker_observations: ObservationGroupCfg = ObservationsCfg.PolicyCfg()
    """The walking task's policy observations; this term supplies their command and last-action terms."""
    gaze_action_name: str = "gaze"
    """The :class:`HeadFollowGazeAction` whose joint targets the head follows."""


class HeadFollowGazeAction(GazeAction):
    """Hybrid gaze whose head targets go to the walking policy instead of to the joints.

    The retina turns at once and the fixation is held in the world, as in hybrid gaze. The joint targets that would
    turn the head after it are left for :class:`WalkerAction`, which hands them to the walking policy as its
    head-pose command: that policy sets every joint and keeps the robot balanced. The gaze turns by its action at
    each step of the walking policy (:meth:`turn`), not once per environment step.

    An episode starts with the gaze straight ahead, tilted to the height at which the object its start is set about
    is seen (:attr:`~ObjectResets.set_about`). That object's angle from the line of sight is then its eccentricity in
    the start: at an eccentricity of zero the fovea is on it.
    """

    cfg: HeadFollowGazeActionCfg

    def __init__(self, cfg: HeadFollowGazeActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # The gaze step is recorded for the memory it reads its actions from: one buffer keeps that to one recording.
        self._actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)

    @property
    def joint_targets(self) -> torch.Tensor:
        """Joint positions [rad] the head should turn to, in the rig's (pan, tilt) order; shape (num_envs, 2)."""
        return self._targets.torch

    def process_actions(self, actions: torch.Tensor) -> None:
        self._actions.copy_(actions)

    def turn(self) -> None:
        """Turn the gaze by the actions of this environment step."""
        super().process_actions(self._actions)

    def apply_actions(self) -> None:
        pass

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)
        if env_ids is not None:
            ids = ids[env_ids]
        objects = self._env.event_manager.get_term_cfg(self.cfg.objects_event_name).func
        point = objects.positions[ids, objects.set_about[ids]].clone()
        point[:, 2] = self.cfg.look_height
        robot: Articulation = self._env.scene[self.cfg.rig.asset_name]
        lens = robot.data.root_pos_w.torch[ids].clone()
        lens[:, 2] += self.cfg.lens_height_above_root
        offset = point - lens
        tilt = torch.atan2(offset[:, 2], offset[:, :2].norm(dim=-1)).rad2deg()
        # Just inside the gaze's limit.
        reach = 0.95 * self.cfg.gaze_limit * self.field_radius_deg
        self.camera.gaze_angles.torch[ids] = torch.stack((tilt.clamp(-reach, reach), torch.zeros_like(tilt)), dim=-1)
        # Published as this term's own write. A write the term does not know makes hybrid gaze drop the world
        # fixation of every environment, not only of those that were reset; the reset has dropped theirs.
        self._write_gaze()


@configclass
class HeadFollowGazeActionCfg(GazeActionCfg):
    """Configuration of :class:`HeadFollowGazeAction`."""

    class_type: type[GazeAction] = HeadFollowGazeAction
    mode: str = "hybrid"
    mount: str = "tracked"
    # A positive head_yaw turns the camera left; a positive head_pitch turns it down.
    rig: GazeRigCfg = GazeRigCfg(asset_name="robot", joint_names=("head_yaw", "head_pitch"), joint_signs=(1.0, -1.0))
    objects_event_name: str = "objects"
    """The reset event (:class:`ObjectResets`) that holds where an episode's objects are."""
    look_height: float = 0.07
    """Height above the floor of the point on an object that an episode's first gaze is tilted to [m]."""
    lens_height_above_root: float = LENS_HEIGHT_ABOVE_ROOT
    """Height of the camera's lens above the robot's root in the default pose [m]."""
