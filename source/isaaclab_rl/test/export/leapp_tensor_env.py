# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tensor-backed scene for exercising Isaac Lab's real export managers without simulation."""

from __future__ import annotations

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import warp as wp

from isaaclab.assets.articulation import BaseArticulation, BaseArticulationData
from isaaclab.envs import ManagerBasedRLEnv, mdp
from isaaclab.managers import (
    ActionManager,
    ObservationGroupCfg,
    ObservationManager,
    ObservationTermCfg,
    RewardManager,
    SceneEntityCfg,
    TerminationManager,
)
from isaaclab.sensors.camera import CameraData
from isaaclab.utils.string import resolve_matching_names
from isaaclab.utils.tensor_processors import TensorProcessorCfg, bias
from isaaclab.utils.warp import ProxyArray


class _JointDataSemantics:
    joint_pos = BaseArticulationData.joint_pos
    joint_vel = BaseArticulationData.joint_vel
    default_joint_pos = BaseArticulationData.default_joint_pos


class _JointData(_JointDataSemantics):
    def __init__(self, width: int, device: str):
        self.joint_names = [f"joint_{index}" for index in range(width)]
        self.positions = torch.full((1, width), 0.25, device=device)
        self.velocities = torch.full((1, width), 0.125, device=device)
        self._defaults = torch.zeros(1, width, device=device)

    @property
    def joint_pos(self) -> ProxyArray:
        # A state read may return a snapshot rather than aliasing the simulator buffer.
        return ProxyArray(wp.from_torch(self.positions.clone()))

    @property
    def joint_vel(self) -> ProxyArray:
        return ProxyArray(wp.from_torch(self.velocities))

    @property
    def default_joint_pos(self) -> ProxyArray:
        return ProxyArray(wp.from_torch(self._defaults))


class _TensorArticulation(BaseArticulation):
    """Expose only the articulation API used by observation and joint action terms."""

    def __init__(self, width: int, device: str):
        self._width = width
        self._data = _JointData(width, device)
        self._joint_names = [f"joint_{index}" for index in range(width)]
        self.targets = []
        self.actuators = SimpleNamespace(
            target_command=SimpleNamespace(set_position_index=lambda **kwargs: self.targets.append(kwargs))
        )

    @property
    def data(self) -> _JointData:
        return self._data

    @property
    def num_joints(self) -> int:
        return self._width

    @property
    def joint_names(self) -> list[str]:
        return self._joint_names

    def find_joints(self, name_keys, joint_subset=None, preserve_order=False, *, as_proxy=False):
        if joint_subset is not None:
            raise NotImplementedError("The tensor scene only supports whole-articulation joint selection")
        indices, names = resolve_matching_names(name_keys, self.joint_names, preserve_order)
        if as_proxy:
            return ProxyArray(
                wp.from_torch(torch.tensor(indices, dtype=torch.long, device=self.data.positions.device))
            ), names
        return indices, names


# BaseArticulation's other abstract methods belong to the physics backend and are never called here.
_TensorArticulation.__abstractmethods__ = frozenset()


class _TensorScene(dict):
    def __init__(self, width: int, device: str = "cpu"):
        robot = _TensorArticulation(width, device)
        camera_data = CameraData()
        self.pixels = torch.randint(
            0,
            256,
            (1, 4, 4, 3),
            dtype=torch.uint8,
            device=device,
            generator=torch.Generator(device=device).manual_seed(13),
        )
        camera_data._output = {"rgb": ProxyArray(wp.from_torch(self.pixels))}
        camera = SimpleNamespace(data=camera_data)
        super().__init__(robot=robot, camera=camera)
        self.articulations = {"robot": robot}
        self.sensors = {"camera": camera}

    def write_data_to_sim(self):
        pass

    def update(self, dt):
        pass


class _ActionCfg(dict):
    """ActionManager expects attribute access for its aggregate debug flag."""


class TensorManagerEnv(ManagerBasedRLEnv):
    """Run the real managers against owned tensor buffers instead of a physics scene."""

    def __init__(self, cfg, *, task: str, backend: str, width: int, device: str = "cpu", render_mode=None):
        self.cfg = cfg
        self._device = device
        self.spec = SimpleNamespace(id=task)
        self.render_mode = render_mode
        self.sim = SimpleNamespace(is_playing=lambda: True, needs_visualization_step=False, step=self._advance_physics)
        self._sim_step_counter = 0
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(1, dtype=torch.long, device=device)
        self.extras = {}
        self.video_recorders = []
        self.command_manager = SimpleNamespace(compute=lambda dt: None)
        self.event_manager = SimpleNamespace(active_terms=[])
        self.reward_manager = RewardManager({}, self)
        self.termination_manager = TerminationManager({}, self)
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.scene = _TensorScene(width, device)
        self._generator = torch.Generator(device=device).manual_seed(17)

        policy = {
            "joint_pos": ObservationTermCfg(
                func=mdp.joint_pos_rel,
                tensor_processors=[TensorProcessorCfg(func=bias, params={"value": 0.1})],
                clip=(-1.0, 1.0),
                scale=2.0,
            ),
            "joint_vel": ObservationTermCfg(func=mdp.joint_vel, history_length=2 if backend != "sb3" else 0),
            "previous": ObservationTermCfg(func=mdp.last_action),
        }
        policy_group = ObservationGroupCfg(concatenate_terms=backend != "sb3")
        for name, term in policy.items():
            setattr(policy_group, name, term)
        proprio_group = ObservationGroupCfg()
        proprio_group.joint_pos = ObservationTermCfg(
            func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot", joint_ids=[0, 1])}
        )
        vision_group = ObservationGroupCfg()
        vision_group.rgb = ObservationTermCfg(
            func=mdp.image_rgb, params={"sensor_cfg": SceneEntityCfg("camera"), "channel_first": True}
        )
        critic_group = ObservationGroupCfg()
        critic_group.joint_pos = ObservationTermCfg(
            func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot", joint_ids=[0, 1])}
        )
        observations = {"policy": policy_group, "proprio": proprio_group, "vision": vision_group}
        if width == 10:
            observations["critic"] = critic_group
        action_type = mdp.RelativeJointPositionActionCfg if width == 6 else mdp.JointPositionActionCfg
        action_cfg = _ActionCfg(
            actions=action_type(
                joint_names=[".*"],
                asset_name="robot",
                scale=0.5,
                offset=0.1,
                clip={"joint_.*": (-0.5, 0.5)},
            )
        )
        if width != 6:
            action_cfg["actions"].use_default_offset = False
        self.action_manager = ActionManager(action_cfg, self)
        self.observation_manager = ObservationManager(observations, self)
        self.single_action_space = gym.spaces.Box(-np.inf, np.inf, (width,), dtype=np.float32)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, 1)
        spaces = {}
        for group, value in self.observation_manager.compute().items():
            if isinstance(value, dict):
                spaces[group] = gym.spaces.Dict(
                    {
                        name: gym.spaces.Box(-np.inf, np.inf, tuple(tensor.shape[1:]), dtype=np.float32)
                        for name, tensor in value.items()
                    }
                )
            else:
                spaces[group] = gym.spaces.Box(-np.inf, np.inf, tuple(value.shape[1:]), dtype=np.float32)
        self.single_observation_space = gym.spaces.Dict(spaces)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, 1)
        self.obs_buf = self.observation_manager.compute()

    @property
    def device(self) -> str:
        return self._device

    @property
    def num_envs(self) -> int:
        return 1

    @property
    def max_episode_length(self) -> int:
        return 100

    def seed(self, seed: int = -1) -> int:
        return seed

    def reset(self, *, seed=None, options=None):
        self.scene.pixels.random_(0, 256, generator=self._generator)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, {}

    def _advance_physics(self, visualize=False):
        term = self.action_manager.get_term("actions")
        if isinstance(term, mdp.RelativeJointPositionAction):
            torch.testing.assert_close(
                self.scene["robot"].targets[-1]["value"], self.scene["robot"].data.positions + term.processed_actions
            )
        self.scene.pixels.random_(0, 256, generator=self._generator)
        self.scene["robot"].data.positions.add_(0.01)

    def step(self, actions):
        return self.cfg.step_fn(self, actions)

    def close(self):
        pass
