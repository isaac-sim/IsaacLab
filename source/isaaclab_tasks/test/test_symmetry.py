# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Symmetry data augmentation of the tasks' agents, compiled from their unchanged environments' term layouts."""

import inspect
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from isaaclab.managers import ActionManager, ActionTerm, ObservationManager, ObservationTermCfg
from isaaclab.utils.string import resolve_matching_names

import isaaclab_rl.rsl_rl.symmetry as symmetry
from isaaclab_rl.rsl_rl import compile_symmetry

from isaaclab_tasks.contrib.microduck.agents.rsl_rl_ppo_cfg import MICRODUCK_SYMMETRY_CFG
from isaaclab_tasks.contrib.microduck.flat_env_cfg import MICRODUCK_JOINT_NAMES, MicroDuckVelocityFlatEnvCfg
from isaaclab_tasks.core.cartpole.agents.rsl_rl_ppo_cfg import CARTPOLE_SYMMETRY_CFG
from isaaclab_tasks.core.cartpole.cartpole_manager_env_cfg import CartpoleEnvCfg
from isaaclab_tasks.core.velocity.config.anymal_d.rough_env_cfg import AnymalDRoughEnvCfg
from isaaclab_tasks.core.velocity.config.symmetry_cfg import ANYMAL_SYMMETRY_CFG
from isaaclab_tasks.utils.hydra import resolve_presets

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _stub_screw_axes(monkeypatch):
    """Stub assets carry their joints' screw axes in place of USD joint frames."""
    monkeypatch.setattr(symmetry, "_screw_axes", lambda asset: asset.screw_axes)


class _Entity:
    """Scene entity with joints, their screw axes in its asset, bodies, and the configuration of its sensor."""

    def __init__(self, screw_axes: dict | None = None, body_names=(), cfg=None):
        screw_axes = screw_axes or {}
        self.joint_names, self.body_names, self.cfg = list(screw_axes), list(body_names), cfg
        self.screw_axes = torch.tensor(list(screw_axes.values()), dtype=torch.float).view(-1, 6)
        self.data = SimpleNamespace(default_joint_pos=SimpleNamespace(torch=torch.zeros(1, len(screw_axes))))
        self.num_joints, self.num_bodies = len(self.joint_names), len(self.body_names)

    def find_joints(self, names, preserve_order: bool = False):
        return resolve_matching_names(names, self.joint_names, preserve_order)

    def find_bodies(self, names, preserve_order: bool = False):
        return resolve_matching_names(names, self.body_names, preserve_order)


class _Action(ActionTerm):
    """Joint action without physics, commanding the configured joints."""

    action_names = property(lambda self: self._asset.find_joints(self.cfg.joint_names, self.cfg.preserve_order)[1])
    action_dim = property(lambda self: len(self.action_names))
    raw_actions = processed_actions = property(lambda self: None)

    def process_actions(self, actions):
        pass

    def apply_actions(self):
        pass


def _zeros(func, width: int):
    """Function term returning zeros of ``width``, with the parameters of the function or class term ``func``."""

    def zeros(env, **params):
        return torch.zeros(env.num_envs, width)

    signature = inspect.signature(func.__call__ if isinstance(func, type) else func)
    parameters = list(signature.parameters.values())
    zeros.__signature__ = signature.replace(parameters=parameters[isinstance(func, type) :])
    return zeros


class _Namespace(SimpleNamespace):
    """Environment stub, hashable by identity like an environment."""

    __hash__ = object.__hash__


def _env(cfg, widths: dict[str, int], scene: dict[str, _Entity]):
    """Managers of a task configuration whose terms return zeros of the given widths, over a stub scene."""
    cfg = resolve_presets(cfg)
    env = _Namespace(num_envs=1, device="cpu", sim=SimpleNamespace(is_playing=lambda: True), scene=scene)
    env.unwrapped = env
    for group in vars(cfg.observations).values():
        for name, term in vars(group).items():
            if isinstance(term, ObservationTermCfg):
                term.func = _zeros(term.func, widths[name])
                term.noise, term.clip, term.delay_min_lag, term.delay_max_lag = None, None, 0, 0
    for term in vars(cfg.actions).values():
        term.class_type = _Action
    env.observation_manager = ObservationManager(cfg.observations, env)
    env.action_manager = ActionManager(cfg.actions, env)
    return env


# Native joint orders of ANYmal-D on the two physics backends.
PHYSX_ORDER = [
    "LF_HAA", "LH_HAA", "RF_HAA", "RH_HAA",
    "LF_HFE", "LH_HFE", "RF_HFE", "RH_HFE",
    "LF_KFE", "LH_KFE", "RF_KFE", "RH_KFE",
]  # fmt: skip
NEWTON_ORDER = [
    "LF_HAA", "LF_HFE", "LF_KFE",
    "LH_HAA", "LH_HFE", "LH_KFE",
    "RF_HAA", "RF_HFE", "RF_KFE",
    "RH_HAA", "RH_HFE", "RH_KFE",
]  # fmt: skip
ANYMAL_WIDTHS = dict.fromkeys(("base_lin_vel", "base_ang_vel", "projected_gravity", "velocity_commands"), 3)
ANYMAL_WIDTHS |= dict.fromkeys(("joint_pos", "joint_vel", "actions"), 12) | {"height_scan": 187}


def _revolute(x: float, y: float, z: float) -> tuple[float, ...]:
    """Screw axis of a revolute joint about the axis ``(x, y, z)``."""
    return (0.0, 0.0, 0.0, x, y, z)


def _anymal_scene(cfg, joint_names: list[str]) -> dict[str, _Entity]:
    # every ANYmal hip abducts about the base x axis, and every hip and knee flexes about its y axis
    axes = {name: _revolute(1, 0, 0) if name.endswith("HAA") else _revolute(0, 1, 0) for name in joint_names}
    return {"robot": _Entity(axes), "height_scanner": _Entity(cfg=cfg.scene.height_scanner)}


# Reference: the index-assignment formulation in the PhysX order.
_LEFT = [0, 4, 8, 1, 5, 9]
_RIGHT = [2, 6, 10, 3, 7, 11]
_FRONT = [0, 4, 8, 2, 6, 10]
_HIND = [1, 5, 9, 3, 7, 11]


def _reference_joints(joint_data: torch.Tensor, kind: str) -> torch.Tensor:
    first, second = (_LEFT, _RIGHT) if kind == "left_right" else (_FRONT, _HIND)
    switched = torch.zeros_like(joint_data)
    switched[..., first] = joint_data[..., second]
    switched[..., second] = joint_data[..., first]
    if kind == "left_right":
        switched[..., [0, 1, 2, 3]] *= -1.0
    else:
        switched[..., 4:] *= -1
    return switched


def _reference_obs(obs: torch.Tensor, kind: str, height_scan: bool) -> torch.Tensor:
    signs = {
        "left_right": ([1, -1, 1], [-1, 1, -1], [1, -1, 1], [1, -1, -1]),
        "front_back": ([-1, 1, 1], [1, -1, -1], [-1, 1, 1], [-1, 1, -1]),
    }[kind]
    obs = obs.clone()
    for block, sign in enumerate(signs):
        obs[:, 3 * block : 3 * block + 3] = obs[:, 3 * block : 3 * block + 3] * torch.tensor(sign)
    for start in (12, 24, 36):
        obs[:, start : start + 12] = _reference_joints(obs[:, start : start + 12], kind)
    if height_scan:
        flip_dim = 1 if kind == "left_right" else 2
        obs[:, 48:235] = obs[:, 48:235].view(-1, 11, 17).flip(dims=[flip_dim]).view(-1, 11 * 17)
    return obs


@pytest.mark.parametrize("height_scan", [False, True])
def test_anymal_matches_reference(height_scan: bool):
    """ANYmal augments with left-right, front-back, and diagonal reflections, identity first."""
    cfg = AnymalDRoughEnvCfg()
    if not height_scan:
        cfg.observations.policy.height_scan = None
    env = _env(cfg, ANYMAL_WIDTHS, _anymal_scene(cfg, PHYSX_ORDER))
    obs, actions = torch.randn(5, 235 if height_scan else 48), torch.randn(5, 12)

    augment = compile_symmetry(ANYMAL_SYMMETRY_CFG, env, "cpu")
    obs_aug, actions_aug = augment(env, TensorDict({"policy": obs}, batch_size=[5]), actions)

    left_right = _reference_obs(obs, "left_right", height_scan)
    front_back = [_reference_obs(x, "front_back", height_scan) for x in (obs, left_right)]
    assert torch.equal(obs_aug["policy"], torch.cat((obs, left_right, *front_back)))
    actions_left_right = _reference_joints(actions, "left_right")
    actions_front_back = [_reference_joints(x, "front_back") for x in (actions, actions_left_right)]
    assert torch.equal(actions_aug, torch.cat((actions, actions_left_right, *actions_front_back)))


def test_anymal_follows_joint_names():
    """The Newton joint order is mirrored like the PhysX order, with the joint columns reordered."""
    joint_cols = [PHYSX_ORDER.index(name) for name in NEWTON_ORDER]
    obs_cols = list(range(12)) + [start + joint for start in (12, 24, 36) for joint in joint_cols]
    obs, actions = torch.randn(5, 48), torch.randn(5, 12)
    outputs = []
    for joint_names, obs_idx, action_idx in (
        (PHYSX_ORDER, list(range(48)), list(range(12))),
        (NEWTON_ORDER, obs_cols, joint_cols),
    ):
        cfg = AnymalDRoughEnvCfg()
        cfg.observations.policy.height_scan = None
        env = _env(cfg, ANYMAL_WIDTHS, _anymal_scene(cfg, joint_names))
        policy = TensorDict({"policy": obs[:, obs_idx]}, batch_size=[5])
        outputs.append(compile_symmetry(ANYMAL_SYMMETRY_CFG, env, "cpu")(env, policy, actions[:, action_idx]))
    (physx_obs, physx_actions), (newton_obs, newton_actions) = outputs

    assert torch.equal(newton_obs["policy"], physx_obs["policy"][:, obs_cols])
    assert torch.equal(newton_actions, physx_actions[:, joint_cols])


# MicroDuck's joint axes in its asset, where the left and right hip pitch, knee, and ankle axes point opposite ways
MICRODUCK_AXES = dict(
    left_hip_yaw=(0, 0, -1), left_hip_roll=(1, 0, 0), left_hip_pitch=(0, 1, 0), left_knee=(0, -1, 0),
    left_ankle=(0, 1, 0), right_hip_yaw=(0, 0, -1), right_hip_roll=(1, 0, 0), right_hip_pitch=(0, -1, 0),
    right_knee=(0, 1, 0), right_ankle=(0, -1, 0),
    neck_pitch=(0, -1, 0), head_pitch=(0, 1, 0), head_yaw=(0, 0, 1), head_roll=(-1, 0, 0),
)  # fmt: skip
MICRODUCK_WIDTHS = dict(
    imu=6, joint_pos=14, joint_vel=14, actions=14, velocity_commands=3, head_pose_commands=4, body_pose_commands=6,
    base_lin_vel=3, base_ang_vel=3, projected_gravity=3, foot_height=2, foot_air_time=2, foot_contact=2,
    foot_contact_forces=6,
)  # fmt: skip


def test_microduck_reflects_vector_frames_servos_and_feet():
    """Axial vectors, polar vectors, commands, servos, and left/right foot features reflect consistently."""
    feet = ["ankle_left", "ankle_right"]
    robot = _Entity({name: _revolute(*MICRODUCK_AXES[name]) for name in MICRODUCK_JOINT_NAMES}, ["trunk_base", *feet])
    scene = {"robot": robot, "contact_forces": _Entity(body_names=feet)}
    env = _env(MicroDuckVelocityFlatEnvCfg(), MICRODUCK_WIDTHS, scene)
    obs = TensorDict(
        {"policy": torch.arange(1.0, 62.0).unsqueeze(0), "critic": torch.arange(1.0, 77.0).unsqueeze(0)}, batch_size=[1]
    )
    actions = torch.arange(1.0, 15.0).unsqueeze(0)

    augmented, actions_aug = compile_symmetry(MICRODUCK_SYMMETRY_CFG, env, "cpu")(env, obs, actions)

    torch.testing.assert_close(augmented[0], obs[0])
    servos = [-10.0, -11.0, -12.0, -13.0, -14.0, 6.0, 7.0, -8.0, -9.0, -1.0, -2.0, -3.0, -4.0, -5.0]
    torch.testing.assert_close(actions_aug[1], torch.tensor(servos))
    mirrored = augmented[1]
    torch.testing.assert_close(mirrored["policy"][:6], torch.tensor([-1.0, 2.0, -3.0, 4.0, -5.0, 6.0]))
    torch.testing.assert_close(
        mirrored["policy"][6:20],
        torch.tensor([-16.0, -17.0, -18.0, -19.0, -20.0, 12.0, 13.0, -14.0, -15.0, -7.0, -8.0, -9.0, -10.0, -11.0]),
    )
    torch.testing.assert_close(
        mirrored["policy"][48:],
        torch.tensor([49.0, -50.0, -51.0, 52.0, 53.0, -54.0, -55.0, 56.0, -57.0, 58.0, -59.0, 60.0, -61.0]),
    )
    torch.testing.assert_close(mirrored["critic"][:9], torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0]))
    torch.testing.assert_close(
        mirrored["critic"][51:66],
        torch.tensor([52.0, -53.0, -54.0, 56.0, 55.0, 58.0, 57.0, 60.0, 59.0, 64.0, -65.0, 66.0, 61.0, -62.0, 63.0]),
    )


def test_cartpole_negates_joints():
    """Cartpole reflection negates the cart and pole states and the cart effort."""
    # in the cartpole asset, the cart slides along the rail's y axis and the pole swings about its x axis
    scene = {"robot": _Entity({"slider_to_cart": (0, 1, 0, 0, 0, 0), "cart_to_pole": _revolute(1, 0, 0)})}
    env = _env(CartpoleEnvCfg(), {"joint_pos_rel": 2, "joint_vel_rel": 2}, scene)
    obs, actions = torch.randn(3, 4), torch.randn(3, 1)

    augment = compile_symmetry(CARTPOLE_SYMMETRY_CFG, env, "cpu")
    obs_aug, actions_aug = augment(env, TensorDict({"policy": obs}, batch_size=[3]), actions)

    assert torch.equal(obs_aug["policy"], torch.cat((obs, -obs)))
    assert torch.equal(actions_aug, torch.cat((actions, -actions)))


def test_deprecated_callback_applies_the_agent_symmetry():
    """The deprecated cartpole callback warns and augments as its replacing configuration does."""
    from isaaclab_tasks.core.cartpole.mdp.symmetry import compute_symmetric_states

    scene = {"robot": _Entity({"slider_to_cart": (0, 1, 0, 0, 0, 0), "cart_to_pole": _revolute(1, 0, 0)})}
    env = _env(CartpoleEnvCfg(), {"joint_pos_rel": 2, "joint_vel_rel": 2}, scene)
    obs, actions = TensorDict({"policy": torch.randn(3, 4)}, batch_size=[3]), torch.randn(3, 1)

    with pytest.warns(FutureWarning, match="CARTPOLE_SYMMETRY_CFG"):
        obs_aug, actions_aug = compute_symmetric_states(env=env, obs=obs, actions=actions)

    expected_obs, expected_actions = compile_symmetry(CARTPOLE_SYMMETRY_CFG, env, "cpu")(env, obs, actions)
    assert torch.equal(obs_aug["policy"], expected_obs["policy"]) and torch.equal(actions_aug, expected_actions)


@pytest.mark.parametrize("history_order", ["term", "time"])
def test_anymal_history_layouts(history_order: str):
    """Each history sample reflects like a single observation, in the term-major or time-major group layout."""
    cfg = AnymalDRoughEnvCfg()
    cfg.observations.policy.height_scan = None
    cfg.observations.policy.history_length, cfg.observations.policy.history_order = 2, history_order
    env = _env(cfg, ANYMAL_WIDTHS, _anymal_scene(cfg, PHYSX_ORDER))
    blocks = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 24), (24, 36), (36, 48)]

    def layout(frames):
        if history_order == "time":
            return torch.cat(frames, -1)
        return torch.cat([frame[:, start:end] for start, end in blocks for frame in frames], -1)

    frames = [torch.randn(5, 48) for _ in range(2)]
    obs_aug, _ = compile_symmetry(ANYMAL_SYMMETRY_CFG, env, "cpu")(
        env, TensorDict({"policy": layout(frames)}, batch_size=[5])
    )

    assert torch.equal(
        obs_aug["policy"][5:10], layout([_reference_obs(frame, "left_right", False) for frame in frames])
    )
