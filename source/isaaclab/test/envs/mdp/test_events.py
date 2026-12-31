# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for MDP event terms."""

import re
from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs.mdp import (
    randomize_joint_parameters,
    randomize_rigid_body_inertia,
    reset_joints_within_limits_range,
)
from isaaclab.managers import EventTermCfg, SceneEntityCfg

JOINT_NAMES = ["j0", "j1", "j2", "j3"]
# Joints with distinct limits, so applying one joint's limits to another moves its value.
SOFT_JOINT_POS_LIMITS = torch.tensor([[-1.0, 1.0], [-2.0, 2.0], [10.0, 20.0], [-30.0, -20.0]])
SOFT_JOINT_VEL_LIMITS = torch.tensor([1.0, 2.0, 3.0, 4.0])
DEFAULT_JOINT_POS = torch.tensor([0.0, 0.5, 15.0, -25.0])
DEFAULT_JOINT_VEL = torch.tensor([0.5, 1.5, 2.5, 3.5])
# Listed out of joint order, with a range wider than every soft limit.
WIDE_RANGE = {"j3": (-100.0, 100.0), "j1": (-100.0, 100.0)}


@pytest.mark.parametrize(
    "position_range, velocity_range", [(WIDE_RANGE, {}), ({}, WIDE_RANGE)], ids=["position", "velocity"]
)
def test_reset_joints_within_limits_range_clamps_only_listed_joints(position_range, velocity_range) -> None:
    """Listed joints are clamped to their own soft limits, and the other joints keep their default state."""
    num_envs = 64
    torch.manual_seed(0)
    data = SimpleNamespace(
        default_joint_pos=SimpleNamespace(torch=DEFAULT_JOINT_POS.repeat(num_envs, 1)),
        default_joint_vel=SimpleNamespace(torch=DEFAULT_JOINT_VEL.repeat(num_envs, 1)),
        soft_joint_pos_limits=SimpleNamespace(torch=SOFT_JOINT_POS_LIMITS.repeat(num_envs, 1, 1)),
        soft_joint_vel_limits=SimpleNamespace(torch=SOFT_JOINT_VEL_LIMITS.repeat(num_envs, 1)),
    )
    written = {}
    robot = SimpleNamespace(
        device="cpu",
        data=data,
        find_joints=lambda keys: ([i for i, name in enumerate(JOINT_NAMES) if re.fullmatch(keys, name)], None),
        write_joint_position_to_sim_index=lambda position, env_ids: written.update(pos=position),
        write_joint_velocity_to_sim_index=lambda velocity, env_ids: written.update(vel=velocity),
    )
    env = SimpleNamespace(num_envs=num_envs, device="cpu", scene={"robot": robot})
    params = {
        "position_range": position_range,
        "velocity_range": velocity_range,
        "use_default_offset": False,
        "asset_cfg": SceneEntityCfg("robot"),
        "operation": "abs",
    }
    term = reset_joints_within_limits_range(EventTermCfg(func=reset_joints_within_limits_range, params=params), env)

    term(env, torch.arange(num_envs), **params)

    sampled = [JOINT_NAMES.index(name) for name in WIDE_RANGE]
    other = [i for i in range(len(JOINT_NAMES)) if i not in sampled]
    if position_range:
        # the wide range is clamped to each listed joint's own limits, so the samples reach both of them
        lower, upper = SOFT_JOINT_POS_LIMITS[sampled].T
        torch.testing.assert_close(written["pos"][:, sampled].aminmax(dim=0), (lower, upper))
        torch.testing.assert_close(written["pos"][:, other], data.default_joint_pos.torch[:, other])
        torch.testing.assert_close(written["vel"], data.default_joint_vel.torch)
    else:
        limit = SOFT_JOINT_VEL_LIMITS[sampled]
        torch.testing.assert_close(written["vel"][:, sampled].aminmax(dim=0), (-limit, limit))
        torch.testing.assert_close(written["vel"][:, other], data.default_joint_vel.torch[:, other])
        torch.testing.assert_close(written["pos"], data.default_joint_pos.torch)


def test_randomize_rigid_body_inertia_keeps_defaults(monkeypatch) -> None:
    """Randomizing all envs and bodies leaves the cached defaults unchanged."""
    import isaaclab.assets  # noqa: PLC0415

    # the term only accepts rigid bodies and articulations; the namespace stands in for them
    for name in ("BaseArticulation", "BaseRigidObject", "BaseRigidObjectCollection"):
        monkeypatch.setitem(vars(isaaclab.assets), name, SimpleNamespace)
    default_inertia = torch.eye(3).flatten().repeat(2, 3, 1)
    asset = SimpleNamespace(
        device="cpu",
        data=SimpleNamespace(body_inertia=SimpleNamespace(torch=default_inertia.clone())),
        set_inertias_index=lambda **kwargs: None,
    )
    env = SimpleNamespace(num_envs=2, device="cpu", scene={"object": asset})
    params = {"asset_cfg": SceneEntityCfg("object"), "inertia_distribution_params": (0.5, 0.5), "operation": "add"}
    term = randomize_rigid_body_inertia(EventTermCfg(func=randomize_rigid_body_inertia, params=params), env)

    term(env, None, **params)

    torch.testing.assert_close(term.default_inertia, default_inertia)


def test_randomize_joint_armature_starts_from_cached_default() -> None:
    """Armature written after the term is created does not change the value that gets scaled."""
    armature = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]])
    limits = SOFT_JOINT_POS_LIMITS.repeat(2, 1, 1)
    data = SimpleNamespace(
        joint_armature=SimpleNamespace(torch=armature),
        default_joint_armature=SimpleNamespace(torch=armature),
        joint_friction_coeff=SimpleNamespace(torch=torch.zeros(2, 4)),
        joint_viscous_friction_coeff=SimpleNamespace(torch=torch.zeros(2, 4)),
        joint_pos_limits=SimpleNamespace(torch=limits),
    )
    written = {}
    robot = SimpleNamespace(
        device="cpu",
        data=data,
        write_joint_armature_to_sim=lambda armature, **kwargs: written.update(armature=armature),
        write_joint_armature_to_sim_index=lambda **kwargs: written.update(kwargs),
    )
    env = SimpleNamespace(num_envs=2, device="cpu", scene={"robot": robot})
    params = {
        "asset_cfg": SceneEntityCfg("robot", joint_ids=[3, 1]),
        "armature_distribution_params": (2.0, 2.0),
        "operation": "scale",
    }
    term = randomize_joint_parameters(EventTermCfg(func=randomize_joint_parameters, params=params), env)
    armature.fill_(0.5)

    for _ in range(2):
        term(env, torch.tensor([1, 0]), **params)
        torch.testing.assert_close(written["armature"], torch.tensor([[1.6, 1.2], [0.8, 0.4]]))
