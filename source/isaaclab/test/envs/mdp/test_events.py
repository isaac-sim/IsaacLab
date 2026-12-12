# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for MDP event terms."""

import re
from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs.mdp import randomize_rigid_body_inertia, reset_joints_within_limits_range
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


@pytest.mark.parametrize("env_ids", [None, torch.arange(2)], ids=["all_envs", "env_ids"])
@pytest.mark.parametrize("diagonal_only", [True, False], ids=["diagonal", "full"])
def test_randomize_rigid_body_inertia_starts_from_defaults(monkeypatch, env_ids, diagonal_only) -> None:
    """Repeated calls apply the operation to the default inertia, not to the previously randomized one."""
    import isaaclab.assets  # noqa: PLC0415

    # the term only accepts rigid bodies and articulations; the namespace stands in for them
    for name in ("BaseArticulation", "BaseRigidObject", "BaseRigidObjectCollection"):
        monkeypatch.setitem(vars(isaaclab.assets), name, SimpleNamespace)
    default_inertia = torch.eye(3).flatten().repeat(2, 3, 1)
    written = []
    asset = SimpleNamespace(
        device="cpu",
        data=SimpleNamespace(body_inertia=SimpleNamespace(torch=default_inertia.clone())),
        set_inertias_index=lambda inertias, body_ids, env_ids: written.append(inertias.clone()),
    )
    env = SimpleNamespace(num_envs=2, device="cpu", scene={"object": asset})
    params = {
        "asset_cfg": SceneEntityCfg("object"),
        "inertia_distribution_params": (0.5, 0.5),
        "operation": "add",
        "diagonal_only": diagonal_only,
    }
    term = randomize_rigid_body_inertia(EventTermCfg(func=randomize_rigid_body_inertia, params=params), env)

    for _ in range(3):
        term(env, env_ids, **params)

    expected = default_inertia + 0.5 * (torch.eye(3).flatten() if diagonal_only else 1.0)
    for inertias in written:
        torch.testing.assert_close(inertias, expected)
    torch.testing.assert_close(term.default_inertia, default_inertia)
