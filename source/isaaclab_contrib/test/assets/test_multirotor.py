# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ignore private usage of variables warning
# pyright: reportPrivateUsage=none

"""Simulator-free unit tests for Multirotor thrust allocation and target indexing."""

import sys
import types
from importlib.machinery import ModuleSpec
from unittest.mock import MagicMock

import pytest
import torch

# Multirotor subclasses isaaclab_isaacsim.assets.Articulation, whose module chain imports Kit
# bindings at import time. Stub them when running outside Isaac Sim so the pure-PyTorch methods
# can be imported and exercised without Kit.
for _name, _is_package in (
    ("omni", True),
    ("carb", False),
    ("usdrt", True),
    ("omni.kit", True),
    ("omni.kit.app", False),
    ("omni.physics", True),
    ("omni.physics.tensors", False),
    ("omni.physx", False),
    ("omni.timeline", False),
    ("omni.usd", False),
    ("isaacsim", True),
    ("isaacsim.core", True),
    ("isaacsim.core.simulation_manager", False),
):
    if _name in sys.modules:
        continue
    _stub = MagicMock()
    _stub.__spec__ = ModuleSpec(_name, loader=None, is_package=_is_package)
    if _is_package:
        _stub.__path__ = []
    sys.modules[_name] = _stub
    if "." in _name:
        _parent, _attribute = _name.rsplit(".", 1)
        setattr(sys.modules[_parent], _attribute, _stub)

from isaaclab_contrib.assets import Multirotor  # noqa: E402

pytestmark = pytest.mark.unit


def _make_multirotor_stub(num_instances: int, num_thrusters: int, device=torch.device("cpu")):
    """Create a lightweight object binding the simulator-free Multirotor methods under test."""
    m = types.SimpleNamespace()
    m.device = device
    m.num_instances = num_instances
    m.num_bodies = 1

    alloc_list = [[1.0 if r < 2 and c == r else 0.0 for c in range(num_thrusters)] for r in range(6)]
    m.cfg = types.SimpleNamespace(allocation_matrix=alloc_list)
    m.allocation_matrix = torch.tensor(alloc_list, device=device)

    data = types.SimpleNamespace()
    data.default_thruster_rps = torch.zeros(num_instances, num_thrusters, device=device)
    data.thrust_target = torch.zeros(num_instances, num_thrusters, device=device)
    data.computed_thrust = torch.zeros(num_instances, num_thrusters, device=device)
    data.applied_thrust = torch.zeros(num_instances, num_thrusters, device=device)
    data.thruster_names = [f"thr_{i}" for i in range(num_thrusters)]
    m._data = data

    m._thrust_target_sim = torch.zeros_like(m._data.thrust_target)
    m._internal_wrench_target_sim = torch.zeros(num_instances, 6, device=device)
    m._internal_force_target_sim = torch.zeros(num_instances, m.num_bodies, 3, device=device)
    m._internal_torque_target_sim = torch.zeros(num_instances, m.num_bodies, 3, device=device)

    m._combine_thrusts = types.MethodType(Multirotor._combine_thrusts, m)
    m.set_thrust_target = types.MethodType(Multirotor.set_thrust_target, m)
    return m


def test_multirotor_combine_thrusts_unit():
    """Thrust targets combine with signed allocation entries into body force and torque targets."""
    num_instances, num_thrusters = 2, 4
    m = _make_multirotor_stub(num_instances=num_instances, num_thrusters=num_thrusters)

    thrust_values = torch.arange(1.0, num_instances * num_thrusters + 1.0).reshape(num_instances, num_thrusters)
    m._thrust_target_sim = thrust_values

    # Signed entries so a sign-dropping allocation bug changes the wrench.
    alloc = [
        [float((r + 1) * (c + 1)) * (-1.0 if (r + c) % 2 else 1.0) for c in range(num_thrusters)] for r in range(6)
    ]
    m.cfg.allocation_matrix = alloc
    m.allocation_matrix = torch.tensor(alloc)

    m._combine_thrusts()

    alloc_t = torch.tensor(alloc)
    expected = torch.matmul(thrust_values, alloc_t.T)

    assert torch.allclose(m._internal_wrench_target_sim, expected)
    assert torch.allclose(m._internal_force_target_sim[:, 0, :], expected[:, :3])
    assert torch.allclose(m._internal_torque_target_sim[:, 0, :], expected[:, 3:])


def test_set_thrust_target_broadcasting_unit():
    """Row, column, and (env_ids x thruster_ids) sub-block writes broadcast into thrust_target."""
    num_instances, num_thrusters = 4, 4
    m = _make_multirotor_stub(num_instances=num_instances, num_thrusters=num_thrusters)

    targets = torch.arange(1.0, num_thrusters + 1.0).unsqueeze(0)
    m.set_thrust_target(targets, thruster_ids=slice(None), env_ids=slice(0, 1))
    assert torch.allclose(m._data.thrust_target[0], targets[0])

    thruster_id = num_thrusters - 1
    column_values = torch.full((num_instances,), 9.0)
    m.set_thrust_target(column_values, thruster_ids=thruster_id, env_ids=slice(None))
    assert torch.allclose(m._data.thrust_target[:, thruster_id], column_values)

    before = m._data.thrust_target.clone()
    env_ids = torch.tensor([1, 3])
    thruster_ids = [0, 2]
    block = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    m.set_thrust_target(block, thruster_ids=thruster_ids, env_ids=env_ids)
    expected = before.clone()
    expected[1, 0], expected[1, 2], expected[3, 0], expected[3, 2] = 5.0, 6.0, 7.0, 8.0
    assert torch.equal(m._data.thrust_target, expected)


def test_set_thrust_target_env_slice_unit():
    """Setting targets for an env slice updates only those envs."""
    m = _make_multirotor_stub(num_instances=4, num_thrusters=3)

    original = m._data.thrust_target.clone()
    targets = torch.tensor([[1.0, 2.0, 3.0]], device=m.device)
    m.set_thrust_target(targets, thruster_ids=slice(None), env_ids=slice(1, 3))

    assert torch.allclose(m._data.thrust_target[1:3], targets.repeat(2, 1))
    assert torch.allclose(m._data.thrust_target[0], original[0])
    assert torch.allclose(m._data.thrust_target[3], original[3])
