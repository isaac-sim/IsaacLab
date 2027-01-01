# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton fixture components used by isolated tests and benchmarks."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import warp as wp


class MockNewtonModel:
    """Mock Newton model that provides gravity and articulation topology."""

    def __init__(
        self,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        device: str = "cpu",
        num_instances: int = 1,
        num_bodies: int = 1,
        num_joints: int = 0,
        is_fixed_base: bool = False,
    ):
        self.world_count = num_instances
        self._gravity = wp.array([gravity] * (num_instances + 1), dtype=wp.vec3f, device=device)
        num_dofs = num_joints + (0 if is_fixed_base else 6)
        self.articulation_count = num_instances
        self.max_joints_per_articulation = num_bodies
        self.max_dofs_per_articulation = num_dofs
        self.joint_dof_count = num_instances * num_dofs
        self.body_count = num_instances * num_bodies

    @property
    def gravity(self):
        return self._gravity


def create_mock_newton_manager(
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
    num_instances: int = 1,
    num_bodies: int = 1,
    num_joints: int = 0,
    is_fixed_base: bool = False,
    device: str = "cpu",
):
    """Create a mock NewtonManager instance for testing.

    Args:
        gravity: Gravity vector to use for the mock model.
        num_instances: Number of articulation instances in the mock model.
        num_bodies: Number of bodies in each mock articulation.
        num_joints: Number of joint degrees of freedom in each mock articulation.
        is_fixed_base: Whether the mock articulation has a fixed base.
        device: Device for the mock model's buffers.

    Returns:
        A mock manager to pass as an asset's or data container's ``backend_manager``.
    """
    mock_model = MockNewtonModel(
        gravity,
        num_instances=num_instances,
        num_bodies=num_bodies,
        num_joints=num_joints,
        is_fixed_base=is_fixed_base,
        device=device,
    )
    mock_state = MagicMock()
    mock_control = MagicMock()

    manager = MagicMock()
    manager.backend = SimpleNamespace(
        model=mock_model,
        state_0=mock_state,
        state_derivative=MagicMock(),
        local_wrenches=None,
        state_1=mock_state,
        control=mock_control,
        solver=None,
        actuators=None,
        dt=0.01,
        timestamp=0,
        device=wp.get_device("cpu"),
        transforms_may_change_on_graph_replay=False,
    )
    return manager


def backend_stub(**fields):
    """Return a :class:`~isaaclab_newton.physics.NewtonBackend` holding only ``fields``, without a finalized model."""
    from isaaclab_newton.physics import NewtonBackend  # noqa: PLC0415

    backend = object.__new__(NewtonBackend)
    backend.local_wrenches = None
    backend.contact_sensors = {}
    backend.contact_observables = None
    backend.solver_observables = None
    backend.step_observables = None
    backend.particles_dirty = False
    backend._recording_graph = False
    backend._replay_kinematics = False
    backend._replay_particles = False
    backend.__dict__.update(fields)
    return backend


def solver_driver(solver_cls, cfg, native=None):
    """Return a ``solver_cls`` driver of ``native`` for ``cfg``, without building a Newton solver.

    ``solver_cls`` may be a configuration's ``class_type`` reference string.
    """
    from isaaclab.utils.string import string_to_callable  # noqa: PLC0415

    if isinstance(solver_cls, str):
        solver_cls = string_to_callable(solver_cls)
    driver = object.__new__(solver_cls)
    driver.cfg, driver.native = cfg, native
    return driver
