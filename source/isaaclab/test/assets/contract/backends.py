# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backend bootstrap, availability, and manager doubles shared by the asset contract tests.

The real Newton and OVPhysX asset and data classes run against mocked backend views.
"""

from importlib.util import find_spec
from unittest.mock import MagicMock

import numpy as np
import pytest
import warp as wp

from isaaclab.utils.wrench_composer import WrenchComposer


def _unavailable_reason(*modules: str, cuda: bool = False) -> str | None:
    """Return why a backend cannot run in this process, or None when it can."""
    for module in modules:
        if find_spec(module) is None:
            return f"missing module: {module}"
    if cuda and not wp.is_cuda_available():
        # The mocked OVPhysX bindings allocate pinned host staging buffers even for CPU tensors.
        return "requires a CUDA runtime"
    return None


UNAVAILABLE = {
    name: reason
    for name, reason in {
        "newton": _unavailable_reason("isaaclab_newton"),
        "ovphysx": _unavailable_reason("ovphysx", "isaaclab_ov", cuda=True),
    }.items()
    if reason is not None
}
"""Backend name to the reason it is skipped in this process."""

AVAILABLE = [name for name in ("newton", "ovphysx") if name not in UNAVAILABLE]
"""Backends that run in this process."""


def backends(*names: str) -> list:
    """Return pytest parameters for the named backends (default: all), skipping the unavailable ones.

    The ``ovphysx`` parameter also carries ``pytest.mark.ov``.
    """
    return [
        pytest.param(
            name,
            id=name,
            marks=[
                pytest.mark.skipif(name in UNAVAILABLE, reason=UNAVAILABLE.get(name, "")),
                *([pytest.mark.ov] if name == "ovphysx" else []),
            ],
        )
        for name in names or ("newton", "ovphysx")
    ]


def requires(name: str) -> pytest.MarkDecorator:
    """Skip a backend-specific test when that backend is unavailable."""
    return pytest.mark.skipif(name in UNAVAILABLE, reason=f"{name}: {UNAVAILABLE.get(name)}")


def ovphysx_manager():
    """Return an OVPhysX manager with the scene-data backend whose transform version the writers bump."""
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.physics.ovphysx_manager import OvPhysxManager, OvPhysxSceneDataBackend

    manager = OvPhysxManager(OvPhysxCfg())
    manager._scene_data_backend = OvPhysxSceneDataBackend(manager)
    return manager


def read_backend_joint_state(backend: str, art, raw_backend) -> tuple[np.ndarray, np.ndarray]:
    """Return joint position and velocity from backend-order storage."""
    if backend == "ovphysx":
        from isaaclab_ov import tensor_types as TT

        position = np.asarray(raw_backend.bindings[TT.DOF_POSITION]._data).copy()
        velocity = np.asarray(raw_backend.bindings[TT.DOF_VELOCITY]._data).copy()
        return position, velocity
    return art.data._sim_bind_joint_pos.numpy().copy(), art.data._sim_bind_joint_vel.numpy().copy()


def finish_shell(asset, *, supports_world_at_com: bool = True) -> None:
    """Attach wrench composers and clear the callback handles that ``__del__`` releases."""
    asset._instantaneous_wrench_composer = WrenchComposer(asset, supports_world_at_com=supports_world_at_com)
    asset._permanent_wrench_composer = WrenchComposer(asset, supports_world_at_com=supports_world_at_com)
    asset._initialize_handle = None
    asset._invalidate_initialize_handle = None
    asset._prim_deletion_handle = None
    asset._debug_vis_handle = None


def indices(count: int, device: str) -> wp.array:
    """Return ``[0, count)`` as an int32 Warp array."""
    return wp.array(np.arange(count, dtype=np.int32), device=device)


def newton_manager(num_instances: int, device: str) -> MagicMock:
    """Return a NewtonManager double with a gravity-carrying model and no solver."""
    model = MagicMock(world_count=num_instances)
    model.gravity = wp.array(np.tile([[0.0, 0.0, -9.81]], (num_instances + 1, 1)), dtype=wp.vec3f, device=device)
    manager = MagicMock()
    manager.backend.solver = None
    manager.backend.timestamp = 0
    manager.backend.device = wp.get_device(device)
    manager.backend.model = model
    manager.backend.state_0 = manager.backend.state_1 = MagicMock()
    return manager
