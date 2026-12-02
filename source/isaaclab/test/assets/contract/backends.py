# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backend bootstrap, availability, and manager doubles shared by the asset contract tests.

Inside Isaac Sim, importing this module launches Kit. Otherwise :func:`backend_runtime` (entered once per test
module by the package ``conftest.py``) stubs the Kit-only modules for that module's contracts.
"""

import contextlib
import os
import sys
from collections.abc import Callable
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from unittest.mock import MagicMock

import numpy as np
import pytest
import warp as wp

from isaaclab.utils.wrench_composer import WrenchComposer

_KIT_PROCESS = "ovphysx" not in os.environ.get("LD_PRELOAD", "") and bool(
    os.environ.get("LD_PRELOAD") or "EXP_PATH" in os.environ
)
"""Whether this process runs inside Isaac Sim, where the contracts run against a launched Kit app."""

if _KIT_PROCESS:
    # Kit must start before the asset modules load (see launch_test_simulation); the package conftest imports this
    # module before any contract module, so launching here is early enough.
    from isaaclab.test.utils import launch_test_simulation

    launch_test_simulation()

_KIT_STUBS = (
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
)
"""Kit-only modules that the PhysX and OVPhysX asset classes import, as (name, is_package)."""

_PURGED_PREFIXES = ("omni", "carb", "usdrt", "isaacsim", "isaaclab_isaacsim", "isaaclab_ov")
"""Module roots imported against the stubs; they are dropped again so no later test sees the doubles."""


@contextlib.contextmanager
def backend_runtime():
    """Make the backend asset classes importable for the duration of the context.

    Inside Isaac Sim, Kit is already running. Otherwise it installs ``MagicMock`` stand-ins for the
    Kit-only modules, so the real asset and data classes run against mocked views, and on exit restores
    ``sys.modules`` and drops every backend module imported against the stand-ins.
    """
    if _KIT_PROCESS:
        yield  # Kit was launched when this module was imported
        return
    before = set(sys.modules)
    with contextlib.suppress(ModuleNotFoundError):
        import omni  # noqa: F401  # a real namespace package, when installed; the stubs become its attributes
    stubbed = {}
    for name, is_package in _KIT_STUBS:
        if name in sys.modules:
            continue
        stub = MagicMock()
        stub.__spec__ = ModuleSpec(name, loader=None, is_package=is_package)
        if is_package:
            stub.__path__ = []
        stubbed[name] = sys.modules[name] = stub
        if "." in name:
            parent, attribute = name.rsplit(".", 1)
            setattr(sys.modules[parent], attribute, stub)
    if "omni.kit.app" in stubbed:
        stubbed["omni.kit.app"].get_app.return_value = None
    try:
        yield
    finally:
        for name in set(sys.modules) - before:
            if name.split(".", 1)[0] in _PURGED_PREFIXES:
                del sys.modules[name]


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
        "physx": _unavailable_reason("isaaclab_isaacsim"),
        "newton": _unavailable_reason("isaaclab_newton"),
        "ovphysx": _unavailable_reason("ovphysx", "isaaclab_ov", cuda=True),
    }.items()
    if reason is not None
}
"""Backend name to the reason it is skipped in this process."""

AVAILABLE = [name for name in ("physx", "newton", "ovphysx") if name not in UNAVAILABLE]
"""Backends that run in this process."""


def backends(*names: str) -> list:
    """Return pytest parameters for the named backends (default: all), skipping the unavailable ones.

    The ``ovphysx`` parameter also carries ``pytest.mark.ov`` and, since its bindings need CUDA, ``pytest.mark.gpu``.
    """
    return [
        pytest.param(
            name,
            id=name,
            marks=[
                pytest.mark.skipif(name in UNAVAILABLE, reason=UNAVAILABLE.get(name, "")),
                *([pytest.mark.ov, pytest.mark.gpu] if name == "ovphysx" else []),
            ],
        )
        for name in names or ("physx", "newton", "ovphysx")
    ]


def requires(name: str) -> pytest.MarkDecorator:
    """Skip a backend-specific test when that backend is unavailable."""
    return pytest.mark.skipif(name in UNAVAILABLE, reason=f"{name}: {UNAVAILABLE.get(name)}")


def physx_manager():
    """Return a PhysX manager with gravity and a scene-data backend, without creating a physics scene."""
    from isaaclab_isaacsim.physics import PhysxCfg, PhysxManager
    from isaaclab_isaacsim.physics.physx_manager import PhysxSceneDataBackend

    manager = PhysxManager(PhysxCfg())
    physics_sim_view = MagicMock()
    physics_sim_view.get_gravity.return_value = (0.0, 0.0, -9.81)
    manager.get_physics_sim_view = MagicMock(return_value=physics_sim_view)
    # Writers bump the scene-data transform version that ``initialize()`` would normally create.
    manager._scene_data_backend = PhysxSceneDataBackend(manager)
    return manager


def ovphysx_manager():
    """Return an OVPhysX manager with the scene-data backend whose transform version the writers bump."""
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.physics.ovphysx_manager import OvPhysxManager, OvPhysxSceneDataBackend

    manager = OvPhysxManager(OvPhysxCfg())
    manager._scene_data_backend = OvPhysxSceneDataBackend(manager)
    return manager


def install_physx_recording_setters(mock_view, storage_by_method: dict[str, str]) -> None:
    """Replace PhysX view setters with TensorAPI-faithful ones that apply the selected rows to view storage.

    The PhysX TensorAPI receives full-size data and applies only the rows named by ``indices``. The fixture view
    setters either drop writes or expect compact data, so the contract installs setters that require full-size data
    and leave every unselected row untouched.

    Args:
        mock_view: PhysX fixture view whose setters are replaced.
        storage_by_method: Setter name to the view attribute that stores its values.
    """

    def make_setter(storage_name: str) -> Callable[[wp.array, wp.array | None], None]:
        def setter(values: wp.array, indices: wp.array | None = None) -> None:
            values_np = values.numpy()
            stored = getattr(mock_view, storage_name, None)
            if stored is None:
                stored = wp.zeros((mock_view._count, *values_np.shape[1:]), dtype=wp.float32, device=values.device)
                setattr(mock_view, storage_name, stored)
            stored_np = stored.numpy()
            if indices is None:
                stored_np[...] = values_np.reshape(stored_np.shape)
            else:
                if values_np.size != stored_np.size:
                    raise ValueError(f"{storage_name}: expected full-size data of shape {stored_np.shape}")
                rows = indices.numpy().astype(np.int64)
                stored_np[rows] = values_np.reshape(stored_np.shape)[rows]
            if stored.device.is_cuda:
                stored.assign(wp.array(stored_np, dtype=stored.dtype, device=stored.device))

        return setter

    mock_view._noop_setters = False
    for method_name, storage_name in storage_by_method.items():
        setattr(mock_view, method_name, make_setter(storage_name))


def read_backend_joint_state(backend: str, art, raw_backend) -> tuple[np.ndarray, np.ndarray]:
    """Return joint position and velocity from backend-order storage."""
    if backend == "physx":
        return raw_backend._dof_positions.numpy().copy(), raw_backend._dof_velocities.numpy().copy()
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
