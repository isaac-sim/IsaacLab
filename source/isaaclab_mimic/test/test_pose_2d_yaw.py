# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Yaw used by the 2D pose of locomanipulation sdg scene entities."""

import contextlib
import math
import sys
import types
from collections.abc import Iterator
from importlib.machinery import ModuleSpec

import pytest
import torch

import isaaclab.utils.math as math_utils


class _StubModule(types.ModuleType):
    """Stand-in whose attributes are empty classes, for modules that need the simulator runtime."""

    def __getattr__(self, name: str) -> type:
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


@contextlib.contextmanager
def _runtime_module_stubs(names: tuple[str, ...]) -> Iterator[None]:
    """Stub the given modules while importing code that needs them, then restore the import state.

    ``scene_utils`` imports scene asset classes only for ``isinstance`` checks. Those modules pull in the simulator
    runtime, which is not installed in the kitless container, so they are replaced with stubs unless the simulator
    storage client is available. On exit the replaced entries are restored and every module imported inside the block
    is evicted from ``sys.modules``, so later tests in the same process import the real modules again instead of the
    stand-ins or a ``scene_utils`` bound to them.
    """
    try:
        import ovstorage  # noqa: F401
    except ImportError:
        pass
    else:
        yield
        return
    saved = {name: sys.modules.get(name) for name in names}
    before = set(sys.modules)
    for name in names:
        module = _StubModule(name)
        module.__spec__ = ModuleSpec(name, None)
        module.__path__ = []
        sys.modules[name] = module
    try:
        yield
    finally:
        for name in set(sys.modules) - before:
            del sys.modules[name]
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


with _runtime_module_stubs(("isaaclab.assets", "isaaclab.sim.views")):
    from isaaclab_mimic.locomanipulation_sdg import scene_utils

pytestmark = pytest.mark.kitless

# (roll, pitch, yaw) in radians, extrinsic XYZ
TILTED_POSES = [
    (0.0, 0.0, 1.0),
    (0.5, 0.0, 1.0),
    (0.8, 0.6, 1.0),
    (0.3, -0.4, -2.0),
    (0.0, 1.2, 0.7),
    (-1.1, 0.9, -3.0),
]


class _FixedPose(scene_utils.HasPose):
    """A scene entity with a fixed 3D pose."""

    def __init__(self, pose: torch.Tensor) -> None:
        self._pose = pose

    def get_pose(self) -> torch.Tensor:
        return self._pose


@pytest.mark.parametrize("roll,pitch,yaw", TILTED_POSES)
def test_get_pose_2d_reports_euler_yaw(roll: float, pitch: float, yaw: float) -> None:
    quat = math_utils.quat_from_euler_xyz(torch.tensor([roll]), torch.tensor([pitch]), torch.tensor([yaw]))
    pose = torch.cat([torch.tensor([[0.7, -0.2, 0.9]]), quat], dim=-1)
    pose_2d = _FixedPose(pose).get_pose_2d()
    torch.testing.assert_close(pose_2d[:, :2], pose[:, :2])
    torch.testing.assert_close(pose_2d[:, 2], torch.tensor([yaw]), atol=1e-5, rtol=0)


def test_get_transform_2d_rotates_by_euler_yaw() -> None:
    roll, pitch, yaw = 0.8, 0.6, 1.0
    quat = math_utils.quat_from_euler_xyz(torch.tensor([roll]), torch.tensor([pitch]), torch.tensor([yaw]))
    pose = torch.cat([torch.zeros(1, 3), quat], dim=-1)
    transform = _FixedPose(pose).get_transform_2d()[0]
    torch.testing.assert_close(transform[0, 0], torch.tensor(math.cos(yaw)), atol=1e-5, rtol=0)
    torch.testing.assert_close(transform[1, 0], torch.tensor(math.sin(yaw)), atol=1e-5, rtol=0)
