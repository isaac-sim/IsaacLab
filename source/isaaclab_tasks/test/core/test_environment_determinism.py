# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run-to-run determinism of Isaac Sim PhysX environments.

The Newton determinism checks are kitless and live in ``test_environments_pr_smoke.py``.
"""

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation()

import pytest

from isaaclab.app.settings_manager import get_settings_manager

import isaaclab_tasks  # noqa: F401

# Local imports should be imported last
from env_test_utils import assert_deterministic  # isort: skip

# The CPU pipeline runs the same code paths more slowly; it only runs nightly.
_DEVICES = ["cuda", pytest.param("cpu", marks=pytest.mark.nightly)]


@pytest.fixture(scope="module", autouse=True)
def disable_ujitso_cooking():
    # Prevents the simulation from randomly getting stuck when many environments run in one process.
    get_settings_manager().set("/physics/cooking/ujitsoCollisionCooking", False)


@pytest.mark.parametrize("device", _DEVICES)
def test_manipulation_env_determinism(device):
    """Check deterministic Isaac Sim PhysX environment creation for manipulation."""
    # Longer than the locomotion row: contact between the arm and the cube, where nondeterminism shows, takes a while
    # to occur under random actions.
    assert_deterministic("IsaacContrib-Lift-Cube-Franka", device, num_steps=50, physics_preset_name="isaacsim_physx")


# Rough terrain is a superset of the flat plane (same robot and MDP plus terrain generator and height scanner).
@pytest.mark.parametrize("device", _DEVICES)
def test_locomotion_env_determinism(device):
    """Check deterministic Isaac Sim PhysX environment creation for locomotion."""
    assert_deterministic("Isaac-Velocity-Rough-AnymalD", device, num_steps=25, physics_preset_name="isaacsim_physx")
