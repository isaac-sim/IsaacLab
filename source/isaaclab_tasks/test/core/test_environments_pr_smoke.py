# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless Newton smoke tests: one representative environment per code path.

These run in the PR tier, so the module must not start Isaac Sim. The full environment matrices live in
``test_environments_{newton,isaacsim_physx,ovphysx}.py``.
"""

import pytest

import isaaclab_tasks  # noqa: F401

# Local imports should be imported last
from env_test_utils import _check_random_actions, assert_deterministic  # isort: skip

pytestmark = [pytest.mark.kitless, pytest.mark.gpu]


@pytest.mark.pr
def test_manager_based_cartpole_is_deterministic():
    """A manager-based task steps with valid signals and repeats exactly under run-to-run determinism."""
    assert_deterministic(
        "Isaac-Cartpole", "cuda", num_steps=10, physics_preset_name="newton_mjwarp", deterministic_mode="run_to_run"
    )


@pytest.mark.pr
def test_direct_cartpole_single_environment():
    """A direct task runs on the ``num_envs=1`` path."""
    _check_random_actions("Isaac-Cartpole-Direct", "cuda", 1, num_steps=5, physics_preset_name="newton_mjwarp")


@pytest.mark.pr
def test_multi_agent_pendulum():
    """A multi-agent direct task steps every agent with valid signals."""
    _check_random_actions("Isaac-Pendulum-MARL-Direct", "cuda", 2, num_steps=5, multi_agent=True)


@pytest.mark.pr
def test_camera_cartpole():
    """A camera task renders observations with the Newton Warp renderer."""
    _check_random_actions("Isaac-Cartpole-Camera", "cuda", 2, num_steps=3, physics_preset_name="newton_mjwarp")


def test_camera_cartpole_is_deterministic():
    """The camera task behind ``--deterministic`` repeats exactly, renderer observations included.

    Goes through :attr:`~isaaclab.physics.PhysicsCfg.deterministic`, the request that flag sets, so this covers
    Newton's translation of it as well as the resulting stepping. ``Isaac-Cartpole-Camera`` is the task the flag
    was reported broken on.
    """
    assert_deterministic(
        "Isaac-Cartpole-Camera", "cuda", num_steps=10, physics_preset_name="newton_mjwarp", deterministic=True
    )
