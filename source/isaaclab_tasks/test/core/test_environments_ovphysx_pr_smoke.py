# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless OvPhysX smoke test: the PhysX family's PR-tier representative.

Kept in its own module, apart from the Newton smoke tests; the PR gate still runs it in the same pytest process as
every other ``pr`` test. The GPU job must install the ovphysx wheel: a missing wheel fails this test instead of
skipping it.
"""

import pytest

import isaaclab_tasks  # noqa: F401

# Local imports should be imported last
from env_test_utils import _check_random_actions  # isort: skip

pytestmark = [
    pytest.mark.ov,
    pytest.mark.kitless,
    pytest.mark.pr,
    pytest.mark.gpu,
]


def test_cartpole_ovphysx():
    _check_random_actions("Isaac-Cartpole", "cuda", 2, num_steps=5, physics_preset_name="ovphysx")
