# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from collections import namedtuple

import pytest

from isaaclab.envs.mdp import NullCommandCfg
from isaaclab.utils import instantiate

pytestmark = pytest.mark.unit


@pytest.fixture
def env():
    """Create a dummy environment."""
    return namedtuple("ManagerBasedRLEnv", ["num_envs", "dt", "device"])(20, 0.1, "cpu")


def test_str(env):
    """Test the string representation of the command manager."""
    cfg = NullCommandCfg()
    command_term = instantiate(cfg, env)
    assert "NullCommand" in str(command_term)


def test_null_command(env):
    """Resetting a null command never produces a target."""
    cfg = NullCommandCfg()
    command_term = instantiate(cfg, env)

    assert command_term.reset() == {}
    assert command_term.record is None
    with pytest.raises(RuntimeError):
        command_term.command
