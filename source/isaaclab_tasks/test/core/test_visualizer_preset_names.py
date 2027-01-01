# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The ``newton`` physics alias does not select the ``newton`` visualizer."""

import pytest

from isaaclab_tasks.utils.hydra import resolve_task_config

pytestmark = [pytest.mark.unit]

_TASK = "Isaac-Cartpole-Camera-Direct"


def test_global_newton_preset_selects_physics_without_opening_a_viewer():
    """``presets=newton`` picks Newton physics and leaves the visualizer unset."""
    env_cfg, _ = resolve_task_config(_TASK, None, overrides=["presets=newton"])

    assert type(env_cfg.sim.physics).__name__ == "NewtonCfg"
    assert env_cfg.sim.visualizer_cfgs.backend == []
