# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Active vision on a walking robot: MicroDuck is told which household object to reach, and decides where to walk
and where to look through a foveated camera on its head.

The tasks need the optional ``fovi`` extra (``uv sync --extra fovi``) and are registered only when it is installed.
They run on Newton MJWarp physics with the Newton Warp renderer.
"""

import gymnasium as gym

from .. import ISAACLAB_FOVI_AVAILABLE

if ISAACLAB_FOVI_AVAILABLE:
    gym.register(
        id="IsaacContrib-Search-MicroDuck-Fovi",
        entry_point=f"{__name__}.env:MicroDuckActiveVisionEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.search_env_cfg:MicroDuckHouseholdSearchEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:MicroDuckHouseholdSearchPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )

    gym.register(
        id="IsaacContrib-Pursuit-MicroDuck-Fovi",
        entry_point=f"{__name__}.env:MicroDuckActiveVisionEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pursuit_env_cfg:MicroDuckHouseholdPursuitEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:MicroDuckHouseholdPursuitPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
